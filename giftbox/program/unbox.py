"""Code-as-policy program: untie the bow, clear the ribbon off the lid, clean the fingers. Opening the lid is not part
of the task (gift boxes open in different ways); flip_lid (a hinged lid with a lip on the far side) runs only on request
(unbox(flip=True), gyre-ribbon run FLIP_LID=1).

Inputs are camera views (RGB-D, calibrated), per-pad touch, the wrist force sensor and the robot's own kinematics, all
through the cell interface (giftbox.cell.Cell: the simulator's GiftEnv, or a real cell). No simulator state. Known cell facts: table height, the box sits near GUESS, the lid hinges on the robot side and its lip
overhangs the far wall. The program's free parameters are CapParams (defaults = the tuned program); sampling them
(scenes.randomize.POLICY) gives behaviourally diverse rollouts of the same program."""
from dataclasses import dataclass, asdict, replace
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from giftbox.perception.colour import estimate_box, ribbon_cloud, raised_tail_target, lid_coverage, knot_estimate, raised_cloud
import giftbox.perception.any_colour as PA
from giftbox.program.frames import Frame, FrameEnv

TABLE_Z = -0.18784392
GUESS = (-0.05, -0.45)
COV_TOL = 0.10
REGION_HALF = 0.20         # percept "any": the box stands within this of GUESS (cell fact: the marked area on the table)
_PA = None                 # percept "any" state of this episode (colour model of the first look); None: tuned HSV masks
PROBE_SINK = 0.0007        # the touch-probed lid top reads this far under a calibrated camera's (see flip_lid)
REL_MIN_N = 0.08           # release detection arms once the pull tension has passed this (peaks seen: 0.125-0.285 N)
_PROBE_R = {}              # the arm's rotation when the lid probe touched (sweep v2 corrects stroke heights from it)


def _table_z():
    """The table height: the cell's (percept "any" reads it from env.cell()), else the reference cell's TABLE_Z."""
    return _PA["table_z"] if _PA is not None and "table_z" in _PA else TABLE_Z


def _truth(env, name):
    """Simulator truth, written to the log for evaluation only (None on a real cell); the program never acts on it."""
    f = getattr(env, name, None)
    return f() if callable(f) else None


@dataclass
class CapParams:
    """Free parameters of the program (keep in sync with scenes.randomize.POLICY, whose nominal values these defaults are)."""
    grasp_dz_mm: float = 0.0        # grasp point offset from the perceived tail centroid (up / along the strip width)
    grasp_dw_mm: float = 0.0
    grasp_dn_mm: float = 0.0        # grasp point offset along the closing direction (moving -> fixed jaw). A one-sided jaw
                                    # (SO-101) has its pinch point on the fixed jaw's face, so aiming it at the tail lands the
                                    # fixed finger on the tail; > 0 moves the hand toward the fixed jaw so that finger comes
                                    # down beyond the tail tip. Not in scenes.randomize.POLICY (same reason as stroke_fmax)
    grasp_ramp_s: float = 1.0
    grasp_side: float = 0.0         # one-sided jaw: which side of the tail the fixed jaw takes. 0: as the strip normal's sign
                                    # falls; > 0: the side the tail rises toward (its tip); < 0: the knot side
    hold_min_n: float = 0.2         # a grasp holds only if both pads read at least this normal force (N): firm grasps read
                                    # 1.9-36 N across the arms (Piper lowest), brushes that counted as held read 0.01-0.14 N.
                                    # Not in scenes.randomize.POLICY (same reason as stroke_fmax)
    approach_h: float = 0.07
    pull_out: float = 0.05          # pull: outward / upward travel, yaw off the knot -> tail direction, duration
    pull_up: float = 0.06
    pull_yaw_deg: float = 0.0
    pull_time_s: float = 2.0
    rel_frac: float = 0.25          # knot release = net pull on the hand < rel_frac * its peak, two frames running
    place_dx: float = 0.0           # where the tail is laid down beside the box
    place_dy: float = 0.0
    stroke_pitch: float = 0.030     # sweep strokes: line spacing, push past the lid edge, touchdown behind the strand,
    stroke_over: float = 0.006      # time per 8 mm of push, transfer height between strokes, order along the strand
    stroke_behind: float = 0.015
    stroke_seg_s: float = 0.10
    transfer_h: float = 0.020
    stroke_desc: bool = False
    stroke_fmax: float = 1.0        # a stroke ends early once the wrist F/T reads this resistance to the push (N; 0: off).
                                    # Not in scenes.randomize.POLICY yet: a new entry would shift make_scenes' random stream
    sweep_rounds: int = 4           # sweep budget: rounds of look + strokes, strokes per round, strokes in all, and the
    sweep_max_strokes: int = 8      # per-round progress a round must make or the sweeping stops (0: never stop for lack of
    sweep_max_total: int = 12       # progress). Defaults = the validated program; a scene that wants all ribbon off the lid
    sweep_progress: float = 0.02    # asks for more rounds and no progress stop
    sweep_cov_tol: float = 0.0      # coverage at which the lid counts as clear (0: COV_TOL, the validated 0.10, enough to
                                    # flip; 0.01 asks for all ribbon off)
    lip_margin: float = 0.0         # ribbon points within this of the PERCEIVED box front edge (it includes the 8 mm lid
                                    # overhang) are not counted (0: off). Workaround for a colour-model false positive seen on
                                    # a red lid: a thin highlight line 3-5 mm inside the front edge read as ribbon on every
                                    # look; it held the lip count high and pulled touchdowns and lane rechecks to the edge
    stroke_recheck_min: int = 15    # before each stroke after a group's first, look again in place (no arm move) and skip the
                                    # lane if fewer on-lid ribbon points than this lie within the pad's reach of it (0: off,
                                    # the open-loop plan). Earlier strokes drag the strand along between lanes; in one Panda
                                    # episode 4 of 12 open-loop strokes met no ribbon at all
    recheck_far_band: float = 0.020 # the recheck counts only ribbon points at least this far inside the lid edge the stroke
                                    # pushes toward (0: all). Ribbon the stroke before dragged up to that edge hangs over it
                                    # and slides off by itself within ~1 s; counted, it passed the recheck and the stroke swept
                                    # bare lid (12-21). (A second look from the hover over the touchdown does not work: the hand
                                    # hides the lane from the fixed camera)
    pull_tries: int = 3             # pulls until the release is felt; between pulls the program lets go, looks again and
                                    # grasps the raised tail again (the tail can slip out of the pads during the pull)
    flip_pitch_deg: float = 55.0    # flip: hand pitch at the lip, time per step of the swing, swing angle
    flip_step_s: float = 0.12
    flip_angle_deg: float = 110.0
    # lid sweep v2 (giftbox.program.sweep_v2), an opt-in variant of clear_lid; the switches below act only with sweep_v2
    sweep_v2: bool = False          # True: sweep_v2.clear_lid_v2 instead of clear_lid (gyre-ribbon run: SWEEP=v2)
    sweep_front: bool = True        # strands may also go off the front edge (-y); off when the lid is flipped afterwards
    sweep_confirm: bool = True      # a lid seen clear is looked at again from a second wrist pose before the sweep ends
    reach_check: bool = True        # each stroke's arm rotation planned along it (IK-checked) and held through it
    stroke_restarts: int = 2        # restarts of a stroke stopped by resistance before 85 % of its line
    sweep_t_end: float = 0.0        # no round or stroke starts after this cell time (s; 0: off)
    sweep_rounds_v2: int = 10       # look rounds, strokes in all
    sweep_total_v2: int = 30
    stroke_over_v2: float = 0.015   # push past the lid edge

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


def _hand(env):
    """The robot's own hand zone (base frame): within 5 cm of the pinch axis, above the fingertips."""
    pin = env.pinch()
    return (pin[:2], 0.05, pin[2] - env.pad_bottom_offset() - 0.003)


def _rib(env, views, box):
    """Ribbon points of these views: tuned colour masks, or (percept "any") the first look's colour model."""
    if _PA is None:
        return ribbon_cloud(views, (box["cx"], box["cy"]))
    return _PA["cm"].ribbon_points(views, box, _table_z(), hand=_hand(env))


def perceive(env, look=True, raised=False):
    """Box estimate and the ribbon point cloud (colour segmentation); with raised=True also the colour-blind cloud of
    whatever stands 8-50 mm above the lid (for finding the raised tail). Percept "any": the box from depth alone
    (perception.any_colour.find_box) and the ribbon from the colour model calibrated at the first look, for any box / ribbon
    colours."""
    views = env.look() if look else env.views()
    if _PA is None:
        box = estimate_box(views, GUESS)
        cloud = ribbon_cloud(views, (box["cx"], box["cy"]))
    else:
        cell = dict(table_z=_table_z(), region=_PA["region"], base=_PA["base"])
        box = PA.find_box(views, cell) or _PA.get("box")
        _PA["box"] = box
        if _PA.get("cm") is None:
            _PA["cm"] = PA.ColourModel().calibrate(views, box, _table_z(), hand=_hand(env))
            _PA["calib"] = _PA["cm"].summary()
        cloud = _PA["cm"].ribbon_points(views, box, _table_z(), hand=_hand(env))
    return (box, cloud, raised_cloud(views, box)) if raised else (box, cloud)


def enter_box_frame(env, log):
    """Percept "any": find the box in the robot base frame (depth only), then continue in the box frame (centre at the
    origin, x along its length, +y toward the robot), with a capture pose re-centred on the box: same height, the hand
    turned with the box, the wrist camera's optical axis through the box centre at lid height. Returns the box-frame
    environment and the first box / ribbon / raised-ribbon estimates in it (colour model calibrated there)."""
    cell = env.cell() if hasattr(env, "cell") else dict(table_z=TABLE_Z, region_c=GUESS, region_r=REGION_HALF)
    (cx, cy), r = cell["region_c"], cell["region_r"]
    views = env.look()
    box0 = PA.find_box(views, dict(table_z=cell["table_z"], region=(cx - r, cx + r, cy - r, cy + r), base=(0.0, 0.0)))
    log(("box_base_frame", {k: round(v, 4) if isinstance(v, float) else v for k, v in box0.items()}))
    F = Frame(box0["cx"], box0["cy"], box0["yaw"])
    envb = FrameEnv(env, F)
    Rb = np.asarray(env.R_cap, float)                     # the base-frame capture orientation, now relative to the box
    ph, Rh = envb.pose
    cam, d_, _, _ = envb.wrist_view()[0]; pc, Rc = cam.pose(d_)
    r_tc = Rh.T @ (pc - ph); a_tc = Rh.T @ (-Rc[:, 2])   # wrist camera position / optical axis in the hand frame
    off = Rb @ r_tc; dv = Rb @ a_tc
    s_ = (box0["top"] - (ph[2] + off[2])) / dv[2]
    hit = off + s_ * dv
    envb.p_cap = np.array([-hit[0], -hit[1], ph[2]]); envb.R_cap = Rb
    _PA["cam_off"], _PA["cam_dv"] = off, dv               # for a re-look from higher up (relook)
    _PA["region"] = (-0.2, 0.2, -0.2, 0.2); _PA["base"] = tuple(F.from_parent([0.0, 0.0, 0.0])[:2])
    _PA["table_z"] = float(cell["table_z"])              # the cell's table height (the reference cell's: TABLE_Z)
    log(("box_frame", "yaw_deg", round(float(np.degrees(box0["yaw"])), 2), "capture", np.round(envb.p_cap, 4).tolist()))
    box, cloud, rc = perceive(envb, raised=True)
    return envb, box, cloud, rc


RELOOK = ((0.0, 0.04), (0.05, 0.04), (0.10, 0.04), (0.10, 0.0))   # re-look poses (up, toward the robot) from the capture
# pose when no raised tail is seen. The tail stands in front of the knot (toward the robot): on a tall box a large hand
# hides it from straight above; 4 cm toward the robot shows it whole (Panda H18 probe: 3 mm off at all 9 such poses,
# 12 mm off from 10 cm straight up, never found from the far side)


def relook(env, box, log):
    """No raised tail seen: look again from the RELOOK poses (the capture height is the same for every box, so on a tall
    box the wrist camera is close to the lid and a large hand can hide the tail); the optical axis is re-aimed through the
    box centre at lid height, then shifted toward the robot. Percept "any" only. Returns (box, cloud, raised, (kx, ky),
    tail target) or None."""
    if _PA is None or "cam_off" not in _PA:
        return None
    p0 = np.array(env.p_cap, float); off, dv = _PA["cam_off"], _PA["cam_dv"]
    try:
        for dz, dy in RELOOK:
            z = p0[2] + dz; s_ = (box["top"] - (z + off[2])) / dv[2]; hit = off + s_ * dv
            env.p_cap = np.array([box["cx"] - hit[0], box["cy"] - hit[1] + dy, z])
            b2, c2, r2 = perceive(env, raised=True); kx, ky = knot_estimate(c2, b2)
            tt = raised_tail_target(np.vstack([c2, r2]), b2, ref_y=ky)
            log(("relook", round(dz, 3), round(dy, 3), "capture", np.round(env.p_cap, 4).tolist(), "tail_found", tt is not None))
            if tt is not None:
                return b2, c2, r2, (kx, ky), tt
    finally:
        env.p_cap = p0
    return None


def wait_touch(env, max_wait=0.6):
    """Touch, skipping the masked release window."""
    t = env.touch(); waited = 0.0
    while any(t[s]["masked"] for s in t) and waited < max_wait:
        env.hold(0.05); waited += 0.05; t = env.touch()
    return t


def fingers_dirty(env, box, reads=4):
    """Pads with ribbon on them (touch) and ribbon points hanging near the pinch (wrist camera). A pad counts only if
    `reads` readings 0.05 s apart all say contact: a single reading's flag also fires on sensor noise alone (on
    dr10_all, 17 of 55 finger checks in one batch flagged pads the simulator had no ribbon on)."""
    t = wait_touch(env); on = {s: bool(t[s]["contact"]) for s in t}
    for _ in range(reads - 1):
        env.hold(0.05); t1 = env.touch()
        on = {s: on[s] and bool(t1[s]["contact"]) for s in on}
    pad = sum(int(v) for v in on.values())
    P = _rib(env, env.wrist_view(), box)
    pin = env.pinch()
    near = (np.linalg.norm(P[:, :2] - pin[:2], axis=1) < 0.025) & (P[:, 2] > box["top"] + 0.010) & (P[:, 2] < pin[2] + 0.02)
    return pad, int(near.sum()), t


def detach(env, t, dist=0.025, dur=0.6):
    """Move the hand horizontally along the touch force on the pads (= away from the ribbon pressing on them)."""
    F = sum(t[s]["F_world"] for s in t if t[s]["contact"])
    if isinstance(F, np.ndarray):
        F = F.copy(); F[2] = 0
        if np.linalg.norm(F) > 1e-6:
            env.move(env.pose[0] + dist * F / np.linalg.norm(F), None, dur)
            return True
    return False


def clean_fingers(env, box, side, log, tries=2):
    pad, hang, t = fingers_dirty(env, box)
    log(("finger_check", "pad_contacts", pad, "hanging_pts", hang, "truth_contacts", _truth(env, "truth_finger_contacts")))
    k = 0
    while pad and k < tries:            # act on real contact only (ribbon standing near the hand is not on it)
        k += 1
        Rc = env.pose[1]; off = env.pad_bottom_offset()
        xo = box["cx"] + side * (box["L"] / 2 + 0.06)
        env.move(np.array([xo, env.pose[0][1], max(env.pose[0][2], box["top"] + off + 0.03)]), Rc, 1.0)
        env.release()
        detach(env, wait_touch(env))
        env.move(env.pose[0] + np.array([0, 0, 0.03]), Rc, 1.2)
        detach(env, wait_touch(env))
        env.hold(0.3, grip=0.0)
        pad, hang, t = fingers_dirty(env, box)
        log(("finger_clean", k, "pad_contacts", pad, "hanging_pts", hang, "truth_contacts", _truth(env, "truth_finger_contacts")))
    return pad, k


def _grasp_point(tt, P, cd=None):
    g, nrm, wd = tt
    g = g + np.array([0, 0, P.grasp_dz_mm * 1e-3]) + P.grasp_dw_mm * 1e-3 * wd / max(np.linalg.norm(wd), 1e-9)
    if cd is not None and P.grasp_dn_mm:
        g = g + P.grasp_dn_mm * 1e-3 * np.asarray(cd, float)
    return g


def _upslope(tt, min_deg=10.0):
    """Horizontal direction in which the tail strip rises (along its length, away from the knot), or None if it lies
    too flat to tell."""
    g, nrm, wd = tt
    L = np.cross(nrm, wd); L = -L if L[2] < 0 else L; n = np.linalg.norm(L)
    Lh = L.copy(); Lh[2] = 0; nh = np.linalg.norm(Lh)
    if n < 1e-9 or nh < 1e-9 or L[2] < np.sin(np.radians(min_deg)) * n:
        return None
    return Lh / nh


def untie(env, box, cloud, log, P=None, raised=None):
    P = P or CapParams()
    kx, ky = knot_estimate(cloud, box)
    log(("knot_estimate", round(kx, 4), round(ky, 4)))
    tt = raised_tail_target(cloud if raised is None else np.vstack([cloud, raised]), box, ref_y=ky)
    if tt is None:
        rl = relook(env, box, log)
        if rl is None:
            log(("untie", "no_raised_tail_seen")); return False
        box, cloud, raised, (kx, ky), tt = rl
    g0, nrm, wd = tt
    cd = nrm.copy(); cd[2] = 0; cd /= np.linalg.norm(cd)            # close along the strip normal (face-on)
    if P.grasp_side:
        up = _upslope(tt)
        if up is not None:                                          # keep the face-on axis, choose its sign
            flip = bool(np.sign(cd @ up) != np.sign(P.grasp_side)); cd = -cd if flip else cd
            log(("grasp_side", float(np.sign(P.grasp_side)), "flipped", flip, "upslope", np.round(up, 2).tolist()))
    g = _grasp_point(tt, P, cd)
    tdir = g0 - np.array([kx, ky, g0[2]]); tdir[2] = 0; tdir /= np.linalg.norm(tdir)
    tdir = R.from_rotvec([0, 0, np.radians(P.pull_yaw_deg)]).as_matrix() @ tdir
    log(("tail_target", np.round(g, 4).tolist(), "height_mm", round((g[2] - box["top"]) * 1e3, 1), "close_dir", np.round(cd, 2).tolist()))
    Rg = env.R_yaw(cd)
    for attempt in range(2):
        env.move(env.pose[0], Rg, 0.5, grip=0.45); env.hold(0.3)
        env.move(g + np.array([0, 0, P.approach_h]), Rg, 1.0)
        env.move(g, Rg, 1.0)
        env.grasp(ramp=P.grasp_ramp_s)
        t = env.touch()
        held = bool(t["left"]["contact"] and t["right"]["contact"] and min(t["left"]["force"], t["right"]["force"]) >= P.hold_min_n)
        log(("tail_grasp", attempt, "held_by_touch", held, "force_N", round(t["left"]["force"], 2), round(t["right"]["force"], 2)))
        if held:
            break
        env.release(); env.move(env.pose[0] + np.array([0, 0, 0.05]), Rg, 0.8)
        if attempt == 1:
            # missed twice: nothing to pull. Go on to clearing the lid (the knot may already be loose: a miss can tug it)
            log(("untie", "not_held_after_retry")); clean_fingers(env, box, -1.0, log); return "not_held"
        box, cloud, rc = perceive(env, raised=True); kx, ky = knot_estimate(cloud, box)
        tt = raised_tail_target(np.vstack([cloud, rc]), box, ref_y=ky)
        if tt is None:
            rl = relook(env, box, log)
            if rl is None:
                # the tail no longer stands up, typically because the miss tugged the knot loose: go on to clearing the
                # lid instead of stopping (which left a loose ribbon on the lid)
                log(("untie", "no_raised_tail_after_miss")); clean_fingers(env, box, -1.0, log); return "no_tail_after_miss"
            box, cloud, rc, (kx, ky), tt = rl
        g = _grasp_point(tt, P, cd)                                # the hand keeps Rg: offset along the same closing axis
    def do_pull(p0, p1, cd):
        """pull out and up; the knot letting go = the ribbon's net pull on the hand (sum of both pads' forces along the
        pull) collapses. Only the part of the pull across the closing direction is used: the pads squeeze with several N
        along it and their gains never match exactly, which leaves a net force along the closing direction of up to
        several N that the knot does not cause (the strip's tension acts in the strip's plane, as pad shear)."""
        u_pull = (p1 - p0) / np.linalg.norm(p1 - p0)
        u_t = u_pull - (u_pull @ cd) * cd; k_t = max(float(u_t @ u_pull), 0.2)   # tension estimate = -F.u_t / (u_t.u_pull)

        def tension(t):
            Fw = t["left"]["F_world"] + t["right"]["F_world"]
            return float(-Fw @ u_t) / k_t, float(-Fw @ u_pull)

        tmax = 0.0; low = 0; rel_t = None; trace = []
        for i in range(1, 41):
            env.move(p0 + (p1 - p0) * i / 40, Rg, P.pull_time_s / 40)
            t = env.touch(); s_ = float(np.linalg.norm(t["left"]["shear"]) + np.linalg.norm(t["right"]["shear"]))
            ten, ten_all = tension(t)
            trace.append((round(float(env.time()), 2), round(s_, 3), round(ten, 3), round(ten_all, 3)))
            if i <= 4 or (t["left"]["n"] + t["right"]["n"]) == 0:      # first 0.2 s: grip settling; no contact: no reading
                continue
            tmax = max(tmax, ten)
            low = low + 1 if (tmax > REL_MIN_N and ten < P.rel_frac * tmax) else 0
            if rel_t is None and low >= 2:
                rel_t = round(float(env.time()), 2)
        for _ in range(10):
            env.hold(0.05); t = env.touch(); ten, ten_all = tension(t)
            trace.append((round(float(env.time()), 2), round(float(np.linalg.norm(t["left"]["shear"]) + np.linalg.norm(t["right"]["shear"])), 3),
                          round(ten, 3), round(ten_all, 3)))
        return rel_t, tmax, trace

    for k_pull in range(max(1, P.pull_tries)):
        p0 = env.pose[0]; p1 = p0 + P.pull_out * tdir + np.array([0, 0, P.pull_up])
        rel_t, tmax, trace = do_pull(p0, p1, cd)
        log(("pull", "release_by_touch_t", rel_t, "peak_tension_N", round(tmax, 3), "truth_release_t", (getattr(env, "knot", None) or {}).get("t")))
        log(("pull_trace", trace))
        if rel_t is not None or k_pull == max(1, P.pull_tries) - 1:
            break
        # no release felt (P.pull_tries > 1). The tail slipped out of the pads during the pull (or the knot held):
        # let go, look again and grasp the raised tail again, then pull again
        t = env.touch()
        held = bool(t["left"]["contact"] and t["right"]["contact"] and min(t["left"]["force"], t["right"]["force"]) >= P.hold_min_n)
        log(("pull_retry", k_pull + 1, "held_by_touch", held))
        env.release(); env.move(env.pose[0] + np.array([0, 0, 0.04]), Rg, 0.8)
        box_, cloud_, rc_ = perceive(env, raised=True); kx, ky = knot_estimate(cloud_, box_)
        tt = raised_tail_target(np.vstack([cloud_, rc_]), box_, ref_y=ky)
        if tt is None:
            rl = relook(env, box_, log)
            if rl is None:
                log(("pull_retry", k_pull + 1, "no_raised_tail")); break
            box_, cloud_, rc_, (kx, ky), tt = rl
        g0, nrm, wd = tt
        cd = nrm.copy(); cd[2] = 0; cd /= np.linalg.norm(cd)
        g = _grasp_point(tt, P, cd); Rg = env.R_yaw(cd)
        tdir = g0 - np.array([kx, ky, g0[2]]); tdir[2] = 0; tdir /= np.linalg.norm(tdir)
        tdir = R.from_rotvec([0, 0, np.radians(P.pull_yaw_deg)]).as_matrix() @ tdir
        env.move(env.pose[0], Rg, 0.5, grip=0.45); env.hold(0.3)
        env.move(g + np.array([0, 0, P.approach_h]), Rg, 1.0)
        env.move(g, Rg, 1.0)
        env.grasp(ramp=P.grasp_ramp_s)
        t = env.touch()
        held = bool(t["left"]["contact"] and t["right"]["contact"] and min(t["left"]["force"], t["right"]["force"]) >= P.hold_min_n)
        log(("tail_grasp", "retry", k_pull + 1, "held_by_touch", held, "force_N", round(t["left"]["force"], 2), round(t["right"]["force"], 2)))
        if not held:
            break
    # lay the tail down beside the box (robot side, -x) and let go
    place = np.array([box["cx"] - box["L"] / 2 - 0.06 + P.place_dx, box["cy"] + 0.06 + P.place_dy, box["top"] + 0.06])
    env.move(place, Rg, 1.5)
    env.move(np.array([place[0], place[1], _table_z() + env.pad_bottom_offset() + 0.02]), Rg, 1.0)
    env.release()
    detach(env, wait_touch(env))
    env.move(env.pose[0] + np.array([0, 0, 0.03]), Rg, 1.2)
    detach(env, wait_touch(env))
    env.move(env.pose[0] + np.array([0, 0, 0.07]), Rg, 0.6)
    clean_fingers(env, box, -1.0, log)
    return True


def strand_axis(Ph):
    """Long axis of a blob's footprint: angle from x in degrees (0 = left-right, 90 = front-back) and elongation."""
    Q = Ph[:, :2] - Ph[:, :2].mean(axis=0)
    w, V = np.linalg.eigh(Q.T @ Q / len(Q))
    v = V[:, 1]
    return float(np.degrees(np.arctan2(abs(v[1]), abs(v[0])))), float(np.sqrt(w[1] / max(w[0], 1e-12)))


def plan_strands(box, cover, cloud, flip_x=False, min_pts=15, alt=0, front=False, bad=()):
    """One push per on-lid strand, ACROSS the strand: a strand pushed along its own length only slides (its ends hang over
    the walls) and comes back. Left-right strands (the band that ran through the bow) go off the hinge-side edge (+y,
    toward the robot), never toward the lip the flip needs; front-back strands go off a side wall (the one they already
    hang over, else the nearer one); compact scraps go off the nearest of those three edges.
    Sweep v2 (defaults: the rule above): `front` lets strands go off the front edge (-y) too, `alt` (rounds without
    progress so far) turns each strand to its next push direction, `bad` directions (lanes the arm could not reach) come
    last."""
    on = cover["on"]
    if len(on) == 0:
        return []
    tr = cKDTree(on[:, :2]); A = tr.sparse_distance_matrix(tr, 0.008)
    nc, lab = connected_components(A, directed=False)
    x0, x1 = box["cx"] - box["L"] / 2, box["cx"] + box["L"] / 2
    y0, y1 = box["cy"] - box["W"] / 2, box["cy"] + box["W"] / 2
    hanging = cloud[cloud[:, 2] < box["top"] - 0.01]
    out = []
    for c in np.argsort(-np.bincount(lab)):
        Ph = on[lab == c]
        if len(Ph) < min_pts:
            continue
        ang, el = strand_axis(Ph)
        m = Ph.mean(axis=0)
        d = {"+y": y1 - m[1], "+x": x1 - m[0], "-x": m[0] - x0}     # distance to each edge a strand may go off
        if front:
            d["-y"] = m[1] - y0
        if el < 1.6:                                       # compact scrap: the nearest edge
            prefs = sorted(d, key=d.get)
        elif ang < 45.0:                                   # left-right strand: the hinge-side edge (v2 front: nearer y edge)
            ys = sorted([k for k in ("+y", "-y") if k in d], key=d.get)
            prefs = ys + sorted([k for k in d if k not in ys], key=d.get)
        else:                                              # front-back strand: a side wall
            yr = (Ph[:, 1].min() - 0.01, Ph[:, 1].max() + 0.01)
            iny = (hanging[:, 1] > yr[0]) & (hanging[:, 1] < yr[1])
            hr = int(((hanging[:, 0] > x1 - 0.005) & iny).sum()); hl = int(((hanging[:, 0] < x0 + 0.005) & iny).sum())
            side = 1.0 if hr > hl else (-1.0 if hl > hr else (1.0 if x1 - m[0] < m[0] - x0 else -1.0))
            xs = ["+x", "-x"] if side > 0 else ["-x", "+x"]
            prefs = xs + sorted([k for k in d if k not in xs], key=d.get)
        if flip_x:
            prefs = [{"+x": "-x", "-x": "+x"}.get(k, k) for k in prefs]
        prefs = [k for k in prefs if k not in bad] + [k for k in prefs if k in bad]
        push = prefs[alt % len(prefs)]
        out.append(dict(pts=Ph, push=push, ang=round(ang, 1), el=round(el, 2)))
    return out


def stroke_lines(box, st, allp, fe, over, pitch=0.030, behind=0.015):
    """Stroke start/end points (xy) for one strand: parallel lines <= `pitch` apart (pad face +-11 mm; the strand drags along between them) over the strand, each
    touching down on bare lid just behind it and ending with the finger front `over` past the lid edge."""
    Ph = st["pts"]; push = st["push"]
    x0, x1 = box["cx"] - box["L"] / 2, box["cx"] + box["L"] / 2
    y0, y1 = box["cy"] - box["W"] / 2, box["cy"] + box["W"] / 2
    a = 0 if push in ("+y", "-y") else 1                   # coordinate the lines are spread along
    b = 1 - a                                              # coordinate the push runs along
    sgn = -1.0 if push in ("-x", "-y") else 1.0
    lo, hi = Ph[:, a].min() + 0.010, Ph[:, a].max() - 0.010
    n = 1 if hi <= lo else int(np.ceil((hi - lo) / pitch - 1e-6)) + 1
    lines = [0.5 * (lo + hi)] if n == 1 else list(np.linspace(lo, hi, n))
    lim = (y0 + 0.006, y1 - 0.006) if b == 1 else (x0 + 0.006, x1 - 0.006)
    end = ((y1 if sgn > 0 else y0) if b == 1 else (x1 if sgn > 0 else x0)) - sgn * fe + sgn * over
    out = []
    for q in lines:
        band = Ph[np.abs(Ph[:, a] - q) < 0.011]
        if len(band) < 5:
            continue
        s = float(np.min(sgn * band[:, b])) * sgn - sgn * behind                # just behind the strand
        for _ in range(6):                                                     # ribbon-free touchdown
            far = allp[:, a] if b == 1 else allp[:, 1]
            nb = allp[:, b]
            if len(allp) == 0 or np.min(np.hypot(far - q, nb - s)) > 0.010 or not (lim[0] <= s - sgn * 0.008 <= lim[1]):
                break
            s -= sgn * 0.008
        s = float(np.clip(s, *lim))
        if sgn * (end - s) < 0.015:
            continue
        p0 = np.array([q, s]) if a == 0 else np.array([s, q]); p1 = np.array([q, end]) if a == 0 else np.array([end, q])
        out.append((p0, p1))
    return out


def lane_recheck(env, box, push, p0, p1, fe, P):
    """Closed-loop sweeps (P.stroke_recheck_min > 0): look again in place (both cameras, the arm where it is, no
    simulated time) and return the stroke for this lane from the ribbon now on the lid: None when fewer than
    stroke_recheck_min points lie within the pad's reach of the lane (the strand was dragged off by earlier strokes),
    else (p0, p1) with the touchdown just behind the strand as it lies now (stroke_lines' rule for one line)."""
    _, cloud = perceive(env, look=False)
    x0, x1 = box["cx"] - box["L"] / 2, box["cx"] + box["L"] / 2
    y0, y1 = box["cy"] - box["W"] / 2, box["cy"] + box["W"] / 2
    onl = cloud[(np.abs(cloud[:, 2] - box["top"]) < 0.008) & (cloud[:, 0] > x0 + 0.003) & (cloud[:, 0] < x1 - 0.003)
                & (cloud[:, 1] > y0 + max(0.003, P.lip_margin)) & (cloud[:, 1] < y1 - 0.003)] if len(cloud) else np.zeros((0, 3))
    a = 0 if push in ("+y", "-y") else 1; b = 1 - a; sgn = -1.0 if push in ("-x", "-y") else 1.0
    q = float(p0[a])
    lane = onl[np.abs(onl[:, a] - q) < 0.011]
    if P.recheck_far_band > 0:                             # ribbon already at the far edge slides off by itself
        far = {"+y": y1, "-y": y0, "+x": x1, "-x": x0}[push]
        lane = lane[sgn * (far - lane[:, b]) > P.recheck_far_band]
    if len(lane) < P.stroke_recheck_min:
        return None, len(lane)
    lines = stroke_lines(box, dict(pts=lane, push=push), onl, fe, P.stroke_over, P.stroke_pitch, P.stroke_behind)
    if not lines:
        return None, len(lane)
    (n0, n1) = min(lines, key=lambda l: abs(float(l[0][a]) - q))
    n0 = n0.copy(); n1 = n1.copy(); n0[a] = q; n1[a] = q          # keep the planned lane, fresh touchdown
    return (n0, n1), len(lane)


def probe_lid(env, box, allp, Rp, z_t, log, f_hit=0.3):
    """Touch the lid with the fingertips at a ribbon-free spot (wrist force, tared). Returns (TCP height at which the
    pad bottom meets the lid, lid top by touch or None). Vision's lid top carries the camera calibration error; strokes
    run 0.65 mm above the touch height. The pad bottom offset is taken here, in the probing pose: it depends on hand
    orientation and finger opening (one taken before the hand turned and closed was 12-13 mm off on dr10_all s5/s8)."""
    x0, x1 = box["cx"] - box["L"] / 2 + 0.015, box["cx"] + box["L"] / 2 - 0.015
    y0, y1 = box["cy"] - box["W"] / 2 + 0.015, box["cy"] + box["W"] / 2 - 0.015
    G = np.array([(x, y) for x in np.linspace(x0, x1, 15) for y in np.linspace(y0, y1, 11)])
    if len(allp):
        dmin = cKDTree(allp[:, :2]).query(G)[0]
        sx, sy = G[int(np.argmax(dmin))]; clear = float(dmin.max())
    else:
        sx, sy = box["cx"], box["cy"]; clear = 1.0
    off = env.pad_bottom_offset(); zv = box["top"] + off   # vision: TCP height with the pad bottom on the lid
    env.move(np.array([sx, sy, z_t + 0.01]), Rp, 0.8)
    hit = None; hit_m = None
    # the lid height is the MEASURED pinch height when the force rises (joint encoders on the real arm), not the
    # commanded one: stepping down, the hand trails its command by ~0.26 mm and the force builds over another ~0.1-0.4
    # mm, so the commanded reading came out 0.4-0.7 mm low. Drake's Panda hid that (its coarse finger box, lower than
    # the pads at the hand's 3 deg tilt, stopped the probe); with pads that lead (the official Panda fingertip geometry) the strokes'
    # 0.65 mm clearance came to ~0 and hard pads dragged on bare lid at 36 N (compat G4c)
    for step, z_from, z_to in ((0.001, zv + 0.004, zv - 0.008), (0.0002, None, None)):
        if z_from is None:                                 # fine pass from just above the coarse hit
            if hit is None:
                break
            z_from, z_to = hit + 0.0015, hit - 0.002; hit = None
        env.move(np.array([sx, sy, z_from]), Rp, 0.3); env.hold(0.1)
        f0 = env.hand_force()[2]
        z = z_from
        while z > z_to:
            z -= step
            env.move(np.array([sx, sy, z]), Rp, 0.05)
            if env.hand_force()[2] - f0 > f_hit:
                hit = z; hit_m = float(env.pinch()[2])
                rb = getattr(env, "rb", None)              # the robot model, if the cell has one (twin, AdapterCell)
                if rb is not None:
                    _PROBE_R["R"] = np.array(rb.target_R, float)
                break
    env.move(np.array([sx, sy, z_t]), Rp, 0.3)
    if hit is not None:
        log(("lid_probe_measured", "cmd", round(hit, 5), "measured", round(hit_m, 5)))
        hit = hit_m
    log(("lid_probe", "spot", [round(float(sx), 3), round(float(sy), 3)], "ribbon_clear_mm", round(clear * 1e3, 1),
         "vision_top", round(box["top"], 4), "touch_top", None if hit is None else round(hit - off, 4)))
    return (zv, None) if hit is None else (hit, hit - off)


def clear_lid(env, box, log, rounds=None, max_strokes=None, max_total=None, P=None):
    P = P or CapParams()
    rounds = P.sweep_rounds if rounds is None else rounds
    max_strokes = P.sweep_max_strokes if max_strokes is None else max_strokes
    max_total = P.sweep_max_total if max_total is None else max_total
    env.push_mode()
    off = env.pad_bottom_offset()
    z_s = box["top"] + 0.00065 + off                       # pad bottom just clear of the lid (replaced by the probe)
    z_t = box["top"] + off + P.transfer_h                  # transfer height between strokes (likewise)
    probed = False
    Rm = {"+y": env.R_yaw([0.0, 1.0, 0]), "+x": env.R_yaw([1.0, 0, 0]), "-x": env.R_yaw([1.0, 0, 0])}
    dirs = {"+y": np.array([0.0, 1.0, 0]), "+x": np.array([1.0, 0, 0]), "-x": np.array([-1.0, 0, 0])}
    env.move(env.pose[0], Rm["+x"], 0.5, grip=0.0)
    n = 0; last_side = -1.0; prev = None; cut_short = False
    for it in range(rounds):
        box_, cloud = perceive(env)
        top_cloud = _rib(env, env.wrist_view(), box)        # top-down view: clean lid edges
        if P.lip_margin > 0:
            ylip = box["cy"] - box["W"] / 2 + P.lip_margin
            top_cloud = top_cloud[top_cloud[:, 1] > ylip] if len(top_cloud) else top_cloud
            cloud = cloud[cloud[:, 1] > ylip] if len(cloud) else cloud
        cov = lid_coverage(top_cloud, box)
        log(("lid_cover", it, "coverage_est", round(cov["coverage"], 3), "lip_pts", cov["lip_pts"], "truth", _truth(env, "truth_lid_cover")))
        _lp = cov["on"][cov["on"][:, 1] < box["cy"] - box["W"] / 2 + 0.025] if len(cov["on"]) else np.zeros((0, 3))
        if len(_lp):                                       # where the lip-band points are (diagnostic)
            log(("lip_pts_where", "x", [round(float(_lp[:, 0].min()), 3), round(float(_lp[:, 0].max()), 3)],
                 "y", [round(float(_lp[:, 1].min()), 3), round(float(_lp[:, 1].max()), 3)],
                 "dz_mm", [round(float((_lp[:, 2] - box["top"]).min()) * 1e3, 1), round(float((_lp[:, 2] - box["top"]).max()) * 1e3, 1)]))
        allp = cloud[np.abs(cloud[:, 2] - box["top"]) < 0.03]
        if not probed:                                     # lid height by touch, once (the flip uses it too)
            env.move(np.array([env.pose[0][0], env.pose[0][1], max(env.pose[0][2], z_t + 0.01)]), Rm["+x"], 0.5)
            zc, top_touch = probe_lid(env, box, allp, Rm["+x"], z_t, log)
            z_s = zc + 0.00065; z_t = zc + P.transfer_h; probed = True
            if top_touch is not None:
                box["top_touch"] = top_touch
        if cov["coverage"] <= (P.sweep_cov_tol or COV_TOL) and cov["lip_pts"] < 5:
            log(("sweep_stop", "clear", round(cov["coverage"], 3), "strokes", n))
            break
        # sweep budget: a round that did not lower the coverage by 0.02 (finger cleaning included) ends the sweeping, as
        # do max_total strokes; the flip has cleared the opening at up to 11 % coverage. One round of 4-8 strokes was
        # enough in 22 of 24 swept episodes; on dra_s1 two more rounds (6 strokes and a finger clean) left 0.109 at 0.115.
        if prev is not None and P.sweep_progress > 0 and cov["coverage"] > prev - P.sweep_progress:
            log(("sweep_stop", "no_progress", round(prev, 3), round(cov["coverage"], 3), "strokes", n)); break
        if n >= max_total:
            log(("sweep_stop", "stroke_budget", round(cov["coverage"], 3), "strokes", n)); break
        prev = cov["coverage"]
        strands = plan_strands(box, cov, cloud)
        plan = []
        for i, st in enumerate(strands):
            log(("strand", it, i, "deg", st["ang"], "elong", st["el"], "pts", len(st["pts"]), "push", st["push"]))
            plan.append(st)
        high = True; done = 0; cut_short = False; cap = min(max_strokes, max_total - n)
        for push in ("+y", "-x", "+x"):                    # one hand orientation per group
            todo = [s for s in plan if s["push"] == push]
            if not todo or done >= cap or cut_short:
                continue
            Rp = Rm[push]; u = dirs[push]
            env.move(np.array([env.pose[0][0], env.pose[0][1], max(env.pose[0][2], z_t + 0.01)]), Rp, 0.5)
            fe = env.front_extent(u)
            lines = [ln for s in todo for ln in stroke_lines(box, s, allp, fe, P.stroke_over, P.stroke_pitch, P.stroke_behind)]
            lines.sort(key=lambda l: l[0][0] if push == "+y" else l[0][1], reverse=bool(P.stroke_desc))
            first = True
            for p0, p1 in lines[:cap - done]:
                if P.stroke_recheck_min > 0 and not first:
                    re_, npts = lane_recheck(env, box, push, p0, p1, fe, P)
                    if re_ is None:
                        log(("stroke_skip", push, "lane", round(float(p0[0] if push == "+y" else p0[1]), 3), "pts", npts))
                        continue
                    p0, p1 = re_
                first = False
                if high:
                    env.move(np.array([p0[0], p0[1], z_t + 0.01]), Rp, 1.0)
                else:
                    env.move(np.array([p0[0], p0[1], z_t]), Rp, 0.6)
                env.move(np.array([p0[0], p0[1], z_s]), Rp, 0.4)
                env.push_mode(hard=True)                   # simulator contact for the stroke itself (see push_mode)
                k_ = max(2, int(np.linalg.norm(p1 - p0) / 0.008))
                F0 = env.hand_force(); stop = None
                for i in range(1, k_ + 1):
                    if P.stroke_fmax <= 0:
                        q = p0 + (p1 - p0) * i / k_
                        env.move(np.array([q[0], q[1], z_s]), Rp, P.stroke_seg_s); continue
                    # force-limited: each segment in two halves (same path and timing: a segment is two 0.05 s steps),
                    # the wrist F/T read after each. Resistance builds up as the strand piles against the leading pad
                    # (0.2 -> 1 -> 2-5 N over a stroke on dra_s4/s5/s8); pushed on with the near-rigid pad contact,
                    # the pile ends up in a state the simulator cannot resolve (CCD stalled, ribbon frozen while the
                    # hand moves on into it: 2.6 mm pad penetration). Stopping at 1 N: no stall, <= 0.6 mm.
                    for a in (i - 0.5, i):
                        q = p0 + (p1 - p0) * a / k_
                        env.move(np.array([q[0], q[1], z_s]), Rp, P.stroke_seg_s / 2)
                        res = float(-(env.hand_force() - F0) @ u)
                        if res > P.stroke_fmax:
                            stop = [round(a / k_, 2), round(res, 2)]; break
                    if stop:
                        break
                env.move(env.pose[0] - 0.012 * u + np.array([0, 0, 0.004]), Rp, 0.3)   # back off, then lift clear
                if P.stroke_fmax <= 0:
                    env.push_mode()
                env.move(np.array([env.pose[0][0], env.pose[0][1], z_t]), Rp, 0.3)
                if P.stroke_fmax > 0:                      # the stroke contact through the lift as well: switching to
                    env.push_mode()                        # the soft contact before it let the pile sink 2.5 mm (dra_s4)
                n += 1; done += 1; high = False
                if push != "+y":
                    last_side = 1.0 if push == "+x" else -1.0
                log(("stroke", n, "push", push, "from", [round(float(v), 3) for v in p0], "to", [round(float(v), 3) for v in p1],
                     "stop", stop))
                pad, hang, _ = fingers_dirty(env, box)
                if pad and clean_fingers(env, box, last_side, log)[1]:
                    # shaking ribbon off the fingers out beside the box often drags that strand off the lid too: the
                    # plan is stale, look again before pushing on (only if a clean was needed: the second, settled
                    # touch reading in clean_fingers can find the fingers clean after all)
                    env.move(env.pose[0], Rp, 0.5, grip=0.0)
                    high = True; cut_short = True
                    log(("sweep_replan", "after_finger_clean", n))
                    break
    return last_side


def flip_lid(env, box, log, P=None):
    P = P or CapParams(); pitch = P.flip_pitch_deg
    getattr(env, "prepare_flip", lambda: None)()        # simulator hook (lid model swap); none on a real cell
    # lid height: the touch probe's, not the camera's (a few mm of camera calibration error put the fingers above the
    # lip and the pinch slips during the swing). PROBE_SINK: with calibrated cameras the probe reads 0.7 mm under the
    # camera's lid top on every scene measured (11 of 11); the lip offsets below were tuned on the camera's value.
    top = box["top_touch"] + PROBE_SINK if "top_touch" in box else box["top"]
    log(("flip_lid_height", "vision", round(box["top"], 4), "used", round(top, 4)))
    hinge = np.array([box["cx"], box["cy"] + box["W"] / 2, top - 0.0016])
    lip = np.array([box["cx"], box["cy"] - box["W"] / 2, top - 0.0008])
    Rp = R.from_rotvec([np.radians(pitch), 0, 0]).as_matrix() @ env.R_cap
    app = Rp[:, 2]
    Rl = R.from_rotvec(np.radians(90) * app).as_matrix() @ Rp
    over = np.array([box["cx"], box["cy"], top + 0.14])
    env.move(over, env.pose[1], 1.0); env.move(over, Rl, 1.2, grip=0.3)
    pre = lip - 0.06 * app
    env.move(pre + np.array([0, 0, 0.05]), Rl, 1.0); env.move(pre, Rl, 0.8)
    # touch-guarded approach to the lip
    hit = False
    for k in range(80):
        env.move(env.pose[0] + 0.001 * app, Rl, 0.05)
        t = env.touch()
        if t["left"]["force"] + t["right"]["force"] > 0.8:
            hit = True; break
    env.hold(1.0, grip=0.0)
    t = env.touch(); log(("lip_grasp", "touch_hit", hit, "pad_contacts", int(t["left"]["contact"]) + int(t["right"]["contact"])))
    p0, R0 = env.pose
    for th in np.linspace(0, np.radians(P.flip_angle_deg), 30)[1:]:
        Rx = R.from_rotvec([-th, 0, 0]).as_matrix()
        env.move(hinge + Rx @ (p0 - hinge), Rx @ R0, P.flip_step_s)
    env.hold(0.5, grip=0.8)
    env.move(env.pose[0] + np.array([0, 0, 0.05]), env.pose[1], 0.8)
    env.hold(1.0)


def unbox(env, log, ckpt=None, stop_after=None, params=None, percept="hsv", flip=False):
    """percept: "hsv" the tuned colour masks of the nominal pink-on-purple scene (bit-identical to the validated
    program); "any" colour-agnostic perception (perception.any_colour)."""
    global _PA
    _PA = dict(cm=None) if percept == "any" else None
    _PROBE_R.clear()
    P = params or CapParams()
    if P != CapParams():
        log(("cap_params", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(P).items() if v != getattr(CapParams(), k)}))
    if _PA is None:
        box, cloud, rc = perceive(env, raised=True)
    else:
        env, box, cloud, rc = enter_box_frame(env, log)
    log(("box", {k: round(v, 4) if isinstance(v, float) else v for k, v in box.items()}))
    if _PA is not None:
        log(("percept_any_calib", _PA["calib"]))
    if getattr(env, "stage", "tied") == "tied":          # a resumed simulation may start past the untie
        r = untie(env, box, cloud, log, P, raised=rc)
        if not r:
            return False
        if ckpt:
            env.checkpoint(ckpt)
        if stop_after == "untie":
            return True
    if P.sweep_v2:                                         # the opt-in sweep variant (giftbox.program.sweep_v2)
        from giftbox.program import sweep_v2
        if flip and P.sweep_front:                         # the flip needs the front edge free of ribbon
            P = replace(P, sweep_front=False); log(("sweep_front", "off", "flip follows"))
        side = sweep_v2.clear_lid_v2(env, box, log, P=P)
    else:
        side = clear_lid(env, box, log, P=P)
    if stop_after == "clear":
        return True
    clean_fingers(env, box, side, log)
    if flip:
        flip_lid(env, box, log, P)
    return True
