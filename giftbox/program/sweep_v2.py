"""Lid sweep v2: an opt-in variant of the release program's lid sweep (giftbox.program.unbox.clear_lid).

Switch it on with CapParams(sweep_v2=True), a scene's "policy": {"sweep_v2": true}, or `SWEEP=v2 gyre-ribbon run ...` /
`SWEEP=v2 gyre-ribbon batch ...`. Off (the default), the program is the release program, unchanged.

What changes (each a CapParams switch; the release sweep's failures they answer, from 37 arm and 18 G1 + Sharpa
episodes that needed sweeping in the video runs):
  1 no early give-up: a round without progress turns every strand to its next push direction (nearest edges first);
    the sweep ends when the lid is clear, after 4 rounds without progress, or on the round / stroke / time budget
    (sweep_rounds_v2, sweep_total_v2, sweep_t_end). The release sweep stops at the first round without progress,
    often after 1-3 strokes (the most common failure on the arms);
  2 sweep_confirm: a lid seen clear is looked at again from a second wrist pose (5 cm higher, 4 cm toward the robot)
    and ribbon seen there keeps the sweep going (camera said clear while > 12 % was covered: 5 arm, 5 G1 episodes);
  3 sweep_front: strands may also go off the front edge (-y), each off its nearest edge (the release program keeps
    the front clear for the lid flip; with unbox(flip=True) this switch is turned off);
  4 stroke_restarts: a stroke stopped by resistance (stroke_fmax) before 85 % of its line starts again 1 cm behind
    where it stopped;
  5 reach_check: each stroke's arm rotation is planned along it before it starts, every 2 cm, the previous rotation if
    the IK can follow it, else the least turn (<= 30 deg) that it can, every IK step checked, and the plan is held
    while it runs (Robot.R_plan_ref). The release sweep lets the arm choose its rotation every 50 ms segment; on
    G1 + Sharpa that choice flipped and the hand froze mid-stroke (18 strokes in 5 episodes). Lanes without a plan are
    skipped; a direction with 2 such lanes goes last.
A sixth idea, the open hand as a broom, is not here (the Sharpa model has one pinch actuator); the candidate
rotations include the closed fingertips side by side across the push instead.

Status: from the same initial states, G1 + Sharpa cleared 11.2 % -> 0 and 13.2 % -> 0 with v2 where the release
sweep left 8.4 % and 6.7 % with frozen strokes (video runs, n = 2). See docs/sweep_v2.md for the arms.

Needs a cell with a robot model (`rb`, giftbox.sim.robot.Robot): the twin (GiftEnv) and AdapterCell have one; on
other cells reach_check is turned off."""
import itertools
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

import giftbox.program.unbox as U
from giftbox.perception.colour import lid_coverage
from giftbox.program.frames import FrameEnv


def _hold(rb, Rw):
    """Hold the arm rotation Rw through the next moves (None: the arm's own choice again)."""
    if rb is not None:
        rb.R_plan_ref = Rw


_AX26 = [np.array(v, float) / np.linalg.norm(v) for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]   # turn axes


def _track_line(ik, p0, R0, p1, R1, q, transit=False):
    """giftbox.evaluate.compat.track (Robot.move's IK steps and acceptance) without the branch switch: on the lid the arm must
    follow the line; in the air (transit) it may switch branch as Robot.move does. (ok, q)."""
    ang = np.linalg.norm(R.from_matrix(R1 @ R0.T).as_rotvec())
    n = int(max(1, np.ceil(np.linalg.norm(p1 - p0) / 0.01), np.ceil(np.degrees(ang) / 5.0)))
    sl = Slerp([0, 1], R.from_matrix(np.stack([R0, R1])))
    for k in range(1, n + 1):
        a = k / n
        q_new, ok, pe, re_ = ik.solve(p0 + a * (p1 - p0), sl([a]).as_matrix()[0], q)
        if not (ok or (pe < 5e-4 and re_ < 5e-3 and np.abs(q_new - q).max() < 0.35)):
            if transit and hasattr(ik, "solve_global"):
                qg = ik.solve_global(p1, R1, q)
                if qg is not None:
                    return True, qg
            return False, q
        q = q_new
    return True, q


def _depth(rb, Rw):
    """How far the hand's lowest collision point lies under the pinch with the arm rotation Rw (Robot.pad_lift's
    geometry, the fingers as they are now)."""
    return float(np.max(-_hand_offsets(rb, Rw)[:, 2]))


def _hand_offsets(rb, Rw):
    """The hand's collision points relative to the pinch (base frame) if the arm had rotation Rw (fingers as now)."""
    rb.pad_lift(Rw, Rw)                                    # builds the hand-point cache
    Rs = rb.d.site_xmat[rb.site].reshape(3, 3); pin = rb.pinch()
    L = np.vstack([(rb.d.geom_xpos[g] + V @ rb.d.geom_xmat[g].reshape(3, 3).T - pin) @ Rs for g, V in rb._hand_pts])
    return L @ np.asarray(Rw).T


def _rot_cands(Rp_w, tmax=45.0):
    """Arm rotations to try for a stroke, in robots.least_rotation's order: straight down with the planned closing
    direction, the planned rotation itself (on G1 it carries the capture tilt), the planned rotation turned by 5..tmax
    deg about 26 axes of the hand frame (least turn first); then straight down turned 180 deg about the vertical and
    +-90 deg (the closed fingertips side by side across the push: a wider front). (Tilting only the straight-down
    rotation reached 3 of 14 test lanes on G1 + Sharpa: it needs 30-75 deg off vertical over the far half of the lid.)"""
    Rp_w = np.asarray(Rp_w, float)
    y = Rp_w[:, 1].copy(); y[2] = 0.0; y /= max(np.linalg.norm(y), 1e-9)
    z = np.array([0.0, 0.0, -1.0]); Rv = np.stack([np.cross(y, z), y, z], axis=1)
    out = [Rv, Rp_w]
    for t in np.arange(5.0, tmax + 1e-6, 5.0):
        out += [Rp_w @ R.from_rotvec(np.radians(t) * a).as_matrix() for a in _AX26]
    out += [R.from_rotvec([0, 0, a_]).as_matrix() @ Rv for a_ in (np.pi, np.pi / 2, -np.pi / 2)]
    return out


def _frames(env):
    """The frames between this environment and the simulator world, outermost first (FrameEnv can be nested: the box
    frame inside the robot base frame)."""
    out = []; e = env
    while isinstance(e, FrameEnv):
        out.append(e._F); e = e._env
    return out


def _p_world(env, p):
    for F in _frames(env):
        p = F.to_parent(p)
    return np.asarray(p, float)


def _R_world(env, Rm):
    for F in _frames(env):
        Rm = F.rot_to_parent(Rm)
    return np.asarray(Rm, float)


def _R_local(env, Rw):
    for F in reversed(_frames(env)):
        Rw = F.rot_from_parent(Rw)
    return np.asarray(Rw, float)


def _near_rots(Rr, tmax=30.0):
    Rr = np.asarray(Rr, float)
    return [Rr @ R.from_rotvec(np.radians(t) * a).as_matrix() for t in np.arange(5.0, tmax + 1e-6, 5.0) for a in _AX26]


def _sync_target(rb):
    """Set the robot's commanded pinch pose to where the pinch actually is. Robot.move keeps its target even when the IK
    failed and the arm held (a hover the arm did not reach): the next move would interpolate from a pose the arm is not
    at, seeded from joints that belong elsewhere."""
    rb.target_p = rb.d.site_xpos[rb.site].copy(); rb.target_R = rb.d.site_xmat[rb.site].reshape(3, 3).copy(); rb._lift = 0.0


def _plan_stroke(env, p0, p1, u, z_s, z_t, fe=None, step=0.02, Rp=None):
    """Plan one stroke from where the hand is now (over the touchdown, moved there by the arm's own rotation choice):
    the arm rotation at the touchdown and every `step` along the line, each the previous one if the IK can follow it
    there from the previous joints, else the least turn from it (5..30 deg about 26 axes of the hand frame) that it can,
    then the back-off and lift with the last one. The rotation changes gradually and every IK step of the stroke is
    checked, so the hand cannot freeze on the lid (the release program re-chose the rotation every 50 ms segment: on G1
    it flipped between straight down and tilted and the IK failed; a single rotation held for the whole stroke reached
    3 of 14 test lanes: the far half of the lid needs the hand to tilt as it goes). Heights: the stroke heights come from
    the lid probe (another rotation), so each point gets the difference in the hand's lowest point (dz).
    Returns dict(a: line fractions, R: base-frame rotations, dz, p1: end) or (None, waypoint index that failed)."""
    rb = env.rb; ik = rb.ik
    tcp = np.zeros(3) if getattr(env, "tcp", None) is None else np.asarray(env.tcp, float)
    W = lambda p: _p_world(env, np.asarray(p, float)) + tcp
    d0 = _depth(rb, U._PROBE_R["R"]) if "R" in U._PROBE_R else None
    dzf = lambda Rw: _depth(rb, Rw) - d0 if d0 is not None else 0.0
    env.pinch()                                            # the robot model at the measured joints (AdapterCell)
    _sync_target(rb)
    q = rb.q.copy(); pp = np.array(rb.target_p, float); Rr = np.array(rb.target_R, float)
    u = np.asarray(u, float)
    first = [Rr] + _near_rots(Rr, 45.0) + (_rot_cands(_R_world(env, Rp)) if Rp is not None else [])
    # the line end as planned (front extent at the hover, stroke_over_v2 past the edge). Correcting it by the change of
    # the front extent with the rotation moved the ends 18-20 cm (mesh vertices vs the box corners front_extent uses)
    p0 = np.asarray(p0, float); p1c = np.asarray(p1, float)
    n = max(2, int(np.ceil(np.linalg.norm(p1c - p0) / step)))
    A = [0.0] + [k / n for k in range(1, n + 1)]
    Rs, dzs = [], []
    for k, a in enumerate(A):
        xy = p0 + (p1c - p0) * a; found = False
        for Rw in (first if k == 0 else [Rr] + _near_rots(Rr)):
            dz = dzf(Rw); pw = W([xy[0], xy[1], z_s + dz])
            ok, q2 = _track_line(ik, pp, Rr, pw, Rw, q)
            if ok:
                found = True; break
        if not found:
            return None, k
        Rs.append(Rw); dzs.append(dz); q = q2; pp = pw; Rr = Rw
    back = p1c - 0.012 * u[:2]
    for zz in (z_s + dzs[-1] + 0.004, z_t + dzs[-1]):
        ok, q = _track_line(ik, pp, Rr, W([back[0], back[1], zz]), Rr, q, transit=True)
        if not ok:
            return None, len(A)
        pp = W([back[0], back[1], zz])
    return dict(a=A, R=Rs, dz=dzs, p1=p1c, p0=p0), None


def _plan_at(plan, a):
    """Rotation (base frame) and height correction at line fraction a (piecewise slerp / linear between waypoints)."""
    A = plan["a"]; a = min(max(a, 0.0), 1.0)
    k = max(1, int(np.searchsorted(A, a, side="left")))
    k = min(k, len(A) - 1); a0, a1 = A[k - 1], A[k]; w = 0.0 if a1 <= a0 else (a - a0) / (a1 - a0)
    Rk = Slerp([0, 1], R.from_matrix(np.stack([plan["R"][k - 1], plan["R"][k]])))([w]).as_matrix()[0]
    return Rk, plan["dz"][k - 1] + w * (plan["dz"][k] - plan["dz"][k - 1])


def _push_plan(env, plan, z_s, z_t, u, P, a_start=0.0, hover=False):
    """Execute a planned stroke from line fraction a_start with the planned rotations held (Robot.R_plan_ref): (hover
    over the start, if a restart), down, force-limited push to the end, back off, lift. Returns the stop
    ([fraction of the whole line, resistance N]) or None."""
    rb = env.rb; p0, p1 = plan["p0"], plan["p1"]; u = np.asarray(u, float)
    def go(a, z_rel, dur):
        Rw, dz = _plan_at(plan, a); rb.R_plan_ref = Rw; xy = p0 + (p1 - p0) * a
        env.move(np.array([xy[0], xy[1], z_rel + dz]), _R_local(env, Rw), dur)
    if hover:
        go(a_start, z_t, 0.4)
    go(a_start, z_s, 0.4)
    env.push_mode(hard=True)
    L = float(np.linalg.norm(p1 - p0)); k_ = max(2, int(L * (1.0 - a_start) / 0.008))
    F0 = env.hand_force(); stop = None
    for i in range(1, k_ + 1):
        if P.stroke_fmax <= 0:
            go(a_start + (1.0 - a_start) * i / k_, z_s, P.stroke_seg_s); continue
        for h in (i - 0.5, i):
            a = a_start + (1.0 - a_start) * h / k_
            go(a, z_s, P.stroke_seg_s / 2)
            res = float(-(env.hand_force() - F0) @ u)
            if res > P.stroke_fmax:
                stop = [round(a, 2), round(res, 2)]; break
        if stop:
            break
    Rw = rb.R_plan_ref
    env.move(env.pose[0] - 0.012 * u + np.array([0, 0, 0.004]), _R_local(env, Rw), 0.3)
    if P.stroke_fmax <= 0:
        env.push_mode()
    env.move(np.array([env.pose[0][0], env.pose[0][1], z_t + plan["dz"][-1]]), _R_local(env, Rw), 0.3)
    if P.stroke_fmax > 0:
        env.push_mode()
    return stop


def _push_line(env, p0, p1, z_hov, z_s, z_t, Rp, u, P, hov_s):
    """One stroke as clear_lid makes it: over the touchdown, down, force-limited push, back off, lift. Returns the
    stop ([fraction of the line, resistance N]) or None."""
    env.move(np.array([p0[0], p0[1], z_hov]), Rp, hov_s)
    env.move(np.array([p0[0], p0[1], z_s]), Rp, 0.4)
    env.push_mode(hard=True)
    k_ = max(2, int(np.linalg.norm(p1 - p0) / 0.008))
    F0 = env.hand_force(); stop = None
    for i in range(1, k_ + 1):
        if P.stroke_fmax <= 0:
            q = p0 + (p1 - p0) * i / k_
            env.move(np.array([q[0], q[1], z_s]), Rp, P.stroke_seg_s); continue
        for a in (i - 0.5, i):
            q = p0 + (p1 - p0) * a / k_
            env.move(np.array([q[0], q[1], z_s]), Rp, P.stroke_seg_s / 2)
            res = float(-(env.hand_force() - F0) @ u)
            if res > P.stroke_fmax:
                stop = [round(a / k_, 2), round(res, 2)]; break
        if stop:
            break
    env.move(env.pose[0] - 0.012 * u + np.array([0, 0, 0.004]), Rp, 0.3)
    if P.stroke_fmax <= 0:
        env.push_mode()
    env.move(np.array([env.pose[0][0], env.pose[0][1], z_t]), Rp, 0.3)
    if P.stroke_fmax > 0:
        env.push_mode()
    return stop


def _confirm_look(env, box, dz=0.05, dy=0.04):
    """A second look at the lid from the wrist camera 5 cm higher and 4 cm toward the robot, its axis re-aimed through
    the box centre at lid height (relook's geometry; percept "any" only). (coverage, cloud, top cloud) or None."""
    if U._PA is None or "cam_off" not in U._PA:
        return None
    p0 = np.array(env.p_cap, float); off, dv = U._PA["cam_off"], U._PA["cam_dv"]
    z = p0[2] + dz; s_ = (box["top"] - (z + off[2])) / dv[2]; hit = off + s_ * dv
    try:
        env.p_cap = np.array([box["cx"] - hit[0], box["cy"] - hit[1] + dy, z])
        _, cloud2 = U.perceive(env)
        top2 = U._rib(env, env.wrist_view(), box)
    finally:
        env.p_cap = p0
    return lid_coverage(top2, box), cloud2, top2


def clear_lid_v2(env, box, log, P=None):
    """The lid sweep, v2 (see the module doc for what changes against unbox.clear_lid). Returns the side the last
    stroke pushed toward (-1 / +1 along x), as clear_lid does."""
    P = P or U.CapParams()
    rb = getattr(env, "rb", None)
    if rb is None and P.reach_check:                       # a cell without a robot model: no stroke planning
        P = replace(P, reach_check=False); log(("reach_check", "off", "the cell has no robot model"))
    t_end = P.sweep_t_end if P.sweep_t_end > 0 else 1e9
    now = env.time
    env.push_mode()
    off = env.pad_bottom_offset()
    z_s = box["top"] + 0.00065 + off
    z_t = box["top"] + off + P.transfer_h
    probed = False
    Ry, Rx = env.R_yaw([0.0, 1.0, 0]), env.R_yaw([1.0, 0, 0])
    Rm = {"+y": Ry, "-y": Ry, "+x": Rx, "-x": Rx}
    dirs = {"+y": np.array([0.0, 1.0, 0]), "-y": np.array([0.0, -1.0, 0]), "+x": np.array([1.0, 0, 0]), "-x": np.array([-1.0, 0, 0])}
    env.move(env.pose[0], Rm["+x"], 0.5, grip=0.0)
    n = 0; last_side = -1.0; prev = None; alt = 0; bad = {}
    tol = P.sweep_cov_tol or U.COV_TOL
    try:
        for it in range(P.sweep_rounds_v2):
            _hold(rb, None)                                # looks and the probe: the arm's own rotation choice
            box_, cloud = U.perceive(env)
            top = U._rib(env, env.wrist_view(), box)
            cov = lid_coverage(top, box)
            log(("lid_cover", it, "coverage_est", round(cov["coverage"], 3), "lip_pts", cov["lip_pts"], "truth", U._truth(env, "truth_lid_cover")))
            allp = cloud[np.abs(cloud[:, 2] - box["top"]) < 0.03]
            if not probed:
                env.move(np.array([env.pose[0][0], env.pose[0][1], max(env.pose[0][2], z_t + 0.01)]), Rm["+x"], 0.5)
                zc, top_touch = U.probe_lid(env, box, allp, Rm["+x"], z_t, log)
                z_s = zc + 0.00065; z_t = zc + P.transfer_h; probed = True
                if top_touch is not None:
                    box["top_touch"] = top_touch
            ok_c = lambda c: c["coverage"] <= tol and (P.sweep_front or c["lip_pts"] < 5)
            clear = ok_c(cov)
            if clear and P.sweep_confirm:
                r2 = _confirm_look(env, box)
                if r2 is not None:
                    cov2, cloud2, top2 = r2
                    log(("lid_confirm", it, "coverage_est", round(cov2["coverage"], 3), "lip_pts", cov2["lip_pts"], "truth", U._truth(env, "truth_lid_cover")))
                    if not ok_c(cov2):                     # plan from both looks
                        clear = False
                        cloud = np.vstack([cloud, cloud2]) if len(cloud2) else cloud
                        top = np.vstack([top, top2]) if len(top2) else top
                        cov = lid_coverage(top, box); allp = cloud[np.abs(cloud[:, 2] - box["top"]) < 0.03]
            if clear:
                log(("sweep_stop", "clear", round(cov["coverage"], 3), "strokes", n)); break
            if now() > t_end:
                log(("sweep_stop", "time_budget", round(cov["coverage"], 3), "strokes", n)); break
            if prev is not None and P.sweep_progress > 0 and cov["coverage"] > prev - P.sweep_progress:
                alt += 1
                log(("sweep_alt", alt, round(prev, 3), round(cov["coverage"], 3)))
                if alt >= 4:
                    log(("sweep_stop", "no_progress_all_dirs", round(cov["coverage"], 3), "strokes", n)); break
            if n >= P.sweep_total_v2:
                log(("sweep_stop", "stroke_budget", round(cov["coverage"], 3), "strokes", n)); break
            prev = cov["coverage"]
            strands = U.plan_strands(box, cov, cloud, alt=alt, front=P.sweep_front, bad={k for k, v in bad.items() if v >= 2})
            for i, st in enumerate(strands):
                log(("strand", it, i, "deg", st["ang"], "elong", st["el"], "pts", len(st["pts"]), "push", st["push"]))
            high = True; done = 0; cut_short = False; cap = min(P.sweep_max_strokes, P.sweep_total_v2 - n)
            for push in ("+y", "-y", "-x", "+x"):
                todo = [s for s in strands if s["push"] == push]
                if not todo or done >= cap or cut_short or now() > t_end:
                    continue
                u = dirs[push]; fe = env.front_extent(u)
                lines = [ln for s in todo for ln in U.stroke_lines(box, s, allp, fe, P.stroke_over_v2, P.stroke_pitch, P.stroke_behind)]
                lines.sort(key=lambda l: l[0][0] if push in ("+y", "-y") else l[0][1], reverse=bool(P.stroke_desc))
                first = True
                for p0, p1 in lines[:cap - done]:
                    if now() > t_end:
                        break
                    lane = round(float(p0[0] if push in ("+y", "-y") else p0[1]), 3)
                    if P.stroke_recheck_min > 0 and not first:
                        re_, npts = U.lane_recheck(env, box, push, p0, p1, fe, replace(P, stroke_over=P.stroke_over_v2))
                        if re_ is None:
                            log(("stroke_skip", push, "lane", lane, "pts", npts))
                            continue
                        p0, p1 = re_
                    first = False
                    z_hov = z_t + (0.01 if high else 0.0); tilt = None; k_r = 0
                    if P.reach_check:
                        _hold(rb, None)                    # in the air: the arm's own rotation choice
                        env.move(np.array([p0[0], p0[1], z_hov]), Rm[push], 1.0 if high else 0.6)
                        plan, kfail = _plan_stroke(env, p0, p1, u, z_s, z_t, fe=fe, Rp=Rm[push])
                        if plan is None:
                            bad[push] = bad.get(push, 0) + 1; high = False
                            log(("stroke_unreach", push, "lane", lane, "waypoint", kfail))
                            continue
                        p1 = plan["p1"]
                        tl = [float(np.degrees(np.arccos(np.clip(-Rw_[2, 2], -1, 1)))) for Rw_ in plan["R"]]
                        tilt = [round(min(tl), 1), round(max(tl), 1)]
                        stop = _push_plan(env, plan, z_s, z_t, u, P)
                        while stop is not None and stop[0] < 0.85 and k_r < P.stroke_restarts and now() <= t_end:
                            k_r += 1
                            a_r = max(0.0, stop[0] - 0.010 / max(float(np.linalg.norm(plan["p1"] - plan["p0"])), 1e-3))
                            log(("stroke_restart", n + 1, k_r, "stop", stop, "from", round(a_r, 2)))
                            stop = _push_plan(env, plan, z_s, z_t, u, P, a_start=a_r, hover=True)
                    else:
                        stop = _push_line(env, p0, p1, z_hov, z_s, z_t, Rm[push], u, P, 1.0 if high else 0.6)
                        a0 = p0
                        while stop is not None and stop[0] < 0.85 and k_r < P.stroke_restarts and now() <= t_end:
                            k_r += 1
                            a0 = a0 + (p1 - a0) * stop[0] - 0.010 * u[:2]
                            log(("stroke_restart", n + 1, k_r, "stop", stop, "from", [round(float(v), 3) for v in a0]))
                            stop = _push_line(env, a0, p1, z_t, z_s, z_t, Rm[push], u, P, 0.4)
                    n += 1; done += 1; high = False
                    if push in ("+x", "-x"):
                        last_side = 1.0 if push == "+x" else -1.0
                    log(("stroke", n, "push", push, "from", [round(float(v), 3) for v in p0], "to", [round(float(v), 3) for v in p1],
                         "stop", stop, "tilt", tilt, "restarts", k_r))
                    pad, hang, _ = U.fingers_dirty(env, box)
                    if pad:
                        _hold(rb, None)
                        if U.clean_fingers(env, box, last_side, log)[1]:
                            env.move(env.pose[0], Rm[push], 0.5, grip=0.0)
                            high = True; cut_short = True
                            log(("sweep_replan", "after_finger_clean", n))
                            break
        else:                                              # rounds used up: one more look, so the log ends on the lid
            _hold(rb, None)
            _, cloud = U.perceive(env); cov = lid_coverage(U._rib(env, env.wrist_view(), box), box)
            log(("lid_cover", P.sweep_rounds_v2, "coverage_est", round(cov["coverage"], 3), "lip_pts", cov["lip_pts"], "truth", U._truth(env, "truth_lid_cover")))
            log(("sweep_stop", "rounds", round(cov["coverage"], 3), "strokes", n))
    finally:
        _hold(rb, None)
    return last_side

