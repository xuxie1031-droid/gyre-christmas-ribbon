"""Compatibility check of an arm + gripper + wrist camera for the gift-box program, before anything moves: static and
kinematic gates in the twin cell (no ribbon simulation). One JSON report with pass/fail and margins per gate.

Gates
  G1 capture   the capture pose (pinch at the cell's capture pose: same camera view as the reference arm) is reachable,
               with a joint-limit margin
  G1b follow   the servos move the arm as commanded: from the capture configuration, the first moves of a tail grasp
               in free space (turn, above the grasp point, down to it); after each, the pinch is within 1 mm of the
               command once settled (a joint held by a contact or at its effort limit leaves the hand centimetres off)
  G2 reach     the program's waypoints, as a sequence the IK follows from the capture configuration, for box placements
               drawn from a randomization envelope (box size and position, robot base pose): tail grasps round the lid
               at any closing direction, the pull, the lay-down beside the box, the lid probes, the lid flip
  G3 gripper   opening, closed gap (the pads must meet: the ribbon is ~1 mm thick); the squeeze itself is judged in the
               closed-loop acceptance runs (held_by_touch, pad forces)
  G3b strip    the gripper closes on a rigid 29 x 1 mm strip (the widest ribbon) at the pinch, free to slide along the
               closing direction: both sides' pads must touch it (a finger whose collision geometry reaches past its
               pad into the jaw gap holds the ribbon with the pads open; urdf_import finger_collision "pads")
  G4 fingertip closed, the pads cover the pinch height +-3 mm (the strip is squeezed there); the hand is <= 60 mm wide
               near the fingertips (it passes between tails). Reported, not gated: how far the hand reaches below the
               pinch at the approach opening (reference arm: 16 mm); whether it then touches the box is seen in the
               closed-loop acceptance (penetration checks), not here
  G4b closing  tail grasps made as the program makes them (descent, ramp, squeeze) next to a stand-in of the closed
               box, at the tail positions the validated runs found: the pads must end <= 2 mm apart with the pinch
               not held up > 3 mm by the lid, on >= 90 % (a finger meeting the lid edge leaves the hand open)
  G4c strokes  the lid probe and sweep strokes as the program makes them, on the bare lid of the box stand-in: the
               probe must find the lid (reference arm: 0.7 mm under the pads' lid height); on every stroke only the
               pads touch the lid, <= 0.5 mm deep, with no IK failure (a hand part below the pads, a tilted hand's
               finger edge or a wrist at its joint limit drags on the lid). The resistance is reported: strokes graze
               the lid by design
  G5 cameras   the box (largest of the envelope) inside the wrist camera's image at the capture pose, with margin,
               and >= 90 % of its lid unoccluded (ray casts) from the wrist and the scene camera; the arm or its mount
               in either view where the program looks for the raised tail (in front of the box, 8-60 mm above the lid)
               needs the robot self-filter (RobotSpec.self_filter; the SO-101's pedestal face was taken for the tail);
               the cell's lighting is the scene's own (CELL_LIGHTS, no shadow-casting light): a robot model's light
               (Menagerie piper.xml's gripper-tracking spotlight) put the hand's shadow on half the lid, and the colour
               model took the lit part of the two-tone lid for ribbon (urdf_import drops model lights)
  G6 sensing   pads on both fingers (the touch canvas), hand bodies for the wrist F/T reading (the arm's joint count
               is not a gate: G2 says whether its waypoints are reachable)
  G7 (optional) lid flip reach: the lid swing to 110 deg about its hinge (opening the box is optional)
"pass" = the ribbon task's gates; "capabilities" says whether the lid flip is also supported.

usage: gyre-ribbon check ROBOT [--envelope base|wide] [--n 24] [--out report.json]"""
import argparse, json, os, re, sys
import numpy as np
from scipy.spatial.transform import Rotation as R
import mujoco
import giftbox.robots.spec as robots
import giftbox.sim.scene as S
import giftbox.scenes.randomize as DR
from giftbox.program.frames import Frame
from giftbox.sim.robot import Robot

LIMIT_MARGIN = 0.05          # rad
REACH_MIN = 0.98             # fraction of waypoints
OPEN_MIN_MM = 35.0           # the approach opening (grip 0.45 of the 2F-85: 38 mm)
CLOSED_GAP_MAX_MM = 1.0
PAD_COVER_MM = 3.0           # the closed pads cover the pinch height +- this much (the strip is squeezed there)
TIP_WIDTH_MAX_MM = 60.0      # hand width (across the closing direction) within 20 mm of the fingertips
CAM_MARGIN_PX = 10
VIS_MIN = 0.9                # fraction of the lid seen unoccluded by each camera at the capture pose
CELL_LIGHTS = ("ceiling", "fill")   # G5: the scene's lights (neither casts shadows); a robot model may add none
STRIP_MM = (29.0, 1.0, 16.0)  # G3b: the strip's width (the widest ribbon, scenes.randomize rw), thickness, height
STRIP_TOUCH_MM = 0.2         # G3b: each side's pads within this of the strip after the squeeze
FOLLOW_MAX_MM = 1.0          # G1b: the pinch within this of the command after the settle (Robot.settle's tolerance)
CLOSE_PLACEMENTS = 4         # G4b: placements whose tail grasps (18 each) are closed next to the box
CLOSE_GAP_MAX_MM = 2.0       # the pads end within the ribbon's thickness (~1.2 mm) + margin of each other
CLOSE_HELD_UP_MM = 3.0       # ... with the pinch no more than this above the commanded point (not held up by the lid)
CLOSE_MIN = 0.9              # fraction of those grasps
STROKE_PLACEMENTS = 2        # G4c: placements whose lid is probed and stroked (9 strokes each)
STROKE_PAD_PEN_MM = 0.5      # G4c: the pads may graze the lid (strokes run 0.65 mm above the probed height, which reads
                             # 0.7 mm under the pads' lid height), not dig in


def cell_model(robot, fp, spec=None, box=False, extra=""):
    """The bare cell (no gift box) with this robot at fp's base pose; box=True adds a static stand-in of fp's closed box
    (walls as one block, the lid slab overhanging it as in the twin: crease side +y, lip side -y); extra: more
    worldbody XML."""
    xml = robots.TWIN_SCENE.read_text()
    if extra:
        xml = xml.replace("<worldbody>", "<worldbody>\n" + extra, 1)
    if box:
        r = fp.lid_radius; zc = S.TABLETOP_Z + fp.H / 2
        xml = xml.replace("<worldbody>", f"""<worldbody>
    <body name="box_proxy" pos="{fp.bx} {fp.by} {zc}">
      <geom name="box_proxy_walls" type="box" size="{fp.L / 2} {fp.W / 2} {fp.H / 2}" rgba="0.5 0.3 0.8 1"/>
      <geom name="box_proxy_lid" type="box" pos="0 {-fp.lid_ov / 2} {fp.H / 2 + r}" size="{fp.L / 2 + r} {(fp.W + fp.lid_ov) / 2 + r} {r}" rgba="0.5 0.3 0.8 1"/>
    </body>""", 1)
    xml = robots.swap_robot(xml, robot, (fp.base_x, fp.base_y, fp.base_yaw_deg), spec=spec)
    xml = re.sub(r"<keyframe>.*?</keyframe>\s*", "", xml, flags=re.S)
    f = robots.TWIN_SCENE.with_name(f"scene_compat_{robot}_{os.getpid()}.xml"); f.write_text(xml)
    try:
        return mujoco.MjModel.from_xml_path(str(f))
    finally:
        f.unlink()


def _rclose(R0, Rb, u_box, fold):
    """The hand rotation whose closing direction is u_box (box frame), turned about the vertical from R0 (= R_yaw)."""
    cur = R0[:, 1].copy(); cur[2] = 0; cur /= np.linalg.norm(cur)
    u = Rb @ np.asarray(u_box, float); u[2] = 0; u /= np.linalg.norm(u)
    ang = np.arctan2(cur[0] * u[1] - cur[1] * u[0], cur @ u)
    if callable(fold):                                # Robot.fold_angle (spec.fold_mode)
        ang = fold(ang)
    elif fold and abs(ang) > np.pi / 2:
        ang -= np.copysign(np.pi, ang)
    return R.from_rotvec([0, 0, ang]).as_matrix() @ R0


def close_check(robot, spec, fp, box, R_cap_b, F):
    """G4b: tail grasps as the program makes them, next to a static stand-in of the closed box (no ribbon): from 6 cm
    above at the approach opening, down to the grasp point in 1 s, then the grasp (1 s ramp, 1 s squeeze). Tail grasp
    points as the validated runs found them: 12.5 mm above the lid, from 6 mm inside to 10 mm beyond the lid's robot-side
    edge, along the box; closing 50 / 130 deg in the box frame. Per grasp: (final gap between the two sides' pads,
    pinch height above the commanded point after the grasp) in m, or None if the arm cannot get above it. A finger that
    meets the lid edge or the lid leaves the hand open or held up (Piper with the radial tilt: the outer finger's lower
    half swept the lid edge and both fingers stopped ~17 mm open)."""
    mb = cell_model(robot, fp, spec, box=True); db = mujoco.MjData(mb)
    robots.capture_reset(mb, db, spec)
    rbb = Robot(mb, db, cams=(), branch_free=True, hard_pads=True, spec=spec)
    q_cap = rbb.q.copy(); lp, rp = rbb.pad_geoms["left"], rbb.pad_geoms["right"]; ft = np.zeros(6)
    B = Frame(box["cx"], box["cy"], box["yaw"]); Rb = B.R; R0 = Rb @ R_cap_b
    out = []
    for xf in (-0.35, 0.0, 0.35):
        for dy in (-0.006, 0.002, 0.010):
            for a in np.radians([50, 130]):
                dz = 1e-3 * (spec.policy or {}).get("grasp_dz_mm", 0.0)       # the arm's policy delta, if any
                g = F.to_parent(B.to_parent([xf * box["L"], box["W"] / 2 + dy, box["top"] + 0.0125 + dz]))
                Rg = F.rot_to_parent(_rclose(R0, Rb, [np.cos(a), np.sin(a), 0.0], rbb.fold_angle))
                mujoco.mj_resetData(mb, db); robots.capture_reset(mb, db, spec); mujoco.mj_forward(mb, db)
                rbb.q = q_cap.copy()
                pa = g + np.array([0, 0, 0.06]); Ra = rbb.adapt_R(pa, Rg)
                qa, ok, pe, re_ = rbb.ik.solve(pa, Ra, q_cap)
                if not (ok or (pe < 5e-4 and re_ < 5e-3)):
                    qa = rbb.ik.solve_global(pa, Ra, q_cap) if hasattr(rbb.ik, "solve_global") else None
                    if qa is None:
                        out.append(None); continue
                db.qpos[rbb.qadr] = qa; db.qvel[:] = 0; mujoco.mj_forward(mb, db)
                rbb.q = np.array(qa, float); rbb.target_p = pa.copy(); rbb.target_R = np.array(Ra, float)
                rbb.hold(0.3, grip=0.45)
                rbb.move(g, Rg, 1.0)
                if spec.settle_before_grasp:
                    rbb.settle()
                for gg in np.linspace(0.45, 0.0, 11)[1:-1]:
                    rbb.hold(0.1, grip=float(gg))
                rbb.hold(1.0, grip=0.0)
                gap = min(mujoco.mj_geomDistance(mb, db, a_, b_, 0.1, ft) for a_ in lp for b_ in rp)
                out.append((float(gap), float(rbb.pinch()[2] - g[2])))
    return out


def strip_check(robot, spec, fp):
    """G3b: at the capture pose, a rigid strip (STRIP_MM: the widest ribbon, ~1 mm thick) between the open fingers at the
    pinch, on a slide joint along the closing direction (the fingers centre it, or a jaw pushes it onto the fixed
    jaw); the program's grasp (approach opening, ramp, 1 s squeeze), slower over the last 3 mm. Returns (each side's
    pad-to-strip distance after the squeeze, pad contact force per side, the other hand geoms touching the strip,
    strip shift) in m / N.
    A finger whose collision reaches past its pad (Drake's Panda URDF: two 12 mm spheres per finger, crossing the
    midline ~5 mm closed) holds the strip and the pads stay off it."""
    m0 = cell_model(robot, fp, spec); d0 = mujoco.MjData(m0)
    robots.capture_reset(m0, d0, spec); mujoco.mj_forward(m0, d0)
    sid = m0.site(spec.pinch_site).id; p = d0.site_xpos[sid].copy(); Rs = d0.site_xmat[sid].reshape(3, 3).copy()
    qx, qy, qz, qw = R.from_matrix(Rs).as_quat()
    w, t, h = (1e-3 * v / 2 for v in STRIP_MM)
    extra = f"""<body name="g3b_strip" pos="{p[0]} {p[1]} {p[2]}" quat="{qw} {qx} {qy} {qz}" gravcomp="1">
      <joint name="g3b_slide" type="slide" axis="0 1 0" damping="0.05"/>
      <geom name="g3b_strip" type="box" size="{w} {t} {h}" mass="0.002" rgba="0.9 0.2 0.2 1"/>
    </body>"""
    m = cell_model(robot, fp, spec, extra=extra); d = mujoco.MjData(m)
    robots.capture_reset(m, d, spec); mujoco.mj_forward(m, d)
    rb = Robot(m, d, cams=(), branch_free=True, hard_pads=True, spec=spec)
    gs = m.geom("g3b_strip").id; ft = np.zeros(6); f6 = np.zeros(6)
    rb.hold(0.5, grip=0.45)
    # the program's ramp, but the last ~3 mm in 0.4 mm steps: its last step (3.3 mm) squeezed the rigid strip out
    # through a pad (Piper), which the ribbon does not do; this gate is about which parts touch the strip
    for gg in np.r_[np.linspace(0.45, 0.05, 9)[1:], np.arange(0.045, 0.0, -0.005)]:
        rb.hold(0.1, grip=float(gg))
    rb.hold(1.0, grip=0.0)
    dist = {s: min(mujoco.mj_geomDistance(m, d, g, gs, 0.05, ft) for g in rb.pad_geoms[s]) for s in ("left", "right")}
    force = {"left": 0.0, "right": 0.0}; other = {}
    side = {g: s for s in ("left", "right") for g in rb.pad_geoms[s]}
    for i in range(d.ncon):
        c = d.contact[i]
        if gs not in (c.geom1, c.geom2):
            continue
        g = c.geom2 if c.geom1 == gs else c.geom1
        if g in side:
            mujoco.mj_contactForce(m, d, i, f6); force[side[g]] += float(f6[0])
        elif g in rb.robot_geoms:
            nm = m.geom(g).name or f"{m.body(m.geom_bodyid[g]).name}/geom{g}"
            other[nm] = min(other.get(nm, 1.0), float(c.dist))
    return dist, force, other, float(d.qpos[m.jnt_qposadr[m.joint("g3b_slide").id]])


def follow_check(robot, spec, fp, box, R_cap_b, F):
    """G1b: the program's first moves of a tail grasp, in free space (no box), driven by the servos from the capture
    configuration. Each move is followed by the settle (<= 0.6 s):
      1. turn to the closing rotation (0.5 s, at the approach opening);
      2. go 7 cm above the grasp point (1 s);
      3. go down to the grasp point (1 s).
    Returns the pinch's distance to the command after each settle (m), and the robot's own contacts at the capture
    configuration as (body, body, depth in m).
    A joint the servo cannot move shows here. G4b does not catch it, because it starts at the approach configuration.
    Example: the importer once left the first link touching the fixed base. Friction then held joint 1 at its effort
    limit (Gen3, Panda), with the hand 6-8 cm off."""
    mf = cell_model(robot, fp, spec); df = mujoco.MjData(mf)
    robots.capture_reset(mf, df, spec); mujoco.mj_forward(mf, df)
    pre = spec.name + "_"
    own = lambda g: mf.body(mf.geom_bodyid[g]).name.startswith(pre)
    selfc = sorted({(mf.body(mf.geom_bodyid[c.geom1]).name, mf.body(mf.geom_bodyid[c.geom2]).name, round(float(c.dist), 4))
                    for c in df.contact[:df.ncon] if own(c.geom1) and own(c.geom2)}, key=lambda t: t[2])
    B = Frame(box["cx"], box["cy"], box["yaw"]); Rb = B.R; R0 = Rb @ R_cap_b
    errs = []
    for xf in (-0.35, 0.35):
        for a in np.radians([50, 130]):
            mujoco.mj_resetData(mf, df); robots.capture_reset(mf, df, spec); mujoco.mj_forward(mf, df)
            rb = Robot(mf, df, cams=(), branch_free=True, hard_pads=True, spec=spec)
            dz = 1e-3 * (spec.policy or {}).get("grasp_dz_mm", 0.0)
            g = F.to_parent(B.to_parent([xf * box["L"], box["W"] / 2 + 0.002, box["top"] + 0.0125 + dz]))
            Rg = F.rot_to_parent(_rclose(R0, Rb, [np.cos(a), np.sin(a), 0.0], rb.fold_angle))
            for p, dur, grip in ((rb.pinch(), 0.5, 0.45), (g + np.array([0, 0, 0.07]), 1.0, None), (g, 1.0, None)):
                rb.move(p, Rg, dur, grip=grip)
                rb.settle()
                errs.append(float(np.linalg.norm(rb.pinch() - rb.cmd_p())))
    return errs, selfc


def _hand_force(m, d, rb):
    """The wrist F/T reading (GiftEnv.hand_force): contacts of everything else on the hand, world frame."""
    F = np.zeros(3); f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]; a_in = c.geom[0] in rb.robot_geoms; b_in = c.geom[1] >= 0 and c.geom[1] in rb.robot_geoms
        if a_in == b_in:
            continue
        mujoco.mj_contactForce(m, d, i, f6); fr = c.frame.reshape(3, 3); fw = f6[0] * fr[0] + f6[1] * fr[1] + f6[2] * fr[2]
        F += -fw if a_in else fw
    return F


def stroke_check(robot, spec, fp, box, R_cap_b, F):
    """G4c: the lid probe and sweep strokes as the program makes them (program.unbox.probe_lid / clear_lid), on the
    bare lid of a static stand-in of the closed box: hand closed, the probe steps down 1 mm then 0.2 mm until the wrist
    F/T reads 0.3 N, strokes 0.65 mm above the probed height in 8 mm segments of 0.1 s, closing along +y pushing +y and
    closing along +x pushing +x and -x, three lines each. Without ribbon a stroke must read no resistance: a hand part
    below the pads, a tilted hand dropping a finger edge, or a wrist at its limit drags on the lid (Piper: fingers 7 mm
    below the added pads, then joint 6 at its 180 deg limit mid-lid: 25-360 N). Returns (probe offset from the true lid
    in m, [(max resistance N, IK failures, max approach tilt deg, deepest pad penetration into the lid mm, another hand
    part on the lid) per stroke]). The strokes graze the lid by design (the reference cell's read up to ~19 N now and
    then, its runs stop a stroke at 1 N on bare lid now and then): the resistance is reported, not gated."""
    mb = cell_model(robot, fp, spec, box=True); db = mujoco.MjData(mb)
    robots.capture_reset(mb, db, spec)
    rb = Robot(mb, db, cams=(), branch_free=True, hard_pads=False, spec=spec)
    lid = mb.geom("box_proxy_lid").id; mujoco.mj_forward(mb, db)
    top = float(db.geom_xpos[lid][2] + mb.geom_size[lid][2])
    B = Frame(box["cx"], box["cy"], box["yaw"]); Rb = B.R; R0 = Rb @ R_cap_b
    W = lambda x, y, z: F.to_parent(B.to_parent([x, y, 0.0])) + np.array([0.0, 0.0, z])
    Rx = F.rot_to_parent(_rclose(R0, Rb, [1.0, 0, 0], rb.fold_angle)); Ry = F.rot_to_parent(_rclose(R0, Rb, [0, 1.0, 0], rb.fold_angle))
    L_, W_ = box["L"], box["W"]
    rb.hold(1.0, grip=0.0)
    p = W(-L_ / 2 + 0.015, -W_ / 2 + 0.015, 0.0)
    rb.move(np.array([p[0], p[1], rb.pinch()[2]]), Rx, 1.0); rb.hold(0.5)
    off = rb.pad_bottom_offset(); zv = top + off; hit = None
    rb.move(np.array([p[0], p[1], zv + 0.03]), Rx, 1.0)
    for step, z_from, z_to in ((0.001, zv + 0.004, zv - 0.008), (0.0002, None, None)):
        if z_from is None:
            if hit is None:
                break
            z_from, z_to = hit + 0.0015, hit - 0.002; hit = None
        rb.move(np.array([p[0], p[1], z_from]), Rx, 0.3); rb.hold(0.1)
        f0 = _hand_force(mb, db, rb)[2]; z = z_from
        while z > z_to:
            z -= step; rb.move(np.array([p[0], p[1], z]), Rx, 0.05)
            if _hand_force(mb, db, rb)[2] - f0 > 0.3:
                hit = z; hit_m = float(rb.pinch()[2]); break
    if hit is not None:                                # as program.unbox.probe_lid: the measured height
        hit = hit_m
    zc = hit if hit is not None else zv
    z_s, z_t = zc + 0.00065, zc + 0.020
    out = []
    lines = [(Ry, [0, 1.0], [(x, -W_ / 2 + 0.012), (x, W_ / 2 - 0.012)]) for x in (-0.3 * L_, 0.0, 0.3 * L_)]
    lines += [(Rx, [1.0, 0], [(-L_ / 2 + 0.012, y), (L_ / 2 - 0.012, y)]) for y in (-0.3 * W_, 0.0, 0.3 * W_)]
    lines += [(Rx, [-1.0, 0], [(L_ / 2 - 0.012, y), (-L_ / 2 + 0.012, y)]) for y in (-0.3 * W_, 0.0, 0.3 * W_)]
    for Rm, u_b, (a, b) in lines:
        u = F.vec_to_parent(B.vec_to_parent([u_b[0], u_b[1], 0.0]))
        pa, pb = W(*a, z_s), W(*b, z_s)
        rb.set_pads_hard(False)
        rb.move(np.array([pa[0], pa[1], z_t]), Rm, 1.0); rb.move(pa, Rm, 0.4)
        rb.set_pads_hard(True)
        n0 = sum(1 for x in rb.log if x[0] == "ik_fail"); F0 = _hand_force(mb, db, rb); res = 0.0; tilt = 0.0; pen = 0.0; other = False
        pads = set(rb.pad_geoms["left"] + rb.pad_geoms["right"])
        k_ = max(2, int(np.linalg.norm(pb - pa) / 0.008))
        for i in range(1, 2 * k_ + 1):
            rb.move(pa + (pb - pa) * i / (2 * k_), Rm, 0.05)
            res = max(res, float(-(_hand_force(mb, db, rb) - F0) @ u))
            Rs = db.site_xmat[rb.site].reshape(3, 3); tilt = max(tilt, float(np.degrees(np.arccos(np.clip(-Rs[2, 2], -1, 1)))))
            for c in (db.contact[j] for j in range(db.ncon)):
                if lid in (c.geom[0], c.geom[1]):
                    g = c.geom[1] if c.geom[0] == lid else c.geom[0]
                    if g in pads:
                        pen = max(pen, -float(c.dist))
                    elif g in rb.robot_geoms and c.dist < 0:
                        other = True
        out.append((round(res, 2), sum(1 for x in rb.log if x[0] == "ik_fail") - n0, round(tilt, 1), round(pen * 1e3, 2), other))
        rb.move(np.array([rb.pinch()[0], rb.pinch()[1], z_t]), Rm, 0.3)
    return (None if hit is None else hit - zv), out


def waypoints(box, R_cap, pad_off, fold=False, cap_z=0.262, policy=None):
    """(name, position, rotation) in the robot base frame, in program order. box: cx, cy, yaw, L, W, top (base frame).
    Rotations follow the program: in the box frame the hand starts from the capture rotation, and env.R_yaw(u) turns it
    about the vertical by the signed angle that brings its closing direction (column y) onto u."""
    B = Frame(box["cx"], box["cy"], box["yaw"]); Rb = B.R
    L, W, top = box["L"], box["W"], box["top"]
    R0 = Rb @ R_cap                                   # the box-frame capture rotation, seen in the base frame

    def P(x, y, z):
        return B.to_parent([x, y, z])

    def Rclose(u_box):                                # = FrameEnv.R_yaw
        return _rclose(R0, Rb, u_box, fold)

    out = [("capture", None, R_cap), ("look_box", P(-0.010, 0.026, 0.0) + [0, 0, cap_z], R0)]
    # tail grasps near the lid edge on the robot side (perception.colour.raised_tail_target only takes ribbon in front of the
    # knot, toward the robot: +y); closing direction = the strip normal: the validated runs used 45-65 deg (and the
    # mirrored tail 115-135 deg) in the box frame; sampled wider. Then the pull out and up, and the lay-down beside the
    # box (-x side) with the same rotation.
    for side in (+1,):
        for xf in (-0.35, 0.0, 0.35):
            for a in np.radians([30, 45, 60, 75, 90, 105, 120, 135, 150]):
                Rg = Rclose([np.cos(a), np.sin(a), 0.0])
                g = P(xf * L, side * (W / 2 - 0.01), top + 0.012)
                pl = P(-L / 2 - 0.06 + (policy or {}).get("place_dx", 0.0), 0.06 + (policy or {}).get("place_dy", 0.0), 0.0)
                out += [("tail_above", g + [0, 0, 0.06], Rg), ("tail_grasp", g, Rg),
                        ("pull", g + Rb @ [0, side * 0.055, 0] + [0, 0, 0.065], Rg),
                        ("place_above", np.array([pl[0], pl[1], top + 0.06]), Rg),
                        ("place", np.array([pl[0], pl[1], S.TABLETOP_Z + pad_off + 0.02]), Rg),
                        ("tail_above", g + [0, 0, 0.06], Rg)]
    # lid probes / pushes (clear_lid): closing along +x and +y over the lid
    for name, u in (("+x", [1, 0, 0]), ("+y", [0, 1, 0])):
        for xf, yf in ((-0.3, -0.3), (0.3, 0.3), (0, 0)):
            out.append((f"lid_{name}", P(xf * L, yf * W, top + 0.01), Rclose(u)))
    # lid flip (flip_lid, CapParams defaults): pitch 55 deg, turned 90 deg about the approach, lip grasp on the -y edge,
    # swing about the hinge to 110 deg
    Rp = R.from_rotvec(Rb @ [np.radians(55), 0, 0]).as_matrix() @ R0
    app = Rp[:, 2]; Rl = R.from_rotvec(np.radians(90) * app).as_matrix() @ Rp
    hinge = P(0, W / 2, top - 0.0016); lip = P(0, -W / 2, top - 0.0008)
    out += [("flip_over", P(0, 0, top + 0.14), Rl), ("flip_pre", lip - 0.06 * app + [0, 0, 0.05], Rl), ("flip_lip", lip, Rl)]
    for th in np.radians([30, 60, 90, 110]):
        Rx = R.from_rotvec(Rb @ [-th, 0, 0]).as_matrix()
        out.append((f"flip_{int(np.degrees(th))}", hinge + Rx @ (lip - hinge), Rx @ Rl))
    return out


def track(ik, p0, R0, p1, R1, q):
    """Follow the straight line / slerp from (p0, R0) to (p1, R1) as Robot.move does (IK from the previous solution at
    each step; steps of <= 1 cm and <= 5 deg). (all steps converged, final q)."""
    from scipy.spatial.transform import Slerp
    ang = np.linalg.norm(R.from_matrix(R1 @ R0.T).as_rotvec())
    n = int(max(1, np.ceil(np.linalg.norm(np.asarray(p1) - p0) / 0.01), np.ceil(np.degrees(ang) / 5.0)))
    sl = Slerp([0, 1], R.from_matrix(np.stack([R0, R1])))
    for k in range(1, n + 1):
        a = k / n
        q_new, ok, pe, re_ = ik.solve(p0 + a * (np.asarray(p1) - p0), sl([a]).as_matrix()[0], q)
        if not (ok or (pe < 5e-4 and re_ < 5e-3 and np.abs(q_new - q).max() < 0.35)):     # Robot.move's acceptance
            if hasattr(ik, "solve_global"):          # Robot.move then switches IK branch (joint-space transfer)
                q_goal = ik.solve_global(np.asarray(p1), R1, q)
                if q_goal is not None:
                    return True, q_goal
            return False, q
        q = q_new
    return True, q


def run(robot, envelope="wide", n=24, seed=20261210, spec=None):
    spec = spec or robots.get(robot)
    rep = dict(robot=robot, envelope=envelope, n_placements=n, gates={})
    rng = np.random.default_rng(seed)
    # ---- G1 / G3 / G4 / G5 / G6 on the nominal cell
    fp0 = S.FP(robot=robot)
    m = cell_model(robot, fp0, spec); d = mujoco.MjData(m)
    robots.capture_reset(m, d, spec)
    rb = Robot(m, d, cams=(), branch_free=True, hard_pads=True, spec=spec)
    ref = robots.reference()
    cap_target, R_target = robots.capture_target(spec)
    R_target = rb.adapt_R(cap_target, R_target)          # the arm's own (tilted) capture rotation
    # the capture yaw is free (robots.calibrate_capture picks one): compare the position and the approach axis
    pe = float(np.linalg.norm(rb.pinch() - cap_target)); re_ = float(np.arccos(np.clip(rb.R_cap[:, 2] @ R_target[:, 2], -1, 1)))
    jid = [m.joint(j).id for j in spec.arm_joints]; lo, hi = robots.joint_limits(m, jid)
    q = d.qpos[rb.qadr]
    margin = float(np.min(np.minimum(q - lo, hi - q)))
    rep["gates"]["G1_capture"] = dict(pass_=bool(pe < 1e-3 and re_ < 1e-2 and margin > LIMIT_MARGIN),
                                      pos_err_mm=round(pe * 1e3, 3), rot_err_deg=round(np.degrees(re_), 3), limit_margin_rad=round(margin, 3))
    # G3 gripper: open / closed gap, squeeze on a 1.2 mm strip (a thin free box between the pads)
    lp, rp = rb.pad_geoms["left"], rb.pad_geoms["right"]
    def gap():
        best = 1.0
        for a in lp:
            for b in rp:
                best = min(best, mujoco.mj_geomDistance(m, d, a, b, 0.2, np.zeros(6)))
        return best
    rb.hold(0.8, grip=1.0); g_open = gap()
    rb.hold(0.8, grip=0.45); g_app = gap()
    rb.hold(0.8, grip=0.0); g_closed = gap()
    rb.hold(0.5, grip=1.0)
    rep["gates"]["G3_gripper"] = dict(pass_=bool(g_app * 1e3 >= OPEN_MIN_MM and g_closed * 1e3 <= CLOSED_GAP_MAX_MM),
                                      open_mm=round(g_open * 1e3, 1), approach_mm=round(g_app * 1e3, 1),
                                      closed_gap_mm=round(g_closed * 1e3, 2), squeeze_N=spec.squeeze_N if spec.grip == "linear" else "2F-85 clamp")
    sd, sf, so, sx = strip_check(robot, spec, fp0)
    rep["gates"]["G3b_strip"] = dict(pass_=bool(max(sd.values()) <= STRIP_TOUCH_MM * 1e-3),
                                     pad_to_strip_mm={k: round(v * 1e3, 2) for k, v in sd.items()},
                                     pad_force_N={k: round(v, 2) for k, v in sf.items()},
                                     other_hand_geoms_on_strip={k: round(v * 1e3, 2) for k, v in sorted(so.items(), key=lambda kv: kv[1])[:6]},
                                     strip_shift_mm=round(sx * 1e3, 2), strip_mm=list(STRIP_MM))
    # G4 fingertip geometry: pads cover the pinch height when closed; lowest hand point at the approach opening
    sg = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    def zrange(geoms):
        pin_, Rs_ = rb.pinch(), d.site_xmat[rb.site].reshape(3, 3); zs = []
        for g in geoms:
            Pw = d.geom_xpos[g] + (m.geom_aabb[g, :3] + sg * m.geom_aabb[g, 3:]) @ d.geom_xmat[g].reshape(3, 3).T
            zs += list((Pw - pin_) @ Rs_[:, 2])
        return min(zs), max(zs)
    rb.hold(0.8, grip=0.0); pz = [zrange(rb.pad_geoms[s]) for s in ("left", "right")]
    cover = min(min(-a, b) for a, b in pz)          # how far each side's pads reach above / below the pinch (min)
    rb.hold(0.8, grip=0.45)
    pin = rb.pinch(); Rs = d.site_xmat[rb.site].reshape(3, 3)
    tip = zrange(rb.robot_geoms)[1]
    # hand width across the closing direction (pinch x) within 20 mm above the fingertip: robot geoms' AABB corners
    sg = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3); xs = []
    for g in rb.robot_geoms:
        c0 = m.geom_aabb[g, :3]; h = m.geom_aabb[g, 3:]
        Pw = d.geom_xpos[g] + (c0 + sg * h) @ d.geom_xmat[g].reshape(3, 3).T
        Pl = (Pw - pin) @ Rs
        sel = Pl[:, 2] > tip - 0.020 - 1e-9
        sel &= Pl[:, 2] <= tip + 1e-9
        if sel.any():
            xs += list(Pl[sel, 0])
    width = (max(xs) - min(xs)) if xs else 0.0
    # hand profile (report only, pending calibration on closed-loop outcomes): the hand's extent across the approach
    # (max distance from the approach axis through the pinch) at heights above the fingertip, approach opening
    prof = {}
    for hgt in (0.010, 0.020, 0.040, 0.060):
        rr = 0.0
        for g in rb.robot_geoms:
            Pw = d.geom_xpos[g] + (m.geom_aabb[g, :3] + sg * m.geom_aabb[g, 3:]) @ d.geom_xmat[g].reshape(3, 3).T
            Pl = (Pw - pin) @ Rs
            sel = (Pl[:, 2] <= tip - hgt + 0.005) & (Pl[:, 2] >= tip - hgt - 0.005)
            if sel.any():
                rr = max(rr, float(np.max(np.hypot(Pl[sel, 0], Pl[sel, 1]))))
        prof[f"{int(hgt * 1e3)}mm"] = round(rr * 1e3, 1)
    rb.hold(0.5, grip=1.0)
    rep["gates"]["G4_fingertip"] = dict(pass_=bool(cover * 1e3 >= PAD_COVER_MM and width * 1e3 <= TIP_WIDTH_MAX_MM),
                                        tip_below_pinch_mm=round(tip * 1e3, 1), pad_cover_mm=round(cover * 1e3, 1),
                                        hand_radius_above_tip_mm=prof,
                                        hand_width_near_tip_mm=round(width * 1e3, 1))
    # G5 wrist camera: the largest envelope box at the nominal place, all 8 corners in the image with margin
    Lm, Wm, Hm = (DR.ENVELOPES[envelope]["scene"][k][2] for k in ("L", "W", "H"))       # the envelope's largest box
    mujoco.mj_forward(m, d)
    # the program's second look (program.unbox.enter_box_frame): the hand shifted so that the wrist camera's optical
    # axis meets the lid at the box centre; the first look also has the scene camera, so the box need not fit there
    ci = m.camera("wrist_rgb").id; pc0, Rc0 = d.cam_xpos[ci].copy(), d.cam_xmat[ci].reshape(3, 3).copy()
    ax_ = -Rc0[:, 2]; lid_z = S.TABLETOP_Z + Hm
    recentred = False
    if ax_[2] < -1e-3:
        hit = pc0 + ax_ * (lid_z - pc0[2]) / ax_[2]
        shift = np.array([fp0.bx - hit[0], fp0.by - hit[1], 0.0])
        q_look, ok_l, pe_l, re_l = rb.ik.solve(rb.pinch() + shift, d.site_xmat[rb.site].reshape(3, 3).copy(), rb.q)
        if ok_l or (pe_l < 5e-4 and re_l < 5e-3):
            d.qpos[rb.qadr] = q_look; mujoco.mj_forward(m, d); recentred = True
    c = m.camera("wrist_rgb").id; res = m.cam_resolution[c]; fi = m.cam_intrinsic[c]; ss = m.cam_sensorsize[c]
    fx, fy = fi[0] / ss[0] * res[0], fi[1] / ss[1] * res[1]
    cx, cy = res[0] / 2 - fi[2] / ss[0] * res[0], res[1] / 2 - fi[3] / ss[1] * res[1]
    pc, Rcm = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
    cc = np.array([fp0.bx, fp0.by, S.TABLETOP_Z])
    corners = cc + np.array([[sx * Lm / 2, sy * Wm / 2, sz * Hm] for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)])
    Pc = (corners - pc) @ Rcm; z = -Pc[:, 2]
    u = fx * Pc[:, 0] / z + cx; v = -fy * Pc[:, 1] / z + cy
    cm = float(min(u.min(), v.min(), res[0] - u.max(), res[1] - v.max()))
    # occlusion: rays from each camera to a 7 x 7 grid on the lid (largest box); a ray that hits anything on the way
    # (the hand, the arm, the stand) before the lid level is occluded
    def visible(cam):
        return robots.lid_visibility(m, d, cam, ((cc[0], cc[1]), (Lm, Wm, Hm)))
    vis_w, vis_f = visible("wrist_rgb"), visible("fixed_rgb")
    # the arm or its mount standing where the program looks for the raised tail (in front of the box, 8-60 mm above
    # the lid): read as ribbon unless the robot self-filter cuts it from the depth images
    self_px = {k: round(robots.self_in_view(m, d, spec, k, ((cc[0], cc[1]), (Lm, Wm, Hm))), 4) for k in ("wrist_rgb", "fixed_rgb")}
    self_ok = bool(spec.self_filter or max(self_px.values()) == 0)
    lights = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_LIGHT, i) or f"#{i}": bool(m.light_castshadow[i]) for i in range(m.nlight)}
    extra_lights = sorted(k for k in lights if k not in CELL_LIGHTS)
    shadow_lights = sorted(k for k, v in lights.items() if v)
    if recentred:                    # back to the capture configuration for the rest of the checks
        d.qpos[rb.qadr] = rb.q; mujoco.mj_forward(m, d)
    rep["gates"]["G5_cameras"] = dict(pass_=bool(cm >= CAM_MARGIN_PX and (z > 0).all() and vis_w >= VIS_MIN and vis_f >= VIS_MIN
                                                 and self_ok and not extra_lights and not shadow_lights),
                                      at="re-centred look" if recentred else "capture pose",
                                      wrist_margin_px=round(cm, 1), wrist_visible=round(vis_w, 3), fixed_visible=round(vis_f, 3),
                                      self_in_tail_region=self_px, self_filter=bool(spec.self_filter),
                                      extra_lights=extra_lights, shadow_lights=shadow_lights,
                                      box_mm=[round(Lm * 1e3), round(Wm * 1e3), round(Hm * 1e3)])
    rep["gates"]["G6_sensing"] = dict(pass_=bool(len(lp) and len(rp) and len(rb.robot_geoms)),
                                      pads=[len(lp), len(rp)], hand_geoms=len(rb.robot_geoms), arm_joints=len(spec.arm_joints),
                                      wrist_ft="contact sum on hand bodies (twin); real: built-in or add-on F/T, or joint torques")
    # ---- G2 reach over envelope placements
    pad_off = rb.pad_bottom_offset(); fails = {}; n_ok = n_all = 0; per_kind = {}; close_gaps = []; probe_offs = []; strokes = []
    follow_errs = []; self_contacts = []
    for i in range(n):
        sc = DR.sample("scene", np.random.default_rng([seed, i]), 1.0, envelope=envelope) if envelope != "base" else {}
        fp = S.FP(robot=robot, **{k: v for k, v in sc.items() if k in ("L", "W", "H", "bx", "by", "base_x", "base_y", "base_yaw_deg")})
        mi = cell_model(robot, fp, spec) if (fp.base_x or fp.base_y or fp.base_yaw_deg) else m
        di = mujoco.MjData(mi); robots.capture_reset(mi, di, spec)
        rbi = Robot(mi, di, cams=(), branch_free=True, spec=spec)
        F = Frame(fp.base_x, fp.base_y, np.radians(fp.base_yaw_deg))
        bc = F.from_parent([fp.bx, fp.by, 0.0])
        box = dict(cx=bc[0], cy=bc[1], yaw=-F.yaw, L=fp.L, W=fp.W, top=S.TABLETOP_Z + fp.H)
        R_cap_b = F.rot_from_parent(rbi.R_cap)
        q = rbi.q.copy(); p_prev, R_prev = rbi.pinch(), rbi.R_cap.copy()
        for name, p, Rm in waypoints(box, R_cap_b, pad_off, rbi.fold_angle, float(rbi.pinch()[2]), spec.policy):
            if p is None:
                continue
            kind = name.split("_")[0]
            pw = F.to_parent(p); Rw = rbi.adapt_R(pw, F.rot_to_parent(Rm))
            ok, q_end = track(rbi.ik, p_prev, R_prev, pw, Rw, q)
            per_kind.setdefault(kind, [0, 0]); per_kind[kind][1] += 1; n_all += 1
            if ok:
                q = q_end; p_prev, R_prev = pw, Rw; per_kind[kind][0] += 1; n_ok += 1
            else:
                fails.setdefault(name, 0); fails[name] += 1
        if i < CLOSE_PLACEMENTS:
            close_gaps += close_check(robot, spec, fp, box, R_cap_b, F)
            fe, sc_ = follow_check(robot, spec, fp, box, R_cap_b, F)
            follow_errs += fe; self_contacts = self_contacts or sc_
        if i < STROKE_PLACEMENTS:
            po, st = stroke_check(robot, spec, fp, box, R_cap_b, F)
            probe_offs.append(po); strokes += st
    # the ribbon (look, tail grasps, pull, lay-down, lid probes / pushes) is required; the lid flip is optional
    def frac(kinds):
        a = sum(per_kind.get(k, [0, 0])[0] for k in kinds); b = sum(per_kind.get(k, [0, 0])[1] for k in kinds)
        return a / max(b, 1), b
    fr, nr = frac(("look", "tail", "pull", "place", "lid")); ff, nf = frac(("flip",))
    rep["gates"]["G2_reach"] = dict(pass_=bool(fr >= REACH_MIN), reach_frac=round(fr, 4), n_waypoints=nr,
                                    by_kind={k: f"{a}/{b}" for k, (a, b) in per_kind.items() if k != "flip"},
                                    worst=sorted(((k, v) for k, v in fails.items() if not k.startswith("flip")), key=lambda kv: -kv[1])[:6])
    rep["optional"] = {"G7_lid_flip_reach": dict(pass_=bool(ff >= REACH_MIN), reach_frac=round(ff, 4), n_waypoints=nf,
                                                 worst=sorted(((k, v) for k, v in fails.items() if k.startswith("flip")), key=lambda kv: -kv[1])[:6])}
    cg = np.array([c for c in close_gaps if c is not None]).reshape(-1, 2) * 1e3
    good = (cg[:, 0] <= CLOSE_GAP_MAX_MM) & (cg[:, 1] <= CLOSE_HELD_UP_MM)
    cf = float(good.sum() / max(len(close_gaps), 1))          # an unreachable grasp counts as failed
    rep["gates"]["G4b_tail_close"] = dict(pass_=bool(len(close_gaps) and cf >= CLOSE_MIN), closed_frac=round(cf, 3),
                                          n=len(close_gaps), unreachable=sum(c is None for c in close_gaps),
                                          gap_mm_median=round(float(np.median(cg[:, 0])), 2) if len(cg) else None,
                                          gap_mm_max=round(float(cg[:, 0].max()), 2) if len(cg) else None,
                                          held_up_mm_max=round(float(cg[:, 1].max()), 2) if len(cg) else None)
    fmax = max(follow_errs, default=None)
    rep["gates"]["G1b_follow"] = dict(pass_=bool(fmax is not None and fmax <= FOLLOW_MAX_MM * 1e-3), n_moves=len(follow_errs),
                                      max_err_mm=None if fmax is None else round(fmax * 1e3, 2),
                                      n_over=sum(e > FOLLOW_MAX_MM * 1e-3 for e in follow_errs),
                                      self_contacts_at_capture=[(a_, b_, round(d_ * 1e3, 1)) for a_, b_, d_ in self_contacts[:6]])
    bad = [st for st in strokes if st[1] or st[3] > STROKE_PAD_PEN_MM or st[4]]
    rep["gates"]["G4c_lid_strokes"] = dict(pass_=bool(strokes and not bad and None not in probe_offs), n=len(strokes), n_bad=len(bad),
                                           ik_fail_steps=sum(st[1] for st in strokes), max_pad_pen_mm=max((st[3] for st in strokes), default=None),
                                           other_hand_part_on_lid=sum(bool(st[4]) for st in strokes),
                                           max_tilt_deg=max((st[2] for st in strokes), default=None),
                                           max_resist_N=max((st[0] for st in strokes), default=None),
                                           probe_offset_mm=[None if po is None else round(po * 1e3, 2) for po in probe_offs])
    rep["pass"] = all(g["pass_"] for g in rep["gates"].values())
    rep["capabilities"] = dict(untie_and_clear_ribbon=rep["pass"], open_lid=bool(rep["pass"] and rep["optional"]["G7_lid_flip_reach"]["pass_"]))
    return rep


def search_mount(robot, envelope="wide", n=12, n_quick=3):
    """Where to mount the arm: candidates in order of preference (the robot's own mount and capture height first, then
    on the table at decreasing distance from the box, then lower capture poses); the first one whose gates all pass on
    n_quick placements is checked on n placements. The report lists every candidate tried and recommends the mount."""
    from dataclasses import replace
    base = robots.get(robot); ref = robots.reference()
    cx, cy = ref["pinch_cap"][0], ref["pinch_cap"][1]; tz = S.TABLETOP_Z
    mounts = [("config", base.mount_xyz, base.on_stand)] + [
        (f"table y={y} z+{z}", (-0.05, y, tz + z), False) for z in (0.0, 0.12, 0.24) for y in (-0.12, -0.18, -0.24, -0.30)]
    heights = [("config", base.capture_xyz)] + [(f"table+{h}", (cx, cy, tz + h)) for h in (0.40, 0.33, 0.27, 0.22, 0.18)]
    tilts = [base.approach_tilt_deg] + [t for t in (25.0, 45.0) if t != base.approach_tilt_deg]
    tried = []
    for tilt in tilts:
        for hn, cap in heights:
            for mn, xyz, stand in mounts:
                sp = replace(base, mount_xyz=tuple(xyz), on_stand=stand, capture_xyz=tuple(cap), capture_q=(), approach_tilt_deg=tilt)
                sp = robots.calibrate_capture(robot, spec=sp, store=False)
                row = dict(tilt=tilt, mount=mn, capture=hn, capture_reached=sp.meta["capture_reached"], capture_err_mm=sp.meta["capture_err_mm"])
                if not row["capture_reached"]:
                    tried.append(row); continue
                r = run(robot, envelope, n_quick, spec=sp)
                row.update(quick_pass=r["pass"], failed=[g for g, v in r["gates"].items() if not v["pass_"]],
                           reach=r["gates"]["G2_reach"]["reach_frac"])
                tried.append(row)
                if r["pass"]:
                    full = run(robot, envelope, n, spec=sp)
                    full.update(mount_search=tried, recommended_mount=dict(xyz=list(xyz), yaw_deg=base.mount_yaw_deg, on_stand=stand),
                                recommended_capture=dict(xyz=[float(v) for v in cap]) if cap else "reference",
                                recommended_approach_tilt_deg=tilt)
                    return full
    return dict(robot=robot, envelope=envelope, pass_=False, mount_search=tried, pass_note="no candidate mount passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("robot"); ap.add_argument("--envelope", default="wide"); ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out"); ap.add_argument("--search-mount", action="store_true")
    a = ap.parse_args()
    r = search_mount(a.robot, a.envelope, a.n) if a.search_mount else run(a.robot, a.envelope, a.n)
    s = json.dumps(r, indent=1, default=float)
    print(s)
    if a.out:
        open(a.out, "w").write(s)
