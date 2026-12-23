"""A user's arm, from its URDF or MJCF, as a robot of the gift-box cell (robots.RobotSpec + an MJCF fragment for
swap_robot).

The model gives links, joints, limits, inertias and geometry; what it does not say comes from a small robot config
(JSON; robots/configs/*.json, and a URDF example in robots/configs/examples/):

  name            short id; MJCF names get the prefix "<name>_"
  model / urdf    path to the URDF or MJCF; packages: {"pkg": "/abs/dir"} resolves package://pkg/... mesh paths
  arm_joints      the arm's joints in order (IK / control order; 5 to 7)
  gripper         type parallel | jaw | keep | attach, see build()
  fingers         [A, B]: the two bodies that close on each other; A becomes "left" (pinch -y)
  pads            optional: names {"left": [...], "right": [...]} of the model's own pad geoms, or size [half x, y, z]
                  of the pads added on the fingertips' inner faces (default 9 x 1 x 9 mm halves, centred on the
                  pinch; with "to_tip" (default true) stretched down to the fingertips)
  finger_collision  "model" (default) or "pads": the fingers' own collision geoms are replaced by the pads and, behind
                  each pad, a box over the rest of the finger (cut at the pad's back face), for a model whose coarse
                  finger collision reaches past the pads into the jaw gap (compat_check G3b fails); "pads_geoms": the
                  same, but one box per own collision geom (each cut at the pad's back face) instead of one box over
                  all of them, for a finger modelled as several boxes (its shape kept, e.g. the official Panda finger)
  approach        "joint" (default: the last arm joint's axis) or "fingers" (hand_root -> where the fingers meet)
  tcp             optional {"site"} or {"link", "xyz"}: the pinch position (default: derived, see build())
  hand_root       link whose subtree is the hand (contacts on it = what the wrist F/T sensor reads)
  wrist_camera    {"link", "xyz", "rpy" (optical frame: z forward, x right, y down), "width", "height", "fx", "fy",
                   "cx", "cy"} from the user's hand-eye calibration, or "reference" / {"reference": true, "shift": [..]}
                   (the reference camera's pose relative to the pinch, robots.REF, optionally shifted in the pinch frame)
  mount           {"yaw_deg", "xyz", "on_stand"}: where the arm stands in the cell (default: on the robot stand)
  capture         optional {"xyz", "vertical"}: the capture pinch position (default: the reference capture pose)
  home_q          a comfortable configuration (IK nullspace bias for the capture pose)
  kp, kv, effort  position-servo gains / force limit per arm joint (default from the model's limits: kp = 50 effort,
                  kv = 0.0625 kp, the reference arm's damping ratio)
  fold_yaw        default true: a symmetric gripper takes one of two equivalent turns about the vertical: with
                  fold_mode "roll" (default) the one leaving the wrist roll farther from its limits, "short" the shorter
  approach_tilt_deg, tilt_mode  a tilted approach for an arm that cannot point straight down far out: "radial"
                   (default, in the arm's vertical plane), "adaptive" (straight down where the arm reaches it, else
                   the least radial tilt in 5 deg steps up to approach_tilt_deg) or "closing" (about the closing
                   axis, kept horizontal, where reached)
  settle_before_grasp  default true: the arm arrives (pinch within 1 mm, <= 0.6 s) before the gripper closes, as a
                   blocking move on the real arm does (a softer servo lags ~1 cm behind a 1 s descent)
  policy          program parameter deltas validated in the twin for this arm, e.g. {"grasp_dz_mm": 6} (fingertips
                   reaching further below the pinch than the validated hand's) or {"place_dx": .., "place_dy": ..}
  self_filter     default true: the arm and its mount are cut from the depth images (robot self-filter; the real
                   cell renders the URDF at the joint readings with the camera calibration)
  joint_calibration  optional {"offset": [...], "sign": [...]}: motor reading -> model joint angle; kept for the real
                   robot bridge (the twin itself is in model angles)

Missing mesh files are dropped with a warning (kinematics and the remaining collision geometry still load). The
model's own lights are dropped too (the cell's lighting is the scene's): Menagerie's piper.xml (also panda, yam, ur5e)
has a spotlight tracking the gripper that casts shadows; at the capture pose it put the hand's shadow on 41-52 % of the
lid, and the colour model calibrated on that two-tone lid took its lit part for ribbon (coverage read 0.47 at 0.05).
Contacts between the first arm link and the fixed base are excluded (MuJoCo does not filter them; overlapping hulls
there held joint 1 by friction)."""
import json, os, re, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

import giftbox.robots.spec as robots


def _rpy_mat(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _quat(Rm):
    import mujoco
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(Rm, float).ravel()); return q


def _at_least(j, attr, v):
    """Raise a joint's damping / armature to at least v (MjSpec damping is a vector: [linear, ...])."""
    cur = getattr(j, attr)
    if np.ndim(cur):
        a = np.array(cur, float); a[0] = max(a[0], v); setattr(j, attr, a)
    else:
        setattr(j, attr, max(float(cur), v))


def prepare_urdf(cfg, base_dir):
    """URDF text with mesh paths resolved (absolute) or the geometry dropped when the file is missing, and a <mujoco>
    compiler block that keeps visuals and fixed-joint links (the TCP and camera links must stay bodies)."""
    path = (base_dir / cfg["urdf"]).resolve()
    root = ET.parse(path).getroot()
    pk = {k: Path(base_dir / v).resolve() for k, v in cfg.get("packages", {}).items()}
    dropped = []
    for link in root.findall("link"):
        for kind in ("visual", "collision"):
            for el in list(link.findall(kind)):
                m = el.find("geometry/mesh")
                if m is None:
                    continue
                fn = m.get("filename")
                if fn.startswith("package://"):
                    pkg, rest = fn[len("package://"):].split("/", 1)
                    f = pk.get(pkg, Path("/nonexistent")) / rest
                elif fn.startswith("file://"):
                    f = Path(fn[len("file://"):])
                else:
                    f = (path.parent / fn).resolve()
                if f.exists() and f.suffix.lower() in (".stl", ".obj", ".msh"):
                    m.set("filename", str(f))
                else:
                    link.remove(el); dropped.append((link.get("name"), kind, fn))
    for tag in ("transmission", "gazebo"):
        for el in root.findall(tag):
            root.remove(el)
    mj = root.find("mujoco")
    if mj is None:
        mj = ET.SubElement(root, "mujoco")
    comp = mj.find("compiler") if mj.find("compiler") is not None else ET.SubElement(mj, "compiler")
    comp.set("discardvisual", "false"); comp.set("fusestatic", "false"); comp.set("balanceinertia", "true")
    comp.set("strippath", "false")
    return ET.tostring(root, encoding="unicode"), dropped


def _abs_assets(sp, model_dir):
    """Absolute mesh / texture paths (the fragment is written elsewhere)."""
    for kind, d in ((sp.meshes, sp.meshdir), (sp.textures, sp.texturedir)):
        for a in kind:
            if a.file and not os.path.isabs(a.file):
                a.file = str((Path(model_dir) / (d or "") / a.file).resolve())
    sp.meshdir = ""; sp.texturedir = ""


def load_model(cfg, base_dir, keep_actuators=()):
    """MjSpec of the user's model: a URDF (mesh paths resolved, see prepare_urdf) or an MJCF (its actuators removed
    except keep_actuators: the cell adds position servos; its tendons / equalities, e.g. a gripper linkage, stay)."""
    import mujoco
    path = (Path(base_dir) / os.path.expandvars(cfg.get("model") or cfg["urdf"])).resolve()   # $MENAGERIE etc.
    if path.suffix.lower() == ".urdf":
        txt, dropped = prepare_urdf(dict(cfg, urdf=str(path)), Path(base_dir))
        for d in dropped:
            print("urdf_import: dropped", d, file=sys.stderr)
        tmp = Path(base_dir) / f".urdf_import_{os.getpid()}.urdf"; tmp.write_text(txt)
        try:
            ch = mujoco.MjSpec.from_file(str(tmp))
        finally:
            tmp.unlink()
    else:
        ch = mujoco.MjSpec.from_file(str(path))
        _abs_assets(ch, path.parent)
        for a in list(ch.actuators):
            if a.name not in keep_actuators:
                ch.delete(a)
    for k in list(ch.keys):
        ch.delete(k)
    _drop_lights(ch, path.name)
    ch.option.integrator = 0
    return ch, path


def _drop_lights(sp, what):
    """Remove a model's own lights: the cell keeps the scene's lighting (see the module doc)."""
    for l in list(sp.lights):
        print("urdf_import: dropped light", repr(l.name), "of", what, file=sys.stderr)
        sp.delete(l)


def _limits(m, jid):
    """(lo, hi) of joint jid; unlimited (continuous) joints: +-inf."""
    return (float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])) if m.jnt_limited[jid] else (-np.inf, np.inf)


def _subtree_geoms(m, body):
    b0 = m.body(body).id
    return [g for g in range(m.ngeom) if _in_subtree(m, m.geom_bodyid[g], b0) and (m.geom_contype[g] or m.geom_conaffinity[g])]


def _finger_geoms(m, fingers, pad_names=None):
    """The geoms the fingers close with: the model's own pad geoms when named (pads.names: left = fingers[0]), else
    the collision geoms of each finger's subtree without the other finger's (a jaw can be the other's child)."""
    if pad_names:
        return [m.geom(n).id for n in pad_names["left"]], [m.geom(n).id for n in pad_names["right"]]
    A, B = set(_subtree_geoms(m, fingers[0])), set(_subtree_geoms(m, fingers[1]))
    if A <= B:
        B = B - A
    elif B <= A:
        A = A - B
    return sorted(A), sorted(B)


def _settle(ch, grip_act, ctrl, arm_joints, home=None, t=2.0):
    """The gripper driven to ctrl with the arm held (gravity off, no other contact): (model, data) after t s."""
    import mujoco
    m = ch.compile(); m.opt.gravity[:] = 0; d = mujoco.MjData(m)
    if home is not None:
        for jn, q in zip(arm_joints, home):
            d.qpos[m.jnt_qposadr[m.joint(jn).id]] = q
    for jn in arm_joints:                              # hold the arm where it is (servo targets = positions)
        a = next((i for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                  and m.actuator_trnid[i, 0] == m.joint(jn).id), None)
        if a is not None:
            d.ctrl[a] = d.qpos[m.jnt_qposadr[m.joint(jn).id]]
    d.ctrl[m.actuator(grip_act).id] = ctrl
    for _ in range(int(t / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return m, d


def _touch_angle(m, jn, closed, opened, fingers, step=0.002, pad_names=None):
    """Jaw angle, going from open toward closed, where the two fingers' geoms first touch (else `closed`)."""
    import mujoco
    d = mujoco.MjData(m); a = m.jnt_qposadr[m.joint(jn).id]
    GA, GB = _finger_geoms(m, fingers, pad_names)
    beyond = closed + np.sign(closed - opened) * 0.3       # the pads may only meet past the model's closing limit
    n = int(abs(opened - beyond) / step) + 1
    for q in np.linspace(opened, beyond, n):
        d.qpos[a] = q; mujoco.mj_kinematics(m, d)
        if min(mujoco.mj_geomDistance(m, d, ga, gb, 0.01, np.zeros(6)) for ga in GA for gb in GB) <= 0.0:
            return float(q)
    return float(closed)


def build(cfg, base_dir=Path(".")):
    """(fragment MJCF text, RobotSpec) for the robot config.

    gripper.type:
      parallel  one or two prismatic finger joints (closed at 0; opening direction from the joint ranges): coupled,
                one tendon servo (ctrl 0..255 = closed..open), constant squeeze at full close
      jaw       one revolute jaw against a fixed one (e.g. SO-101): servo on the joint (closed / open angles)
      keep      the model's own gripper actuator (gripper.actuator; closed_ctrl / open_ctrl), e.g. a linkage gripper
      attach    a gripper model attached at gripper.attach_site / attach_to (e.g. Menagerie robotiq_2f85/2f85.xml) with
                its own actuator (gripper.actuator)
    fingers: [A, B], the two bodies that close on each other (fingertips; for a jaw: moving, fixed). The pinch point, its
    axes and the left / right sides come from simulating the gripper closed and open: pinch = where the fingers meet,
    at the reference arm's height above the fingertips; z = the last arm joint's axis, toward the fingers (approach);
    y = the closing direction, A on -y
    ("left"). A jaw's pinch sits gripper.pinch_gap_mm (default 4) off the fixed jaw, into the opening.
    tcp.site or tcp.link + xyz overrides the pinch position. Pads (contact sensing) are added on the
    fingers' inner faces at the pinch (or pads.names lists the model's own pad geoms)."""
    import mujoco
    base_dir = Path(base_dir)
    gr = cfg["gripper"]; gtype = gr["type"]; gpre = "g_" if gtype == "attach" else ""
    ch, mpath = load_model(cfg, base_dir, keep_actuators=(gr["actuator"],) if gtype == "keep" else ())
    for jn in cfg["arm_joints"]:
        j = ch.joint(jn)
        _at_least(j, "damping", cfg.get("damping", 1.0)); _at_least(j, "armature", cfg.get("armature", 0.1))
    if gtype == "attach":
        gp = (base_dir / os.path.expandvars(gr["model"])).resolve()
        gs = mujoco.MjSpec.from_file(str(gp)); _abs_assets(gs, gp.parent)
        for k in list(gs.keys):
            gs.delete(k)
        _drop_lights(gs, gp.name)
        gs.option.integrator = 0
        if "attach_site" in gr:
            m_ = ch.compile(); sid = m_.site(gr["attach_site"]).id
            body, pos, quat = m_.body(m_.site_bodyid[sid]).name, m_.site_pos[sid].copy(), m_.site_quat[sid].copy()
        else:
            body, pos, quat = gr["attach_to"], gr.get("xyz", [0, 0, 0]), _quat(_rpy_mat(gr.get("rpy", [0, 0, 0])))
        ch.attach(gs, frame=ch.body(body).add_frame(pos=pos, quat=quat), prefix=gpre)
    m0 = ch.compile()
    # The first arm link turns on the fixed base. MuJoCo filters parent-child contacts, but not with bodies welded to the
    # world, so overlapping collision hulls of the base and the first link touch. Their friction held joint 1 at its
    # effort limit (Menagerie Gen3: 12 mm overlap; the Drake Panda URDF: up to 90 mm), with the hand 6-8 cm off.
    b1 = int(m0.jnt_bodyid[m0.joint(cfg["arm_joints"][0]).id])
    for b in range(1, m0.nbody):
        if m0.body_weldid[b] == 0:
            ch.add_exclude(bodyname1=m0.body(b).name, bodyname2=m0.body(b1).name)
    fingers = [gpre + f for f in cfg["fingers"]]
    # geoms where the fingers meet (meeting point, jaw stop): pads.meet_names, else pads.names, else the fingers'
    # collision geoms; pads.names are also the sensing pads (otherwise pads are added on the inner faces)
    pn = cfg.get("pads", {}).get("meet_names") or cfg.get("pads", {}).get("names")
    pnames = {s: [gpre + n for n in pn[s]] for s in ("left", "right")} if pn else None
    # ---- gripper actuation: actuator name, ctrl closed / open, mode for sim.robot.Robot, squeeze
    gj = []
    if gtype == "parallel":
        gj = gr["joints"]; sg = []
        for jn in gj:
            lo, hi = _limits(m0, m0.joint(jn).id)
            assert min(abs(lo), abs(hi)) <= 0.003, f"{jn}: expected one end of the range near 0 (closed), range {lo, hi}"
            sg.append(1.0 if abs(hi) >= abs(lo) else -1.0)          # opening direction
        ten = ch.add_tendon(name="split")
        for jn, s_ in zip(gj, sg):
            ten.wrap_joint(jn, s_ / len(gj))
            # the closed stop where the pads meet (0): some models allow a few mm past it (the fingers would cross
            # under the squeeze, the finger pair's contacts being excluded)
            j = ch.joint(jn); rg = list(j.range)
            if s_ > 0:
                rg[0] = 0.0
            else:
                rg[1] = 0.0
            j.range = rg
        coupled = any({m0.joint(int(m0.eq_obj1id[e])).name, m0.joint(int(m0.eq_obj2id[e])).name} == set(gj)
                      for e in range(m0.neq) if m0.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT)
        if len(gj) == 2 and not coupled:
            ch.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=gj[0], name2=gj[1],
                            data=[0, sg[0] * sg[1], 0, 0, 0] + [0] * 7, solref=[0.005, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
        k_g, closed, opened, fr_ = 100.0, 0.0, float(gr["open_m"]), float(gr.get("force", 100.0))
        trn, tgt = mujoco.mjtTrn.mjTRN_TENDON, "split"
    elif gtype == "jaw":
        gj = [gr["joint"]]; closed, opened = float(gr["closed"]), float(gr["open"])
        k_g, fr_ = float(gr.get("kp", 20.0)), float(gr.get("force", 3.5)); trn, tgt = mujoco.mjtTrn.mjTRN_JOINT, gj[0]
        # the jaws touch before the joint's closing limit (and the moving jaw's contacts with its parent, the fixed
        # jaw, are filtered): scan for the angle where they meet and make it the hard closing stop
        closed = _touch_angle(m0, gj[0], closed, opened, fingers, pad_names=pnames)
        j = ch.joint(gj[0]); rg = list(j.range)
        if opened > closed:
            rg[0] = closed
        else:
            rg[1] = closed
        j.range = rg
    if gtype in ("parallel", "jaw"):
        for jn in gj:
            j = ch.joint(jn)
            j.solref_limit = [0.002, 1.0]; j.solimp_limit = [0.99, 0.999, 0.0005, 0.5, 2.0]     # hard mechanical stop
            _at_least(j, "armature", 0.1 if gtype == "parallel" else 0.01); _at_least(j, "damping", 1.0 if gtype == "parallel" else 0.1)
        ch.add_actuator(name="gripper", trntype=trn, target=tgt, ctrlrange=[0, 255], ctrllimited=1,
                        forcerange=[-fr_, fr_], forcelimited=1, gainprm=[k_g * (opened - closed) / 255.0] + [0] * 9,
                        biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[k_g * closed, -k_g, -0.1 * k_g] + [0] * 7)
        grip_act, c_closed, c_open = "gripper", 0.0, 255.0
        squeeze = float(gr.get("squeeze_N", 10.0)) * (1.0 if opened > closed else -1.0)
        ch.add_exclude(bodyname1=fingers[0], bodyname2=fingers[1])
    else:
        grip_act = gpre + gr["actuator"]; c_closed, c_open = float(gr.get("closed_ctrl", 255)), float(gr.get("open_ctrl", 0))
        squeeze = float(gr.get("squeeze_N", 0.0))
        if gtype == "keep":          # the pads added below must not push each other apart: the linkage closes the hand
            ch.add_exclude(bodyname1=fingers[0], bodyname2=fingers[1])
    if c_closed > c_open:
        assert c_open == 0.0, "a gripper closed at high ctrl must open at 0 (2F-85 convention)"
        grip_mode = "2f85"
    else:
        grip_mode = "linear"
    grip_mode_pre = grip_mode
    # ---- arm position servos
    for i, jn in enumerate(cfg["arm_joints"]):
        jid = m0.joint(jn).id
        eff = float(m0.jnt_actfrcrange[jid, 1]) if m0.jnt_actfrclimited[jid] else float(cfg.get("effort", 87.0))
        # damping kv = 0.0625 kp (a UR arm's servo ratio: 1600 / 100, 350 / 20). 0.1 kp lagged 2.1-2.4 mm behind a 20 mm/s
        # descent (1.3 mm at 0.0625) and the lid probe, which stops on force, read the lid that much low
        kp = (cfg.get("kp") or [None] * 99)[i] or 50.0 * eff; kv = (cfg.get("kv") or [None] * 99)[i] or 0.0625 * kp
        lo, hi = _limits(m0, jid)
        kw = dict(ctrlrange=[lo, hi], ctrllimited=1) if np.isfinite(lo) else dict(ctrllimited=0)
        ch.add_actuator(name=f"a_{jn}", trntype=mujoco.mjtTrn.mjTRN_JOINT, target=jn, gainprm=[kp] + [0] * 9,
                        biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -kp, -kv] + [0] * 7,
                        forcerange=[-eff, eff], forcelimited=1, **kw)
    # ---- pinch point and axes from the gripper closed and open
    home = cfg.get("home_q")
    mc, dc = _settle(ch, grip_act, c_closed, cfg["arm_joints"], home)
    mo, do = _settle(ch, grip_act, c_open, cfg["arm_joints"], home)
    GA, GB = _finger_geoms(mc, fingers, pnames)
    pts, best = [], 1.0
    for ga in GA:
        for gb in GB:
            ft = np.zeros(6); dd = mujoco.mj_geomDistance(mc, dc, ga, gb, 0.02, ft)
            best = min(best, dd)
            if dd < 0.004:
                pts.append((ft[:3] + ft[3:]) / 2)
    assert pts, f"the fingers do not meet when closed (closest {best * 1e3:.1f} mm)"
    pts = np.array(pts)
    meet = pts.mean(0)
    # approach = the axis of the arm's last joint (the wrist roll / tool axis), pointing toward the fingers: turning
    # that joint turns the hand about the approach (an arm with < 6 joints can then still reach any yaw top-down)
    # (config approach = "fingers": the line from the hand root to where the fingers meet instead, for a hand whose
    # fingers close off the last joint's axis and whose wrist limits leave little room, e.g. the YAM)
    if cfg.get("approach", "joint") == "fingers":
        z = meet - dc.xpos[mc.body(cfg["hand_root"]).id]; z /= np.linalg.norm(z)
    else:
        jl = mc.joint(cfg["arm_joints"][-1]).id
        z = dc.xaxis[jl].copy(); z /= np.linalg.norm(z)
        if (meet - dc.xanchor[jl]) @ z < 0:
            z = -z
    def moved(fb):                                  # the meeting point, carried by finger fb from closed to open
        b = mc.body(fb).id; loc = dc.xmat[b].reshape(3, 3).T @ (meet - dc.xpos[b])
        return do.xpos[b] + do.xmat[b].reshape(3, 3) @ loc - meet
    dA, dB = moved(fingers[0]), moved(fingers[1])
    y = dB - dA; y -= (y @ z) * z; y /= np.linalg.norm(y)               # A moves along -y when opening: A = left
    Rw = np.stack([np.cross(y, z), y, z], axis=1)
    open_w = float(np.linalg.norm(dB - dA))
    open_scale = float(gr.get("open_scale", max(1.0, 0.085 / max(open_w, 1e-3))))   # grip fractions = 2F-85 widths
    # pinch height: the program puts the pinch ~11-14 mm above the lid at a tail; the reference arm's fingertips are
    # REF_TIP below its pinch with the gripper at the approach opening (grip 0.45). Same here: the hand's lowest point
    # at the approach opening, REF_TIP below the pinch; laterally, the pinch is where the fingers meet.
    REF_TIP = float(cfg.get("pads", {}).get("tip_below_pinch_m", 0.016))    # reference arm (2F-85), grip 0.45: 16.0 mm
    c_app = c_open * min(1.0, 0.45 * open_scale) if grip_mode_pre == "linear" else 255.0 * (1 - 0.45)
    ma, da = _settle(ch, grip_act, c_app, cfg["arm_joints"], home)
    root = ma.body(cfg["hand_root"]).id; tip_z = -np.inf
    sg = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    for g in range(ma.ngeom):
        if (ma.geom_contype[g] or ma.geom_conaffinity[g]) and _in_subtree(ma, ma.geom_bodyid[g], root):
            P = da.geom_xpos[g] + (ma.geom_aabb[g, :3] + sg * ma.geom_aabb[g, 3:]) @ da.geom_xmat[g].reshape(3, 3).T
            # the same hand pose as dc (arm held at home): compare along z from the closed meeting point
            tip_z = max(tip_z, float(np.max((P - meet) @ z)))
    zs = (pts - meet) @ z                                            # the meeting region along the approach
    # pads.pinch_clip_h: the margin into the meeting region (default the pad half-height), so that resizing the pads
    # can leave the pinch where it was
    h = float(cfg.get("pads", {}).get("pinch_clip_h", cfg.get("pads", {}).get("size", [0.009, 0.001, 0.009])[2]))
    lo_z, hi_z = float(zs.min()) + min(0.003, h), float(zs.max()) - min(0.003, h)
    pinch_w = meet + float(np.clip(tip_z - REF_TIP, min(lo_z, hi_z), max(lo_z, hi_z))) * z
    tcp = cfg.get("tcp", {})
    if "site" in tcp:
        sid = mc.site(gpre + tcp["site"] if gtype == "attach" else tcp["site"]).id; pinch_w = dc.site_xpos[sid].copy()
    elif "link" in tcp:
        b = mc.body(tcp["link"]).id; pinch_w = dc.xpos[b] + dc.xmat[b].reshape(3, 3) @ np.array(tcp["xyz"], float)
    pinch_face = pinch_w.copy()                     # where the fingers' inner faces meet (the pads go there)
    if gtype == "jaw" and not tcp:
        # a jaw closes onto a fixed jaw: the jaws meet at the fixed jaw's face, so a pinch there puts that jaw on the
        # strip as the hand comes down (SO-101: it landed on the tail). The pinch (what the program aims at the strip)
        # sits gripper.pinch_gap_mm (default 4) into the opening instead: the fixed jaw comes down beside the strip
        # and the moving jaw pushes the strip that far onto it. The pads stay on the jaws' faces
        pinch_w = pinch_w - 1e-3 * float(gr.get("pinch_gap_mm", 4.0)) * Rw[:, 1]
    host = cfg.get("pinch_body") or (gpre + gr["pinch_body"] if gtype == "attach" else cfg["hand_root"])
    hb = mc.body(host).id; Ph, Rh = dc.xpos[hb], dc.xmat[hb].reshape(3, 3)
    pt, Rt = Rh.T @ (pinch_w - Ph), Rh.T @ Rw
    ch.body(host).add_site(name="pinch", pos=pt, quat=_quat(Rt), size=[0.005, 0, 0], group=5)
    # ---- pads
    if "names" in cfg.get("pads", {}) and cfg.get("finger_collision", "model") in ("pads", "pads_geoms"):
        raise ValueError("finger_collision 'pads' works with the added pads (no pads.names)")
    if "names" in cfg.get("pads", {}):
        pads = tuple(tuple(gpre + n for n in cfg["pads"]["names"][s]) for s in ("left", "right"))
    else:
        hs = np.array(cfg.get("pads", {}).get("size", [0.009, 0.001, 0.009]), float)
        # the pads reach down to the fingertips (pads.to_tip, default true), as the reference arm's do: a finger
        # running on below its pad meets the lid and the ribbon first (Piper: 7 mm below; the lid probe stopped on the
        # bare finger, the strokes dragged it over the lid at 25-360 N and ribbon caught on it unseen by the pads)
        dz_pad = 0.0
        hs_side = {}; dz_side = {}                  # per pad, when pads.to_tip is "per_finger"
        tip_mode = cfg.get("pads", {}).get("to_tip", True)
        if tip_mode:
            s_p = float((pinch_face - meet) @ z); s_tf = {}
            fids = [mc.body(fb).id for fb in fingers]
            for fb, fid, oid in ((fingers[0], fids[0], fids[1]), (fingers[1], fids[1], fids[0])):
                s_tf[fb] = -np.inf
                for g in range(mc.ngeom):
                    gb_ = mc.geom_bodyid[g]
                    if not ((mc.geom_contype[g] or mc.geom_conaffinity[g]) and _in_subtree(mc, gb_, fid)):
                        continue
                    if tip_mode == "per_finger" and _in_subtree(mc, gb_, oid) and _in_subtree(mc, oid, fid):
                        continue                    # the other finger hangs off this one (a jaw on the fixed jaw)
                    Rg = dc.geom_xmat[g].reshape(3, 3)
                    if mc.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                        k = mc.geom_dataid[g]
                        P = dc.geom_xpos[g] + mc.mesh_vert[mc.mesh_vertadr[k]:mc.mesh_vertadr[k] + mc.mesh_vertnum[k]] @ Rg.T
                    else:
                        P = dc.geom_xpos[g] + (mc.geom_aabb[g, :3] + sg * mc.geom_aabb[g, 3:]) @ Rg.T
                    s_tf[fb] = max(s_tf[fb], float(np.max((P - meet) @ z)))
            s_t = max(s_tf.values())
            if tip_mode == "per_finger":
                # each pad runs to its own finger's tip, not past it (SO-101: the moving jaw ends ~3 mm above the
                # fixed jaw's tip; a pad reaching the lower tip on both fingers grips where the real jaw has nothing)
                for side, fb in (("left", fingers[0]), ("right", fingers[1])):
                    lo_, hi_ = s_p - hs[2], max(s_tf[fb] + 0.0002, s_p + hs[2])
                    hs_side[side] = np.array([hs[0], hs[1], (hi_ - lo_) / 2]); dz_side[side] = (hi_ + lo_) / 2 - s_p
                print("PADS per finger: tips (mm from the meeting point along the approach)",
                      {k: round(v * 1e3, 1) for k, v in s_tf.items()}, "pinch face", round(s_p * 1e3, 1), flush=True)
            elif s_t > s_p + hs[2]:
                lo_, hi_ = s_p - hs[2], s_t + 0.0002                    # just past the tip: the pads touch first
                hs = np.array([hs[0], hs[1], (hi_ - lo_) / 2]); dz_pad = (hi_ + lo_) / 2 - s_p
        if cfg.get("finger_collision", "model") in ("pads", "pads_geoms"):   # before the pads are added (geom order)
            _pads_as_finger_collision(ch, mc, dc, fingers, pinch_face, Rw, 2 * hs[1],
                                      per_geom=cfg.get("finger_collision") == "pads_geoms")
        for side, sgn, fb in (("left", -1.0, fingers[0]), ("right", 1.0, fingers[1])):
            hs_p = hs_side.get(side, hs); dz_p = dz_side.get(side, dz_pad)
            b = mc.body(fb).id; Pb, Rb = dc.xpos[b], dc.xmat[b].reshape(3, 3)
            c_world = pinch_face + Rw @ np.array([0.0, sgn * hs_p[1], dz_p])  # inner faces meet there
            ch.body(fb).add_geom(name=f"{side}_pad1", type=mujoco.mjtGeom.mjGEOM_BOX, size=hs_p, pos=Rb.T @ (c_world - Pb),
                                 quat=_quat(Rb.T @ Rw), rgba=[0.2, 0.2, 0.2, 1], friction=[0.7, 0.005, 0.0001], mass=0.001)
        pads = (("left_pad1",), ("right_pad1",))
    # ---- wrist camera
    wc = cfg.get("wrist_camera", "reference")
    if wc == "reference" or (isinstance(wc, dict) and wc.get("reference")):
        # the reference arm's pose relative to the pinch, optionally shifted (pinch frame, m): a sim stand-in for
        # where the user's camera would be, clear of a bulkier hand
        ref = robots.reference(); sh = np.array(wc.get("shift", [0, 0, 0]) if isinstance(wc, dict) else [0, 0, 0], float)
        cam_p = pt + Rt @ (ref["rel_p"] + sh); cam_R = Rt @ ref["rel_R"]; cam_link = host
        intr = dict(resolution=ref["resolution"], sensor_size=ref["sensorsize"], focal_pixel=ref["focalpixel"],
                    principal_pixel=ref["principalpixel"])
    elif isinstance(wc, dict) and "model_camera" in wc:
        # the model's own wrist camera (e.g. SO-101's), as a pinhole camera of the given resolution
        m_ = ch.compile(); ci = m_.camera(wc["model_camera"]).id
        cam_link = m_.body(m_.cam_bodyid[ci]).name; cam_p = m_.cam_pos[ci].copy()
        cam_R = np.zeros(9); mujoco.mju_quat2Mat(cam_R, m_.cam_quat[ci]); cam_R = cam_R.reshape(3, 3)
        W, H = int(wc.get("width", 640)), int(wc.get("height", 480))
        f = H / 2 / np.tan(np.radians(float(m_.cam_fovy[ci])) / 2)
        intr = dict(resolution=[W, H], sensor_size=[1.0, 1.0], focal_pixel=[f, f], principal_pixel=[0.0, 0.0])
    else:
        cam_link = wc["link"]; cam_p = np.array(wc["xyz"], float)
        cam_R = _rpy_mat(wc.get("rpy", [0, 0, 0])) @ np.diag([1.0, -1.0, -1.0])      # optical (z fwd, y down) -> MuJoCo
        W, H = int(wc["width"]), int(wc["height"])
        intr = dict(resolution=[W, H], sensor_size=[1.0, 1.0], focal_pixel=[wc["fx"], wc["fy"]],
                    principal_pixel=[wc["cx"] - W / 2, wc["cy"] - H / 2])
    pre = cfg["name"] + "_"
    par = mujoco.MjSpec()
    fr = par.worldbody.add_frame(pos=[0, 0, 0], quat=[1, 0, 0, 0])
    par.attach(ch, frame=fr, prefix=pre)
    par.body(pre + cam_link).add_camera(name="wrist_rgb", pos=cam_p, quat=_quat(cam_R), **intr)
    xml = par.to_xml()
    mm = par.compile()
    root_id = mm.body(pre + cfg["hand_root"]).id
    hand = [mm.body(b).name for b in range(mm.nbody) if _in_subtree(mm, b, root_id)]
    mt = cfg.get("mount", {}); cap = cfg.get("capture", "reference")
    spec = robots.RobotSpec(
        name=cfg["name"], arm_joints=tuple(pre + j for j in cfg["arm_joints"]),
        arm_actuators=tuple(pre + f"a_{j}" for j in cfg["arm_joints"]), grip_actuator=pre + grip_act,
        pinch_site=pre + "pinch", pads=tuple(tuple(pre + n for n in side) for side in pads), hand_prefixes=tuple(hand),
        grip=grip_mode, open_ctrl=c_open if grip_mode == "linear" else 255.0, open_scale=open_scale,
        squeeze_N=squeeze, ik="dls", mount_yaw_deg=float(mt.get("yaw_deg", 0.0)), base_body=pre + _root_link(mm, pre),
        approach_tilt_deg=float(cfg.get("approach_tilt_deg", 0.0)), policy=cfg.get("policy"),
        meta=dict(joint_calibration=cfg.get("joint_calibration"), model=str(mpath), finger_open_m=round(open_w, 4),
                  finger_meet_mm=round(best * 1e3, 2)),
        fold_yaw=bool(cfg.get("fold_yaw", True)), mount_xyz=tuple(mt.get("xyz", (0.0, 0.0, 0.0))),
        on_stand=bool(mt.get("on_stand", True)), capture_xyz=tuple(cap["xyz"]) if isinstance(cap, dict) and "xyz" in cap else (),
        capture_vertical=bool(cap.get("vertical", len(cfg["arm_joints"]) < 6) if isinstance(cap, dict) else len(cfg["arm_joints"]) < 6),
        self_filter=bool(cfg.get("self_filter", True)), tilt_mode=str(cfg.get("tilt_mode", "radial")),
        settle_before_grasp=bool(cfg.get("settle_before_grasp", True)), extent_mesh=True,
        fold_mode=str(cfg.get("fold_mode", "roll")))
    return xml, spec


def _pads_as_finger_collision(ch, mc, dc, fingers, pinch_face, Rw, pad_t, per_geom=False):
    """finger_collision "pads": each finger's own collision geoms stop colliding and one box takes their place, over
    their extent in the pinch frame but cut at the pad's back face, so that only the pads reach into the jaw gap.
    (Drake's Panda URDF models each finger as two 12 mm spheres that cross the midline ~5 mm when closed: they held
    the ribbon with the pads 4.5 mm off it.) mc / dc: the gripper closed, the pads meeting at pinch_face."""
    import mujoco
    sg = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    for fb, other, sgn, side in ((fingers[0], fingers[1], -1.0, "left"), (fingers[1], fingers[0], 1.0, "right")):
        f0, o0 = mc.body(fb).id, mc.body(other).id
        bodies = [b for b in range(mc.nbody) if _in_subtree(mc, b, f0) and not _in_subtree(mc, b, o0)]
        Q = []
        for b in bodies:
            sb = ch.body(mc.body(b).name); sgeoms = list(sb.geoms)
            assert len(sgeoms) == mc.body_geomnum[b], f"{mc.body(b).name}: spec / model geoms differ"
            for k, sgm in enumerate(sgeoms):
                g = int(mc.body_geomadr[b]) + k
                if not (mc.geom_contype[g] or mc.geom_conaffinity[g]):
                    continue
                Rg = dc.geom_xmat[g].reshape(3, 3)
                if mc.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    i = mc.geom_dataid[g]
                    P = dc.geom_xpos[g] + mc.mesh_vert[mc.mesh_vertadr[i]:mc.mesh_vertadr[i] + mc.mesh_vertnum[i]] @ Rg.T
                else:
                    P = dc.geom_xpos[g] + (mc.geom_aabb[g, :3] + sg * mc.geom_aabb[g, 3:]) @ Rg.T
                Q.append((P - pinch_face) @ Rw)
                sgm.contype = 0; sgm.conaffinity = 0
        if not Q:
            continue
        groups = [(f"{side}_finger_box{k}", q) for k, q in enumerate(Q)] if per_geom else [(f"{side}_finger_box", np.concatenate(Q))]
        for gname, Qg in groups:
            lo, hi = Qg.min(0), Qg.max(0)
            if sgn < 0:
                lo[1], hi[1] = lo[1], min(hi[1], -pad_t)
            else:
                lo[1], hi[1] = max(lo[1], pad_t), hi[1]
            if hi[1] - lo[1] < 1e-4:
                continue
            b = mc.body(fb).id; Pb, Rb = dc.xpos[b], dc.xmat[b].reshape(3, 3)
            c_world = pinch_face + Rw @ ((lo + hi) / 2)
            ch.body(fb).add_geom(name=gname, type=mujoco.mjtGeom.mjGEOM_BOX, size=(hi - lo) / 2,
                                 pos=Rb.T @ (c_world - Pb), quat=_quat(Rb.T @ Rw), rgba=[0.6, 0.6, 0.6, 0.3],
                                 group=3, mass=0.0)


def _in_subtree(m, b, root):
    while b > 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def _root_link(m, pre):
    b = next(i for i in range(1, m.nbody) if m.body_parentid[i] == 0)
    return m.body(b).name[len(pre):]


def register(cfg_path):
    """Load a robot config, build its fragment and spec, and make it available to robots.swap_robot / robots.get."""
    cfg_path = Path(cfg_path).resolve()
    cfg = json.loads(cfg_path.read_text())
    xml, spec = build(cfg, cfg_path.parent)
    robots.SPECS[spec.name] = spec
    robots.FRAGMENTS[spec.name] = lambda: xml
    robots.HOME_Q[spec.name] = tuple(cfg.get("home_q", ()))
    robots.CONFIG[spec.name] = cfg
    return spec
