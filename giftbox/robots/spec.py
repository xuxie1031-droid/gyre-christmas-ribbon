"""Robot descriptions for the gift-box cell.

The program talks to the robot through a few things only: the pinch point (a site: z along the approach, y along the
closing direction, the left pad on -y), a grip command in [0, 1] (1 = open), the two finger pads (contact sensing),
the hand's bodies (the wrist F/T sensor measures contacts on them), a wrist RGB-D camera called `wrist_rgb`, the arm
joints (IK) and a capture configuration. `RobotSpec` names those things for one arm + gripper.

The cell (cell/cell.xml) has no robot. Every arm, the reference UR5e + Robotiq 2F-85 included, comes from a robot
config (robots/configs/<name>.json, see robots/urdf_import.py) and is attached to the cell as a prefixed MJCF fragment (a
Menagerie model, or a URDF converted to MJCF), mounted on the robot stand (or a pedestal): `swap_robot`. The wrist
camera is placed at the reference pose relative to the pinch point (REF), and the capture pose puts the pinch at the
reference capture pose, so what the program sees from its capture pose does not depend on the arm."""
import os
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

MENAGERIE = Path(os.environ.get("MENAGERIE", "~/.cache/robot_descriptions/mujoco_menagerie")).expanduser()
os.environ.setdefault("MENAGERIE", str(MENAGERIE))   # robot configs name models as $MENAGERIE/...

TWIN_SCENE = Path(__file__).resolve().parents[1] / "sim" / "cell" / "cell.xml"
TABLE_TOP_Z = -0.18784392        # the cell's table top (sim.scene.TABLETOP_Z)
DEFAULT_ROBOT = "ur5e"           # the reference arm (robots/configs/ur5e.json: Menagerie UR5e + Robotiq 2F-85)

# The reference capture pose and wrist camera, in the cell frame. Capture: the pinch 45 cm above the table, over the
# box's robot-side edge, approach tilted ~3 deg from vertical. Wrist camera: a 1280x720 D435-class colour stream
# riding on the gripper, 65 mm off the pinch axis and 127 mm above the pinch, looking down past the fingers; pose
# relative to the pinch frame (rel_p, rel_R) and intrinsics in pixels.
REF = dict(
    rel_p=np.array([0.06526213430000012, -0.0009931045249999897, -0.1265796797000002]),
    rel_R=np.array([[0.00377655540006356, -0.9925942330478704, 0.12141839296179142],
                    [-0.9996741259154582, -0.0006820006199006579, 0.02551816706432932],
                    [-0.025246378046738068, -0.12147519662576471, -0.9922733479239766]]),
    resolution=[1280, 720], sensorsize=[1.0, 1.0],
    focalpixel=[912.3725128173828, 912.11594581604], principalpixel=[-9.29150402545929, -2.986999489367008],
    pinch_cap=np.array([-0.09531590383237251, -0.4298376198603533, 0.2624794411993534]),
    R_cap=np.array([[-0.018731382763652826, -0.9996735415422747, -0.017376583095915943],
                    [-0.998652652345655, 0.01954782577206937, -0.048070390788663174],
                    [0.04839437222189687, 0.016452745907980286, -0.9986927915477]]))


def reference():
    """The reference capture pose and wrist camera (REF)."""
    return REF


@dataclass(frozen=True)
class RobotSpec:
    name: str
    arm_joints: tuple            # joint names, in IK / ctrl order
    arm_actuators: tuple         # position actuators of those joints
    grip_actuator: str
    pinch_site: str
    pads: tuple                  # (left geom names, right geom names); the first pad's frame has y across the gap
    hand_prefixes: tuple         # bodies of the hand (contacts on them are what the wrist F/T sensor reads)
    grip: str                    # "2f85": a Robotiq 2F-85 (ctrl 255 = closed, gain overdrive on full close)
                                 # "linear": ctrl = open_ctrl * opening (Panda-style), constant squeeze at full close
    open_ctrl: float = 255.0     # linear: ctrl of the fully open gripper
    open_scale: float = 1.0      # linear: opening fraction of this gripper for the program's grip=1 (2F-85 width match)
    squeeze_N: float = 0.0       # linear: constant closing force (actuator units) added when fully closed
    capture_q: tuple = ()        # arm configuration at the capture pose (pinch at the reference capture pose)
    ik: str = "dls"              # damped least squares with joint limits and a nullspace bias
    mount_yaw_deg: float = 0.0   # fragment robots: base yaw on the stand (the arm's +x toward the table = -y)
    base_body: str = ""          # fragment robots: the root body (excluded from contact with the stand)
    meta: dict = None            # e.g. the motor calibration of an imported URDF (for the real-robot bridge)
    fold_yaw: bool = False       # symmetric parallel gripper on a wrist with limited roll: a turn about the vertical of
                                 # more than 90 deg is replaced by the equivalent one 180 deg shorter (closing along -u
                                 # instead of u: same grasp, pads swapped). A UR wrist turns +-360 deg: off.
    mount_xyz: tuple = (0.0, 0.0, 0.0)  # fragment robots: base position in the cell (the stand top is at the origin)
    on_stand: bool = True        # False: the stand is removed (e.g. a small arm clamped to the table)
    capture_xyz: tuple = ()      # pinch position of the capture pose in the cell; () = the reference arm's
    approach_tilt_deg: float = 0.0  # > 0: the hand approaches tilted this much from the vertical, away from the arm's
                                 # base axis, in the vertical plane through it (an arm that cannot point straight down
                                 # far out, or has 5 joints); the program still plans top-down (see radial_tilt)
    policy: dict = None          # CapParams overrides for this arm (e.g. where the tail is laid down), validated in sim
    capture_vertical: bool = False  # capture rotation with the approach exactly vertical (the reference arm's is
                                 # tilted ~3 deg; an arm with < 6 joints can only tilt in its own vertical plane)
    tilt_mode: str = "radial"    # how a tilted approach (approach_tilt_deg) is made. "radial": in the arm's vertical
                                 # plane (any arm; the closing axis tilts with it when it has a radial component).
                                 # "closing": about the closing axis, which stays horizontal (both fingers at the
                                 # planned height, closing straight across, as top-down), where the arm reaches it;
                                 # else radial. "adaptive": straight down where reached, else the least radial tilt
                                 # (5 deg steps up to approach_tilt_deg): a grasp then is as the reference arm's.
    settle_before_grasp: bool = False  # wait for the arm to arrive before closing (imported arms: their servos lag)
    fold_mode: str = "short"     # fold_yaw's pick of the two turns that close along +-u: "short" the one of <= 90 deg;
                                 # "roll" the one leaving the wrist roll (last arm joint) farther inside its limits
                                 # (Piper: closing along +x put joint 6 at 171-180 deg of its +-180 and strokes past the
                                 # middle of the lid ran into the limit; along -x, the same grasp, it sits near -9 deg)
    extent_mesh: bool = False    # the hand's reach beyond the pinch (front_extent) from mesh vertices, not the meshes'
                                 # bounding boxes, which can reach far past a curved mesh (SO-101's jaw: 57 vs 16 mm,
                                 # cutting every stroke 4 cm short).
    self_filter: bool = False    # cut the arm and its mount (stand / pedestal) from the depth images (robot self-filter:
                                 # the URDF rendered at the measured joint angles). On for imported arms: a low or
                                 # table-mounted arm stands in the views beside the box.

    @property
    def pad_names(self):
        return tuple(self.pads[0]) + tuple(self.pads[1])


SPECS = {}                       # robot specs, registered from robot configs on first use (urdf_import.register)
HOME_Q = {}
CONFIG = {}                      # robot configs of imported robots
CONFIG_DIR = Path(os.environ.get("GIFTBOX_ROBOT_CONFIGS", Path(__file__).with_name("configs")))


def _ensure(name):
    """Robots from a URDF config (CONFIG_DIR/<name>.json) are built on first use in each process."""
    if name not in SPECS:
        import giftbox.robots.urdf_import as urdf_import
        urdf_import.register(CONFIG_DIR / f"{name}.json")


def radial_tilt(R, p, axis_xy, tilt_deg, keep_if_beyond_deg=30.0, offset=0.0):
    """The program plans with the hand pointing (nearly) down; an arm with approach_tilt_deg > 0 approaches instead
    tilted by that angle away from its base axis (at axis_xy), in the arm's own vertical plane through the target p
    (offset: signed distance of that plane from the base axis, for an arm whose links sit beside the axis), with the
    closing direction kept as close as possible to the planned one. Rotations whose approach is more than
    keep_if_beyond_deg from straight down (e.g. the lid flip's pitched hand) are returned unchanged."""
    R = np.asarray(R, float)
    if tilt_deg <= 0 or np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))) > keep_if_beyond_deg:
        return R
    v = np.array([p[0] - axis_xy[0], p[1] - axis_xy[1]]); D = np.linalg.norm(v)
    if D < 1e-6 or abs(offset) >= D:
        return R
    a = np.arctan2(v[1], v[0]) - np.arcsin(offset / D)     # heading of the arm's plane that contains p
    r = np.array([np.cos(a), np.sin(a), 0.0]); t = np.radians(tilt_deg)
    z = np.array([0.0, 0.0, -np.cos(t)]) + np.sin(t) * r
    y = R[:, 1].copy(); y[2] = 0.0; y -= (y @ z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def closing_tilt(R, p, axis_xy, tilt_deg, keep_if_beyond_deg=30.0, offset=0.0):
    """Like radial_tilt, but the hand turns about its closing axis (made horizontal), toward the side away from the
    arm's base axis: the fingertips swing along the fingers' width, both stay at the planned height and the closing
    motion stays horizontal. Its reach gain is the radial part of that swing (less than radial_tilt's when the closing
    axis points along the arm). None when R is not near-vertical (left unchanged) or degenerate."""
    R = np.asarray(R, float)
    if tilt_deg <= 0 or np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))) > keep_if_beyond_deg:
        return None
    v = np.array([p[0] - axis_xy[0], p[1] - axis_xy[1]]); D = np.linalg.norm(v)
    y = R[:, 1].copy(); y[2] = 0.0
    if D < 1e-6 or abs(offset) >= D or np.linalg.norm(y) < 1e-6:
        return None
    a = np.arctan2(v[1], v[0]) - np.arcsin(offset / D)
    r = np.array([np.cos(a), np.sin(a), 0.0]); y /= np.linalg.norm(y)
    w = np.cross(y, [0.0, 0.0, 1.0]); w /= np.linalg.norm(w)
    if w @ r < 0:
        w = -w
    t = np.radians(tilt_deg); z = np.array([0.0, 0.0, -np.cos(t)]) + np.sin(t) * w
    return np.stack([np.cross(y, z), y, z], axis=1)


def tilt_R(spec, R, p, plane, ik=None, q=None):
    """The arm's own rotation for a planned (top-down) hand rotation R at p (spec.approach_tilt_deg, spec.tilt_mode;
    plane = arm_plane()). "adaptive": straight down, else the least radial tilt that ik (from q) reaches; "closing":
    about the closing axis where ik reaches it; else (and "radial") the radial tilt."""
    if not spec.approach_tilt_deg:
        return R
    if spec.tilt_mode == "adaptive" and ik is not None:
        R = np.asarray(R, float)
        if np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))) > 30.0:      # not a near-vertical hand: unchanged
            return R
        y = R[:, 1].copy(); y[2] = 0.0; y /= max(np.linalg.norm(y), 1e-9); z = np.array([0.0, 0.0, -1.0])
        tilts = [0.0] + [t for t in np.arange(5.0, spec.approach_tilt_deg, 5.0)] + [float(spec.approach_tilt_deg)]
        for t in tilts:
            Rt = np.stack([np.cross(y, z), y, z], axis=1) if t == 0 else radial_tilt(R, p, plane[0], t, offset=plane[1])
            q_, ok, pe, re_ = ik.solve(np.asarray(p, float), Rt, np.asarray(q, float))
            if ok or (pe < 5e-4 and re_ < 5e-3):
                return Rt
    if spec.tilt_mode == "closing":
        Rc = closing_tilt(R, p, plane[0], spec.approach_tilt_deg, offset=plane[1])
        if Rc is not None and ik is not None:
            q_, ok, pe, re_ = ik.solve(np.asarray(p, float), Rc, np.asarray(q, float))
            if ok or (pe < 5e-4 and re_ < 5e-3) or (hasattr(ik, "solve_global") and ik.solve_global(np.asarray(p, float), Rc, np.asarray(q, float)) is not None):
                return Rc
    return radial_tilt(R, p, plane[0], spec.approach_tilt_deg, offset=plane[1])


def arm_plane(m, d, spec):
    """(base axis xy, signed offset of the arm's plane from it): the plane through the second joint's anchor,
    perpendicular to its (horizontal) axis; offset > 0 when the plane lies on the left of the heading (+90 deg)."""
    j0, j1 = m.joint(spec.arm_joints[0]).id, m.joint(spec.arm_joints[1]).id
    a0 = d.xanchor[j0][:2].copy(); n = d.xaxis[j1][:2].copy()
    if np.linalg.norm(n) < 1e-6:
        return a0, 0.0
    n /= np.linalg.norm(n)
    h = np.array([n[1], -n[0]])                          # the heading in the plane (perpendicular to the lift axis),
    wr = d.xpos[m.jnt_bodyid[m.joint(spec.arm_joints[-1]).id]][:2] - a0   # pointing out toward the wrist
    if h @ wr < 0:
        h = -h
    o = float((d.xanchor[j1][:2] - a0) @ np.array([-h[1], h[0]]))
    return a0, o


def capture_target(spec):
    """(pinch position, rotation) of the capture pose in the cell for this robot."""
    ref = reference()
    p = np.array(spec.capture_xyz, float) if spec.capture_xyz else ref["pinch_cap"]
    Rc = ref["R_cap"]
    if spec.capture_vertical:
        y = Rc[:, 1].copy(); y[2] = 0; y /= np.linalg.norm(y); z = np.array([0.0, 0.0, -1.0])
        Rc = np.stack([np.cross(y, z), y, z], axis=1)
    return p, Rc


def fingerprint(spec):
    """What the capture configuration depends on: the robot's MJCF fragment, mount and capture target."""
    import hashlib
    key = FRAGMENTS[spec.name]() + repr((spec.mount_xyz, spec.mount_yaw_deg, spec.on_stand, spec.capture_xyz,
                                         spec.capture_vertical) + ((spec.approach_tilt_deg,) if spec.approach_tilt_deg else ())
                                         + ((spec.tilt_mode,) if spec.tilt_mode != "radial" else ()))
    return hashlib.md5(key.encode()).hexdigest()


def get(name):
    """The spec with its capture configuration (robots/calib.json, if stored for this very robot model, mount and
    capture target; calibrated now and stored there otherwise)."""
    import json
    _ensure(name)
    s = SPECS[name]
    if s.ik == "dls" and not s.capture_q:
        f = Path(__file__).with_name("calib.json")
        cal = json.loads(f.read_text()).get(name) if f.exists() else None
        if cal and cal.get("fingerprint") == fingerprint(s):
            from dataclasses import replace
            s = replace(s, capture_q=tuple(cal["capture_q"]))
        else:
            s = calibrate_capture(name)
    return s


# ---------------------------------------------------------------------------------------------------- fragments
def _quat_z(deg):
    h = np.radians(deg) / 2
    return np.array([np.cos(h), 0.0, 0.0, np.sin(h)])


FRAGMENTS = {}                   # robot name -> MJCF fragment text (urdf_import.register)


# ---------------------------------------------------------------------------------------------------- scene surgery
_REF_ATTRS = ("body", "body1", "body2", "joint", "joint1", "joint2", "tendon", "tendon1", "tendon2", "site", "geom1", "geom2",
              "actuator", "objname", "target")


def _subtree_names(el):
    names = set()
    for e in el.iter():
        n = e.get("name")
        if n:
            names.add(n)
    return names


def swap_robot(xml, robot, base=(0.0, 0.0, 0.0), spec=None):
    """The composed cell with `robot` (a FRAGMENTS key) on the stand. base = (x, y, yaw_deg) of the
    robot base frame in the cell (the program's base frame); the fragment is mounted at that pose + its mount yaw."""
    _ensure(robot)
    spec = spec or SPECS[robot]          # a variant (e.g. another mount) of the robot's spec
    root = ET.fromstring(xml)
    frag = ET.fromstring(FRAGMENTS[robot]())
    # defaults, assets: append; worldbody: the frame, posed; contact/tendon/equality/actuator: append (create if absent)
    for sec in ("default", "asset"):
        dst = root.find(sec)
        for e in list(frag.find(sec) if frag.find(sec) is not None else []):
            dst.append(e)
    wbf = frag.find("worldbody")
    fr = wbf.find("frame")
    if fr is None:                   # to_xml drops an identity frame: wrap the robot's bodies in one
        fr = ET.Element("frame")
        for e in list(wbf):
            wbf.remove(e); fr.append(e)
    # robot pose in the cell = the scene's base pose (randomized mounting) composed with the spec's mount
    yb = np.radians(base[2]); c_, s_ = np.cos(yb), np.sin(yb); mx, my, mz = spec.mount_xyz
    px, py = base[0] + c_ * mx - s_ * my, base[1] + s_ * mx + c_ * my
    q = _quat_z(base[2] + spec.mount_yaw_deg)
    fr.set("pos", f"{px:.9g} {py:.9g} {mz:.9g}"); fr.set("quat", " ".join(f"{v:.12g}" for v in q))
    root.find("worldbody").append(fr)
    for sec in ("contact", "tendon", "equality", "actuator"):
        src = frag.find(sec)
        if src is None:
            continue
        dst = root.find(sec)
        if dst is None:
            dst = ET.SubElement(root, sec)
        for e in list(src):
            dst.append(e)
    # the stand under the new base
    st = next(b for b in root.find("worldbody").findall("body") if b.get("name") == "robot_stand")
    c = root.find("contact")
    if spec.on_stand:
        st.set("pos", f"{px:.9g} {py:.9g} 0")
        ET.SubElement(c, "exclude", body1="robot_stand", body2=spec.base_body)
    else:
        root.find("worldbody").remove(st)
        for e in list(c):
            if "robot_stand" in (e.get("body1"), e.get("body2")):
                c.remove(e)
        h = mz - TABLE_TOP_Z
        if h > 0.005:                    # a pedestal block on the table under the base
            pb = ET.SubElement(root.find("worldbody"), "body", name="robot_pedestal", pos=f"{px:.9g} {py:.9g} {TABLE_TOP_Z + h / 2:.9g}")
            ET.SubElement(pb, "geom", name="robot_pedestal", type="box", size=f"0.06 0.06 {h / 2:.9g}", rgba="0.25 0.25 0.27 1")
            ET.SubElement(c, "exclude", body1="robot_pedestal", body2=spec.base_body)
    return ET.tostring(root, encoding="unicode")


def self_geoms(m, spec):
    """Geoms of the arm (the subtree of spec.base_body) and of its mount (robot_stand, robot_pedestal): what the robot
    self-filter cuts from the depth images."""
    mount = {"robot_stand", "robot_pedestal"}
    root = m.body(spec.base_body).id if spec.base_body else None
    keep = set()
    for b in range(1, m.nbody):
        a = b
        while a > 0 and a != root and m.body(a).name not in mount:
            a = int(m.body_parentid[a])
        if a > 0:
            keep.add(b)
    return {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in keep}


def joint_limits(m, jid):
    """(lo, hi) arrays for joint ids; continuous (unlimited) joints get -inf / inf."""
    jid = np.asarray(jid)
    lim = m.jnt_limited[jid].astype(bool)
    return np.where(lim, m.jnt_range[jid, 0], -np.inf), np.where(lim, m.jnt_range[jid, 1], np.inf)


def capture_reset(m, d, spec):
    """mj_resetData + the arm at its capture configuration, gripper open, ctrl matching; mj_forward."""
    import mujoco
    assert len(spec.capture_q) == len(spec.arm_joints), f"{spec.name}: no capture configuration (robots/calib.json)"
    mujoco.mj_resetData(m, d)
    jid = [m.joint(j).id for j in spec.arm_joints]
    d.qpos[[m.jnt_qposadr[j] for j in jid]] = spec.capture_q
    d.ctrl[[m.actuator(a).id for a in spec.arm_actuators]] = spec.capture_q
    ga = m.actuator(spec.grip_actuator).id
    if spec.grip == "2f85":          # linkage gripper, open at ctrl 0: its joints stay at the model's (open) qpos0
        d.ctrl[ga] = 0.0
    else:                            # fingers at the open target
        d.ctrl[ga] = spec.open_ctrl
        x = (spec.open_ctrl * m.actuator_gainprm[ga, 0] + m.actuator_biasprm[ga, 0]) / -m.actuator_biasprm[ga, 1]
        if m.actuator_trntype[ga] == mujoco.mjtTrn.mjTRN_TENDON:
            t = m.actuator_trnid[ga, 0]; a, n = m.tendon_adr[t], m.tendon_num[t]
            for w in range(a, a + n):            # coef = sign / n: each joint at sign * x
                j = m.wrap_objid[w]; d.qpos[m.jnt_qposadr[j]] = x / (m.wrap_prm[w] * n)
        else:
            d.qpos[m.jnt_qposadr[m.actuator_trnid[ga, 0]]] = x
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


# ---------------------------------------------------------------------------------------------------- IK
class DLSIK:
    """Damped least squares on the arm joints (any count), joint limits by clamping, nullspace bias toward the capture
    configuration. Tolerances 0.1 mm / 1 mrad, 50 iterations per call."""
    POS_TOL, ROT_TOL, ITERS, DAMP, NULL_GAIN, STEP = 1e-4, 1e-3, 50, 0.05, 0.1, 0.1

    def __init__(self, m, site, qadr, dofadr, q_rest, lo, hi):
        import mujoco
        self.mj = mujoco
        self.m = m; self.site = site; self.d = mujoco.MjData(m)
        self.qadr = np.asarray(qadr); self.dofadr = np.asarray(dofadr)
        self.q_rest = np.asarray(q_rest, float); self.lo = np.asarray(lo, float); self.hi = np.asarray(hi, float)
        self.jp = np.zeros((3, m.nv)); self.jr = np.zeros((3, m.nv)); self._q = np.zeros(4); self._v = np.zeros(3)

    def _fk(self, q):
        mj, d = self.mj, self.d
        d.qpos[self.qadr] = q
        mj.mj_kinematics(self.m, d); mj.mj_comPos(self.m, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def _rotvec(self, Rm):
        """Rotation vector of Rm (MuJoCo's quaternion routines: much faster than scipy in this loop)."""
        q = self._q; v = self._v
        self.mj.mju_mat2Quat(q, np.ascontiguousarray(Rm, dtype=float).ravel()); self.mj.mju_quat2Vel(v, q, 1.0)
        return v.copy()

    def solve(self, target_pos, target_R, q_init, iters=None):
        q = np.clip(np.array(q_init, float), self.lo, self.hi); n = len(q)
        for _ in range(iters or self.ITERS):
            p, Rm = self._fk(q)
            e = np.concatenate([target_pos - p, self._rotvec(target_R @ Rm.T)])
            if np.linalg.norm(e[:3]) < self.POS_TOL and np.linalg.norm(e[3:]) < self.ROT_TOL:
                break
            self.mj.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, self.dofadr], self.jr[:, self.dofadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + self.DAMP ** 2 * np.eye(6), e)
            Jp = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), np.eye(6))
            dq = dq + self.NULL_GAIN * ((np.eye(n) - Jp @ J) @ (self.q_rest - q))
            s = np.linalg.norm(dq)
            if s > self.STEP:
                dq *= self.STEP / s
            q = np.clip(q + dq, self.lo, self.hi)
        p, Rm = self._fk(q)
        pe = float(np.linalg.norm(target_pos - p)); re_ = float(np.linalg.norm(self._rotvec(target_R @ Rm.T)))
        return q, (pe < self.POS_TOL and re_ < self.ROT_TOL), pe, re_

    def solve_global(self, target_pos, target_R, q_near, tries=16, seed=0):
        """A converged solution from q_near or random starts within the limits, the one closest to q_near (another
        IK branch when following the path from q_near gets stuck at a joint limit); None if none converges."""
        rng = np.random.default_rng(seed)
        lo = np.where(np.isfinite(self.lo), self.lo, -np.pi); hi = np.where(np.isfinite(self.hi), self.hi, np.pi)
        best = None
        for k in range(tries + 1):
            q0 = np.asarray(q_near, float) if k == 0 else rng.uniform(lo, hi)
            q, ok, pe, re_ = self.solve(target_pos, target_R, q0, iters=200)
            if ok or (pe < 5e-4 and re_ < 5e-3):
                dist = float(np.abs(q - q_near).max())
                if best is None or dist < best[1]:
                    best = (q, dist)
        return None if best is None else best[0]


# ---------------------------------------------------------------------------------------------------- calibration
LID_BOX = ((-0.05, -0.45), (0.22, 0.16, 0.13))   # nominal box centre; the wide envelope's largest box (L, W, H)


def lid_visibility(m, d, cam="wrist_rgb", box=LID_BOX, n=7):
    """Fraction of a n x n grid on the box lid that the camera sees unoccluded (ray casts from 3 cm in front of the
    lens: the camera point can sit inside its own housing model). mj_forward must have run."""
    import mujoco
    (cx, cy), (L, W, H) = box
    gx, gy = np.meshgrid(np.linspace(-0.45, 0.45, n) * L, np.linspace(-0.45, 0.45, n) * W)
    lid = np.stack([cx + gx.ravel(), cy + gy.ravel(), np.full(gx.size, TABLE_TOP_Z + H)], axis=1)
    ci = m.camera(cam).id; gid = np.zeros(1, np.int32)
    p0 = d.cam_xpos[ci] - 0.03 * d.cam_xmat[ci].reshape(3, 3)[:, 2]
    vis = 0
    for P in lid:
        x = mujoco.mj_ray(m, d, p0, P - p0, None, 1, -1, gid)
        vis += int(x < 0 or x >= 0.98)
    return vis / len(lid)


def self_in_view(m, d, spec, cam, box, nu=80, nv=60):
    """Fraction of the camera's pixels (an nu x nv grid of rays from 3 cm in front of the lens) whose first hit is the
    arm or its mount inside the region where the program looks for the raised tail: in front of the box centre
    (toward the robot, up to 20 cm), within 20 cm of it along the box, 8-60 mm above the lid. box = ((cx, cy),
    (L, W, H)). Without the self-filter these pixels read as ribbon standing up (percept "any" is colour-blind there).
    mj_forward must have run."""
    import mujoco
    (bx, by), (L, W, H) = box
    lid_z = TABLE_TOP_Z + H; sg = self_geoms(m, spec)
    ci = m.camera(cam).id; res = m.cam_resolution[ci]; Wp, Hp = (int(res[0]), int(res[1])) if res[0] > 0 else (640, 480)
    ss = m.cam_sensorsize[ci]
    if ss[0] > 0:
        fi = m.cam_intrinsic[ci]; fx, fy = fi[0] / ss[0] * Wp, fi[1] / ss[1] * Hp
        cx, cy = Wp / 2 - fi[2] / ss[0] * Wp, Hp / 2 - fi[3] / ss[1] * Hp
    else:
        fy = Hp / 2 / np.tan(np.radians(m.cam_fovy[ci]) / 2); fx = fy; cx, cy = Wp / 2, Hp / 2
    u, v = np.meshgrid((np.arange(nu) + 0.5) / nu * Wp, (np.arange(nv) + 0.5) / nv * Hp)
    dc = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], -1).reshape(-1, 3)
    Rc = d.cam_xmat[ci].reshape(3, 3); dw = dc @ Rc.T; dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    p0 = d.cam_xpos[ci] - 0.03 * Rc[:, 2]; gid = np.zeros(1, np.int32); n = 0
    for vec in dw:
        x = mujoco.mj_ray(m, d, p0, vec, None, 1, -1, gid)
        if x < 0 or int(gid[0]) not in sg:
            continue
        P = p0 + x * vec
        if abs(P[0] - bx) < 0.20 and 0.0 < P[1] - by < 0.20 and 0.008 < P[2] - lid_z < 0.060:
            n += 1
    return n / len(dw)


def calibrate_capture(name, rest=None, iters=2000, spec=None, store=True):
    """Arm configuration that puts the pinch at the reference capture pose (same camera view of the box); writes
    robots/calib.json[name]. rest: IK nullspace bias (default: the arm's own home keyframe, if any, else mid-range)."""
    import json, re, mujoco
    from dataclasses import replace
    _ensure(name)
    spec = spec or SPECS[name]
    ref = reference()
    xml = swap_robot(TWIN_SCENE.read_text(), name, spec=spec)
    xml = re.sub(r"<keyframe>.*?</keyframe>\s*", "", xml, flags=re.S)
    out = TWIN_SCENE.with_name(f"scene_calib_{name}_{os.getpid()}.xml"); out.write_text(xml)
    try:
        m = mujoco.MjModel.from_xml_path(str(out))
    finally:
        out.unlink()
    jid = [m.joint(j).id for j in spec.arm_joints]
    lo, hi = joint_limits(m, jid)
    if rest is None:
        rest = np.array(HOME_Q[name]) if HOME_Q.get(name) else np.where(np.isfinite(lo), (lo + hi) / 2, 0.0)
    qadr = [m.jnt_qposadr[j] for j in jid]; dofadr = [m.jnt_dofadr[j] for j in jid]
    ik = DLSIK(m, m.site(spec.pinch_site).id, qadr, dofadr, rest, lo, hi)
    target, R_target = capture_target(spec)
    dz = mujoco.MjData(m); dz.qpos[qadr] = rest; mujoco.mj_kinematics(m, dz)   # arm out (home): heading sign
    ax, off = arm_plane(m, dz, spec)
    dv = mujoco.MjData(m)

    def vis(qq):                     # the wrist camera's view of the box from this configuration, gripper open (as at
        capture_reset(m, dv, replace(spec, capture_q=tuple(qq)))   # the capture look)
        return lid_visibility(m, dv)

    lo_f, hi_f = np.where(np.isfinite(lo), lo, -np.pi), np.where(np.isfinite(hi), hi, np.pi)

    def marg(qq):
        return float(np.min(np.minimum(qq - lo, hi - qq)))

    def roll_ok(qq):                 # the program turns the hand up to 90 deg either way about the approach (fold_yaw):
        return bool(qq[-1] - lo[-1] >= np.pi / 2 and hi[-1] - qq[-1] >= np.pi / 2)   # room on the wrist roll joint

    def good(c):                     # reached, a clear view of the box, away from the joint limits
        return c[1] and c[4] >= 0.9 and marg(c[0]) >= 0.05 and roll_ok(c[0])

    def key(c):
        return (c[1], c[4] >= 0.9, marg(c[0]) >= 0.05, roll_ok(c[0]), -(c[2] + 0.05 * c[3]))

    # the capture rotation's yaw about the vertical is free (the program's turns are relative to it): the validated
    # cell's first, then others, for an arm whose wrist roll is limited; within a yaw, restarts from random starts
    best = None
    for k, yaw in enumerate((0, 180, 90, -90, 45, -45, 135, -135, 30, -30, 60, -60, 120, -120, 150, -150)):
        Ry = np.array([[np.cos(np.radians(yaw)), -np.sin(np.radians(yaw)), 0], [np.sin(np.radians(yaw)), np.cos(np.radians(yaw)), 0], [0, 0, 1]])
        Rt = Ry @ R_target
        if spec.approach_tilt_deg:
            Rt = tilt_R(spec, Rt, target, (ax, off), ik, rest)
        q1, ok1, pe1, re1 = ik.solve(target, Rt, rest, iters=iters)
        c = (q1, ok1, pe1, re1, vis(q1) if ok1 else 0.0)
        if not good(c):
            rng = np.random.default_rng(k)
            cands = []
            for _ in range(24):
                q2, ok2, pe2, re2 = ik.solve(target, Rt, rng.uniform(lo_f, hi_f), iters=150)
                cands.append((pe2 + 0.05 * re2, q2))
            for _, q0 in sorted(cands, key=lambda cc: cc[0])[:6]:
                q2, ok2, pe2, re2 = ik.solve(target, Rt, q0, iters=iters)
                c2 = (q2, ok2, pe2, re2, vis(q2) if ok2 else 0.0)
                if key(c2) > key(c):
                    c = c2
                if good(c):
                    break
        if best is None or key(c) > key(best):
            best = c
        if good(best):
            break
    q, ok, pe, re_, v = best
    margin = float(np.min(np.minimum(q - lo, hi - q)))       # inf when every joint is continuous
    print(f"{name} capture q {np.round(q, 5).tolist()} ok {ok} pos_err_mm {pe * 1e3:.4f} rot_err_deg {np.degrees(re_):.4f} "
          f"min joint-limit margin rad {margin:.3f} wrist view {v:.2f}", flush=True)
    if not ok:
        print(f"{name}: the capture pose is not reachable (best: {pe * 1e3:.1f} mm, {np.degrees(re_):.1f} deg off)", flush=True)
    if store:
        f = Path(__file__).with_name("calib.json")
        cal = json.loads(f.read_text()) if f.exists() else {}
        cal[name] = dict(capture_q=[float(v) for v in q], fingerprint=fingerprint(spec), reached=bool(ok), pos_err_mm=pe * 1e3, rot_err_deg=float(np.degrees(re_)),
                         limit_margin_rad=margin, rest=[float(v) for v in rest])
        tmp = f.with_name(f".{f.name}.{os.getpid()}"); tmp.write_text(json.dumps(cal, indent=1)); os.replace(tmp, f)   # atomic
    return replace(spec, capture_q=tuple(q), meta=dict(spec.meta or {}, capture_reached=bool(ok), capture_err_mm=round(pe * 1e3, 2)))


if __name__ == "__main__":
    import sys
    import giftbox.robots.spec as _robots          # the importable module (urdf_import registers robots there, not in __main__)
    _robots.calibrate_capture(sys.argv[1])
