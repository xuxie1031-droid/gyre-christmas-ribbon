"""`AdapterCell`: the program's cell interface (giftbox.cell.Cell) on top of a RobotAdapter.

Motions: the commanded pinch path is cut into 50 ms segments; each segment end is solved with the robot config's IK
(with the config's approach tilt, pad lift and IK-branch rules, as in the twin) and sent as one joint trajectory.
Cameras: the calibrated camera models of the deployment state, the robot self-filter, the views stamped with the joint
state at the grab. Touch: a TouchProvider bound to this cell's TouchContext (giftbox.deploy.touch). Wrist force: the
adapter's wrench.

    cell = AdapterCell(adapter, "ur5e", calibration, touch_provider)
    giftbox.program.unbox.unbox(cell, log)"""
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from giftbox.deploy.adapter import Calibration
from giftbox.deploy.kinematics import ArmModel, SelfFilter
from giftbox.sim.robot import CTRL_DT

SEG = CTRL_DT


class JointState:
    """A cell snapshot: the measured joints and their time (what a view's camera pose is computed from)."""

    def __init__(self, q, t):
        self.q = np.asarray(q, float).copy(); self.t = float(t)


class CalibratedCamera:
    """Pinhole camera with calibrated intrinsics and pose: fixed in the base frame, or fixed to a body of the arm."""

    def __init__(self, name, model_cam, K, arm, T_base=None, mount_body=None, T_mount=None):
        self.name = name; self.id = name; self.model_cam = model_cam; self.arm = arm
        self.fx, self.fy, self.cx, self.cy = (float(K[k]) for k in ("fx", "fy", "cx", "cy"))
        self.W, self.H = int(K["width"]), int(K["height"])
        self.T_base = T_base; self.mount_body = mount_body; self.T_mount = T_mount

    def pose(self, state):
        if self.T_base is not None:
            return np.asarray(self.T_base[0], float), np.asarray(self.T_base[1], float)
        pb, Rb = self.arm.body_pose(self.mount_body, state.q)
        return pb + Rb @ np.asarray(self.T_mount[0], float), Rb @ np.asarray(self.T_mount[1], float)

    def deproject(self, state, dep, mask):
        """Base-frame points of the masked pixels (camera looks along -z, y up)."""
        v, u = np.nonzero(mask)
        z = dep[v, u]
        ok = (z > 0.01) & (z < 3.0)
        u, v, z = u[ok], v[ok], z[ok]
        xc = (u + 0.5 - self.cx) / self.fx * z; yc = -(v + 0.5 - self.cy) / self.fy * z
        Pc = np.stack([xc, yc, -z], axis=1)
        p, Rm = self.pose(state)
        return Pc @ Rm.T + p

    def project(self, state, X):
        p, Rm = self.pose(state)
        Pc = (np.asarray(X) - p) @ Rm
        z = -Pc[:, 2]
        u = self.fx * Pc[:, 0] / z + self.cx - 0.5; v = -self.fy * Pc[:, 1] / z + self.cy - 0.5
        return u, v, z


class CellTouchContext:
    """giftbox.deploy.touch.TouchContext of an AdapterCell: what a touch provider may read, pulled when it needs it."""

    def __init__(self, cell):
        self._c = cell; self.robot = cell.arm.p.robot; self.calibration = cell.calib

    def time(self):
        return self._c.time()

    def joint_state(self):
        return self._c.ad.joint_positions()

    def gripper_state(self):
        return self._c.ad.gripper_state()

    def wrist_wrench(self):
        return self._c.ad.wrist_wrench()

    def pad_poses(self):
        arm = self._c.arm; arm.set_q(self._c.ad.joint_positions()[0]); d = arm.d; out = {}
        for side, gs in arm.rb.pad_geoms.items():
            out[side] = (d.geom_xpos[gs[0]].copy(), d.geom_xmat[gs[0]].reshape(3, 3).copy())
        return out

    def pad_size(self):
        m = self._c.arm.m
        return {side: (2 * float(m.geom_aabb[gs[0], 3]), 2 * float(m.geom_aabb[gs[0], 5])) for side, gs in self._c.arm.rb.pad_geoms.items()}

    def wrist_view(self):
        return self._c._view("wrist")


class AdapterCell:
    CAMS = (("fixed", "fixed_rgb"), ("wrist", "wrist_rgb"))      # adapter camera -> the robot model's camera

    def __init__(self, adapter, robot, calib: Calibration, touch, fp=None, log=None, self_filter=True):
        """touch: a giftbox.deploy.touch.TouchProvider; it is bound to this cell's TouchContext here."""
        self.ad = adapter; self.calib = calib; self.touch_provider = touch; self._log = log
        q0, _ = adapter.joint_positions()
        self.arm = ArmModel(robot, fp, q0=q0)
        try:
            self.arm.grip = float(adapter.gripper_state().opening)        # the hand is posed from the opening
        except Exception:
            pass
        self.rb = self.arm.rb; self.spec = self.arm.spec           # FrameEnv / the program read these (fold rule)
        self.tcp = None if calib.tcp_offset is None else np.asarray(calib.tcp_offset, float)
        self.p_cap = self.rb.target_p.copy() - (self.tcp if self.tcp is not None else 0.0); self.R_cap = self.rb.R_cap.copy()
        self.filter = SelfFilter(self.arm) if self_filter and getattr(self.spec, "self_filter", False) else None
        self.cams = {}
        for name, mc in self.CAMS:
            if name not in calib.K:
                continue
            if name == "fixed":
                self.cams[name] = CalibratedCamera(name, mc, calib.K[name], self.arm, T_base=calib.T_base_fixed)
            else:
                self.cams[name] = CalibratedCamera(name, mc, calib.K[name], self.arm, mount_body=calib.wrist_mount_body,
                                                   T_mount=calib.T_mount_wrist)
        self.events = []
        self.touch_provider.bind(CellTouchContext(self))

    # ---------------------------------------------------------------- helpers
    def _hint(self, event, **kw):
        """Simulator hooks (contact modes, knot arming) for SimAdapter; a real adapter has no sim_hint."""
        h = getattr(self.ad, "sim_hint", None)
        if h is not None:
            h(event, **kw)

    def __getattr__(self, k):
        # simulator truth for the log only (SimAdapter); a real cell has none
        if k.startswith("truth_") or k == "knot":
            src = self.__dict__.get("ad")
            env = getattr(src, "truth_env", None) if src is not None else None
            if env is not None:
                return getattr(env, k)
        raise AttributeError(k)

    def _measured(self):
        q, _ = self.ad.joint_positions(); self.arm.set_q(q); return q

    def _gripper(self, g):
        self.arm.grip = float(np.clip(g, 0.0, 1.0)); self.ad.gripper(g)

    def _plan_segment(self, target_p, target_R, Q, remaining=1):
        """One 50 ms control step of the twin's controller (giftbox.sim.robot.Robot.move): IK of the segment end with
        the config's tilt and pad lift; on a lost IK branch, a joint-space transfer to another branch (<= 1 rad/s)."""
        rb, spec = self.rb, self.spec
        R_plan = target_R
        ref = getattr(rb, "R_plan_ref", None)               # a rotation the program planned and holds (sweep v2)
        if ref is not None:
            R_plan = ref
        else:
            target_R = rb.adapt_R(target_p, target_R)
        lift1 = rb.pad_lift(R_plan, target_R) if (spec.approach_tilt_deg and R_plan is not None) else 0.0
        pk = np.asarray(target_p) + np.array([0.0, 0.0, lift1])
        q_new, ok, pe, re_ = rb.ik.solve(pk, target_R, rb.q)
        if not ok and rb.branch_free and pe < 5e-4 and re_ < 5e-3 and np.abs(q_new - rb.q).max() < 0.35:
            ok = True
        if not ok and hasattr(rb.ik, "solve_global"):
            q_goal = rb.ik.solve_global(pk, target_R, rb.q)
            if q_goal is not None:
                self.events.append(("ik_branch_switch", round(self.time(), 2), round(float(np.abs(q_goal - rb.q).max()), 3)))
                m_ = max(remaining, int(np.ceil(np.abs(q_goal - rb.q).max() / (1.0 * CTRL_DT))))
                q_start = rb.q.copy()
                for i in range(1, m_ + 1):
                    Q.append(q_start + (q_goal - q_start) * i / m_)
                rb.q = q_goal; rb.target_p = np.asarray(target_p, float).copy(); rb.target_R = np.asarray(target_R, float).copy()
                rb._lift = lift1
                return True
        if not ok:
            self.events.append(("ik_fail", round(self.time(), 2)))
            q_new = rb.q
        Q.append(q_new.copy())
        rb.q = q_new; rb.target_p = np.asarray(target_p, float).copy(); rb.target_R = np.asarray(target_R, float).copy()
        rb._lift = lift1
        return False

    # ---------------------------------------------------------------- the Cell interface
    @property
    def pose(self):
        p = self.rb.target_p.copy()
        return (p - self.tcp if self.tcp is not None else p), self.rb.target_R.copy()

    def time(self):
        return float(self.ad.time())

    def pinch(self):
        self._measured(); p = self.rb.pinch()
        return p - self.tcp if self.tcp is not None else p

    def move(self, p, Rm=None, dur=1.0, grip=None):
        from giftbox.deploy.adapter import JointTrajectory
        if self.tcp is not None:
            p = np.asarray(p) + self.tcp
        self._measured()
        p0 = self.rb.target_p.copy(); R0 = self.rb.target_R.copy(); Rm = R0 if Rm is None else Rm
        n = max(1, int(round(dur / SEG)))
        sl = Slerp([0, 1], R.from_matrix(np.stack([R0, Rm])))
        if grip is not None:
            self._gripper(grip)
        Q = []
        for k in range(1, n + 1):
            a = k / n
            if self._plan_segment(p0 + a * (np.asarray(p) - p0), sl([a]).as_matrix()[0], Q, remaining=n - k + 1):
                break
        Q = np.array(Q)
        res = self.ad.move_joints(JointTrajectory(t=SEG * np.arange(1, len(Q) + 1), q=Q))
        if res.status != "done":
            self.events.append(("move_" + res.status, round(self.time(), 2), res.reason))
        return res

    def hold(self, dur, grip=None):
        if grip is not None:
            self._gripper(grip)
        self.ad.wait(dur)

    def _settle(self, tol=0.001, max_s=0.6):
        t = 0.0
        cmd = lambda: self.rb.target_p + np.array([0.0, 0.0, self.rb._lift])
        while t < max_s and np.linalg.norm(self.arm.pinch(self.ad.joint_positions()[0]) - cmd()) > tol:
            self.hold(0.05); t += 0.05
        return t

    def grasp(self, ramp=1.0, g0=0.45):
        if getattr(self.spec, "settle_before_grasp", False):
            self.events.append(("settle", round(self.time(), 3), round(self._settle(), 3)))
        self._hint("grasp_start")
        for g in np.linspace(g0, 0.0, 11)[1:-1]:
            self.hold(ramp / 10, grip=float(g))
        self.hold(1.0, grip=0.0)
        self._hint("grasped")

    def release(self):
        self.hold(0.15, grip=1.0)
        self._hint("release")
        self.hold(0.35, grip=1.0)

    def push_mode(self, hard=False):
        self._hint("push", hard=bool(hard))

    def pad_bottom_offset(self):
        self._measured(); return self.rb.pad_bottom_offset()

    def R_yaw(self, close_dir):
        return self.rb.R_yaw(close_dir)

    def front_extent(self, u):
        self._measured(); return self.arm.front_extent(np.asarray(u, float))

    def cell(self):
        c = self.calib
        return dict(table_z=c.table_z, region_c=tuple(c.region_c), region_r=c.region_r)

    def _view(self, name):
        cam = self.cams[name]
        rgb, dep, _ = self.ad.cameras()[name].grab()
        q, tq = self.ad.joint_positions(); st = JointState(q, tq)
        if self.filter is not None:
            p, Rm = cam.pose(st)
            dep = dep.copy(); dep[self.filter.mask(cam.model_cam, p, Rm, cam.W, cam.H, q)] = 0.0
        return (cam, st, rgb, dep)

    def views(self):
        return [self._view(n) for n, _ in self.CAMS if n in self.cams]

    def look(self, dur=1.2):
        self.move(self.p_cap, self.R_cap, dur); self.hold(0.3)
        return self.views()

    def wrist_view(self):
        return [self._view("wrist")]

    def touch(self):
        return self.touch_provider.read(self.time())

    def hand_force(self):
        w = self.ad.wrist_wrench()
        return np.zeros(3) if w is None else np.asarray(w[0], float)[:3]
