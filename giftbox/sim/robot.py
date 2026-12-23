"""Scene-agnostic robot helpers (any arm via robots.RobotSpec) for the gift-box work (IK moves, touch-guarded moves, contact queries, video)."""
import os, json
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import numpy as np
import mujoco
import imageio.v3 as iio
from scipy.spatial.transform import Rotation as R, Slerp
import giftbox.robots.spec as robots

CTRL_DT = 0.05
_CORNERS = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)


class Robot:
    def __init__(self, m, d, cams=(), res=(480, 640), fps=20, branch_free=False, grip_overdrive=1.0, hard_pads=False,
                 pad_solref=None, pad_back=0.0, spec=None):
        self.m, self.d = m, d
        self.spec = spec or robots.get(robots.DEFAULT_ROBOT)   # robots.RobotSpec: joints, actuators, pads, pinch site
        self.pad_back = pad_back
        # The Menagerie 2F-85 is a position servo (force = 0.3137*ctrl - 100*L, clamped to +-5): on a thin object
        # (a 0.1 mm ribbon) the fingers almost reach the closed target, so the squeeze is only a fraction of the
        # clamp. The real gripper closes to a set force regardless of width. grip_overdrive > 1 puts the fully-closed
        # target past the closed limit (only when commanding full close), so the squeeze saturates at the clamp.
        self._bind(m)
        self.grip_overdrive = grip_overdrive
        self.branch_free = branch_free       # kept for callers; the DLS solver has no branch windows
        self.q = d.qpos[self.qadr].copy()
        self.R_cap = d.site_xmat[self.site].reshape(3, 3).copy()
        self.grip_ctrl = 0.0 if self.spec.grip == "2f85" else self.spec.open_ctrl     # open
        self.target_p = d.site_xpos[self.site].copy()       # commanded pinch pose (integrated, like a delta
        self.target_R = self.R_cap.copy()                    # end-effector controller): moves start from it, not from
        self._lift = 0.0                                     # pad_lift held on the current command (tilted hand)
        # wrist roll at the capture pose: (value, d roll / d turn about +z, limits) for fold_angle
        jl = m.joint(self.spec.arm_joints[-1]).id; ax = d.xaxis[jl] if d.xaxis[jl].any() else None
        if m.jnt_limited[jl] and ax is not None and abs(ax[2]) > 0.5:
            self._roll = (float(d.qpos[m.jnt_qposadr[jl]]), float(np.sign(ax[2])), float(m.jnt_range[jl, 0]), float(m.jnt_range[jl, 1]))
        else:
            self._roll = None
        self._capture_pad_defaults()
        self.pad_solref_hard = pad_solref; self.pads_hard = bool(hard_pads)
        if hard_pads:
            # MuJoCo regularizes a contact by its diagonal effective mass; for a ~1 mg flex vertex sandwiched between
            # the pads that makes the squeeze nearly force-free (the finger joints hit their limit instead).
            # Pad contacts take the pads' parameters (priority) and are close to hard, so the squeeze reaches the
            # ribbon; friction is the pad's (silicone, 0.7).
            for g in self.pad_geoms["left"] + self.pad_geoms["right"]:
                m.geom_priority[g] = 2
                m.geom_solimp[g, :3] = (0.9999, 0.99999, 0.0005)
                if pad_solref is not None:
                    m.geom_solref[g, :2] = pad_solref
        self._thicken_pads()
        self.cams, self.fps, self.res = cams, fps, res
        self.renderer = mujoco.Renderer(m, *res) if cams else None
        self.video = {c: [] for c in cams}
        self.steps_per_frame = max(1, int(round(1 / fps / m.opt.timestep)))
        self._n = 0
        self.log = []
        self.step_cb = None                      # called every sim step (e.g. knot release logic)

    def rebind(self, m, d, hard_pads=False, pad_solref=None):
        """Continue on another model of the same scene (phase switch): same robot, cameras, videos, commanded pose,
        log and step counter; the caller has copied the state into d."""
        self.m, self.d = m, d
        self._bind(m)
        self._capture_pad_defaults()
        self.pad_solref_hard = pad_solref; self.pads_hard = bool(hard_pads)
        if hard_pads:
            for g in self.pad_geoms["left"] + self.pad_geoms["right"]:
                m.geom_priority[g] = 2
                m.geom_solimp[g, :3] = (0.9999, 0.99999, 0.0005)
                if pad_solref is not None:
                    m.geom_solref[g, :2] = pad_solref
        self._thicken_pads()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = mujoco.Renderer(m, *self.res)
        self._apply_squeeze(self.grip_ctrl >= 255.0 - 1e-6 if self.spec.grip == "2f85" else self.grip_ctrl <= 1e-9)
        self.steps_per_frame = max(1, int(round(1 / self.fps / m.opt.timestep)))

    def _bind(self, m):
        """Ids of the spec's joints, actuators, pinch site, pads and hand bodies in model m; the IK."""
        sp = self.spec
        self.__dict__.pop("_hand_pts", None)          # pad_lift's geometry cache holds this model's geom ids
        jid = [m.joint(j).id for j in sp.arm_joints]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid]); self.dofadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.act = np.array([m.actuator(a).id for a in sp.arm_actuators])
        self.grip_act = m.actuator(sp.grip_actuator).id
        self.grip_gain0 = float(m.actuator_gainprm[self.grip_act, 0]); self.grip_bias0 = float(m.actuator_biasprm[self.grip_act, 0])
        self.site = m.site(sp.pinch_site).id
        self.ik = robots.DLSIK(m, self.site, self.qadr, self.dofadr, sp.capture_q, *robots.joint_limits(m, jid))
        self.pad_geoms = {s: [m.geom(n).id for n in sp.pads[i]] for i, s in enumerate(("left", "right"))}
        self.robot_geoms = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(sp.hand_prefixes)}

    def _apply_squeeze(self, full):
        """2F-85: gain overdrive on full close (see __init__). Linear grippers (Panda): a constant closing force on full
        close (the real hand grasps at a set force; a position servo at its closed limit would barely press)."""
        if self.spec.grip == "2f85":
            self.m.actuator_gainprm[self.grip_act, 0] = self.grip_gain0 * (self.grip_overdrive if full else 1.0)
        else:
            self.m.actuator_biasprm[self.grip_act, 0] = self.grip_bias0 - (self.spec.squeeze_N if full else 0.0)

    def _capture_pad_defaults(self):
        """The model's own (Menagerie) pad contact parameters, before any hard-pad override."""
        m = self.m
        self.pad_default = {g: (int(m.geom_priority[g]), m.geom_solimp[g, :3].copy(), m.geom_solref[g, :2].copy())
                            for g in self.pad_geoms["left"] + self.pad_geoms["right"]}

    def set_pads_hard(self, hard, soft=None):
        """Hard pads are a grasp-only workaround (they let the squeeze reach ~1 mg ribbon vertices). With the gripper
        open they are harmful: a coarse ribbon mesh wrapped round a pad gets its chords pushed out of the box corners
        with ~zero compliance, the stretched wrap presses on the pad with ~1.5 N and friction locks it there (it stays
        on the open finger whatever the hand does). Switch back to the model's pad parameters whenever not grasping;
        `soft` makes them compliant (the Menagerie values still left a crumpled ring round a fingertip at ~0.4 N)."""
        m = self.m
        for g, (pr, si, sr) in self.pad_default.items():
            if hard:
                m.geom_priority[g] = 2; m.geom_solimp[g, :3] = (0.9999, 0.99999, 0.0005)
                if self.pad_solref_hard is not None:
                    m.geom_solref[g, :2] = self.pad_solref_hard
            else:
                m.geom_priority[g] = pr; m.geom_solimp[g, :3] = si; m.geom_solref[g, :2] = sr
                if soft is not None:            # (solref, solimp): compliant silicone instead of the model's near-rigid
                    m.geom_solref[g, :2] = soft[0]; m.geom_solimp[g, :3] = soft[1]
        self.pads_hard = bool(hard)

    def _thicken_pads(self):
        """The Menagerie 2F-85 pad collision boxes are 8 mm thick and the follower link's hull starts above them: a
        ribbon wrapped round the fingertip wedges in that step behind the pad and cannot come off. The real fingertip is
        flush there. Extend each pad box backwards (away from the other pad) by pad_back; the gripping face is unchanged."""
        if self.pad_back <= 0:
            return
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        for side, other in (("left", "right"), ("right", "left")):
            oc = np.mean([d.geom_xpos[g] for g in self.pad_geoms[other]], axis=0)
            for g in self.pad_geoms[side]:
                Rm = d.geom_xmat[g].reshape(3, 3)
                back = -np.sign(np.dot(oc - d.geom_xpos[g], Rm[:, 1]))
                q = m.geom_quat[g]; Rq = np.zeros(9); mujoco.mju_quat2Mat(Rq, q); Rq = Rq.reshape(3, 3)
                m.geom_size[g, 1] += self.pad_back / 2
                m.geom_pos[g] += Rq @ np.array([0.0, back * self.pad_back / 2, 0.0])
                m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
                m.geom_aabb[g, 3:] = m.geom_size[g]
        mujoco.mj_forward(m, d)

    # -------------------------------------------------------------- stepping
    def _step(self):
        self.d.qfrc_applied[self.dofadr] = self.d.qfrc_bias[self.dofadr]   # gravity and bias compensation on the arm
        mujoco.mj_step(self.m, self.d)
        self._n += 1
        if self.step_cb is not None:
            self.step_cb(self)
        if self.renderer is not None and self._n % self.steps_per_frame == 0:
            for c in self.cams:
                self.renderer.update_scene(self.d, camera=c)
                self.video[c].append(self.renderer.render().copy())

    def bad(self):
        return self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0

    def pinch(self):
        return self.d.site_xpos[self.site].copy()

    def R_yaw(self, close_dir):
        cur = self.R_cap[:, 1].copy(); cur[2] = 0; cur /= np.linalg.norm(cur)
        u = np.asarray(close_dir, float).copy(); u[2] = 0; u /= np.linalg.norm(u)
        ang = np.arctan2(cur[0] * u[1] - cur[1] * u[0], cur @ u)
        return R.from_rotvec([0, 0, self.fold_angle(ang)]).as_matrix() @ self.R_cap

    def fold_angle(self, ang):
        """The turn about the vertical (from the capture rotation) that closes along u, given the one (ang) closing
        along u from R_cap's closing direction. spec.fold_yaw (symmetric gripper): +-u is the same grasp, take the
        shorter turn, or with fold_mode "roll" the one that leaves the wrist roll farther from its limits (unless it
        gains less than 20 deg of margin over the shorter one)."""
        if not self.spec.fold_yaw:
            return ang
        alt = ang - np.copysign(np.pi, ang)
        short, other = (ang, alt) if abs(ang) <= np.pi / 2 else (alt, ang)
        if getattr(self.spec, "fold_mode", "short") != "roll" or self._roll is None:
            return short
        q0, s, lo, hi = self._roll
        margin = lambda a: min(q0 + s * a - lo, hi - (q0 + s * a))
        return other if margin(other) > margin(short) + np.radians(20) else short

    def adapt_R(self, p, Rm):
        """The arm's own orientation for a planned (top-down) hand rotation at p: unchanged unless the spec tilts the
        approach (robots.tilt_R: radial, or about the closing axis where reachable)."""
        if not self.spec.approach_tilt_deg:
            return Rm
        if not hasattr(self, "_plane"):
            self._plane = robots.arm_plane(self.m, self.d, self.spec)
        return robots.tilt_R(self.spec, Rm, p, self._plane, ik=self.ik, q=self.q)

    def pad_lift(self, R_plan, R_arm):
        """How much higher the pinch must be with rotation R_arm than with R_plan for the hand's lowest point (pads,
        fingers) to stay where the program put it (>= 0). A tilted approach (adapt_R) drops a finger corner below the
        top-down pad bottom: Piper at 8.6 deg dug pads and finger edges 0.5-1 mm into the lid on a stroke planned
        0.65 mm above it (164-364 N)."""
        if not hasattr(self, "_hand_pts"):            # collision geometry of the hand: mesh vertices / box corners
            self._hand_pts = []
            for g in sorted(self.robot_geoms):
                if not (self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                    continue
                if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    k = self.m.geom_dataid[g]
                    V = self.m.mesh_vert[self.m.mesh_vertadr[k]:self.m.mesh_vertadr[k] + self.m.mesh_vertnum[k]].astype(float)
                else:
                    V = self.m.geom_aabb[g, :3] + _CORNERS * self.m.geom_aabb[g, 3:]
                self._hand_pts.append((g, V))
        Rs = self.d.site_xmat[self.site].reshape(3, 3); pin = self.pinch()
        L = np.vstack([(self.d.geom_xpos[g] + V @ self.d.geom_xmat[g].reshape(3, 3).T - pin) @ Rs for g, V in self._hand_pts])
        return max(0.0, float(np.max(-(L @ np.asarray(R_arm).T)[:, 2]) - np.max(-(L @ np.asarray(R_plan).T)[:, 2])))

    def cmd_p(self):
        """Where the pinch is commanded (target_p is the program's; a tilted hand is held pad_lift higher)."""
        return self.target_p + np.array([0.0, 0.0, self._lift])

    def move(self, target_p, target_R, dur, grip=None):
        R_plan = target_R
        ref = getattr(self, "R_plan_ref", None)             # set by the program's sweep v2 (giftbox.program.sweep_v2):
        if ref is not None:                                 # it planned the arm's rotation along the whole stroke (IK-
            R_plan = ref                                    # checked) and holds it, no per-segment adapt_R (on G1 + Sharpa
        else:                                               # that choice flipped between segments, the hand froze)
            target_R = self.adapt_R(target_p, target_R)
        lift0 = self._lift
        lift1 = self.pad_lift(R_plan, target_R) if (self.spec.approach_tilt_deg and R_plan is not None) else 0.0
        p0 = self.target_p.copy(); R0 = self.target_R.copy()       # the actual pose lags the command
        if grip is not None:
            self._set_grip(grip)
        n = max(1, int(round(dur / CTRL_DT)))
        sl = Slerp([0, 1], R.from_matrix(np.stack([R0, target_R])))
        nsub = int(round(CTRL_DT / self.m.opt.timestep))
        for k in range(1, n + 1):
            a = k / n
            pk = p0 + a * (np.asarray(target_p) - p0) + np.array([0.0, 0.0, lift0 + a * (lift1 - lift0)])
            q_new, ok, pe, re_ = self.ik.solve(pk, sl([a]).as_matrix()[0], self.q)
            if not ok and self.branch_free and pe < 5e-4 and re_ < 5e-3 and np.abs(q_new - self.q).max() < 0.35:
                ok = True
            if not ok and hasattr(self.ik, "solve_global"):
                # an arm without a UR arm's wrist range: following the path got stuck on this IK branch;
                # go to the goal on another branch, interpolating in joint space (<= 1 rad/s per joint)
                q_goal = self.ik.solve_global(np.asarray(target_p) + np.array([0.0, 0.0, lift1]), target_R, self.q)
                if q_goal is not None:
                    self.log.append(("ik_branch_switch", round(float(self.d.time), 2), round(float(np.abs(q_goal - self.q).max()), 3)))
                    m_ = max(n - k + 1, int(np.ceil(np.abs(q_goal - self.q).max() / (1.0 * CTRL_DT))))
                    q_start = self.q.copy()
                    for i in range(1, m_ + 1):
                        q_i = q_start + (q_goal - q_start) * i / m_
                        for j in range(1, nsub + 1):
                            self.d.ctrl[self.act] = self.q + (q_i - self.q) * j / nsub
                            self.d.ctrl[self.grip_act] = self.grip_ctrl
                            self._step()
                        self.q = q_i
                    break
            if not ok:
                self.log.append(("ik_fail", round(float(self.d.time), 2)))
                q_new = self.q
            for j in range(1, nsub + 1):
                self.d.ctrl[self.act] = self.q + (q_new - self.q) * j / nsub
                self.d.ctrl[self.grip_act] = self.grip_ctrl
                self._step()
            self.q = q_new
        self.target_p = np.asarray(target_p, float).copy(); self.target_R = np.asarray(target_R, float).copy()
        self._lift = lift1

    def _set_grip(self, grip):
        """grip: opening in [0, 1] (0 = fully closed with the squeeze, 1 = open)."""
        if self.spec.grip == "2f85":
            self.grip_ctrl = 255.0 * (1.0 - grip)
        else:
            self.grip_ctrl = self.spec.open_ctrl * min(1.0, grip * self.spec.open_scale)
        self._apply_squeeze(grip <= 1e-6)

    def settle(self, tol=0.001, max_s=0.6):
        """Hold until the pinch is within tol of the command (a blocking move's arrival), at most max_s."""
        t = 0.0
        while t < max_s and np.linalg.norm(self.pinch() - self.cmd_p()) > tol:
            self.hold(0.05); t += 0.05
        return t

    def hold(self, dur, grip=None):
        if grip is not None:
            self._set_grip(grip)
        nsub = int(round(CTRL_DT / self.m.opt.timestep))
        for _ in range(max(1, int(round(dur / CTRL_DT)))):
            self.d.ctrl[self.act] = self.q; self.d.ctrl[self.grip_act] = self.grip_ctrl
            for _ in range(nsub):
                self._step()

    # -------------------------------------------------------------- contacts
    def pad_bottom_offset(self):
        zmin = 1e9
        for g in self.pad_geoms["left"] + self.pad_geoms["right"]:
            c = self.d.geom_xpos[g]; Rg = self.d.geom_xmat[g].reshape(3, 3); h = self.m.geom_size[g]
            for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
                zmin = min(zmin, (c + Rg @ (h * s))[2])
        return self.pinch()[2] - zmin

    def flex_contacts(self, flex_id, side):
        """Flex vertices/elements of `flex_id` touching the given pad."""
        pads = set(self.pad_geoms[side]); out = 0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g, f = c.geom, c.flex
            if (g[0] in pads and f[1] == flex_id) or (g[1] in pads and f[0] == flex_id):
                out += 1
        return out

    def force_on(self, body_prefix):
        """Total normal force between robot geoms and geoms of bodies whose name starts with body_prefix."""
        f6 = np.zeros(6); tot = 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom
            if g1 < 0 or g2 < 0:
                continue
            b1 = self.m.body(self.m.geom_bodyid[g1]).name; b2 = self.m.body(self.m.geom_bodyid[g2]).name
            if (g1 in self.robot_geoms and b2.startswith(body_prefix)) or (g2 in self.robot_geoms and b1.startswith(body_prefix)):
                mujoco.mj_contactForce(self.m, self.d, i, f6); tot += abs(f6[0])
        return tot

    def force_on_flex(self, flex_id):
        f6 = np.zeros(6); tot = 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g, f = c.geom, c.flex
            if (g[0] in self.robot_geoms and f[1] == flex_id) or (g[1] in self.robot_geoms and f[0] == flex_id):
                mujoco.mj_contactForce(self.m, self.d, i, f6); tot += abs(f6[0])
        return tot

    def guarded(self, direction, max_dist, Rg, force_fn, f_stop=1.0, step=0.002, dur_step=0.1, back=0.001):
        u = np.asarray(direction, float); u /= np.linalg.norm(u)
        moved = 0.0
        while moved < max_dist:
            self.move(self.target_p + step * u, Rg, dur_step)
            moved += step
            if force_fn() > f_stop:
                if back:
                    self.move(self.target_p - back * u, Rg, dur_step)
                return moved, True
        return moved, False

    def save(self, out_dir, tag):
        for c in self.cams:
            if self.video[c]:
                iio.imwrite(Path(out_dir) / f"{tag}_{c}.mp4", np.stack(self.video[c]), fps=self.fps,
                            codec="libx264", plugin="pyav")
        (Path(out_dir) / f"{tag}_log.json").write_text(json.dumps(self.log, indent=1, default=str))


def hand_front_extent(m, d, rb, spec, u):
    """How far the hand reaches beyond the pinch point along horizontal u, near the pad bottom (robot geometry)."""
    pin = rb.pinch(); zb = pin[2] - rb.pad_bottom_offset(); ext = 0.0
    sg = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    exact = getattr(spec, "extent_mesh", False)
    for g in rb.robot_geoms:
        c0 = m.geom_aabb[g, :3]; h = m.geom_aabb[g, 3:]
        Rg = d.geom_xmat[g].reshape(3, 3)
        if exact and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]; P = d.geom_xpos[g] + m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ Rg.T
        else:
            P = d.geom_xpos[g] + (c0 + sg * h) @ Rg.T
        P = P[P[:, 2] < zb + 0.020]
        if len(P):
            ext = max(ext, float(((P - pin) @ u).max()))
    return ext
