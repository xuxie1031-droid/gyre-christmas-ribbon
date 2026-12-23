"""`SimAdapter`: the twin behind the RobotAdapter interface, to validate the deployment path (AdapterCell: planning,
camera models, self-filter) in simulation before a real arm is connected.

It executes joint trajectories with the twin's servo model, renders raw RGB-D (no self-filter: the cell does that),
reads touch from the simulator's pad contacts (SimContactTouch, not deployable) and the wrist force from contacts.
`factory_calibration()` gives the calibration a perfect calibration procedure would find in this scene: the cameras'
believed intrinsics and poses (with the scene's calibration error), the cell facts and the TCP error."""
import numpy as np

from giftbox.deploy.adapter import Calibration, GripperState, MoveResult, RobotStatus
from giftbox.sim.camera import Cam
from giftbox.sim.robot import CTRL_DT


class SimCameraStream:
    def __init__(self, env, model_cam, scale, err):
        self.env = env
        self.cam = Cam(env.m, model_cam, scale, err, env.img_noise, self_geoms=None)

    def grab(self):
        rgb, dep = self.cam.grab(self.env.d)
        return rgb, dep, float(self.env.d.time)

    def intrinsics(self):
        c = self.cam
        return dict(fx=c.fx, fy=c.fy, cx=c.cx, cy=c.cy, width=c.W, height=c.H)


class SimAdapter:
    def __init__(self, env):
        self.env = env; self.truth_env = env
        self._cams = None

    # state
    def joint_positions(self):
        e = self.env
        return e.d.qpos[e.rb.qadr].copy(), float(e.d.time)

    def time(self):
        return float(self.env.d.time)

    def status(self):
        return RobotStatus()

    # motion
    def move_joints(self, traj):
        """Each waypoint over one 50 ms control step (the twin's servo interpolation), the simulator serviced after it."""
        e = self.env; rb = e.rb; d = e.d
        nsub = int(round(CTRL_DT / e.m.opt.timestep)); t_prev = 0.0
        for tk, qk in zip(traj.t, traj.q):
            k = max(1, int(round((tk - t_prev) / CTRL_DT))) * nsub
            for j in range(1, k + 1):
                d.ctrl[rb.act] = rb.q + (qk - rb.q) * j / k
                d.ctrl[rb.grip_act] = rb.grip_ctrl
                rb._step()
            rb.q = np.asarray(qk, float).copy(); t_prev = float(tk)
            e._service()
        return MoveResult("done", float(d.time))

    def wait(self, seconds):
        self.env.hold(seconds)

    def stop(self):
        pass

    # gripper
    def gripper(self, opening, force_n=None):
        self._opening = float(opening); self.env.rb._set_grip(float(opening))

    def gripper_state(self):
        rb, d = self.env.rb, self.env.d                    # width: distance between the two pads' centres
        w = float(np.linalg.norm(d.geom_xpos[rb.pad_geoms["left"][0]] - d.geom_xpos[rb.pad_geoms["right"][0]]))
        return GripperState(opening=getattr(self, "_opening", 1.0), width_m=w)

    # sensing
    def wrist_wrench(self):
        return np.r_[self.env.hand_force(), 0.0, 0.0, 0.0], float(self.env.d.time)

    def cameras(self):
        if self._cams is None:
            e = self.env
            self._cams = {"fixed": SimCameraStream(e, "fixed_rgb", 1.0, e.cam_err.get("fixed")),
                          "wrist": SimCameraStream(e, "wrist_rgb", 0.5, e.cam_err.get("wrist"))}
        return self._cams

    # simulator hooks, called by AdapterCell (a real adapter has no sim_hint)
    def sim_hint(self, event, hard=False):
        e = self.env
        if event == "grasp_start":
            e.rb.set_pads_hard(True)
        elif event == "grasped":
            e.knot["armed"] = True
        elif event == "release":
            e._release_contact()
        elif event == "push":
            e.push_mode(hard)

    def calibration(self):
        """Optional RobotAdapter method: calibration the adapter already has (here: the scene's believed values)."""
        return self.factory_calibration()

    def factory_calibration(self):
        e = self.env; m, d = e.m, e.d
        K = {k: s.intrinsics() for k, s in self.cameras().items()}
        fid = m.camera("fixed_rgb").id; wid = m.camera("wrist_rgb").id
        def believed(cid, key):
            p, Rm = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy()
            err = e.cam_err.get(key)
            return err.pose(p, Rm) if err is not None else (p, Rm)
        pf, Rf = believed(fid, "fixed")
        pw, Rw = believed(wid, "wrist")
        b = int(m.cam_bodyid[wid]); pb, Rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
        c = e.cell()
        return Calibration(K=K, T_base_fixed=(pf, Rf), T_mount_wrist=(Rb.T @ (pw - pb), Rb.T @ Rw),
                           wrist_mount_body=m.body(b).name, table_z=c["table_z"], region_c=tuple(c["region_c"]),
                           region_r=c["region_r"], tcp_offset=None if e.tcp is None else tuple(e.tcp))
