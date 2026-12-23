"""The arm's kinematic model for a real cell: the robot config's model attached to the cell without the gift box, used
for forward and inverse kinematics, the hand's geometry and the robot self-filter. It is the same model, mount and IK
as in the twin, so a plan made here is the plan the twin validated."""
import os

import mujoco
import numpy as np

import giftbox.robots.spec as robots
import giftbox.sim.scene as S
from giftbox.sim.robot import Robot, hand_front_extent


class ArmModel:
    def __init__(self, robot, fp=None, q0=None):
        self.p = fp or S.FP(robot=robot)
        path = S.compose('    <body name="gb_base" pos="0 0 0"/>\n', p=self.p, tag=f"kin_{robot}_{os.getpid()}")
        try:
            self.m = mujoco.MjModel.from_xml_path(str(path))
        finally:
            path.unlink(missing_ok=True)
        self.d = mujoco.MjData(self.m)
        self.spec = robots.get(self.p.robot)
        robots.capture_reset(self.m, self.d, self.spec)
        qadr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in self.spec.arm_joints]
        if q0 is not None:
            self.d.qpos[qadr] = q0
        mujoco.mj_forward(self.m, self.d)
        # the same robot helper as the twin's (pad geometry, IK, tilt, fold), on this model; it never steps physics
        self.rb = Robot(self.m, self.d, branch_free=True, grip_overdrive=1.15, hard_pads=True, pad_solref=(0.002, 1.0),
                        spec=self.spec)
        self.self_geoms = robots.self_geoms(self.m, self.spec)
        self._grip_poses()

    def _grip_poses(self):
        """The hand's joint positions with the gripper open and closed on nothing (the model's own actuator, arm held,
        1 s each). The pads' height under the pinch point depends on the opening (a 2F-85's fingertips drop ~12 mm as
        it closes), so the hand is posed from the commanded opening: q = closed + opening * (open - closed)."""
        m, d, rb = self.m, self.d, self.rb
        arm = set(int(a) for a in rb.qadr)
        self.hand_adr = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] in (2, 3)
                                  and int(m.jnt_qposadr[j]) not in arm], int)
        q0, v0 = d.qpos.copy(), d.qvel.copy(); poses = {}
        for g in (1.0, 0.0):
            rb._set_grip(g); rb.hold(1.0); poses[g] = d.qpos[self.hand_adr].copy()
        rb._set_grip(1.0)
        d.qpos[:] = q0; d.qvel[:] = v0; d.time = 0.0; mujoco.mj_forward(m, d)
        self.q_open, self.q_closed = poses[1.0], poses[0.0]
        self.grip = 1.0

    def set_q(self, q, grip=None):
        if grip is not None:
            self.grip = float(np.clip(grip, 0.0, 1.0))
        self.d.qpos[self.rb.qadr] = q
        if len(self.hand_adr):
            self.d.qpos[self.hand_adr] = self.q_closed + self.grip * (self.q_open - self.q_closed)
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_camlight(self.m, self.d)

    def pinch(self, q=None):
        if q is not None:
            self.set_q(q)
        return self.rb.pinch()

    def body_pose(self, body, q=None):
        if q is not None:
            self.set_q(q)
        b = self.m.body(body).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def front_extent(self, u):
        return hand_front_extent(self.m, self.d, self.rb, self.spec, u)


class SelfFilter:
    """Cuts the arm and its mount out of a depth image: the model rendered (segmentation) at the measured joints from
    the camera's calibrated pose, dilated by `dilate` px for the calibration error (as a real cell does with its URDF)."""

    def __init__(self, arm: ArmModel, dilate=2):
        self.arm = arm; self.dilate = int(dilate); self._r = {}
        self.ids = np.array(sorted(arm.self_geoms), np.int64)

    def mask(self, cam_name, p, Rm, width, height, q):
        m, d = self.arm.m, self.arm.d
        key = (cam_name, width, height)
        if key not in self._r:
            os0 = int(m.vis.quality.offsamples); m.vis.quality.offsamples = 0
            try:
                r = mujoco.Renderer(m, int(height), int(width)); r.enable_segmentation_rendering(); self._r[key] = r
            finally:
                m.vis.quality.offsamples = os0
        self.arm.set_q(q)
        cid = m.camera(cam_name).id
        d.cam_xpos[cid] = p; d.cam_xmat[cid] = np.asarray(Rm).reshape(-1)        # render from the calibrated pose
        r = self._r[key]; r.update_scene(d, camera=cid); seg = r.render()
        mk = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], self.ids)
        if self.dilate > 0 and mk.any():
            from scipy import ndimage
            mk = ndimage.binary_dilation(mk, iterations=self.dilate)
        return mk
