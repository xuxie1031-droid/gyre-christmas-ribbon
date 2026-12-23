"""Template: your robot behind giftbox's RobotAdapter interface. Fill in the TODOs with your arm's, gripper's and
cameras' drivers (ROS 2, a vendor SDK, ...), then

    gyre-ribbon deploy init --robot <your robot config> --adapter my_robot_adapter:MyRobotAdapter \
                            --touch <touch provider: an installed NAME, or my_touch_provider:MyTouch>
    gyre-ribbon deploy steps --config deploy_<robot>/deploy_cfg.json

(with this file's directory on PYTHONPATH). The interface is in giftbox/deploy/adapter.py; giftbox/deploy/sim_adapter.py
is a complete implementation over the twin. Joint order is the robot config's arm_joints; positions in rad; the
base frame is the robot model's base frame."""
import time

import numpy as np

from giftbox.deploy.adapter import GripperState, JointTrajectory, MoveResult, RobotStatus


class MyCamera:
    def __init__(self, serial):
        self.serial = serial                     # TODO: open the RGB-D stream (depth aligned to colour, metres)

    def grab(self):
        rgb = np.zeros((480, 640, 3), np.uint8)  # TODO: latest frame
        depth = np.zeros((480, 640), np.float32)
        return rgb, depth, time.monotonic()

    def intrinsics(self):
        return None                              # TODO: {"fx", "fy", "cx", "cy", "width", "height"} of the colour stream


class MyRobotAdapter:
    def __init__(self, host="192.168.1.10", fixed_camera="serial-1", wrist_camera="serial-2"):
        self.host = host                         # TODO: connect to the controller
        self._cams = {"fixed": MyCamera(fixed_camera), "wrist": MyCamera(wrist_camera)}

    # state
    def joint_positions(self):
        q = np.zeros(6)                          # TODO: measured joints (rad), config arm_joints order
        return q, time.monotonic()

    def time(self):
        return time.monotonic()

    def status(self):
        return RobotStatus(mode="ready")         # TODO: protective stop / e-stop / fault from the controller

    # motion
    def move_joints(self, traj: JointTrajectory):
        # TODO: stream traj.q at traj.t (servo mode at >= 100 Hz with linear interpolation, or the controller's
        # trajectory interface); block until done; report a stop or fault.
        return MoveResult("done", time.monotonic())

    def wait(self, seconds):
        time.sleep(seconds)

    def stop(self):
        pass                                     # TODO: decelerate to rest

    # gripper
    def gripper(self, opening, force_n=None):
        pass                                     # TODO: 0 closed (force-limited squeeze) .. 1 open; return at once

    def gripper_state(self):
        return GripperState(opening=1.0)         # TODO: width (m), moving, force if measured

    # sensing
    def wrist_wrench(self):
        return None                              # TODO: ([Fx Fy Fz Tx Ty Tz] base frame, t) or None without a sensor

    def cameras(self):
        return self._cams

    # optional
    # def calibration(self): return giftbox.deploy.Calibration(...)   # values from your own calibration
    # touch is not part of the adapter: a TouchProvider (see my_touch_provider.py) chosen with --touch
