"""What you implement to run the program on your own robot: a `RobotAdapter` (arm, gripper, sensors) and a
`CameraStream` per camera. Everything above it (inverse kinematics, trajectories, camera models, the robot
self-filter, touch, the program) comes from this package.

The adapter is deliberately low level: joint trajectories, a gripper opening, raw images and a wrist wrench. Motions
are planned here in joint space with the robot config's model and the same IK as in the twin, so the arm never picks
another IK branch next to the box (vendor Cartesian moves can). See docs/deploy.md for the latency budget the
program's guarded motions need.

Two implementations ship with the package: `giftbox.deploy.sim_adapter.SimAdapter` (the twin behind this interface)
and the template in examples/my_robot_adapter.py."""
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class JointTrajectory:
    """Joint positions q[k] (rad) to reach at times t[k] (s from the start of the motion); the adapter interpolates
    linearly between them (waypoints come every 50 ms or closer)."""
    t: np.ndarray
    q: np.ndarray


@dataclass
class MoveResult:
    status: str                               # "done" | "stopped" | "fault"
    t_end: float = 0.0                        # adapter clock at the end
    reason: str = ""                          # stop condition or the controller's fault text


@dataclass
class GripperState:
    opening: float                            # 0 closed .. 1 open (the command's scale)
    width_m: float | None = None
    moving: bool = False
    force_n: float | None = None


@dataclass
class RobotStatus:
    mode: str = "ready"                       # "ready" | "protective_stop" | "estop" | "fault"
    speed_scale: float = 1.0
    message: str = ""


@runtime_checkable
class CameraStream(Protocol):
    def grab(self) -> tuple[np.ndarray, np.ndarray, float]:
        """rgb uint8 HxWx3, depth float32 metres (0 = no return), timestamp on the adapter's clock."""

    def intrinsics(self) -> dict | None:
        """{"fx", "fy", "cx", "cy", "width", "height"} from the driver, if it has them (step camera_intrinsics
        measures them otherwise). Pixel centres at integer + 0.5."""


@runtime_checkable
class RobotAdapter(Protocol):
    # state
    def joint_positions(self) -> tuple[np.ndarray, float]:
        """Measured arm joint positions (rad, in the robot config's arm_joints order) and their timestamp (s)."""

    def time(self) -> float:
        """The adapter's clock (s)."""

    def status(self) -> RobotStatus: ...

    # motion
    def move_joints(self, traj: JointTrajectory) -> MoveResult:
        """Follow the trajectory and return when it is done (or stopped / faulted)."""

    def wait(self, seconds: float) -> None:
        """Hold the last command for this long (a real robot: sleep while the controller holds)."""

    def stop(self) -> None:
        """Decelerate to rest now."""

    # gripper
    def gripper(self, opening: float, force_n: float | None = None) -> None:
        """Command the gripper: 0 closed (squeezing at the force limit) .. 1 open. Returns at once."""

    def gripper_state(self) -> GripperState: ...

    # sensing
    def wrist_wrench(self) -> tuple[np.ndarray, float] | None:
        """[Fx Fy Fz Tx Ty Tz] of the environment on the hand, base frame, with its timestamp; None if not fitted."""

    def cameras(self) -> dict[str, CameraStream]:
        """{"fixed": scene camera, "wrist": wrist camera}."""


@dataclass
class Calibration:
    """Camera models and cell facts, as the deployment steps measure them (deploy_state.json)."""
    K: dict = field(default_factory=dict)              # camera -> {"fx", "fy", "cx", "cy", "width", "height"}
    T_base_fixed: tuple | None = None                  # (p[3], R[3x3]) the scene camera in the base frame
    T_mount_wrist: tuple | None = None                 # (p[3], R[3x3]) the wrist camera in its mount body's frame
    wrist_mount_body: str | None = None                # the body the wrist camera is fixed to (robot model)
    table_z: float | None = None
    region_c: tuple | None = None
    region_r: float | None = None
    tcp_offset: tuple | None = None                    # pinch point correction (m, base frame), from step pinch_tcp
