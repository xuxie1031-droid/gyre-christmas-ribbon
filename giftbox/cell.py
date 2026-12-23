"""The cell interface: everything the program (giftbox.program.unbox) uses from a robot cell.

Two implementations ship with this package:

* `giftbox.sim.env.GiftEnv`, the simulated cell (the twin);
* `giftbox.deploy.cell.AdapterCell`, a cell built on a `giftbox.deploy.RobotAdapter`, i.e. your arm, gripper and
  cameras behind a small driver class (see giftbox/deploy/adapter.py).

Conventions: positions in metres in the robot base frame, rotations as 3x3 matrices. The hand frame is the pinch frame:
z along the approach, y along the closing direction, the left pad on -y. Durations in seconds of the cell's clock.

A view is a tuple (camera, state, rgb, depth): rgb uint8 HxWx3, depth float32 metres (0 = no return), and `state` is
the cell's snapshot at the time of the grab (the camera uses it for its pose: a wrist camera moves with the arm).
"""
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Camera(Protocol):
    """A calibrated RGB-D camera as the perception code uses it (pinhole intrinsics, pose from calibration)."""
    id: object                            # a hashable key, the same for every view of this camera
    name: str
    fx: float
    fy: float
    cx: float
    cy: float

    def pose(self, state: Any) -> tuple[np.ndarray, np.ndarray]:
        """Camera position and rotation in the base frame at the grab (OpenGL convention: looks along -z, y up)."""

    def deproject(self, state: Any, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Base-frame points (N x 3) of the valid depth pixels under the mask."""

    def project(self, state: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel coordinates u, v and depth z of base-frame points."""


@runtime_checkable
class Cell(Protocol):
    """What the program calls. Motions block until done; guarded behaviour (stop on touch or force) is made by the
    program from short moves and the touch / force readings in between, so the cell must keep its own latency low
    (see docs/deploy.md: the program's latency budget)."""
    p_cap: np.ndarray                     # capture pose: the wrist camera sees the whole box from here
    R_cap: np.ndarray

    @property
    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Commanded pinch pose (position, rotation)."""

    def time(self) -> float:
        """The cell's clock (s)."""

    def pinch(self) -> np.ndarray:
        """Measured pinch point (forward kinematics of the measured joints)."""

    # motion
    def move(self, p, Rm=None, dur: float = 1.0, grip: float | None = None) -> None:
        """Straight-line pinch motion to (p, Rm) in dur seconds (Rm None: keep the rotation); grip in [0, 1], 1 open."""

    def hold(self, dur: float, grip: float | None = None) -> None:
        """Stay (optionally commanding the gripper) for dur seconds."""

    def grasp(self, ramp: float = 1.0, g0: float = 0.45) -> None:
        """Close on a thin strip: from opening g0 to closed over `ramp` seconds, then hold the squeeze."""

    def release(self) -> None:
        """Open the gripper and let a wrapped strip slide off."""

    def push_mode(self, hard: bool = False) -> None:
        """Fingertip pushing (lid strokes); hard: stiff pad contact for a stroke. A real gripper may ignore it."""

    # robot geometry
    def pad_bottom_offset(self) -> float:
        """How far the pads' lowest point lies below the pinch point (m)."""

    def R_yaw(self, close_dir) -> np.ndarray:
        """R_cap turned about the vertical so that the closing direction lies along close_dir (with the arm's
        preferred equivalent turn for a symmetric gripper)."""

    def front_extent(self, u) -> float:
        """How far the hand reaches beyond the pinch point along horizontal u, near the pad bottom (m)."""

    def cell(self) -> dict:
        """Cell facts from the setup: table_z, region_c (x, y), region_r (where the box is put)."""

    # sensing
    def views(self) -> list:
        """Views of every camera (scene and wrist), grabbed now."""

    def look(self, dur: float = 1.2) -> list:
        """Move to the capture pose, settle, then views()."""

    def wrist_view(self) -> list:
        """The wrist camera's view only."""

    def touch(self) -> dict:
        """The touch canvas: per pad ('left', 'right') the fields of giftbox.deploy.touch.PAD_FIELDS (contact, area, centroid,
        depth, force, shear, onset, slip, masked, n, F_world), with their units and frames."""

    def hand_force(self) -> np.ndarray:
        """Wrist force sensor (force of the environment on the hand, base frame, N)."""


# Optional: simulator truth and hooks (logging, lid model swap; a real cell has none), and the robot model `rb`
# (giftbox.sim.robot.Robot: the twin's, or AdapterCell's kinematic one) with its config `spec`. The release program works
# without them; the opt-in lid sweep v2 (giftbox.program.sweep_v2) plans its strokes on `rb` and holds the planned
# rotation through `rb.R_plan_ref` (no rb: it sweeps without that planning).
OPTIONAL = ("truth_finger_contacts", "truth_lid_cover", "knot", "stage", "checkpoint", "prepare_flip", "rb", "spec")
REQUIRED = ("p_cap", "R_cap", "pose", "time", "pinch", "move", "hold", "grasp", "release", "push_mode",
            "pad_bottom_offset", "R_yaw", "front_extent", "cell", "views", "look", "wrist_view", "touch", "hand_force")


def missing(cell) -> list[str]:
    """Members of the cell interface that `cell` lacks (empty: the program can run on it)."""
    return [k for k in REQUIRED if not hasattr(cell, k)]
