"""Deployment: the driver interface you implement for your robot (RobotAdapter, CameraStream), the cell built on it
(AdapterCell: the program's cell interface with this package's IK, camera models, self-filter and touch), the twin
behind the same interface (SimAdapter) and the deployment steps (gyre-ribbon deploy ...; docs/deploy.md)."""
from giftbox.deploy.adapter import (Calibration, CameraStream, GripperState, JointTrajectory, MoveResult, RobotAdapter,
                                    RobotStatus)
from giftbox.deploy.touch import (PAD_FIELDS, TOUCH_API, SimContactTouch, TouchContext, TouchProvider, load_provider,
                                  validate_canvas)

__all__ = ["RobotAdapter", "CameraStream", "JointTrajectory", "MoveResult", "GripperState", "RobotStatus", "Calibration",
           "TouchProvider", "TouchContext", "SimContactTouch", "PAD_FIELDS", "TOUCH_API", "load_provider", "validate_canvas",
           "AdapterCell"]


def __getattr__(name):                       # AdapterCell pulls in MuJoCo: import it on first use
    if name == "AdapterCell":
        from giftbox.deploy.cell import AdapterCell
        return AdapterCell
    raise AttributeError(name)
