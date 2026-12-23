"""Touch: the per-pad canvas the program reads, and the providers that make it.

The contract (TOUCH_API "1"):

* canvas: {"left": pad, "right": pad}, each pad a dict with the fields of PAD_FIELDS (types, units, frames).
* TouchProvider: `bind(ctx)` once, when the cell is built; `read(t)` at every touch reading of the program (as often as
  every 50 ms control segment), within READ_BUDGET_S; `status()`; `close()`.
* TouchContext: what a provider may read from the cell, pulled when it needs it: the robot config, the measured joints
  and gripper, the wrist wrench, the pads' poses and sizes from the robot model, the wrist camera's view, the
  calibration. AdapterCell implements it, for a real cell and for the twin behind SimAdapter alike.

Providers, chosen by name (`gyre-ribbon deploy init --touch ...`, or TOUCH=... with GIFTBOX_VIA_ADAPTER=1 in the twin):

* "sim": SimContactTouch, the canvas from the simulator's pad contacts (reference; simulation only, not deployable);
* NAME: an installed provider package that registers its class under the entry-point group ENTRY_POINTS;
* "package.module:Class": any class that implements TouchProvider (for example your own tactile sensors).

The program itself only calls cell.touch(); the twin's GiftEnv computes the same canvas from its contacts directly."""
from typing import Any, Protocol, runtime_checkable

import numpy as np

TOUCH_API = "1"
READ_BUDGET_S = 0.025               # half a 50 ms control segment: the program reads touch between segments
ENTRY_POINTS = "gyre_ribbon.touch"

# field: (type, unit, meaning). Pad frame: the pad geometry's own frame, y across the gap; x and z span the pad plane.
PAD_FIELDS = {
    "contact": ("bool", "", "the pad touches something other than the robot"),
    "area": ("float", "mm^2", "contact area in the pad plane"),
    "centroid": ("vec2", "mm", "contact centroid in the pad plane (pad frame x, z)"),
    "depth": ("float", "mm", "deepest indentation"),
    "force": ("float", "N", "normal force"),
    "shear": ("vec2", "N", "tangential force in the pad plane (pad frame x, z)"),
    "onset": ("bool", "", "contact began since the last reading"),
    "slip": ("bool", "", "the centroid moved more than 1 mm since the last reading, in contact"),
    "masked": ("bool", "", "this reading is not reliable (e.g. while the gripper opens); the program skips it"),
    "n": ("int", "", "number of contact points (0: no contact)"),
    "F_world": ("vec3", "N", "force on the pad from the environment, robot base frame"),
}


@runtime_checkable
class TouchContext(Protocol):
    """What a provider may read from the cell (AdapterCell builds one; see giftbox.deploy.cell.CellTouchContext)."""
    robot: str                                          # robot config name
    calibration: Any                                    # giftbox.deploy.adapter.Calibration

    def time(self) -> float: ...
    def joint_state(self) -> tuple[np.ndarray, float]: ...           # measured arm joints (rad), timestamp
    def gripper_state(self) -> Any: ...                              # giftbox.deploy.adapter.GripperState
    def wrist_wrench(self) -> tuple[np.ndarray, float] | None: ...   # (fx, fy, fz, tx, ty, tz), timestamp
    def pad_poses(self) -> dict: ...                    # {"left": (p, R), "right": (p, R)}: base frame, measured joints
    def pad_size(self) -> dict: ...                     # {"left": (length, width) m, "right": ...}
    def wrist_view(self) -> tuple: ...                  # (camera, state, rgb, depth), grabbed now (giftbox.cell)


@runtime_checkable
class TouchProvider(Protocol):
    deployable: bool                                    # False: simulation only
    api_version: str                                    # TOUCH_API it implements

    def bind(self, ctx: TouchContext) -> None:
        """Called once with the cell's context (load models, check the licence or the sensors here)."""

    def read(self, t: float) -> dict:
        """The canvas of both pads at cell time t."""

    def status(self) -> dict:
        """Provider, version, health (e.g. model, licence, measured latency)."""

    def close(self) -> None:
        """Release resources."""


class SimContactTouch:
    """The canvas from the simulator's pad contacts (giftbox.sim.env.GiftEnv.touch). Reference; simulation only."""
    deployable = False
    api_version = TOUCH_API

    def __init__(self, env):
        self.env = env; self.ctx = None

    def bind(self, ctx):
        self.ctx = ctx

    def read(self, t):
        return self.env.touch()

    def status(self):
        return dict(provider="sim", deployable=False, api_version=TOUCH_API, source="simulator pad contacts")

    def close(self):
        pass


def installed():
    """Names of the installed touch provider packages (entry-point group ENTRY_POINTS)."""
    from importlib.metadata import entry_points
    return sorted(e.name for e in entry_points(group=ENTRY_POINTS))


def load_provider(spec, env=None, **kwargs):
    """A touch provider by name: "sim" (needs the twin's env), an installed NAME, or "package.module:Class" (constructed
    with kwargs). The provider's major API version must match TOUCH_API's."""
    if spec == "sim":
        if env is None:
            raise ValueError("touch provider 'sim' reads the simulator's contacts: it exists only in the twin")
        prov = SimContactTouch(env)
    elif ":" in spec:
        import importlib
        mod, _, cls = spec.partition(":")
        prov = getattr(importlib.import_module(mod), cls)(**kwargs)
    else:
        from importlib.metadata import entry_points
        eps = [e for e in entry_points(group=ENTRY_POINTS) if e.name == spec]
        if not eps:
            raise LookupError(f"touch provider {spec!r} is not installed (entry-point group {ENTRY_POINTS}; installed: "
                              f"{installed() or 'none'})")
        prov = eps[0].load()(**kwargs)
    v = str(getattr(prov, "api_version", ""))
    if v.split(".")[0] != TOUCH_API.split(".")[0]:
        raise ValueError(f"touch provider {spec!r} implements touch API {v or '?'}, this package needs {TOUCH_API}")
    return prov


def validate_canvas(canvas):
    """Problems with a canvas against PAD_FIELDS (empty: it is complete and well typed)."""
    out = []
    for side in ("left", "right"):
        pad = canvas.get(side) if isinstance(canvas, dict) else None
        if not isinstance(pad, dict):
            out.append(f"{side}: missing"); continue
        for k, (typ, _, _) in PAD_FIELDS.items():
            if k not in pad:
                out.append(f"{side}.{k}: missing"); continue
            v = pad[k]
            if typ == "bool" and not isinstance(v, (bool, np.bool_)):
                out.append(f"{side}.{k}: not a bool")
            elif typ in ("float", "int") and not (np.isscalar(v) and np.isfinite(float(v))):
                out.append(f"{side}.{k}: not a finite number")
            elif typ in ("vec2", "vec3") and np.shape(v) != ((2,) if typ == "vec2" else (3,)):
                out.append(f"{side}.{k}: not a {typ}")
    return out
