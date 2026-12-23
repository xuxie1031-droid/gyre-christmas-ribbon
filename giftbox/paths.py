"""Where things are: the package's data (cell, robot configs, scene sets) and the outputs.

Environment variables: GIFTBOX_OUT (logs, videos, checkpoints; default ./out), GIFTBOX_INIT_DIR (settled initial
states; default GIFTBOX_OUT), GIFTBOX_ROBOT_CONFIGS (robot configs; default the package's robots/configs),
MENAGERIE (MuJoCo Menagerie checkout; default ~/.cache/robot_descriptions/mujoco_menagerie)."""
import os, sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
CELL_DIR = PKG / "sim" / "cell"
ROBOT_CONFIGS = Path(os.environ.get("GIFTBOX_ROBOT_CONFIGS", PKG / "robots" / "configs"))
SCENES = PKG / "scenes" / "data"
OUT = Path(os.environ.get("GIFTBOX_OUT", "out")).resolve()
INIT_DIR = Path(os.environ.get("GIFTBOX_INIT_DIR", OUT)).resolve()
ARM_BOUNDARY = PKG / "evaluate" / "arm_boundary.json"


def scenes_file(name):
    """A scenes file given as a path, or by name from the package's scene sets (scenes/data)."""
    p = Path(name)
    return p if p.exists() or p.is_absolute() else SCENES / p.name


def module_cmd(module, *args):
    """Command line that runs a giftbox module as a script in a new process (the same interpreter)."""
    return [sys.executable, "-u", "-m", module] + [str(a) for a in args]


def subprocess_env(**extra):
    """Environment for a child process: the package importable even without installing it, EGL rendering."""
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e.setdefault("MUJOCO_GL", "egl")
    e.update({k: str(v) for k, v in extra.items()})
    return e
