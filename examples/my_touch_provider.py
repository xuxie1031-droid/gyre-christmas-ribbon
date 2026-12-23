"""Template: a touch provider (giftbox.deploy.touch.TouchProvider) for your own touch source, e.g. tactile sensors on
the fingers. Choose it with `gyre-ribbon deploy init ... --touch my_touch_provider:MyTouch` (this file's directory on
PYTHONPATH), or package it with an entry point in the group "gyre_ribbon.touch" and choose it by name.

The program reads the canvas between 50 ms motion segments: read() must return within READ_BUDGET_S (25 ms)."""
import numpy as np

from giftbox.deploy.touch import TOUCH_API


class MyTouch:
    deployable = True                            # it works on the real cell
    api_version = TOUCH_API

    def __init__(self, **kwargs):
        self.ctx = None; self.prev = {}          # TODO: open your sensors (kwargs: the config's touch_args)

    def bind(self, ctx):
        self.ctx = ctx                           # giftbox.deploy.touch.TouchContext: joints, gripper, wrench, pad poses / sizes, wrist view

    def read(self, t):
        out = {}
        for side in ("left", "right"):
            force = 0.0                          # TODO: normal force on this pad (N), from your sensor
            contact = force > 0.02
            cen = np.zeros(2)                    # TODO: contact centroid in the pad plane (mm)
            p = self.prev.get(side)
            out[side] = dict(contact=contact, area=0.0, centroid=cen, depth=0.0, force=force, shear=np.zeros(2),
                             onset=bool(contact and not (p and p["contact"])),
                             slip=bool(contact and p and p["contact"] and np.linalg.norm(cen - p["centroid"]) > 1.0),
                             masked=False, n=int(contact), F_world=np.zeros(3))   # TODO: F_world from the pad pose (ctx.pad_poses())
        self.prev = out
        return out

    def status(self):
        return dict(provider="my_touch", deployable=True, api_version=TOUCH_API)

    def close(self):
        pass                                     # TODO: close your sensors
