"""Planar frame changes for the gift-box program: the same environment seen in another frame that differs from it by a
yaw about the vertical and a horizontal shift (heights are unchanged, so table and lid heights keep their values).

Two uses:
  * simulator side: the program sees the robot base frame, as on a real robot (the base need not sit at the
    simulator's world origin; gyre-ribbon run wraps the environment when a scene moves the robot);
  * program side: once the box is found, the program works in the box frame (box centre at the origin, x along its
    length, +y toward the robot), so the box may stand at any yaw on the table.

`FrameEnv(env, T)` with T = (x, y, yaw) the pose of the new frame in the env's frame: every position, direction and
rotation the program exchanges with the environment (poses, moves, camera poses, touch and wrist forces) is converted;
everything else passes through unchanged."""
import numpy as np


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Frame:
    """Pose (x, y, yaw) of a frame F in a parent frame: p_parent = R p_F + t."""

    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.t = np.array([x, y, 0.0]); self.R = rz(yaw); self.yaw = float(yaw)

    def to_parent(self, p):
        return self.R @ np.asarray(p, float) + self.t

    def from_parent(self, p):
        return self.R.T @ (np.asarray(p, float) - self.t)

    def vec_to_parent(self, v):
        return self.R @ np.asarray(v, float)

    def vec_from_parent(self, v):
        return self.R.T @ np.asarray(v, float)

    def rot_to_parent(self, Rm):
        return self.R @ np.asarray(Rm, float)

    def rot_from_parent(self, Rm):
        return self.R.T @ np.asarray(Rm, float)


class CamInFrame:
    """A camera whose pose is reported in frame F (deproject / project then work in F)."""

    def __init__(self, cam, F):
        self._cam = cam; self._F = F

    def __getattr__(self, k):
        return getattr(self._cam, k)

    def pose(self, d):
        p, Rm = self._cam.pose(d)
        return self._F.from_parent(p), self._F.rot_from_parent(Rm)

    def deproject(self, d, dep, mask):
        P = self._cam.deproject(d, dep, mask)                     # parent-frame points (works for nested frames)
        return (np.asarray(P) - self._F.t) @ self._F.R

    def project(self, d, X):
        return self._cam.project(d, np.asarray(X, float) @ self._F.R.T + self._F.t)


class FrameEnv:
    """The environment seen in frame F (see module doc)."""

    def __init__(self, env, F, p_cap=None, R_cap=None):
        self._env = env; self._F = F
        self.p_cap = F.from_parent(env.p_cap) if p_cap is None else np.asarray(p_cap, float)
        self.R_cap = F.rot_from_parent(env.R_cap) if R_cap is None else np.asarray(R_cap, float)

    def __getattr__(self, k):
        return getattr(self._env, k)

    # poses and moves
    @property
    def pose(self):
        p, Rm = self._env.pose
        return self._F.from_parent(p), self._F.rot_from_parent(Rm)

    def pinch(self):
        return self._F.from_parent(self._env.pinch())

    def move(self, p, Rm=None, dur=1.0, grip=None):
        return self._env.move(self._F.to_parent(p), None if Rm is None else self._F.rot_to_parent(Rm), dur, grip=grip)

    def R_yaw(self, close_dir):
        """R_cap turned about the vertical so the closing direction lies along close_dir (in this frame)."""
        cur = self.R_cap[:, 1].copy(); cur[2] = 0; cur /= np.linalg.norm(cur)
        u = np.asarray(close_dir, float).copy(); u[2] = 0; u /= np.linalg.norm(u)
        ang = np.arctan2(cur[0] * u[1] - cur[1] * u[0], cur @ u)
        sp = getattr(self._env, "spec", None); rb = getattr(self._env, "rb", None)
        if rb is not None and hasattr(rb, "fold_angle"):                 # symmetric gripper, limited wrist roll
            ang = rb.fold_angle(ang)
        elif sp is not None and sp.fold_yaw and abs(ang) > np.pi / 2:
            ang -= np.copysign(np.pi, ang)
        return rz(ang) @ self.R_cap

    def front_extent(self, u):
        return self._env.front_extent(self._F.vec_to_parent(u))

    # sensing
    def _wrap(self, views):
        return [(CamInFrame(c, self._F), d, rgb, dep) for c, d, rgb, dep in views]

    def views(self):
        return self._wrap(self._env.views())

    def wrist_view(self):
        return self._wrap(self._env.wrist_view())

    def look(self, dur=1.2):
        """Camera pose of this frame (p_cap, R_cap), then both views."""
        self.move(self.p_cap, self.R_cap, dur); self.hold(0.3)
        return self.views()

    def touch(self):
        t = self._env.touch()
        out = {}
        for s, v in t.items():
            v = dict(v); v["F_world"] = self._F.vec_from_parent(v["F_world"]); out[s] = v
        return out

    def hand_force(self):
        return self._F.vec_from_parent(self._env.hand_force())

    def cell(self):
        c = dict(self._env.cell())
        c["region_c"] = tuple(self._F.from_parent([c["region_c"][0], c["region_c"][1], 0.0])[:2])
        return c
