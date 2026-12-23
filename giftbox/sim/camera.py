"""Simulated RGB-D cameras of the cell (fixed scene camera, wrist camera), with calibration error: images are
rendered at the true pose, deprojection uses the believed pose and intrinsics (what a calibrated real cell knows)."""
import numpy as np
import mujoco


class Cam:
    """`err` (scenes.randomize.CamError): calibration error -- deprojection uses the believed pose / intrinsics while MuJoCo
    renders with the true ones. `noise` (scenes.randomize.ImageNoise): corrupts the images the program receives."""

    def __init__(self, m, name, scale=0.5, err=None, noise=None, self_geoms=None, self_dilate=2):
        self.m = m; self.err = err; self.noise = noise
        self.id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
        assert self.id >= 0, name
        res = m.cam_resolution[self.id].astype(int)
        self.W, self.H = int(res[0] * scale), int(res[1] * scale)
        # intrinsics in pixels (MuJoCo stores focal length and principal point in sensor units)
        ss = m.cam_sensorsize[self.id]; fi = m.cam_intrinsic[self.id]
        self.fx = fi[0] / ss[0] * self.W; self.fy = fi[1] / ss[1] * self.H
        self.cx = self.W / 2 - fi[2] / ss[0] * self.W; self.cy = self.H / 2 - fi[3] / ss[1] * self.H   # sign checked against truth (test_pp.py)
        if err is not None:
            self.fx *= 1 + err.focal[0]; self.fy *= 1 + err.focal[1]
            self.cx += err.pp[0] * scale; self.cy += err.pp[1] * scale
        self.rgb_r = mujoco.Renderer(m, self.H, self.W)
        # robot self-filter: the arm and its mount, rendered at the measured joint angles (a real cell renders its URDF
        # with the camera calibration), are cut from the depth image, dilated by self_dilate px for the calibration
        # error. Off when self_geoms is None (robot config `self_filter: false`).
        self.self_geoms = None if self_geoms is None else np.array(sorted(self_geoms), np.int64)
        self.self_dilate = int(self_dilate)
        # Depth and segmentation are rendered without multisampling (the model's offsamples applies to RGB only). With
        # MSAA the resolved depth at a surface seen nearly edge-on can lie in front of every surface at that pixel: the
        # box's -y wall, hidden under the lid and seen edge-on from the wrist camera, came out as a 1-px line 3-18 mm
        # above the lid (ray casts there hit the lid), which the program read as raised ribbon along the lip on every
        # look. MSAA also blends segmentation ids at edges into ids of unrelated geoms. A depth sensor returns one
        # range per pixel; image noise and edge dropout are modelled separately (scenes.randomize.ImageNoise).
        os0 = int(m.vis.quality.offsamples); m.vis.quality.offsamples = 0
        try:
            self.dep_r = mujoco.Renderer(m, self.H, self.W); self.dep_r.enable_depth_rendering()
            if self.self_geoms is not None:
                self.seg_r = mujoco.Renderer(m, self.H, self.W); self.seg_r.enable_segmentation_rendering()
        finally:
            m.vis.quality.offsamples = os0

    def self_mask(self, d):
        """Pixels of the robot and its mount (the self-filter), or None."""
        if self.self_geoms is None:
            return None
        from scipy import ndimage
        self.seg_r.update_scene(d, camera=self.id); seg = self.seg_r.render()
        mk = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], self.self_geoms)
        return ndimage.binary_dilation(mk, iterations=self.self_dilate) if self.self_dilate > 0 and mk.any() else mk

    def grab(self, d):
        self.rgb_r.update_scene(d, camera=self.id); rgb = self.rgb_r.render().copy()
        self.dep_r.update_scene(d, camera=self.id); dep = self.dep_r.render().copy()
        if self.noise is not None:
            rgb, dep = self.noise.rgb(rgb), self.noise.depth(dep)
        mk = self.self_mask(d)
        if mk is not None:
            dep[mk] = 0.0                       # no depth there: deproject drops it
        return rgb, dep

    def pose(self, d):
        """The pose the program believes (calibration + kinematics), not necessarily the rendering pose."""
        p, Rm = d.cam_xpos[self.id].copy(), d.cam_xmat[self.id].reshape(3, 3).copy()
        return self.err.pose(p, Rm) if self.err is not None else (p, Rm)

    def deproject(self, d, dep, mask):
        """World points of the masked pixels (MuJoCo camera: looks along -z, y up)."""
        v, u = np.nonzero(mask)
        z = dep[v, u]
        ok = (z > 0.01) & (z < 3.0)
        u, v, z = u[ok], v[ok], z[ok]
        xc = (u + 0.5 - self.cx) / self.fx * z; yc = -(v + 0.5 - self.cy) / self.fy * z
        Pc = np.stack([xc, yc, -z], axis=1)
        p, R = self.pose(d)
        return Pc @ R.T + p

    def project(self, d, X):
        p, R = self.pose(d)
        Pc = (np.asarray(X) - p) @ R
        z = -Pc[:, 2]
        u = self.fx * Pc[:, 0] / z + self.cx - 0.5; v = -self.fy * Pc[:, 1] / z + self.cy - 0.5
        return u, v, z
