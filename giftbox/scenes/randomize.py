"""Domain randomization for the gift-box unboxing task.

Four groups, by when they act and who notices them:

  scene    FP overrides that change the built model: box size and placement, lid overhang, ribbon width and material,
           bow geometry and its position on the lid, contact friction, lid stiffness. Every sampled scene needs its own
           settled initial state (gyre-ribbon init-state, ~25 s). Visible quantities get wide ranges; quantities nobody can
           see (friction, stiffness, density, yield) get narrow ranges around the measured / tuned values.
  physics  per-episode model edits that need no re-settling: the tension at which the knot lets go, the untied
           ribbon's relaxation (twin model), gripper-pad friction.
  obs      what the program's sensors report, the simulation itself unchanged: camera calibration error (fixed camera
           extrinsics, wrist hand-eye, intrinsics), D435-like depth noise and dropouts, RGB noise / exposure / white
           balance, lighting, ribbon and box colours (within their colour families), touch gain / noise / threshold, and
           the robot's TCP calibration offset (where the hand really goes vs. where the program believes it is).
  policy   the code-as-policy program's own free parameters (program.unbox.CapParams): grasp offsets, pull direction /
           distance / speed, release-detection threshold, tail placement, stroke pitch / overshoot / order / speed,
           flip approach pitch / speed / angle. Behavioural diversity for learning from the program's rollouts.

A scene spec (one JSON object per line in a scenes file, see gyre-ribbon scenes) holds the sampled values of all groups,
so an episode is reproducible from its spec alone. `scale` in [0, 1] shrinks every range toward the nominal value
(0 = the nominal scene, 1 = the full ranges below).
"""
from __future__ import annotations
import colorsys
import numpy as np
import giftbox.robots.spec as robots

# (nominal, low, high, kind) -- kind: "u" uniform, "log" log-uniform
SCENE = {
    # visible: wide
    "L": (0.150, 0.135, 0.165, "u"),            # box length (x), m
    "W": (0.110, 0.100, 0.120, "u"),            # box depth (y; hinge on the robot side, lip on the far side)
    "H": (0.090, 0.080, 0.100, "u"),            # box height
    "bx": (-0.050, -0.065, -0.035, "u"),        # box centre on the table
    "by": (-0.450, -0.465, -0.435, "u"),
    "lid_ov": (0.008, 0.006, 0.010, "u"),       # lid lip overhang past the far wall
    "rw": (0.025, 0.021, 0.029, "u"),           # ribbon width
    "tail_len": (0.100, 0.085, 0.115, "u"),
    "tail_ang_deg": (35.0, 28.0, 42.0, "u"),
    "loop_A": (0.032, 0.028, 0.036, "u"),       # bow loop size
    "knot_dx": (0.0, -0.006, 0.006, "u"),       # bow position on the lid (band runs along x through the knot)
    "knot_dy": (0.0, -0.010, 0.010, "u"),
    # invisible: narrow, around the tuned values
    "r_friction": (0.35, 0.25, 0.45, "u"),
    "r_lin_density": (0.0012, 0.0010, 0.0014, "u"),
    "r_young": (2.0e9, 1.5e9, 2.7e9, "log"),
    "r_yield_bend": (0.0010, 0.0008, 0.0013, "u"),
    "r_damping": (1.0e-3, 7e-4, 1.4e-3, "log"),
    "box_friction": (0.35, 0.28, 0.45, "u"),
    "lid_young": (1.6e9, 1.2e9, 2.1e9, "log"),  # paperboard lid (flip phase)
}

PHYSICS = {
    "F_rel": (0.080, 0.065, 0.095, "u"),        # knot lets go at this tension above its resting load, N
    "untie_beta": (0.30, 0.20, 0.40, "u"),      # untied loops keep this fraction of their curl
    "untie_young": (6.7e8, 5.0e8, 9.0e8, "log"),
    "pad_friction_scale": (1.0, 0.80, 1.25, "u"),
}

OBS = {
    # camera calibration error (believed pose / intrinsics vs. the true ones); per-axis bounds
    "fixed_cam_pos_mm": (0.0, -2.0, 2.0, "u"),
    "fixed_cam_rot_deg": (0.0, -0.3, 0.3, "u"),
    "wrist_cam_pos_mm": (0.0, -1.5, 1.5, "u"),
    "wrist_cam_rot_deg": (0.0, -0.4, 0.4, "u"),
    "focal_err": (0.0, -0.008, 0.008, "u"),     # relative
    "pp_err_px": (0.0, -2.0, 2.0, "u"),
    # depth: sigma_z = k z^2 (m), random and edge dropouts (0 = invalid, like the D435)
    "depth_k": (0.0, 0.001, 0.004, "u"),
    "depth_dropout": (0.0, 0.0, 0.02, "u"),
    "depth_edge_dropout": (0.0, 0.0, 0.5, "u"),
    # RGB
    "rgb_sigma": (0.0, 0.0, 3.0, "u"),          # /255
    "exposure": (1.0, 0.92, 1.08, "u"),         # image-level exposure error on top of the rendered light change
    "contrast": (1.0, 0.92, 1.08, "u"),
    "wb_gain": (1.0, 0.985, 1.015, "u"),        # per channel, residual after auto white balance (the sheer ribbon over
                                                # the purple box has S ~0.1: +-4 % moved its hue by 20 deg)
    # scene appearance (rendered, so videos show it too)
    "light_scale": (1.0, 0.75, 1.25, "u"),
    "light_dir_deg": (0.0, -12.0, 12.0, "u"),   # per light, per axis
    "ribbon_hue": (333.0, 322.0, 344.0, "u"),   # pink / rose organza
    "ribbon_sat": (0.37, 0.30, 0.44, "u"),
    "ribbon_val": (0.98, 0.93, 1.0, "u"),
    "ribbon_alpha": (0.55, 0.45, 0.65, "u"),
    "box_hue": (261.0, 254.0, 268.0, "u"),      # purple board
    "box_sat": (0.70, 0.62, 0.76, "u"),
    "box_val": (0.60, 0.52, 0.66, "u"),
    # touch (per pad)
    "touch_gain": (1.0, 0.85, 1.15, "u"),
    "touch_noise_N": (0.0, 0.0, 0.015, "u"),
    "touch_centroid_mm": (0.0, 0.0, 0.3, "u"),
    "touch_thresh_N": (0.001, 0.001, 0.008, "u"),
    "ft_noise_N": (0.0, 0.0, 0.05, "u"),        # wrist force/torque sensor (force part), per reading
    # robot TCP calibration offset (actual = commanded + offset), per axis
    "tcp_xy_mm": (0.0, -1.0, 1.0, "u"),
    "tcp_z_mm": (0.0, -0.5, 0.5, "u"),
}

POLICY = {
    "grasp_dz_mm": (0.0, -1.5, 1.5, "u"),       # grasp point offset from the perceived tail centroid
    "grasp_dw_mm": (0.0, -2.0, 2.0, "u"),       # ... along the strip width
    "grasp_ramp_s": (1.0, 0.8, 1.3, "u"),
    "approach_h": (0.07, 0.05, 0.09, "u"),
    "pull_out": (0.05, 0.04, 0.06, "u"),        # pull: outward / upward distance, yaw off the knot->tail direction
    "pull_up": (0.06, 0.05, 0.07, "u"),
    "pull_yaw_deg": (0.0, -12.0, 12.0, "u"),
    "pull_time_s": (2.0, 1.6, 2.4, "u"),
    "rel_frac": (0.25, 0.20, 0.30, "u"),        # knot release = net pull < rel_frac * peak for 2 frames
    "place_dx": (0.0, -0.02, 0.02, "u"),        # where the tail is laid down beside the box
    "place_dy": (0.0, -0.02, 0.02, "u"),
    "stroke_pitch": (0.030, 0.026, 0.032, "u"),
    "stroke_over": (0.006, 0.004, 0.009, "u"),
    "stroke_behind": (0.015, 0.012, 0.018, "u"),
    "stroke_seg_s": (0.10, 0.08, 0.12, "u"),    # time per 8 mm of push
    "transfer_h": (0.020, 0.015, 0.025, "u"),
    "stroke_desc": (0.0, 0.0, 1.0, "bool"),     # stroke order along the strand
    "flip_pitch_deg": (55.0, 50.0, 60.0, "u"),
    "flip_step_s": (0.12, 0.10, 0.15, "u"),
    "flip_angle_deg": (110.0, 108.0, 115.0, "u"),
}

GROUPS = {"scene": SCENE, "physics": PHYSICS, "obs": OBS, "policy": POLICY}

# ------------------------------------------------------------------ the wide envelope (adaptability work, 12-09)
# Other users' cells: other box sizes / colours / ribbons, the robot mounted elsewhere relative to the box, the scene
# camera anywhere on the far side, coarser calibration. Invisible physics stays as SCENE / PHYSICS (narrow, measured).
WIDE_SCENE = dict(SCENE)
WIDE_SCENE.update({
    "L": (0.150, 0.120, 0.220, "u"), "W": (0.110, 0.090, 0.160, "u"), "H": (0.090, 0.065, 0.130, "u"),
    "bx": (-0.050, -0.110, 0.010, "u"), "by": (-0.450, -0.500, -0.400, "u"),
    "lid_ov": (0.008, 0.005, 0.012, "u"), "rw": (0.025, 0.018, 0.035, "u"),
    "tail_len": (0.100, 0.090, 0.140, "u"), "tail_ang_deg": (35.0, 25.0, 45.0, "u"), "loop_A": (0.032, 0.026, 0.040, "u"),
    "knot_dx": (0.0, -0.010, 0.010, "u"), "knot_dy": (0.0, -0.012, 0.012, "u"),
    # robot mounting relative to the table (the program sees the box and the scene camera move and turn instead)
    "base_x": (0.0, -0.08, 0.08, "u"), "base_y": (0.0, -0.04, 0.06, "u"), "base_yaw_deg": (0.0, -25.0, 25.0, "u"),
})
WIDE_OBS = dict(OBS)
WIDE_OBS.update({
    "fixed_cam_pos_mm": (0.0, -4.0, 4.0, "u"), "fixed_cam_rot_deg": (0.0, -0.6, 0.6, "u"),
    "wrist_cam_pos_mm": (0.0, -3.0, 3.0, "u"), "wrist_cam_rot_deg": (0.0, -0.8, 0.8, "u"),
    "focal_err": (0.0, -0.012, 0.012, "u"), "pp_err_px": (0.0, -3.0, 3.0, "u"),
    "rgb_sigma": (0.0, 0.0, 4.0, "u"), "exposure": (1.0, 0.85, 1.15, "u"), "contrast": (1.0, 0.85, 1.15, "u"),
    "wb_gain": (1.0, 0.97, 1.03, "u"), "light_scale": (1.0, 0.6, 1.4, "u"),
    # colours: any ribbon (sheer organza .. opaque satin) on any box, with contrast >= WIDE_MIN_DE (see _wide_colours)
    "ribbon_hue": (333.0, 0.0, 360.0, "u"), "ribbon_sat": (0.37, 0.0, 0.9, "u"), "ribbon_val": (0.98, 0.08, 1.0, "u"),
    "ribbon_alpha": (0.55, 0.5, 1.0, "u"),
    "box_hue": (261.0, 0.0, 360.0, "u"), "box_sat": (0.70, 0.0, 0.85, "u"), "box_val": (0.60, 0.10, 0.95, "u"),
    "tcp_xy_mm": (0.0, -2.0, 2.0, "u"), "tcp_z_mm": (0.0, -1.0, 1.0, "u"),
})
WIDE_CAM = {"az": (0.0, -35.0, 35.0), "el": (37.0, 25.0, 55.0), "dist": (0.65, 0.45, 0.85), "ax": (0.0, -0.03, 0.03),
            "ay": (0.0, -0.03, 0.03)}
WIDE_MIN_DE = 25.0
WIDE = {"scene": WIDE_SCENE, "physics": PHYSICS, "obs": WIDE_OBS, "policy": POLICY}
ENVELOPES = {"base": GROUPS, "wide": WIDE}


def _lab(rgb):
    x = np.asarray(rgb, float)
    x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ x / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def colour_contrast(o):
    """CIE76 dE between the box and the ribbon lying on it (alpha-blended over the box colour)."""
    box = hsv_rgba(o["box_hue"], o["box_sat"], o["box_val"])[:3]
    rib = hsv_rgba(o["ribbon_hue"], o["ribbon_sat"], o["ribbon_val"])[:3]
    a = o["ribbon_alpha"]
    return float(np.linalg.norm(_lab(a * rib + (1 - a) * box) - _lab(box)))
PER_AXIS = {"fixed_cam_pos_mm": 3, "fixed_cam_rot_deg": 3, "wrist_cam_pos_mm": 3, "wrist_cam_rot_deg": 3,
            "focal_err": 2, "pp_err_px": 2, "wb_gain": 3, "touch_gain": 2, "touch_noise_N": 1, "tcp_xy_mm": 2}


def _draw(rng, nom, lo, hi, kind, scale):
    if kind == "bool":
        return bool(rng.random() < 0.5 * scale)
    if kind == "log":
        v = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        return float(np.exp(np.log(nom) + scale * (np.log(v) - np.log(nom))))
    v = float(rng.uniform(lo, hi))
    return nom + scale * (v - nom)


def nominal(group):
    return {k: (v[0] if v[3] != "bool" else False) for k, v in GROUPS[group].items()}


def sample(group, rng, scale=1.0, envelope="base"):
    """One draw of a group's parameters (vectors for the per-axis entries). envelope "wide": the WIDE tables, plus the
    scene camera placement and contrast-checked colours (drawn from their own stream seeded by one draw of rng, so the
    draw order of everything else is fixed)."""
    out = {}
    for k, (nom, lo, hi, kind) in ENVELOPES[envelope][group].items():
        n = PER_AXIS.get(k, 1)
        vals = [_draw(rng, nom, lo, hi, kind, scale) for _ in range(n)]
        out[k] = vals if n > 1 else vals[0]
    if group == "obs":
        jit = 12.0 if envelope == "base" else 25.0
        out["light_dir_deg"] = [[_draw(rng, 0.0, -jit, jit, "u", scale) for _ in range(3)] for _ in range(4)]
        if envelope == "wide":
            out["fixed_cam_place"] = [_draw(rng, nom, lo, hi, "u", scale) for nom, lo, hi in WIDE_CAM.values()]
            crng = np.random.default_rng(int(rng.integers(2**31)))
            keys = ("ribbon_hue", "ribbon_sat", "ribbon_val", "ribbon_alpha", "box_hue", "box_sat", "box_val")
            for _ in range(200):
                for k in keys:
                    nom, lo, hi, kind = WIDE_OBS[k]
                    out[k] = _draw(crng, nom, lo, hi, kind, scale)
                if scale == 0 or colour_contrast(out) >= WIDE_MIN_DE:
                    break
            out["colour_dE"] = round(colour_contrast(out), 1)
    return out


def hsv_rgba(h_deg, s, v, a=1.0):
    r, g, b = colorsys.hsv_to_rgb((h_deg % 360) / 360.0, s, v)
    return np.array([r, g, b, a])


def rotvec_deg(v):
    from scipy.spatial.transform import Rotation as R
    return R.from_rotvec(np.radians(np.asarray(v, float))).as_matrix()


# ------------------------------------------------------------------ application (simulator side)
def look_at_quat(pos, aim):
    """MuJoCo camera quaternion (w, x, y, z) looking from pos at aim, image up = world up (camera looks along -z, y up)."""
    from scipy.spatial.transform import Rotation as R_
    f = np.asarray(aim, float) - np.asarray(pos, float); f /= np.linalg.norm(f)
    z = -f; x = np.cross([0.0, 0.0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    q = R_.from_matrix(np.stack([x, y, z], 1)).as_quat()           # x, y, z, w
    return np.array([q[3], q[0], q[1], q[2]])


def fixed_cam_pose(place, fp):
    """Scene camera placement: place = [azimuth deg (0 = the twin's side, opposite the robot; + toward +x), elevation deg
    above the lid plane, distance m from the aim point, aim dx, dy m from the box centre]; fp = the scene's FP."""
    from giftbox.sim.scene import TABLETOP_Z, to_world
    az, el, dist, ax, ay = place
    aim = np.array([fp.bx + ax, fp.by + ay, TABLETOP_Z + fp.H])
    a, e = np.radians(az), np.radians(el)
    pos = aim + dist * np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    if getattr(fp, "box_yaw_deg", 0.0):          # the camera belongs to the cell, which turns about the box (cell_turn)
        pos = np.r_[to_world(fp, pos), pos[2]]; aim = np.r_[to_world(fp, aim), aim[2]]
    return pos, look_at_quat(pos, aim)


def apply_model(m, obs, physics, fp=None):
    """Rendered appearance and pad friction on one freshly compiled model (call once per model; the env applies it to
    each of its three models: tied ribbon, untied twin, flex lid). obs["fixed_cam_place"] (with fp) moves the scene
    camera (see fixed_cam_pose): what the camera sees; the program's belief of its pose carries the calibration error."""
    import mujoco
    if obs and obs.get("fixed_cam_place") is not None and fp is not None:
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "fixed_rgb")
        pos, quat = fixed_cam_pose(obs["fixed_cam_place"], fp)
        m.cam_pos[cid] = pos; m.cam_quat[cid] = quat
    if obs:
        fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "rib")
        if fid >= 0:
            m.flex_rgba[fid] = hsv_rgba(obs["ribbon_hue"], obs["ribbon_sat"], obs["ribbon_val"], obs["ribbon_alpha"])
        box = hsv_rgba(obs["box_hue"], obs["box_sat"], obs["box_val"])
        mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "gb_box")
        if mid >= 0:
            m.mat_rgba[mid] = box
        for name in ("gb_lid", "lid"):                       # continuous paperboard lid of the flip phase
            lf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name)
            if lf >= 0:
                m.flex_rgba[lf] = box
        dif, spec, ldir = m.light_diffuse.copy(), m.light_specular.copy(), m.light_dir.copy()
        m.light_diffuse[:] = np.clip(dif * obs["light_scale"], 0, 1)
        m.light_specular[:] = np.clip(spec * obs["light_scale"], 0, 1)
        jit = obs.get("light_dir_deg") or []
        yc = -np.radians(getattr(fp, "box_yaw_deg", 0.0) or 0.0)        # the lights belong to the cell (cell_turn):
        Rc = np.array([[np.cos(yc), -np.sin(yc), 0], [np.sin(yc), np.cos(yc), 0], [0, 0, 1]])   # jitter in its axes
        for i in range(m.nlight):
            if i < len(jit):
                dvec = (Rc @ rotvec_deg(jit[i]) @ Rc.T @ ldir[i]) if yc else rotvec_deg(jit[i]) @ ldir[i]
                m.light_dir[i] = dvec / max(np.linalg.norm(dvec), 1e-9)
    if physics and physics.get("pad_friction_scale", 1.0) != 1.0:
        pads = robots.get(getattr(fp, "robot", None) or robots.DEFAULT_ROBOT).pad_names
        for g in [m.geom(n).id for n in pads]:
            m.geom_friction[g, 0] *= physics["pad_friction_scale"]


class CamError:
    """Calibration error of one camera: the program deprojects with the believed pose / intrinsics."""

    def __init__(self, pos_mm=(0, 0, 0), rot_deg=(0, 0, 0), focal=(0, 0), pp_px=(0, 0)):
        self.dp = np.asarray(pos_mm, float) * 1e-3        # camera frame
        self.dR = rotvec_deg(rot_deg)
        self.focal = np.asarray(focal, float); self.pp = np.asarray(pp_px, float)

    def pose(self, p, Rm):
        return p + Rm @ self.dp, Rm @ self.dR


class ImageNoise:
    """RGB / depth corruption applied to what the program receives (D435-like depth: sigma = k z^2, invalid = 0)."""

    def __init__(self, obs, rng):
        self.o = obs; self.rng = rng

    def rgb(self, img):
        o = self.o
        x = img.astype(np.float32) / 255.0
        x = (x - 0.5) * o["contrast"] + 0.5
        x = x * o["exposure"] * np.asarray(o["wb_gain"], np.float32)[None, None, :]
        if o["rgb_sigma"] > 0:
            x = x + self.rng.normal(0, o["rgb_sigma"] / 255.0, x.shape).astype(np.float32)
        return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)

    def depth(self, dep):
        o = self.o; z = dep.astype(np.float64).copy()
        if o["depth_k"] > 0:
            z = z + self.rng.normal(0, 1, z.shape) * o["depth_k"] * z * z
        bad = np.zeros(z.shape, bool)
        if o["depth_dropout"] > 0:
            bad |= self.rng.random(z.shape) < o["depth_dropout"]
        if o["depth_edge_dropout"] > 0:
            gy, gx = np.gradient(dep.astype(np.float64))
            edge = np.hypot(gx, gy) > 0.005
            bad |= edge & (self.rng.random(z.shape) < o["depth_edge_dropout"])
        z[bad] = 0.0
        return z.astype(dep.dtype)


class TouchNoise:
    def __init__(self, obs, rng):
        self.o = obs; self.rng = rng
        self.gain = dict(zip(("left", "right"), obs["touch_gain"]))

    def apply(self, side, normal, F, shear, cen):
        o = self.o; g = self.gain[side]
        nz = o["touch_noise_N"]
        normal = normal * g + (self.rng.normal(0, nz) if nz > 0 else 0.0)
        F = F * g + (self.rng.normal(0, nz, 3) if nz > 0 else 0.0)
        shear = shear * g + (self.rng.normal(0, nz, 2) if nz > 0 else 0.0)
        if o["touch_centroid_mm"] > 0:
            cen = cen + self.rng.normal(0, o["touch_centroid_mm"], 2)
        return max(normal, 0.0), F, shear, cen, normal > o["touch_thresh_N"]
