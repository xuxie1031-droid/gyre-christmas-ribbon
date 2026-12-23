"""Observation layer for the gift-box CaP program: only what the real cell has.

Cameras: `fixed_rgb` (calibrated scene camera) and `wrist_rgb` (D435 on the gripper), RGB-D. The ribbon is segmented by
colour (pink organza, translucent over a purple box) and deprojected to world points with the calibrated intrinsics and
the camera pose (fixed: extrinsic calibration; wrist: forward kinematics). No simulator state is read here except the
rendered images and the camera poses the real robot also knows."""
import numpy as np


def rgb2hsv(rgb):
    x = rgb.astype(float) / 255.0
    mx = x.max(-1); mn = x.min(-1); df = mx - mn + 1e-9
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, (g - b) / df % 6, np.where(mx == g, (b - r) / df + 2, (r - g) / df + 4)) * 60.0
    s = np.where(mx > 0, df / (mx + 1e-9), 0); return h, s, mx


def ribbon_mask(rgb, h_lo=240.0, h_hi=345.0, s_min=0.035, s_max=0.45, v_min=0.80, s_max_boxhue=0.30, box_hue_hi=268.0):
    """Sheer pink organza renders bright and weakly saturated (V >= 0.87, S 0.03-0.3, hue 260-325 alone or over the
    purple box). Excludes the saturated purple box (S ~0.63), the dark grey-green table (V ~0.5), the black/silver robot,
    the beige box interior (hue ~35) and white walls (S ~0; also dropped by the workspace filter). h_lo 240 (was 250):
    the sheer ribbon over the box sits at hue 255-270 with S ~0.1, where a 1-2 % white-balance error moves the hue by
    ~10 deg."""
    h, s, v = rgb2hsv(rgb)
    # near the box's own hue (washed-out lid edges reach S ~0.54 at hue ~261) only weakly saturated pixels count
    return (h >= h_lo) & (h <= h_hi) & (s >= s_min) & (s <= s_max) & (v >= v_min) & ((h >= box_hue_hi) | (s <= s_max_boxhue))


def in_workspace(P, centre, half=(0.30, 0.30), z_lo=-0.20, z_hi=0.25):
    """Keep points above the table near the box (known cell geometry)."""
    return P[(np.abs(P[:, 0] - centre[0]) < half[0]) & (np.abs(P[:, 1] - centre[1]) < half[1]) & (P[:, 2] > z_lo) & (P[:, 2] < z_hi)]


# ------------------------------------------------------------------ scene estimates for the CaP program
def box_mask(rgb):
    """Saturated purple box (hue ~262, S ~0.63)."""
    h, s, v = rgb2hsv(rgb)
    return (h >= 245) & (h <= 280) & (s >= 0.40) & (v >= 0.35)


def estimate_box(views, centre_guess, half=(0.30, 0.30)):
    """Box top from RGB-D views [(cam, d, rgb, dep)]: lid-top height = top cluster of purple points, footprint = their
    x/y extent (axis-aligned, the box is not rotated in this task). Returns dict(cx, cy, L, W, top)."""
    P = np.vstack([in_workspace(c.deproject(d_, dep, box_mask(rgb)), centre_guess, half) for c, d_, rgb, dep in views])
    if len(P) < 50:
        return None
    zt = np.percentile(P[:, 2], 98)
    top = P[P[:, 2] > zt - 0.004]
    x0, x1 = np.percentile(top[:, 0], [1, 99]); y0, y1 = np.percentile(top[:, 1], [1, 99])
    return dict(cx=float((x0 + x1) / 2), cy=float((y0 + y1) / 2), L=float(x1 - x0), W=float(y1 - y0), top=float(np.median(top[:, 2])), n=len(top))


def ribbon_cloud(views, centre_guess):
    return np.vstack([in_workspace(c.deproject(d_, dep, ribbon_mask(rgb)), centre_guess) for c, d_, rgb, dep in views])


def raised_cloud(views, box, h_lo=0.008, h_hi=0.05, margin=0.03):
    """Everything the depth cameras see 8-50 mm above the lid top over the box footprint (+ margin), colour ignored. At
    the capture pose nothing but ribbon is there, so this finds a raised tail whatever its colour looks like (sheer
    organza against the dark table can fail the colour test entirely)."""
    out = []
    for c, d_, rgb, dep in views:
        P = c.deproject(d_, dep, np.ones(dep.shape, bool))
        rel = P[:, 2] - box["top"]
        keep = (rel > h_lo) & (rel < h_hi) & (np.abs(P[:, 0] - box["cx"]) < box["L"] / 2 + margin) & \
               (np.abs(P[:, 1] - box["cy"]) < box["W"] / 2 + margin)
        out.append(P[keep])
    return np.vstack(out)


def knot_estimate(Pr, box, h_min=0.018, n_min=30):
    """Bow centre on the lid. y: median of the highest ribbon (the loops, which straddle the band symmetrically across
    its width; checked within +-5 mm under randomization). x: the lid centre -- the two loops differ in size and are seen
    unequally, so the median x of loop points is 30-50 mm off; the program assumes the bow sits roughly mid-band (the
    randomization moves it by <= 6 mm). Falls back to the lid centre if too few loop points are seen."""
    rel = Pr[:, 2] - box["top"]
    inlid = (np.abs(Pr[:, 0] - box["cx"]) < box["L"] / 2) & (np.abs(Pr[:, 1] - box["cy"]) < box["W"] / 2)
    hi = Pr[inlid & (rel > h_min) & (rel < 0.06)]
    if len(hi) < n_min:
        return float(box["cx"]), float(box["cy"])
    return float(box["cx"]), float(np.median(hi[:, 1]))


def raised_tail_target(Pr, box, h_lo=0.010, h_hi=0.015, front=0.020, ref_y=None):
    """The tail standing up toward the robot. Candidates: ribbon in front of the knot line (y > ref_y + front; ref_y =
    knot y, default the lid centre) and above h_lo, split into 3-D connected strands (6 mm linkage). The raised tail is
    the strand that reaches highest (it curls up to 20-35 mm; the other tail lies down on the lid and only its arch near
    the knot gets to 10-15 mm -- picking the strand with the most points at grasp height chose that one when segmentation
    thinned the raised tail). Returns (grasp point = mean of its h_lo..h_hi part, strip normal, strip width direction)
    from a local PCA, or None."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    rel = Pr[:, 2] - box["top"]
    ref_y = box["cy"] if ref_y is None else ref_y
    cand = Pr[(Pr[:, 1] > ref_y + front) & (rel > h_lo) & (rel < 0.06)]
    if len(cand) < 10:
        return None
    tr = cKDTree(cand); A = tr.sparse_distance_matrix(tr, 0.006)
    nc, lab = connected_components(A, directed=False)
    best = None
    for c in range(nc):
        Pc = cand[lab == c]; rc = Pc[:, 2] - box["top"]
        band = Pc[(rc > h_lo) & (rc < h_hi)]
        if len(band) < 10:
            continue
        top = float(np.percentile(rc, 95))
        if best is None or top > best[0]:
            best = (top, band)
    if best is None:
        return None
    sel = best[1]
    g = sel.mean(axis=0)
    loc = Pr[np.linalg.norm(Pr - g, axis=1) < 0.010]
    _, _, Vt = np.linalg.svd(loc - loc.mean(axis=0), full_matrices=False)
    nrm = Vt[2]; wdir = Vt[1] if abs(Vt[1][2]) < abs(Vt[0][2]) else Vt[0]
    return g, nrm, wdir


def lid_coverage(Pr, box, lid_ov=0.008, cell=0.005, dz=(-0.001, 0.006), lip_band=0.025):
    """Fraction of 5 mm lid cells with ribbon on them, ribbon points in the far-lip band, and the occupied cells."""
    x0, x1 = box["cx"] - box["L"] / 2, box["cx"] + box["L"] / 2
    y0, y1 = box["cy"] - box["W"] / 2, box["cy"] + box["W"] / 2
    rel = Pr[:, 2] - box["top"]
    on = Pr[(Pr[:, 0] > x0) & (Pr[:, 0] < x1) & (Pr[:, 1] > y0) & (Pr[:, 1] < y1) & (rel > dz[0]) & (rel < dz[1])]
    gx = int(np.ceil((x1 - x0) / cell)); gy = int(np.ceil((y1 - y0) / cell))
    ix = np.clip(((on[:, 0] - x0) / cell).astype(int), 0, gx - 1); iy = np.clip(((on[:, 1] - y0) / cell).astype(int), 0, gy - 1)
    cells = set(zip(ix.tolist(), iy.tolist()))
    return dict(coverage=len(cells) / (gx * gy), lip_pts=int((on[:, 1] < y0 + lip_band).sum()), on=on)
