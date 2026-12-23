"""Colour-agnostic perception for the gift-box program (any box colour, any ribbon colour, any box pose on the table).

Only what a calibrated real cell gives: RGB-D views [(cam, d, rgb, dep)] with camera poses in the robot base frame, the
table height and the region of the table where the box may stand (cell facts, like the camera calibration).

1. `find_box`: a height map of everything above the table in the box region (all views fused, 4 mm cells) -> the box
   top is the dominant raised plane -> the largest connected patch of it -> minimum-area rectangle: centre, length,
   width, yaw, lid-top height. The rectangle's axes are labelled so that +y points toward the robot base (the lid
   hinge side; the far side carries the lip) and x runs along the other side.
2. `ColourModel.calibrate` (first look): for each view and each surface the camera sees -- lid top, each box wall, the
   table around the box -- the surface's own colour is the mode of its pixels' colour (CIELAB), with a robust spread.
   The ribbon covers part of each surface but never most of it, so the mode is the bare surface.
3. `ColourModel.ribbon_mask`: a pixel is ribbon if it lies on a known surface but its colour is far from that
   surface's colour (>= max(k * spread, dE_min)), or if it stands above the lid / table where no surface is (raised
   ribbon: loops, tails, strands lifted off the lid), inside the box region and below the hand.
Nothing here depends on a particular colour; a ribbon that matches its box (dE < dE_min) is out of specification."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy import ndimage

CELL = 0.004


# ------------------------------------------------------------------ colour
def rgb2lab(rgb):
    x = rgb.astype(np.float64) / 255.0
    x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = x @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16; a = 500 * (f[..., 0] - f[..., 1]); b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def lab_mode(lab, bins=3.0, min_n=30):
    """Mode of a set of Lab colours (3-D histogram, `bins` units per cell, 3x3x3 smoothing) and the robust spread of the
    colours around it (median distance of the nearest half)."""
    if len(lab) < min_n:
        return None
    q = np.floor(lab / bins).astype(np.int64)
    q0 = q.min(0); qs = q - q0; dims = qs.max(0) + 1
    if np.prod(dims) > 4e6:
        return None
    H = np.zeros(dims); np.add.at(H, tuple(qs.T), 1)
    H = ndimage.uniform_filter(H, 3, mode="constant")
    k = np.array(np.unravel_index(np.argmax(H), H.shape))
    c0 = (k + q0 + 0.5) * bins
    dist = np.linalg.norm(lab - c0, axis=1)
    near = lab[dist < np.percentile(dist, 50) + 1e-9]
    c = np.median(near, axis=0)
    dist = np.linalg.norm(lab - c, axis=1)
    spread = float(np.median(dist[dist < np.percentile(dist, 50) + 1e-9]))
    return dict(c=c, spread=max(spread, 0.5), n=int(len(lab)))


# ------------------------------------------------------------------ geometry
def deproject_all(cam, d, dep, step=1):
    """World (base-frame) points of every valid depth pixel, and their pixel indices."""
    H, W = dep.shape
    v, u = np.mgrid[0:H:step, 0:W:step]
    v = v.ravel(); u = u.ravel(); z = dep[v, u].astype(np.float64)
    ok = (z > 0.01) & (z < 3.0)
    v, u, z = v[ok], u[ok], z[ok]
    xc = (u + 0.5 - cam.cx) / cam.fx * z; yc = -(v + 0.5 - cam.cy) / cam.fy * z
    Pc = np.stack([xc, yc, -z], axis=1)
    p, Rm = cam.pose(d)
    return Pc @ Rm.T + p, v, u


def _robust_extents(Q, q=0.3, cell=CELL):
    """Extents of a filled patch (cells Q in some frame) along its two axes, ignoring outward protrusions: each side's
    edge is the q-quantile (inner side) over the columns of that column's outermost cell. Protrusions (ribbon tails at
    lid height past an edge) push a minority of columns outward and never inward (holes are filled)."""
    out = []
    for ax in (0, 1):
        oth = 1 - ax
        col = np.floor(Q[:, oth] / cell).astype(int)
        order = np.argsort(col); cs = col[order]; vs = Q[order, ax]
        brk = np.flatnonzero(np.diff(cs)) + 1
        mx = np.array([g.max() for g in np.split(vs, brk)]); mn = np.array([g.min() for g in np.split(vs, brk)])
        out.append((float(np.quantile(mn, 1 - q)), float(np.quantile(mx, q))))
    return out


def min_area_rect(xy, q=0.3):
    """Rectangle of a filled 2-D patch (cells xy): for each yaw, the protrusion-insensitive extents (_robust_extents) of
    the rotated cells give a rectangle; the yaw whose rectangle overlaps the patch best (IoU) wins (1 deg grid over
    [0, 90), then 0.1 deg around the best). Returns centre, yaw of the first side (rad), extent along it, extent across
    it (cell-centre extents)."""
    A = len(xy) * CELL * CELL

    def fit(a):
        c, s_ = np.cos(a), np.sin(a)
        Q = xy @ np.array([[c, -s_], [s_, c]])
        (u0, u1), (w0, w1) = _robust_extents(Q, q)
        u0 -= CELL / 2; u1 += CELL / 2; w0 -= CELL / 2; w1 += CELL / 2
        inside = ((Q[:, 0] >= u0) & (Q[:, 0] <= u1) & (Q[:, 1] >= w0) & (Q[:, 1] <= w1)).sum() * CELL * CELL
        iou = inside / (A + (u1 - u0) * (w1 - w0) - inside)
        return iou, a, u0, u1, w0, w1

    coarse = [fit(a) for a in np.radians(np.arange(0.0, 90.0, 1.0))]
    a0 = max(coarse, key=lambda r: r[0])[1]
    fine = [fit(a) for a in a0 + np.radians(np.arange(-2.0, 2.01, 0.1))]
    top_ = max(r[0] for r in fine)
    plateau = [r[1] for r in fine if r[0] >= top_ - 0.002]     # 4 mm cells: the IoU is flat over ~1-2 deg; take its middle
    _, a, u0, u1, w0, w1 = fit(float(np.mean(plateau)))
    c, s_ = np.cos(a), np.sin(a)
    cen = np.array([[c, -s_], [s_, c]]) @ np.array([(u0 + u1) / 2, (w0 + w1) / 2])
    return cen, a, float(u1 - u0 - CELL), float(w1 - w0 - CELL)


LW_MIN_DIFF, LW_MIN_FRAC = 0.010, 0.08     # sides closer than this (m, fraction of the longer) count as equal: label by the base


def find_box(views, cell, h_min=0.02, h_max=0.25, band=0.006):
    """Box from depth alone. cell: dict(table_z, region=(x0, x1, y0, y1), base=(x, y) of the robot base, default 0).
    Returns dict(cx, cy, yaw, L, W, top, n) in the base frame; yaw is the box x axis (L side) from the base x axis, with
    the box +y axis toward the robot base. None if no box is seen."""
    tz = cell["table_z"]; x0, x1, y0, y1 = cell["region"]
    P = []
    for c, d_, rgb, dep in views:
        Q, _, _ = deproject_all(c, d_, dep, step=2)
        h = Q[:, 2] - tz
        Q = Q[(Q[:, 0] > x0) & (Q[:, 0] < x1) & (Q[:, 1] > y0) & (Q[:, 1] < y1) & (h > h_min) & (h < h_max)]
        P.append(Q)
    P = np.vstack(P)
    if len(P) < 200:
        return None
    nx = int(np.ceil((x1 - x0) / CELL)); ny = int(np.ceil((y1 - y0) / CELL))
    ix = np.clip(((P[:, 0] - x0) / CELL).astype(int), 0, nx - 1); iy = np.clip(((P[:, 1] - y0) / CELL).astype(int), 0, ny - 1)
    Hm = np.full((nx, ny), -np.inf); np.maximum.at(Hm, (ix, iy), P[:, 2])
    occ = np.isfinite(Hm)
    # dominant raised plane: the 2 mm height bin covering most cells (loops / the hand cover few cells)
    hz = Hm[occ]
    b = np.floor((hz - tz) / 0.002).astype(int)
    cnt = np.bincount(b - b.min())
    k = int(np.argmax(np.convolve(cnt, np.ones(3), mode="same")))
    z_mode = tz + (k + b.min() + 0.5) * 0.002
    top = float(np.median(hz[np.abs(hz - z_mode) < band]))
    # the top patch: the lid plane and whatever stands on it (bow, loops), below the hand
    plane = occ & (Hm > top - band) & (Hm < top + 0.07)
    plane = ndimage.binary_closing(plane, iterations=2)
    lab, n = ndimage.label(plane)
    if n == 0:
        return None
    sizes = ndimage.sum(plane, lab, range(1, n + 1)); keep = lab == (1 + int(np.argmax(sizes)))
    # cells under the raised ribbon (bow, loops) belong to the top as well: fill the holes of the patch
    keep = ndimage.binary_fill_holes(keep)
    gx, gy = np.nonzero(keep)
    xy = np.stack([x0 + (gx + 0.5) * CELL, y0 + (gy + 0.5) * CELL], 1)
    cen, a, ex, ey = min_area_rect(xy)
    ex += CELL; ey += CELL                      # cell centres -> edges
    base = np.asarray(cell.get("base", (0.0, 0.0)), float)
    to_base = base - cen; to_base /= max(np.linalg.norm(to_base), 1e-9)
    # four labellings of the rectangle. x runs along the longer side (L >= W) unless the two sides are too close to tell
    # apart; of the two labellings left, +y = the one closer to the base direction. (Choosing +y toward the base among
    # all four swapped L and W once the box turned more than ~45 deg from facing the base: +37.5 / -52.5 deg here.)
    distinct = abs(ex - ey) > max(LW_MIN_DIFF, LW_MIN_FRAC * max(ex, ey))
    best = None
    for q in range(4):
        yaw = a + q * np.pi / 2
        Lq, Wq = (ex, ey) if q % 2 == 0 else (ey, ex)
        if distinct and Lq < Wq:
            continue
        ydir = np.array([-np.sin(yaw), np.cos(yaw)])
        score = ydir @ to_base
        if best is None or score > best[0]:
            best = (score, yaw, Lq, Wq)
    _, yaw, L, W = best
    yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
    return dict(cx=float(cen[0]), cy=float(cen[1]), yaw=yaw, L=L, W=W, top=top, n=int(keep.sum()))


def to_box(P, box):
    """Base-frame points -> box frame (origin at the box centre on the base-frame z scale, x along L, y toward the base)."""
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    Q = P.copy(); dx = P[:, 0] - box["cx"]; dy = P[:, 1] - box["cy"]
    Q[:, 0] = c * dx + s * dy; Q[:, 1] = -s * dx + c * dy
    return Q


# ------------------------------------------------------------------ colour model
class ColourModel:
    """Per-view, per-surface colour of the bare scene, calibrated at the first look (see module doc)."""

    def __init__(self, k=4.0, de_min=12.0, de_min_table=14.0):
        self.k, self.de_min, self.de_min_table = k, de_min, de_min_table
        self.models = {}

    @staticmethod
    def _plane(P, w=None, iters=4):
        """Robust plane z = a x + b y + c (trimmed least squares); returns (coef, sigma) or None."""
        if len(P) < 50:
            return None
        keep = np.ones(len(P), bool)
        for _ in range(iters):
            A = np.c_[P[keep, 0], P[keep, 1], np.ones(keep.sum())]
            coef = np.linalg.lstsq(A, P[keep, 2], rcond=None)[0]
            r = P[:, 2] - np.c_[P[:, 0], P[:, 1], np.ones(len(P))] @ coef
            sig = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
            keep = np.abs(r) < max(3 * sig, 0.0008)
            if keep.sum() < 30:
                return None
        return coef, float(sig)

    @classmethod
    def surfaces(cls, Pb, box, tz, edge=None):
        """Surface label per point (box frame): 1 lid top, 2..5 walls (-y, +y, -x, +x), 6 table near the box, 7 above the
        lid / table where no surface is (raised), 0 elsewhere (out of the box region, the hand, depth edges). Heights are
        taken from this view's own table and lid planes (fitted here: a camera's calibration error tilts / shifts what it
        sees by millimetres, more than a flat ribbon is thick) and the bands from their noise."""
        L, W, top = box["L"], box["W"], box["top"]
        x, y, z = Pb[:, 0], Pb[:, 1], Pb[:, 2]
        lab = np.zeros(len(Pb), np.int8)
        ring = (np.abs(x) < L / 2 + 0.15) & (np.abs(y) < W / 2 + 0.15) & ~((np.abs(x) < L / 2 + 0.01) & (np.abs(y) < W / 2 + 0.01))
        inner = (np.abs(x) < L / 2 - 0.008) & (np.abs(y) < W / 2 - 0.008)
        tp = cls._plane(Pb[ring & (np.abs(z - tz) < 0.015)])
        lp = cls._plane(Pb[inner & (np.abs(z - top) < 0.008)])
        XY1 = np.c_[x, y, np.ones(len(Pb))]
        zt = XY1 @ tp[0] if tp else np.full(len(Pb), tz); st = tp[1] if tp else 0.001
        zl = XY1 @ lp[0] if lp else np.full(len(Pb), top); sl = lp[1] if lp else 0.0008
        bt = max(0.003, 3.5 * st); bl = max(0.0025, 3.5 * sl)
        ht = z - zt; hl = z - zl
        inx = np.abs(x) < L / 2 - 0.004; iny = np.abs(y) < W / 2 - 0.004
        foot = (np.abs(x) < L / 2 + 0.002) & (np.abs(y) < W / 2 + 0.002)
        lab[inx & iny & (np.abs(hl) < bl)] = 1
        wall_z = (ht > bt + 0.001) & (hl < -bl - 0.001)
        near = 0.006
        lab[wall_z & (np.abs(y + W / 2) < near) & (np.abs(x) < L / 2)] = 2
        lab[wall_z & (np.abs(y - W / 2) < near) & (np.abs(x) < L / 2)] = 3
        lab[wall_z & (np.abs(x + L / 2) < near) & (np.abs(y) < W / 2)] = 4
        lab[wall_z & (np.abs(x - L / 2) < near) & (np.abs(y) < W / 2)] = 5
        lab[ring & (np.abs(ht) < bt)] = 6
        if edge is not None:                      # colour decisions only: a pixel on a depth jump mixes two surfaces
            lab[edge & (lab != 0)] = 0
        region = (np.abs(x) < L / 2 + 0.15) & (np.abs(y) < W / 2 + 0.15)
        raised_lid = foot & (hl > bl) & (hl < 0.06)
        raised_out = region & ~foot & (ht > bt + 0.001) & (hl < 0.06)
        lab[(lab == 0) & (raised_lid | raised_out)] = 7
        return lab

    @staticmethod
    def _local_ref(lab, v, u, fallback, tile=64, min_n=40):
        key = (v // tile) * 100000 + (u // tile)
        order = np.argsort(key, kind="stable"); ks = key[order]
        brk = np.flatnonzero(np.diff(ks)) + 1
        ref = np.empty_like(lab)
        for g in np.split(order, brk):
            ref[g] = np.median(lab[g], axis=0) if len(g) >= min_n else fallback
        return ref

    @staticmethod
    def depth_edges(dep, v, u, jump=0.008):
        """Pixels next to a depth jump: their colour mixes two surfaces."""
        z = dep.astype(np.float64)
        g = np.zeros(z.shape)
        g[:, 1:] = np.maximum(g[:, 1:], np.abs(np.diff(z, axis=1))); g[:, :-1] = np.maximum(g[:, :-1], np.abs(np.diff(z, axis=1)))
        g[1:, :] = np.maximum(g[1:, :], np.abs(np.diff(z, axis=0))); g[:-1, :] = np.maximum(g[:-1, :], np.abs(np.diff(z, axis=0)))
        return g[v, u] > jump

    def calibrate(self, views, box, tz, hand=None):
        """First look: surface colours per view; then the ribbon's own colours (what the surface test calls ribbon:
        raised ribbon seen against the background, ribbon lying on the lid) and the hand's colour (pixels inside the hand
        zone), used where geometry cannot tell ribbon from hand (ribbon hanging on the fingers)."""
        rib_air, rib_lid, hand_px = [], [], []
        for c, d_, rgb, dep in views:
            Pb, v, u = deproject_all(c, d_, dep)
            Pb = to_box(Pb, box)
            s = self.surfaces(Pb, box, tz, edge=self.depth_edges(dep, v, u))
            lab = rgb2lab(rgb[v, u])
            mods = {}
            for k in range(1, 7):
                mods[k] = lab_mode(lab[s == k])
            self.models[c.id] = mods
            rib_air.append(lab[s == 7])
            m1 = mods.get(1)
            if m1 is not None:
                on = (s == 1) & (np.linalg.norm(lab - m1["c"], axis=1) > max(self.k * m1["spread"], self.de_min))
                rib_lid.append(lab[on])
            if hand is not None:
                hz = self._hand_zone(Pb, box, hand)
                hand_px.append(lab[hz])
        self.rib_modes = [m for m in (lab_mode(np.vstack(rib_air)) if rib_air else None,
                                      lab_mode(np.vstack(rib_lid)) if rib_lid else None) if m is not None]
        self.hand_mode = lab_mode(np.vstack(hand_px), min_n=200) if hand_px else None
        return self

    @staticmethod
    def _hand_zone(Pb, box, hand):
        """Points of the robot's own hand: within r of the pinch axis, above the fingertips (hand in the base frame)."""
        hp, r_h, z_lo = hand
        hb = to_box(np.array([[hp[0], hp[1], 0.0]]), box)[0]
        return (np.hypot(Pb[:, 0] - hb[0], Pb[:, 1] - hb[1]) < r_h) & (Pb[:, 2] > z_lo)

    def summary(self):
        f = lambda m: None if m is None else [np.round(m["c"], 1).tolist(), round(m["spread"], 2)]
        return dict(surfaces={str(cid): {str(k): f(m) for k, m in mods.items() if m is not None} for cid, mods in self.models.items()},
                    ribbon=[f(m) for m in self.rib_modes], hand=f(self.hand_mode))

    def ribbon_points(self, views, box, tz, raised=True, hand=None):
        """Ribbon points (base frame) of all views: colour-off-surface pixels plus (raised=True) raised pixels.
        hand=(xy, radius, z_low) in the base frame drops the robot's own hand."""
        out = []
        for c, d_, rgb, dep in views:
            out.append(self.ribbon_view(c, d_, rgb, dep, box, tz, raised, hand)[0])
        return np.vstack(out) if out else np.zeros((0, 3))

    def ribbon_view(self, c, d_, rgb, dep, box, tz, raised=True, hand=None):
        """Ribbon points (base frame) and image mask of one view. Inside the hand zone (hand=(xy, r, z_low), base
        frame) geometry says nothing (the fingers stand there too): a pixel there is ribbon if its colour is close to the
        ribbon's (calibrated) and closer to it than to the hand's."""
        P, v, u = deproject_all(c, d_, dep)
        Pb = to_box(P, box)
        s = self.surfaces(Pb, box, tz, edge=self.depth_edges(dep, v, u))
        hz = self._hand_zone(Pb, box, hand) if hand is not None else None
        lab = rgb2lab(rgb[v, u])
        mods = self.models.get(c.id, {})
        rib = np.zeros(len(P), bool)
        for k in range(1, 7):
            mdl = mods.get(k)
            sel = s == k
            if mdl is None or not sel.any():
                continue
            if k == 6:
                # the table is large and textured: compare with the local table colour of this frame (median per
                # 64-px tile; a ribbon lying on the table covers a minority of a tile), the calibrated mode where a
                # tile has too few table pixels
                ref = self._local_ref(lab[sel], v[sel], u[sel], mdl["c"])
                thr = max(self.k * mdl["spread"], self.de_min_table)
                rib[sel] = np.linalg.norm(lab[sel] - ref, axis=1) > thr
                continue
            thr = max(self.k * mdl["spread"], self.de_min)
            rib[sel] = np.linalg.norm(lab[sel] - mdl["c"], axis=1) > thr
        if raised:
            rib |= s == 7
        if hz is not None and hz.any():
            rib[hz] = False
            if getattr(self, "rib_modes", None):
                L_ = lab[hz]
                d_r = np.min([np.linalg.norm(L_ - m["c"], axis=1) for m in self.rib_modes], axis=0)
                thr = max(self.k * max(m["spread"] for m in self.rib_modes), 15.0)
                ok = d_r < thr
                if self.hand_mode is not None:
                    ok &= d_r < np.linalg.norm(L_ - self.hand_mode["c"], axis=1)
                rib[np.flatnonzero(hz)[ok]] = True
        mask = np.zeros(dep.shape, bool); mask[v[rib], u[rib]] = True
        return P[rib], mask
