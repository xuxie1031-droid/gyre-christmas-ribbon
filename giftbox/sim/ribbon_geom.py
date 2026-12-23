"""Ribbon mesh self-geometry: non-adjacent triangle pair distances and true self-intersections (mid-surface).

Used (a) to check an authored ribbon is intersection-free with clearance >= 2*radius (+margin) so IPC self-collision
can start, and (b) to test whether a simulated state has the ribbon passing through itself (e.g. a wrap round a finger
that only exists because self-collision was off)."""
import numpy as np
from scipy.spatial import cKDTree


def tri_list(nsec, nw, flips=()):
    """Quad (k,j)-(k+1,j)-(k+1,j+1)-(k,j+1) split along a-c, or along b-d for segments k in flips."""
    T = []
    fl = set(flips)
    for k in range(nsec - 1):
        for j in range(nw - 1):
            a, b, c, d = k * nw + j, (k + 1) * nw + j, (k + 1) * nw + j + 1, k * nw + j + 1
            T += [(a, b, d), (b, c, d)] if k in fl else [(a, b, c), (a, c, d)]
    return np.array(T, int)


def _pt_tri(P, A, B, C):
    """Closest distance point->triangle, vectorized (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab = B - A; ac = C - A; ap = P - A
    d1 = np.einsum("ij,ij->i", ab, ap); d2 = np.einsum("ij,ij->i", ac, ap)
    bp = P - B; d3 = np.einsum("ij,ij->i", ab, bp); d4 = np.einsum("ij,ij->i", ac, bp)
    cp = P - C; d5 = np.einsum("ij,ij->i", ab, cp); d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v = vb / den; w = vc / den
        Q = A + ab * v[:, None] + ac * w[:, None]
        # edge regions
        vab = d1 / (d1 - d3); Qab = A + ab * vab[:, None]
        wac = d2 / (d2 - d6); Qac = A + ac * wac[:, None]
        wbc = (d4 - d3) / ((d4 - d3) + (d5 - d6)); Qbc = B + (C - B) * wbc[:, None]
    m = (d1 <= 0) & (d2 <= 0); Q[m] = A[m]
    m2 = (d3 >= 0) & (d4 <= d3); Q[m2] = B[m2]
    m3 = (d6 >= 0) & (d5 <= d6); Q[m3] = C[m3]
    m4 = (vc <= 0) & (d1 >= 0) & (d3 <= 0) & ~(m | m2 | m3); Q[m4] = Qab[m4]
    m5 = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~(m | m2 | m3 | m4); Q[m5] = Qac[m5]
    m6 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~(m | m2 | m3 | m4 | m5); Q[m6] = Qbc[m6]
    return np.linalg.norm(P - Q, axis=1)


def _seg_seg(P0, P1, Q0, Q1):
    d1 = P1 - P0; d2 = Q1 - Q0; r = P0 - Q0
    a = np.einsum("ij,ij->i", d1, d1); e = np.einsum("ij,ij->i", d2, d2); f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r); b = np.einsum("ij,ij->i", d1, d2)
    den = a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(den > 1e-18, np.clip((b * f - c * e) / den, 0, 1), 0.0)
        t = (b * s + f) / e
    t = np.clip(t, 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.clip((b * t - c) / a, 0, 1)
    return np.linalg.norm(P0 + d1 * s[:, None] - (Q0 + d2 * t[:, None]), axis=1)


def _seg_tri_hit(P0, P1, A, B, C, eps=1e-12):
    """Segment P0P1 crosses triangle ABC (Moller-Trumbore, segment parameter in (0,1))."""
    D = P1 - P0; e1 = B - A; e2 = C - A
    h = np.cross(D, e2); a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > eps
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 1.0 / a; s = P0 - A; u = f * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1); v = f * np.einsum("ij,ij->i", D, q); t = f * np.einsum("ij,ij->i", e2, q)
    return ok & (u > 0) & (v > 0) & (u + v < 1) & (t > 0) & (t < 1)


def pairs(X, T, reach):
    """Non-adjacent (no shared vertex) triangle pairs whose centroids are within `reach`."""
    cen = X[T].mean(axis=1)
    tr = cKDTree(cen)
    P = np.array(sorted(tr.query_pairs(reach)), int).reshape(-1, 2)
    if not len(P):
        return P
    share = np.zeros(len(P), bool)
    for i in range(3):
        for j in range(3):
            share |= T[P[:, 0], i] == T[P[:, 1], j]
    return P[~share]


def analyse(X, T, reach=0.012, want_pairs=False):
    """min distance between non-adjacent triangles, and count of true intersections (edge of one through the other)."""
    P = pairs(X, T, reach)
    if not len(P):
        return dict(n_pairs=0, min_dist=np.inf, n_cross=0)
    t1, t2 = T[P[:, 0]], T[P[:, 1]]
    dmin = np.full(len(P), np.inf); cross = np.zeros(len(P), bool)
    for (ta, tb) in ((t1, t2), (t2, t1)):
        A, B, C = X[tb[:, 0]], X[tb[:, 1]], X[tb[:, 2]]
        for i in range(3):
            dmin = np.minimum(dmin, _pt_tri(X[ta[:, i]], A, B, C))
            cross |= _seg_tri_hit(X[ta[:, i]], X[ta[:, (i + 1) % 3]], A, B, C)
    for i in range(3):
        for j in range(3):
            dmin = np.minimum(dmin, _seg_seg(X[t1[:, i]], X[t1[:, (i + 1) % 3]], X[t2[:, j]], X[t2[:, (j + 1) % 3]]))
    dmin[cross] = 0.0
    out = dict(n_pairs=int(len(P)), min_dist=float(dmin.min()), n_cross=int(cross.sum()))
    if want_pairs:
        out["P"] = P; out["d"] = dmin; out["cross"] = cross
    return out
