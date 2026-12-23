"""Layered (intersection-free) bow: the ribbon passes through the knot in four stacked layers, so flex self-collision
(IPC) can be on from t=0 and the ribbon can never pass through itself (no locked wraps round a fingertip).

Side view at the knot (x along the band, z up; layer step D >= 2*radius + clearance):
    3D  ---- tail A (left) ===== K1 ===== loop A upper branch (right, rises) ----
    2D  ---- loop B upper branch (left, flat) == K4 == tail B (right, threads through loop A) ----
     D  ---- loop B lower branch (left, flat) <|          |> loop A lower branch (right, flat) ----
     0  ==== band (end) ========================)K3    K2(========================= band (start)
The band ends fold back into the loops' lower branches (hairpins K3, K2 at x = -c, +c), leaving a 2c gap in the band
under the knot. Tail A lies on top of loop B's (pinched-flat) root; tail B runs between loop A's branches. Both tails
narrow (gathered, as tails leaving a real knot are) so they can turn toward the robot (+y) within ~2 cm, then widen.
Chain order and knot sections are those of the reduced knot: tailA | K1 | loopA | K2 | band | K3 | loopB | K4 | tailB.
"""
import numpy as np
from scipy.interpolate import CubicSpline


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _spline(pts, t0, t1, n=400):
    """C2 curve through pts (x,z) with clamped end tangents, parametrised by chord length."""
    P = np.asarray(pts, float)
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t0 = np.asarray(t0, float); t0 /= np.linalg.norm(t0); t1 = np.asarray(t1, float); t1 /= np.linalg.norm(t1)
    cx = CubicSpline(u, P[:, 0], bc_type=((1, t0[0]), (1, t1[0])))
    cz = CubicSpline(u, P[:, 1], bc_type=((1, t0[1]), (1, t1[1])))
    q = np.linspace(0, u[-1], n)
    return np.stack([cx(q), cz(q)], axis=1)


def _tail(E, s0, hf, h, rw, g, Rc, m, tail_len_left, curl=None, z_land=None, Lw=0.012, Ln=0.010, ds=0.0003, keep_front=1.0):
    """Tail outward from the core edge E (heading s0 = +-x, height h): centre points, width scale and (outward) width
    directions per point. Narrow toward +y over Ln (section lines kept parallel: no fold-over of the fixed edge), turn
    (radius Rc) toward heading hf, straight until the full-width back edge clears the band/loop footprint
    y > by + rw/2 + m, widen over Lw keeping the back edge fixed (optionally landing on z_land), then straight (or a
    curl up) for the rest. Returns (pts (N,3), ws (N,), wd (N,3), extent over the footprint along x)."""
    by = E[1]
    up = np.array([0, 0, 1.0])
    pts, ws, wd = [], [], []
    s0 = np.array([s0[0], s0[1], 0.0]); hf = np.array([hf[0], hf[1], 0.0]); hf /= np.linalg.norm(hf)
    w0 = np.cross(up, s0)                                  # outward width direction (+-y)
    front = np.array([0, 1.0, 0])
    shift = keep_front * (1 - g) * rw / 2       # 1: front edge kept straight; 0: symmetric narrowing
    for t in np.arange(0, Ln, ds):
        a = _smooth(t / Ln)
        pts.append(E + t * s0 + a * shift * front); ws.append(1 - a * (1 - g)); wd.append(w0)
    P1 = E + Ln * s0 + shift * front
    cen = P1 + Rc * front
    a0 = np.arctan2(P1[1] - cen[1], P1[0] - cen[0])
    ang0 = np.arctan2(s0[1], s0[0]); ang1 = np.arctan2(hf[1], hf[0])
    dth = (ang1 - ang0 + np.pi) % (2 * np.pi) - np.pi
    nst = max(4, int(abs(dth) * Rc / ds))
    for i in range(0, nst + 1):
        a = a0 + dth * i / nst
        tng = np.array([-np.sin(a), np.cos(a), 0]) * np.sign(dth)
        pts.append(cen + Rc * np.array([np.cos(a), np.sin(a), 0])); ws.append(g); wd.append(np.cross(up, tng))
    P2 = pts[-1].copy()
    wf = np.cross(up, hf)                                  # outward width direction of the final heading
    nf = wf if wf[1] > 0 else -wf                          # its front (+y) side
    yb2 = P2[1] - nf[1] * g * rw / 2
    Ls = max(0.0, (by + rw / 2 + m - yb2) / max(hf[1], 1e-6))
    for t in np.arange(ds, Ls, ds):
        pts.append(P2 + t * hf); ws.append(g); wd.append(wf)
    P3 = P2 + Ls * hf
    pts.append(P3); ws.append(g); wd.append(wf)
    for t in np.arange(ds, Lw + 1e-12, ds):
        a = _smooth(t / Lw); w_ = g + a * (1 - g)
        q = P3 + t * hf + nf * (w_ - g) * rw / 2
        if z_land is not None:
            q[2] = h + (z_land - h) * a
        pts.append(q); ws.append(w_); wd.append(wf)
    pts = np.array(pts); ws = np.array(ws); wd = np.array(wd)
    used = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    rem = tail_len_left - used
    assert rem > 0.005, f"tail too short for the layered knot (needs {used*1e3:.1f} mm + rest)"
    P4 = pts[-1]
    if curl is None:
        extra = [P4 + rem * hf]
    else:
        R_, a1, flat = curl
        p0 = P4 + flat * hf; c = p0 + R_ * up
        phis = np.linspace(-np.pi / 2, -np.pi / 2 + a1, 24)
        arc = [c + R_ * (np.cos(f) * hf + np.sin(f) * up) for f in phis]
        tan = -np.sin(phis[-1]) * hf + np.cos(phis[-1]) * up
        rest = rem - flat - R_ * a1
        assert rest > 0.003, f"tail too short for the curl (rest {rest*1e3:.1f} mm)"
        extra = [p0] + arc[1:] + [arc[-1] + rest * tan]
    pts = np.vstack([pts, np.array(extra)]); ws = np.concatenate([ws, np.ones(len(extra))])
    wd = np.vstack([wd, np.tile(wf, (len(extra), 1))])
    ext = [abs(q[0] - E[0]) for i in range(len(pts)) for o in (-1, 1)
           for q in [pts[i] + o * wd[i] * ws[i] * rw / 2] if q[1] < by + rw / 2 + m]
    return pts, ws, wd, (max(ext) if ext else 0.0)


def layout(p, box_cz, offset_rect, resample):
    """Returns C, S, Wd, Ws, ranges, knot for the layered bow (same conventions as sim.scene.ribbon_layout)."""
    cz = box_cz(p)
    lid_top = cz + p.H / 2 + (2 * p.lid_radius if p.flex_lid else p.lid_t)
    ro = p.r_radius + 0.0004
    zt = lid_top + ro
    D = p.knot_dz; c = p.knot_core; g = p.knot_tail_gather; m = p.knot_margin
    rw = p.rw
    bx, by = p.bx + p.knot_dx, p.by + p.knot_dy        # knot centre; the band ring still wraps the box (p.bx)
    z1, z2, z3 = zt + D, zt + 2 * D, zt + 3 * D
    ang = np.radians(p.tail_ang_deg)
    Rc = g * rw / 2 + p.knot_tail_inner_R
    # ---- tails (outward from the knot centre K4 / K1; they start narrowing right away) -> footprint extents
    tB, wB, dB_, extB = _tail(np.array([bx, by, z2]), (1, 0), (np.sin(ang), np.cos(ang)), z2, rw, g, Rc, m, p.tail_len,
                              curl=(p.tail_up_R, np.radians(p.tail_up_deg), p.knot_tailB_flat) if p.tailB_up else None,
                              z_land=zt, Ln=p.knot_tail_Ln, Lw=p.knot_tail_Lw, keep_front=p.knot_tail_keep_front)
    tA, wA, dA_, extA = _tail(np.array([bx, by, z3]), (-1, 0), (-np.sin(ang), np.cos(ang)), z3, rw, g, Rc, m, p.tail_len,
                              z_land=zt, Ln=p.knot_tail_Ln, Lw=p.knot_tail_Lw, keep_front=p.knot_tail_keep_front)
    xfA = max(extB + 0.003, c + 0.005)    # loop A's lower branch runs under tail B (layer z1) out to x = bx + xfA
    xfB = max(extA + 0.003, c + 0.005)    # loop B's branches run under tail A (z1, z2) out to x = bx - xfB
    s_ = p.knot_rise                      # ... rising at this slope from the core edge (vertical shear, below)
    lift = lambda xf: s_ * (xf - c)
    def loop_pts(xf, upper_first, z_up):
        """Free part of a loop (beyond its root) as (u, w) control points, u = distance from the knot along the band."""
        Xt = max(2 * p.loop_A, xf + 0.032); L = Xt - xf
        H = max(0.012, p.loop_c1 + 0.003 - lift(xf))
        up = [(xf + 0.45 * L, 0.95 * H), (xf + 0.80 * L, H), (Xt, 0.78 * H)]
        lo = [(xf + 0.93 * L, 0.50 * H), (xf + 0.65 * L, 0.22 * H), (xf + 0.25 * L, D + 0.04 * H), (xf, D)]
        if upper_first:                   # loop A: upper branch starts at the core edge, lower branch ends at the root
            return [(c, z_up), (xf + 0.10 * L, z_up + 0.40 * H)] + up + lo
        return lo[::-1] + up[::-1] + [(xf + 0.12 * L, z_up + 0.35 * H), (xf, z_up)]
    upA = _spline(loop_pts(xfA, True, 3 * D), (1, 0.25), (-1, 0))
    loopA = [np.array([bx, by, z3])] + [np.array([bx + u, by, zt + w]) for u, w in upA] + [np.array([bx + c, by, z1])]
    phis = np.linspace(0, np.pi / 2, 7)[1:]
    loopA += [np.array([bx + c - D / 2 * np.sin(f), by, zt + D / 2 + D / 2 * np.cos(f)]) for f in phis]   # to apex K2
    # ---- band: apex K2 -> (bx+c, zt) -> ring round the box -> (bx-c, zt) -> apex K3
    rect = offset_rect(p.bx - p.L / 2, p.bx + p.L / 2, cz - p.H / 2, lid_top, ro, p.r_ds)
    ring = [np.array([x_, by, z_]) for x_, z_ in rect[1:-1]]
    band = [np.array([bx + c - D / 2 * np.sin(f), by, zt + D / 2 - D / 2 * np.cos(f)]) for f in np.linspace(np.pi / 2, 0, 7)]
    band += [np.array([bx + c + 0.001, by, zt])] + ring + [np.array([bx - c - 0.001, by, zt])]
    band += [np.array([bx - c + D / 2 * np.sin(f), by, zt + D / 2 - D / 2 * np.cos(f)]) for f in np.linspace(0, np.pi / 2, 7)]
    # ---- loop B (left): apex K3 -> lower branch (z1) -> tip -> upper branch (z2) -> K4 (centre, z2)
    loB = [np.array([bx - c + D / 2 * np.sin(f), by, zt + D / 2 - D / 2 * np.cos(f)]) for f in np.linspace(np.pi / 2, np.pi, 7)]
    cvB = _spline(loop_pts(xfB, False, 2 * D), (1, 0), (-1, 0))
    loopB = loB + [np.array([bx - c - 0.0005, by, z1])] + [np.array([bx - u, by, zt + w]) for u, w in cvB] + \
        [np.array([bx - c, by, z2]), np.array([bx, by, z2])]
    # ---- tails: B from K4 (centre, z2) outward; A reversed so it runs tip -> K1
    yv = np.array([0, 1.0, 0])
    tailB = tB; wsB = wB; wdB = dB_
    # tail A runs tip -> K1: reversed traversal flips the width direction (so it is +y at K1, like loop A)
    tailA = tA[::-1]; wsA = wA[::-1]; wdA = -dA_[::-1]
    parts = [("tailA", tailA, wsA, wdA), ("loopA", np.array(loopA), None, None), ("band", np.array(band), None, None),
             ("loopB", np.array(loopB), None, None), ("tailB", tailB, wsB, wdB)]
    C, Wd, Ws, ranges = [], [], [], {}
    for name, poly, wsp, wdp in parts:
        keep = np.concatenate([[True], np.linalg.norm(np.diff(poly, axis=0), axis=1) > 1e-9])
        poly = poly[keep]
        rs, dsi = resample(poly, p.r_ds)
        seg = np.linalg.norm(np.diff(poly, axis=0), axis=1); sp = np.concatenate([[0], np.cumsum(seg)])
        sq = np.linspace(0, sp[-1], len(rs))
        wr = np.interp(sq, sp, wsp[keep]) if wsp is not None else np.ones(len(rs))
        if wdp is not None:
            wdk = wdp[keep]
            dr = np.stack([np.interp(sq, sp, wdk[:, i]) for i in range(3)], axis=1)
            dr /= np.linalg.norm(dr, axis=1, keepdims=True)
        else:
            dr = np.tile(yv, (len(rs), 1))
        i0 = 0 if not C else 1
        start = 0 if not C else len(C) - 1
        for i in range(i0, len(rs)):
            C.append(rs[i]); Ws.append(wr[i]); Wd.append(dr[i])
        ranges[name] = (start, len(C) - 1)
    C = np.array(C); Ws = np.array(Ws); Wd = np.array(Wd)
    for k in (ranges["tailA"][1], ranges["tailB"][0]):
        Wd[k] = yv                                         # shared knot sections keep the loops' width direction
    # rise: every layer above the band (loops, tails) is sheared up by s*(|x - bx| - c), saturating at the loop roots
    # (smoothed). Same (x, y) -> same lift, so the stacked layers keep their vertical spacing. Tail A fades back down
    # in front of the band: both tails land on the lid (a long unsupported tail sags); tail B then curls up.
    if s_ > 0:
        offs = np.linspace(-0.5, 0.5, p.r_nw) * rw
        sp = lambda v, e=0.002: e * np.logaddexp(0, v / e)
        ylim = by + rw / 2 + m
        bandset = set(range(ranges["band"][0] + 1, ranges["band"][1]))
        for k in range(len(C)):
            if k in bandset:
                continue
            V = C[k] + offs[:, None] * Ws[k] * Wd[k]
            u = np.abs(V[:, 0] - bx)
            xf = xfA if C[k][0] >= bx else xfB
            dz = s_ * (sp(u - c) - sp(u - xf))
            if ranges["tailA"][0] <= k < ranges["tailA"][1] or ranges["tailB"][0] < k <= ranges["tailB"][1]:
                dz = dz * (1 - _smooth((V[:, 1] - ylim) / 0.010))   # tails land on the lid in front of the band
            V[:, 2] += dz
            C[k] = V.mean(axis=0); wv = V[-1] - V[0]
            Ws[k] = np.linalg.norm(wv) / rw; Wd[k] = wv / np.linalg.norm(wv)
    S = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    knot = [ranges["loopA"][0], ranges["band"][0], ranges["loopB"][0], ranges["tailB"][0]]
    # hairpin apexes K2, K3: mirror the quad diagonals of the segment after the fold, so the two triangles that meet
    # the apex line from either side share apex vertices (crossing diagonals across a sharp fold come within ~0.9 mm)
    flips = [ranges["band"][0], ranges["loopB"][0]]
    info = dict(xfA=xfA, xfB=xfB, Rc=Rc, zt=zt, flips=flips, rise=s_)
    return C, S, Wd, Ws, ranges, knot, info
