"""Ribbon penetration check (numeric, no video needed).

Is the ribbon's mid-surface inside a solid: box walls/bottom/contents/dust flaps, lid panels, tabletop, gripper pads?
Overlap of the collision radius is NOT penetration: the ribbon collides with an inflated radius (0.6 mm) while real
organza is ~0.1 mm thick. So the test uses the true mid-surface: vertex centres and edge segments (an edge can thread
a 1.5 mm lid panel with both ends outside), against each box geom shrunk by `tol`.
"""
import numpy as np
import mujoco

BOX = int(mujoco.mjtGeom.mjGEOM_BOX)


class PenCheck:
    def __init__(self, m, flex_name="rib", tol=2e-4, cavity=None, lid_closed=None, pad_names=None):
        """cavity: (centre, half_sizes) of the closed box's empty interior, checked while lid_closed(d) is True:
        a ribbon vertex there must have passed through a wall or between lid panels."""
        self.m, self.tol = m, tol
        self.cavity, self.lid_closed = cavity, lid_closed
        f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, flex_name)
        self.va, self.vn = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
        ea, en = int(m.flex_edgeadr[f]), int(m.flex_edgenum[f])
        self.E = m.flex_edge[ea:ea + en].astype(int).copy()
        assert self.E.max() < self.vn, "flex_edge expected to hold flex-local vertex ids"
        names = [m.geom(g).name for g in range(m.ngeom)]
        self.names = names

        def cat(n):
            if pad_names is not None and n in pad_names:
                return "gripper"
            if n == "tabletop_collision":
                return "table"
            if n.startswith("gb_lid"):
                return "lid"
            if n.startswith("gb_"):
                return "box"
            return None
        self.geoms = [g for g in range(m.ngeom) if int(m.geom_type[g]) == BOX and cat(names[g])]
        self.cat = {g: cat(names[g]) for g in self.geoms}
        self.stats = {c: dict(max_mm=0.0, viol_checks=0, first=None, worst=None) for c in sorted(set(self.cat.values()) | {"box"})}
        self.n_checks = 0

    def check(self, d):
        """Returns {category: (max_depth_mm, n_vertices, n_edges, worst_geom)} for this state and accumulates stats."""
        X = d.flexvert_xpos[self.va:self.va + self.vn]
        A, B = X[self.E[:, 0]], X[self.E[:, 1]]
        res = {}
        for g in self.geoms:
            c = d.geom_xpos[g]; Rm = d.geom_xmat[g].reshape(3, 3); s = self.m.geom_size[g]; h = s - self.tol
            if (h <= 0).any():
                continue
            # vertices
            P = (X - c) @ Rm
            inv = np.all(np.abs(P) < h, axis=1)
            dv = np.min(s - np.abs(P[inv]), axis=1) if inv.any() else np.zeros(0)
            # edges (slab test against the shrunk box)
            pa = (A - c) @ Rm; pb = (B - c) @ Rm; dr = pb - pa
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-h - pa) / dr; t2 = (h - pa) / dr
            par = dr == 0
            inside_ax = np.abs(pa) < h
            lo = np.where(par, np.where(inside_ax, -np.inf, np.inf), np.minimum(t1, t2))
            hi = np.where(par, np.where(inside_ax, np.inf, -np.inf), np.maximum(t1, t2))
            tmin = np.maximum(lo.max(axis=1), 0.0); tmax = np.minimum(hi.min(axis=1), 1.0)
            ine = tmin < tmax
            # an edge with both ends outside on OPPOSITE faces threads through the solid (true penetration); one with
            # both ends outside on ADJACENT faces is a chord across a corner (mesh discretization of a wrap)
            both_out = ~np.all(np.abs(pa) < h, axis=1) & ~np.all(np.abs(pb) < h, axis=1)
            opp_ax = ((pa >= h) & (pb <= -h)) | ((pa <= -h) & (pb >= h))
            inn = (np.abs(pa) < h) & (np.abs(pb) < h)          # per axis: both ends within the slab
            # threading through face pair k: ends on opposite sides along k, and both ends face the solid on the
            # other two axes (an end that is also outside sideways is a wrap around an edge/corner, not a threading)
            opp = np.zeros(len(pa), bool)
            for k_ in range(3):
                o_ = [j for j in range(3) if j != k_]
                opp |= opp_ax[:, k_] & inn[:, o_[0]] & inn[:, o_[1]]
            thr = ine & both_out & opp
            cor = ine & both_out & ~opp
            if thr.any():
                tm = 0.5 * (tmin[thr] + tmax[thr]); q = pa[thr] + dr[thr] * tm[:, None]
                de = np.min(s - np.abs(q), axis=1)
            else:
                de = np.zeros(0)
            if cor.any():
                tm = 0.5 * (tmin[cor] + tmax[cor]); q = pa[cor] + dr[cor] * tm[:, None]
                dc = float(np.min(s - np.abs(q), axis=1).max()) * 1e3
            else:
                dc = 0.0
            if inv.any() or thr.any() or cor.any():
                k = self.cat[g]
                dmax = float(max(dv.max() if dv.size else 0.0, de.max() if de.size else 0.0)) * 1e3
                r0 = res.setdefault(k, dict(depth_mm=0.0, n_vert=0, n_thread=0, n_corner=0, corner_mm=0.0, geom=None))
                if dmax > r0["depth_mm"]:
                    r0["depth_mm"] = round(dmax, 3); r0["geom"] = self.names[g]
                r0["n_vert"] += int(inv.sum()); r0["n_thread"] += int(thr.sum()); r0["n_corner"] += int(cor.sum())
                r0["corner_mm"] = round(max(r0["corner_mm"], dc), 3)
        if self.cavity is not None and (self.lid_closed is None or self.lid_closed(d)):
            cc, hh = self.cavity
            inc = np.all(np.abs(X - cc) < np.asarray(hh) - self.tol, axis=1)
            if inc.any():
                r0 = res.setdefault("box", dict(depth_mm=0.0, n_vert=0, n_thread=0, n_corner=0, corner_mm=0.0, geom=None))
                r0["n_cavity"] = int(inc.sum())
                dcav = float(np.min(np.asarray(hh) - np.abs(X[inc] - cc), axis=1).max()) * 1e3
                if dcav > r0["depth_mm"]:
                    r0["depth_mm"] = round(dcav, 3); r0["geom"] = "cavity"
                r0["n_vert"] += int(inc.sum())
        self.n_checks += 1
        for k, r0 in res.items():
            st = self.stats[k]
            st["corner_max_mm"] = max(st.get("corner_max_mm", 0.0), r0["corner_mm"])
            if r0["n_vert"] or r0["n_thread"]:          # a violation: mid-surface inside or through a solid
                st["viol_checks"] += 1
                if st["first"] is None:
                    st["first"] = (round(float(d.time), 2), r0["geom"], r0["depth_mm"])
                if r0["depth_mm"] > st["max_mm"]:
                    st["max_mm"] = r0["depth_mm"]; st["worst"] = (round(float(d.time), 2), r0["geom"])
        return res

    @staticmethod
    def violated(res, cats=("box", "lid", "table")):
        return {k: v for k, v in res.items() if k in cats and (v["n_vert"] or v["n_thread"])}

    def summary(self):
        return {k: dict(v, of_checks=self.n_checks) for k, v in self.stats.items()}


def for_giftbox(m, d, p, box_cz, tol=2e-4):
    """PenCheck with the closed-box cavity test; the lid counts as closed while every rigid lid panel is within
    3 mm / 5 deg of its initial pose (flex lid: cavity test always on until the caller says otherwise)."""
    cav = (np.array([p.bx, p.by, box_cz + p.t / 2]), np.array([p.L / 2 - p.t, p.W / 2 - p.t, p.H / 2 - p.t / 2]))
    lids = [g for g in range(m.ngeom) if m.geom(g).name.startswith("gb_lid")]
    z0 = {g: float(d.geom_xpos[g][2]) for g in lids}
    lf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "lid")
    if lf >= 0:                      # flex lid: closed while every lid vertex is within 3 mm of its initial height
        la, ln = int(m.flex_vertadr[lf]), int(m.flex_vertnum[lf])
        lz0 = d.flexvert_xpos[la:la + ln, 2].copy()
        def closed(d_):
            return bool(np.all(np.abs(d_.flexvert_xpos[la:la + ln, 2] - lz0) < 0.003))
    else:
        def closed(d_):
            return all(abs(d_.geom_xpos[g][2] - z0[g]) < 0.003 and d_.geom_xmat[g][8] > np.cos(np.radians(5)) for g in lids)
    import giftbox.robots.spec as robots
    pads = set(robots.get(getattr(p, "robot", None) or robots.DEFAULT_ROBOT).pad_names)
    return PenCheck(m, tol=tol, cavity=cav, lid_closed=closed if (lids or lf >= 0) else None, pad_names=pads)
