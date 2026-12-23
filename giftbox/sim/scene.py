"""[MuJoCo 4.1 variant: continuous flex lid, IPC contact for flex-flex / flex-static]
Full gift box: fixed box + hinged paperboard lid (rigid panels with bending springs; crease on the robot side,
lip overhanging the far wall) + flex ribbon wrapped around the box (under the bottom) with a bow.

Ribbon: flexcomp `direct`, authored as a FLAT strip (so the bending rest shape and the edge rest lengths are those of a
straight ribbon); the wrapped shape is set through the vertices' slide-joint qpos.  The bow is a reduced knot: the four
cross-sections of the strip that pass through the knot point are tied by `connect` equalities (anchors re-zeroed after
compile, because body-based connects take their anchors from qpos0 = the flat strip).  `release_knot()` switches them
off; the episode code calls it when the tension a pulled tail puts on the knot exceeds a threshold.
MuJoCo 3.17 has no flex-flex contacts, hence the rigid-panel lid (the ribbon must rest on it).
"""
from __future__ import annotations
import os, re
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

TABLETOP_Z = -0.18784392
TWIN = Path(os.environ.get("TWIN_SCENE", Path(__file__).resolve().with_name("cell")))   # the cell (cell/cell.xml: table, stand, cameras)


@dataclass
class FP:
    # box
    L: float = 0.150; W: float = 0.110; H: float = 0.090; t: float = 0.002
    bx: float = -0.05; by: float = -0.45
    contents_mass: float = 0.4; box_friction: float = 0.35; dust_w: float = 0.025
    # lid (rigid panels)
    lid_n: int = 5; lid_ov: float = 0.008; lid_mass: float = 0.008; lid_t: float = 0.0015
    lid_D: float = 0.03            # paperboard bending stiffness per unit width (N m)
    lid_armature: float = 2e-5
    # ribbon (flex)
    # organza-like: very light, thin and crisp, holds bends (plastic bending), translucent
    rw: float = 0.025; r_ds: float = 0.0035; r_nw: int = 5; r_radius: float = 0.0006   # nw 5: 6 mm across, < pad size
    r_lin_density: float = 0.0012; r_young: float = 2e9; r_thick: float = 1e-4; r_damping: float = 1e-3
    r_yield_bend: float = 0.001; r_rgba: str = "0.98 0.62 0.78 0.55"
    r_elastic2d: str = "both"       # "both" adds membrane (stretch) elasticity E*t: mass-independent, unlike the edge constraints
    solver_tol: float = 0.0         # >0: override <option tolerance> (MuJoCo scales its stop test by the model's mean inertia)
    solver_iter: int = 0            # >0: override <option iterations>
    r_contact_solimp: str = "0.9999 0.99999 0.0005"
    author_in_place: bool = True    # author the flex in the tied shape: rest = tied bow, no residual forces at t=0, no settling
    rest_loop_beta: float = 1.0     # <1: rest shape of the loops keeps only this fraction of their tied curl (the model swapped
                                    # in when the knot lets go: a tied loop is held by the knot, an untied one springs open)
    rest_relax_parts: str = "loopA,loopB"   # parts whose curl rest_loop_beta scales (band = the wrap round the box)
    knot_fan_R: float = 0.02        # tails join the knot through an in-plane fan of this radius (a strip cannot turn in-plane
                                    # over one section; a 55 deg jump left huge residual forces that crushed the knot through the lid)
    knot_tied_offsets: bool = True  # knot connects anchored at the tied-shape offsets (False: old zero-offset behaviour)
    r_contact_priority: int = 1
    r_contact_solref: str = "0.002 1"   # stiffest the 1 ms step allows (timeconst >= 2 dt): a pad pressing the ~1 mg ribbon
                                        # onto the lid squeezed its mid-surface 0.28 mm into the lid at 0.004     # >0: ribbon contact params win over the box/lid geoms' (MuJoCo otherwise averages solimp)   # ribbon constraint contacts; near-hard values stop a taut ribbon cutting corners
    r_friction: float = 0.35; r_edge_solref: float = 0.001; r_edge_solimp: str = "0.9999 0.99999 0.0002"
    # bow
    loop_A: float = 0.032; loop_c1: float = 0.030; loop_c2: float = 0.020
    tail_len: float = 0.07; tail_ang_deg: float = 35.0
    tailB_up: bool = True; tail_up_R: float = 0.03; tail_up_deg: float = 45.0
    # flex lid (MuJoCo 4.x young values: E' = 3/4 (1 - nu) E of the 3.17 numbers)
    flex_lid: bool = False; lid_nx: int = 9; lid_ny: int = 8; lid_young: float = 1.6e9; lid_thick: float = 5e-4
    lid_radius: float = 0.0008
    lid_static: bool = False        # with flex_lid: the closed lid as a static slab of the same shape (phase 1: untie/clear);
                                    # IPC's CCD then covers ribbon-lid contact; the flex lid is swapped in for the flip
    ipc: bool = True
    passive: bool = False           # passive (penalty) flex contact instead of IPC: flex-flex without the IPC solve
    lid_passive: bool = False       # only the lid flex passive: ribbon-lid contact is passive, ribbon-gripper stays a constraint
    band_pin: bool = True           # the box's weight pins the band where it passes under the bottom (box is fixed)
    r_selfcollide: str = "none"     # IPC needs an intersection-free start; the knot stacks 4 layers at one point
    # layered knot (sim/knot.py): four stacked layers, intersection-free, so r_selfcollide can be on from t=0
    knot_layered: bool = False
    knot_dz: float = 0.0018         # layer step (centre to centre) >= 2*r_radius + clearance
    knot_core: float = 0.004        # half length of the knot core (hairpins of the band ends at +-core)
    knot_tail_gather: float = 0.45  # tails narrow to this fraction of the width while they turn toward the robot
    knot_tail_inner_R: float = 0.0045   # inner-edge radius of the (gathered) tail turn
    knot_margin: float = 0.002      # tails clear the band/loop footprint by this much before widening/landing
    knot_tail_Ln: float = 0.010     # tail narrowing length
    knot_tail_Lw: float = 0.012     # tail re-widening length
    knot_tail_keep_front: float = 0.6   # 1: narrow by pulling in the back edge only; 0: symmetric
    knot_tailB_flat: float = 0.006  # tail B lies this long on the lid before it curls up
    knot_rise: float = 0.35         # loops and tails rise from the knot core at this slope (layers sheared together)
    knot_dx: float = 0.0            # bow position relative to the lid centre (the band runs along x through the knot)
    knot_dy: float = 0.0
    # sim
    integrator: str = "discrete"; timestep: float = 0.001
    arena_mb: int = 400
    # robot mounting relative to the table / box (the program works in the robot base frame, so to the program this moves
    # and turns the box and the scene camera instead); 0 = the nominal cell
    base_x: float = 0.0; base_y: float = 0.0; base_yaw_deg: float = 0.0
    box_yaw_deg: float = 0.0    # the box (with its ribbon) turned by this about its centre on a fixed cell: robot, table,
                                # cameras, lights and props stay put relative to each other. Simulated by turning the cell
                                # the other way about the box centre (cell_turn), so the box keeps its axis-aligned build
    robot: str = "ur5e"         # robot config name (robots/configs/<robot>.json); ur5e = the reference UR5e + 2F-85
    props: str = ""             # static table props (scenery): JSON list (or the parsed list) of {"dir": a prepared prop
                                # directory with prop.json, part OBJs and collision.obj; "x", "y": table position (m);
                                # "yaw_deg"}. Visual geoms per part (mean colours), one convex collision geom per prop.
    table_tex: str = ""         # table surface: a directory with table.json ({"albedo": PNG, "tile_m": size of one
                                # repeat}); replaces the cell's plain cloth (what the cameras see; no physics change)


def _f(v):
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def cell_turn(p: FP):
    """FP.box_yaw_deg as a turn of the cell (everything but the box and its ribbon) by -box_yaw_deg about the box
    centre: x_world = R @ x_cell + t in the table plane. Returns (R 2x2, t, angle rad), or None when the box is not
    turned. A turn about the vertical changes no physics; seen from the robot, the box has turned by box_yaw_deg."""
    if not p.box_yaw_deg:
        return None
    th = np.radians(-p.box_yaw_deg); c_, s_ = np.cos(th), np.sin(th)
    R = np.array([[c_, -s_], [s_, c_]]); cb = np.array([p.bx, p.by])
    return R, cb - R @ cb, th


def to_world(p: FP, xy):
    """A table-plane point of the cell (robot, table, cameras, props: the frame FP's base_* and props are given in)
    in the simulator world."""
    ct = cell_turn(p)
    return np.asarray(xy, float)[:2] if ct is None else ct[0] @ np.asarray(xy, float)[:2] + ct[1]


def robot_base(p: FP):
    """The robot base frame in the simulator world: (x, y, yaw rad); the program works in this frame."""
    x, y = to_world(p, [p.base_x, p.base_y]); ct = cell_turn(p)
    return float(x), float(y), float(np.radians(p.base_yaw_deg) + (ct[2] if ct else 0.0))


def _turn_cell(xml, p: FP):
    """Wrap the cell's top-level world elements (lights, cameras, table, robot stand / pedestal, props, the robot's
    frame) in one frame turned by cell_turn(p); the box, the lid, the ribbon and the floor stay as built."""
    import xml.etree.ElementTree as ET
    R, t, th = cell_turn(p)
    root = ET.fromstring(xml); wb = root.find("worldbody")
    cell_bodies = {"table", "robot_stand", "robot_pedestal"}
    move = [e for e in wb if e.tag in ("light", "camera", "frame")
            or (e.tag == "body" and (e.get("name") in cell_bodies or re.fullmatch(r"prop\d+", e.get("name") or "")))]
    fr = ET.Element("frame", pos=f"{t[0]:.9g} {t[1]:.9g} 0", quat=f"{np.cos(th / 2):.12g} 0 0 {np.sin(th / 2):.12g}")
    for e in move:
        wb.remove(e); fr.append(e)
    wb.append(fr)
    return ET.tostring(root, encoding="unicode")


def box_cz(p: FP):
    return TABLETOP_Z + 2 * p.r_radius + 0.0006 + p.H / 2       # the band passes under the bottom


def box_and_lid_xml(p: FP):
    L, W, H, t = p.L, p.W, p.H, p.t
    cz = box_cz(p)
    hc = 0.55 * H
    fr = f'friction="{p.box_friction} 0.005 0.0001"'
    df, td = p.dust_w, 0.0012
    n = p.lid_n; a = (W + p.lid_ov) / n
    k = p.lid_D * L / a
    lines = []
    ind = "    "
    for i in range(n):
        pos = f"0 {W/2:.6g} {H/2:.6g}" if i == 0 else f"0 {-a:.6g} 0"
        lines.append(f'{ind}<body name="gb_lid{i+1}" pos="{pos}">')
        if i == 0:   # free crease to the box (no spring-back)
            lines.append(f'{ind}  <joint name="gb_crease" type="hinge" axis="1 0 0" range="-0.05 3.4" damping="0.0005" armature="{p.lid_armature:.3g}"/>')
        else:
            lines.append(f'{ind}  <joint name="gb_bend{i+1}" type="hinge" axis="1 0 0" range="-0.6 0.6" stiffness="{k:.4g}" damping="0.002" armature="{p.lid_armature:.3g}"/>')
        lines.append(f'{ind}  <geom name="gb_lid{i+1}" type="box" pos="0 {-a/2:.6g} {p.lid_t/2:.6g}" size="{_f([L/2, a/2, p.lid_t/2])}" '
                     f'mass="{p.lid_mass/n:.6g}" material="gb_box" {fr}/>')
        ind += "  "
    lines.append(f'{ind}<site name="gb_lip" pos="0 {-a:.6g} {p.lid_t:.6g}" size="0.003" group="5"/>')
    for i in range(n):
        ind = ind[:-2]
        lines.append(f"{ind}</body>")
    lid = "\n".join(lines)
    xml = f"""
  <body name="gb_base" pos="{_f([p.bx, p.by, cz])}">
    <geom name="gb_bottom" type="box" pos="0 0 {-H/2 + t/2:.6g}" size="{_f([L/2, W/2, t/2])}" mass="0.01" material="gb_box" {fr}/>
    <geom name="gb_wall_xm" type="box" pos="{-L/2 + t/2:.6g} 0 0" size="{_f([t/2, W/2, H/2])}" mass="0.01" material="gb_box" {fr}/>
    <geom name="gb_wall_xp" type="box" pos="{L/2 - t/2:.6g} 0 0" size="{_f([t/2, W/2, H/2])}" mass="0.01" material="gb_box" {fr}/>
    <geom name="gb_wall_back" type="box" pos="0 {-W/2 + t/2:.6g} 0" size="{_f([L/2 - t, t/2, H/2])}" mass="0.01" material="gb_box" {fr}/>
    <geom name="gb_wall_front" type="box" pos="0 {W/2 - t/2:.6g} 0" size="{_f([L/2 - t, t/2, H/2])}" mass="0.01" material="gb_box" {fr}/>
    <geom name="gb_contents" type="box" pos="0 0 {-H/2 + t + hc/2 + 0.0005:.6g}" size="{_f([L/2 - 2*t - 0.003, W/2 - 2*t - 0.003, hc/2])}" mass="{p.contents_mass:.6g}" rgba="0.92 0.92 0.95 1" {fr}/>
    <geom name="gb_dust_xm" type="box" pos="{-L/2 + t + df/2:.6g} 0 {H/2 - td/2:.6g}" size="{_f([df/2, W/2 - t, td/2])}" mass="0.002" material="gb_inner" {fr}/>
    <geom name="gb_dust_xp" type="box" pos="{L/2 - t - df/2:.6g} 0 {H/2 - td/2:.6g}" size="{_f([df/2, W/2 - t, td/2])}" mass="0.002" material="gb_inner" {fr}/>
{'' if p.flex_lid else lid}
{_static_lid(p, fr) if (p.flex_lid and p.lid_static) else ''}
  </body>
"""
    if p.flex_lid and not p.lid_static:
        xml += flex_lid_xml(p, cz)
    return xml, cz


def _static_lid(p: FP, fr: str):
    """The closed flex lid's solid (vertex plane at H/2 + r, radius r, crease at +W/2, lip to -(W/2 + ov)) as one static box."""
    r = p.lid_radius
    return (f'    <geom name="gb_lidS" type="box" pos="0 {-p.lid_ov / 2:.6g} {p.H / 2 + r:.6g}" '
            f'size="{_f([p.L / 2 + r, (p.W + p.lid_ov) / 2 + r, r])}" material="gb_box" {fr}/>')


def flex_lid_xml(p: FP, cz: float):
    """Continuous paperboard lid: crease at +y (robot side), lip overhanging the far wall (-y)."""
    L, W, H, r = p.L, p.W, p.H, p.lid_radius
    xs = np.linspace(-L / 2, L / 2, p.lid_nx); ys = np.linspace(W / 2, -(W / 2 + p.lid_ov), p.lid_ny)
    pts, idx = [], {}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            idx[(i, j)] = len(pts); pts.append((p.bx + x, p.by + y, cz + H / 2 + r))
    els = []
    for i in range(p.lid_nx - 1):
        for j in range(p.lid_ny - 1):
            a_, b_, c_, d_ = idx[(i, j)], idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]
            els += [a_, b_, c_, a_, c_, d_]
    return f"""
  <flexcomp name="lid" type="direct" point="{' '.join(f'{v:.6g}' for q in pts for v in q)}" element="{' '.join(map(str, els))}"
            dim="2" radius="{r:.6g}" mass="{p.lid_mass:.6g}" rgba="0.33 0.18 0.60 1">
    <edge equality="true" solref="0.002 1" solimp="0.999 0.9999 0.0005"/>
    <elasticity young="{p.lid_young:.6g}" poisson="0.3" thickness="{p.lid_thick:.6g}" elastic2d="bend" damping="1e-3"/>
    <contact condim="3" friction="{p.box_friction} 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" selfcollide="none"{' passive="true"' if (p.passive or p.lid_passive) else ''}/>
  </flexcomp>
"""


# ---------------------------------------------------------------- ribbon path (centre line) with width directions
def _offset_rect(x0, x1, z0, z1, ro, ds):
    xm = 0.5 * (x0 + x1)
    corners = [((x1, z1), np.pi / 2, 0.0), ((x1, z0), 0.0, -np.pi / 2), ((x0, z0), -np.pi / 2, -np.pi), ((x0, z1), np.pi, np.pi / 2)]
    out = [np.array([xm, z1 + ro])]
    for (cx, cz_), a0, a1 in corners:
        out.append(np.array([cx + ro * np.cos(a0), cz_ + ro * np.sin(a0)]))
        for a in np.linspace(a0, a1, 7)[1:]:
            out.append(np.array([cx + ro * np.cos(a), cz_ + ro * np.sin(a)]))
    out.append(np.array([xm, z1 + ro]))
    return np.array(out)


def _resample_uniform(poly, ds):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(1, int(round(s[-1] / ds)))
    q = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(q, s, poly[:, k]) for k in range(3)], axis=1), s[-1] / n


def _fan(K, h0, h1, R, L, ds=0.0005):
    """Horizontal path from K: heading h0, circular in-plane turn of radius R to heading h1, then straight; length L."""
    h0 = np.array([h0[0], h0[1], 0.0]); h0 /= np.linalg.norm(h0)
    h1 = np.array([h1[0], h1[1], 0.0]); h1 /= np.linalg.norm(h1)
    ang = float(np.arctan2(h0[0] * h1[1] - h0[1] * h1[0], h0 @ h1))
    sg = 1.0 if ang >= 0 else -1.0
    arc = abs(ang) * R
    assert arc < L, "fan longer than the tail"
    c = K + R * sg * np.array([-h0[1], h0[0], 0.0])
    v = K - c
    n = max(2, int(np.ceil(arc / ds)))
    pts = [K.copy()]
    for i in range(1, n + 1):
        th = sg * abs(ang) * i / n
        ct, st = np.cos(th), np.sin(th)
        pts.append(c + np.array([ct * v[0] - st * v[1], st * v[0] + ct * v[1], v[2]]))
    pts = np.array(pts)
    return pts, arc


def ribbon_layout(p: FP):
    """Cross-section centres C[k], width directions Wd[k], arc-length coordinate S[k], part ranges, knot sections."""
    cz = box_cz(p)
    lid_top = cz + p.H / 2 + (2 * p.lid_radius if p.flex_lid else p.lid_t)
    ro = p.r_radius + 0.0004
    z_top = lid_top + ro
    rect = _offset_rect(p.bx - p.L / 2, p.bx + p.L / 2, cz - p.H / 2, lid_top, ro, p.r_ds)
    band = np.stack([rect[:, 0], np.full(len(rect), p.by), rect[:, 1]], axis=1)
    K = band[0].copy()
    s = np.linspace(0, 2 * np.pi, 80)
    def loop(sign):
        x = sign * p.loop_A * (1 - np.cos(s))
        z = (1 - np.cos(s)) / 2 * (p.loop_c1 + p.loop_c2 * np.sin(s))
        return K + np.stack([x, np.zeros_like(s), z], axis=1)
    ang = np.radians(p.tail_ang_deg)
    tipA = K + p.tail_len * np.array([-np.sin(ang), np.cos(ang), 0.0])      # tails toward the robot (+y)
    dB = np.array([np.sin(ang), np.cos(ang), 0.0])
    lA, lB = loop(+1), loop(-1)
    hLA = lA[6] - lA[0]; hLB = lB[-1] - lB[-7]           # in-plane headings of loop A leaving / loop B arriving at K
    if p.knot_fan_R > 0:
        uA = -np.array([-np.sin(ang), np.cos(ang), 0.0])   # tail A runs tip -> K along uA
        fA, _ = _fan(K, -hLA, -uA, p.knot_fan_R, p.tail_len)
        rem = p.tail_len - np.linalg.norm(np.diff(fA, axis=0), axis=1).sum()
        tailA_poly = np.vstack([fA, (fA[-1] - rem * uA)[None, :]])[::-1]
        fB, arcB = _fan(K, hLB, dB, p.knot_fan_R, p.tail_len)
        pB0 = fB[-1]
    else:
        tailA_poly = np.stack([tipA, K]); fB = np.stack([K]); arcB = 0.0; pB0 = K
    if p.tailB_up:      # tail B leaves the knot along the lid, then curls up into the air (as in the human video)
        up = np.array([0, 0, 1.0]); R_ = p.tail_up_R; a1 = np.radians(p.tail_up_deg)
        flat = max(0.0, 0.012 - arcB)
        p0 = pB0 + flat * dB; c = p0 + R_ * up
        phis = np.linspace(-np.pi / 2, -np.pi / 2 + a1, 12)
        arc = np.array([c + R_ * (np.cos(f) * dB + np.sin(f) * up) for f in phis])
        tan = -np.sin(phis[-1]) * dB + np.cos(phis[-1]) * up
        rest = p.tail_len - max(arcB, 0.012) - R_ * a1
        tailB = np.vstack([fB, arc if flat > 0 else arc[1:], (arc[-1] + rest * tan)[None, :]])
    else:
        tailB = np.vstack([fB, (fB[-1] + (p.tail_len - arcB) * dB)[None, :]])
    parts = [("tailA", tailA_poly), ("loopA", lA), ("band", band), ("loopB", lB), ("tailB", tailB)]
    C, S, Wd, ranges = [], [], [], {}
    yw = np.array([0.0, 1.0, 0.0])
    for name, poly in parts:
        rs, dsi = _resample_uniform(poly, p.r_ds)
        if C:
            start = len(C) - 1                       # shares the previous part's last section (the knot point)
            s0 = S[-1]
            for i in range(1, len(rs)):
                C.append(rs[i]); S.append(s0 + i * dsi)
        else:
            start = 0
            for i in range(len(rs)):
                C.append(rs[i]); S.append(i * dsi)
        if name.startswith("tail"):
            # width = horizontal normal of the local heading (traversal direction), per section
            for i in range(len(rs)):
                if name == "tailB" and i == 0:
                    continue                                  # shared knot section keeps the loop's width
                hd = rs[min(i + 1, len(rs) - 1)] - rs[max(i - 1, 0)]; hd = hd.copy(); hd[2] = 0
                if np.linalg.norm(hd) < 1e-9:
                    hd = np.array([1.0, 0, 0])
                hd /= np.linalg.norm(hd)
                if len(Wd) < len(C):
                    Wd.append(np.cross([0, 0, 1.0], hd))
        else:
            wd = yw
        Wd += [wd.copy() for _ in range(len(C) - len(Wd))] if not name.startswith("tail") else []
        ranges[name] = (start, len(C) - 1)
    knot = [ranges["loopA"][0], ranges["band"][0], ranges["loopB"][0], ranges["tailB"][0]]
    return np.array(C), np.array(S), np.array(Wd), ranges, knot


def relax_rest(C, Wd, ranges, beta, parts=("loopA", "loopB"), junctions=False):
    """Rest geometry with the listed parts' curl scaled by beta: the relative rotation between consecutive segment frames
    (tangent, width, normal) inside a part is scaled (axis-angle * beta); everything after it in the chain follows
    rigidly. Isometric for the loops (they bend about their width axis), so the membrane sees no stretch."""
    from scipy.spatial.transform import Rotation as Rot
    N = len(C)
    T = np.diff(C, axis=0); Ls = np.linalg.norm(T, axis=1); T = T / Ls[:, None]
    def frame(k):
        w = Wd[k] - np.dot(Wd[k], T[k]) * T[k]; w /= np.linalg.norm(w)
        return np.stack([T[k], w, np.cross(T[k], w)], axis=1)
    F = [frame(k) for k in range(N - 1)]
    scale = np.zeros(max(N - 2, 0), bool)
    for part in parts:
        a, b = ranges[part]                 # sections a..b, segments a..b-1, relations (k, k+1) for k in a..b-2;
        if junctions:                       # layered knot: all knot sections share the +y width, relax the folds too
            scale[max(a - 1, 0):max(a, b - 1)] = True
        else:
            scale[a + 1:max(a + 1, b - 1)] = True   # the first one keeps the junction twist (section a has the tail's width)
    Fn = [F[0]]; Cn = [C[0], C[0] + Ls[0] * T[0]]
    for k in range(N - 2):
        Q = F[k].T @ F[k + 1]
        if scale[k]:
            Q = Rot.from_rotvec(beta * Rot.from_matrix(Q).as_rotvec()).as_matrix()
        Fn.append(Fn[-1] @ Q)
        Cn.append(Cn[-1] + Ls[k + 1] * Fn[-1][:, 0])
    Wn = [Fn[min(k, N - 2)] @ (F[min(k, N - 2)].T @ Wd[k]) for k in range(N)]
    return np.array(Cn), np.array(Wn)


def ribbon_xml(p: FP, S, nw, flat_origin, C=None, Wd=None, Ws=None, flips=()):
    """Authored strip. author_in_place: in the tied shape (rest shape = tied bow); else flat, posed later via qpos."""
    offs = np.linspace(-p.rw / 2, p.rw / 2, nw)
    pts = []
    if p.author_in_place:
        Ws = np.ones(len(S)) if Ws is None else Ws
        for k in range(len(S)):
            for o in offs:
                pts.append(tuple(C[k] + o * Ws[k] * Wd[k]))
    else:
        for sk in S:
            for o in offs:
                pts.append((flat_origin[0] + sk, flat_origin[1] + o, flat_origin[2]))
    els = []
    flips = set(flips)
    nsec = len(S)
    for k in range(nsec - 1):
        for j in range(nw - 1):
            a_, b_, c_, d_ = k * nw + j, (k + 1) * nw + j, (k + 1) * nw + j + 1, k * nw + j + 1
            els += [a_, b_, d_, b_, c_, d_] if k in flips else [a_, b_, c_, a_, c_, d_]
    mass = p.r_lin_density * S[-1]
    return f"""
  <flexcomp name="rib" type="direct" point="{' '.join(f'{v:.6g}' for q in pts for v in q)}" element="{' '.join(map(str, els))}"
            dim="2" radius="{p.r_radius:.6g}" mass="{mass:.6g}" rgba="{p.r_rgba}">
    {'' if p.r_elastic2d in ('stretch', 'both') else f'<edge equality="true" solref="{p.r_edge_solref:.6g} 1" solimp="{p.r_edge_solimp}"/>'}
    <elasticity young="{p.r_young:.6g}" poisson="0.2" thickness="{p.r_thick:.6g}" elastic2d="{p.r_elastic2d}" damping="{p.r_damping:.6g}"{f' yield="0 {p.r_yield_bend:.6g}"' if p.r_yield_bend > 0 else ''}/>
    <contact condim="3" friction="{p.r_friction} 0.005 0.0001" solref="{p.r_contact_solref}" solimp="{p.r_contact_solimp}" priority="{p.r_contact_priority}" selfcollide="{p.r_selfcollide}"{' passive="true"' if p.passive else ''}/>
  </flexcomp>
""", np.array(pts)


def props_xml(p: FP):
    """Assets and bodies of the static table props (FP.props): body prop<i> standing on the cloth, visual geoms
    prop<i>_p<k> (one per part, its mean colour) and a collision geom prop<i>_col (MuJoCo takes the convex hull)."""
    import json
    props = json.loads(p.props) if isinstance(p.props, str) else list(p.props)
    a, b = "", ""
    z = TABLETOP_Z + 0.0004 + 0.0003                    # on the cloth (0.4 mm), 0.3 mm clear of it
    for i, pr in enumerate(props):
        d = Path(pr["dir"]); info = json.loads((d / "prop.json").read_text())
        y = np.radians(pr.get("yaw_deg", 0.0)); q = [np.cos(y / 2), 0.0, 0.0, np.sin(y / 2)]
        b += f'    <body name="prop{i}" pos="{_f([pr["x"], pr["y"], z])}" quat="{_f(q)}">\n'
        for k, part in enumerate(info["parts"]):
            a += f'    <mesh name="prop{i}_p{k}" file="{d / part["obj"]}" inertia="shell"/>\n'
            b += f'      <geom name="prop{i}_p{k}" type="mesh" mesh="prop{i}_p{k}" rgba="{_f(part["rgba"])}" class="scene_visual"/>\n'
        a += f'    <mesh name="prop{i}_col" file="{d / info["collision"]}" inertia="shell"/>\n'
        b += f'      <geom name="prop{i}_col" type="mesh" mesh="prop{i}_col" class="scene_collision"/>\n    </body>\n'
    return a, b


def compose(objects, equality="", p: FP = FP(), tag=None):
    base = (TWIN / "cell.xml").read_text()
    assets = """
    <material name="gb_box" rgba="0.33 0.18 0.60 1" specular="0.3" shininess="0.4"/>
    <material name="gb_inner" rgba="0.72 0.58 0.40 1" specular="0.05"/>
"""
    cams = (f'  <camera name="gb_view" mode="targetbody" target="gb_base" pos="{_f([p.bx, p.by - 0.36, TABLETOP_Z + 0.43])}" fovy="42"/>\n'
            f'  <camera name="gb_close" mode="targetbody" target="gb_base" pos="{_f([p.bx + 0.16, p.by + 0.20, TABLETOP_Z + 0.24])}" fovy="34"/>\n'
            f'  <camera name="gb_side" mode="targetbody" target="gb_base" pos="{_f([p.bx + 0.32, p.by + 0.02, TABLETOP_Z + 0.14])}" fovy="32"/>\n'
            f'  <camera name="gb_top" mode="targetbody" target="gb_base" pos="{_f([p.bx + 0.02, p.by + 0.06, TABLETOP_Z + 0.50])}" fovy="34"/>\n')
    xml, n1 = re.subn(r'<!-- gift-box assets -->', assets, base)
    xml, n2 = re.subn(r'<!-- gift-box objects -->', objects + cams, xml)
    assert n1 == 1 and n2 == 1
    xml = re.sub(r"<keyframe>.*?</keyframe>\s*", "", xml, flags=re.S)
    if p.arena_mb > 0:                 # constraint-solver arena (default too small for the untie swap mid-squeeze)
        xml = re.sub(r"(<mujoco\b[^>]*>)", rf'\1\n  <size memory="{p.arena_mb}M"/>', xml, count=1)
    xml = re.sub(r'integrator="[^"]*"', f'integrator="{p.integrator}"', xml, count=1)
    xml = re.sub(r'timestep="[^"]*"', f'timestep="{p.timestep}"', xml, count=1)
    for attr, val in (("tolerance", p.solver_tol), ("iterations", p.solver_iter)):
        if val:
            xml, n_ = re.subn(rf'(<option\b[^>]*?){attr}="[^"]*"', rf'\g<1>{attr}="{val}"', xml, count=1)
            if not n_:
                xml = re.sub(r"<option\b", f'<option {attr}="{val}"', xml, count=1)
    if p.ipc:
        xml = re.sub(r"(<option\b[^>]*?)\s*/>", r'\1><flag ipc="enable"/></option>', xml, count=1)
    if equality:
        xml = xml.replace("</mujoco>", f"  <equality>\n{equality}  </equality>\n</mujoco>")
    if p.table_tex:
        import json
        td = Path(p.table_tex); ti = json.loads((td / "table.json").read_text()); rep = 1.0 / ti["tile_m"]
        xml, n_t = re.subn(r'<texture name="cloth"[^>]*/>', f'<texture name="cloth" type="2d" file="{td / ti["albedo"]}"/>', xml, flags=re.S)
        xml, n_m = re.subn(r'<material name="cloth" texture="cloth"[^>]*/>',
                           f'<material name="cloth" texture="cloth" texrepeat="{rep:.6g} {rep:.6g}" texuniform="true" specular="0.1" shininess="0.2"/>', xml)
        assert n_t == 1 and n_m == 1
    if p.props:
        pa, pb = props_xml(p)
        xml = xml.replace("</asset>", pa + "  </asset>", 1).replace("</worldbody>", pb + "  </worldbody>", 1)
    import giftbox.robots.spec as robots
    xml = robots.swap_robot(xml, p.robot, (p.base_x, p.base_y, p.base_yaw_deg))
    if cell_turn(p) is not None:
        xml = _turn_cell(xml, p)
    out = TWIN / f"scene_full_{tag or os.getpid()}.xml"
    out.write_text(xml)
    return out


class GiftBox:
    """Builds the model and poses the ribbon; exposes knot helpers."""

    def __init__(self, p: FP = FP(), tag=None):
        import mujoco
        self.p = p
        bl, self.cz = box_and_lid_xml(p)
        if p.knot_layered:
            import giftbox.sim.knot as knot_layered
            C, S, Wd, Ws, self.ranges, self.knot, self.layer_info = knot_layered.layout(p, box_cz, _offset_rect, _resample_uniform)
            self.flips = tuple(self.layer_info["flips"])
        else:
            C, S, Wd, self.ranges, self.knot = ribbon_layout(p); Ws = np.ones(len(C)); self.flips = ()
        self.C, self.S, self.Wd, self.Ws = C, S, Wd, Ws
        nw = p.r_nw
        flat_origin = np.array([p.bx - 0.2, p.by + 0.45, 0.25])
        if p.author_in_place and p.rest_loop_beta < 1.0:
            Cr, Wr = relax_rest(C, Wd, self.ranges, p.rest_loop_beta, parts=tuple(p.rest_relax_parts.split(",")), junctions=p.knot_layered)
            rx, self.P0 = ribbon_xml(p, S, nw, flat_origin, Cr, Wr, Ws, self.flips)
        else:
            rx, self.P0 = ribbon_xml(p, S, nw, flat_origin, C, Wd, Ws, self.flips)
        eq = ""
        self.knot_pairs = []
        for ka, kb in zip(self.knot[:-1], self.knot[1:]):
            for j in range(nw):
                eq += f'    <connect name="knot_{ka}_{kb}_{j}" body1="rib_{ka*nw+j}" body2="rib_{kb*nw+j}" anchor="0 0 0" solref="0.002 1"/>\n'
                self.knot_pairs.append((ka, kb, j))
        # clamp: the sections next to each knot crossing are held at their tied offsets from the knot centre
        # (band start section), so tails and loops leave the knot like cantilevers instead of hinging
        k0 = self.knot[1]
        self.clamp = []
        for kc in self.knot:
            for o in (-2, -1, 1, 2):
                k = kc + o
                if k < 0 or k >= len(C) or k in self.knot or (k, ) in [(c[0],) for c in self.clamp]:
                    continue
                for j in range(nw):
                    eq += f'    <connect name="knotclamp_{k}_{j}" body1="rib_{k*nw+j}" body2="rib_{k0*nw+j}" anchor="0 0 0" solref="0.002 1"/>\n'
                    self.clamp.append((k, j))
        # band pin: sections under the box bottom are held at their laid positions relative to the (fixed) box, which
        # in reality presses them onto the table with its weight; a tail pull then loads the knot instead of dragging
        # the whole (1 g) ribbon around the box
        self.pin = []
        if p.band_pin:
            z_bot = box_cz(p) - p.H / 2
            a_, b_ = self.ranges["band"]
            for k in range(a_, b_ + 1):
                if C[k][2] < z_bot and abs(C[k][0] - p.bx) < p.L / 2 - 0.01:
                    for j in range(nw):
                        eq += f'    <connect name="bandpin_{k}_{j}" body1="rib_{k*nw+j}" body2="gb_base" anchor="0 0 0" solref="0.004 1"/>\n'
                        self.pin.append((k, j))
        if p.flex_lid and not p.lid_static:
            path0 = compose(bl + rx, equality=eq, p=p, tag=f"{tag}_a")
            m0 = mujoco.MjModel.from_xml_path(str(path0)); path0.unlink()
            d0 = mujoco.MjData(m0); mujoco.mj_forward(m0, d0)
            lf = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_FLEX, "lid")
            lvb = [int(b) for b in m0.flex_vertbodyid[m0.flex_vertadr[lf]:m0.flex_vertadr[lf] + m0.flex_vertnum[lf]]]
            ys = np.array([d0.xpos[b][1] for b in lvb])
            self.lid_back_names = [m0.body(b).name for b, y in zip(lvb, ys) if y > ys.max() - 1e-4]
            self.lid_front_names = [m0.body(b).name for b, y in zip(lvb, ys) if y < ys.min() + 1e-4]
            eq += "".join(f'    <connect name="crease_{n_}" body1="{n_}" body2="gb_base" anchor="0 0 0" solref="0.002 1"/>\n'
                          for n_ in self.lid_back_names)
        path = compose(bl + rx, equality=eq, p=p, tag=tag)
        self.m = mujoco.MjModel.from_xml_path(str(path)); path.unlink()
        m = self.m
        self.lid_fid = None
        if p.flex_lid and not p.lid_static:
            self.lid_fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "lid")
            self.lid_front = [m.body(n_).id for n_ in self.lid_front_names]
            la = m.flex_vertadr[self.lid_fid]; ln = m.flex_vertnum[self.lid_fid]
            self.lid_vbody = m.flex_vertbodyid[la:la + ln].copy()
        self.knot_eq = [e for e in range(m.neq) if m.eq(e).name.startswith("knot_") or m.eq(e).name.startswith("knotclamp_")]
        offs_ = np.linspace(-p.rw / 2, p.rw / 2, nw)
        tgt_ = np.array([C[k] + o_ * Ws[k] * Wd[k] for k in range(len(C)) for o_ in offs_])
        for e in self.knot_eq:                    # anchors from the tied configuration, not from qpos0 (the flat strip)
            m.eq_data[e, :6] = 0.0
            nm = m.eq(e).name
            if nm.startswith("knotclamp_"):
                k, j = map(int, nm.split("_")[1:3])
                m.eq_data[e, 3:6] = tgt_[k * nw + j] - tgt_[k0 * nw + j]      # body2 (vertex) frames are world-aligned
            elif nm.startswith("knot_") and p.knot_tied_offsets:
                # the crossing sections of different parts have different width directions (tail A is rotated ~125 deg
                # from the band), so vertex j of one is NOT at vertex j of the other in the tied shape: anchor at the
                # tied offset. (Zero offsets snapped the ribbon at ~2 m/s on release and tunnelled it through the lid.)
                ka, kb, j = map(int, nm.split("_")[1:4])
                m.eq_data[e, 3:6] = tgt_[ka * nw + j] - tgt_[kb * nw + j]
        base = np.array([p.bx, p.by, self.cz])
        self.pin_eq = []
        for (k, j) in self.pin:
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"bandpin_{k}_{j}")
            m.eq_data[e, :6] = 0.0
            m.eq_data[e, 3:6] = tgt_[k * nw + j] - base
            self.pin_eq.append(e)
        self.fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "rib")
        a = m.flex_vertadr[self.fid]; n = m.flex_vertnum[self.fid]
        self.vbody = m.flex_vertbodyid[a:a + n].copy()
        offs = np.linspace(-p.rw / 2, p.rw / 2, nw)
        self.target = np.array([C[k] + o * Ws[k] * Wd[k] for k in range(len(C)) for o in offs])
        # tail B leaves the knot through its crossing connect AND the two clamped sections after it: with the clamp the
        # clamps carry most of a tail pull, so the release monitor must sum all of them
        kB = self.knot[3]
        self.tailB_eq = [e for e in self.knot_eq if m.eq(e).name.startswith(f"knot_{self.knot[2]}_{kB}_")
                         or m.eq(e).name.startswith((f"knotclamp_{kB + 1}_", f"knotclamp_{kB + 2}_"))]

    def pose_ribbon(self, d, preform_steps=200, relax_steps=400, vmax=0.2):
        if self.p.author_in_place:          # rest shape is the tied bow: the authored state is the initial state
            import mujoco
            mujoco.mj_forward(self.m, d)
            return
        """Place the ribbon in the tied shape, then 'press it into shape': hold every ribbon vertex at its target
        for preform_steps so the bending plasticity takes the bow shape as its set (a tied organza bow keeps its
        curls), then release."""
        import mujoco
        m = self.m
        adr = np.array([m.jnt_qposadr[m.body_jntadr[b]] for b in self.vbody])
        dadr = np.array([m.jnt_dofadr[m.body_jntadr[b]] for b in self.vbody])
        q_t = self.target - self.P0
        for i, a in enumerate(adr):
            d.qpos[a:a + 3] = q_t[i]
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        for _ in range(preform_steps):
            mujoco.mj_step(m, d)
            for i, a in enumerate(adr):
                d.qpos[a:a + 3] = q_t[i]; d.qvel[dadr[i]:dadr[i] + 3] = 0
        mujoco.mj_forward(m, d)
        # controlled release: the posed shape carries large elastic/constraint residuals (median ~700 m/s^2 on a
        # 1.4 mg vertex); let go at once and the ribbon snaps at ~2 m/s and tunnels through the 1.5 mm lid panels
        # (contacts with moving bodies have no CCD). Clamp ribbon vertex speed while it relaxes onto its contacts.
        if relax_steps:
            didx = (dadr[:, None] + np.arange(3)[None, :]).ravel()
            for _ in range(relax_steps):
                mujoco.mj_step(m, d)
                v = d.qvel[didx].reshape(-1, 3); sp = np.linalg.norm(v, axis=1)
                sc = np.minimum(1.0, vmax / np.maximum(sp, 1e-12))
                d.qvel[didx] = (v * sc[:, None]).ravel()
            mujoco.mj_forward(m, d)

    def eq_force(self, d, eqs):
        import mujoco
        rows = [r for r in range(d.nefc) if d.efc_type[r] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and d.efc_id[r] in eqs]
        return float(np.linalg.norm(d.efc_force[rows])) if rows else 0.0

    def release_knot(self, d):
        for e in self.knot_eq:
            d.eq_active[e] = 0

    def vert(self, d):
        return d.xpos[self.vbody]

    def lip(self, d):
        if self.p.flex_lid and self.p.lid_static:
            return np.array([self.p.bx, self.p.by - self.p.W / 2 - self.p.lid_ov, self.cz + self.p.H / 2 + self.p.lid_radius])
        if self.p.flex_lid:
            return d.xpos[self.lid_front].mean(axis=0)
        return d.site_xpos[self.m.site("gb_lip").id].copy()

    def lid_top_z(self, d):
        if self.p.flex_lid and self.p.lid_static:
            return self.cz + self.p.H / 2 + 2 * self.p.lid_radius
        if self.p.flex_lid:
            return float(np.median(d.xpos[self.lid_vbody][:, 2])) + self.p.lid_radius
        return self.cz + self.p.H / 2 + self.p.lid_t

    def section_center(self, d, k):
        nw = self.p.r_nw
        return d.xpos[self.vbody[k * nw:(k + 1) * nw]].mean(axis=0)
