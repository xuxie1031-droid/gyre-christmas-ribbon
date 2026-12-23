"""Compute the canonical initial stable state of the gift box once (per configuration) and save it.

Criteria (all must hold): the authored ribbon is free of self-intersections with mid-surface clearance >= 0.9 x 2 x flex
radius (IPC self-collision needs an intersection-free start; the nominal bow authors at 1.175 mm for r = 0.6 mm, at its
hairpins; randomized widths / bows must not go tighter), no penetration (pen_check:
box/lid/table), the ribbon has stopped moving (see below), and it still has no self-intersection at the end. The robot holds its capture pose meanwhile. Episodes load this state at t=0 and the arm
starts immediately (no settling inside an episode).
usage: gyre-ribbon init-state out.npz [FP overrides key=value ...]"""
import os, sys, ast, json, time
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
import giftbox.sim.scene as S
from giftbox.sim.robot import Robot
import giftbox.robots.spec as robots
from giftbox.sim.penetration import PenCheck, for_giftbox
from giftbox.sim.ribbon_geom import analyse

def _lit(v):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v
out = sys.argv[1]
kw = {k: _lit(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])}
p = S.FP(**kw)
gb = S.GiftBox(p, tag=f"mi_{os.getpid()}"); m = gb.m; d = mujoco.MjData(m)
spec = robots.get(p.robot)
robots.capture_reset(m, d, spec); gb.pose_ribbon(d)
rb = Robot(m, d, cams=(), branch_free=True, hard_pads=True, spec=spec)
pc = for_giftbox(m, d, p, gb.cz)
va = m.flex_vertadr[gb.fid]; nv = m.flex_vertnum[gb.fid]
ea, en = m.flex_elemdataadr[gb.fid], m.flex_elemnum[gb.fid]
T = m.flex_elem[ea:ea + 3 * en].reshape(-1, 3).astype(int)
mujoco.mj_forward(m, d)
g0 = analyse(d.flexvert_xpos[va:va + nv].copy(), T)
CLEAR_MIN = 0.9 * 2 * p.r_radius
print(f"authored ribbon: self-crossings {g0['n_cross']} min clearance mm {g0['min_dist'] * 1e3:.3f} (need >= {CLEAR_MIN * 1e3:.3f})", flush=True)
if g0["n_cross"] or g0["min_dist"] < CLEAR_MIN:
    print("NOT STABLE", json.dumps(dict(reason="authored ribbon intersects itself", **{k: float(v) for k, v in g0.items()})), flush=True)
    sys.exit(2)
rdof = np.array([m.jnt_dofadr[m.body_jntadr[m.flex_vertbodyid[va + i]]] for i in range(nv)])[:, None] + np.arange(3)
# stable = no penetration and the ribbon has stopped moving: max vertex displacement over a 0.25 s window < 0.3 mm,
# two windows in a row (instantaneous speed is a poor test: IPC contact leaves ~7 mm/s jitter of a few microns)
DMAX, NOK, TMAX, WIN = 3e-4, 2, 3.0, 0.25
ok = 0; w0 = time.time(); viol_any = False
Xw = d.flexvert_xpos[va:va + nv].copy()
while d.time < TMAX:
    for _ in range(5):
        rb.hold(WIN / 5)
        r = pc.check(d); bad = PenCheck.violated(r); viol_any |= bool(bad)
    X = d.flexvert_xpos[va:va + nv]
    disp = float(np.linalg.norm(X - Xw, axis=1).max()); Xw = X.copy()
    vmax = float(np.linalg.norm(d.qvel[rdof], axis=1).max())
    ok = ok + 1 if (disp < DMAX and not bad) else 0
    print(f"t {d.time:.2f} window max displacement mm {disp*1e3:.3f} max speed mm/s {vmax*1e3:.2f} violations {bad}", flush=True)
    if ok >= NOK:
        break
g1 = analyse(d.flexvert_xpos[va:va + nv].copy(), T)
stable = ok >= NOK and not viol_any and g1["n_cross"] == 0
import hashlib
meta = dict(fp=repr(p), robot_fp=robots.fingerprint(spec), args_hash=hashlib.md5("\n".join(sorted(sys.argv[2:])).encode()).hexdigest(),
            relax_s=round(float(d.time), 3), max_speed_mm_s=round(vmax * 1e3, 3), stable=stable,
            violations_during_relax=viol_any, self_cross_end=int(g1["n_cross"]), clearance0_mm=round(g0["min_dist"] * 1e3, 3), criteria=f"no box/lid/table penetration; max displacement per {WIN}s < {DMAX*1e3:.1f} mm x{NOK}", window_disp_mm=round(disp * 1e3, 3))
print("STABLE" if stable else "NOT STABLE", json.dumps(meta)[:400], "wall", round(time.time() - w0, 1), flush=True)
if stable:
    np.savez(out, qpos=d.qpos.copy(), qvel=d.qvel.copy(), act=d.act.copy(), plastic=np.asarray(d.plastic).copy(),
             **{f"meta_{k}": np.array(v) for k, v in meta.items()})
    print("saved", out)
