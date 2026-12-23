"""Perception-only check of a scene under its randomization (no arm motion beyond the capture look, ~1 min).

usage: gyre-ribbon perception SCENES.jsonl TAG       (makes the initial state if missing, like gyre-ribbon run)
Prints one CHECK json line: box estimate error, bow-centre estimate error, which ribbon part the tail-grasp target lies
on (must be tailB, the tail that stands up toward the robot), and lid coverage estimate vs. truth."""
import os, sys, json, subprocess
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from giftbox.sim.env import GiftEnv
import giftbox.program.unbox as C
from giftbox.perception.colour import knot_estimate, raised_tail_target, ribbon_cloud, lid_coverage

from giftbox.paths import OUT, INIT_DIR, module_cmd, subprocess_env
OUT.mkdir(parents=True, exist_ok=True)
scenes, tag = sys.argv[1], sys.argv[2]
sc = next(json.loads(l) for l in open(scenes) if l.strip() and json.loads(l)["tag"] == tag)
init = INIT_DIR / f"init_{tag}.npz"
if not init.exists():
    r = subprocess.run(module_cmd("giftbox.scenes.init_state", init, *[f"{k}={v}" for k, v in sc["fp"].items()]),
                       capture_output=True, text=True, env=subprocess_env())
    tail = [l for l in r.stdout.splitlines() if l.startswith(("authored", "STABLE", "NOT STABLE"))]
    print("\n".join(tail)[:1500], flush=True)
    if not init.exists():
        print("CHECK", json.dumps(dict(tag=tag, init="unstable")), flush=True); sys.exit(1)
fpd = dict(sc["fp"]); fpd["arena_mb"] = 1200
env = GiftEnv(dict(tag=f"chk_{tag}", fp=fpd, init_state=str(init), F_rel=sc["F_rel"], untie_beta=sc["untie_beta"],
                   untie_young=sc["untie_young"], physics=sc.get("physics"), obs=sc.get("obs"), rand_seed=sc.get("rand_seed", 0)))
p = env.p
box, cloud, rc = C.perceive(env, raised=True)
lt = env.gb.lid_top_z(env.d)
err = dict(cx_mm=(box["cx"] - p.bx) * 1e3, cy_mm=(box["cy"] - (p.by - p.lid_ov / 2)) * 1e3, L_mm=(box["L"] - p.L) * 1e3,
           W_mm=(box["W"] - (p.W + p.lid_ov)) * 1e3, top_mm=(box["top"] - lt) * 1e3)
kx, ky = knot_estimate(cloud, box)
kerr = ((kx - (p.bx + p.knot_dx)) * 1e3, (ky - (p.by + p.knot_dy)) * 1e3)
tt = raised_tail_target(np.vstack([cloud, rc]), box, ref_y=ky)
part = None; gd = None
if tt is not None:
    V = env.gb.vert(env.d); i = int(np.argmin(np.linalg.norm(V - tt[0], axis=1))); gd = float(np.linalg.norm(V[i] - tt[0]) * 1e3)
    sec = i // p.r_nw
    part = next((k for k, (a, b) in env.gb.ranges.items() if a <= sec <= b), "?")
cov = lid_coverage(ribbon_cloud(env.wrist_view(), (box["cx"], box["cy"])), box)
print("CHECK", json.dumps(dict(tag=tag, box_err=({k: round(v, 2) for k, v in err.items()}), knot_err_mm=[round(v, 1) for v in kerr],
                               tail_part=part, tail_target_to_ribbon_mm=None if gd is None else round(gd, 2),
                               cover_est=round(cov["coverage"], 3), cover_truth=round(env.truth_lid_cover(), 3),
                               n_cloud=int(len(cloud)))), flush=True)
