"""Sample randomized gift-box scenes (one JSON object per line) for gyre-ribbon run.

usage: gyre-ribbon scenes OUT.jsonl N [--seed S] [--scale X] [--groups scene,physics,obs,policy] [--prefix dr]
       gyre-ribbon scenes OUT.jsonl --from-legacy scenes/lay_seeds.txt        (the 10 scenes of the cap11-cap13 runs)

Each line: tag, seed, scale, groups, fp (FP overrides incl. the base task flags), F_rel / untie_beta / untie_young
(knot and untied-ribbon physics), physics (pad friction), obs (sensor corruption, lighting, colours, TCP offset; null =
ideal sensors), policy (CapParams overrides; null = the tuned program), rand_seed (sensor-noise stream). Groups not
listed stay nominal. Every distinct `fp` needs its own settled initial state (gyre-ribbon run makes it if missing).
"""
import argparse, json
import numpy as np
import giftbox.scenes.randomize as DR

BASE_FP = dict(flex_lid=True, lid_static=True, knot_layered=True, r_selfcollide="auto", tail_len=0.10)


def scene(tag, seed, scale, groups, envelope="base"):
    rng = np.random.default_rng(seed)
    out = dict(tag=tag, seed=seed, scale=scale, groups=sorted(groups), fp=dict(BASE_FP))
    if envelope != "base":
        out["envelope"] = envelope
    # draw every group in a fixed order whether used or not, so enabling a group does not change the others' values
    draws = {g: DR.sample(g, rng, scale, envelope) for g in ("scene", "physics", "obs", "policy")}
    if envelope != "base" and "scene" in groups:
        # the layered bow must fit the drawn box / ribbon / tail (a short tail on a wide ribbon leaves no room for the
        # raised tail's curl): redraw the scene group from its own stream until it does
        for attempt in range(1, 30):
            if _layout_ok(dict(BASE_FP, **draws["scene"])):
                break
            draws["scene"] = DR.sample("scene", np.random.default_rng([seed, attempt]), scale, envelope)
            out["scene_redraws"] = attempt
    if "scene" in groups:
        out["fp"].update({k: round(v, 7) for k, v in draws["scene"].items()})
    ph = draws["physics"] if "physics" in groups else DR.nominal("physics")
    out.update(F_rel=round(ph["F_rel"], 4), untie_beta=round(ph["untie_beta"], 4), untie_young=float(f"{ph['untie_young']:.4g}"),
               physics=dict(pad_friction_scale=round(ph["pad_friction_scale"], 4)))
    out["obs"] = draws["obs"] if "obs" in groups else None
    out["policy"] = draws["policy"] if "policy" in groups else None
    out["rand_seed"] = int(rng.integers(2**31))
    return out


def _layout_ok(fp):
    import giftbox.sim.scene as SF; import giftbox.sim.knot as knot_layered
    try:
        knot_layered.layout(SF.FP(**fp), SF.box_cz, SF._offset_rect, SF._resample_uniform)
        return True
    except AssertionError:
        return False


def from_legacy(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        tag, frel, fp, _cfg = line.split("|")
        f = dict(BASE_FP)
        for a in fp.split():
            k, v = a.split("="); f[k] = float(v)
        n = DR.nominal("physics")
        rows.append(dict(tag=tag, seed=None, scale=0.0, groups=[], fp=f, F_rel=float(frel), untie_beta=n["untie_beta"],
                         untie_young=n["untie_young"], physics=dict(pad_friction_scale=1.0), obs=None, policy=None, rand_seed=0))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("n", nargs="?", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261206); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--groups", default="scene,physics,obs,policy"); ap.add_argument("--prefix", default="dr")
    ap.add_argument("--from-legacy", default=None)
    ap.add_argument("--envelope", default="base", choices=sorted(DR.ENVELOPES))
    ap.add_argument("--percept", default=None, help="hsv | any (default: gyre-ribbon run's, hsv)")
    a = ap.parse_args()
    rows = from_legacy(a.from_legacy) if a.from_legacy else \
        [scene(f"{a.prefix}_s{i}", a.seed + i, a.scale, set(filter(None, a.groups.split(","))), a.envelope) for i in range(a.n)]
    if a.percept:
        for r in rows:
            r["percept"] = a.percept
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} scenes to {a.out}")
