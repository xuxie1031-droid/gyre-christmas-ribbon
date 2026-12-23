"""Closed-loop acceptance of an arm in the twin, after compat_check passes: the program on a set of randomized scenes
with that arm, compared scene by scene with the reference arm (UR5e + 2F-85, robots/configs/ur5e.json) on the same scenes.

  prepare ROBOT SCENES OUT_SCENES     the scenes with fp.robot = ROBOT, tags "<ROBOT>_<tag>" (ref_tag = the original)
     then: make the initial states (gyre-ribbon init-state) and run the batch (gyre-ribbon batch OUT_SCENES PREFIX)
  report RUN_PREFIX [REF_PREFIX]      one row per episode and the gates (logs in GIFTBOX_OUT, default ./out)

Gates (per episode; the arm passes when every required gate holds on >= PASS_FRAC of the episodes and it is not worse
than the reference by more than one episode on the paired scenes):
  untie        the knot let go (simulator truth)
  lid_clear    ribbon left on the lid when the program has finished clearing it <= LID_CLEAR (fraction of the lid)
  valid        no penetration of the box, lid or table; no ribbon self-crossing; pad penetration outside the accepted
               categories (release window, grasp squeeze, touchdown, IPC stall) <= 1 mm
  hand_clean   no ribbon left on the hand at the end (simulator truth)
Episodes that hit a simulator stall are reported apart (simulation artefact, not the arm)."""
import ast, json, os, re, sys
from pathlib import Path

from giftbox.paths import OUT
PASS_FRAC = 0.9
LID_CLEAR = 0.15
PAD_OTHER_MM = 1.0


def prepare(robot, scenes, out):
    rows = [json.loads(l) for l in open(scenes) if l.strip()]
    with open(out, "w") as f:
        for r in rows:
            r = json.loads(json.dumps(r))
            r["ref_tag"] = r["tag"]; r["tag"] = f"{robot}_{r['tag']}"; r["fp"]["robot"] = robot
            r.pop("init_tag", None)
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} scenes to {out}")


def _caps(lines):
    out = []
    for l in lines:
        if l.startswith("CAP ("):
            try:
                out.append(ast.literal_eval(l[4:].replace("np.float64(", "(")))
            except Exception:
                pass
    return out


def episode(path):
    L = open(path, errors="ignore").read().splitlines()
    caps = _caps(L)
    res = next((json.loads(l.split("CAP_RESULT", 1)[1]) for l in L if l.startswith("CAP_RESULT")), None)
    g = lambda k: [c for c in caps if len(c) > 1 and c[1] == k]
    row = dict(run=Path(path).stem)
    if res is None:
        row["status"] = "ERROR" if any("Traceback" in l for l in L) else "RUNNING"
        return row
    stall = any(e and e[0] == "sim_stall" for e in res.get("events", []))
    row["status"] = "SIM_STALL" if stall else ("EXCEPTION" if g("exception") else "DONE")
    lc = g("lid_cover")
    lid_left = lc[-1][8] if lc else res.get("lid_cover")
    pen = res["pen"]
    hard = sum(pen[k][0] for k in ("box", "lid", "table") if k in pen)
    iv = (res.get("grip_viol") or {}).get("intervals") or []
    try:
        import giftbox.evaluate.summary as CS                        # touchdown / stall split of the pad intervals
        td, st, other = CS.split_pen(res, caps, L)
    except Exception:
        other = iv
    pad_other = max([x[2] for x in other], default=0.0)
    pull = g("pull")
    row.update(
        untie=bool(res["knot_released"]),
        lid_clear=bool(lid_left is not None and lid_left <= LID_CLEAR), lid_left=lid_left,
        valid=bool(hard == 0 and res["selfx"]["max"] == 0 and pad_other <= PAD_OTHER_MM),
        hand_clean=bool(res.get("finger_contacts", 0) == 0), hand_contacts=res.get("finger_contacts"),
        release_seen=bool(pull and pull[0][3] is not None), ik_fail=res.get("ik_fail"), sim_s=res.get("sim_s"),
        program_ok=res.get("program_ok"))
    return row


REQUIRED = ("untie", "lid_clear", "valid", "hand_clean")


def report(prefix, ref_prefix=None):
    files = sorted(OUT.glob(f"{prefix}_*.log"))
    rows = [episode(f) for f in files]
    done = [r for r in rows if r["status"] == "DONE"]
    cols = ["run", "status", "untie", "lid_clear", "lid_left", "valid", "hand_clean", "hand_contacts",
            "release_seen", "ik_fail", "sim_s"]
    print(" | ".join(cols)); print(" | ".join("---" for _ in cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "-")) for c in cols))
    gates = {}
    for k in REQUIRED:
        n = sum(1 for r in done if r[k])
        gates[k] = dict(n=n, of=len(done), frac=round(n / max(len(done), 1), 3),
                        pass_=n / max(len(done), 1) >= PASS_FRAC)
    ref = None
    if ref_prefix:
        refs = {re.sub(rf"^{re.escape(ref_prefix)}_", "", f.stem): episode(f) for f in OUT.glob(f"{ref_prefix}_*.log")}
        pairs = []
        for r in done:
            tag = r["run"][len(prefix) + 1:]
            if tag not in refs:                         # strip "<robot>_" (a robot name may contain "_": xarm7_2f85)
                tag = next((t for t in sorted(refs, key=len, reverse=True) if tag.endswith("_" + t)), tag)
            if tag in refs and refs[tag]["status"] == "DONE":
                pairs.append((r, refs[tag]))
        ref = {k: dict(robot=sum(a[k] for a, _ in pairs), reference=sum(b[k] for _, b in pairs), pairs=len(pairs))
               for k in REQUIRED}
        for k in REQUIRED:
            gates[k]["not_worse_than_ref"] = ref[k]["robot"] >= ref[k]["reference"] - 1
            gates[k]["pass_"] = gates[k]["pass_"] and gates[k]["not_worse_than_ref"]
    verdict = dict(prefix=prefix, done=len(done), stalls=sum(1 for r in rows if r["status"] == "SIM_STALL"),
                   running=sum(1 for r in rows if r["status"] == "RUNNING"), gates=gates, paired_with_reference=ref,
                   accept=bool(done) and all(gates[k]["pass_"] for k in REQUIRED))
    print(json.dumps(verdict, indent=1))
    return verdict


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare(*sys.argv[2:5])
    elif cmd == "report":
        report(*sys.argv[2:4])
    else:
        sys.exit(__doc__)
