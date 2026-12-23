"""Build arm_boundary.json (served by the MCP tool arm_boundary) from the boundary study and the full-episode reruns.

python giftbox.evaluate.boundary BOUNDARY_TABLE.md RERUN_DIR [OUT.json]
  BOUNDARY_TABLE.md: the per-arm table (H / L / rotation ranges in the twin, layers L1 IK + camera, L2 untie)
  RERUN_DIR: full episodes of the release program (logs <robot>_f20_<level>.log with CAP_RESULT), e.g. oss1221/out
The numbers are simulation results in the twin cell, not a guarantee for a real robot."""
import sys, re, json, glob, os
from pathlib import Path

NAMES = {"UR5e": "ur5e", "Gen3": "gen3", "xArm7 + 2F-85": "xarm7_2f85", "Panda": "panda", "YAM": "yam", "Piper": "piper", "SO-101": "so101"}
LID_OK = 0.10                                     # lid counts as clear (the program's COV_TOL)


def rng(cell):
    m = re.search(r"([−\-+]?\d+(?:\.\d+)?)\s*(?:–|-|…|\.\.\.)\s*([−\-+]?\d+(?:\.\d+)?)", cell.replace("−", "-"))
    return [float(m.group(1)), float(m.group(2))] if m else None


def table(path):
    arms = {}
    for line in Path(path).read_text().splitlines():
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 6 or cols[0] not in NAMES:
            continue
        key = NAMES[cols[0]]
        arms[key] = dict(name=cols[0], H_cm=rng(cols[1]), L_cm=rng(cols[2]), yaw_deg=rng(cols[3]),
                         layers_note=dict(height=cols[1], length=cols[2], rotation=cols[3], limit=cols[5]))
    return arms


def reruns(d):
    out = {}
    for log in sorted(glob.glob(os.path.join(d, "*_f20_*.log"))):
        tag = Path(log).stem; robot, level = tag.split("_f20_")
        L = Path(log).read_text().splitlines()
        r = next((json.loads(l[len("CAP_RESULT "):]) for l in L if l.startswith("CAP_RESULT ")), None)
        stall = next((l for l in L if "simulation stalled" in l and "'exception'" in l), None)
        if r is None and not any("IPC: CCD stalled" in l for l in L):
            continue                                                  # not finished
        if stall or r is None:
            # the contact solver stopped advancing (a simulation artefact): listed, not counted as passed or failed
            t = re.search(r"CAP \(([\d.]+)", stall).group(1) if stall else next(
                (m.group(1) for l in reversed(L) for m in [re.search(r"Time = ([\d.]+)", l)] if m), None)
            untied = bool(r.get("knot_released")) if r else any("'release_by_touch_t'" in l for l in L)
            out.setdefault(robot, {})[level] = dict(untied=untied, lid_cover=None, valid=None, passed=None,
                                                    status="sim_stall", sim_s=float(t) if t else None)
            continue
        ok = bool(r.get("knot_released")) and r.get("lid_cover") is not None and r["lid_cover"] <= LID_OK and bool(r.get("valid"))
        status = "passed" if ok else ("not_untied" if not r.get("knot_released") else ("invalid" if not r.get("valid") else "lid_covered"))
        out.setdefault(robot, {})[level] = dict(untied=bool(r.get("knot_released")), lid_cover=r.get("lid_cover"), valid=bool(r.get("valid")),
                                                passed=ok, status=status, sim_s=r.get("sim_s"))
    return out


if __name__ == "__main__":
    arms = table(sys.argv[1]); full = reruns(sys.argv[2])
    for k, v in arms.items():
        v["full_episodes"] = full.get(k, {})
        v["full_episodes_note"] = ("release program, one episode per level (nominal, the H / L / rotation extremes, the "
                                   "H x L corner); passed = untied, lid <= 10 % covered, no penetration; sim_stall = the "
                                   "contact solver stopped advancing (simulation artefact; not counted)") if v["full_episodes"] else "rerun pending"
    out = dict(about=("Box envelope per arm in the twin cell (simulation): L1 IK + wrist camera, L2 untie per level, L3 full "
                      "episodes of the release program. Nominal box L 16.1, W 10.5, H 9.6 cm. Not a guarantee on a real robot; "
                      "an arm not listed here has not been validated (robot_import -> compat_check -> acceptance)."),
               arms=arms)
    dst = sys.argv[3] if len(sys.argv) > 3 else str(Path(__file__).with_name("arm_boundary.json"))
    Path(dst).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("wrote", dst, {k: (v["H_cm"], v["L_cm"], v["yaw_deg"], len(v["full_episodes"])) for k, v in arms.items()})
