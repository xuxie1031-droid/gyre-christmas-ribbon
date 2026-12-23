"""The validated box envelope of the arms listed in the boundary study (simulation in the twin cell).

usage: gyre-ribbon boundary            table of the listed arms
       gyre-ribbon boundary ROBOT      one arm (JSON); an unlisted arm is not validated: adapt it with the workflow
The numbers are simulation results, not a guarantee on a real robot (built by giftbox.evaluate.boundary_build)."""
import json, sys

from giftbox.paths import ARM_BOUNDARY

WORKFLOW = ["robot config (URDF or MJCF + JSON)", "gyre-ribbon calibrate", "gyre-ribbon check", "gyre-ribbon prepare",
            "gyre-ribbon batch", "gyre-ribbon report"]


def load():
    return json.loads(ARM_BOUNDARY.read_text())


def passed(v):
    """passed / finished episodes, and the simulation stalls (not counted)."""
    fe = v.get("full_episodes") or {}
    if not fe:
        return "pending"
    done = [e for e in fe.values() if e.get("status") != "sim_stall"]
    s = f"{sum(bool(e['passed']) for e in done)}/{len(done)}"
    n = len(fe) - len(done)
    return s + (f" ({n} sim stall{'s' if n > 1 else ''})" if n else "")


def lookup(robot=None):
    """One arm's envelope, or the list of arms (robot None)."""
    B = load()
    if not robot:
        return dict(about=B["about"], arms={k: dict(name=v["name"], H_cm=v["H_cm"], L_cm=v["L_cm"], yaw_deg=v["yaw_deg"],
                                                   full_episodes_passed=passed(v)) for k, v in B["arms"].items()})
    if robot not in B["arms"]:
        return dict(robot=robot, validated=False, about=B["about"], next=WORKFLOW)
    return dict(robot=robot, validated=True, about=B["about"], **B["arms"][robot])


def table():
    B = load()
    rows = ["| arm | config | box height (cm) | box length (cm) | box rotation (deg) | full episodes passed |",
            "|---|---|---|---|---|---|"]
    rng = lambda r: f"{r[0]:g}–{r[1]:g}" if r else "–"
    for k, v in B["arms"].items():
        rows.append(f"| {v['name']} | `{k}` | {rng(v['H_cm'])} | {rng(v['L_cm'])} | {rng(v['yaw_deg'])} | {passed(v)} |")
    return "\n".join(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        print(json.dumps(lookup(sys.argv[1]), indent=1, ensure_ascii=False))
    else:
        print(table())
