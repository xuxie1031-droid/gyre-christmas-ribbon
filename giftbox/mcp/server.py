"""MCP server (stdio, standard library only) for the gift-box program: bring in an arm in the twin, check it, run the
program on randomized scenes next to the reference arm, and drive the deployment steps.

Start it with `gyre-ribbon mcp` (or `python -m giftbox.mcp`): register that stdio command with your MCP client (the
repository's .mcp.json has the entry). The workflow, tool by tool: docs/agent_guide.md.

Every tool runs the giftbox command line in its own process (MuJoCo rendering, long batches), so the server stays
responsive. Tools:

  cell_info            robot configs (ur5e is the reference), envelopes, scene sets, the workflows
  arm_boundary         the validated box envelope of a listed arm (simulation); unlisted arms: not validated
  robot_import         add a robot config (URDF or MJCF + JSON) and calibrate its capture pose
  compat_check         static / kinematic gates: capture, reach, gripper, fingertips, strip grasp, strokes, cameras, sensing
  render_views         scene camera, wrist camera and overview images with the robot at its capture pose
  make_scenes          randomized scenes for an envelope
  acceptance_prepare   a scenes file with the robot set
  batch_launch         one background episode per scene
  batch_status         running / done per batch
  acceptance_report    per-episode gates and the verdict, paired with a reference batch
  episode_log          the program's log lines of one episode
  deploy_init          write a deployment config (adapter, robot, cameras) and an empty deployment state
  deploy_steps         the deployment steps: what each needs, produces and must pass; which are done
  deploy_run_step      run one deployment step through the configured RobotAdapter (JSON report)

Protocol: JSON-RPC 2.0, one message per line (MCP stdio transport): initialize, tools/list, tools/call, ping."""
import json, os, subprocess, sys, time
from pathlib import Path

import giftbox
from giftbox.paths import OUT, PKG, ROBOT_CONFIGS, SCENES, module_cmd, scenes_file, subprocess_env

PROTOCOL = "2025-06-18"
INSTRUCTIONS = (
    "Gift-box program (simulation twin + deployment steps). Is the arm listed? arm_boundary. New arm in the twin: "
    "robot_import -> compat_check (every gate must pass) -> render_views -> acceptance_prepare -> batch_launch -> "
    "batch_status -> acceptance_report (paired with the reference prefix). Real cell: deploy_init -> deploy_steps -> "
    "deploy_run_step in the listed order; a step that moves the arm needs the operator's go-ahead. Results in the twin are "
    "simulation results, not a real-robot guarantee.")


def _run(args, timeout=1800, module=None, **env):
    r = subprocess.run(module_cmd(module or "giftbox", *args), env=subprocess_env(GIFTBOX_OUT=OUT, GIFTBOX_ROBOT_CONFIGS=ROBOT_CONFIGS, **env),
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def _json_tail(text):
    """The last JSON object printed by a command (reports print one at the end)."""
    i = text.rfind("\n{")
    i = 0 if i < 0 and text.lstrip().startswith("{") else i
    try:
        return json.loads(text[i:])
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------------- tools
def cell_info():
    cal = PKG / "robots" / "calib.json"
    return dict(version=giftbox.__version__, reference_robot="ur5e",
                robot_configs=sorted(p.stem for p in ROBOT_CONFIGS.glob("*.json")),
                calibrated=sorted(json.loads(cal.read_text())) if cal.exists() else [], envelopes=["base", "wide"],
                scene_sets=sorted(p.name for p in SCENES.glob("*.jsonl")), out_dir=str(OUT), python=sys.executable,
                workflow_twin=["arm_boundary", "robot_import", "compat_check", "render_views", "acceptance_prepare",
                               "batch_launch", "batch_status", "acceptance_report"],
                workflow_deploy=["deploy_init", "deploy_steps", "deploy_run_step (in order)"])


def arm_boundary(robot=None):
    from giftbox.evaluate.boundary import lookup
    return lookup(robot)


def robot_import(config_path):
    p = Path(config_path).resolve()
    cfg = json.loads(p.read_text())
    dst = ROBOT_CONFIGS / f"{cfg['name']}.json"
    ROBOT_CONFIGS.mkdir(parents=True, exist_ok=True)
    if p != dst.resolve():
        if dst.exists() and dst.read_text() != p.read_text():
            return dict(error=f"{dst} exists with different content; rename the robot or remove that config first")
        cfg2 = dict(cfg)                                   # relative paths in the config stay relative to the original file
        for k in ("urdf", "model"):
            if k in cfg and not str(cfg[k]).startswith("$"):
                cfg2[k] = str((p.parent / cfg[k]).resolve())
        cfg2["packages"] = {k: str((p.parent / v).resolve()) for k, v in cfg.get("packages", {}).items()}
        dst.write_text(json.dumps(cfg2, indent=1))
    rc, out, err = _run(["calibrate", cfg["name"]], timeout=900)
    dropped = [l for l in err.splitlines() if l.startswith("urdf_import: dropped")]
    return dict(robot=cfg["name"], config=str(dst), capture=out.strip().splitlines()[-1] if out.strip() else None, rc=rc,
                dropped_geometry=dropped[:20], error=None if rc == 0 else err[-1500:])


def compat_check(robot, envelope="base", n=12):
    rep = OUT / f"compat_{robot}_{envelope}.json"
    rc, out, err = _run(["check", robot, "--envelope", envelope, "--n", int(n), "--out", rep], timeout=3600)
    return json.loads(rep.read_text()) if rc == 0 and rep.exists() else dict(error=err[-2000:], rc=rc)


def render_views(robot, out_dir=None):
    out_dir = Path(out_dir or OUT / f"views_{robot}"); out_dir.mkdir(parents=True, exist_ok=True)
    code = f"""
import os, mujoco, imageio.v3 as iio
import giftbox.sim.scene as S, giftbox.robots.spec as robots
p = S.FP(robot={robot!r}); gb = S.GiftBox(p, tag="views_{robot}_" + str(os.getpid())); m = gb.m; d = mujoco.MjData(m)
robots.capture_reset(m, d, robots.get({robot!r})); gb.pose_ribbon(d); mujoco.mj_forward(m, d)
for name in ("fixed_rgb", "wrist_rgb", "overview"):
    c = m.camera(name).id; W, H = (m.cam_resolution[c] // 2) if m.cam_resolution[c][0] > 100 else (640, 360)
    r = mujoco.Renderer(m, int(H), int(W)); r.update_scene(d, camera=c)
    iio.imwrite(os.path.join({str(out_dir)!r}, name + ".png"), r.render()); r.close()
print("ok")
"""
    r = subprocess.run([sys.executable, "-c", code], env=subprocess_env(GIFTBOX_ROBOT_CONFIGS=ROBOT_CONFIGS),
                       capture_output=True, text=True, timeout=900)
    return dict(images=sorted(str(p) for p in out_dir.glob("*.png")), error=None if r.returncode == 0 else r.stderr[-1500:])


def make_scenes(out, n, envelope="wide", seed=20261210, prefix="sc", percept="any"):
    out = Path(out) if os.path.isabs(out) else OUT / out
    rc, o, e = _run(["scenes", out, int(n), "--seed", int(seed), "--envelope", envelope, "--prefix", prefix,
                     "--percept", percept], timeout=1800)
    return dict(scenes=str(out), rc=rc, out=o[-800:], error=None if rc == 0 else e[-1500:])


def acceptance_prepare(robot, scenes, out=None):
    scenes = scenes_file(scenes)
    out = Path(out) if out else OUT / f"{robot}_{Path(scenes).name}"
    rc, o, e = _run(["prepare", robot, scenes, out])
    return dict(scenes=str(out), rc=rc, out=o.strip(), error=None if rc == 0 else e[-1500:])


def batch_launch(scenes, prefix, video=False, jobs=0, sweep="release"):
    if sweep not in ("release", "v2"):
        return dict(error="sweep: 'release' or 'v2'")
    rc, o, e = _run(["batch", scenes_file(scenes), prefix] + (["--video"] if video else []) + (["-j", int(jobs)] if jobs else []),
                    timeout=120, **({"SWEEP": "v2"} if sweep == "v2" else {}))
    res = _json_tail(o) or dict(error=e[-1500:], rc=rc)
    res["sweep"] = sweep
    res["note"] = "one process per scene; each makes its initial state if missing; poll batch_status"
    return res


def batch_status(prefix):
    pf = OUT / f"{prefix}.pids"
    if not pf.exists():
        return dict(error=f"no batch {prefix} (yet: episodes are listed as they start)")
    rows = []
    for l in pf.read_text().splitlines():
        if not l.strip():
            continue
        pid, run = l.split()[0], l.split()[1]
        alive = _alive(int(pid))
        lg = OUT / f"{run}.log"; last = ""
        if lg.exists():
            caps = [x for x in lg.read_text(errors="ignore").splitlines() if x.startswith("CAP ") or x.startswith("CAP_RESULT")]
            last = caps[-1][:160] if caps else ""
        rows.append(dict(run=run, alive=alive, done=last.startswith("CAP_RESULT"), last=last))
    return dict(prefix=prefix, running=sum(r["alive"] for r in rows), done=sum(r["done"] for r in rows), episodes=rows)


def _alive(pid):
    try:
        os.kill(pid, 0); return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def acceptance_report(prefix, ref_prefix=None):
    rc, o, e = _run(["report", prefix] + ([ref_prefix] if ref_prefix else []), timeout=600)
    table = o[:o.rfind("\n{")] if "\n{" in o else o
    return dict(verdict=_json_tail(o), table=table[-6000:], error=None if rc == 0 else e[-1500:])


def episode_log(run, tail=40, only_program=True):
    lg = OUT / f"{run}.log"
    if not lg.exists():
        return dict(error=f"no log {lg}")
    L = lg.read_text(errors="ignore").splitlines()
    if only_program:
        L = [x for x in L if x.startswith("CAP") or "Traceback" in x or "Error" in x]
    return dict(run=run, lines=[x[:400] for x in L[-int(tail):]])


def deploy_init(robot, adapter="sim", out_dir=None, scene=None, touch=None):
    out_dir = Path(out_dir) if out_dir else OUT / f"deploy_{robot}"
    args = ["init", "--robot", robot, "--adapter", adapter, "--dir", out_dir] + (["--scene", scene] if scene else []) \
        + (["--touch", touch] if touch else [])
    rc, o, e = _run(args, timeout=300, module="giftbox.deploy.cli")
    return _json_tail(o) or dict(error=e[-1500:], rc=rc)


def deploy_steps(config=None):
    rc, o, e = _run(["steps"] + (["--config", config] if config else []), timeout=120, module="giftbox.deploy.cli")
    return _json_tail(o) or dict(error=e[-1500:], rc=rc)


def deploy_run_step(step, config, args=None):
    extra = sum((["--set", f"{k}={v}"] for k, v in (args or {}).items()), [])
    rc, o, e = _run(["run", step, "--config", config] + extra, timeout=7200, module="giftbox.deploy.cli")
    return _json_tail(o) or dict(error=e[-2000:], rc=rc)


S_ = {"type": "string"}; I_ = {"type": "integer"}; B_ = {"type": "boolean"}; O_ = {"type": "object"}
TOOLS = {
    "cell_info": (cell_info, "Robot configs, envelopes, scene sets and the workflows of the gift-box twin.", {}, []),
    "arm_boundary": (arm_boundary, "The validated box envelope (box height / length / rotation, full-episode results) of an arm "
                     "listed in the twin study, or the list of listed arms (no argument). Simulation results, not a real-robot "
                     "guarantee; an unlisted arm is not validated: adapt it with the workflow.", {"robot": S_}, []),
    "robot_import": (robot_import, "Add a robot config (JSON: model or urdf, arm_joints, gripper, fingers, hand_root, "
                     "wrist_camera, mount, home_q; see giftbox/robots/urdf_import.py) and calibrate its capture pose.",
                     {"config_path": S_}, ["config_path"]),
    "compat_check": (compat_check, "Static and kinematic gates for a robot before any simulation of the task: capture pose, reach "
                     "of the program's waypoints over a randomization envelope, the arm following its commands, gripper "
                     "opening and closing, fingertips, a strip grasp, lid strokes, the cameras' views, sensing.",
                     {"robot": S_, "envelope": S_, "n": I_}, ["robot"]),
    "render_views": (render_views, "Render the scene camera, wrist camera and an overview of the cell with the robot at its capture "
                     "pose (PNG paths).", {"robot": S_, "out_dir": S_}, ["robot"]),
    "make_scenes": (make_scenes, "Sample randomized scenes (box size and pose, ribbon, colours, lighting, camera placement, robot "
                    "mount, sensor errors) into a scenes file.",
                    {"out": S_, "n": I_, "envelope": S_, "seed": I_, "prefix": S_, "percept": S_}, ["out", "n"]),
    "acceptance_prepare": (acceptance_prepare, "Copy a scenes file (a path, or a scene set's name such as dra_val10.jsonl) with "
                           "the robot set (tags <robot>_<tag>).", {"robot": S_, "scenes": S_, "out": S_}, ["robot", "scenes"]),
    "batch_launch": (batch_launch, "Run the program on every scene of a scenes file, one background process each (about an hour "
                     "of wall time per episode); jobs: at most this many at a time; sweep: 'release' (default) or 'v2', the "
                     "opt-in lid sweep variant (giftbox.program.sweep_v2).",
                     {"scenes": S_, "prefix": S_, "video": B_, "jobs": I_, "sweep": S_}, ["scenes", "prefix"]),
    "batch_status": (batch_status, "Running / finished episodes of a batch and each one's last program line.", {"prefix": S_}, ["prefix"]),
    "acceptance_report": (acceptance_report, "Per-episode gates (knot untied, valid, lid cleared, hand clean) and the verdict, "
                          "paired scene by scene with a reference batch.", {"prefix": S_, "ref_prefix": S_}, ["prefix"]),
    "episode_log": (episode_log, "The program's log lines (CAP ...) of one episode.", {"run": S_, "tail": I_, "only_program": B_}, ["run"]),
    "deploy_init": (deploy_init, "Write a deployment config for a robot (adapter: 'sim' for the twin, or 'package.module:Class' "
                    "for your own RobotAdapter; touch: the touch provider, 'sim' (default with the sim adapter), an installed "
                    "provider's name or 'package.module:Class') and an empty deployment state; returns their paths.",
                    {"robot": S_, "adapter": S_, "out_dir": S_, "scene": S_, "touch": S_}, ["robot"]),
    "deploy_steps": (deploy_steps, "The deployment steps in order: inputs, outputs, acceptance check, whether the step moves the "
                     "arm, and (with a config) which steps have passed.", {"config": S_}, []),
    "deploy_run_step": (deploy_run_step, "Run one deployment step through the configured adapter and store its result in the "
                        "deployment state; returns the step's report (ok, metrics, checks, hints, artefacts). Steps that move "
                        "the arm need the operator's go-ahead first.", {"step": S_, "config": S_, "args": O_}, ["step", "config"]),
}


def _reply(id_, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": id_}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n"); sys.stdout.flush()


def handle(msg):
    method, id_, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if id_ is None:                                   # notification (e.g. notifications/initialized)
        return
    if method == "initialize":
        _reply(id_, {"protocolVersion": params.get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                     "serverInfo": {"name": "gyre-ribbon", "version": giftbox.__version__}, "instructions": INSTRUCTIONS})
    elif method == "ping":
        _reply(id_, {})
    elif method == "tools/list":
        _reply(id_, {"tools": [{"name": k, "description": v[1],
                                "inputSchema": {"type": "object", "properties": v[2], "required": v[3]}}
                               for k, v in TOOLS.items()]})
    elif method == "tools/call":
        name = params.get("name"); args = params.get("arguments") or {}
        if name not in TOOLS:
            _reply(id_, error={"code": -32602, "message": f"unknown tool {name}"}); return
        try:
            res = TOOLS[name][0](**args); isErr = isinstance(res, dict) and bool(res.get("error"))
        except Exception as e:
            res, isErr = dict(error=repr(e)[:2000]), True
        _reply(id_, {"content": [{"type": "text", "text": json.dumps(res, indent=1, default=str)}], "isError": isErr})
    else:
        _reply(id_, error={"code": -32601, "message": f"method not found: {method}"})


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            _reply(None, error={"code": -32700, "message": "parse error"}); continue
        handle(msg)


if __name__ == "__main__":
    main()
