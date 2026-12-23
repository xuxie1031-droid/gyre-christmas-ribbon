"""Run the code-as-policy program on one scene.

usage: gyre-ribbon run SCENES.jsonl TAG [RUN] [video 0/1]
  SCENES.jsonl  scenes file (gyre-ribbon scenes); TAG picks the line, RUN names the outputs (default TAG)
env: GIFTBOX_OUT (logs, videos, checkpoints; default ./out), GIFTBOX_INIT_DIR (settled initial states init_<TAG>.npz,
     default GIFTBOX_OUT; made here with gyre-ribbon init-state if missing), VIDEO_CAMS, SWAP_SOFT, ARENA_MB, CKPT,
     STOP_AFTER, RESUME, GIFTBOX_VIA_ADAPTER (1: run through giftbox.deploy.AdapterCell over SimAdapter), TOUCH (with GIFTBOX_VIA_ADAPTER: the touch provider, sim (default), an installed NAME or package.module:Class; the twin then runs on that provider's canvas), FLIP_LID (1: open the lid at the end, not part of the task), SWEEP (v2: the opt-in lid sweep variant, giftbox.program.sweep_v2), REPLAY (npz path: record the episode for offline rendering, see sim/replay.py), REPLAY_FPS.
     Prints "CAP (t, ...)" lines, each followed by "TIME sim_t wall_s cpu_s step" (cost per program step), and one
     CAP_RESULT json line (see gyre-ribbon summary)."""
import os, sys, json, time
os.environ.setdefault("MUJOCO_GL", "egl")
from giftbox.paths import OUT
OUT.mkdir(parents=True, exist_ok=True)
from giftbox.sim.env import GiftEnv
import giftbox.program.unbox as program
from giftbox.scenes.setup import load_scene, ensure_init_state, env_config

scenes, tag = sys.argv[1], sys.argv[2]
run = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] not in ("0", "1") else tag
video = sys.argv[-1] == "1" and len(sys.argv) > 3
sc = load_scene(scenes, tag)
init = ensure_init_state(sc, tag)
if init is None:
    print("CAP_RESULT", json.dumps(dict(valid=False, error="initial state not stable", tag=tag)), flush=True)
    sys.exit(1)
cfg = env_config(sc, run, init, video)

env = GiftEnv(cfg)
penv = env                                   # what the program talks to: the robot base frame
acell = None
if os.environ.get("GIFTBOX_VIA_ADAPTER") == "1":
    # the deployment path: the program on AdapterCell (IK planning, calibrated cameras, self-filter) over the twin
    from giftbox.deploy.sim_adapter import SimAdapter
    from giftbox.deploy.cell import AdapterCell
    from giftbox.deploy.touch import load_provider
    _sad = SimAdapter(env)
    penv = acell = AdapterCell(_sad, env.p.robot, _sad.factory_calibration(), load_provider(os.environ.get("TOUCH", "sim"), env=env),
                               fp=env.p)
if env.p.base_x or env.p.base_y or env.p.base_yaw_deg or env.p.box_yaw_deg:
    from giftbox.program.frames import Frame, FrameEnv
    from giftbox.sim.scene import robot_base                # the base pose in the simulator world (cell turned: box_yaw_deg)
    penv = FrameEnv(penv, Frame(*robot_base(env.p)))
T0 = time.time()
def log(x):
    x = tuple(x); print("CAP", (round(float(env.d.time), 2),) + x, flush=True)
    print("TIME", round(float(env.d.time), 2), round(time.time() - T0, 1), round(time.process_time(), 1), x[0], flush=True)
log(("scene", tag, "groups", sc.get("groups", []), "scale", sc.get("scale"), "percept", os.environ.get("PERCEPT", sc.get("percept", "hsv"))))
ok = False
params = program.CapParams.from_dict(sc.get("policy"))
if os.environ.get("SWEEP") == "v2":           # the opt-in lid sweep variant (giftbox.program.sweep_v2)
    import dataclasses
    params = dataclasses.replace(params, sweep_v2=True)
robot_policy = getattr(getattr(env, "spec", None), "policy", None)
if robot_policy:                             # the arm's program adaptations (deltas on the scene's draw, validated in sim)
    import dataclasses
    params = dataclasses.replace(params, **{k: getattr(params, k) + v for k, v in robot_policy.items()})
    log(("robot_policy", robot_policy))
try:
    ok = program.unbox(penv, log, ckpt=os.environ.get("CKPT"), stop_after=os.environ.get("STOP_AFTER"),
                           params=params,
                           percept=os.environ.get("PERCEPT", sc.get("percept", "hsv")), flip=os.environ.get("FLIP_LID") == "1")
except Exception as e:
    import traceback; traceback.print_exc(); log(("exception", repr(e)[:200]))
res = env.finish(str(OUT) if video else None, run)
res["program_ok"] = ok; res["events"] = env.events; res["scene"] = tag
if acell is not None:
    res["via_adapter"] = True; res["adapter_events"] = acell.events; res["touch_provider"] = acell.touch_provider.status()
print("CAP_RESULT", json.dumps(res, default=str), flush=True)
