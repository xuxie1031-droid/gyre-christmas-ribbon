"""Scene setup shared by the runner and the deployment steps: a scene from a scenes file, its settled initial state,
and the twin's configuration for it."""
import json, os, subprocess, time

from giftbox.paths import OUT, INIT_DIR, module_cmd, subprocess_env


def load_scene(scenes, tag):
    return next(json.loads(l) for l in open(scenes) if l.strip() and json.loads(l)["tag"] == tag)


def ensure_init_state(sc, tag):
    """The scene's settled initial state (made here if missing or made for another robot config / scene); None if the
    scene does not settle."""
    init = INIT_DIR / f"init_{sc.get('init_tag', tag)}.npz"          # init_tag: a variant sharing another scene's fp (e.g. colours only)
    args = [f"{k}={v}" for k, v in sc["fp"].items()]
    if init.exists():
        # an initial state holds the robot at its capture configuration: made for another robot config (model, mount,
        # capture, camera) or other scene parameters it would start the arm in the old pose. Remade then (the old file kept)
        import hashlib; import numpy as _np; import giftbox.robots.spec as _robots
        with _np.load(init) as _z:
            _rfp = str(_z["meta_robot_fp"]) if "meta_robot_fp" in _z.files else None
            _ah = str(_z["meta_args_hash"]) if "meta_args_hash" in _z.files else None
        _now_rfp = _robots.fingerprint(_robots.get(sc["fp"].get("robot", _robots.DEFAULT_ROBOT)))
        _now_ah = hashlib.md5("\n".join(sorted(args)).encode()).hexdigest()
        if _rfp is not None and (_rfp != _now_rfp or (_ah is not None and _ah != _now_ah)):
            _old = init.with_name(init.stem + f".stale_{int(time.time())}.npz"); init.rename(_old)
            print("initial state made for another robot config / scene: kept as", _old.name, "- remaking", flush=True)
    if not init.exists():
        init.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(module_cmd("giftbox.scenes.init_state", init, *args), capture_output=True, text=True, env=subprocess_env())
        print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    return init if init.exists() else None


def env_config(sc, run, init, video=False):
    fpd = dict(sc["fp"]); fpd["arena_mb"] = int(os.environ.get("ARENA_MB", "1200"))
    return dict(tag=run, fp=fpd, init_state=str(init), F_rel=sc["F_rel"], untie_beta=sc["untie_beta"], untie_young=sc["untie_young"],
                physics=sc.get("physics"), obs=sc.get("obs"), rand_seed=sc.get("rand_seed", 0),
                video_cams=os.environ.get("VIDEO_CAMS", "fixed_rgb,wrist_rgb,gb_close,gb_side").split(",") if video else [],
                swap_ckpt=str(OUT / f"swapck_{run}.npz"), swap_soft_s=float(os.environ.get("SWAP_SOFT", "0.1")),
                resume=os.environ.get("RESUME") or None,
                replay=os.environ.get("REPLAY") or None, replay_fps=float(os.environ.get("REPLAY_FPS", "30")))
