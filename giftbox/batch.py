"""Run the program on every scene of a scenes file, each episode in its own process (one CPU core and one EGL context).

usage: gyre-ribbon batch SCENES.jsonl RUN_PREFIX [--video] [-j N]
  runs are named RUN_PREFIX_<scene tag>; logs, videos and CAP_RESULT lines go to GIFTBOX_OUT (default ./out).
  -j N: at most N episodes at a time (default: all at once). The command returns at once: a detached supervisor starts
  the episodes and appends "<pid> <run>" to GIFTBOX_OUT/RUN_PREFIX.pids as each one starts (stop a batch by those
  PIDs, never by a name pattern). Summarize with `gyre-ribbon summary RUN_PREFIX_` or `gyre-ribbon report RUN_PREFIX`.
  VIDEO_CAMS (default gb_close with --video) picks the recorded cameras."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

from giftbox.paths import OUT, module_cmd, subprocess_env


def tags(scenes):
    return [json.loads(l)["tag"] for l in open(scenes) if l.strip()]


def supervise(scenes, prefix, video, jobs):
    """Start the episodes, at most `jobs` alive at a time; returns when the last one has started."""
    OUT.mkdir(parents=True, exist_ok=True)
    env = subprocess_env(**({"VIDEO_CAMS": os.environ.get("VIDEO_CAMS", "gb_close")} if video else {}))
    alive = []
    for tag in tags(scenes):
        while jobs and len(alive) >= jobs:
            alive = [p for p in alive if p.poll() is None]
            time.sleep(5)
        run = f"{prefix}_{tag}"
        with open(OUT / f"{run}.log", "a") as lg:
            p = subprocess.Popen(module_cmd("giftbox.run", scenes, tag, run, "1" if video else "0"), env=env,
                                 stdout=lg, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        alive.append(p)
        with open(OUT / f"{prefix}.pids", "a") as f:
            f.write(f"{p.pid} {run}\n")
    for p in alive:
        p.wait()


def main():
    ap = argparse.ArgumentParser(prog="gyre-ribbon batch", description=__doc__.split("\n")[0])
    ap.add_argument("scenes"); ap.add_argument("prefix")
    ap.add_argument("--video", action="store_true"); ap.add_argument("-j", "--jobs", type=int, default=0)
    ap.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    scenes = str(Path(a.scenes).resolve())
    if a.supervise:
        supervise(scenes, a.prefix, a.video, a.jobs); return
    OUT.mkdir(parents=True, exist_ok=True)
    args = [scenes, a.prefix, "--supervise", "-j", a.jobs] + (["--video"] if a.video else [])
    with open(OUT / f"{a.prefix}.launch.log", "a") as lg:
        p = subprocess.Popen(module_cmd("giftbox.batch", *args), env=subprocess_env(), stdout=lg, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    n = len(tags(scenes))
    print(json.dumps(dict(prefix=a.prefix, episodes=n, jobs=a.jobs or n, supervisor_pid=p.pid,
                          pids_file=str(OUT / f"{a.prefix}.pids"), out=str(OUT))))


if __name__ == "__main__":
    main()
