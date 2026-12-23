"""giftbox command line. Each subcommand runs one module's own command line (see `giftbox <command> --help` or the
module's docstring); scene files may be given by name from the package's scene sets (giftbox/scenes/data)."""
import runpy, sys

from giftbox.paths import scenes_file

# command: (module, summary, fixed leading arguments, index of a scenes-file argument or None)
COMMANDS = {
    "check":      ("giftbox.evaluate.compat", "static and kinematic gates for an arm, before any task simulation", [], None),
    "calibrate":  ("giftbox.robots.spec", "build an arm from its robot config and calibrate its capture pose", [], None),
    "scenes":     ("giftbox.scenes.make", "sample randomized scenes into a scenes file", [], None),
    "init-state": ("giftbox.scenes.init_state", "settle one scene and cache its initial state", [], None),
    "run":        ("giftbox.run", "run the program on one scene", [], 0),
    "batch":      ("giftbox.batch", "run the program on every scene of a scenes file, one process each", [], 0),
    "prepare":    ("giftbox.evaluate.acceptance", "copy a scenes file with your arm set", ["prepare"], 1),
    "report":     ("giftbox.evaluate.acceptance", "per-episode gates and the verdict, paired with the reference", ["report"], None),
    "summary":    ("giftbox.evaluate.summary", "one row per run", [], None),
    "perception": ("giftbox.evaluate.perception_check", "perception only, on one scene", [], 0),
    "video":      ("giftbox.evaluate.review_video", "review video of runs (needs ffmpeg)", [], None),
    "boundary":   ("giftbox.evaluate.boundary", "the validated box envelope of the listed arms (simulation)", [], None),
    "deploy":     ("giftbox.deploy.cli", "deployment steps through a RobotAdapter (JSON reports, for agents and scripts)", [], None),
    "mcp":        ("giftbox.mcp.server", "MCP server on stdio, for any MCP client", [], None),
}


def usage():
    w = max(map(len, COMMANDS))
    return "usage: gyre-ribbon <command> [args]\n\ncommands:\n" + "\n".join(f"  {k:<{w}}  {v[1]}" for k, v in COMMANDS.items())


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage()); return
    if argv[0] in ("-V", "--version"):
        import giftbox; print(giftbox.__version__); return
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        sys.exit(f"giftbox: unknown command {cmd!r}\n\n{usage()}")
    module, _, lead, si = COMMANDS[cmd]
    if si is not None and len(rest) > si and not rest[si].startswith("-"):
        rest[si] = str(scenes_file(rest[si]))
    sys.argv = [f"giftbox {cmd}"] + lead + rest
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
