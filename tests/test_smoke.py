"""Fast checks without simulation (no GPU): the package imports, the command line, the MCP server's protocol, the
deployment step list and the boundary table. Run: python -m pytest tests (or python tests/test_smoke.py)."""
import json, subprocess, sys

PY = [sys.executable, "-m", "giftbox"]


def run(*args, stdin=None):
    r = subprocess.run(PY + list(args), input=stdin, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_imports():
    import importlib
    for m in ["giftbox.cell", "giftbox.program.unbox", "giftbox.perception.any_colour", "giftbox.sim.env",
              "giftbox.robots.spec", "giftbox.scenes.setup", "giftbox.evaluate.acceptance", "giftbox.deploy",
              "giftbox.deploy.cell", "giftbox.deploy.steps", "giftbox.mcp.server", "giftbox.program.sweep_v2"]:
        importlib.import_module(m)


def test_cell_interface():
    from giftbox import cell
    from giftbox.sim.env import GiftEnv
    from giftbox.deploy.cell import AdapterCell
    assert cell.missing(GiftEnv) == [k for k in cell.REQUIRED if k in ("p_cap", "R_cap")]      # instance attributes
    assert cell.missing(AdapterCell) == [k for k in cell.REQUIRED if k in ("p_cap", "R_cap")]


def test_sweep_v2_switch():
    """The lid sweep v2 is opt-in: off by default; on, strands may also go off the front edge."""
    import numpy as np
    from giftbox.program import unbox as U
    assert U.CapParams().sweep_v2 is False and U.CapParams.from_dict({"sweep_v2": True}).sweep_v2 is True
    box = dict(cx=0.0, cy=0.0, L=0.16, W=0.105, top=0.0)
    x = np.linspace(-0.06, 0.06, 200)
    on = np.stack([x, np.full_like(x, -0.04), np.full_like(x, 0.002)], 1)      # a left-right strand near the front edge
    cov = dict(on=on)
    assert U.plan_strands(box, cov, on)[0]["push"] == "+y"                       # release rule: the hinge side
    assert U.plan_strands(box, cov, on, front=True)[0]["push"] == "-y"           # v2: the nearer edge
    assert U.plan_strands(box, cov, on, front=True, alt=1)[0]["push"] == "+y"    # a round without progress: the next one


def test_touch_contract():
    """The touch contract: the reference provider implements it; canvases are checked against PAD_FIELDS; an unknown
    provider name fails with the installed list."""
    import numpy as np
    from giftbox.deploy import touch as T
    assert isinstance(T.SimContactTouch(None), T.TouchProvider)
    pad = dict(contact=True, area=12.0, centroid=np.zeros(2), depth=0.3, force=0.5, shear=np.zeros(2), onset=False,
               slip=False, masked=False, n=3, F_world=np.zeros(3))
    assert T.validate_canvas(dict(left=pad, right=pad)) == []
    assert T.validate_canvas(dict(left=dict(pad, shear=0.0), right={})) != []
    try:
        T.load_provider("no_such_provider"); assert False
    except LookupError as e:
        assert "gyre_ribbon.touch" in str(e)
    try:
        T.load_provider("sim"); assert False                                    # the twin's env is needed
    except ValueError:
        pass


def test_cli():
    assert "commands:" in run("--help")
    assert "| UR5e |" in run("boundary")
    assert json.loads(run("boundary", "not_an_arm"))["validated"] is False


def test_deploy_steps():
    steps = json.loads(run("deploy", "steps"))["steps"]
    assert len(steps) == 21 and steps[-1]["id"] == "first_run"


def test_mcp_protocol():
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "arm_boundary", "arguments": {"robot": "ur5e"}}}]
    out = [json.loads(l) for l in run("mcp", stdin="\n".join(json.dumps(m) for m in msgs) + "\n").splitlines()]
    assert out[0]["result"]["serverInfo"]["name"] == "gyre-ribbon"
    names = {t["name"] for t in out[1]["result"]["tools"]}
    assert {"compat_check", "batch_launch", "deploy_run_step"} <= names
    assert json.loads(out[2]["result"]["content"][0]["text"])["validated"] is True


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
