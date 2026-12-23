"""gyre-ribbon deploy: run the deployment steps through a RobotAdapter. Every command prints one JSON object (for agents and
scripts); the results are kept in the deployment state next to the config.

  gyre-ribbon deploy init --robot ur5e --adapter sim|package.module:Class [--touch sim|NAME|package.module:Class]
                          [--dir DIR] [--scene SCENES:TAG]
  gyre-ribbon deploy steps [--config DIR/deploy_cfg.json]
  gyre-ribbon deploy run STEP --config DIR/deploy_cfg.json [--set key=value ...] [--force]
  gyre-ribbon deploy status --config DIR/deploy_cfg.json

adapter "sim" is the twin behind the adapter interface (SimAdapter), on the config's scene (default: the nominal scene
with this robot); each step starts from that scene's initial state. Your own adapter class is constructed with the
config's adapter_args. --touch picks the touch provider (giftbox.deploy.touch; default "sim" with the sim adapter, none
otherwise), constructed with the config's touch_args."""
import argparse, json, sys
from pathlib import Path

import numpy as np

from giftbox.deploy import steps as S
from giftbox.deploy.adapter import Calibration
from giftbox.deploy.state import Config, State, load_adapter_class, _jsonable


class NeedsError(Exception):
    pass


class Context:
    def __init__(self, cfg: Config, state: State, step: S.Step, overrides=None):
        self.cfg = cfg; self.state = state; self.step = step; self.robot = cfg["robot"]; self.over = overrides or {}
        self.artefacts = cfg.artefacts; self.env = None; self._cell = None; self._arm = None
        spec = cfg["adapter"]
        if spec == "sim":
            self.adapter = self._sim_adapter()
        else:
            self.adapter = load_adapter_class(spec)(**cfg.get("adapter_args", {}))

    def _sim_adapter(self):
        from giftbox.paths import SCENES, scenes_file
        from giftbox.scenes.setup import load_scene, ensure_init_state, env_config
        from giftbox.sim.env import GiftEnv
        from giftbox.deploy.sim_adapter import SimAdapter
        sc_cfg = self.cfg.get("scene")
        if sc_cfg:
            sc = load_scene(scenes_file(sc_cfg["scenes"]), sc_cfg["tag"]); tag = sc_cfg["tag"]
        else:
            sc = json.loads(next(l for l in open(SCENES / "nominal10.jsonl") if l.strip()))
            tag = f"deploy_{self.robot}"; sc["tag"] = tag; sc["fp"] = dict(sc["fp"], robot=self.robot)
        init = ensure_init_state(sc, tag)
        if init is None:
            raise RuntimeError("the scene's initial state does not settle")
        self.env = GiftEnv(env_config(sc, f"{tag}_{self.step.id}", init))
        return SimAdapter(self.env)

    def speed(self):
        """The stage's speed scale for a step that moves the arm (--set speed=X overrides). The twin runs at full speed:
        the reduced stage speeds are for a real arm, and simulated time is what costs there."""
        if "speed" in self.over:
            return float(self.over["speed"])
        return 1.0 if self.cfg["adapter"] == "sim" else self.step.speed

    # results of earlier steps
    def result(self, sid):
        st = self.state.step(sid)
        return st["result"] if st and st.get("ok") else None

    def need(self, sid, key=None):
        r = self.result(sid)
        if r is None:
            raise NeedsError(sid)
        return r if key is None else r[key]

    def provided_calibration(self):
        f = getattr(self.adapter, "calibration", None)
        return f() if callable(f) else None

    def arm(self):
        if self._arm is None:
            from giftbox.deploy.kinematics import ArmModel
            self._arm = ArmModel(self.robot, getattr(self.env, "p", None), q0=self.adapter.joint_positions()[0])
        return self._arm

    def calibration(self):
        K = self.need("camera_intrinsics", "K")
        hf = self.need("head_extrinsics", "T_base_fixed"); we = self.need("wrist_handeye")
        tr = self.need("table_and_region")
        tcp = (self.result("pinch_tcp") or {}).get("tcp_offset")
        if tcp is None and self.cfg["adapter"] == "sim":          # the twin's TCP error, as a pinch_tcp step would find it
            tcp = self.provided_calibration().tcp_offset
        return Calibration(K=K, T_base_fixed=(np.asarray(hf[0]), np.asarray(hf[1])),
                           T_mount_wrist=(np.asarray(we["T_mount_wrist"][0]), np.asarray(we["T_mount_wrist"][1])),
                           wrist_mount_body=we["wrist_mount_body"], table_z=tr["table_z"], region_c=tuple(tr["region_c"]),
                           region_r=tr["region_r"], tcp_offset=tcp)

    def touch(self):
        """The config's touch provider (unbound; AdapterCell binds it)."""
        from giftbox.deploy.touch import load_provider
        spec = self.cfg.get("touch") or ("sim" if self.cfg["adapter"] == "sim" else None)
        if spec is None:
            raise NeedsError("a touch provider (gyre-ribbon deploy init --touch NAME|package.module:Class)")
        return load_provider(spec, env=self.env, **self.cfg.get("touch_args", {}))

    def cell(self):
        if self._cell is None:
            from giftbox.deploy.cell import AdapterCell
            self._cell = AdapterCell(self.adapter, self.robot, self.calibration(), self.touch(),
                                     fp=getattr(self.env, "p", None))
        return self._cell

    def program_env(self):
        """The cell as the program sees it: the robot base frame (in the twin the base may sit off the world origin)."""
        cell = self.cell(); p = getattr(self.env, "p", None)
        if p is not None and (p.base_x or p.base_y or p.base_yaw_deg or p.box_yaw_deg):
            from giftbox.program.frames import Frame, FrameEnv
            from giftbox.sim.scene import robot_base
            return FrameEnv(cell, Frame(*robot_base(p)))
        return cell

    def fixed_view(self):
        from giftbox.deploy.cell import CalibratedCamera, JointState
        K = self.need("camera_intrinsics", "K"); hf = self.need("head_extrinsics", "T_base_fixed")
        cam = CalibratedCamera("fixed", "fixed_rgb", K["fixed"], None, T_base=(np.asarray(hf[0]), np.asarray(hf[1])))
        rgb, dep, _ = self.adapter.cameras()["fixed"].grab(); q, t = self.adapter.joint_positions()
        return cam, JointState(q, t), rgb, dep


def cmd_init(a):
    d = Path(a.dir or f"deploy_{a.robot}").resolve(); d.mkdir(parents=True, exist_ok=True)
    cfg = dict(robot=a.robot, adapter=a.adapter, adapter_args={}, touch=a.touch or ("sim" if a.adapter == "sim" else None),
               touch_args={}, state="deploy_state.json", artefacts="artefacts")
    if a.scene:
        f, _, t = a.scene.rpartition(":"); cfg["scene"] = dict(scenes=f, tag=t)
    (d / "deploy_cfg.json").write_text(json.dumps(cfg, indent=1))
    if not (d / "deploy_state.json").exists():
        (d / "deploy_state.json").write_text(json.dumps({"steps": {}}, indent=1))
    return dict(config=str(d / "deploy_cfg.json"), state=str(d / "deploy_state.json"), steps=[s.id for s in S.STEPS],
                next="gyre-ribbon deploy run camera_intrinsics --config " + str(d / "deploy_cfg.json"))


def cmd_steps(a):
    st = State(Config(a.config).state_path) if a.config else None
    return dict(steps=S.describe(st))


def cmd_status(a):
    cfg = Config(a.config); st = State(cfg.state_path)
    rows = {s.id: ("passed" if st.passed(s.id) else ("failed" if st.step(s.id) else ("planned" if s.fn is None else "to do")))
            for s in S.STEPS}
    nxt = next((s.id for s in S.STEPS if s.fn is not None and not st.passed(s.id)), None)
    return dict(robot=cfg["robot"], adapter=cfg["adapter"], steps=rows, next=nxt)


def cmd_run(a):
    cfg = Config(a.config); st = State(cfg.state_path)
    if a.step not in S.BY_ID:
        return dict(ok=False, error=f"unknown step {a.step}", steps=[s.id for s in S.STEPS])
    step = S.BY_ID[a.step]
    if step.fn is None:
        return dict(ok=False, step=step.id, status="planned", acceptance=step.acceptance,
                    hints=["not in this release: measure it by hand or provide it through the adapter"])
    missing = [n for n in step.needs if not st.passed(n)]
    if missing and not a.force:
        return dict(ok=False, step=step.id, error="earlier steps have not passed", needs=missing)
    over = dict(kv.split("=", 1) for kv in a.set)
    try:
        ctx = Context(cfg, st, step, over)
        rep = step.fn(ctx)
    except NeedsError as e:
        return dict(ok=False, step=step.id, error=f"needs {e}")
    rep["step"] = step.id; rep["adapter"] = cfg["adapter"]
    if cfg["adapter"] == "sim":
        rep.setdefault("hints", []).append("adapter 'sim': the twin behind the adapter interface, not a real robot")
    return st.put(step.id, rep) | {"step": step.id}


def main():
    ap = argparse.ArgumentParser(prog="gyre-ribbon deploy", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--robot", required=True); p.add_argument("--adapter", default="sim")
    p.add_argument("--touch")
    p.add_argument("--dir"); p.add_argument("--scene")
    p = sub.add_parser("steps"); p.add_argument("--config")
    p = sub.add_parser("status"); p.add_argument("--config", required=True)
    p = sub.add_parser("run"); p.add_argument("step"); p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[]); p.add_argument("--force", action="store_true")
    a = ap.parse_args()
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):          # stdout carries only the JSON result (agents parse it)
        out = dict(init=cmd_init, steps=cmd_steps, status=cmd_status, run=cmd_run)[a.cmd](a)
    print(json.dumps(_jsonable(out), indent=1, default=str))


if __name__ == "__main__":
    main()
