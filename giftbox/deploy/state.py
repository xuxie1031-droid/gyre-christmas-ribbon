"""The deployment config (what the cell is: adapter, robot, cameras) and the deployment state (what the steps measured
and whether they passed), both JSON files next to each other.

deploy_cfg.json:
  {"robot": "ur5e", "adapter": "sim" | "package.module:Class", "adapter_args": {...},
   "state": "deploy_state.json", "artefacts": "artefacts/", "scene": null | {"scenes": FILE, "tag": TAG}}
deploy_state.json:
  {"steps": {step_id: {"ok": bool, "t": ISO time, "metrics": {...}, "checks": [...], "hints": [...],
                       "artefacts": [...], "result": {...}}}}"""
import datetime, importlib, json
from pathlib import Path

import numpy as np


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


class Config:
    def __init__(self, path):
        self.path = Path(path).resolve(); self.d = json.loads(self.path.read_text())
        self.dir = self.path.parent

    def __getitem__(self, k):
        return self.d[k]

    def get(self, k, default=None):
        return self.d.get(k, default)

    @property
    def state_path(self):
        return self.dir / self.d.get("state", "deploy_state.json")

    @property
    def artefacts(self):
        p = self.dir / self.d.get("artefacts", "artefacts"); p.mkdir(parents=True, exist_ok=True); return p


class State:
    def __init__(self, path):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {"steps": {}}

    def step(self, sid):
        return self.d["steps"].get(sid)

    def passed(self, sid):
        s = self.step(sid); return bool(s and s.get("ok"))

    def put(self, sid, report):
        r = dict(_jsonable(report)); r["t"] = datetime.datetime.now().isoformat(timespec="seconds")
        self.d["steps"][sid] = r
        tmp = self.path.with_suffix(".tmp"); tmp.write_text(json.dumps(self.d, indent=1)); tmp.replace(self.path)
        return r


def load_adapter_class(spec):
    """'sim' or 'package.module:Class'."""
    if spec == "sim":
        from giftbox.deploy.sim_adapter import SimAdapter
        return SimAdapter
    mod, _, cls = spec.partition(":")
    return getattr(importlib.import_module(mod), cls)
