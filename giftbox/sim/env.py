"""Gift-box environment for code-as-policy programs.

The program sees only what the real cell gives it:
  views()/look()  RGB-D from `fixed_rgb` and `wrist_rgb` + camera poses (perception lives in perception/colour.py)
  touch()         per-pad touch as a tactile-image canvas (contact, area, centroid, depth, force, shear,
                  onset, slip). Here it is computed from the simulator's pad contacts; a real cell needs a deployable
                  touch provider (giftbox.deploy.touch). Frames in the release window (pads switching to compliant contact; the coarse
                  ribbon mesh relaxes into the pad for ~0.4 s, a known sim artifact) are flagged masked=True.
  hand_force()    wrist force sensor: force of the environment on the hand (UR e-series built-in F/T), program tares it
  move/hold/grasp/release/push_mode   robot primitives (pad contact scheduling is a controller detail, see sim.robot)
  pose / pinch()  the commanded TCP pose and pinch point as the program believes them (TCP calibration offset applied)
Domain randomization (scenes.randomize.py): cfg["obs"] corrupts what the program senses (camera calibration, image noise,
touch, F/T, TCP offset) and sets lighting / colours; cfg["physics"] scales pad friction (knot tension and the untied
twin come in as F_rel / untie_*). Without them the environment is the nominal one, bit for bit.
  prepare_flip()  sim-only hook (static lid slab -> continuous paperboard lid); a no-op on the real robot.
Everything else (knot release on tension, the untied-ribbon twin model, penetration and self-crossing checks, truth
metrics) is the simulator's business and is never read by the program."""
import os, time, dataclasses
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as R, Slerp
from giftbox.sim.robot import Robot, hand_front_extent
import giftbox.robots.spec as robots
from giftbox.sim.scene import FP, GiftBox, TABLETOP_Z
from giftbox.sim.penetration import PenCheck, for_giftbox
from giftbox.sim.phase_switch import transfer_state
from giftbox.sim.ribbon_geom import analyse
from giftbox.sim.camera import Cam
import giftbox.scenes.randomize as DR

SQUEEZE_MM = 1.0        # grasp squeeze through the grip face up to this depth is counted apart (accepted), see grip_viol

SEG = 0.05            # primitives run in segments of this length so the simulator can service model swaps between them


class GiftEnv:
    def __init__(self, cfg):
        self.cfg = cfg
        p = FP(**cfg.get("fp", {})); self.p = p
        xR = {"rest_relax_parts": cfg.get("untie_parts", "tailA,loopA,band,loopB,tailB")}
        pR = dataclasses.replace(p, rest_loop_beta=cfg.get("untie_beta", 0.3), r_yield_bend=cfg.get("untie_yield", 1.0),
                                 r_young=cfg.get("untie_young", 6.7e8), r_thick=cfg.get("untie_thick", 3e-5), **xR)
        tag = f"{cfg.get('tag', 'env')}_{os.getpid()}"
        self.gb = GiftBox(p, tag=tag + "_a"); self.gbR = GiftBox(pR, tag=tag + "_r")
        self.gb2 = GiftBox(dataclasses.replace(pR, lid_static=False), tag=tag + "_2")
        self.obs_dr = cfg.get("obs") or None; phys = cfg.get("physics") or None
        if self.obs_dr or phys:
            for g_ in (self.gb, self.gbR, self.gb2):
                DR.apply_model(g_.m, self.obs_dr, phys, fp=p)
        self.rng = np.random.default_rng(cfg.get("rand_seed", 0))       # sensor noise draws (not the policy's)
        o = self.obs_dr
        self.cam_err = {"fixed": DR.CamError(o["fixed_cam_pos_mm"], o["fixed_cam_rot_deg"], o["focal_err"], o["pp_err_px"]),
                        "wrist": DR.CamError(o["wrist_cam_pos_mm"], o["wrist_cam_rot_deg"], o["focal_err"], o["pp_err_px"])} if o else {}
        self.img_noise = DR.ImageNoise(o, self.rng) if o else None
        self.touch_noise = DR.TouchNoise(o, self.rng) if o else None
        self.tcp = np.array([o["tcp_xy_mm"][0], o["tcp_xy_mm"][1], o["tcp_z_mm"]]) * 1e-3 if o else None
        self.m = self.gb.m; self.d = mujoco.MjData(self.m)
        self.spec = robots.get(p.robot)
        robots.capture_reset(self.m, self.d, self.spec)
        z = np.load(cfg["init_state"])
        self.d.qpos[:] = z["qpos"]; self.d.qvel[:] = z["qvel"]
        if np.asarray(self.d.plastic).size:
            self.d.plastic[:] = z["plastic"]
        self.d.time = 0.0; mujoco.mj_forward(self.m, self.d)
        cams = tuple(cfg.get("video_cams", ()))
        self.rb = Robot(self.m, self.d, cams=cams, res=(360, 640), branch_free=True, grip_overdrive=1.15, hard_pads=True,
                        pad_solref=(0.002, 1.0), spec=self.spec)
        self.p_cap = self.rb.target_p.copy() - (self.tcp if self.tcp is not None else 0.0); self.R_cap = self.rb.R_cap.copy()
        self.stage = "tied"            # tied -> untied (twin model) -> flip (flex lid)
        self.knot = dict(armed=False, released=False, t=None, f=None, f_rest=0.0, fmax=0.0)
        self.pc = for_giftbox(self.m, self.d, p, self.gb.cz); self.pcs = []
        r0 = self.pc.check(self.d)
        self.events = [("initial_state", "violations", PenCheck.violated(r0))]
        self.selfx = dict(max=0, first=None, last=None)
        self.release_win = None        # [t0, t1] of the current/last release window
        self.release_wins = []
        # ribbon inside a gripper pad, by kind: release window (accepted sim artifact); grasp squeeze (pads closed hard on
        # the strip, <= SQUEEZE_MM through the grip face: accepted, a silicone pad gives that much); everything else
        self.grip_viol = {"in_release_window": [0, 0.0], "grasp_squeeze": [0, 0.0], "outside": [0, 0.0], "outside_first": None,
                          "intervals": []}
        self._gv_open = False
        self._stroke_hard = False         # hard pads for a sweep stroke, not a grasp (no squeeze to accept)
        self._cams = None; self._touch_prev = {}
        self.rb.step_cb = self._cb
        self.replay = None                  # replay recording for offline rendering (read-only, sim/replay.py)
        if cfg.get("replay"):
            from giftbox.sim.replay import ReplayRecorder
            self.replay = ReplayRecorder(cfg["replay"], cfg.get("replay_fps", 30.0), meta=dict(fp=cfg.get("fp", {})))
        self.props = dict(n=0, min_robot_dist_mm=None, robot_contacts=0, ribbon_contacts=0) if p.props else None
        self._props_ids = {}
        self._ccd = [0, 0, 0]               # IPC "CCD stalled" warnings: total, total at the previous step, consecutive steps
        mujoco.set_mju_user_warning(self._on_warning)
        if cfg.get("resume"):
            self._resume(cfg["resume"])
        self.t_wall = time.time()

    # ---------------------------------------------------------------- simulator internals
    def _on_warning(self, msg):
        print(f"WARNING: {msg}\n", flush=True)          # as MuJoCo's own handler prints it
        if "CCD stalled" in msg:
            self._ccd[0] += 1

    def _stall_soften(self, t):
        """IPC stall recovery. A step whose collision check (CCD) finds no feasible advance leaves the ribbon where it was
        while the hand moves on, and once that happens with the near-rigid pad contact it repeats every step (2000-2600
        steps at ~1.5 s each on dra_s4 / dra_s8, until the flip's model swap) while the hand drives into the frozen
        ribbon. Switching the pads to the release's compliant contact ended pile stalls within 3-15 steps (from the
        stall states of dra_s5 / dra_s8; the ribbon sinks up to ~4 mm into the pad for 0.05-0.2 s and comes back out)
        and dra_s4's side-face snag in ~85 steps (3.8 mm). A fresh MjData with the same state did not end a pile stall."""
        if self.rb.pads_hard and self.cfg.get("stall_soften", True):
            self.rb.set_pads_hard(False, soft=((0.02, 1.0), (0.9, 0.95, 0.002)))
            self.events.append(("stall_pads_soft", round(t, 4)))
            print(f"STALL_PADS_SOFT t={t:.4f}", flush=True)

    def _cb(self, r):
        d = r.d
        if self.replay is not None:
            self.replay.step(r.m, d)
        if self.props is not None and r._n % 50 == 0:
            self._props_check(r.m, d)
        c = self._ccd                                        # 3 consecutive steps with a CCD stall: compliant pads
        c[2] = c[2] + 1 if c[0] > c[1] else 0; c[1] = c[0]
        if c[2] >= 3:
            c[2] = 0; self._stall_soften(float(d.time))
        if getattr(self, "_clamp_until", -1) > d.time:
            # soft start of the untied twin: its relaxed rest shape unfolds the knot's hairpins at once; limit ribbon
            # vertex speed briefly so the unfolding cannot explode the contact/IPC problem
            if getattr(self, "_rdof_m", None) is not r.m:
                va, vn = r.m.flex_vertadr[self.gb.fid], r.m.flex_vertnum[self.gb.fid]
                dof = np.array([r.m.jnt_dofadr[r.m.body_jntadr[r.m.flex_vertbodyid[va + i]]] for i in range(vn)])
                self._rdof = (dof[:, None] + np.arange(3)[None, :]).ravel(); self._rdof_m = r.m
            v = d.qvel[self._rdof].reshape(-1, 3); sp = np.linalg.norm(v, axis=1)
            vmax = self.cfg.get("swap_vmax", 0.3)
            if sp.max() > vmax:
                d.qvel[self._rdof] = (v * np.minimum(1.0, vmax / np.maximum(sp, 1e-12))[:, None]).ravel()
        if r._n % 50 == 0:
            res_ = self.pc.check(d).get("gripper"); outside = False
            if res_ and (res_["n_vert"] or res_["n_thread"]):
                t_ = float(d.time)
                inwin = any(w[0] <= t_ <= (w[1] if w[1] is not None else w[0] + 1.5) for w in self.release_wins)
                key = "in_release_window" if inwin else ("grasp_squeeze" if self._grasp_squeeze(d, res_) else "outside")
                self.grip_viol[key][0] += 1; self.grip_viol[key][1] = max(self.grip_viol[key][1], res_["depth_mm"])
                if key == "outside":
                    outside = True
                    if self.grip_viol["outside_first"] is None:
                        self.grip_viol["outside_first"] = round(t_, 2)
                    iv = self.grip_viol["intervals"]           # [t_start, t_end, max depth mm] of consecutive checks
                    if self._gv_open:
                        iv[-1][1] = round(t_, 2); iv[-1][2] = max(iv[-1][2], round(res_["depth_mm"], 2))
                    else:
                        iv.append([round(t_, 2), round(t_, 2), round(res_["depth_mm"], 2)])
            self._gv_open = outside
        if r._n % 500 == 0:
            f_ = mujoco.mj_name2id(r.m, mujoco.mjtObj.mjOBJ_FLEX, "rib")
            ea, en = r.m.flex_elemdataadr[f_], r.m.flex_elemnum[f_]
            T = r.m.flex_elem[ea:ea + 3 * en].reshape(-1, 3).astype(int)
            X = d.flexvert_xpos[r.m.flex_vertadr[f_]:r.m.flex_vertadr[f_] + r.m.flex_vertnum[f_]].copy()
            a = analyse(X, T); self.selfx["last"] = a["n_cross"]
            self.selfx["max"] = max(self.selfx["max"], a["n_cross"])
            if a["n_cross"] and self.selfx["first"] is None:
                self.selfx["first"] = round(float(d.time), 2)
        if self.stage == "tied" and r._n % 10 == 0 and not self.knot["released"]:
            f = self.gb.eq_force(d, self.gb.tailB_eq)
            if not self.knot["armed"]:
                self.knot["f_rest"] = max(self.knot["f_rest"], f)
            else:
                self.knot["fmax"] = max(self.knot["fmax"], f)
                if f > self.knot["f_rest"] + self.cfg.get("F_rel", 0.08):
                    self.gb.release_knot(d); self.knot.update(released=True, t=round(float(d.time), 2), f=round(f, 3))
        if self.release_win is not None and self.release_win[1] is None and r._n % 10 == 0:
            if d.time - self.release_win[0] > 1.5 or self._pad_contacts() == 0:
                self.release_win[1] = round(float(d.time), 3)

    def _props_check(self, m, d):
        """Table props are scenery: the robot and the ribbon must stay off them. Evaluation only (logged in the result):
        nearest robot geom to any prop's convex hull, and contacts of the robot or the ribbon with a prop."""
        ids = self._props_ids.get(id(m))
        if ids is None:
            def moving(b):
                while b > 0:
                    if m.body_dofnum[b] > 0:
                        return True
                    b = m.body_parentid[b]
                return False
            names = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
            robot = [g for g in range(m.ngeom) if moving(m.geom_bodyid[g]) and not names[g].startswith(("rib", "lid", "gb_"))]
            props = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("prop") and m.geom(g).name.endswith("_col")]
            ids = self._props_ids[id(m)] = (robot, props, set(props))
            self.props["n"] = len(props)
        robot, props, pset = ids
        dmin = self.props["min_robot_dist_mm"]
        for gp in props:
            for g in robot:
                dist = mujoco.mj_geomDistance(m, d, g, gp, 0.05, None) * 1e3
                if dmin is None or dist < dmin:
                    dmin = dist
        self.props["min_robot_dist_mm"] = round(float(dmin), 2) if dmin is not None else None
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom[0] in pset or c.geom[1] in pset:
                if c.flex[0] >= 0 or c.flex[1] >= 0:
                    self.props["ribbon_contacts"] += 1
                else:
                    self.props["robot_contacts"] += 1

    def _watchdog(self):
        """End the episode if the simulation stops advancing: an infeasible IPC state makes every step fail its CCD
        ("CCD stalled ... advanced 0.000") and the episode would run for days. Measured in this process's CPU time, so
        a paused (SIGSTOP) or crowded process is not taken for a stalled one. Normal: 0.5 s simulated in ~1 CPU-min."""
        t, w = float(self.d.time), time.process_time()
        if not hasattr(self, "_wd") or t - self._wd[0] >= 0.5:
            self._wd = (t, w)
        elif w - self._wd[1] > self.cfg.get("stall_cpu_s", 1800):
            self.events.append(("sim_stall", round(t, 3), "cpu_s", round(w - self._wd[1])))
            raise RuntimeError(f"simulation stalled: less than 0.5 s simulated in {w - self._wd[1]:.0f} s of CPU time (t = {t:.3f})")

    def _service(self):
        self._watchdog()
        if self.stage == "tied" and self.knot["released"]:
            # untied ribbon: continue on the twin model (loops keep 30 % of their curl, organza stiffness, elastic)
            gb, gbR = self.gb, self.gbR
            ea = gb.m.flex_edgeadr[gb.fid]; en = gb.m.flex_edgenum[gb.fid]
            sec = gb.m.flex_edge[ea:ea + en] // self.p.r_nw
            lsec = set(range(gb.ranges["loopA"][0], gb.ranges["loopA"][1] + 1)) | set(range(gb.ranges["loopB"][0], gb.ranges["loopB"][1] + 1))
            pa = int(gb.m.flex_plasticadr[gb.fid])
            zero = [pa + e for e in range(en) if sec[e, 0] in lsec or sec[e, 1] in lsec] if pa >= 0 else None
            self._swap(gbR, zero)
            self.stage = "untied"
            self._clamp_until = float(self.d.time) + self.cfg.get("swap_soft_s", 0.1)
            self.events.append(("knot_released", self.knot["t"], "tension_N", self.knot["f"]))

    def _save_state(self, path):
        d = self.d
        np.savez(path, qpos=d.qpos.copy(), qvel=d.qvel.copy(), act=d.act.copy(), ctrl=d.ctrl.copy(), plastic=np.asarray(d.plastic).copy(),
                 eq_active=d.eq_active.copy(), time=d.time, qacc_warmstart=d.qacc_warmstart.copy(), rq=self.rb.q.copy(),
                 target_p=self.rb.target_p.copy(), target_R=self.rb.target_R.copy(), grip_ctrl=self.rb.grip_ctrl, swapped=False,
                 pads_hard=self.rb.pads_hard)

    def checkpoint(self, path):
        d = self.d
        np.savez(path, qpos=d.qpos.copy(), qvel=d.qvel.copy(), act=d.act.copy(), ctrl=d.ctrl.copy(), plastic=np.asarray(d.plastic).copy(),
                 eq_active=d.eq_active.copy(), time=d.time, qacc_warmstart=d.qacc_warmstart.copy(), rq=self.rb.q.copy(),
                 target_p=self.rb.target_p.copy(), target_R=self.rb.target_R.copy(), grip_ctrl=self.rb.grip_ctrl,
                 stage=self.stage, knot_t=self.knot["t"] or -1.0, knot_f=self.knot["f"] or -1.0, lift=self.rb._lift)
        self.events.append(("checkpoint", round(float(d.time), 2), path))

    def _resume(self, path):
        """Continue from a checkpoint taken in the untied stage (twin model)."""
        z = np.load(path)
        assert str(z["stage"]) == "untied"
        dN = mujoco.MjData(self.gbR.m)
        for k in ("qpos", "qvel", "act", "ctrl", "eq_active", "qacc_warmstart"):
            getattr(dN, k)[:] = z[k]
        if np.asarray(dN.plastic).size:
            dN.plastic[:] = z["plastic"]
        dN.time = float(z["time"])
        self.rb.rebind(self.gbR.m, dN, hard_pads=False, pad_solref=(0.002, 1.0))
        self.gb, self.m, self.d = self.gbR, self.gbR.m, dN
        mujoco.mj_forward(self.m, self.d)
        self.rb.q = z["rq"].copy(); self.rb.target_p = z["target_p"].copy(); self.rb.target_R = z["target_R"].copy()
        self.rb._lift = float(z["lift"]) if "lift" in z.files else 0.0
        gc = float(z["grip_ctrl"]); sp = self.rb.spec       # back to the program's grip fraction (sim.robot._set_grip inverted)
        if sp.grip == "2f85":
            self.rb._set_grip(1 - gc / 255)
        else:                                               # was 1 - gc/255 for every gripper: opened a closed SO-101 jaw
            self.rb._set_grip(gc / (sp.open_ctrl * sp.open_scale) if sp.open_ctrl * sp.open_scale else 1.0)
        self.stage = "untied"; self.knot.update(released=True, armed=True, t=float(z["knot_t"]), f=float(z["knot_f"]))
        self.pc = for_giftbox(self.m, self.d, self.p, self.gb.cz); self._cams = None
        self.events.append(("resumed", path, round(float(self.d.time), 2)))

    def _swap(self, gbN, zero=None, hard=None):
        if self.cfg.get("swap_ckpt") and gbN is self.gbR:
            self._save_state(self.cfg["swap_ckpt"])
        dN = mujoco.MjData(gbN.m)
        transfer_state(self.m, self.d, gbN.m, dN, zero_plastic_edges=zero)
        hard = self.rb.pads_hard if hard is None else hard
        self.rb.rebind(gbN.m, dN, hard_pads=hard, pad_solref=(0.002, 1.0))
        self.pcs.append(self.pc)
        self.gb, self.m, self.d = gbN, gbN.m, dN
        self.pc = for_giftbox(self.m, self.d, self.p, gbN.cz)
        self.events.append(("model_swap", round(float(self.d.time), 3), "violations", PenCheck.violated(self.pc.check(self.d))))
        self._cams = None

    def _grasp_squeeze(self, d, res_, tol=2e-4):
        """Pads closed hard on the strip and every ribbon vertex inside a pad within SQUEEZE_MM of that pad's grip face."""
        if not self.rb.pads_hard or self._stroke_hard or res_["depth_mm"] > SQUEEZE_MM:
            return False
        m = self.m; f = self.gb.fid; va, vn = m.flex_vertadr[f], m.flex_vertnum[f]
        X = d.flexvert_xpos[va:va + vn]; pads = self.rb.pad_geoms
        cen = {s: np.mean([d.geom_xpos[g] for g in pads[s]], axis=0) for s in pads}
        n_in = 0
        for s, o in (("left", "right"), ("right", "left")):
            to = cen[o] - cen[s]; to /= max(np.linalg.norm(to), 1e-12)
            for g in pads[s]:
                Rm = d.geom_xmat[g].reshape(3, 3); sz = m.geom_size[g]; P = (X - d.geom_xpos[g]) @ Rm
                ins = np.all(np.abs(P) < sz - tol, axis=1)
                if not ins.any():
                    continue
                dep = sz - np.abs(P[ins]); ax = np.argmin(dep, axis=1)
                nrm = (np.sign(P[ins][np.arange(len(ax)), ax])[:, None] * Rm.T[ax])          # outward normal of the nearest face
                if np.any(nrm @ to < 0.7):                                                  # nearest face is not the grip face
                    return False
                n_in += int(ins.sum())
        return n_in > 0 or res_["n_vert"] == 0

    def _pad_contacts(self):
        pads = set(self.rb.pad_geoms["left"] + self.rb.pad_geoms["right"]); n = 0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if (c.geom[0] in pads and c.flex[1] >= 0) or (c.geom[1] in pads and c.flex[0] >= 0):
                n += 1
        return n

    # ---------------------------------------------------------------- robot primitives
    @property
    def pose(self):
        """Commanded TCP pose as the program knows it (the hand really is `tcp` off it)."""
        p = self.rb.target_p.copy()
        return (p - self.tcp if self.tcp is not None else p), self.rb.target_R.copy()

    def time(self):
        """The cell's clock (s): simulated time."""
        return float(self.d.time)

    def pinch(self):
        p = self.rb.pinch()
        return p - self.tcp if self.tcp is not None else p

    def move(self, p, Rm=None, dur=1.0, grip=None):
        if self.tcp is not None:
            p = np.asarray(p) + self.tcp
        p0 = self.rb.target_p.copy(); R0 = self.rb.target_R.copy(); Rm = R0 if Rm is None else Rm
        n = max(1, int(round(dur / SEG)))
        sl = Slerp([0, 1], R.from_matrix(np.stack([R0, Rm])))
        if grip is not None:
            self.rb._set_grip(grip)
        for k in range(1, n + 1):
            a = k / n
            self.rb.move(p0 + a * (np.asarray(p) - p0), sl([a]).as_matrix()[0], dur / n)
            self._service()

    def hold(self, dur, grip=None):
        for _ in range(max(1, int(round(dur / SEG)))):
            self.rb.hold(SEG, grip=grip); self._service()

    def grasp(self, ramp=1.0, g0=0.45):
        """Close on a thin strip: hard pad contact (lets the squeeze reach ~1 mg vertices), gradual close."""
        if getattr(self.spec, "settle_before_grasp", False):      # imported arms: arrive first (see RobotSpec)
            self.events.append(("settle", round(float(self.d.time), 3), round(self._settle(), 3)))
        self.rb.set_pads_hard(True)
        for g in np.linspace(g0, 0.0, 11)[1:-1]:
            self.hold(ramp / 10, grip=float(g))
        self.hold(1.0, grip=0.0)
        self.knot["armed"] = True

    def _settle(self, tol=0.001, max_s=0.6):
        t = 0.0
        while t < max_s and np.linalg.norm(self.rb.pinch() - self.rb.cmd_p()) > tol:
            self.hold(0.05); t += 0.05
        return t

    def release(self):
        """Open: first with the grasp contact (no sinking while the pads still squeeze), then compliant pad contact so a
        wrapped strip can slide off. The following ~0.4 s is the masked release window (see module doc)."""
        self.hold(0.15, grip=1.0)
        self._release_contact()
        self.hold(0.35, grip=1.0)

    def _release_contact(self):
        """Compliant pad contact for the release and the start of the masked release window."""
        self.rb.set_pads_hard(False, soft=((0.02, 1.0), (0.9, 0.95, 0.002)))
        self.release_win = [round(float(self.d.time), 3), None]; self.release_wins.append(self.release_win)
        self.events.append(("release", self.release_win[0]))

    def push_mode(self, hard=False):
        """Fingertip pushing (sweeps): the model's pad contact. hard=True, for a stroke (push, back-off and lift): the
        grasp's near-rigid pad contact. A strand still wrapped round the box walls piles up against the leading pad
        and presses on it with 1-2 N through ~1 mg vertices; the model's soft pad contact let that pile sink 2-4 mm
        into the pad (diagnosed on dr10_all s5/s6/s8). Not switched on while ribbon overlaps a pad: a vertex already
        inside would be thrown out."""
        if hard:
            pads = set(self.rb.pad_geoms["left"] + self.rb.pad_geoms["right"]); d = self.d
            if any(((c.geom[0] in pads and c.flex[1] >= 0) or (c.geom[1] in pads and c.flex[0] >= 0)) and c.dist < 0
                   for c in (d.contact[i] for i in range(d.ncon))):
                self.events.append(("push_hard_skipped", round(float(d.time), 3))); hard = False
        self.rb.set_pads_hard(bool(hard)); self._stroke_hard = bool(hard)

    def pad_bottom_offset(self):
        return self.rb.pad_bottom_offset()

    def cell(self):
        """Cell facts a real setup file would give the program (simulator world frame here; FrameEnv converts): the
        table height and the area of the table where the box is put (centre, radius)."""
        from giftbox.sim.scene import to_world                   # the marked area is on the table: it turns with the cell
        return dict(table_z=TABLETOP_Z, region_c=tuple(float(v) for v in to_world(self.p, (-0.05, -0.45))), region_r=0.20)

    def R_yaw(self, close_dir):
        return self.rb.R_yaw(close_dir)

    def front_extent(self, u):
        """How far the hand reaches beyond the pinch point along horizontal u, near the pad bottom (robot geometry)."""
        return hand_front_extent(self.m, self.d, self.rb, self.spec, u)

    # ---------------------------------------------------------------- sensing
    def _cam(self):
        if self._cams is None:
            sg = robots.self_geoms(self.m, self.spec) if getattr(self.spec, "self_filter", False) else None
            self._cams = [Cam(self.m, "fixed_rgb", 1.0, self.cam_err.get("fixed"), self.img_noise, self_geoms=sg),
                          Cam(self.m, "wrist_rgb", 0.5, self.cam_err.get("wrist"), self.img_noise, self_geoms=sg)]
        return self._cams

    def views(self):
        return [(c, self.d) + c.grab(self.d) for c in self._cam()]

    def look(self, dur=1.2):
        """Camera pose: back to the capture pose above the box (wrist camera looking down), then grab both views."""
        self.move(self.p_cap, self.R_cap, dur); self.hold(0.3)
        return self.views()

    def wrist_view(self):
        c = self._cam()[1]
        return [(c, self.d) + c.grab(self.d)]

    def touch(self):
        """Per pad: contact, area (mm^2, hull of contact points in the pad plane), centroid (mm, pad frame), depth (mm),
        force (N, normal), shear (N, vector in the pad plane), onset, slip (centroid moved > 1 mm since the last call
        while in contact), masked (release window)."""
        m, d, rb = self.m, self.d, self.rb
        out = {}; f6 = np.zeros(6)
        t = float(d.time)
        masked = self.release_win is not None and t >= self.release_win[0] and (self.release_win[1] is None or t <= self.release_win[1])
        for side in ("left", "right"):
            pads = rb.pad_geoms[side]; g1 = pads[0]
            Rp = d.geom_xmat[g1].reshape(3, 3); cp = d.geom_xpos[g1]
            F = np.zeros(3); pts = []; wts = []; depth = 0.0
            for i in range(d.ncon):
                c = d.contact[i]
                for a_, b_ in ((0, 1), (1, 0)):
                    if c.geom[a_] in pads and (c.flex[b_] >= 0 or (c.geom[b_] >= 0 and c.geom[b_] not in rb.robot_geoms)):
                        mujoco.mj_contactForce(m, d, i, f6)
                        fr = c.frame.reshape(3, 3)
                        fw = f6[0] * fr[0] + f6[1] * fr[1] + f6[2] * fr[2]        # on geom2 from geom1
                        fpad = -fw if a_ == 0 else fw
                        F += fpad; pts.append((c.pos - cp) @ Rp); wts.append(abs(f6[0])); depth = max(depth, -c.dist)
            fl = F @ Rp                                   # pad frame: y = across the gap
            normal = abs(fl[1]); shear = np.array([fl[0], fl[2]])
            pts = np.array(pts) if pts else np.zeros((0, 3)); wts = np.array(wts)
            contact = normal > 1e-3
            cen = (pts * (wts[:, None] / max(wts.sum(), 1e-12))).sum(0)[[0, 2]] * 1e3 if contact else np.zeros(2)
            if self.touch_noise is not None:
                normal, F, shear, cen, contact = self.touch_noise.apply(side, normal, F, shear, cen)
                cen = cen if contact else np.zeros(2)
            area = 0.0
            if len(pts) >= 3:
                from scipy.spatial import ConvexHull
                try:
                    area = float(ConvexHull(pts[:, [0, 2]] * 1e3).volume)
                except Exception:
                    area = 0.0
            prev = self._touch_prev.get(side)
            onset = bool(contact and (prev is None or not prev["contact"]))
            slip = bool(contact and prev is not None and prev["contact"] and np.linalg.norm(cen - prev["centroid"]) > 1.0)
            out[side] = dict(contact=bool(contact), area=area, centroid=cen, depth=depth * 1e3, force=float(normal),
                             shear=shear, onset=onset, slip=slip, masked=bool(masked), n=len(pts), F_world=F.copy())
        self._touch_prev = out
        return out

    def hand_force(self):
        """Wrist F/T sensor (force part, world frame): sum of contact forces of everything else on the hand."""
        m, d, rb = self.m, self.d, self.rb
        F = np.zeros(3); f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            a_in = c.geom[0] in rb.robot_geoms; b_in = c.geom[1] >= 0 and c.geom[1] in rb.robot_geoms
            if a_in == b_in:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fr = c.frame.reshape(3, 3); fw = f6[0] * fr[0] + f6[1] * fr[1] + f6[2] * fr[2]   # on geom2 from geom1
            F += -fw if a_in else fw
        if self.obs_dr and self.obs_dr.get("ft_noise_N", 0) > 0:
            F = F + self.rng.normal(0, self.obs_dr["ft_noise_N"], 3)
        return F

    # ---------------------------------------------------------------- sim hooks
    def prepare_flip(self):
        if self.stage == "flip":
            return
        hard = self.cfg.get("hard_pads_phase2", False)
        self._swap(self.gb2, hard=hard)
        self.stage = "flip"

    # ---------------------------------------------------------------- truth (evaluation only)
    def truth_finger_contacts(self):
        fid = self.gb.fid; rb = self.rb; d = self.d
        return sum(1 for i in range(d.ncon) if (d.contact[i].geom[0] in rb.robot_geoms and d.contact[i].flex[1] == fid)
                   or (d.contact[i].geom[1] in rb.robot_geoms and d.contact[i].flex[0] == fid))

    def truth_lid_cover(self):
        gb, d, p = self.gb, self.d, self.p
        V = gb.vert(d); m = gb.m
        E = m.flex_edge[m.flex_edgeadr[gb.fid]:m.flex_edgeadr[gb.fid] + m.flex_edgenum[gb.fid]].astype(int)
        Pt = np.vstack([V, 0.5 * (V[E[:, 0]] + V[E[:, 1]])]); lt = gb.lid_top_z(d)
        y0, y1 = p.by - p.W / 2 - p.lid_ov, p.by + p.W / 2
        on = (np.abs(Pt[:, 0] - p.bx) < p.L / 2) & (Pt[:, 1] > y0) & (Pt[:, 1] < y1) & (Pt[:, 2] > lt - 0.001) & (Pt[:, 2] < lt + 0.006)
        Q = Pt[on]; gx = int(np.ceil(p.L / 0.005)); gy = int(np.ceil((y1 - y0) / 0.005))
        ix = np.clip(((Q[:, 0] - (p.bx - p.L / 2)) / 0.005).astype(int), 0, gx - 1); iy = np.clip(((Q[:, 1] - y0) / 0.005).astype(int), 0, gy - 1)
        return len(set(zip(ix.tolist(), iy.tolist()))) / (gx * gy)

    def truth_lid_deg(self):
        p, gb, d = self.p, self.gb, self.d
        hinge = np.array([p.bx, p.by + p.W / 2, gb.cz + p.H / 2]); lip = gb.lip(d)
        a = float(np.degrees(np.arctan2(lip[2] - hinge[2], hinge[1] - lip[1]))) % 360
        return a - 360 if a > 300 else a

    def finish(self, out_dir=None, tag=None):
        summ = self.pc.summary()
        for pc_ in self.pcs:
            for k, v in pc_.summary().items():
                if k not in summ:
                    summ[k] = v; continue
                a = summ[k]
                a["viol_checks"] += v["viol_checks"]; a["of_checks"] += v["of_checks"]
                if v["max_mm"] > a["max_mm"]:
                    a["max_mm"], a["worst"] = v["max_mm"], v["worst"]
                if v["first"] is not None and (a["first"] is None or v["first"][0] < a["first"][0]):
                    a["first"] = v["first"]
        valid = all(summ[k]["viol_checks"] == 0 for k in ("box", "lid", "table") if k in summ)
        res = dict(valid=valid, pen={k: (v["viol_checks"], v["of_checks"], v["max_mm"], v["first"]) for k, v in summ.items()},
                   knot_released=self.knot["released"], knot_t=self.knot["t"], selfx=self.selfx, lid_deg=round(self.truth_lid_deg(), 1),
                   lid_cover=round(self.truth_lid_cover(), 3), finger_contacts=self.truth_finger_contacts(),
                   release_win=self.release_win, release_wins=self.release_wins, grip_viol=self.grip_viol,
                   sim_s=round(float(self.d.time), 2), wall_s=round(time.time() - self.t_wall, 1),
                   ik_fail=sum(1 for x in self.rb.log if x[0] == "ik_fail"))
        runs = []                                   # where the arm stood still for want of an IK solution: [t0, t1, steps]
        for t in (x[1] for x in self.rb.log if x[0] == "ik_fail"):
            if runs and t - runs[-1][1] <= 0.06:
                runs[-1][1] = t; runs[-1][2] += 1
            else:
                runs.append([t, t, 1])
        res["ik_fail_runs"] = runs[:80]
        if out_dir and self.rb.cams:
            self.rb.save(out_dir, tag)
        if self.props is not None:
            res["props"] = self.props
        if self.replay is not None:
            res["replay"] = self.replay.save()
        return res
