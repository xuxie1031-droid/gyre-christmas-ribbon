"""Deployment steps: identification, adaptation and staged runs, each a function step(ctx) -> report.

A report is a dict: ok (bool), metrics, checks [{name, value, limit, ok}], hints [text], artefacts [paths], and
`result` (what later steps use; stored in deploy_state.json). Steps run in order; a step that needs earlier results
says which. Steps marked planned are listed with their contract (what they will measure and accept) but are not in
this release: run them by hand, or take the values from your own calibration through the adapter's optional
`calibration()` method.

Order (docs/deploy.md has the reasoning):
  A  the robot as built:   robot_model_check, camera_intrinsics, head_extrinsics, wrist_handeye, pinch_tcp,
                           gripper_profile, servo_profile, sensing_profile
  B  the cell and the task: table_and_region, robot_self_filter, capture_pose, box_geometry, envelope_check,
                           ribbon_model, ribbon_state, touch_runtime
  C  twin acceptance:      twin_acceptance
  D  staged runs:          dry_run, contact_dry_run, shadow_run, first_run"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Step:
    id: str
    group: str
    title: str
    needs: tuple = ()
    moves_arm: bool = False
    outputs: str = ""
    acceptance: str = ""
    fn: object = None                      # None: planned
    speed: float = 1.0                     # the stage's speed scale for steps that move the arm


def check(name, value, limit, ok):
    return dict(name=name, value=value, limit=limit, ok=bool(ok))


def report(checks, result=None, metrics=None, hints=(), artefacts=()):
    return dict(ok=all(c["ok"] for c in checks) if checks else False, checks=checks, result=result or {},
                metrics=metrics or {}, hints=list(hints), artefacts=[str(a) for a in artefacts])


# ------------------------------------------------------------------------------------------------- A: the robot
def camera_intrinsics(ctx):
    cal = ctx.provided_calibration()
    K, checks, src = {}, [], {}
    for name, stream in ctx.adapter.cameras().items():
        k = stream.intrinsics() or (cal.K.get(name) if cal else None)
        src[name] = "driver" if stream.intrinsics() else ("adapter calibration" if k else None)
        if k is None:
            checks.append(check(f"{name}: intrinsics known", None, "driver or calibration", False)); continue
        rgb, dep, _ = stream.grab(); H, W = dep.shape
        ok = k["fx"] > 0 and k["fy"] > 0 and 0 < k["cx"] < W and 0 < k["cy"] < H and (k["width"], k["height"]) == (W, H)
        checks.append(check(f"{name}: intrinsics match the image ({W}x{H})", {kk: round(float(v), 2) for kk, v in k.items()},
                            "fx, fy > 0; principal point inside; size equal", ok))
        K[name] = {kk: float(v) for kk, v in k.items()}
    return report(checks, dict(K=K, source=src), hints=[] if all(c["ok"] for c in checks) else
                  ["measuring intrinsics with a board is planned; give them through the driver (CameraStream.intrinsics)"])


def _provided_pose(ctx, what):
    cal = ctx.provided_calibration()
    if cal is None or getattr(cal, what) is None:
        return report([check(f"{what} known", None, "adapter calibration()", False)],
                      hints=["the board procedure is planned; until then give it through the adapter's calibration()"])
    return None


def head_extrinsics(ctx):
    r = _provided_pose(ctx, "T_base_fixed")
    if r:
        return r
    p, Rm = ctx.provided_calibration().T_base_fixed
    ortho = float(np.abs(np.asarray(Rm) @ np.asarray(Rm).T - np.eye(3)).max())
    return report([check("rotation orthonormal", round(ortho, 9), "< 1e-6", ortho < 1e-6)],
                  dict(T_base_fixed=[np.asarray(p).tolist(), np.asarray(Rm).tolist()], source="adapter calibration"),
                  hints=["provided calibration: the residual check (board points) is planned"])


def wrist_handeye(ctx):
    r = _provided_pose(ctx, "T_mount_wrist")
    if r:
        return r
    cal = ctx.provided_calibration(); p, Rm = cal.T_mount_wrist
    known = cal.wrist_mount_body in [ctx.arm().m.body(i).name for i in range(ctx.arm().m.nbody)]
    return report([check("mount body in the robot model", cal.wrist_mount_body, "a body of the model", known)],
                  dict(T_mount_wrist=[np.asarray(p).tolist(), np.asarray(Rm).tolist()], wrist_mount_body=cal.wrist_mount_body,
                       source="adapter calibration"), hints=["provided calibration: the board-view residual check is planned"])


def gripper_profile(ctx):
    ad = ctx.adapter; rows = []
    for g in (1.0, 0.5, 0.0, 1.0):
        ad.gripper(g); ad.wait(1.2); s = ad.gripper_state()
        rows.append(dict(cmd=g, opening=s.opening, width_m=s.width_m, force_n=s.force_n))
    w = [r["width_m"] for r in rows[:3]]
    mono = None if any(x is None for x in w) else bool(w[0] > w[1] > w[2])
    checks = [check("width falls as the command closes", w, "open > half > closed", mono is not False)]
    hints = [] if mono is not None else ["the adapter reports no width: the width map and closing force are not measured"]
    return report(checks, dict(profile=rows), hints=hints)


def servo_profile(ctx):
    """A 4 cm straight move at 20 mm/s over the box's region at capture height: end tracking error and settle time."""
    cell = ctx.cell(); p0, R0 = cell.pose
    cell.move(p0 + np.array([0.04, 0.0, 0.0]), R0, 2.0)
    e_end = float(np.linalg.norm(cell.pinch() - cell.pose[0])); t = 0.0
    while t < 1.0 and np.linalg.norm(cell.pinch() - cell.pose[0]) > 0.001:
        cell.hold(0.05); t += 0.05
    cell.move(p0, R0, 2.0)
    checks = [check("tracking error at the end of the move (mm)", round(e_end * 1e3, 2), "< 3", e_end < 0.003),
              check("settle to 1 mm (s)", round(t, 2), "< 0.5", t < 0.5)]
    return report(checks, dict(end_error_mm=e_end * 1e3, settle_s=t),
                  hints=[] if e_end < 0.003 else ["set a lower speed scale (deploy config 'speed_scale') or tune the servo"])


def sensing_profile(ctx):
    """Touch and wrist force at rest, hand open in the air: bias and noise against the program's lowest thresholds."""
    cell = ctx.cell(); F, W = [], []
    for _ in range(20):
        cell.hold(0.05); t = cell.touch(); F.append([t["left"]["force"], t["right"]["force"]]); W.append(cell.hand_force())
    F, W = np.array(F), np.array(W)
    n3 = float(3 * F.std(0).max()); bias = float(np.abs(F.mean(0)).max()); w3 = float(3 * W.std(0).max())
    checks = [check("touch 3-sigma noise (N)", round(n3, 4), "< 0.067 (1/3 of 0.2 N)", n3 < 0.067),
              check("touch bias at rest (N)", round(bias, 4), "< 0.1", bias < 0.1),
              check("wrist force 3-sigma noise (N)", round(w3, 4), "< 0.33 (1/3 of the 1 N stroke limit)", w3 < 0.33)]
    prov = cell.touch_provider
    hints = [] if prov.deployable else ["touch from the simulator's contacts (reference provider, not deployable)"]
    return report(checks, dict(touch_noise3_N=n3, touch_bias_N=bias, wrench_noise3_N=w3), hints=hints)


# ------------------------------------------------------------------------------------------------- B: the cell
def table_and_region(ctx):
    """The table plane from the scene camera's depth in the marked area; the work region from the config."""
    cam, st, rgb, dep = ctx.fixed_view()
    reg = ctx.cfg.get("region") or {}
    cal = ctx.provided_calibration()
    rc = tuple(reg.get("centre", cal.region_c if cal and cal.region_c else (-0.05, -0.45)))
    rr = float(reg.get("radius", cal.region_r if cal and cal.region_r else 0.20))
    P = cam.deproject(st, dep, np.ones(dep.shape, bool))
    ring = np.linalg.norm(P[:, :2] - np.asarray(rc), axis=1)
    Q = P[(ring > rr * 0.6) & (ring < rr * 1.4)]               # around the box, not on it
    z0 = np.median(Q[:, 2]); Q = Q[np.abs(Q[:, 2] - z0) < 0.01]
    A = np.c_[Q[:, :2], np.ones(len(Q))]; coef, *_ = np.linalg.lstsq(A, Q[:, 2], rcond=None)
    res = Q[:, 2] - A @ coef; rms = float(np.sqrt(np.mean(res ** 2)))
    tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
    tz = float(coef[0] * rc[0] + coef[1] * rc[1] + coef[2])
    checks = [check("plane fit RMS (mm)", round(rms * 1e3, 2), "< 2", rms < 0.002),
              check("table tilt (deg)", round(tilt, 2), "< 1", tilt < 1.0),
              check("points on the table", int(len(Q)), ">= 2000", len(Q) >= 2000)]
    return report(checks, dict(table_z=tz, region_c=list(rc), region_r=rr), metrics=dict(n=int(len(Q))))


def capture_pose(ctx):
    """Move to the capture pose; check it is reached with joint margin and that the wrist camera sees the whole box."""
    from giftbox.perception import any_colour as PA
    import giftbox.robots.spec as robots
    cell = ctx.cell(); arm = cell.arm; spec = arm.spec
    cell.move(cell.p_cap, cell.R_cap, 3.0 / ctx.speed()); cell.hold(0.5)
    err = float(np.linalg.norm(cell.pinch() - cell.p_cap))
    q = ctx.adapter.joint_positions()[0]
    lim = [robots.joint_limits(arm.m, arm.m.joint(j).id) for j in spec.arm_joints]
    margin = float(min(min(qi - float(lo), float(hi) - qi) for qi, (lo, hi) in zip(q, lim)))
    c = cell.cell(); (cx, cy), r = c["region_c"], c["region_r"]
    box = PA.find_box(cell.wrist_view(), dict(table_z=c["table_z"], region=(cx - r, cx + r, cy - r, cy + r), base=(0.0, 0.0)))
    checks = [check("capture pose reached (mm)", round(err * 1e3, 2), "< 1", err < 0.001),
              check("joint-limit margin (rad)", round(margin, 3), ">= 0.1", margin >= 0.1),
              check("wrist camera sees the box", None if box is None else int(box.get("n", 0)), "box found", box is not None)]
    return report(checks, dict(capture_q=np.asarray(q).tolist(), p_cap=cell.p_cap.tolist()))


def box_geometry(ctx):
    """The box from the scene camera and from the wrist camera separately, then both fused."""
    from giftbox.perception import any_colour as PA
    cell = ctx.cell(); c = cell.cell(); (cx, cy), r = c["region_c"], c["region_r"]
    cc = dict(table_z=c["table_z"], region=(cx - r, cx + r, cy - r, cy + r), base=(0.0, 0.0))
    views = cell.look()
    head = PA.find_box(views[:1], cc); wrist = PA.find_box(views[1:], cc); both = PA.find_box(views, cc)
    if not (head and wrist and both):
        return report([check("box found by both cameras", dict(head=bool(head), wrist=bool(wrist)), "both", False)])
    dp = float(np.hypot(head["cx"] - wrist["cx"], head["cy"] - wrist["cy"]))
    dyaw = float(np.degrees(abs(np.angle(np.exp(2j * (head["yaw"] - wrist["yaw"])))) / 2))
    dtop = abs(head["top"] - wrist["top"])
    checks = [check("head vs wrist centre (mm)", round(dp * 1e3, 2), "< 2", dp < 0.002),
              check("head vs wrist yaw (deg)", round(dyaw, 2), "< 1", dyaw < 1.0),
              check("head vs wrist lid height (mm)", round(dtop * 1e3, 2), "< 2", dtop < 0.002)]
    box = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in both.items()}
    return report(checks, dict(box=box, H=float(both["top"] - c["table_z"])),
                  metrics=dict(head={k: head[k] for k in ("cx", "cy", "yaw", "L", "W", "top")},
                               wrist={k: wrist[k] for k in ("cx", "cy", "yaw", "L", "W", "top")}))


def envelope_check(ctx):
    from giftbox.evaluate.boundary import lookup
    b = ctx.result("box_geometry")
    if b is None:
        return report([check("box measured", None, "box_geometry passed", False)])
    box = b["box"]; H, L = 100 * b["H"], 100 * max(box["L"], box["W"]); yaw = float(np.degrees(box["yaw"]))
    env = lookup(ctx.robot)
    if not env.get("validated"):
        return report([check("arm listed in the boundary study", ctx.robot, "listed", False)],
                      hints=["not validated in the twin: run twin_acceptance on this box (gyre-ribbon prepare / batch / report)"])
    inside = lambda v, r: r is not None and r[0] <= v <= r[1]
    checks = [check("box height (cm)", round(H, 1), env["H_cm"], inside(H, env["H_cm"])),
              check("box length (cm)", round(L, 1), env["L_cm"], inside(L, env["L_cm"])),
              check("box rotation (deg)", round(yaw, 1), env["yaw_deg"], inside(yaw, env["yaw_deg"]))]
    return report(checks, dict(H_cm=H, L_cm=L, yaw_deg=yaw),
                  hints=[] if all(c["ok"] for c in checks) else ["outside the validated envelope: twin_acceptance on this box first"])


def _program_looks(ctx, n):
    """The program's own first look (box frame, colour model) and n - 1 more looks; per look the knot and the raised-tail
    target in the box frame."""
    import giftbox.program.unbox as program
    from giftbox.perception.colour import knot_estimate, raised_tail_target, lid_coverage
    program._PA = dict(cm=None)
    lines = []
    envb, box, cloud, rc = program.enter_box_frame(ctx.program_env(), lambda x: lines.append(x))
    out = []
    for i in range(n):
        if i:
            box, cloud, rc = program.perceive(envb, raised=True)
        kx, ky = knot_estimate(cloud, box)
        tt = raised_tail_target(np.vstack([cloud, rc]), box, ref_y=ky)
        out.append(dict(knot=(float(kx), float(ky)), tail=None if tt is None else np.asarray(tt[0], float),
                        coverage=float(lid_coverage(cloud, box)["coverage"])))
    return program._PA, out


def ribbon_model(ctx):
    """The colour model the program calibrates on its first look: the ribbon's colour against the box's surfaces."""
    pa, _ = _program_looks(ctx, 1)
    sm = pa["cm"].summary()
    rib = [np.asarray(r[0]) for r in sm["ribbon"] if r]
    srf = [np.asarray(v[0]) for mods in sm["surfaces"].values() for v in mods.values() if v]
    de = float(min(np.linalg.norm(a - b) for a in rib for b in srf)) if rib and srf else None
    checks = [check("ribbon colour found", len(rib), ">= 1", len(rib) >= 1),
              check("ribbon vs box surfaces, smallest dE (CIELAB)", None if de is None else round(de, 1), ">= 25",
                    de is not None and de >= 25)]
    return report(checks, dict(summary=sm, min_dE=de))


def ribbon_state(ctx):
    """Three looks: the raised tail target must be stable (< 3 mm); knot position and lid coverage reported."""
    _, L = _program_looks(ctx, 3)
    T = [l["tail"] for l in L]; found = all(t is not None for t in T)
    spread = float(max(np.linalg.norm(a - b) for a in T for b in T)) if found else None
    checks = [check("raised tail found on every look", sum(t is not None for t in T), "3/3", found),
              check("tail target spread (mm)", None if spread is None else round(spread * 1e3, 2), "< 3",
                    spread is not None and spread < 0.003)]
    return report(checks, dict(tail_box_frame=None if not found else T[-1].tolist(), knot_box_frame=list(L[-1]["knot"]),
                               lid_coverage=float(np.mean([l["coverage"] for l in L]))))


def touch_runtime(ctx):
    """The touch provider bound to this cell (giftbox.deploy.touch): API version, canvas against PAD_FIELDS, read latency,
    its status (model, licence, health)."""
    import time as _time
    from giftbox.deploy.touch import READ_BUDGET_S, TOUCH_API, validate_canvas
    cell = ctx.cell(); prov = cell.touch_provider; lat = []; canvas = None
    for _ in range(10):
        t0 = _time.perf_counter(); canvas = prov.read(cell.time()); lat.append(_time.perf_counter() - t0); cell.hold(0.05)
    probs = validate_canvas(canvas); p95 = float(np.percentile(lat, 95)); v = str(getattr(prov, "api_version", ""))
    checks = [check("touch API version", v, f"{TOUCH_API}.x", v.split(".")[0] == TOUCH_API.split(".")[0]),
              check("canvas: fields, types (both pads)", probs or "complete", "giftbox.deploy.touch.PAD_FIELDS", not probs),
              check("read latency p95 (s)", round(p95, 4), f"< {READ_BUDGET_S}", p95 < READ_BUDGET_S)]
    hints = [] if prov.deployable else ["reference provider from simulator contacts: not deployable on a real cell"]
    return report(checks, dict(provider=type(prov).__name__, deployable=bool(prov.deployable), status=prov.status(),
                               read_p95_s=p95), hints=hints)


# ------------------------------------------------------------------------------------------------- D: staged runs
def dry_run(ctx):
    """The program's poses replayed 5 cm above their targets at the dry-run speed: no lost IK branch, no failed IK,
    no fault."""
    from giftbox.evaluate import compat as C
    cell = ctx.cell(); b = ctx.result("box_geometry")
    if b is None:
        return report([check("box measured", None, "box_geometry passed", False)])
    bx = b["box"]; box = dict(cx=bx["cx"], cy=bx["cy"], yaw=bx["yaw"], L=bx["L"], W=bx["W"], top=bx["top"])
    up = np.array([0.0, 0.0, 0.05]); n = 0; s = ctx.speed()
    stride = int(ctx.over.get("stride", 4 if ctx.cfg["adapter"] == "sim" else 1))   # the twin: every 4th pose (sim time)
    ev0 = len(cell.events)
    W = [(wn, p, Rm) for wn, p, Rm in C.waypoints(box, cell.R_cap, cell.pad_bottom_offset(), cell.rb.fold_angle,
                                                  float(cell.p_cap[2]), cell.spec.policy) if p is not None and not wn.startswith("flip")]
    for wn, p, Rm in W[::stride]:
        cell.move(np.asarray(p) + up, Rm, 1.0 / s); n += 1
    cell.move(cell.p_cap, cell.R_cap, 2.0 / s)
    ev = cell.events[ev0:]
    sw = sum(1 for e in ev if e[0] == "ik_branch_switch"); fail = sum(1 for e in ev if e[0] == "ik_fail")
    fault = sum(1 for e in ev if e[0].startswith("move_"))
    checks = [check("IK branch changes", sw, "0", sw == 0), check("failed IK segments", fail, "0", fail == 0),
              check("faults / stops", fault, "0", fault == 0)]
    return report(checks, dict(poses=n, of=len(W), stride=stride), metrics=dict(events=ev[:20]))


def first_run(ctx):
    """One supervised episode at the stage's speed; the program's own log and verdict (and, in the twin, the truth)."""
    import giftbox.program.unbox as program
    cell = ctx.cell(); lines = []; lg = ctx.artefacts / "first_run.log"

    def log(x):
        x = tuple(x); lines.append((round(cell.time(), 2),) + x)
        with open(lg, "a") as f:
            f.write("CAP " + repr((round(cell.time(), 2),) + x) + "\n")
    ok = program.unbox(ctx.program_env(), log, percept="any")
    est = [l for l in lines if l[1] == "lid_cover"]
    rel = [l for l in lines if l[1] == "pull"]
    res = dict(program_ok=bool(ok), release_by_touch_t=rel[-1][3] if rel else None,
               lid_coverage_est=est[-1][4] if est else None)
    env = getattr(ctx.adapter, "truth_env", None)
    if env is not None:
        res["truth"] = dict(knot_released=bool(env.knot.get("released")), lid_cover=env.truth_lid_cover())
    checks = [check("program finished", bool(ok), True, ok),
              check("knot released (touch)", res["release_by_touch_t"], "detected", res["release_by_touch_t"] is not None),
              check("lid coverage estimate", res["lid_coverage_est"], "<= 0.10",
                    res["lid_coverage_est"] is not None and res["lid_coverage_est"] <= 0.10)]
    return report(checks, res, artefacts=[lg])


STEPS = [
    Step("robot_model_check", "A", "controller limits vs the model; joint zero and sign per joint (head camera on a marker)",
         moves_arm=True, outputs="per-joint offsets and signs", acceptance="FK residual < 1 mm / 0.3 deg; no sign error"),
    Step("camera_intrinsics", "A", "camera intrinsics (from the driver)", outputs="K per camera",
         acceptance="known and consistent with the image (board reprojection RMS < 0.5 px: planned)", fn=camera_intrinsics),
    Step("head_extrinsics", "A", "the scene camera in the base frame", needs=("camera_intrinsics",), outputs="T_base_fixed",
         acceptance="board point residual < 2 mm (planned; provided calibration accepted)", fn=head_extrinsics),
    Step("wrist_handeye", "A", "the wrist camera on the arm (hand-eye)", needs=("camera_intrinsics",), outputs="T_mount_wrist",
         acceptance="< 1.5 mm, < 0.4 deg over >= 12 board views (planned; provided calibration accepted)", fn=wrist_handeye),
    Step("pinch_tcp", "A", "where the fingertips meet, in the flange frame (close on a 1 mm card at a board point)",
         moves_arm=True, outputs="tcp_offset", acceptance="< 1 mm"),
    Step("gripper_profile", "A", "command -> width map, closing speed, force", moves_arm=True, outputs="profile",
         acceptance="width falls monotonically (width error < 1 mm and force +-20 %: with a gauge)", fn=gripper_profile),
    Step("servo_profile", "A", "tracking at the program's speeds and settle time",
         needs=("camera_intrinsics", "head_extrinsics", "wrist_handeye", "table_and_region"), moves_arm=True,
         outputs="end error, settle time", acceptance="error < 3 mm at 20 mm/s, settle < 0.5 s", fn=servo_profile),
    Step("sensing_profile", "A", "touch and wrist force bias / noise at rest",
         needs=("camera_intrinsics", "head_extrinsics", "wrist_handeye", "table_and_region"),
         outputs="noise, bias", acceptance="3-sigma noise < 1/3 of the lowest threshold", fn=sensing_profile),
    Step("table_and_region", "B", "table plane and work region", needs=("camera_intrinsics", "head_extrinsics"),
         outputs="table_z, region", acceptance="plane RMS < 2 mm, tilt < 1 deg", fn=table_and_region),
    Step("robot_self_filter", "B", "the arm cut from depth (model rendered at the joint readings)",
         outputs="filter check", acceptance="< 1 % arm pixels left in a test view (AdapterCell applies the filter; check planned)"),
    Step("capture_pose", "B", "the capture pose: reachable with margin, box in the wrist view",
         needs=("camera_intrinsics", "head_extrinsics", "wrist_handeye", "table_and_region"), moves_arm=True,
         outputs="capture_q", acceptance="reached < 1 mm, joint margin >= 0.1 rad, box seen", fn=capture_pose, speed=0.25),
    Step("box_geometry", "B", "box frame from each camera", needs=("capture_pose",), moves_arm=True,
         outputs="cx, cy, yaw, L, W, top", acceptance="head vs wrist within 2 mm / 1 deg", fn=box_geometry),
    Step("envelope_check", "B", "the measured box against the arm's validated envelope", needs=("box_geometry",),
         outputs="inside / outside", acceptance="inside, else twin_acceptance on this box", fn=envelope_check),
    Step("ribbon_model", "B", "colour model on the first look", needs=("box_geometry",), moves_arm=True,
         outputs="colour model summary", acceptance="calibrated; ribbon / box dE >= 25", fn=ribbon_model),
    Step("ribbon_state", "B", "knot, raised-tail target, lid coverage", needs=("box_geometry",), moves_arm=True,
         outputs="tail target, knot, coverage", acceptance="target stable over 3 looks (< 3 mm)", fn=ribbon_state),
    Step("touch_runtime", "B", "the touch provider bound to this cell (giftbox.deploy.touch)", outputs="provider",
         acceptance="touch API 1; canvas complete and typed; read p95 < 25 ms; a deployable provider on a real cell",
         fn=touch_runtime),
    Step("twin_acceptance", "C", "a scene set built from this cell's numbers, run in the twin",
         outputs="acceptance report", acceptance="untied, lid <= 10 %, valid, hand clean over the set"),
    Step("dry_run", "D", "the program's poses replayed 5 cm above their targets", needs=("box_geometry",), moves_arm=True,
         outputs="events", acceptance="no IK branch change, no failed IK, no fault", fn=dry_run, speed=0.25),
    Step("contact_dry_run", "D", "lid probe and strokes on a closed box without ribbon; a strip grasp beside it",
         moves_arm=True, outputs="forces", acceptance="probe within 2 mm of vision; stroke forces < 1 N; strip held"),
    Step("shadow_run", "D", "the full program with every motion held 3 cm above its target", moves_arm=True,
         outputs="overlays", acceptance="operator reviews each phase"),
    Step("first_run", "D", "one supervised episode", needs=("dry_run",), moves_arm=True, outputs="the program's verdict",
         acceptance="the program's own gates; the log compared with a twin replay", fn=first_run, speed=0.5),
]
BY_ID = {s.id: s for s in STEPS}


def describe(state=None):
    return [dict(id=s.id, group=s.group, title=s.title, needs=list(s.needs), moves_arm=s.moves_arm, outputs=s.outputs,
                 acceptance=s.acceptance, status="implemented" if s.fn else "planned",
                 passed=None if state is None else state.passed(s.id)) for s in STEPS]
