"""One row per CaP run: argv prefixes (e.g. cap4_s) or exact run names; logs are read from GIFTBOX_OUT (default ./out)."""
import sys, re, glob, json, ast, os
from giftbox.paths import OUT as _OUT
OUT = str(_OUT)
rows = []


def stall_spells(lines, min_steps=3):
    """[t_start, t_end] of runs of >= min_steps consecutive 1 ms steps with an IPC CCD stall (from the log warnings)."""
    T = sorted(round(float(m.group(1)) * 1000) for l in lines for m in [re.search(r"CCD stalled.*Time = ([0-9.]+)", l)] if m)
    sp = []
    for t in T:
        if sp and t - sp[-1][1] <= 1:
            sp[-1][1] = t; sp[-1][2] += 1
        else:
            sp.append([t, t, 1])
    return [(a / 1000, b / 1000) for a, b, n in sp if n >= min_steps]


def split_pen(res, caps, lines):
    """Split the `outside` pad penetration intervals into (touchdown, stall, other).
    touchdown: a stroke that started with ribbon already inside a pad (the hand touched down on ribbon; the stroke then
    keeps the model's pad contact, event push_hard_skipped), from 0.1 s before that event to the stroke's end.
    stall: during an IPC stall spell (>= 3 consecutive steps without a feasible advance) and the 0.5 s after it."""
    iv = (res.get("grip_viol") or {}).get("intervals") or []
    ends = sorted(c[0] for c in caps if len(c) > 1 and c[1] == "stroke")
    tdw = [(e[1] - 0.1, next((t for t in ends if t >= e[1]), e[1] + 3.0))
           for e in res.get("events", []) if e and e[0] == "push_hard_skipped"]
    stw = [(a, b + 0.5) for a, b in stall_spells(lines)]
    hit = lambda x, W: any(x[0] <= b and x[1] >= a for a, b in W)
    st = [x for x in iv if hit(x, stw)]
    td = [x for x in iv if x not in st and hit(x, tdw)]
    return td, st, [x for x in iv if x not in st and x not in td]

if __name__ == "__main__":
    files = []
    for PRE in sys.argv[1:]:
        if PRE[-1].isdigit():                                   # an exact run name, e.g. cap7_s3
            f = f"{OUT}/{PRE}.log"
            if os.path.exists(f):
                files.append((int(re.findall(r"(\d+)$", PRE)[0]), f))
            continue
        files += [(int(re.findall(PRE + r"(\d+)", f)[0]), f) for f in glob.glob(f"{OUT}/{PRE}*.log") if re.findall(PRE + r"(\d+)\.log$", f)]
    for _, fn in sorted(files):
        L = open(fn, errors="ignore").read().splitlines()
        caps = []
        for l in L:
            if l.startswith("CAP ("):
                try:
                    caps.append(ast.literal_eval(l[4:].replace("np.float64(", "(")))
                except Exception:
                    pass
        res = next((json.loads(l.split("CAP_RESULT", 1)[1]) for l in L if l.startswith("CAP_RESULT")), None)
        g = lambda k: [c for c in caps if len(c) > 1 and c[1] == k]
        pull = g("pull"); fc = g("finger_check"); lc = g("lid_cover"); st = g("stroke"); lg = g("lip_grasp"); tg = g("tail_grasp")
        stops = [c[c.index("stop") + 1] for c in st if "stop" in c]    # force-limited strokes: where each ended early
        lag = None
        if pull and pull[0][3] is not None and pull[0][7] is not None:
            lag = round(pull[0][3] - pull[0][7], 2)
        exc = g("exception")
        status = ("EXCEPTION" if exc else "DONE") if res else ("ERROR" if any("Traceback" in l for l in L) else "RUNNING")
        if res and any(e[0] == "sim_stall" for e in res.get("events", [])):
            status = "SIM_STALL"
        r = dict(run=os.path.basename(fn)[:-4], status=status,
                 grasp_tries=len(tg), knot=res["knot_t"] if res else (pull[0][7] if pull else "-"), release_lag_s=lag,
                 fingers_after_tail=f"{fc[0][3]}/{fc[0][7]}" if fc else "-",
                 strokes=len(st) if not stops else f"{len(st)}({sum(1 for x in stops if x)} stopped)",
                 cover_est_truth=f"{lc[-1][4]}/{lc[-1][8]}(lip{lc[-1][6]})" if lc else "-",
                 lip=lg[0][3] if lg else "-")
        if res:
            pen = res["pen"]
            r.update(lid_deg=res["lid_deg"], box_lid_table=sum(pen[k][0] for k in ("box", "lid", "table") if k in pen),
                     grip=f"{pen['gripper'][0]}({pen['gripper'][2]}mm)" if "gripper" in pen else "-", selfx=res["selfx"]["max"],
                     final_fingers=res["finger_contacts"], final_cover=res["lid_cover"], ik=res["ik_fail"], ok=res["program_ok"], sim=res["sim_s"])
            gv = res.get("grip_viol")
            if gv:
                r.update(grip_release=f"{gv['in_release_window'][0]}({gv['in_release_window'][1]}mm)")
                if "grasp_squeeze" in gv:
                    r["grip_squeeze"] = f"{gv['grasp_squeeze'][0]}({gv['grasp_squeeze'][1]}mm)"
                td, stl, iv = split_pen(res, caps, L)
                r["grip_touchdown"] = f"{len(td)}x({max([x[2] for x in td], default=0.0)}mm)"
                r["grip_stall"] = f"{len(stl)}x({max([x[2] for x in stl], default=0.0)}mm)"
                r["grip_other"] = f"{max([x[2] for x in iv], default=0.0)}mm@{iv[0][0] if iv else None}"
                if iv:                                          # outside-window penetration episodes: count, longest
                    lg_ = max(iv, key=lambda x: x[1] - x[0])
                    r["grip_iv"] = f"{len(iv)}x,longest {round(lg_[1] - lg_[0], 2)}s@{lg_[0]}({lg_[2]}mm)"
            sides = [c for c in caps if len(c) > 1 and c[1] == "side_stroke"]
            r["side_strokes"] = len(sides)
            pushes = [c[4] for c in st if len(c) > 4 and c[3] == "push"]
            if pushes:
                r["push_dirs"] = "/".join(f"{d}:{pushes.count(d)}" for d in ("+y", "-x", "+x") if pushes.count(d))
            r["rounds"] = len(lc)
            r["sweep_s"] = round(lc[-1][0] - lc[0][0], 1) if lc else 0
        rows.append(r)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(str(r.get(k, "-")) for k in keys))
