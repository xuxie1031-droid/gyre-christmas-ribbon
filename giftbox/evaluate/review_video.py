"""2x5 review grid (live per-stroke sweep captions) of the 10 CaP episodes (one camera each), per-cell phase captions from the CAP logs.
argv: out.mp4 then 10 entries video.mp4:log.txt"""
import sys, ast, json, subprocess, re
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
out = sys.argv[1]; items = sys.argv[2:]
W, H = 384, 216
def dur(v):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v]).decode())
cells = []
for k, it in enumerate(items):
    v, lg = it.split(":")
    caps = []; res = None
    for l in open(lg, errors="ignore"):
        if l.startswith("CAP ("):
            try: caps.append(ast.literal_eval(l[4:].replace("np.float64(", "(")))
            except Exception: pass
        if l.startswith("CAP_RESULT"):
            res = json.loads(l.split("CAP_RESULT", 1)[1])
    g = lambda key: [c for c in caps if len(c) > 1 and c[1] == key]
    t_grasp = g("tail_grasp")[0][0]; t_pull = g("pull")[0][0]; knot = res["knot_t"]
    fc = g("finger_check"); lc = g("lid_cover"); lip = g("lip_grasp")
    t_fc = fc[0][0]; t_lc0 = lc[0][0] if lc else t_fc; t_lc1 = lc[-1][0] if lc else t_fc
    n_st = len(g("stroke")) + len(g("side_stroke"))
    t_lip = lip[0][0] if lip else res["sim_s"] - 5
    cov0 = lc[0][4] if lc else 0.0; cov1 = lc[-1][4] if lc else 0.0
    ph = [(0, t_grasp, "看·夹住翘起的尾巴"), (t_grasp, knot + 0.3, "外上拉 → 结松开"), (knot + 0.3, t_fc, "送到盒边·松手·查手指")]
    # live sweep captions: plan after each lid check, then one caption per stroke, finger cleaning, re-check
    DIRN = {"+y": "推向铰链侧", "-x": "推向右侧", "+x": "推向左侧"}          # left/right as seen from the robot / this camera
    st = g("stroke"); strands = g("strand")
    fcl = [c for c in fc if c[0] > t_fc + 0.5]; fcn = g("finger_clean")
    t_end = t_lc1
    if st:
        for r, l in enumerate(lc):
            tr = l[0]; cov = int(round(l[4] * 100))
            nxt = lc[r + 1][0] if r + 1 < len(lc) else 1e9
            srs = [c for c in st if tr < c[0] < nxt]
            if not srs:
                continue
            sd = [c[11] for c in strands if c[2] == r]
            ny = sd.count("+y"); nx = len(sd) - ny
            plan = f"看盖面 {cov}%：横带→铰链侧" + (f"，纵带 {nx} 条→侧壁" if nx else "")
            if r > 0:
                plan = f"复查 {cov}%：第 {r + 1} 轮，" + plan[4:]
            t0 = tr + 1.2
            ph.append((tr if r else t_fc, t0, plan))
            for k, c in enumerate(srs):
                cl = [f for f in fcl if t0 - 0.01 <= f[0] < c[0]]
                if cl:
                    te = next((f[0] for f in fcn if f[0] > cl[0][0]), cl[0][0] + 1.0)
                    ph.append((cl[0][0], te, "指垫带起丝带 → 移到盒外抖掉"))
                    t0 = te
                ph.append((t0, c[0], f"第 {k + 1}/{len(srs)} 笔 · {DIRN.get(c[4], c[4])}"))
                t0 = c[0]
        ph.append((t0, t_lc1 + 1.2, f"复查盖面 {int(round(cov1 * 100))}%：清扫完成（{len(lc) - 1} 轮 {n_st} 笔）"))
        t_end = t_lc1 + 1.2
    else:
        ph.append((t_fc, t_lc1 + 1.0, f"看盖面 {int(round(cov0 * 100))}%：无需清扫"))
        t_end = t_lc1 + 1.0
    ph.append((t_end, res["sim_s"], "触觉找盖沿·翻盖"))
    pen = res["pen"]; bl = sum(pen[x][0] for x in ("box", "lid", "table") if x in pen)
    sw = f"扫 {len(lc) - 1} 轮 {n_st} 笔 · " if n_st else "免扫 · "
    final = f"完成：{sw}盖 {res['lid_deg']:.0f}° · 手指 {res['finger_contacts']} · 穿透 {bl} · 自穿 {res['selfx']['max']}"
    cells.append(dict(v=v, d=dur(v), ph=ph, final=final, k=k, end=res["sim_s"], tag=re.findall(r"s(\d+)", lg.split("/")[-1])[-1]))
T = max(c["d"] for c in cells) + 2.0
filt = []; inputs = []
for i, c in enumerate(cells):
    inputs += ["-i", c["v"]]
    dt = []
    for a, b, txt in c["ph"]:
        dt.append(f"drawtext=fontfile={FONT}:expansion=none:text='{txt}':x=(w-tw)/2:y=h-th-6:fontsize=15:fontcolor=white:box=1:boxcolor=0x5a1e78@0.85:boxborderw=4:enable='between(t,{a:.2f},{b:.2f})'")
    dt.append(f"drawtext=fontfile={FONT}:expansion=none:text='{c['final']}':x=(w-tw)/2:y=h-th-6:fontsize=13:fontcolor=white:box=1:boxcolor=0x1e6b3a@0.9:boxborderw=4:enable='gte(t,{c['d']:.2f})'")
    dt.append(f"drawtext=fontfile={FONT}:expansion=none:text='场景 s{c['tag']}':x=6:y=5:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4")
    filt.append(f"[{i}:v]scale={W}:{H},fps=20,tpad=stop_mode=clone:stop_duration={T - c['d']:.2f},{','.join(dt)}[c{i}]")
lay = "|".join(f"{(i % 5) * W}_{(i // 5) * H}" for i in range(len(cells)))
filt.append("".join(f"[c{i}]" for i in range(len(cells))) + f"xstack=inputs={len(cells)}:layout={lay}[g]")
filt.append(f"[g]pad=iw:ih+44:0:44:color=black,drawtext=fontfile={FONT}:expansion=none:text='CaP 程序（只用相机 RGB-D + 触觉）· 10 个随机场景 · 新扫盖规则：横带推向铰链侧，纵带推向左右':x=12:y=10:fontsize=22:fontcolor=white,"
            f"drawtext=fontfile={FONT}:text='仿真时间 %{{eif\\:t\\:d}} s':x=w-tw-12:y=10:fontsize=22:fontcolor=white[o]")
cmd = ["ffmpeg", "-v", "error", "-y"] + inputs + ["-filter_complex", ";".join(filt), "-map", "[o]", "-t", f"{T:.2f}", "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", "-r", "20", out]
subprocess.check_call(cmd); print("wrote", out, "duration", round(T, 1))
