#!/usr/bin/env python3
"""Live progress for exp_stoppable training: python3 watch_progress.py  (Ctrl-C to quit)"""
import glob, json, os, sys, time, subprocess
E_TOT = 100
def bar(f, w=30): k = int(f * w); return "█" * k + "░" * (w - k)
while True:
    rows = []
    for p in sorted(glob.glob(os.path.expanduser("~/exp_paper/logs/train_*.log"))):
        H = []
        for l in open(p):
            try: H.append(json.loads(l))
            except Exception: pass
        err = any("Error" in l or "Traceback" in l for l in open(p))
        rows.append((os.path.basename(p)[6:-4], H, err))
    alive = subprocess.run(["pgrep", "-fc", "train_stoppable.py --dataset"], capture_output=True, text=True).stdout.strip()
    out = ["\033[2J\033[H第 1 步：多训练种子  " + time.strftime("%H:%M:%S") + f"   进程数(含数据加载子进程): {alive}", ""]
    tot = 0
    for n, H, err in rows:
        e = len(H); tot += e
        sec = sum(h["sec"] for h in H[-5:]) / max(1, len(H[-5:])) if H else 0
        eta = (E_TOT - e) * sec / 60
        last = f"testT像素MSE {H[-1]['test_pixel_mse_T']:.4f}  KL {H[-1]['test_kl']:.2f}" if H else ""
        st = "出错!" if err else ("完成" if e >= E_TOT else (f"剩 {eta:5.1f} 分" if e else "第1轮进行中"))
        out.append(f"{n:22s} {bar(e / E_TOT)} {e:3d}/{E_TOT}  {sec:5.1f}s/ep  {st:10s} {last}")
    if rows:
        out += ["", f"总进度 {bar(tot / (E_TOT * len(rows)), 50)} {100 * tot / (E_TOT * len(rows)):5.1f}%"]
    print("\n".join(out), flush=True)
    if rows and all(len(H) >= E_TOT for _, H, _ in rows): break
    time.sleep(10)
