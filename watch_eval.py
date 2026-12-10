#!/usr/bin/env python3
"""Stage 1 evaluation progress: python3 ~/exp_paper/watch_eval.py  (refresh 10 s, Ctrl-C to quit)"""
import glob, os, re, time
D = "/mnt/ssd2/dzy/exp_paper"
NAMES = [f"{d}_{w}_s{s}" for d in ("mnist", "fmnist") for w in ("final", "linear", "mix") for s in (0, 1, 2)]
STEPS = [("checks ok", "检查通过"), ("forward eval", "前向 eval"), ("forward train", "前向 train"), ("forward aux", "前向 aux"),
         ("cv", "CV 1/4"), ("cv", "CV 2/4"), ("cv", "CV 3/4"), ("cv", "CV 4/4"), ("learned done", "学习分数"), ("crc done", "CRC"), ("done", "完成")]
W = [2, 95, 23, 5, 29, 31, 27, 32, 15, 1, 2]; TOT = sum(W)
def state(n):
    p = f"{D}/logs/eval_{n}.log"
    if not os.path.exists(p): return None
    txt = open(p).read(); lines = [l for l in txt.splitlines() if l.startswith("[")]
    if "Traceback" in txt: return -1, 0, "出错!"
    k = 0; sec = 0
    for l in lines:
        m = re.match(r"\[\s*(\d+)s\] (.*)", l)
        if m and k < len(STEPS) and m.group(2).startswith(STEPS[k][0]): sec = int(m.group(1)); k += 1
    return k, sec, (STEPS[k - 1][1] if k else "启动中")
while True:
    out = ["\x1b[H\x1b[J第 1 步评估：18 个模型 × analyze_model.py   " + time.strftime("%H:%M:%S"), ""]
    done = 0; frac = 0
    for n in NAMES:
        s = state(n)
        if s is None: out.append(f"{n:18s} [{'.' * 30}]   排队中"); continue
        k, sec, lab = s
        f = 0 if k < 0 else sum(W[:k]) / TOT; frac += f; done += (k == len(STEPS))
        out.append(f"{n:18s} [{'#' * int(30 * f):30s}] {100 * f:5.1f}%  {lab}  ({sec}s)")
    out += ["", f"总进度：{done}/18 完成   [{'#' * int(40 * frac / 18):40s}] {100 * frac / 18:.1f}%"]
    print("\n".join(out), flush=True); time.sleep(10)
