#!/usr/bin/env python3
"""Stage 2 training progress (official FSVAE): python3 ~/exp_paper/watch_stage2.py   (refresh 10 s, Ctrl-C to quit)"""
import os, re, time, glob
D = "/mnt/ssd2/dzy/exp_paper"; E = 150
NAMES = [("fsvae_mnist_s0", 1, "复现,每轮算指标"), ("fsvae_fmnist_s2", 1, ""), ("fsvae_mnist_s1", 2, ""),
         ("fsvae_fmnist_s0", 2, ""), ("fsvae_mnist_s2", 3, ""), ("fsvae_fmnist_s1", 3, "")]
rx = re.compile(rb"Train\[(\d+)/(\d+)\] \[(\d+)/(\d+)\]")
def tail(p, n=200000):
    with open(p, "rb") as f:
        f.seek(0, 2); s = f.tell(); f.seek(max(0, s - n)); return f.read()
def fmt(sec):
    sec = int(sec); return f"{sec // 3600}h{sec % 3600 // 60:02d}m"
while True:
    out = ["\x1b[H\x1b[J第 2 步：官方 FSVAE 训练（6 个模型 × 150 轮）   " + time.strftime("%m-%d %H:%M:%S"), ""]
    tot = 0
    for n, g, note in NAMES:
        p = f"{D}/logs/train_{n}.log"
        if not os.path.exists(p): out.append(f"{n:17s} GPU{g}  未启动"); continue
        b = tail(p); m = rx.findall(b)
        st = os.path.getctime(f"{D}/fsvae_runs/{n}/run_meta.json") if os.path.exists(f"{D}/fsvae_runs/{n}/run_meta.json") else os.path.getctime(p)
        el = time.time() - st
        if b"Traceback" in b: lab = "出错!"; f = 0
        elif not m: lab = "启动中/加载数据"; f = 0
        else:
            e, _, i, nb = map(int, m[-1]); f = (e + (int(i) + 1) / int(nb)) / E
            phase = "训练" if time.time() - os.path.getmtime(p) < 30 else "测试/算指标"
            eta = el / f * (1 - f) if f > 0 else 0
            lab = f"第 {e + 1:3d}/{E} 轮 [{int(i) + 1:3d}/{nb}] {phase}  已用 {fmt(el)}  剩余约 {fmt(eta)}"
            ck = f"{D}/fsvae_runs/{n}/checkpoint/{n}/{n}.log"
            if os.path.exists(ck):
                t = re.findall(r"Test \[(\d+)\] Loss: [\d.]+ ReconsLoss: ([\d.]+)", open(ck).read())
                if t: lab += f"  测试重建 {float(t[-1][1]):.4f}"
            if e + 1 >= E and time.time() - os.path.getmtime(p) > 120 and not os.popen(f"pgrep -f 'run_dir fsvae_runs/{n} '").read(): lab = "完成"; f = 1
        tot += f
        out.append(f"{n:17s} GPU{g} [{'#' * int(30 * f):30s}] {100 * f:5.1f}%  {lab} {note}")
    out += ["", f"总进度 [{'#' * int(40 * tot / len(NAMES)):40s}] {100 * tot / len(NAMES):.1f}%",
            "（论文 MNIST/FMNIST 测试重建损失 0.031，[-1,1] 尺度）"]
    print("\n".join(out), flush=True); time.sleep(10)
