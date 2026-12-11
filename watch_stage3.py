#!/usr/bin/env python3
"""Stage 3 option A progress: python3 ~/exp_paper/watch_stage3.py  (refresh 10 s, Ctrl-C to quit; --once)"""
import os, re, sys, time
D = "/mnt/ssd2/dzy/exp_paper"
STEPS = [("checks ok", "检查通过"), ("forward eval", "前向 eval"), ("forward train", "前向 train"), ("forward aux", "前向 aux"),
         ("cv", "CV 1/4"), ("cv", "CV 2/4"), ("cv", "CV 3/4"), ("cv", "CV 4/4"), ("learned done", "学习分数"), ("crc done", "CRC"), ("done", "完成")]
SW = [2, 95, 23, 5, 29, 31, 27, 32, 15, 1, 2]
def rd(p): return open(p, errors="replace").read() if os.path.exists(p) else ""
while True:
    out = ["\x1b[H\x1b[J第 3 步 方案 A：官方预训练 CelebA 模型   " + time.strftime("%m-%d %H:%M:%S"), ""]
    r = rd(f"{D}/logs/retry_celeba.log").strip().splitlines()
    tries = [l for l in r if " try " in l]; st = "下载成功" if "SUCCESS" in r else ("已放弃（24 小时未成功）" if "GAVE_UP" in r else "等待中")
    out.append(f"① 下载 CelebA（每 2 小时重试，最多 13 次）：{st}；已尝试 {len(tries)} 次")
    for l in r[-2:]: out.append("    " + l[:110])
    last = [l for l in r if " try " in l]
    if st == "等待中" and last:
        t0 = time.mktime(time.strptime(last[-1][1:20], "%Y-%m-%d %H:%M:%S")); nxt = t0 + 7200 - time.time()
        out.append(f"    下次重试约在 {max(0, int(nxt // 60))} 分钟后")
    zp = f"{D}/logs/download_celeba_zip_try{len(tries)}.log"; z = rd(zp).strip().splitlines()
    if z and "MB/s" in z[-1]: out.append(f"    正在下载：{z[-1]}")
    out += ["", "② 评估流水线（logs/stage3_A.log）"]
    for l in rd(f"{D}/logs/stage3_A.log").strip().splitlines()[-8:]: out.append("    " + l[:140])
    ev = rd(f"{D}/logs/eval_fsvae_celeba_demo.log")
    if ev:
        k = 0
        for l in ev.splitlines():
            m = re.match(r"\[\s*(\d+)s\] (.*)", l)
            if m and k < len(STEPS) and m.group(2).startswith(STEPS[k][0]): k += 1
        f = sum(SW[:k]) / sum(SW)
        out.append(f"    analyze_model: [{'#' * int(30 * f):30s}] {100 * f:5.1f}%  {STEPS[k - 1][1] if k else '启动/检查中'}" +
                   ("  出错!" if "Traceback" in ev else ""))
    print("\n".join(out), flush=True)
    if "--once" in sys.argv: break
    time.sleep(10)
