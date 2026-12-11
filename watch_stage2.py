#!/usr/bin/env python3
"""Stage 2 progress (official FSVAE): python3 ~/exp_paper/watch_stage2.py   (refresh 10 s, Ctrl-C to quit; --once = print once)
Shows (1) training of the 6 runs, (2) post-hoc IS/AE-FD/FID (eval_official_metrics.py, logs/posthoc_metrics_*.log),
(3) analyze_model.py --kind fsvae (run_stage2_eval.sh, logs/eval_fsvae_*.log).
Training counts as finished when the official log has 'Test [149]' (checkpoint.pth is saved right after the test pass,
before any metric); a traceback after that is a metric failure, not a training failure."""
import os, re, sys, time, json
D = "/mnt/ssd2/dzy/exp_paper"; E = 150
NAMES = [("fsvae_mnist_s0", 1, "复现,每轮算指标"), ("fsvae_fmnist_s2", 1, ""), ("fsvae_mnist_s1", 2, ""),
         ("fsvae_fmnist_s0", 2, ""), ("fsvae_mnist_s2", 3, ""), ("fsvae_fmnist_s1", 3, "")]
POST = [("fsvae_fmnist_s0", 1, ""), ("fsvae_fmnist_s1", 2, ""), ("fsvae_fmnist_s2", 3, ""), ("fsvae_mnist_s0", 4, "校验:对照训练日志")]
rx = re.compile(rb"Train\[(\d+)/(\d+)\] \[(\d+)/(\d+)\]")
rxp = re.compile(rb"(\d+)/(\d+) \[")          # tqdm "i/n [" in post-hoc logs
def tail(p, n=200000):
    with open(p, "rb") as f:
        f.seek(0, 2); s = f.tell(); f.seek(max(0, s - n)); return f.read()
def fmt(sec):
    sec = int(sec); return f"{sec // 3600}h{sec % 3600 // 60:02d}m"
def bar(f, w=30): return f"[{'#' * int(w * f):{w}s}] {100 * f:5.1f}%"
def train_line(n, g, note):
    p = f"{D}/logs/train_{n}.log"
    if not os.path.exists(p): return 0, f"{n:16s} GPU{g} {bar(0)}  未启动"
    ck = f"{D}/fsvae_runs/{n}/checkpoint/{n}/{n}.log"
    t = re.findall(r"Test \[(\d+)\] Loss: [\d.]+ ReconsLoss: ([\d.]+)", open(ck).read()) if os.path.exists(ck) else []
    rec = f"  测试重建 {float(t[-1][1]):.4f}" if t else ""
    b = tail(p); m = rx.findall(b)
    if t and int(t[-1][0]) == E - 1:
        if b"Traceback" in b: return 1, f"{n:16s} GPU{g} {bar(1)}  训练完成{rec}（最后一轮指标未算出：官方 AE-FD 权重存在 cuda:1，见②补算）"
        if time.time() - os.path.getmtime(p) > 120: return 1, f"{n:16s} GPU{g} {bar(1)}  训练完成{rec} {note}"
        return 1, f"{n:16s} GPU{g} {bar(1)}  训练完成，正在算最后一轮指标{rec}"
    if b"Traceback" in b: return 0, f"{n:16s} GPU{g} {bar(0)}  训练出错! 见 logs/train_{n}.log"
    if not m: return 0, f"{n:16s} GPU{g} {bar(0)}  启动中/加载数据"
    e, _, i, nb = map(int, m[-1]); f = (e + (i + 1) / nb) / E
    el = time.time() - os.path.getctime(f"{D}/fsvae_runs/{n}/run_meta.json")
    phase = "训练" if time.time() - os.path.getmtime(p) < 30 else "测试/算指标"
    return f, f"{n:16s} GPU{g} {bar(f)}  第 {e + 1:3d}/{E} 轮 [{i + 1:3d}/{nb}] {phase} 已用 {fmt(el)} 剩余约 {fmt(el / f * (1 - f))}{rec} {note}"
def post_line(n, g, note):
    j = f"{D}/fsvae_runs/{n}/metrics_posthoc.json"; p = f"{D}/logs/posthoc_metrics_{n.replace('fsvae_', '')}.log"
    if os.path.exists(j) and (not os.path.exists(p) or os.path.getmtime(j) >= os.path.getmtime(p) - 5):
        r = json.load(open(j))
        return 1, f"{n:16s} GPU{g} {bar(1, 20)}  完成  IS {r['IS_mean']:.3f}±{r['IS_std']:.3f}  AE-FD {r['AE_FD']:.2f}  FID {r['FID']:.2f}  ({r['seconds']:.0f}s) {note}"
    if not os.path.exists(p): return 0, f"{n:16s} GPU{g} {bar(0, 20)}  未启动 {note}"
    b = tail(p, 20000)
    if b"Traceback" in b: return 0, f"{n:16s} GPU{g} {bar(0, 20)}  出错! 见 {p}"
    done = [k for k in (b"IS ", b"AE-FD ", b"FID ") if re.search(rb"(?m)^" + k + rb"[\d.]", b)]
    stage = ["IS", "AE-FD", "FID"][min(len(done), 2)]; m = rxp.findall(b)
    sub = int(m[-1][0]) / max(1, int(m[-1][1])) if m and len(done) else 0
    f = (len(done) + sub) / 3
    return f, f"{n:16s} GPU{g} {bar(f, 20)}  正在算 {stage} {note}"
EVAL = [("fsvae_mnist_s0", 1), ("fsvae_fmnist_s0", 1), ("fsvae_mnist_s1", 2), ("fsvae_fmnist_s1", 2), ("fsvae_mnist_s2", 3), ("fsvae_fmnist_s2", 3)]
STEPS = [("checks ok", "检查通过"), ("forward eval", "前向 eval"), ("forward train", "前向 train"), ("forward aux", "前向 aux"),
         ("cv", "CV 1/4"), ("cv", "CV 2/4"), ("cv", "CV 3/4"), ("cv", "CV 4/4"), ("learned done", "学习分数"), ("crc done", "CRC"), ("done", "完成")]
SW = [2, 95, 23, 5, 29, 31, 27, 32, 15, 1, 2]   # stage-1 step durations (s), used as weights
def eval_line(n, g):
    p = f"{D}/logs/eval_{n}.log"
    if not os.path.exists(p): return 0, 0, f"{n:16s} GPU{g} {bar(0)}  排队中（同卡前一个模型完成后开始）"
    txt = open(p, errors="replace").read()
    if "Traceback" in txt: return 0, 0, f"{n:16s} GPU{g} {bar(0)}  出错! 见 logs/eval_{n}.log"
    k = 0; sec = 0
    for l in txt.splitlines():
        m = re.match(r"\[\s*(\d+)s\] (.*)", l)
        if m and k < len(STEPS) and m.group(2).startswith(STEPS[k][0]): sec = int(m.group(1)); k += 1
    f = sum(SW[:k]) / sum(SW); el = time.time() - os.path.getctime(p)
    if k == len(STEPS):
        r = re.search(r"\] done (\{.*\})", txt); return 1, 1, f"{n:16s} GPU{g} {bar(1)}  完成 ({sec}s)  节省%: {r.group(1) if r else ''}"
    eta = f" 剩余约 {fmt(el / f * (1 - f))}" if f > 0.05 else ""
    return f, 0, f"{n:16s} GPU{g} {bar(f)}  {STEPS[k - 1][1] if k else '启动/检查中'}  已用 {fmt(el)}{eta}"
while True:
    out = ["\x1b[H\x1b[J第 2 步：官方 FSVAE   " + time.strftime("%m-%d %H:%M:%S"), "", "① 训练（6 个模型 × 150 轮）"]
    tot = 0
    for n, g, note in NAMES:
        f, s = train_line(n, g, note); tot += f; out.append("  " + s)
    out += [f"  训练总进度 {bar(tot / len(NAMES), 40)}", "  （论文 MNIST/FMNIST 测试重建 0.031，[-1,1] 尺度）", "",
            "② 补算最后一轮 IS / AE-FD / FID（官方指标代码，种子 12345）"]
    tp = 0
    for n, g, note in POST:
        f, s = post_line(n, g, note); tp += f; out.append("  " + s)
    out += [f"  补算总进度 {bar(tp / len(POST), 40)}",
            "  （mnist_s0 训练日志第150轮: IS 5.898  AE-FD 45.38  FID 97.86；论文 FMNIST: IS 4.551  AE-FD 15.75  FID 90.12）"]
    out += ["", "③ 分析 analyze_model.py --kind fsvae（同一 PROTOCOL；每卡 2 个模型依次跑）"]
    te = 0; nd = 0
    for n, g in EVAL:
        f, d, s2 = eval_line(n, g); te += f; nd += d; out.append("  " + s2)
    out += [f"  分析总进度 {nd}/6 完成 {bar(te / len(EVAL), 40)}"]
    print("\n".join(out), flush=True)
    if "--once" in sys.argv: break
    time.sleep(10)
