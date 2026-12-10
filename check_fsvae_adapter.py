"""Stage 2 adapter checks for the official FSVAE (PLAN.md §3): run in BOTH envs (fsvae_official torch 1.7.1, $PY torch 2.5.1).
 1) bit-equality with the official forward (recorded torch.randint draws as U)
 2) truncation equivalence (true t-step run vs readout at t), max diff <= 1e-5
 3) noise prefix consistency
 4) dumps x̂ for a fixed batch + fixed U to <out>/xh_<torch>.npy for the cross-env comparison
usage: python check_fsvae_adapter.py --ckpt <run>/checkpoint/<name>/checkpoint.pth --dataset mnist --out <dir>
"""
import argparse, json, os, sys
sys.path.insert(0, "/mnt/ssd2/dzy/exp_paper")
import numpy as np, torch, adapters
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
M = adapters.load("fsvae", a.ckpt); ds = adapters.get_dataset(a.dataset, False)
x = torch.stack([ds[i][0] for i in range(250)]).cuda()
r = dict(torch=torch.__version__, preproc=adapters._PREPROC["mode"], x_range=[float(x.min()), float(x.max())])
r["official_equiv"] = [M.check_official_equiv(x[:50], seed=s) for s in (0, 1)]
U = M.noise(range(250)); full = M.run(x, U)["xh"]
r["trunc_maxdiff"] = max(float((M.run(x[:16], U[:16], n_steps=t)["xh"][:, -1] - full[:16, t - 1]).abs().max()) for t in range(1, M.T + 1))
r["prefix_ok"] = all(M.noise_prefix_ok(s, t) for s in (0, 12345, 4_000_007) for t in range(1, M.T + 1))
o = M.run(x, U); np.save(f"{a.out}/xh_{torch.__version__.split('+')[0]}.npy", o["xh"].cpu().numpy())
np.save(f"{a.out}/z_{torch.__version__.split('+')[0]}.npy", o["z"].cpu().numpy())
r["L_t_first8"] = [float(v) for v in ((o["xh"] - x.flatten(1)[:, None]) ** 2).mean((0, 2))[:8].cpu()]
r["L_T"] = float(((o["xh"][:, -1] - x.flatten(1)) ** 2).mean())
print(json.dumps(r, indent=1)); json.dump(r, open(f"{a.out}/check_{torch.__version__.split('+')[0]}.json", "w"), indent=1)
