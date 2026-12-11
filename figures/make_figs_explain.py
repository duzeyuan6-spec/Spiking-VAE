"""Fig 9 (PROTOCOL §9): (left) H1 — seed share of R'_t at t=1..4 under raw / log / energy-normalized, own baseline vs official;
(right) H2 — CRC-stop-weighted seed share of D_t (learned score) vs learned/oracle CRC saving, 24 models.
Input results/stage2/explain/*.csv (explain_p2.py); data copied to figures/data/explain/. usage: $PY figures/make_figs_explain.py"""
import os, shutil, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "/mnt/ssd2/dzy/exp_paper/results/stage2/explain"; F = "/mnt/ssd2/dzy/exp_paper/figures"; DD = f"{F}/data/explain"; os.makedirs(DD, exist_ok=True)
for f in ("a_transforms.csv", "b_brightness.csv", "c_weighted.csv", "d_points.csv", "summary.json"): shutil.copy(f"{R}/{f}", f"{DD}/{f}")
A, P = pd.read_csv(f"{DD}/a_transforms.csv"), pd.read_csv(f"{DD}/d_points.csv"); S = json.load(open(f"{DD}/summary.json"))
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
# left: H1
a = ax[0]; TR = [("raw", "raw"), ("log", "log(R' + 1e-6)"), ("energy", "R' / mean(x²)")]
grp = [("own", "mnist", "final", "own MNIST"), ("own", "fmnist", "final", "own FMNIST"), ("official", "mnist", "official", "official MNIST"),
       ("official", "fmnist", "official", "official FMNIST")]
x = np.arange(len(grp)); w = 0.26
for k, (tr, tn) in enumerate(TR):
    g = A[(A.quantity == "Rp8") & (A.images == "all") & (A["transform"] == tr) & (A.t <= 4)]
    per = [g[(g.family == f) & (g.dataset == d) & (g.variant == v)].groupby("seed").seed_share.mean() for f, d, v, _ in grp]
    a.bar(x + (k - 1) * w, [p.mean() for p in per], w * 0.92, color=COL[k], label=tn)
    for xi, p in zip(x, per): a.scatter(np.full(len(p), xi + (k - 1) * w), p, s=8, color=INK, zorder=3)
a.axhline(0.5, color=INK2, lw=1, ls="--")
a.set(xticks=x, xticklabels=[g[3] for g in grp], ylim=(0, 1), ylabel="seed share of variance, mean over t = 1..4",
      title=f"H1 (scale effect): {S['H1']['verdict'] == '不支持' and 'not supported' or S['H1']['verdict']}")
a.legend(fontsize=8, loc="upper right")
# right: H2
a = ax[1]; m = S["H2"]["tests"]["x_wshare_D|y_frac_of_oracle|all24"]; o = S["H2"]["tests"]["x_wshare_D|y_frac_of_oracle|own18"]
MK = {"final": "o", "linear": "s", "mix": "^", "official": "D"}
for (fam, d, v), g in P.groupby(["family", "dataset", "variant"]):
    a.scatter(g.x_wshare_D, g.y_frac_of_oracle, s=30, marker=MK[v], color=COL[0] if fam == "own" else COL[1],
              facecolor="none" if d == "fmnist" else None, linewidth=1.3, label=f"{fam} {d} {v}")
a.set(xlabel="stop-weighted seed share of D_t (learned score, CRC, mean over α)", ylabel="learned / oracle CRC saving (%, mean over α)",
      title="H2: seed share vs share of the oracle bound")
a.text(0.03, 0.42, f"all 24: Spearman ρ = {m['rho']:.2f}, cluster-bootstrap 95% CI [{m['cluster_boot_ci'][0]:.2f}, {m['cluster_boot_ci'][1]:.2f}]\n"
                   f"own 18 only: ρ = {o['rho']:.2f}, CI [{o['cluster_boot_ci'][0]:.2f}, {o['cluster_boot_ci'][1]:.2f}]\n"
                   "8 clusters (dataset × training variant), 3 seeds each — points are not independent",
       transform=a.transAxes, fontsize=7.5, color=INK, va="center")
a.legend(fontsize=6.5, ncol=2, loc="upper right")
fig.suptitle("Fig 9  Why is P2 model-dependent? (PROTOCOL §9, pre-registered)", color=INK)
fig.text(0.01, 0.005, "test 10000 images × 5 sampling seeds per model; filled = MNIST, open = Fashion-MNIST; dots on bars = training seeds",
         fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/fig9_explain_p2.png", dpi=200); plt.close(fig); print("ok")
