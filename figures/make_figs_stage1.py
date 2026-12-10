"""Stage 1 figures 1-5 + table 1. Input: results/stage1/aggregate/*.csv (from aggregate_stage1.py).
Copies the exact data used for each figure into figures/data/. usage: $PY figures/make_figs_stage1.py"""
import os, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

A = "/mnt/ssd2/dzy/exp_paper/results/stage1/aggregate"; F = "/mnt/ssd2/dzy/exp_paper/figures"; DD = f"{F}/data"
os.makedirs(DD, exist_ok=True)
for f in ("crc_all.csv", "curves_all.csv", "p2_all.csv", "p4_all.csv", "models.csv", "table1.csv", "table1.md"):
    shutil.copy(f"{A}/{f}", f"{DD}/{f}")
C, CU, P2, P4, M = (pd.read_csv(f"{DD}/{f}") for f in ("crc_all.csv", "curves_all.csv", "p2_all.csv", "p4_all.csv", "models.csv"))
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # reference categorical slots 1-4, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 2, "legend.frameon": False})
DS = {"mnist": "MNIST", "fmnist": "Fashion-MNIST"}; VAR = {"final": "baseline (final)", "linear": "linear", "mix": "mix"}
VM = {"final": "o", "linear": "s", "mix": "^"}
SC = {"oracle": "oracle (D̃)", "learned": "learned", "out": "out", "post_best": "post_best"}
SM = {"oracle": "o", "learned": "s", "out": "D", "post_best": "^"}
note = lambda fig, s: fig.text(0.01, 0.005, s, fontsize=7, color=INK2, ha="left", va="bottom")
NOTE = "18 models = 2 datasets × 3 training variants × 3 training seeds; eval: test 10000 images, k=0 trajectory; CRC: 200 splits, n_cal=5000"

# Fig 1 validity
C["ok"] = C.feasible.astype(str) == "True"
fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
for a, (d, dn) in zip(ax, DS.items()):
    c = C[(C.dataset == d) & C.ok]
    lim = [c.alpha.min() * 0.6, c.alpha.max() * 1.6]
    a.plot(lim, lim, color=INK2, lw=1, ls="--", label="y = α")
    for i, (s, sn) in enumerate(SC.items()):
        x = c[c.score == s]
        a.scatter(x.alpha, x.risk_mean, s=22, marker=SM[s], color=COL[i], edgecolor="white", linewidth=0.6, label=sn, alpha=0.9)
    a.set(xscale="log", yscale="log", xlim=lim, xlabel="target risk α", ylabel="realized risk (mean over 200 splits)", title=dn)
    a.text(0.98, 0.03, f"max risk/α = {(c.risk_mean / c.alpha).max():.3f}\nn = {len(c)} (model, score, α)", transform=a.transAxes,
           ha="right", va="bottom", fontsize=8, color=INK)
ax[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Fig 1  CRC validity: realized excess-consistency risk vs α", color=INK); note(fig, NOTE)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/fig1_validity.png", dpi=200); plt.close(fig)

# Fig 2 seed share of variance vs t
QN = {"R": "R_t = MSE(x̂_t, x̂_T)", "Rp8": "R'_t = MSE(x̂_t, x̄8)", "D": "D_t = max(R'_t − R'_T, 0)"}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for a, (d, dn) in zip(ax, DS.items()):
    for i, (q, qn) in enumerate(QN.items()):
        p = P2[(P2.dataset == d) & (P2.quantity == q)].groupby("t").seed_var_frac
        m, lo, hi = p.mean(), p.min(), p.max()
        a.fill_between(m.index, lo, hi, color=COL[i], alpha=0.15, lw=0)
        a.plot(m.index, m, color=COL[i], marker="os^"[i], ms=4, label=qn)
    a.axhline(0.5, color=INK2, lw=1, ls="--")
    a.set(xlabel="time step t", title=dn, ylim=(0, 1.02)); a.set_xticks([1, 4, 8, 12, 16])
ax[0].set_ylabel("seed share of variance"); ax[0].legend(loc="lower left", fontsize=8)
fig.suptitle("Fig 2  Variance decomposition: share from sampling seed (line = mean, band = min–max over 9 models)", color=INK, fontsize=9.5)
note(fig, "100 test images × 5 sampling seeds (k=0..4) per model; 9 models per dataset")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{F}/fig2_variance.png", dpi=200); plt.close(fig)

# Fig 3 savings vs relative alpha
fig, ax = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey="row")
for r, d in enumerate(DS):
    for k, w in enumerate(VAR):
        a = ax[r, k]
        for i, s in enumerate(SC):
            g = C[(C.dataset == d) & (C.variant == w) & (C.score == s)].groupby("c").saved_pct
            m, sd = g.mean(), g.std(ddof=1)
            a.errorbar(m.index, m, yerr=sd, color=COL[i], marker=SM[s], ms=4, capsize=2, lw=1.6, label=SC[s])
        a.axhline(5, color=INK2, lw=1, ls="--"); a.axhline(0, color=INK2, lw=0.6)
        a.set(xscale="log", title=f"{DS[d]} · {VAR[w]}")
        if r == 1: a.set_xlabel("relative α  c = α / mean_aux(D̃₁)")
ax[0, 0].legend(fontsize=7.5, loc="upper left")
fig.supylabel("compute saved vs risk-matched randomized fixed step (%)", fontsize=9, color=INK)
fig.suptitle("Fig 3  CRC-calibrated savings vs α (mean ± std over 3 training seeds; dashed = 5%)", color=INK); note(fig, NOTE)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/fig3_savings.png", dpi=200); plt.close(fig)

# Fig 4 anytime curves + L_T
fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), gridspec_kw=dict(height_ratios=[1.4, 1]))
for j, (d, dn) in enumerate(DS.items()):
    a = ax[0, j]
    for i, w in enumerate(VAR):
        g = CU[(CU.dataset == d) & (CU.variant == w)].groupby("t").L_mean
        a.fill_between(g.mean().index, g.min(), g.max(), color=COL[i], alpha=0.18, lw=0)
        a.plot(g.mean().index, g.mean(), color=COL[i], marker=VM[w], ms=3.5, label=VAR[w])
    a.set(yscale="log", xlabel="time step t", ylabel="L_t = pixel MSE(x̂_t, x)", title=dn); a.set_xticks([1, 4, 8, 12, 16])
    b = ax[1, j]
    for i, w in enumerate(VAR):
        v = M[(M.dataset == d) & (M.variant == w)].sort_values("seed")
        b.scatter(np.full(len(v), i) + (v.seed - 1) * 0.08, v.L_T, color=COL[i], marker=VM[w], s=30, edgecolor="white", zorder=3)
        b.hlines(v.L_T.mean(), i - 0.2, i + 0.2, color=INK, lw=1.2)
    b.set_xticks(range(3), list(VAR.values())); b.set(ylabel="L_T (t = 16)", xlim=(-0.5, 2.5)); b.grid(axis="x", visible=False)
ax[0, 0].legend(fontsize=8)
fig.suptitle("Fig 4  Anytime curves (band = min–max of 3 seeds) and full-T quality L_T (dots = seeds, bar = mean)", color=INK, fontsize=9.5)
note(fig, "test 10000 images, trajectory k=0; 3 training seeds per variant")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/fig4_anytime.png", dpi=200); plt.close(fig)

# Fig 5 K x t Pareto (baseline models)
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, (d, dn) in zip(ax, DS.items()):
    for i, K in enumerate(sorted(P4.K.unique())):
        g = P4[(P4.dataset == d) & (P4.variant == "final") & (P4.K == K)].groupby("compute").L
        a.errorbar(g.mean().index, g.mean(), yerr=g.std(ddof=1), color=COL[i], marker="osD^"[i], ms=3.5, capsize=2, lw=1.6, label=f"K = {K}")
    a.set(xscale="log", yscale="log", xlabel="compute = K × t (decoder passes)", ylabel="L(K, t) = MSE(mean of K x̂_t, x)", title=dn)
    a.set_xticks([1, 2, 4, 8, 16, 32, 64, 128], ["1", "2", "4", "8", "16", "32", "64", "128"])
ax[0].legend(fontsize=8)
fig.suptitle("Fig 5  K trajectories × t steps: equal compute → time wins; equal latency t → more K wins", color=INK, fontsize=9.5)
note(fig, "baseline models, 3 training seeds (mean ± std); test 10000 images, trajectories k=0..7")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/fig5_pareto.png", dpi=200); plt.close(fig)

shutil.copy(f"{DD}/table1.md", f"{F}/table1.md"); shutil.copy(f"{DD}/table1.csv", f"{F}/table1.csv")
print("figures written to", F)
