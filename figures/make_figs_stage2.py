"""Stage 2 figures 6-8. Inputs: results/stage2/aggregate/*.csv (aggregate_stage2.py), results/stage2/ltt/ltt_all.csv (ltt_supplement.py).
Copies the exact data into figures/data/stage2/. usage: $PY figures/make_figs_stage2.py"""
import os, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "/mnt/ssd2/dzy/exp_paper/results/stage2"; F = "/mnt/ssd2/dzy/exp_paper/figures"; DD = f"{F}/data/stage2"; os.makedirs(DD, exist_ok=True)
for f in ("aggregate/p2_all.csv", "aggregate/curves_all.csv", "aggregate/models.csv", "aggregate/crc_all.csv", "aggregate/table2.csv",
          "aggregate/table2.md", "ltt/ltt_all.csv"):
    shutil.copy(f"{R}/{f}", f"{DD}/{os.path.basename(f)}")
P2, CU, L = (pd.read_csv(f"{DD}/{f}") for f in ("p2_all.csv", "curves_all.csv", "ltt_all.csv"))
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 2, "legend.frameon": False})
DS = {"mnist": "MNIST", "fmnist": "Fashion-MNIST"}; FAM = {"own": "own FSVAE-like (baseline)", "official": "official FSVAE"}
note = lambda fig, s: fig.text(0.01, 0.005, s, fontsize=7, color=INK2, ha="left", va="bottom")

# Fig 6: P2 seed share of variance vs t, own baseline vs official (quantity D and R'_8), band = min–max over 3 training seeds
fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
for j, (d, dn) in enumerate(DS.items()):
    for i, (q, qn) in enumerate((("D", "D_t (excess over R'_T)"), ("Rp8", "R'_t = MSE(x̂_t, x̄8)"))):
        a = ax[i, j]
        for k, (fm, fn) in enumerate(FAM.items()):
            g = P2[(P2.family == fm) & (P2.dataset == d) & (P2.quantity == q)].groupby("t").seed_var_frac
            a.fill_between(g.min().index, g.min(), g.max(), color=COL[k], alpha=0.2, lw=0)
            a.plot(g.mean().index, g.mean(), color=COL[k], marker="o", ms=3.5, label=fn)
        a.axhline(0.5, color=INK2, lw=1, ls="--")
        a.set(ylim=(0, 1), title=f"{dn}: {qn}", xlabel="t" if i else None, ylabel="sampling-seed share of variance" if j == 0 else None)
ax[0, 0].legend(loc="lower right", fontsize=8)
fig.suptitle("Fig 6  P2: share of variance due to the sampling seed (line = mean, band = min–max over 3 training seeds)", color=INK)
note(fig, "each model: 100 test images × 5 sampling seeds; own = 6 stage-1 baseline models, official = 6 official FSVAE models (3 seeds × 2 datasets)")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/fig6_p2_official.png", dpi=200); plt.close(fig)

# Fig 7: mean error curve L_t (relative to L_T) — context for P2/P3: official FSVAE starts much worse at small t
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for a, (d, dn) in zip(ax, DS.items()):
    for k, (fm, fn) in enumerate(FAM.items()):
        g = CU[(CU.family == fm) & (CU.dataset == d)]
        for s, gs in g.groupby("seed"):
            a.plot(gs.t, gs.L_mean / gs.L_mean.iloc[-1], color=COL[k], lw=1.5, alpha=0.85, label=fn if s == 0 else None)
    a.set(yscale="log", xlabel="t", title=dn, ylabel="L_t / L_T (mean MSE to x, test set)" if d == "mnist" else None)
ax[0].legend(fontsize=8)
fig.suptitle("Fig 7  Anytime reconstruction error, normalized by its value at T = 16 (one line per training seed)", color=INK)
note(fig, "test 10000 images, k=0 trajectory; 12 models")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/fig7_curves_official.png", dpi=200); plt.close(fig)

# Fig 8: LTT vs CRC over all 24 models: fraction of splits with test truncated loss > α, and extra steps of LTT
L["grp"] = np.where(L.family == "official", "official FSVAE (6)", "own (18)")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
cs = sorted(L.c.unique()); x = np.arange(len(cs)); w = 0.38
for k, (col, name) in enumerate((("crc_frac_trunc_gt_alpha", "CRC"), ("ltt_frac_trunc_gt_alpha", "LTT (δ = 0.1)"))):
    v = [L[(L.c == c) & (L.crc_feasible if name == "CRC" else L.ltt_feasible)][col] for c in cs]
    ax[0].bar(x + (k - 0.5) * w, [vi.mean() for vi in v], w * 0.92, color=COL[k], label=name)
    ax[0].scatter(np.repeat(x + (k - 0.5) * w, [len(vi) for vi in v]), np.concatenate(v), s=4, color=INK2, alpha=0.4, zorder=3)
ax[0].axhline(0.1, color=INK2, lw=1, ls="--"); ax[0].text(-0.45, 0.105, "δ = 0.1", ha="left", va="bottom", fontsize=8, color=INK2)
mx = L[L.ltt_feasible].ltt_frac_trunc_gt_alpha.max()
ax[0].text(0.02, 0.80, f"LTT: max over all {int(L.ltt_feasible.sum())} feasible cases = {mx:g}", transform=ax[0].transAxes, fontsize=8, color=INK)
ax[0].set(xticks=x, xticklabels=[f"{c:g}" for c in cs], xlabel="relative α (c)", ylabel="fraction of 200 splits with risk > α")
ax[0].legend(fontsize=8, loc="upper left")
for k, (gname, g) in enumerate(L[L.ltt_feasible & L.crc_feasible].groupby("grp")):
    m = g.groupby("c").ltt_delta_steps_pct.agg(["mean", "min", "max"])
    xi = np.array([cs.index(c) for c in m.index])
    ax[1].errorbar(xi + (k - 0.5) * 0.15, m["mean"], yerr=[m["mean"] - m["min"], m["max"] - m["mean"]], color=COL[k + 2],
                   marker="o", ms=4, capsize=2, lw=1.5, label=gname)
ax[1].set(xticks=x, xticklabels=[f"{c:g}" for c in cs], xlabel="relative α (c)", ylabel="extra mean steps of LTT vs CRC (%)", ylim=(0, None))
ax[1].legend(fontsize=8)
ninf = int((~L.ltt_feasible).sum())
fig.suptitle("Fig 8  Learn-then-Test vs CRC (PROTOCOL §8): split-level violations and extra steps (dot / bar = model × score)", color=INK)
note(fig, f"24 models × 4 scores × 7 α; truncated loss on the 5000-image test half; LTT infeasible in {ninf} cases (c = 0.0025, α' < log(1/δ)/n), excluded")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/fig8_ltt.png", dpi=200); plt.close(fig)
print("ok")
