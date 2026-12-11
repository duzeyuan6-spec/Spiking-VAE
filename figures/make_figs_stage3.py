"""Fig 10 (stage 3, option A): official pretrained CelebA FSVAE (1 model) next to the 6 official MNIST/FMNIST models of stage 2.
(a) P2 seed share of D_t vs t; (b) P3 CRC saving vs relative alpha c (oracle, learned); (c) H2 scatter: 24 stage-2 models + CelebA point
(CelebA is plotted only, not added to the H2 test, PLAN §7).
Inputs: results/stage3/{fsvae_celeba_demo,explain}, results/stage2/{aggregate,explain}; data copied to figures/data/stage3/.
usage: $PY figures/make_figs_stage3.py"""
import os, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

E = "/mnt/ssd2/dzy/exp_paper"; F = f"{E}/figures"; DD = f"{F}/data/stage3"; os.makedirs(DD, exist_ok=True)
src = {"celeba_p2.csv": f"{E}/results/stage3/fsvae_celeba_demo/p2.csv", "celeba_crc.csv": f"{E}/results/stage3/fsvae_celeba_demo/crc.csv",
       "celeba_d_points.csv": f"{E}/results/stage3/explain/d_points.csv", "stage2_p2_all.csv": f"{E}/results/stage2/aggregate/p2_all.csv",
       "stage2_crc_all.csv": f"{E}/results/stage2/aggregate/crc_all.csv", "stage2_d_points.csv": f"{E}/results/stage2/explain/d_points.csv"}
for k, v in src.items(): shutil.copy(v, f"{DD}/{k}")
cp2, ccrc, cpt = (pd.read_csv(f"{DD}/{k}") for k in ("celeba_p2.csv", "celeba_crc.csv", "celeba_d_points.csv"))
p2, crc, pts = (pd.read_csv(f"{DD}/{k}") for k in ("stage2_p2_all.csv", "stage2_crc_all.csv", "stage2_d_points.csv"))
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
# (a) P2
a = ax[0]
for k, d in enumerate(["mnist", "fmnist"]):
    g = p2[(p2.family == "official") & (p2.dataset == d) & (p2.quantity == "D")]
    for s, gs in g.groupby("seed"): a.plot(gs.t, gs.seed_var_frac, color=COL[k], lw=1, alpha=0.6, label=f"official {d.upper()} (3 seeds)" if s == g.seed.min() else None)
g = cp2[cp2.quantity == "D"]; a.plot(g.t, g.seed_var_frac, color=COL[1 + 1], lw=2, marker="o", ms=3, label="official CelebA (1 model)")
a.axhline(0.5, color=INK2, lw=1, ls="--")
a.set(xlabel="step t", ylabel="seed share of Var(D_t)", ylim=(0, 1), title="(a) P2: seed share of D_t")
a.legend(fontsize=7.5, loc="lower right")
# (b) P3
a = ax[1]; cs = sorted(ccrc.c.unique()); xi = np.arange(len(cs))
for k, (sc, ls) in enumerate([("oracle", "--"), ("learned", "-")]):
    o = crc[(crc.family == "official") & (crc.score == sc)].groupby(["dataset", "c"]).saved_pct
    for j, d in enumerate(["mnist", "fmnist"]):
        m = o.mean().loc[d].reindex(cs); a.plot(xi, m.values, color=COL[j], ls=ls, lw=1, alpha=0.7,
                                                label=f"{d.upper()} {sc} (mean of 3)")
    g = ccrc[ccrc.score == sc].set_index("c").saved_pct.reindex(cs); a.plot(xi, g.values, color=COL[2], ls=ls, lw=2, marker="o", ms=3, label=f"CelebA {sc}")
a.axhline(5, color=INK2, lw=1, ls=":"); a.axhline(0, color=INK2, lw=0.6)
a.set(xticks=xi, xticklabels=[str(c) for c in cs], xlabel="relative α (c)", ylabel="CRC saving vs risk-matched fixed T (%)",
      title="(b) P3: CRC saving, oracle (dashed) vs learned (solid)")
a.legend(fontsize=6.5, ncol=2, loc="upper center")
# (c) H2
a = ax[2]; MK = {"final": "o", "linear": "s", "mix": "^", "official": "D"}
for (fam, d, v), g in pts.groupby(["family", "dataset", "variant"]):
    a.scatter(g.x_wshare_D, g.y_frac_of_oracle, s=26, marker=MK[v], color=COL[0] if fam == "own" else COL[1],
              facecolor="none" if d == "fmnist" else None, linewidth=1.2, label=f"{fam} {d} {v}")
a.scatter(cpt.x_wshare_D, cpt.y_frac_of_oracle, s=140, marker="*", color=COL[2], edgecolor=INK, linewidth=0.6, zorder=4,
          label="official CelebA (not in test)")
a.set(xlabel="stop-weighted seed share of D_t (learned, CRC, mean over α)", ylabel="learned / oracle CRC saving (%, mean over α)",
      title="(c) H2 points: 24 stage-2 models + CelebA")
a.legend(fontsize=6, ncol=2, loc="upper right")
fig.suptitle("Fig 10  Official pretrained CelebA FSVAE (1 model, training seed unknown) vs official MNIST/FMNIST (3 seeds each)", color=INK)
fig.text(0.01, 0.005, "CelebA: test split first 10000 images × 5 sampling seeds; MNIST/FMNIST: test 10000 × 5; CRC 200 splits, n_cal 5000",
         fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/fig10_celeba.png", dpi=200); plt.close(fig); print("ok")
