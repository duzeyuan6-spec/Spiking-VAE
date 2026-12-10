"""Stage 1 aggregation: 18 models (mnist/fmnist x final/linear/mix x seeds 0,1,2).
Reads results/stage1/<ds>_<w>_s<k>/{metrics.json,crc.csv,curves.csv,p2.csv,p4.csv};
writes results/stage1/aggregate/: models.csv, crc_all.csv, curves_all.csv, p2_all.csv, p4_all.csv,
table1.csv, table1.md, answers.json.  usage: $PY aggregate_stage1.py
"""
import json, os, itertools, hashlib, sys
import numpy as np, pandas as pd
from scipy import stats

R = "/mnt/ssd2/dzy/exp_paper/results/stage1"; O = f"{R}/aggregate"; os.makedirs(O, exist_ok=True)
DS, VAR, SEEDS = ("mnist", "fmnist"), ("final", "linear", "mix"), (0, 1, 2)
SC = ("oracle", "learned", "out", "post_best")

rows, crc, cur, p2, p4 = [], [], [], [], []
for d, w, s in itertools.product(DS, VAR, SEEDS):
    n = f"{d}_{w}_s{s}"; p = f"{R}/{n}"; m = json.load(open(f"{p}/metrics.json"))
    tag = dict(dataset=d, variant=w, seed=s, model=n)
    r = dict(tag, ckpt=m["meta"]["ckpt"], ckpt_sha256=m["meta"]["ckpt_sha256"], train_seed=m["meta"]["train_args"].get("seed"),
             check_trunc=m["meta"]["check_truncation_maxdiff"], check_prefix=m["meta"]["check_noise_prefix_ok"],
             L_T=m["P3"]["L_T"], L_1=m["P3"]["L_t"][0], L_2=m["P3"]["L_t"][1], L_4=m["P3"]["L_t"][3], L_8=m["P3"]["L_t"][7],
             post_best=m["P3"]["post_best"])
    for sc in SC:
        r[f"uncal_{sc}"] = m["P3"]["scores"][sc]["uncal_max_saved_pct"]
        r[f"rho_{sc}"] = m["P3"]["scores"][sc]["within_t_rho_Denv"]
        r[f"P1_maxratio_{sc}"] = m["P1"]["summary"][sc]["max_ratio_risk_alpha"]
        r[f"P1_maxfrac_{sc}"] = m["P1"]["summary"][sc]["max_frac_split_gt_alpha"]
        r[f"P1_ninfeas_{sc}"] = m["P1"]["summary"][sc]["n_infeasible"]
    for q in ("R", "Rp8", "D"):
        r[f"P2_{q}_min"] = m["P2"]["by_quantity"][q]["min"]; r[f"P2_{q}_max"] = m["P2"]["by_quantity"][q]["max"]
    cm = {(x["budget"], x["K"]): x for x in m["P4"]["compute_matched"]}
    r["P4_2x8_vs_1x16_pct"] = cm[(16, 2)]["L_rel_pct"]; r["P4_2x2_vs_1x4_pct"] = cm[(4, 2)]["L_rel_pct"]
    r["P4_cm_min_rel_pct"] = min(x["L_rel_pct"] for x in m["P4"]["compute_matched"])
    lm = m["P4"]["latency_matched"]
    r["P4_lat_K8_min"] = min(x["L_gain_K8_pct"] for x in lm); r["P4_lat_K8_max"] = max(x["L_gain_K8_pct"] for x in lm)
    r["P4_lat_K2_min"] = min(x["L_gain_K2_pct"] for x in lm); r["P4_lat_K2_max"] = max(x["L_gain_K2_pct"] for x in lm)
    rows.append(r)
    for f, L in (("crc.csv", crc), ("curves.csv", cur), ("p2.csv", p2), ("p4.csv", p4)):
        t = pd.read_csv(f"{p}/{f}")
        for k, v in tag.items(): t.insert(0, k, v) if k not in t else None
        L.append(t)
M = pd.DataFrame(rows)
C = pd.concat(crc); C.to_csv(f"{O}/crc_all.csv", index=False)
pd.concat(cur).to_csv(f"{O}/curves_all.csv", index=False)
pd.concat(p2).to_csv(f"{O}/p2_all.csv", index=False)
pd.concat(p4).to_csv(f"{O}/p4_all.csv", index=False)

# max CRC-calibrated saving over alpha (feasible only)
Cf = C[C.feasible.astype(str) == "True"]
for sc in SC:
    best = Cf[Cf.score == sc].groupby("model").saved_pct.max()
    M[f"crc_max_{sc}"] = M.model.map(best)
M.to_csv(f"{O}/models.csv", index=False)

ms = lambda x: f"{np.mean(x):.4g} ± {np.std(x, ddof=1):.2g}"
T1 = []
for d, w in itertools.product(DS, VAR):
    g = M[(M.dataset == d) & (M.variant == w)]
    T1.append(dict(dataset=d, variant=w, n_seeds=len(g),
                   L_T=ms(g.L_T), L_1=ms(g.L_1), L_4=ms(g.L_4),
                   oracle_uncal_pct=ms(g.uncal_oracle), oracle_crc_max_pct=ms(g.crc_max_oracle),
                   learned_uncal_pct=ms(g.uncal_learned), learned_crc_max_pct=ms(g.crc_max_learned),
                   out_crc_max_pct=ms(g.crc_max_out), post_crc_max_pct=ms(g.crc_max_post_best),
                   P1_max_risk_over_alpha=f"{g[[f'P1_maxratio_{s}' for s in SC]].values.max():.3f}",
                   P2_seedshare_D=f"{g.P2_D_min.min():.2f}–{g.P2_D_max.max():.2f}",
                   P4_2x8_vs_1x16_pct=ms(g.P4_2x8_vs_1x16_pct),
                   P4_latK8_gain_pct=f"{g.P4_lat_K8_min.min():.0f}–{g.P4_lat_K8_max.max():.0f}"))
T1 = pd.DataFrame(T1); T1.to_csv(f"{O}/table1.csv", index=False)
open(f"{O}/table1.md", "w").write("\n".join(["| " + " | ".join(T1.columns) + " |", "|" + "---|" * len(T1.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in T1.values]) + "\n")

A = {}
# Q1: P3 bound variation across seeds
A["Q1_oracle_bound"] = {f"{d}_{w}": dict(per_seed=[round(v, 2) for v in M[(M.dataset == d) & (M.variant == w)].sort_values("seed").uncal_oracle],
                                          crc_max_per_seed=[round(v, 2) for v in M[(M.dataset == d) & (M.variant == w)].sort_values("seed").crc_max_oracle])
                        for d, w in itertools.product(DS, VAR)}
# Q2: bound gain of linear/mix over baseline, every seed?
A["Q2_bound_gain"] = {}
for d in DS:
    b = M[(M.dataset == d) & (M.variant == "final")].sort_values("seed")
    for w in ("linear", "mix"):
        g = M[(M.dataset == d) & (M.variant == w)].sort_values("seed")
        for key in ("uncal_oracle", "crc_max_oracle"):
            A["Q2_bound_gain"][f"{d}_{w}_{key}"] = dict(
                paired_diff_pp=[round(x, 2) for x in g[key].values - b[key].values],
                all_seeds_above_baseline_max=bool(g[key].min() > b[key].max()),
                mean_diff_pp=round(g[key].mean() - b[key].mean(), 2),
                welch_p=float(stats.ttest_ind(g[key], b[key], equal_var=False).pvalue))
# Q3: L_T change vs training randomness (also L_t at small t)
A["Q3_L"] = {}
for d in DS:
    b = M[(M.dataset == d) & (M.variant == "final")]
    for w in ("linear", "mix"):
        g = M[(M.dataset == d) & (M.variant == w)]
        for key in ("L_T", "L_1", "L_4", "L_8"):
            A["Q3_L"][f"{d}_{w}_{key}"] = dict(
                rel_change_pct=round(100 * (g[key].mean() / b[key].mean() - 1), 2),
                base_cv_pct=round(100 * b[key].std(ddof=1) / b[key].mean(), 2),
                var_cv_pct=round(100 * g[key].std(ddof=1) / g[key].mean(), 2),
                ranges_separate=bool(g[key].min() > b[key].max() or g[key].max() < b[key].min()),
                welch_p=float(stats.ttest_ind(g[key], b[key], equal_var=False).pvalue))
# Q4: fraction of (model, alpha) combos with CRC saving > 5%
A["Q4_frac_gt5"] = {}
for sc in SC:
    c = C[C.score == sc]; ok = c.feasible.astype(str) == "True"; gt = ok & (c.saved_pct > 5)
    A["Q4_frac_gt5"][sc] = dict(n_combos=int(len(c)), n_feasible=int(ok.sum()), n_gt5=int(gt.sum()), frac=round(gt.mean(), 4),
                                by_group={f"{d}_{w}": f"{int((gt & (c.dataset == d) & (c.variant == w)).sum())}/{int(((c.dataset == d) & (c.variant == w)).sum())}"
                                          for d, w in itertools.product(DS, VAR)},
                                max_pct=round(c[ok].saved_pct.max(), 2), median_pct=round(c[ok].saved_pct.median(), 2))
# P1 overall
P1c = [f"P1_maxratio_{s}" for s in SC]
A["P1"] = dict(max_risk_over_alpha=float(M[P1c].values.max()), max_frac_split_gt_alpha=float(M[[f"P1_maxfrac_{s}" for s in SC]].values.max()),
               n_infeasible=int(M[[f"P1_ninfeas_{s}" for s in SC]].values.sum()), n_model_score_alpha=int(len(C)),
               checks_trunc_max=float(M.check_trunc.max()), checks_prefix_all=bool(M.check_prefix.all()))
A["P2"] = {q: dict(min=round(M[f"P2_{q}_min"].min(), 3), max=round(M[f"P2_{q}_max"].max(), 3),
                   n_models_min_gt_half=int((M[f"P2_{q}_min"] > 0.5).sum())) for q in ("R", "Rp8", "D")}
A["P4"] = dict(models_all_compute_matched_worse=int((M.P4_cm_min_rel_pct > 0).sum()),
               P4_2x8_range=[round(M.P4_2x8_vs_1x16_pct.min(), 2), round(M.P4_2x8_vs_1x16_pct.max(), 2)],
               latK8_range=[round(M.P4_lat_K8_min.min(), 1), round(M.P4_lat_K8_max.max(), 1)],
               latK2_range=[round(M.P4_lat_K2_min.min(), 1), round(M.P4_lat_K2_max.max(), 1)])
A["post_best_choice"] = M.groupby("post_best").model.apply(list).to_dict()
A["meta"] = dict(script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), cmd=" ".join(sys.argv),
                 n_models=len(M), pandas=pd.__version__, numpy=np.__version__)
json.dump(A, open(f"{O}/answers.json", "w"), indent=1, ensure_ascii=False)
print(T1.to_string()); print(json.dumps(A, indent=1, ensure_ascii=False))
