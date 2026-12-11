"""Stage 2 aggregation: 6 official FSVAE models (results/stage2/fsvae_<ds>_s<k>) side by side with the
6 stage-1 baseline models (results/stage1/<ds>_final_s<k>, own FSVAE-like, same PROTOCOL, same analyze_model.py).
Same per-model quantities as aggregate_stage1.py. Writes results/stage2/aggregate/: models.csv, crc_all.csv, curves_all.csv,
p2_all.csv, p4_all.csv, table2.csv, table2.md, answers.json.   usage: $PY aggregate_stage2.py
"""
import json, os, itertools, hashlib, sys
import numpy as np, pandas as pd

E = "/mnt/ssd2/dzy/exp_paper/results"; O = f"{E}/stage2/aggregate"; os.makedirs(O, exist_ok=True)
DS, SEEDS = ("mnist", "fmnist"), (0, 1, 2)
FAM = {"own": lambda d, s: f"{E}/stage1/{d}_final_s{s}", "official": lambda d, s: f"{E}/stage2/fsvae_{d}_s{s}"}
SC = ("oracle", "learned", "out", "post_best")

rows, crc, cur, p2, p4 = [], [], [], [], []
for fam, d, s in itertools.product(FAM, DS, SEEDS):
    p = FAM[fam](d, s); m = json.load(open(f"{p}/metrics.json")); n = os.path.basename(p)
    tag = dict(family=fam, dataset=d, seed=s, model=n)
    r = dict(tag, ckpt=m["meta"]["ckpt"], ckpt_sha256=m["meta"]["ckpt_sha256"],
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
    r["P4_cm_n"] = len(m["P4"]["compute_matched"]); r["P4_cm_n_worse"] = sum(x["L_rel_pct"] > 0 for x in m["P4"]["compute_matched"])
    lm = m["P4"]["latency_matched"]
    r["P4_lat_K8_min"] = min(x["L_gain_K8_pct"] for x in lm); r["P4_lat_K8_max"] = max(x["L_gain_K8_pct"] for x in lm)
    r["P4_lat_K2_min"] = min(x["L_gain_K2_pct"] for x in lm); r["P4_lat_K2_max"] = max(x["L_gain_K2_pct"] for x in lm)
    rows.append(r)
    for f, L in (("crc.csv", crc), ("curves.csv", cur), ("p2.csv", p2), ("p4.csv", p4)):
        t = pd.read_csv(f"{p}/{f}")
        for k, v in tag.items():
            if k not in t: t.insert(0, k, v)
        L.append(t)
M = pd.DataFrame(rows)
C = pd.concat(crc); C.to_csv(f"{O}/crc_all.csv", index=False)
pd.concat(cur).to_csv(f"{O}/curves_all.csv", index=False)
P2 = pd.concat(p2); P2.to_csv(f"{O}/p2_all.csv", index=False)
pd.concat(p4).to_csv(f"{O}/p4_all.csv", index=False)
Cf = C[C.feasible.astype(str) == "True"]
for sc in SC:
    M[f"crc_max_{sc}"] = M.model.map(Cf[Cf.score == sc].groupby("model").saved_pct.max())
M.to_csv(f"{O}/models.csv", index=False)

ms = lambda x: f"{np.mean(x):.4g} ± {np.std(x, ddof=1):.2g}"
T = []
for d, fam in itertools.product(DS, FAM):
    g = M[(M.dataset == d) & (M.family == fam)]; c = C[(C.dataset == d) & (C.family == fam)]
    ok = c.feasible.astype(str) == "True"; pp = P2[(P2.dataset == d) & (P2.family == fam)]
    T.append(dict(dataset=d, family=fam, n_seeds=len(g), L_T=ms(g.L_T), L_1=ms(g.L_1), L_4=ms(g.L_4),
                  oracle_uncal_pct=ms(g.uncal_oracle), oracle_crc_max_pct=ms(g.crc_max_oracle),
                  learned_crc_max_pct=ms(g.crc_max_learned), out_crc_max_pct=ms(g.crc_max_out), post_crc_max_pct=ms(g.crc_max_post_best),
                  learned_gt5=f"{int((ok & (c.score == 'learned') & (c.saved_pct > 5)).sum())}/{int((c.score == 'learned').sum())}",
                  P1_max_risk_over_alpha=f"{g[[f'P1_maxratio_{s}' for s in SC]].values.max():.3f}",
                  P1_n_infeasible=int(g[[f'P1_ninfeas_{s}' for s in SC]].values.sum()),
                  P2_seedshare_min_max=f"{pp.seed_var_frac.min():.2f}–{pp.seed_var_frac.max():.2f}",
                  P2_gt_half=f"{int((pp.seed_var_frac > 0.5).sum())}/{len(pp)}",
                  P4_2x8_vs_1x16_pct=ms(g.P4_2x8_vs_1x16_pct), P4_cm_worse=f"{int(g.P4_cm_n_worse.sum())}/{int(g.P4_cm_n.sum())}",
                  P4_latK8_gain_pct=f"{g.P4_lat_K8_min.min():.0f}–{g.P4_lat_K8_max.max():.0f}"))
T = pd.DataFrame(T); T.to_csv(f"{O}/table2.csv", index=False)
open(f"{O}/table2.md", "w").write("\n".join(["| " + " | ".join(T.columns) + " |", "|" + "---|" * len(T.columns)] +
                                            ["| " + " | ".join(map(str, r)) + " |" for r in T.values]) + "\n")
A = {}
o = M[M.family == "official"]; oc = C[C.family == "official"]; op = P2[P2.family == "official"]
A["official_per_model"] = o[["model", "L_T", "L_1", "uncal_oracle", "crc_max_oracle", "crc_max_learned", "crc_max_out", "crc_max_post_best",
                             "post_best", "check_trunc", "check_prefix"]].round(5).to_dict("records")
A["P1_official"] = dict(max_risk_over_alpha=float(o[[f"P1_maxratio_{s}" for s in SC]].values.max()),
                        max_frac_split_gt_alpha=float(o[[f"P1_maxfrac_{s}" for s in SC]].values.max()),
                        n_infeasible=int(o[[f"P1_ninfeas_{s}" for s in SC]].values.sum()), n_model_score_alpha=int(len(oc)))
A["P2_official"] = dict(n=int(len(op)), n_gt_half=int((op.seed_var_frac > 0.5).sum()),
                        exceptions=op[op.seed_var_frac <= 0.5][["model", "quantity", "t", "seed_var_frac"]].round(3).to_dict("records"))
A["P3_official_frac_gt5"] = {sc: f"{int(((oc.score == sc) & (oc.feasible.astype(str) == 'True') & (oc.saved_pct > 5)).sum())}/{int((oc.score == sc).sum())}" for sc in SC}
A["P4_official"] = dict(n_worse=int(o.P4_cm_n_worse.sum()), n=int(o.P4_cm_n.sum()), min_rel_pct=round(o.P4_cm_min_rel_pct.min(), 2),
                        P4_2x8_range=[round(o.P4_2x8_vs_1x16_pct.min(), 2), round(o.P4_2x8_vs_1x16_pct.max(), 2)],
                        latK8_range=[round(o.P4_lat_K8_min.min(), 1), round(o.P4_lat_K8_max.max(), 1)])
A["meta"] = dict(script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), cmd=" ".join(sys.argv), n_models=len(M))
json.dump(A, open(f"{O}/answers.json", "w"), indent=1, ensure_ascii=False)
print(T.T.to_string()); print(json.dumps(A, indent=1, ensure_ascii=False))
