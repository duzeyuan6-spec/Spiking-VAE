"""Stage 0 validation: analyze_model.py outputs vs the numbers of the earlier reports (files read-only).
→ results/stage0/validation.csv"""
import json, numpy as np, pandas as pd
S, TR, MO = "/mnt/ssd2/dzy/exp_score/results", "/mnt/ssd2/dzy/exp_tradeoff/results", "/mnt/ssd2/dzy/exp_monotonicity/results"
rows = []
def add(ds, what, old, new, src):
    rel = (new - old) / abs(old) * 100 if old not in (0, None) and old == old else np.nan
    rows.append(dict(dataset=ds, item=what, old=old, new=new, abs_diff=abs(new - old), rel_diff_pct=rel, old_source=src))

s1 = json.load(open(f"{S}/s1_reference.json")); s2 = json.load(open(f"{S}/s2_summary.json"))
old_crc = pd.read_csv(f"{S}/s2_crc_summary.csv"); old_cv = pd.read_csv(f"{S}/s2_cv.csv")
for ds in ["mnist", "fmnist"]:
    d = f"results/stage0/{ds}_final_s0"; m = json.load(open(f"{d}/metrics.json"))
    val = pd.read_csv(f"{d}/crc_validate_abs_alpha.csv"); cur = pd.read_csv(f"{d}/curves.csv")
    add(ds, "noise floor R'_T (x̄8)", s1[ds]["Rp8"]["noise_floor_RpT"], m["P3"]["noise_floor_RpT"], "exp_score s1_reference.json")
    add(ds, "max |mean D_t − old| over t", 0.0, float(np.abs(cur.D_mean.values - np.array(s1[ds]["Rp8"]["mean_D_by_t"])).max()), "exp_score s1_reference.json")
    add(ds, "oracle uncal. max saved %", s1[ds]["Rp8"]["oracle_max_saved_pct"], m["P3"]["scores"]["oracle"]["uncal_max_saved_pct"], "exp_score s1 / exp_tradeoff")
    add(ds, "B'", s2[ds]["B_prime"], m["protocol"]["B_prime"], "exp_score s2_summary.json")
    for sc_new, sc_old in [("learned", "learned"), ("out", "out")]:
        add(ds, f"within-t ρ({sc_new}, D̃)", s2[ds]["within_t_rho_eval"][sc_old], m["P3"]["scores"][sc_new]["within_t_rho_Denv"], "exp_score s2_summary.json")
        key = f"{sc_old}/tmin{1 if sc_old == 'learned' else 2}"
        add(ds, f"{sc_new} uncal. max saved %", s2[ds]["uncal"][key]["max_saved_pct"], m["P3"]["scores"][sc_new]["uncal_max_saved_pct"], "exp_score s2_summary.json")
    oc = old_cv[old_cv.dataset == ds].reset_index(drop=True); nc = pd.DataFrame(m["P3"]["learned"]["cv"])
    add(ds, "learned CV MSE (best config)", oc.cv_mse.min(), nc.cv_mse.min(), "exp_score s2_cv.csv")
    rows.append(dict(dataset=ds, item="learned best config", old=str(s2[ds]["best"]), new=str(m["P3"]["learned"]["best"]), old_source="exp_score s2_summary.json"))
    for sc, tmin in [("oracle_Denv", 1), ("learned", 1), ("out", 2)]:
        o = old_crc[(old_crc.dataset == ds) & (old_crc.score == sc) & (old_crc.tmin == tmin)].set_index("alpha")
        n = val[val.score == ("oracle" if sc == "oracle_Denv" else sc)].set_index("alpha")
        for al in o.index:
            add(ds, f"CRC {sc} α={al:g}: saved %", o.loc[al, "saved_pct"], n.loc[al, "saved_pct"], "exp_score s2_crc_summary.csv")
            add(ds, f"CRC {sc} α={al:g}: realized mean D", o.loc[al, "risk_D_mean"], n.loc[al, "risk_mean"], "exp_score s2_crc_summary.csv")
    add(ds, "L_T (1 traj, 16 steps)", {"mnist": 0.0101, "fmnist": 0.0118}[ds], m["P3"]["L_T"], "reports (4 digits)")
# MNIST-only earlier results: P2 (exp_monotonicity) and P4 (exp_tradeoff)
m = json.load(open("results/stage0/mnist_final_s0/metrics.json"))
sv = json.load(open(f"{MO}/stats.json"))["seedvar"]["within_seed_var_frac_by_t"]
new = m["P2"]["by_quantity"]["R"]["by_t"]
for t in range(15):
    add("mnist", f"P2 seed share of Var(R_t), t={t + 1}", sv[t], new[t], "exp_monotonicity stats.json")
add("mnist", "P2 seed share range min", min(sv), min(new), "exp_monotonicity (0.53)")
add("mnist", "P2 seed share range max", max(sv), max(new), "exp_monotonicity (0.75)")
oc = pd.read_csv(f"{TR}/e1_all_combos.csv"); n4 = pd.read_csv("results/stage0/mnist_final_s0/p4.csv")
mg = oc.merge(n4, on=["K", "t"])
add("mnist", "P4 max |L(K,t) − old| over 64 combos", 0.0, float(np.abs(mg.L_mean - mg.L).max()), "exp_tradeoff e1_all_combos.csv")
add("mnist", "P4 max |DEV(K,t) − old| over 64 combos", 0.0, float(np.abs(mg.DEV_mean - mg.DEV).max()), "exp_tradeoff e1_all_combos.csv")
ocm = pd.read_csv(f"{TR}/e1_compute_matched.csv")
for r in m["P4"]["compute_matched"]:
    o = ocm[(ocm.budget == r["budget"]) & (ocm.K == r["K"])].iloc[0]
    add("mnist", f"P4 compute-matched {r['K']}×{r['t']} vs 1×{r['budget']}: L rel %", o[f"L_rel_vs_1x{r['budget']}_pct"], r["L_rel_pct"], "exp_tradeoff e1_compute_matched.csv")
olm = pd.read_csv(f"{TR}/e1_latency_matched.csv")
for r in m["P4"]["latency_matched"]:
    if r["t"] in (1, 2, 4, 8, 12, 16):
        for K in (2, 4, 8):
            add("mnist", f"P4 latency t={r['t']} K={K}: L gain %", olm[olm.t == r["t"]][f"L_gain_K{K}_pct"].iloc[0], r[f"L_gain_K{K}_pct"], "exp_tradeoff e1_latency_matched.csv")
add("mnist", "L(x̄32)", 0.00765, m["P3"]["L_x32"], "exp_tradeoff report")
df = pd.DataFrame(rows); df.to_csv("results/stage0/validation.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 60)
print(df.drop(columns="old_source").to_string(index=False))
