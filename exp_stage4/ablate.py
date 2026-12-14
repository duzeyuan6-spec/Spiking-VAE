"""Stage 4 ablations, pre-registered in results/stage4/PROTOCOL_addendum.md (commit e755a8a) before running.
A0 full method (envelope loss min(D̃,B'), finite-sample CRC / LTT-HB) | A1 no envelope (loss min(D,B'), evaluated on raw D) |
A2 naive (envelope loss, choose most aggressive threshold with calibration mean ≤ α, no n/(n+1), B'/(n+1), no p-values).
Methods CRC / LTT (δ=0.1); scores static (randomized fixed step u, PROTOCOL §10) / learned (§4); 7 relative α; 200 splits.
Reads only existing caches (cache_eval.npz, cache_aux.npz, learned_eval.npy) of the 25 models; nothing existing is modified.
A0 is checked row by row against crc.csv, ltt_all.csv, ltt_fixed_all.csv (|diff| < 5e-4); any mismatch -> exit 3 before writing.
usage: $PY exp_stage4/ablate.py [--only N]   -> results/stage4/ablation.csv, results/stage4/sanity_A0.csv, results/stage4/meta.json
"""
import os, sys, json, hashlib, time
import numpy as np, pandas as pd, torch
from scipy.stats import binom

torch.set_num_threads(8)
E = "/mnt/ssd2/dzy/exp_paper"; R = f"{E}/results"; O = f"{R}/stage4"; os.makedirs(O, exist_ok=True)
MODELS = [(f"{R}/stage1/{d}_{w}_s{s}", d, w, s, "own") for d in ("mnist", "fmnist") for w in ("final", "linear", "mix") for s in (0, 1, 2)] + \
         [(f"{R}/stage2/fsvae_{d}_s{s}", d, "official", s, "official") for d in ("mnist", "fmnist") for s in (0, 1, 2)] + \
         [(f"{R}/stage3/fsvae_celeba_demo", "celeba", "official", -1, "official")]
if "--only" in sys.argv: MODELS = MODELS[:int(sys.argv[sys.argv.index("--only") + 1])]
C_REL = [0.0025, 0.0075, 0.025, 0.05, 0.125, 0.25, 0.5]
NSPLIT, NCAL, SPLIT_SEED, DELTA = 200, 5000, 20261209, 0.1
GRID_RAW = np.r_[-1e30, np.linspace(-60, 10, 3500), 1e30]
U = np.round(np.arange(1600, 99, -1) / 100.0, 2)                    # 16.00 -> 1.00 (index 0 = most conservative)
TOL = 5e-4
t0 = time.time(); log = lambda *s: print(f"[{time.time() - t0:6.0f}s]", *s, flush=True)
REF = {st: (pd.read_csv(f"{R}/{st}/ltt/ltt_all.csv"), pd.read_csv(f"{R}/{st}/ltt_fixed/ltt_fixed_all.csv")) for st in ("stage2", "stage3")}


def excess(Rp):
    Rp = Rp.astype(np.float64); D = np.maximum(Rp - Rp[:, -1:], 0)
    return D, np.maximum.accumulate(D[:, ::-1], 1)[:, ::-1].copy()


def hb_pvalue(rhat, a, n):                                            # identical to ltt_supplement.py / ltt_fixed.py
    r = np.minimum(rhat, a)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(r > 0, r * np.log(r / a), 0.0) + (1 - r) * np.log((1 - r) / (1 - a))
    return np.where(rhat >= a, 1.0, np.minimum(np.exp(-n * h), np.e * binom.cdf(np.ceil(n * rhat), n, a)))


def last_any(cond):        # CRC: most aggressive index satisfying the condition anywhere on the grid; -1 if none
    return np.where(cond.any(1), cond.shape[1] - 1 - np.flip(cond, 1).argmax(1), -1)


def last_lead(ok):         # fixed sequence: last index of the leading run of True; -1 if the first fails
    return np.where(ok.all(1), ok.shape[1], ok.argmin(1)) - 1


def select(abl, method, cal, al, Bp):
    """cal (S,G): calibration mean of the ablation's loss, index 0 = most conservative. returns index per split (-1 = infeasible)."""
    if abl == "A2":
        ok = cal <= al
        return last_any(ok) if method == "CRC" else last_lead(ok)
    if method == "CRC":
        return last_any((NCAL / (NCAL + 1)) * cal + Bp / (NCAL + 1) <= al)
    return last_lead(hb_pvalue(cal / Bp, al / Bp, NCAL) <= DELTA)


def run_model(path, d, w, s, fam):
    name = os.path.basename(path); ev = np.load(f"{path}/cache_eval.npz"); aux = np.load(f"{path}/cache_aux.npz")
    D, De = excess(ev["Rp8"][:, 0]); _, Dea = excess(aux["Rp8"][:, 0]); N, T = D.shape
    Bp = float(Dea.max()); scale = float(Dea[:, 0].mean()); ALPHAS = [c * scale for c in C_REL]
    rng_s = np.random.default_rng(SPLIT_SEED); perms = np.stack([rng_s.permutation(N) for _ in range(NSPLIT)])
    ar = np.arange(NSPLIT)
    Mc = torch.zeros(NSPLIT, N, dtype=torch.float64); Mt = torch.zeros_like(Mc)
    Mc[ar[:, None], torch.as_tensor(perms[:, :NCAL])] = 1.0 / NCAL; Mt[ar[:, None], torch.as_tensor(perms[:, NCAL:])] = 1.0 / (N - NCAL)
    GD, GDe = torch.as_tensor(D), torch.as_tensor(De)
    L0, L1 = GDe.clamp(max=Bp), GD.clamp(max=Bp)                      # A0/A2 loss, A1 loss
    # per ablation: (calibration loss, evaluation loss)
    LOSS = {"A0": (L0, L0), "A1": (L1, GD), "A2": (L0, L0)}
    data = {}
    # static: randomized fixed step, linear interpolation in u of per-split means at integer t
    lo = np.floor(U).astype(int); f = U - lo; hi = np.minimum(lo + 1, T)
    interp = lambda M: (1 - f) * M[:, lo - 1] + f * M[:, hi - 1]
    data["static"] = {a: (interp((Mc @ Lc).numpy()), interp((Mt @ Le).numpy())) for a, (Lc, Le) in LOSS.items()}
    data["static_h"] = np.broadcast_to(U, (NSPLIT, len(U)))
    # learned: stop matrix over the τ grid (same code as ltt_supplement.py), τ ascending = conservative first
    S = np.load(f"{path}/learned_eval.npy"); Sm = np.where(np.isnan(S), np.inf, S).astype(np.float64)
    mrun = torch.as_tensor(np.minimum.accumulate(Sm, 1)); G = torch.as_tensor(GRID_RAW, dtype=torch.float64)
    st = torch.empty(N, len(GRID_RAW), dtype=torch.long)
    for c0 in range(0, N, 500):
        st[c0:c0 + 500] = (mrun[c0:c0 + 500, None, :] > G[None, :, None]).sum(2).clamp(max=T - 1)
    assert (st[:, 0] == T - 1).all()
    data["learned"] = {a: ((Mc @ Lc.gather(1, st)).numpy(), (Mt @ Le.gather(1, st)).numpy()) for a, (Lc, Le) in LOSS.items()}
    data["learned_h"] = (Mt @ (st + 1).double()).numpy()
    rows, sel = [], {}
    for score in ("static", "learned"):
        H = data[f"{score}_h"]
        for abl in ("A0", "A1", "A2"):
            cal, tst = data[score][abl]
            for method in ("CRC", "LTT"):
                for c, al in zip(C_REL, ALPHAS):
                    g = select(abl, method, cal, al, Bp); sel[(score, abl, method, c)] = g
                    feas = bool((g >= 0).all()); assert feas or (g < 0).all()          # all-or-nothing (index 0 has cal = 0)
                    if feas:
                        rk = tst[ar, g] / al; uh = H[ar, g]
                        r = dict(mean_ratio=rk.mean(), max_ratio=rk.max(), frac_exceed=(rk > 1).mean(), uhat_mean=uh.mean())
                    else:
                        r = dict(mean_ratio=0.0, max_ratio=0.0, frac_exceed=0.0, uhat_mean=float(T))
                    rows.append(dict(model=name, family=fam, dataset=d, objective=w, seed=s, ablation=abl, method=method, score=score,
                                     c=c, alpha=al, **r, feasible=feas))
    A = pd.DataFrame(rows)
    base = A[A.ablation == "A0"].set_index(["method", "score", "c"]).uhat_mean
    A["horizon_change_pct"] = [100 * (u - base[(m, sc, c)]) / base[(m, sc, c)] for m, sc, c, u in zip(A.method, A.score, A.c, A.uhat_mean)]
    # A2: CRC and LTT must pick identical thresholds (monotone envelope loss)
    a2_same = all((sel[(sc, "A2", "CRC", c)] == sel[(sc, "A2", "LTT", c)]).all() for sc in ("static", "learned") for c in C_REL)
    # ---------- sanity: A0 vs existing results
    stg = "stage3" if "celeba" in name else "stage2"; lt, lf = REF[stg]
    crc = pd.read_csv(f"{path}/crc.csv"); chk = []
    a0 = A[A.ablation == "A0"].set_index(["method", "score", "c"])
    for c in C_REL:
        rc = crc[(crc.score == "learned") & np.isclose(crc.c, c)].iloc[0]
        rl = lt[(lt.model == name) & (lt.score == "learned") & np.isclose(lt.c, c)].iloc[0]
        rf = lf[(lf.model == name) & (lf.score == "learned") & np.isclose(lf.c, c)].iloc[0]
        x = a0.loc[("CRC", "learned", c)]; y = a0.loc[("LTT", "learned", c)]; zc = a0.loc[("CRC", "static", c)]; zl = a0.loc[("LTT", "static", c)]
        pairs = [("CRC learned feasible", float(x.feasible), float(str(rc.feasible) == "True"))]
        if x.feasible:
            pairs += [("CRC learned steps", x.uhat_mean, rc.steps_mean), ("CRC learned ratio_trunc", x.mean_ratio, rc.ratio_trunc_alpha),
                      ("CRC learned frac_trunc", x.frac_exceed, rl.crc_frac_trunc_gt_alpha)]
        pairs += [("LTT learned feasible", float(y.feasible), float(bool(rl.ltt_feasible)))]
        if y.feasible:
            pairs += [("LTT learned steps", y.uhat_mean, rl.ltt_steps_mean), ("LTT learned ratio_trunc", y.mean_ratio, rl.ltt_trunc_mean / rl.alpha),
                      ("LTT learned frac_trunc", y.frac_exceed, rl.ltt_frac_trunc_gt_alpha)]
        if str(rf.crc_feasible) == "True":   # ltt_fixed stores static results only when adaptive and static are both feasible
            pairs += [("CRC static u", zc.uhat_mean, rf.crc_fixed_u), ("CRC static frac_trunc", zc.frac_exceed, rf.crc_fixed_frac_trunc_gt)]
        if str(rf.ltt_feasible) == "True":
            pairs += [("LTT static u", zl.uhat_mean, rf.ltt_fixed_u), ("LTT static frac_trunc", zl.frac_exceed, rf.ltt_fixed_frac_trunc_gt)]
        elif "ltt_fixed_feasible" in rf and not pd.isna(rf.ltt_fixed_feasible):
            pairs += [("LTT static feasible", float(zl.feasible), float(bool(rf.ltt_fixed_feasible)))]
        chk += [dict(model=name, c=c, item=k, new=float(a), ref=float(b), absdiff=abs(float(a) - float(b))) for k, a, b in pairs]
    return A, pd.DataFrame(chk), a2_same


allA, allC, a2 = [], [], []
for i, m in enumerate(MODELS):
    A, Ck, same = run_model(*m); allA.append(A); allC.append(Ck); a2.append(same)
    bad = (Ck.absdiff >= TOL).sum()
    log(f"{i + 1}/{len(MODELS)} {os.path.basename(m[0])}  sanity items {len(Ck)}, mismatches {bad}, max|diff| {Ck.absdiff.max():.2e}, A2 CRC==LTT {same}")
C = pd.concat(allC); C.to_csv(f"{O}/sanity_A0.csv", index=False)
if (C.absdiff >= TOL).any():
    print(C[C.absdiff >= TOL].to_string()); log("SANITY FAILED: A0 does not reproduce existing results -> stop, ablation.csv not written"); sys.exit(3)
A = pd.concat(allA)
COLS = ["model", "family", "dataset", "objective", "seed", "ablation", "method", "score", "c", "alpha", "mean_ratio", "max_ratio",
        "frac_exceed", "uhat_mean", "horizon_change_pct", "feasible"]
if "--only" not in sys.argv:
    A[COLS].to_csv(f"{O}/ablation.csv", index=False)
    json.dump(dict(script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), cmd=" ".join(sys.argv),
                   addendum_sha256=hashlib.sha256(open(f"{O}/PROTOCOL_addendum.md", "rb").read()).hexdigest(),
                   protocol_sha256=hashlib.sha256(open(f"{E}/PROTOCOL.md", "rb").read()).hexdigest(),
                   n_models=len(MODELS), n_rows=len(A), sanity_items=len(C), sanity_max_absdiff=float(C.absdiff.max()),
                   a2_crc_equals_ltt_all_models=bool(all(a2)), torch=torch.__version__, numpy=np.__version__, split_seed=SPLIT_SEED,
                   finished=time.strftime("%F %T")), open(f"{O}/meta.json", "w"), indent=1)
log(f"done, rows {len(A)}, sanity OK (max|diff| {C.absdiff.max():.2e}), A2 CRC==LTT on all models: {all(a2)}")
