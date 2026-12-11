"""PROTOCOL §8 (pre-registered 2026-12-10): Learn-then-Test high-probability risk control, side by side with CRC.
Reads only existing outputs of analyze_model.py for each model (cache_eval.npz, cache_aux.npz, learned_eval.npy, metrics.json);
analyze_model.py is not modified. Loss, stopping rule, t_min, τ grids, 200 splits (same rng + permutations), n=5000,
7 relative α, 4 scores: all identical to CRC (analyze_model.py §3). CPU only.

LTT: ℓ' = ℓ/B', α' = α/B';  p_HB(τ) = min(exp(-n h(min(R̂,α'),α')), e·P(Bin(n,α') ≤ ⌈nR̂⌉)), p=1 if R̂ ≥ α';
fixed-sequence over τ ascending (τ small = stop late), reject while p ≤ δ (δ=0.1); τ̂ = last rejected; infeasible if the first fails.
CRC is recomputed here with the same code path (checked against crc.csv) so per-split steps can be paired.

usage: $PY ltt_supplement.py            (all 24 models)  -> results/stage2/ltt/<model>/ltt.csv, results/stage2/ltt/ltt_all.csv
"""
import os, sys, json, hashlib, time, itertools
import numpy as np, pandas as pd, torch
from scipy.stats import binom

torch.set_num_threads(8)
R = "/mnt/ssd2/dzy/exp_paper/results"; O = f"{R}/stage2/ltt"; os.makedirs(O, exist_ok=True)
MODELS = [(f"{R}/stage1/{d}_{w}_s{s}", d, w, s, "own") for d in ("mnist", "fmnist") for w in ("final", "linear", "mix") for s in (0, 1, 2)] + \
         [(f"{R}/stage2/fsvae_{d}_s{s}", d, "official", s, "official") for d in ("mnist", "fmnist") for s in (0, 1, 2)]
if "--stage3" in sys.argv:   # stage 3 option A: only the official pretrained CelebA model, separate output dir
    MODELS = [(f"{R}/stage3/fsvae_celeba_demo", "celeba", "official", -1, "official")]; O = O.replace("/stage2/", "/stage3/"); os.makedirs(O, exist_ok=True)
# --- constants copied from analyze_model.py (PROTOCOL §3) ---
C_REL = [0.0025, 0.0075, 0.025, 0.05, 0.125, 0.25, 0.5]
NSPLIT, NCAL, SPLIT_SEED = 200, 5000, 20261209
GRID_POS = np.r_[-1.0, np.logspace(-12, 4, 2000), 1e30]
GRID_RAW = np.r_[-1e30, np.linspace(-60, 10, 3500), 1e30]
DELTA = 0.1
dev = "cpu"; t0 = time.time()
log = lambda *s: print(f"[{time.time() - t0:6.0f}s]", *s, flush=True)


def excess(Rp):
    Rp = Rp.astype(np.float64); D = np.maximum(Rp - Rp[:, -1:], 0)
    return D, np.maximum.accumulate(D[:, ::-1], 1)[:, ::-1].copy()


def hb_pvalue(rhat, a, n):
    """Hoeffding–Bentkus p-value for H: R > a, rhat = empirical mean of [0,1] losses (array)."""
    r = np.minimum(rhat, a)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(r > 0, r * np.log(r / a), 0.0) + (1 - r) * np.log((1 - r) / (1 - a))
    p_h = np.exp(-n * h)
    p_b = np.e * binom.cdf(np.ceil(n * rhat), n, a)
    p = np.minimum(p_h, p_b)
    return np.where(rhat >= a, 1.0, p)


def run_model(path, d, w, s, fam):
    ev = np.load(f"{path}/cache_eval.npz"); aux = np.load(f"{path}/cache_aux.npz"); met = json.load(open(f"{path}/metrics.json"))
    D, De = excess(ev["Rp8"][:, 0]); _, Dea = excess(aux["Rp8"][:, 0]); N, T = D.shape
    Bp = float(Dea.max()); scale = float(Dea[:, 0].mean()); ALPHAS = [c * scale for c in C_REL]
    mD = np.minimum.accumulate(D.mean(0)); ts = np.arange(1, T + 1)
    fixed = lambda r: np.interp(r, mD[::-1], ts[::-1])
    rng_s = np.random.default_rng(SPLIT_SEED); perms = np.stack([rng_s.permutation(N) for _ in range(NSPLIT)])
    ar = torch.arange(NSPLIT)[:, None]
    Mc = torch.zeros(NSPLIT, N, dtype=torch.float64); Mt = torch.zeros_like(Mc)
    Mc[ar, torch.as_tensor(perms[:, :NCAL])] = 1.0 / NCAL; Mt[ar, torch.as_tensor(perms[:, NCAL:])] = 1.0 / (N - NCAL)
    GD, GDe = torch.as_tensor(D), torch.as_tensor(De)

    def stop_matrix(S, tmin, grid):
        Sm = np.where(np.isnan(S), np.inf, S).astype(np.float64); Sm[:, :tmin - 1] = np.inf
        mrun = torch.as_tensor(np.minimum.accumulate(Sm, 1)); G = torch.as_tensor(grid, dtype=torch.float64)
        st = torch.empty(N, len(grid), dtype=torch.long)
        for c in range(0, N, 500):
            st[c:c + 500] = (mrun[c:c + 500, None, :] > G[None, :, None]).sum(2).clamp(max=T - 1)
        assert (st[:, 0] == T - 1).all()
        return st

    post = met["P3"]["post_best"]
    SCORES = [("oracle", 1, De, GRID_POS), ("learned", 1, np.load(f"{path}/learned_eval.npy"), GRID_RAW), ("out", 2, ev["out"], GRID_POS)]
    if post: SCORES.append(("post_best", 2, ev[post], GRID_POS))
    crc_ref = pd.read_csv(f"{path}/crc.csv")
    rows = []
    for sc, tmin, S, grid in SCORES:
        st = stop_matrix(S, tmin, grid)
        Lt = GDe.clamp(max=Bp).gather(1, st)                                   # (N,G) truncated loss ℓ
        cal = (Mc @ Lt).numpy()                                                # (S,G) calibration mean of ℓ
        rD, rT, rS = ((Mt @ X).numpy() for X in (GD.gather(1, st), Lt, (st + 1).double()))
        lhs = (NCAL / (NCAL + 1)) * cal + Bp / (NCAL + 1)
        for c, al in zip(C_REL, ALPHAS):
            ref = crc_ref[(crc_ref.score == sc) & np.isclose(crc_ref.c, c)].iloc[0]
            r = dict(family=fam, dataset=d, variant=w, seed=s, model=os.path.basename(path), score=sc, c=c, alpha=al, Bp=Bp,
                     alpha_prime=al / Bp, ltt_feasible_bound=al / Bp >= np.log(1 / DELTA) / NCAL)
            # --- CRC (same rule as analyze_model.crc_eval) ---
            cond = lhs <= al
            if cond.any(1).all():
                gc = cond.shape[1] - 1 - np.flip(cond, 1).argmax(1)
                dc, tc, sc_ = rD[ar[:, 0], gc], rT[ar[:, 0], gc], rS[ar[:, 0], gc]
                r.update(crc_feasible=True, crc_risk_mean=dc.mean(), crc_frac_D_gt_alpha=(dc > al).mean(), crc_frac_trunc_gt_alpha=(tc > al).mean(),
                         crc_steps_mean=sc_.mean(), crc_saved_pct=100 * ((fixed(dc) - sc_) / fixed(dc)).mean())
                assert np.isclose(r["crc_steps_mean"], ref.steps_mean) and np.isclose(r["crc_risk_mean"], ref.risk_mean), (sc, c)
            else:
                r.update(crc_feasible=False); assert str(ref.feasible) == "False"
            # --- LTT ---
            P = hb_pvalue(cal / Bp, al / Bp, NCAL)                             # (S,G), τ ascending along G
            rej = P <= DELTA
            if not rej[:, 0].all():
                r.update(ltt_feasible=False, ltt_n_infeasible_splits=int((~rej[:, 0]).sum()), ltt_steps_mean=float(T),
                         ltt_delta_steps=float(T) - r.get("crc_steps_mean", T))
            else:
                g = np.where(rej.all(1), rej.shape[1], rej.argmin(1)) - 1          # last index of the leading run of rejections
                dl, tl, sl = rD[ar[:, 0], g], rT[ar[:, 0], g], rS[ar[:, 0], g]
                r.update(ltt_feasible=True, ltt_n_infeasible_splits=0, ltt_risk_mean=dl.mean(), ltt_risk_p95=np.quantile(dl, .95),
                         ltt_frac_D_gt_alpha=(dl > al).mean(), ltt_frac_trunc_gt_alpha=(tl > al).mean(), ltt_trunc_mean=tl.mean(),
                         ltt_steps_mean=sl.mean(), ltt_saved_pct=100 * ((fixed(dl) - sl) / fixed(dl)).mean())
                if r["crc_feasible"]:
                    r["ltt_delta_steps"] = r["ltt_steps_mean"] - r["crc_steps_mean"]
                    r["ltt_delta_steps_pct"] = 100 * r["ltt_delta_steps"] / r["crc_steps_mean"]
            rows.append(r)
    out = pd.DataFrame(rows); os.makedirs(f"{O}/{os.path.basename(path)}", exist_ok=True)
    out.to_csv(f"{O}/{os.path.basename(path)}/ltt.csv", index=False)
    return out


allr = []
for i, m in enumerate(MODELS):
    allr.append(run_model(*m)); log(f"{i + 1}/{len(MODELS)}", os.path.basename(m[0]))
A = pd.concat(allr); A.to_csv(f"{O}/ltt_all.csv", index=False)
json.dump(dict(script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), cmd=" ".join(sys.argv), delta=DELTA,
               protocol_sha256=hashlib.sha256(open("/mnt/ssd2/dzy/exp_paper/PROTOCOL.md", "rb").read()).hexdigest(),
               n_models=len(MODELS), torch=torch.__version__, numpy=np.__version__, finished=time.strftime("%F %T")),
          open(f"{O}/meta.json", "w"), indent=1)
log("done")
