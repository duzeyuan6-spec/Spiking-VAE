"""PROTOCOL §10 (pre-registered 2026-12-11, commit a1280cd): fair fixed-step baseline under LTT.
Randomized fixed step u ∈ {16.00, 15.99, ..., 1.00}: stop at ⌊u⌋ w.p. 1-f, at ⌈u⌉ w.p. f (f = u-⌊u⌋), mean steps = u;
per-image loss = expectation over the randomization, ℓ_i(u) = (1-f)·min(D̃_⌊u⌋,B') + f·min(D̃_⌈u⌉,B') (same ℓ, B' as §3/§8).
Calibrated with the SAME method as the adaptive rule it is compared with (same 200 splits, n = 5000, same α):
  LTT: fixed-sequence from u = 16 downward, HB p-value, δ = 0.1;   CRC: smallest u with (n/(n+1))·R̂ + B'/(n+1) ≤ α.
Adaptive LTT / CRC are recomputed with the same code as ltt_supplement.py (checked against its ltt_all.csv).
saved_cal% = 100 · mean_splits[(û − steps_adaptive)/û]. CPU only.
usage: $PY ltt_fixed.py  -> results/stage2/ltt_fixed/ltt_fixed_all.csv, summary.csv, meta.json
"""
import os, sys, json, hashlib, time
import numpy as np, pandas as pd, torch
from scipy.stats import binom

torch.set_num_threads(8)
R = "/mnt/ssd2/dzy/exp_paper/results"; O = f"{R}/stage2/ltt_fixed"; os.makedirs(O, exist_ok=True)
MODELS = [(f"{R}/stage1/{d}_{w}_s{s}", d, w, s, "own") for d in ("mnist", "fmnist") for w in ("final", "linear", "mix") for s in (0, 1, 2)] + \
         [(f"{R}/stage2/fsvae_{d}_s{s}", d, "official", s, "official") for d in ("mnist", "fmnist") for s in (0, 1, 2)]
if "--stage3" in sys.argv:   # stage 3 option A: only the official pretrained CelebA model, separate output dir
    MODELS = [(f"{R}/stage3/fsvae_celeba_demo", "celeba", "official", -1, "official")]; O = O.replace("/stage2/", "/stage3/"); os.makedirs(O, exist_ok=True)
C_REL = [0.0025, 0.0075, 0.025, 0.05, 0.125, 0.25, 0.5]
NSPLIT, NCAL, SPLIT_SEED = 200, 5000, 20261209
GRID_POS = np.r_[-1.0, np.logspace(-12, 4, 2000), 1e30]
GRID_RAW = np.r_[-1e30, np.linspace(-60, 10, 3500), 1e30]
DELTA = 0.1
t0 = time.time(); log = lambda *s: print(f"[{time.time() - t0:6.0f}s]", *s, flush=True)
REF = pd.read_csv(O.replace("ltt_fixed", "ltt") + "/ltt_all.csv")


def excess(Rp):
    Rp = Rp.astype(np.float64); D = np.maximum(Rp - Rp[:, -1:], 0)
    return D, np.maximum.accumulate(D[:, ::-1], 1)[:, ::-1].copy()


def hb_pvalue(rhat, a, n):
    r = np.minimum(rhat, a)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(r > 0, r * np.log(r / a), 0.0) + (1 - r) * np.log((1 - r) / (1 - a))
    return np.where(rhat >= a, 1.0, np.minimum(np.exp(-n * h), np.e * binom.cdf(np.ceil(n * rhat), n, a)))


def fixed_seq(P):
    """P (S,G) p-values in testing order; returns index of last rejection per split (-1 = none)."""
    rej = P <= DELTA
    return np.where(rej.all(1), rej.shape[1], rej.argmin(1)) - 1


rows = []
for path, d, w, s, fam in MODELS:
    n = os.path.basename(path); ev = np.load(f"{path}/cache_eval.npz"); aux = np.load(f"{path}/cache_aux.npz")
    met = json.load(open(f"{path}/metrics.json"))
    D, De = excess(ev["Rp8"][:, 0]); _, Dea = excess(aux["Rp8"][:, 0]); N, T = D.shape
    Bp = float(Dea.max()); scale = float(Dea[:, 0].mean())
    rng_s = np.random.default_rng(SPLIT_SEED); perms = np.stack([rng_s.permutation(N) for _ in range(NSPLIT)])
    ar = np.arange(NSPLIT)
    Mc = torch.zeros(NSPLIT, N, dtype=torch.float64); Mt = torch.zeros_like(Mc)
    Mc[ar[:, None], torch.as_tensor(perms[:, :NCAL])] = 1.0 / NCAL; Mt[ar[:, None], torch.as_tensor(perms[:, NCAL:])] = 1.0 / (N - NCAL)
    GD, GDe = torch.as_tensor(D), torch.as_tensor(De)
    # ---------- fixed-step family: per-split means at integer t, linear in u
    ell = GDe.clamp(max=Bp)                                                        # (N,T)
    calT, tstL, tstD = (Mc @ ell).numpy(), (Mt @ ell).numpy(), (Mt @ GD).numpy()   # (S,T)
    U = np.round(np.arange(1600, 99, -1) / 100.0, 2)                               # 16.00 -> 1.00
    lo = np.floor(U).astype(int); f = U - lo; hi = np.minimum(lo + 1, T)
    interp = lambda M: (1 - f) * M[:, lo - 1] + f * M[:, hi - 1]                    # (S,|U|)
    calU, tstLU, tstDU = interp(calT), interp(tstL), interp(tstD)
    assert np.allclose(calU[:, 0], 0)
    lhsU = (NCAL / (NCAL + 1)) * calU + Bp / (NCAL + 1)
    # ---------- adaptive (same code path as ltt_supplement.py)
    post = met["P3"]["post_best"]
    SC = [("oracle", 1, De, GRID_POS), ("learned", 1, np.load(f"{path}/learned_eval.npy"), GRID_RAW), ("out", 2, ev["out"], GRID_POS)]
    if post: SC.append(("post_best", 2, ev[post], GRID_POS))
    for sc, tmin, S, grid in SC:
        Sm = np.where(np.isnan(S), np.inf, S).astype(np.float64); Sm[:, :tmin - 1] = np.inf
        mrun = torch.as_tensor(np.minimum.accumulate(Sm, 1)); G = torch.as_tensor(grid, dtype=torch.float64)
        st = torch.empty(N, len(grid), dtype=torch.long)
        for c0 in range(0, N, 500):
            st[c0:c0 + 500] = (mrun[c0:c0 + 500, None, :] > G[None, :, None]).sum(2).clamp(max=T - 1)
        Lt = GDe.clamp(max=Bp).gather(1, st)
        cal = (Mc @ Lt).numpy(); rD, rT, rS = ((Mt @ X).numpy() for X in (GD.gather(1, st), Lt, (st + 1).double()))
        lhs = (NCAL / (NCAL + 1)) * cal + Bp / (NCAL + 1)
        for c, al in zip(C_REL, [c * scale for c in C_REL]):
            r = dict(family=fam, dataset=d, variant=w, seed=s, model=n, score=sc, c=c, alpha=al)
            # CRC adaptive + CRC fixed
            cond = lhs <= al; condU = lhsU <= al
            if cond.any(1).all() and condU.any(1).all():
                g = cond.shape[1] - 1 - np.flip(cond, 1).argmax(1)
                gu = condU.shape[1] - 1 - np.flip(condU, 1).argmax(1)              # last (= smallest u) satisfying
                sa, ua = rS[ar, g], U[gu]
                r.update(crc_feasible=True, crc_steps=sa.mean(), crc_risk=rD[ar, g].mean(), crc_frac_trunc_gt=(rT[ar, g] > al).mean(),
                         crc_fixed_u=ua.mean(), crc_fixed_risk=tstDU[ar, gu].mean(), crc_fixed_frac_trunc_gt=(tstLU[ar, gu] > al).mean(),
                         crc_saved_cal_pct=100 * ((ua - sa) / ua).mean())
            else:
                r.update(crc_feasible=False)
            # LTT adaptive + LTT fixed
            g = fixed_seq(hb_pvalue(cal / Bp, al / Bp, NCAL)); gu = fixed_seq(hb_pvalue(calU / Bp, al / Bp, NCAL))
            if (g >= 0).all() and (gu >= 0).all():
                sa, ua = rS[ar, g], U[gu]
                r.update(ltt_feasible=True, ltt_steps=sa.mean(), ltt_risk=rD[ar, g].mean(), ltt_frac_trunc_gt=(rT[ar, g] > al).mean(),
                         ltt_fixed_u=ua.mean(), ltt_fixed_risk=tstDU[ar, gu].mean(), ltt_fixed_frac_trunc_gt=(tstLU[ar, gu] > al).mean(),
                         ltt_saved_cal_pct=100 * ((ua - sa) / ua).mean())
                ref = REF[(REF.model == n) & (REF.score == sc) & np.isclose(REF.c, c)].iloc[0]
                assert np.isclose(r["ltt_steps"], ref.ltt_steps_mean), (n, sc, c)
            else:
                r.update(ltt_feasible=False, ltt_adaptive_feasible=bool((g >= 0).all()), ltt_fixed_feasible=bool((gu >= 0).all()))
            rows.append(r)
    log(n)

A = pd.DataFrame(rows); A.to_csv(f"{O}/ltt_fixed_all.csv", index=False)
ms = lambda x: f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else (f"{x.mean():.2f}" if len(x) else "—")
S = []
for (sc, c), g in A.groupby(["score", "c"]):
    gc, gl = g[g.crc_feasible == True], g[g.ltt_feasible == True]
    S.append(dict(score=sc, c=c, n_models=len(g), crc_n=len(gc), ltt_n=len(gl),
                  crc_saved_cal=ms(gc.crc_saved_cal_pct), ltt_saved_cal=ms(gl.ltt_saved_cal_pct),
                  crc_max=round(gc.crc_saved_cal_pct.max(), 2), ltt_max=round(gl.ltt_saved_cal_pct.max(), 2),
                  crc_steps=ms(gc.crc_steps), crc_fixed_u=ms(gc.crc_fixed_u), ltt_steps=ms(gl.ltt_steps), ltt_fixed_u=ms(gl.ltt_fixed_u)))
S = pd.DataFrame(S); S.to_csv(f"{O}/summary.csv", index=False)
json.dump(dict(script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), cmd=" ".join(sys.argv), delta=DELTA,
               protocol_sha256=hashlib.sha256(open("/mnt/ssd2/dzy/exp_paper/PROTOCOL.md", "rb").read()).hexdigest(),
               finished=time.strftime("%F %T")), open(f"{O}/meta.json", "w"), indent=1)
print(S.to_string())
for sc in ("oracle", "learned", "out", "post_best"):
    g = A[A.score == sc]
    for m in ("crc", "ltt"):
        x = g[g[f"{m}_feasible"] == True][f"{m}_saved_cal_pct"]
        print(sc, m, f"n={len(x)} mean={x.mean():.2f} max={x.max():.2f} frac>5%={(x > 5).mean():.3f} ({(x > 5).sum()}/{len(x)})")
log("done")
