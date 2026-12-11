"""PROTOCOL §9 (pre-registered 2026-12-11, commit a1280cd): why is P2 model-dependent?  H1 (scale effect), H2 (seed share vs
learned/oracle).  Reads only existing analyze_model.py outputs + test images via adapters.get_dataset (each model's own
preprocessing). CPU only.  Outputs results/stage2/explain/: a_transforms.csv, b_brightness.csv, c_weighted.csv, d_points.csv,
summary.json.   usage: $PY explain_p2.py
"""
import os, sys, json, hashlib, time
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
import adapters

torch.set_num_threads(8)
R = "/mnt/ssd2/dzy/exp_paper/results"; O = f"{R}/stage2/explain"; os.makedirs(O, exist_ok=True)
MODELS = [(f"{R}/stage1/{d}_{w}_s{s}", d, w, s, "own") for d in ("mnist", "fmnist") for w in ("final", "linear", "mix") for s in (0, 1, 2)] + \
         [(f"{R}/stage2/fsvae_{d}_s{s}", d, "official", s, "official") for d in ("mnist", "fmnist") for s in (0, 1, 2)]
if "--stage3" in sys.argv:   # stage 3 option A: only the official pretrained CelebA model, separate output dir
    MODELS = [(f"{R}/stage3/fsvae_celeba_demo", "celeba", "official", -1, "official")]; O = O.replace("/stage2/", "/stage3/"); os.makedirs(O, exist_ok=True)
C_REL = [0.0025, 0.0075, 0.025, 0.05, 0.125, 0.25, 0.5]
NSPLIT, NCAL, SPLIT_SEED = 200, 5000, 20261209
GRID_POS = np.r_[-1.0, np.logspace(-12, 4, 2000), 1e30]
GRID_RAW = np.r_[-1e30, np.linspace(-60, 10, 3500), 1e30]
C_LOG = 1e-6; N_P2 = 100; BOOT, BOOT_SEED = 10000, 20261211
t0 = time.time(); log = lambda *s: print(f"[{time.time() - t0:6.0f}s]", *s, flush=True)


def excess(Rp):
    Rp = Rp.astype(np.float64); D = np.maximum(Rp - Rp[:, -1:], 0)
    return D, np.maximum.accumulate(D[:, ::-1], 1)[:, ::-1].copy()


def seed_share(A):
    """A: (N,K,T) -> share_t for t=1..T-1 (within-image across-seed variance / total variance)"""
    A = A.astype(np.float64); N, K, T = A.shape
    within = A.var(1, ddof=1).mean(0); total = A.reshape(N * K, T).var(0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (within / total)[:T - 1]


_imgs = {}
def images(d, fam):
    key = (d, fam)
    if key not in _imgs:
        adapters._PREPROC["mode"] = "resize" if fam == "official" else "pad"
        ds = adapters.get_dataset(d, False)
        _imgs[key] = torch.stack([ds[i][0] for i in range(len(ds))]).reshape(len(ds), -1).numpy().astype(np.float64)
    return _imgs[key]


rowsA, rowsB, rowsC, pts = [], [], [], []
for path, d, w, s, fam in MODELS:
    n = os.path.basename(path); ev = np.load(f"{path}/cache_eval.npz"); aux = np.load(f"{path}/cache_aux.npz")
    met = json.load(open(f"{path}/metrics.json")); crc_ref = pd.read_csv(f"{path}/crc.csv")
    Rp8 = ev["Rp8"].astype(np.float64); Rr = ev["R"].astype(np.float64); N, K, T = Rp8.shape
    Dk = np.stack([excess(Rp8[:, k])[0] for k in range(K)], 1)                       # (N,K,T)
    X = images(d, fam)[ev["img_idx"]]; energy = (X ** 2).mean(1); bright = X.mean(1)
    c_med = float(np.median(Rp8[:, :, -1]))
    tag = dict(family=fam, dataset=d, variant=w, seed=s, model=n)
    # ---------------- (a) transforms
    Q = {"Rp8": Rp8, "R": Rr, "D": Dk}
    TR = {"raw": lambda A: A, "log": lambda A: np.log(A + C_LOG), "log_cmed": lambda A: np.log(A + c_med),
          "energy": lambda A: A / energy[:A.shape[0], None, None]}   # A is always a prefix of the image order
    share = {}
    for q, A in Q.items():
        for tr, f in TR.items():
            for sub, idx in (("all", slice(None)), ("first100", slice(0, N_P2))):
                sh = seed_share(f(A[idx])); share[(q, tr, sub)] = sh
                for t, v in enumerate(sh): rowsA.append(dict(tag, quantity=q, transform=tr, images=sub, t=t + 1, seed_share=v))
    # ---------------- (b) brightness quartiles
    qs = np.quantile(bright, [0.25, 0.5, 0.75]); grp = np.searchsorted(qs, bright, side="right")
    for g in range(4):
        m = grp == g
        for q in ("Rp8", "D"):
            for t, v in enumerate(seed_share(Q[q][m])):
                rowsB.append(dict(tag, quartile=g + 1, n_images=int(m.sum()), bright_lo=float(bright[m].min()), bright_hi=float(bright[m].max()),
                                  quantity=q, t=t + 1, seed_share=v))
    # ---------------- (c) CRC stop-distribution weighted seed share (same CRC as analyze_model / ltt_supplement)
    D, De = excess(Rp8[:, 0]); _, Dea = excess(aux["Rp8"][:, 0]); Bp = float(Dea.max()); scale = float(Dea[:, 0].mean())
    rng_s = np.random.default_rng(SPLIT_SEED); perms = np.stack([rng_s.permutation(N) for _ in range(NSPLIT)])
    ar = torch.arange(NSPLIT)[:, None]
    Mc = torch.zeros(NSPLIT, N, dtype=torch.float64); Mc[ar, torch.as_tensor(perms[:, :NCAL])] = 1.0 / NCAL
    GDe = torch.as_tensor(De)
    post = met["P3"]["post_best"]
    SC = [("oracle", 1, De, GRID_POS), ("learned", 1, np.load(f"{path}/learned_eval.npy"), GRID_RAW), ("out", 2, ev["out"], GRID_POS)]
    if post: SC.append(("post_best", 2, ev[post], GRID_POS))
    shD, shR = share[("D", "raw", "all")], share[("Rp8", "raw", "all")]
    for sc, tmin, S, grid in SC:
        Sm = np.where(np.isnan(S), np.inf, S).astype(np.float64); Sm[:, :tmin - 1] = np.inf
        mrun = torch.as_tensor(np.minimum.accumulate(Sm, 1)); G = torch.as_tensor(grid, dtype=torch.float64)
        st = torch.empty(N, len(grid), dtype=torch.long)
        for c0 in range(0, N, 500):
            st[c0:c0 + 500] = (mrun[c0:c0 + 500, None, :] > G[None, :, None]).sum(2).clamp(max=T - 1)
        lhs = ((NCAL / (NCAL + 1)) * (Mc @ GDe.clamp(max=Bp).gather(1, st)) + Bp / (NCAL + 1)).numpy()
        stn = st.numpy()
        for c, al in zip(C_REL, [c * scale for c in C_REL]):
            cond = lhs <= al
            if not cond.any(1).all(): rowsC.append(dict(tag, score=sc, c=c, feasible=False)); continue
            g = cond.shape[1] - 1 - np.flip(cond, 1).argmax(1)
            hist = np.zeros(T)
            for j in range(NSPLIT):
                test = perms[j, NCAL:]; hist += np.bincount(stn[test, g[j]], minlength=T)
            wgt = hist / hist.sum(); mT = wgt[-1]; w15 = wgt[:-1] / max(wgt[:-1].sum(), 1e-300)
            ref = crc_ref[(crc_ref.score == sc) & np.isclose(crc_ref.c, c)].iloc[0]
            assert np.isclose((wgt * np.arange(1, T + 1)).sum(), ref.steps_mean), (n, sc, c)
            rowsC.append(dict(tag, score=sc, c=c, feasible=True, mass_at_T=mT, steps_mean=float((wgt * np.arange(1, T + 1)).sum()),
                              wshare_D=float(np.nansum(w15 * shD)) if mT < 1 else np.nan,
                              wshare_Rp8=float(np.nansum(w15 * shR)) if mT < 1 else np.nan,
                              frac_of_oracle_pct=float(ref.frac_of_oracle_pct), saved_pct=float(ref.saved_pct),
                              oracle_saved_pct=float(ref.oracle_saved_pct)))
    # ---------------- (d) one point per model
    cm = pd.DataFrame([r for r in rowsC if r["model"] == n and r.get("feasible")])
    L_ = cm[cm.score == "learned"]; okY = L_[(L_.oracle_saved_pct > 0) & L_.frac_of_oracle_pct.notna()]
    crc_ok = crc_ref[crc_ref.feasible.astype(str) == "True"]
    pts.append(dict(tag, cluster=f"{fam}_{d}_{w}", x_wshare_D=float(L_.wshare_D.mean()), x_uniform_D=float(np.nanmean(shD)),
                    y_frac_of_oracle=float(okY.frac_of_oracle_pct.mean()),
                    y_maxratio=float(crc_ok[crc_ok.score == "learned"].saved_pct.max() / crc_ok[crc_ok.score == "oracle"].saved_pct.max()),
                    n_alpha_x=int(L_.wshare_D.notna().sum()), n_alpha_y=int(len(okY))))
    log(n)

A_ = pd.DataFrame(rowsA); A_.to_csv(f"{O}/a_transforms.csv", index=False)
B_ = pd.DataFrame(rowsB); B_.to_csv(f"{O}/b_brightness.csv", index=False)
C_ = pd.DataFrame(rowsC); C_.to_csv(f"{O}/c_weighted.csv", index=False)
P = pd.DataFrame(pts); P.to_csv(f"{O}/d_points.csv", index=False)

if len(MODELS) == 1: print("stage3: single model, (a)-(c) only, no H1/H2 decision"); sys.exit(0)
# ---------------- H1 decision (official, Rp8, main c, all images, t=1..4)
S = A_[(A_.quantity == "Rp8") & (A_.images == "all") & (A_.t <= 4)].groupby(["family", "dataset", "variant", "transform", "seed"]).seed_share.mean() \
    .groupby(["family", "dataset", "variant", "transform"]).mean().unstack("transform")
off = S.loc["official"]
okl, okn = (off["log"] >= 0.5), (off["energy"] >= 0.5)
n_ok = int(okl.sum() + okn.sum())
H1 = "支持" if n_ok == 4 else ("不支持" if n_ok == 0 else "部分支持")


# ---------------- H2
def spearman_ci(x, y, cl):
    r = spearmanr(x, y).statistic; n = len(x); z = np.arctanh(r); se = 1 / np.sqrt(n - 3)
    rng = np.random.default_rng(BOOT_SEED); uc = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in uc}; bs = []
    for _ in range(BOOT):
        ii = np.concatenate([idx[c] for c in rng.choice(uc, len(uc), replace=True)])
        if np.unique(x[ii]).size > 1 and np.unique(y[ii]).size > 1: bs.append(spearmanr(x[ii], y[ii]).statistic)
    bs = np.array(bs)
    return dict(rho=float(r), n=n, n_clusters=int(len(uc)), fisher_ci=[float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))],
                cluster_boot_ci=[float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))], n_boot_valid=int(np.isfinite(bs).sum()))
H2 = {}
for xn in ("x_wshare_D", "x_uniform_D"):
    for yn in ("y_frac_of_oracle", "y_maxratio"):
        H2[f"{xn}|{yn}|all24"] = spearman_ci(P[xn].values, P[yn].values, P.cluster.values)
        o = P[P.family == "own"]; H2[f"{xn}|{yn}|own18"] = spearman_ci(o[xn].values, o[yn].values, o.cluster.values)
m = H2["x_wshare_D|y_frac_of_oracle|all24"]
H2v = "支持" if (m["rho"] < 0 and m["cluster_boot_ci"][1] < 0) else "不支持"
summ = dict(H1=dict(verdict=H1, S_t1to4=S.round(4).reset_index().to_dict("records")), H2=dict(verdict=H2v, tests=H2),
            meta=dict(script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                      protocol_sha256=hashlib.sha256(open("/mnt/ssd2/dzy/exp_paper/PROTOCOL.md", "rb").read()).hexdigest(),
                      cmd=" ".join(sys.argv), finished=time.strftime("%F %T")))
json.dump(summ, open(f"{O}/summary.json", "w"), indent=1, ensure_ascii=False)
print(S.round(3).to_string()); print("H1:", H1); print(json.dumps(H2, indent=1)); print("H2:", H2v)
