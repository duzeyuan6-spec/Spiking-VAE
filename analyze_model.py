"""Unified evaluation of one checkpoint according to ~/exp_paper/PROTOCOL.md (fixed 2026-12-09).

usage: analyze_model.py --ckpt PATH --dataset {mnist,fmnist} --out DIR [--kind own] [--validate] [--reuse_cache]
outputs in DIR: metrics.json, crc.csv, curves.csv, p4.csv, p2.csv, importance.csv, cv.csv, fig_model.png, cache_*.npz
--validate additionally evaluates CRC at the absolute α of the earlier reports (only for checking against them)."""
import argparse, hashlib, json, os, sys, time, itertools, platform
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import spearmanr
import adapters

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--kind", default="own"); ap.add_argument("--validate", action="store_true"); ap.add_argument("--reuse_cache", action="store_true")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda"; t_start = time.time()
log = lambda *s: print(f"[{time.time() - t_start:6.0f}s]", *s, flush=True)

# ------------------------------------------------------------------ protocol constants (PROTOCOL.md)
BS, EPS, C_LOG = 250, 1e-6, 1e-6
SETS = {"eval": (False, np.arange(10000), 0), "train": (True, np.arange(2000, 12000), 4_000_000), "aux": (True, np.arange(2000), 3_000_000)}
K_P2, K_P4, REF8, REF32 = 5, [1, 2, 4, 8], list(range(8, 16)), list(range(8, 40))
N_P2 = 100
C_REL = [0.0025, 0.0075, 0.025, 0.05, 0.125, 0.25, 0.5]
ABS_ALPHAS_OLD = [1e-4, 3e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2]
NSPLIT, NCAL, SPLIT_SEED = 200, 5000, 20261209
GRID_POS = np.r_[-1.0, np.logspace(-12, 4, 2000), 1e30]
GRID_RAW = np.r_[-1e30, np.linspace(-60, 10, 3500), 1e30]
CV_GRID = list(itertools.product([64, 256], [2, 3], [1e-4]))
BUDGETS = [4, 8, 16]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
mse = lambda u, v: ((u - v) ** 2).mean(-1)

M = adapters.load(a.kind, a.ckpt, dev); T = M.T
meta = dict(ckpt=os.path.abspath(a.ckpt), ckpt_sha256=sha(a.ckpt), dataset=a.dataset, kind=a.kind, T=T, latent=M.latent,
            train_args=M.train_args, script_sha256=sha(__file__), adapters_sha256=sha(adapters.__file__),
            protocol_sha256=sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "PROTOCOL.md")),
            cmd=" ".join(sys.argv), torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
            gpu=torch.cuda.get_device_name(0), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))

# ------------------------------------------------------------------ §7 checks: truncation equivalence + noise prefix
ds_eval = adapters.get_dataset(a.dataset, False)
x8 = torch.stack([ds_eval[i][0] for i in range(8)]).to(dev); U8 = M.noise(range(8))
full = M.run(x8, U8)["xh"]
meta["check_truncation_maxdiff"] = max(float((M.run(x8, U8, n_steps=t)["xh"][:, -1] - full[:, t - 1]).abs().max()) for t in range(1, T + 1))
meta["check_noise_prefix_ok"] = all(M.noise_prefix_ok(s, t) for s in (0, 12345, 4_000_007) for t in range(1, T + 1))
assert meta["check_truncation_maxdiff"] <= 1e-5 and meta["check_noise_prefix_ok"], meta
log("checks ok", meta["check_truncation_maxdiff"], meta["check_noise_prefix_ok"])


# ------------------------------------------------------------------ forward caches
def forward(name):
    path = os.path.join(a.out, f"cache_{name}.npz")
    if a.reuse_cache and os.path.exists(path):
        return dict(np.load(path))
    train, idx_all, base = SETS[name]; ds = adapters.get_dataset(a.dataset, train); full_set = name == "eval"
    acc = {}; add = lambda k, v: acc.setdefault(k, []).append(v.float().cpu().numpy())
    ar = torch.arange(1, T + 1, device=dev).view(1, T, 1)
    for s in range(0, len(idx_all), BS):
        loc = np.arange(s, min(s + BS, len(idx_all))); idx = idx_all[loc]; B = len(idx)
        x = torch.stack([ds[int(i)][0] for i in idx]).to(dev); xf = x.flatten(1)
        seed = lambda k: base + 10_000 * k + loc
        nev = 8 if full_set else 1
        runs = [M.run(x, M.noise(seed(k))) for k in range(nev)]
        ev = torch.stack([r["xh"] for r in runs])                                   # (nev,B,T,P)
        refs = torch.stack([M.run(x, M.noise(seed(k)))["xh"][:, -1] for k in (REF32 if full_set else REF8)])
        x8b = refs[:8].mean(0); o = runs[0]; x0 = ev[0]
        nP2 = K_P2 if full_set else 1
        add("Rp8", torch.stack([mse(ev[k], x8b[:, None]) for k in range(nP2)], 1))   # (B,nP2,T)
        add("R", torch.stack([mse(ev[k], ev[k][:, -1:]) for k in range(nP2)], 1))
        add("L0", mse(x0, xf[:, None]))
        nan = lambda: torch.full((B, T), float("nan"), device=dev)
        out = nan(); out[:, 1:] = mse(x0[:, 1:], x0[:, :-1]); add("out", out)
        if o["q"] is not None:
            qb = (o["q"].cumsum(1) / ar).clamp(EPS, 1 - EPS); u, v = qb[:, 1:], qb[:, :-1]
            kl = nan(); kl[:, 1:] = (u * (u / v).log() + (1 - u) * ((1 - u) / (1 - v)).log()).sum(2); add("post_kl", kl)
            l1 = nan(); l1[:, 1:] = (u - v).abs().sum(2); add("post_l1", l1)
            add("post_ent", -(qb * qb.log() + (1 - qb) * (1 - qb).log()).mean(2))
        add("pix_mean", x0.mean(2)); add("pix_var", x0.var(2))
        add("zrate", o["z"].float().mean(2)); add("zcum", o["z"].float().cumsum(1).div(ar).mean(2))
        if full_set:
            x32 = refs.mean(0); add("Rp32", mse(x0, x32[:, None]))
            Lk = torch.zeros(B, 4, T, device=dev); DV = torch.zeros(B, 4, T, device=dev)
            for ki, K in enumerate(K_P4):
                G = 8 // K
                for g in range(G):
                    y = ev[g * K:(g + 1) * K].mean(0); Lk[:, ki] += mse(y, xf[:, None]) / G; DV[:, ki] += mse(y, x32[:, None]) / G
            add("LK", Lk); add("DEV", DV); add("L_x8", mse(x8b, xf)); add("L_x32", mse(x32, xf))
    res = {k: np.concatenate(v) for k, v in acc.items()}
    res["img_idx"] = idx_all; res["label"] = np.array([int(ds.targets[int(i)]) for i in idx_all])
    np.savez_compressed(path, **res)
    return res


C = {}
for nm in ["eval", "train", "aux"]:
    C[nm] = forward(nm); log("forward", nm)
meta["forward_sec"] = time.time() - t_start


def excess(Rp):
    Rp = Rp.astype(np.float64); D = np.maximum(Rp - Rp[:, -1:], 0)
    return D, np.maximum.accumulate(D[:, ::-1], 1)[:, ::-1].copy()


ev, tr, aux = C["eval"], C["train"], C["aux"]
D, De = excess(ev["Rp8"][:, 0]); _, Detr = excess(tr["Rp8"][:, 0]); _, Dea = excess(aux["Rp8"][:, 0]); N = D.shape[0]
assert (De[:, -1] == 0).all()
Bp = float(Dea.max()); scale = float(Dea[:, 0].mean())
ALPHAS = [c * scale for c in C_REL]
L = ev["L0"].astype(np.float64)


# ------------------------------------------------------------------ stopping helpers
def stop_matrix(S, tmin, grid):
    Sm = np.where(np.isnan(S), np.inf, S).astype(np.float64); Sm[:, :tmin - 1] = np.inf
    mrun = torch.as_tensor(np.minimum.accumulate(Sm, 1), device=dev); G = torch.as_tensor(grid, device=dev, dtype=torch.float64)
    st = torch.empty(N, len(grid), dtype=torch.long, device=dev)
    for c in range(0, N, 1000):
        st[c:c + 1000] = (mrun[c:c + 1000, None, :] > G[None, :, None]).sum(2).clamp(max=T - 1)
    first = torch.as_tensor(np.argmax(np.isfinite(Sm), 1), device=dev)
    assert (st[:, 0] == T - 1).all(), "low endpoint must mean 'run to T'"
    assert (st[:, -1] == first).all(), "high endpoint must mean 'stop at first allowed t'"
    return st


mD = np.minimum.accumulate(D.mean(0)); ts = np.arange(1, T + 1)
fixed = lambda r: np.interp(r, mD[::-1], ts[::-1])                     # randomized fixed step: risk -> steps
rng_s = np.random.default_rng(SPLIT_SEED); perms = np.stack([rng_s.permutation(N) for _ in range(NSPLIT)])
ar_s = torch.arange(NSPLIT, device=dev)[:, None]
Mc = torch.zeros(NSPLIT, N, device=dev, dtype=torch.float64); Mt = torch.zeros_like(Mc)
Mc[ar_s, torch.as_tensor(perms[:, :NCAL], device=dev)] = 1.0 / NCAL
Mt[ar_s, torch.as_tensor(perms[:, NCAL:], device=dev)] = 1.0 / (N - NCAL)
GD, GDe, GL = (torch.as_tensor(v, device=dev) for v in (D, De, L))


def crc_eval(st, alphas):
    """returns list of dicts per alpha (P1 + P3 metrics, aggregated over splits)."""
    Lt = GDe.clamp(max=Bp).gather(1, st); n = NCAL
    lhs = (n / (n + 1)) * (Mc @ Lt) + Bp / (n + 1)                           # (S,G)
    rD, rT, rS, rL = (Mt @ GD.gather(1, st)), (Mt @ Lt), (Mt @ (st + 1).double()), (Mt @ GL.gather(1, st))
    out = []
    for al in alphas:
        cond = lhs <= al
        if not cond.any(1).all():
            out.append(dict(alpha=al, feasible=False)); continue
        g = (cond.shape[1] - 1 - torch.flip(cond, [1]).int().argmax(1))[:, None]
        d, tl, s_, l_ = (X.gather(1, g).squeeze(1).cpu().numpy() for X in (rD, rT, rS, rL))
        fs = fixed(d)
        out.append(dict(alpha=al, feasible=True, risk_mean=d.mean(), risk_p95=np.quantile(d, .95), frac_split_gt_alpha=(d > al).mean(),
                        ratio_risk_alpha=d.mean() / al, trunc_loss_mean=tl.mean(), ratio_trunc_alpha=tl.mean() / al,
                        steps_mean=s_.mean(), fixed_steps_same_risk=fs.mean(), saved_steps=(fs - s_).mean(),
                        saved_pct=100 * ((fs - s_) / fs).mean(), L_at_stop=l_.mean()))
    return out


def uncal_max(st):
    risk = GD.gather(1, st).mean(0).cpu().numpy(); steps = (st + 1).double().mean(0).cpu().numpy()
    pct = 100 * (fixed(risk) - steps) / fixed(risk); pos = risk > 0
    return float(pct[pos].max()), float(risk[pos][pct[pos].argmax()])


def within_t_rho(S, Dref):
    return float(np.nanmean([spearmanr(S[:, t], Dref[:, t]).statistic for t in range(1, T - 1)]))


# ------------------------------------------------------------------ learned score (exp_score features, CV per model)
FEATS = ["t", "lo_t", "lo_t1", "lo_t2", "lo_mean", "lo_slope", "ent", "ent_d1", "lkl_t", "lkl_t1", "lkl_t2",
         "ll1_t", "ll1_t1", "ll1_t2", "pix_mean", "pix_var", "zrate", "zcum"]
GROUPS = {"t": ["t"], "out (last 3, mean, slope)": ["lo_t", "lo_t1", "lo_t2", "lo_mean", "lo_slope"],
          "post_ent": ["ent", "ent_d1"], "post_kl (last 3)": ["lkl_t", "lkl_t1", "lkl_t2"], "post_l1 (last 3)": ["ll1_t", "ll1_t1", "ll1_t2"],
          "x̂_t pixel stats": ["pix_mean", "pix_var"], "latent spike rate": ["zrate", "zcum"]}


def lag(A, k):
    B = np.full_like(A, np.nan); B[:, k:] = A[:, :A.shape[1] - k]; return B


def features(d):
    n = d["out"].shape[0]; lo = np.log(d["out"] + 1e-12)
    nanm = np.full_like(lo, np.nan)
    lkl = np.log(d["post_kl"] + 1e-12) if "post_kl" in d else nanm; ll1 = np.log(d["post_l1"] + 1e-12) if "post_l1" in d else nanm
    ent = d["post_ent"] if "post_ent" in d else nanm
    cnt = np.cumsum(~np.isnan(lo), 1); lo_mean = np.nancumsum(lo, 1) / np.maximum(cnt, 1); lo_mean[cnt == 0] = np.nan
    F = dict(t=np.tile(np.arange(1, T + 1, dtype=float), (n, 1)), lo_t=lo, lo_t1=lag(lo, 1), lo_t2=lag(lo, 2), lo_mean=lo_mean,
             lo_slope=(lo - lag(lo, 2)) / 2, ent=ent, ent_d1=ent - lag(ent, 1), lkl_t=lkl, lkl_t1=lag(lkl, 1), lkl_t2=lag(lkl, 2),
             ll1_t=ll1, ll1_t1=lag(ll1, 1), ll1_t2=lag(ll1, 2), pix_mean=d["pix_mean"], pix_var=d["pix_var"], zrate=d["zrate"], zcum=d["zcum"])
    return np.stack([F[k] for k in FEATS], 2)


class MLP(nn.Module):
    def __init__(s, f, h, nl):
        super().__init__(); layers = [nn.Linear(2 * f, h), nn.SiLU()]
        for _ in range(nl - 1): layers += [nn.Linear(h, h), nn.SiLU()]
        s.net = nn.Sequential(*layers, nn.Linear(h, 1))
    def forward(s, x): return s.net(x).squeeze(-1)


def prep(X, mu, sd):
    Z = (X - mu) / sd; Mk = np.isnan(Z); Z[Mk] = 0
    return torch.as_tensor(np.concatenate([Z, Mk.astype(float)], -1), dtype=torch.float32, device=dev)


def fit(Xtr, ytr, h, nl, wd, epochs=25, seed=0):
    torch.manual_seed(seed); m = MLP(Xtr.shape[1] // 2, h, nl).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=wd); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator(device="cpu").manual_seed(seed); n = len(ytr)
    for _ in range(epochs):
        for b in torch.randperm(n, generator=g).split(1024):
            b = b.to(dev); loss = ((m(Xtr[b]) - ytr[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return m.eval()


F_ = len(FEATS); flat = lambda X, mu, sd: prep(X, mu, sd).reshape(-1, 2 * F_)
Xtr, Xev = features(tr), features(ev)
mu, sd = np.nanmean(Xtr.reshape(-1, F_), 0), np.nanstd(Xtr.reshape(-1, F_), 0) + 1e-8
mu, sd = np.nan_to_num(mu), np.where(np.isnan(sd), 1.0, sd)
Ytr = np.log(Detr + C_LOG); folds = np.random.default_rng(0).permutation(len(Ytr)) % 5
cv = []
for h, nl, wd in CV_GRID:
    e_, r_ = [], []
    for f in range(5):
        i_, o_ = folds != f, folds == f
        m = fit(flat(Xtr[i_], mu, sd), torch.as_tensor(Ytr[i_].ravel(), dtype=torch.float32, device=dev), h, nl, wd)
        with torch.no_grad():
            p = m(flat(Xtr[o_], mu, sd)).cpu().numpy().reshape(-1, T)
        e_.append(float(((p - Ytr[o_]) ** 2).mean())); r_.append(within_t_rho(p, Detr[o_]))
    cv.append(dict(hidden=h, layers=nl, wd=wd, cv_mse=float(np.mean(e_)), cv_within_t_rho=float(np.mean(r_))))
    log("cv", cv[-1])
cvd = pd.DataFrame(cv); best = cvd.loc[cvd.cv_mse.idxmin()]; h, nl, wd = int(best.hidden), int(best.layers), float(best.wd)
mdl = fit(flat(Xtr, mu, sd), torch.as_tensor(Ytr.ravel(), dtype=torch.float32, device=dev), h, nl, wd)
with torch.no_grad():
    P = mdl(flat(Xev, mu, sd)).cpu().numpy().reshape(N, T)
np.save(os.path.join(a.out, "learned_eval.npy"), P)
i_, o_ = folds != 0, folds == 0
m0 = fit(flat(Xtr[i_], mu, sd), torch.as_tensor(Ytr[i_].ravel(), dtype=torch.float32, device=dev), h, nl, wd)
def sc_(Xb):
    with torch.no_grad():
        p = m0(flat(Xb, mu, sd)).cpu().numpy().reshape(-1, T)
    return float(((p - Ytr[o_]) ** 2).mean()), within_t_rho(p, Detr[o_])
b_mse, b_rho = sc_(Xtr[o_]); rng_i = np.random.default_rng(1); imp = []
for gname, cols in GROUPS.items():
    Xp = Xtr[o_].copy(); perm = rng_i.permutation(Xp.shape[0])
    for c in cols:
        j = FEATS.index(c); Xp[:, :, j] = Xp[perm, :, j]
    pm, pr = sc_(Xp); imp.append(dict(group=gname, d_mse=pm - b_mse, d_within_t_rho=b_rho - pr))
log("learned done", dict(hidden=h, layers=nl, wd=wd))

# ------------------------------------------------------------------ posterior score selection (train set only)
post_sel = {}
for k in ["post_kl", "post_l1", "post_ent"]:
    if k in tr:
        post_sel[k] = within_t_rho(tr[k], Detr)
post_best = max(post_sel, key=post_sel.get) if post_sel else None

SCORES = [("oracle", 1, De, GRID_POS), ("learned", 1, P, GRID_RAW), ("out", 2, ev["out"], GRID_POS)]
if post_best:
    SCORES.append(("post_best", 2, ev[post_best], GRID_POS))

# ------------------------------------------------------------------ P1 + P3
rows, rows_val, p3s = [], [], {}
for sc, tmin, S, grid in SCORES:
    st = stop_matrix(S, tmin, grid)
    for c, r in zip(C_REL, crc_eval(st, ALPHAS)):
        rows.append(dict(score=sc, tmin=tmin, c=c, **r))
    if a.validate:
        for r in crc_eval(st, ABS_ALPHAS_OLD):
            rows_val.append(dict(score=sc, tmin=tmin, **r))
    mx, at = uncal_max(st)
    p3s[sc] = dict(uncal_max_saved_pct=mx, uncal_risk_at_max=at, within_t_rho_Denv=within_t_rho(S, De) if sc != "oracle" else 1.0)
crc = pd.DataFrame(rows)
orc = crc[crc.score == "oracle"][["c", "saved_pct"]].rename(columns={"saved_pct": "oracle_saved_pct"})
crc = crc.merge(orc, on="c", how="left"); crc["frac_of_oracle_pct"] = 100 * crc.saved_pct / crc.oracle_saved_pct
crc.to_csv(os.path.join(a.out, "crc.csv"), index=False)
if a.validate:
    pd.DataFrame(rows_val).to_csv(os.path.join(a.out, "crc_validate_abs_alpha.csv"), index=False)
log("crc done")

curves = pd.DataFrame(dict(t=ts, L_mean=L.mean(0), D_mean=D.mean(0), Denv_mean=De.mean(0), Rp8_mean=ev["Rp8"][:, 0].mean(0),
                           R_mean=ev["R"][:, 0].mean(0), frac_D_zero=(D == 0).mean(0)))
curves.to_csv(os.path.join(a.out, "curves.csv"), index=False)

# ------------------------------------------------------------------ P2: seed share of across-(sample,seed) variance
p2 = []
for nm, A in [("R", ev["R"][:N_P2]), ("Rp8", ev["Rp8"][:N_P2]), ("D", np.stack([excess(ev["Rp8"][:N_P2, k])[0] for k in range(K_P2)], 1))]:
    A = A.astype(np.float64).transpose(1, 0, 2)                          # (K,N,T)
    within = A.var(0, ddof=1).mean(0); total = A.reshape(-1, T).var(0, ddof=1)
    for t in range(T - 1):
        p2.append(dict(quantity=nm, t=t + 1, seed_var_frac=within[t] / total[t], total_var=total[t]))
p2 = pd.DataFrame(p2); p2.to_csv(os.path.join(a.out, "p2.csv"), index=False)

# ------------------------------------------------------------------ P4
LK, DV = ev["LK"].astype(np.float64), ev["DEV"].astype(np.float64)
p4 = pd.DataFrame([dict(K=K, t=t, compute=K * t, L=LK[:, ki, t - 1].mean(), DEV=DV[:, ki, t - 1].mean())
                   for ki, K in enumerate(K_P4) for t in ts])
p4.to_csv(os.path.join(a.out, "p4.csv"), index=False)
cm = []
for b in BUDGETS:
    base = LK[:, 0, b - 1]; based = DV[:, 0, b - 1]
    for ki, K in enumerate(K_P4):
        t = b // K
        if K == 1 or b % K: continue
        dl = LK[:, ki, t - 1] - base
        cm.append(dict(budget=b, K=K, t=t, L=LK[:, ki, t - 1].mean(), L_1xb=base.mean(), L_rel_pct=100 * dl.mean() / base.mean(),
                       L_diff_ci95=1.96 * dl.std(ddof=1) / np.sqrt(N), frac_samples_better=float((dl < 0).mean()),
                       DEV_rel_pct=100 * (DV[:, ki, t - 1].mean() / based.mean() - 1)))
lm = [dict(t=int(t), **{f"L_gain_K{K}_pct": 100 * (1 - LK[:, ki, t - 1].mean() / LK[:, 0, t - 1].mean()) for ki, K in enumerate(K_P4) if K > 1},
           **{f"DEV_gain_K{K}_pct": 100 * (1 - DV[:, ki, t - 1].mean() / DV[:, 0, t - 1].mean()) for ki, K in enumerate(K_P4) if K > 1})
      for t in ts]

# ------------------------------------------------------------------ metrics.json
P1 = {sc: dict(max_ratio_risk_alpha=float(g.ratio_risk_alpha.max()), max_ratio_trunc_alpha=float(g.ratio_trunc_alpha.max()),
               max_frac_split_gt_alpha=float(g.frac_split_gt_alpha.max()), n_infeasible=int((~g.feasible.astype(bool)).sum()))
      for sc, g in crc.groupby("score")}
metrics = dict(
    meta=meta,
    protocol=dict(alpha_scale_mean_Denv1_aux=scale, c=C_REL, alphas=ALPHAS, B_prime=Bp, eval_frac_Denv_gt_Bprime=float((De[:, 0] > Bp).mean()),
                  n_eval=N, n_train=len(Ytr), n_aux=len(Dea), n_splits=NSPLIT, n_cal=NCAL, ref="x̄8 (k=8..15)", eval_traj="k=0"),
    P1=dict(summary=P1, per_alpha=crc[["score", "c", "alpha", "feasible", "risk_mean", "risk_p95", "frac_split_gt_alpha", "ratio_risk_alpha",
                                       "trunc_loss_mean"]].to_dict("records")),
    P2=dict(n_samples=N_P2, n_seeds=K_P2, seeds="k=0..4", by_quantity={q: dict(min=float(g.seed_var_frac.min()), max=float(g.seed_var_frac.max()),
                                                                                    by_t=g.seed_var_frac.round(4).tolist()) for q, g in p2.groupby("quantity")}),
    P3=dict(L_T=float(L[:, -1].mean()), L_t=L.mean(0).tolist(), D_t=D.mean(0).tolist(), noise_floor_RpT=float(ev["Rp8"][:, 0, -1].mean()),
            L_x8=float(ev["L_x8"].mean()), L_x32=float(ev["L_x32"].mean()),
            scores=p3s, post_best=post_best, post_selection_train_rho=post_sel,
            learned=dict(best=dict(hidden=h, layers=nl, wd=wd), cv=cv, importance=imp),
            per_alpha=crc[["score", "tmin", "c", "alpha", "steps_mean", "fixed_steps_same_risk", "saved_steps", "saved_pct", "frac_of_oracle_pct",
                           "L_at_stop"]].to_dict("records")),
    P4=dict(n_eval_traj=8, K=K_P4, compute_matched=cm, latency_matched=lm, L_1x16=float(LK[:, 0, -1].mean()),
            DEV_ref="x̄32 (k=8..39)"),
    sec=time.time() - t_start)
json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1, default=float)
pd.DataFrame(cv).to_csv(os.path.join(a.out, "cv.csv"), index=False); pd.DataFrame(imp).to_csv(os.path.join(a.out, "importance.csv"), index=False)

# ------------------------------------------------------------------ figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 3, figsize=(17, 9.5)); col = dict(oracle="k", learned="C1", out="C0", post_best="C2")
for sc, g in crc[crc.feasible.astype(bool)].groupby("score"):
    ax[0, 0].plot(g.alpha, g.risk_mean, "o-", color=col[sc], label=sc)
    ax[0, 2].plot(g.alpha, g.saved_pct, "o-", color=col[sc], label=f"{sc} (t_min={g.tmin.iloc[0]})")
ax[0, 0].plot(ALPHAS, ALPHAS, "r:", label="y=α"); ax[0, 0].set(xscale="log", yscale="log", xlabel="α", ylabel="realized mean D (200 splits)", title="P1 validity")
ax[0, 0].legend()
for q, g in p2.groupby("quantity"):
    ax[0, 1].plot(g.t, g.seed_var_frac, "o-", label=q)
ax[0, 1].set(ylim=(0, 1), xlabel="t", ylabel="seed share of variance", title=f"P2 ({N_P2} samples × {K_P2} seeds)"); ax[0, 1].legend()
ax[0, 2].axhline(5, color="r", lw=.5); ax[0, 2].set(xscale="log", xlabel="α", ylabel="% saved vs randomized fixed step", title="P3 CRC savings"); ax[0, 2].legend()
ax[1, 0].plot(ts, L.mean(0), "o-"); ax[1, 0].set(yscale="log", xlabel="t", ylabel="mean L_t", title=f"P3 fixed-step L_t (L_T={L[:, -1].mean():.4f})")
for K in K_P4:
    g = p4[p4.K == K]
    ax[1, 1].plot(g.compute, g.L, "o-", ms=3, label=f"K={K}"); ax[1, 2].plot(g.t, g.L, "o-", ms=3, label=f"K={K}")
ax[1, 1].set(xscale="log", yscale="log", xlabel="compute K·t", ylabel="L", title="P4 compute-matched"); ax[1, 1].legend()
ax[1, 2].set(yscale="log", xlabel="latency t", ylabel="L", title="P4 latency-matched"); ax[1, 2].legend()
fig.suptitle(f"{os.path.basename(a.ckpt)} / {a.dataset}: N={N} eval images, eval traj k=0, ref x̄8, {NSPLIT} CRC splits")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_model.png"), dpi=110)
log("done", json.dumps({sc: round(v["uncal_max_saved_pct"], 2) for sc, v in p3s.items()}))
