"""Run the UNMODIFIED official FSVAE main_fsvae.py (third_party/FullySpikingVAE @ ffadb3d) with:
  * a pycuda stub on sys.path (pycuda build failed; the official code only uses it for device info),
  * explicit seeds (the official code sets none): random / numpy / torch / torch.cuda,
  * optional: IS / AE-FD / FID computed only at the last epoch (--metrics last), training itself unchanged.
The run directory gets symlinks: data -> fsvae_runs/data, metrics -> official metrics/, NetworkConfigs.
usage (env fsvae_official):
  python run_official_fsvae.py --run_dir fsvae_runs/<name> --seed S --metrics {every,last} -- <name> -config NetworkConfigs/MNIST.yaml -device 0
"""
import argparse, os, sys, random, runpy, json, time, hashlib, platform

SELF = os.path.abspath(__file__)
REPO = "/mnt/ssd2/dzy/exp_paper/third_party/FullySpikingVAE"
ROOT = "/mnt/ssd2/dzy/exp_paper"
ap = argparse.ArgumentParser(); ap.add_argument("--run_dir", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--metrics", choices=["every", "last"], default="every"); ap.add_argument("--epochs", type=int, default=None,
                help="speed test only: override epochs (copies the yaml into run_dir)")
a, rest = ap.parse_known_args(); rest = [r for r in rest if r != "--"]

run = os.path.abspath(a.run_dir); os.makedirs(run, exist_ok=True)
for name, tgt in (("data", f"{ROOT}/fsvae_runs/data"), ("metrics", f"{REPO}/metrics"), ("NetworkConfigs", f"{REPO}/NetworkConfigs")):
    p = os.path.join(run, name)
    if not os.path.lexists(p): os.symlink(tgt, p)
os.chdir(run)
if a.epochs is not None:  # speed test: same config, fewer epochs (written into run_dir, official file untouched)
    i = rest.index("-config"); src = rest[i + 1]; txt = open(src).read()
    import re; txt = re.sub(r"epochs:\s*\d+", f"epochs: {a.epochs}", txt); dst = os.path.join(run, "config_override.yaml")
    open(dst, "w").write(txt); rest[i + 1] = dst

sys.path[:0] = [f"{ROOT}/fsvae_runs/stubs", REPO]
import numpy as np, torch
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

json.dump(dict(cmd=" ".join(sys.argv), seed=a.seed, metrics=a.metrics, epochs_override=a.epochs, argv_main=rest,
               repo_commit="ffadb3d4bf4fe02927acb241ac11e6ad693c22dc", torch=torch.__version__, numpy=np.__version__,
               python=platform.python_version(), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
               wrapper_sha256=hashlib.sha256(open(SELF, "rb").read()).hexdigest(), start=time.strftime("%F %T")),
          open(os.path.join(run, "run_meta.json"), "w"), indent=1)

if a.metrics == "last":
    import yaml
    i = rest.index("-config"); E = yaml.safe_load(open(rest[i + 1]))["Network"]["epochs"]
    import metrics.inception_score as m_is, metrics.clean_fid as m_fid, metrics.autoencoder_fid as m_ae
    def only_last(mod, fn, nan):
        f = getattr(mod, fn); c = {"n": 0}
        def g(*x, **k):
            c["n"] += 1
            return f(*x, **k) if c["n"] == E else nan
        setattr(mod, fn, g)
    only_last(m_is, "get_inception_score", (float("nan"), float("nan")))
    only_last(m_fid, "get_clean_fid_score", float("nan"))
    only_last(m_ae, "get_autoencoder_frechet_distance", float("nan"))

sys.argv = [f"{REPO}/main_fsvae.py"] + rest
runpy.run_path(f"{REPO}/main_fsvae.py", run_name="__main__")
