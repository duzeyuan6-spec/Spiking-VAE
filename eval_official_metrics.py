"""Post-hoc IS / AE-FD / FID for an official FSVAE checkpoint, using the UNMODIFIED official metric code
(third_party/FullySpikingVAE @ ffadb3d), with the same arguments main_fsvae.py uses at the last epoch:
  IS: batch_size 256, batch_times 10;  AE-FD: num_gen 5000;  FID (clean-fid): num_gen 5000.
Why: the official FashionMNIST AE-FD feature checkpoint (metrics/stat_checkpoints/fashion_64.pth) was saved on cuda:1,
so torch.load without map_location fails when only one GPU is visible. Here torch.load gets map_location=<current device>.
Nothing else is changed. Results -> <run_dir>/metrics_posthoc.json
usage (env fsvae_official, PYTHONPATH empty):
  python eval_official_metrics.py --run_dir fsvae_runs/fsvae_fmnist_s0 --seed 12345 [--ckpt checkpoint.pth]
"""
import argparse, os, sys, json, time, random, hashlib, functools
SELF = os.path.abspath(__file__)
REPO = "/mnt/ssd2/dzy/exp_paper/third_party/FullySpikingVAE"
ROOT = "/mnt/ssd2/dzy/exp_paper"
ap = argparse.ArgumentParser(); ap.add_argument("--run_dir", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--ckpt", default="checkpoint.pth")
ap.add_argument("--is_bs", type=int, default=256); ap.add_argument("--is_times", type=int, default=10)   # defaults = main_fsvae last epoch
ap.add_argument("--tag", default="")
a = ap.parse_args()
run = os.path.abspath(a.run_dir); meta = json.load(open(os.path.join(run, "run_meta.json")))
name = meta["argv_main"][0]; cfg = meta["argv_main"][meta["argv_main"].index("-config") + 1]
os.chdir(run)
sys.path[:0] = [f"{ROOT}/fsvae_runs/stubs", REPO]
import numpy as np, torch
dev = torch.device("cuda:0")
torch.load = functools.partial(torch.load, map_location=dev)   # the only change vs. the official call path
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

import global_v as glv
from network_parser import parse
params = parse(cfg); nc = params["Network"]; glv.init(nc, [0])
import fsvae_models.fsvae as fsvae
import metrics.inception_score as m_is, metrics.clean_fid as m_fid, metrics.autoencoder_fid as m_ae
net = (fsvae.FSVAE() if nc["model"] == "FSVAE" else fsvae.FSVAELarge()).to(dev)
ck = os.path.join(run, "checkpoint", name, a.ckpt)
net.load_state_dict(torch.load(ck)); net.eval()
ds = {"MNIST": "mnist", "FashionMNIST": "fashion", "CelebA": "celeba", "CIFAR10": "cifar10"}[nc["dataset"]]
out = dict(is_bs=a.is_bs, is_times=a.is_times, run=name, ckpt=ck, ckpt_sha256=hashlib.sha256(open(ck, "rb").read()).hexdigest(), seed=a.seed,
           torch=torch.__version__, tf32_note="torch 1.7.1 default (TF32 matmul on Ampere), same as training",
           script_sha256=hashlib.sha256(open(SELF, "rb").read()).hexdigest(), start=time.strftime("%F %T"))
t0 = time.time()
with torch.no_grad():
    out["IS_mean"], out["IS_std"] = map(float, m_is.get_inception_score(net, device=dev, batch_size=a.is_bs, batch_times=a.is_times))
    print("IS", out["IS_mean"], out["IS_std"], flush=True)
    out["AE_FD"] = float(m_ae.get_autoencoder_frechet_distance(net, ds, dev, 5000)); print("AE-FD", out["AE_FD"], flush=True)
    out["FID"] = float(m_fid.get_clean_fid_score(net, nc["dataset"], dev, 5000)); print("FID", out["FID"], flush=True)
out["seconds"] = round(time.time() - t0, 1)
json.dump(out, open(os.path.join(run, f"metrics_posthoc{a.tag}.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
