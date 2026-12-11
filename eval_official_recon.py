"""Official-style test reconstruction loss for an official FSVAE checkpoint (results/stage3/PLAN.md §7):
same as main_fsvae.test(): official test loader (load_dataset_snn, incl. its RandomHorizontalFlip for CelebA), input in
[-1,1] repeated over T, network(x, scheduled=config['scheduled']) in eval mode, F.mse_loss(x_recon, x) averaged over
batches with AverageMeter (equal weight per batch). Unmodified official code; only seeds set.
usage (env fsvae_official, PYTHONPATH empty): python eval_official_recon.py --run_dir fsvae_runs/<name> --seed 12345
writes <run_dir>/recon_posthoc.json
"""
import argparse, os, sys, json, time, random, hashlib
SELF = os.path.abspath(__file__)
REPO = "/mnt/ssd2/dzy/exp_paper/third_party/FullySpikingVAE"; ROOT = "/mnt/ssd2/dzy/exp_paper"
ap = argparse.ArgumentParser(); ap.add_argument("--run_dir", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--ckpt", default="checkpoint.pth"); a = ap.parse_args()
run = os.path.abspath(a.run_dir); meta = json.load(open(os.path.join(run, "run_meta.json")))
name = meta["argv_main"][0]; cfg = meta["argv_main"][meta["argv_main"].index("-config") + 1]
os.chdir(run); sys.path[:0] = [f"{ROOT}/fsvae_runs/stubs", REPO]
import numpy as np, torch
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
import global_v as glv
from network_parser import parse
nc = parse(cfg)["Network"]; glv.init(nc, [0])
import fsvae_models.fsvae as fsvae
from datasets import load_dataset_snn
dev = torch.device("cuda:0")
net = (fsvae.FSVAELarge() if nc["model"] == "FSVAE_large" else fsvae.FSVAE()).to(dev)
ck = os.path.join(run, "checkpoint", name, a.ckpt); net.load_state_dict(torch.load(ck, map_location=dev)); net.eval()
loaders = {"MNIST": load_dataset_snn.load_mnist, "FashionMNIST": load_dataset_snn.load_fashionmnist,
           "CIFAR10": load_dataset_snn.load_cifar10, "CelebA": load_dataset_snn.load_celebA}
_, test_loader = loaders[nc["dataset"]](os.path.expanduser(nc["data_path"]))
T = nc["n_steps"]; losses = []; n = 0; t0 = time.time()
with torch.no_grad():
    for i, (x, _) in enumerate(test_loader):
        x = x.to(dev); xr, q, p, z = net(x.unsqueeze(-1).repeat(1, 1, 1, 1, T), scheduled=nc["scheduled"])
        losses.append(float(net.loss_function_mmd(x, xr, q, p)["Reconstruction_Loss"])); n += len(x)
        if i % 10 == 0: print(f"[{i}/{len(test_loader)}] recon so far {np.mean(losses):.5f}", flush=True)
out = dict(run=name, ckpt=ck, ckpt_sha256=hashlib.sha256(open(ck, "rb").read()).hexdigest(), seed=a.seed, n_images=n,
           n_batches=len(losses), recon_batch_mean=float(np.mean(losses)), seconds=round(time.time() - t0, 1),
           torch=torch.__version__, script_sha256=hashlib.sha256(open(SELF, "rb").read()).hexdigest())
json.dump(out, open(os.path.join(run, "recon_posthoc.json"), "w"), indent=1); print(json.dumps(out, indent=1))
