"""Stage 3 speed test WITHOUT any dataset download: official FSVAE (unmodified code, third_party @ ffadb3d) training step on
random tensors with the official CelebA / CIFAR10 configs (batch 250, T 16, AdamW lr 1e-3 wd 1e-3, MMD loss, scheduled sampling).
Measures GPU time per iteration + peak memory only; data loading (JPEG decode, CenterCrop, Resize, 8 workers) is NOT included.
Also: loads the official pretrained CelebA demo checkpoint (demo_checkpoint/fsvae_celeba_demo.pth) into FSVAELarge to confirm
the architecture, and times one eval forward of it.
usage (env fsvae_official, PYTHONPATH empty): CUDA_VISIBLE_DEVICES=g python speedtest_stage3.py --cfg CelebA --iters 30
"""
import argparse, os, sys, time, json
REPO = "/mnt/ssd2/dzy/exp_paper/third_party/FullySpikingVAE"; ROOT = "/mnt/ssd2/dzy/exp_paper"
ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--warmup", type=int, default=5); a = ap.parse_args()
sys.path[:0] = [f"{ROOT}/fsvae_runs/stubs", REPO]
import torch, numpy as np
torch.manual_seed(0)
import global_v as glv
from network_parser import parse
nc = parse(f"{REPO}/NetworkConfigs/{a.cfg}.yaml")["Network"]; glv.init(nc, [0])
import fsvae_models.fsvae as fsvae
dev = torch.device("cuda:0")
net = (fsvae.FSVAELarge() if nc["model"] == "FSVAE_large" else fsvae.FSVAE()).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=nc["lr"], betas=(0.9, 0.999), weight_decay=0.001)
net.update_p(0, nc["epochs"]); net.train()
B, T, C, H = nc["batch_size"], nc["n_steps"], nc["in_channels"], nc["input_size"]
x = torch.rand(B, C, H, H, device=dev) * 2 - 1
times = []
for i in range(a.warmup + a.iters):
    torch.cuda.synchronize(); t0 = time.time()
    opt.zero_grad(); spk = x.unsqueeze(-1).repeat(1, 1, 1, 1, T)
    xr, q, p, z = net(spk, scheduled=nc["scheduled"]); L = net.loss_function_mmd(x, xr, q, p); L["loss"].backward(); opt.step()
    L["loss"].item(); torch.cuda.synchronize()
    if i >= a.warmup: times.append(time.time() - t0)
res = dict(cfg=a.cfg, model=nc["model"], batch=B, input=f"{C}x{H}x{H}", T=T, n_params=sum(p.numel() for p in net.parameters()),
           sec_per_iter_median=float(np.median(times)), sec_per_iter_mean=float(np.mean(times)),
           peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
           cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
if a.cfg == "CelebA":
    sd = torch.load(f"{REPO}/demo_checkpoint/fsvae_celeba_demo.pth", map_location=dev)
    m = fsvae.FSVAELarge().to(dev); r = m.load_state_dict(sd); m.eval()
    res["demo_ckpt_load"] = str(r)
    with torch.no_grad():
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3): m(x.unsqueeze(-1).repeat(1, 1, 1, 1, T), scheduled=False)
        torch.cuda.synchronize(); res["demo_eval_fwd_sec_per_batch250"] = (time.time() - t0) / 3
print(json.dumps(res, indent=1))
os.makedirs(f"{ROOT}/results/stage3", exist_ok=True)
json.dump(res, open(f"{ROOT}/results/stage3/speedtest_{a.cfg}.json", "w"), indent=1)
