"""[exp_stoppable copy of ~/exp_monotonicity/train.py]
Changes: --dataset {mnist,fmnist} (data read-only from the earlier phase dirs);
--weights {final,uniform,linear,mix}: rec = sum_t w_t SSE(x, xhat_t) / sum_t w_t, with
xhat_t = sigmoid(mean_{s<=t} I_s) (readouts). 'final' reproduces the original loss exactly.
Also logs rec_T (final-step SSE) so models are comparable. KL term, warm-up, optimiser unchanged."""
import argparse, json, time, os
import torch, torch.nn.functional as F
import torchvision, torchvision.transforms as Tr
from model import SpikingVAE, readouts, bern_kl

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["mnist", "fmnist"], required=True)
ap.add_argument("--weights", choices=["final", "uniform", "linear", "mix"], required=True)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--T", type=int, default=16)
ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--max_batches", type=int, default=0, help="debug: limit batches/epoch")
a = ap.parse_args()

torch.manual_seed(a.seed)
dev = "cuda"
tf = Tr.Compose([Tr.Pad(2), Tr.ToTensor()])
if a.dataset == "mnist":
    D, root = torchvision.datasets.MNIST, "/mnt/ssd2/dzy/exp_monotonicity/data"
else:
    D, root = torchvision.datasets.FashionMNIST, "/mnt/ssd2/dzy/exp_tradeoff/data"
tr = D(root, train=True, transform=tf)
te = D(root, train=False, transform=tf)
dl = torch.utils.data.DataLoader(tr, a.bs, shuffle=True, num_workers=4, drop_last=True)
dlt = torch.utils.data.DataLoader(te, 1000, num_workers=4)
m = SpikingVAE(T=a.T).to(dev)
opt = torch.optim.Adam(m.parameters(), a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
hist = []

t_ = torch.arange(1, a.T + 1, dtype=torch.float32, device=dev)
eT = torch.zeros(a.T, device=dev); eT[-1] = 1
W = {"final": eT, "uniform": torch.ones(a.T, device=dev), "linear": t_,
     "mix": 0.5 * eT + 0.5 * torch.ones(a.T, device=dev) / a.T}[a.weights]
W = W / W.sum()


def loss_fn(x):
    U = torch.rand(x.shape[0], a.T, m.latent, device=dev)
    o = m(x, U)
    xh_all = readouts(o["I"])                                   # (B,T,C,H,W)
    if a.weights == "final":                                    # bit-identical to original
        rec = F.mse_loss(xh_all[:, -1], x, reduction="sum") / x.shape[0]
        recT = rec
    else:
        sse_t = ((xh_all - x[:, None]) ** 2).flatten(2).sum(2).mean(0)   # (T,)
        rec = (W * sse_t).sum()
        recT = sse_t[-1]
    kl = bern_kl(o["q"], o["p"]).sum(2).mean(1).mean()
    return rec, kl, recT


for ep in range(a.epochs):
    m.train(); t0 = time.time(); s_rec = s_kl = s_rT = n = 0
    kl_w = a.beta * min(1.0, (ep + 1) / 10)  # 10-epoch KL warm-up
    for i, (x, _) in enumerate(dl):
        if a.max_batches and i >= a.max_batches:
            break
        x = x.to(dev, non_blocking=True)
        rec, kl, recT = loss_fn(x)
        opt.zero_grad(set_to_none=True); (rec + kl_w * kl).backward(); opt.step()
        s_rec += rec.item(); s_kl += kl.item(); s_rT += recT.item(); n += 1
    sched.step()
    m.eval(); vr = vk = vT = vn = 0
    with torch.no_grad():
        for x, _ in dlt:
            x = x.to(dev); rec, kl, recT = loss_fn(x); vr += rec.item(); vk += kl.item(); vT += recT.item(); vn += 1
    h = dict(epoch=ep + 1, train_rec=s_rec / n, train_kl=s_kl / n, train_recT=s_rT / n, test_rec=vr / vn,
             test_kl=vk / vn, test_recT=vT / vn, test_pixel_mse_T=vT / vn / 1024, sec=time.time() - t0)
    hist.append(h); print(json.dumps(h), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"state": m.state_dict(), "args": vars(a), "hist": hist}, a.out)
