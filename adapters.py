"""Model / dataset adapters for analyze_model.py (PROTOCOL.md §7).

An adapter exposes:
  T, latent                     : number of time steps, latent width
  noise(seeds) -> U             : per-sample noise for a whole trajectory, built from one CPU torch.Generator
                                  per sample (seed = b + 10000*k + i); step t only uses the slice for step t.
  run(x, U, n_steps=None) -> dict(xh=(B,T,P) truncated outputs x̂_t, q=(B,T,LAT) pre-sampling posterior
                                  probabilities or None, z=(B,T,LAT) latent spikes)
  noise_prefix_ok(seed, t)      : True if the noise for a t-step run equals the first t steps of the T-step noise.
"""
import os
import torch, torchvision, torchvision.transforms as Tr

OLD = os.environ.get("OLD", "/mnt/ssd2/dzy/exp_monotonicity")
TRD = os.environ.get("TRD", "/mnt/ssd2/dzy/exp_tradeoff")


# Image preprocessing is given by the adapter (PROTOCOL §7, note added 2026-12-10): own models pad 28->32,
# the official FSVAE was trained on images resized 28->32. load() sets it; analyze_model.py calls load() first.
_PREPROC = {"mode": "pad"}


CELEBA_ROOT = "/mnt/ssd2/dzy/exp_paper/fsvae_runs/data"   # downloaded 2026-12-11 (user-approved), md5-checked


class _CelebAImages(torch.utils.data.Dataset):
    """CelebA split as (image, 0); .targets = zeros (analyze_model stores a label column; CelebA has no class label)."""
    def __init__(self, train):
        tf = Tr.Compose([Tr.CenterCrop(148), Tr.Resize((64, 64)), Tr.ToTensor()])   # official load_celebA minus RandomHorizontalFlip
        self.ds = torchvision.datasets.CelebA(CELEBA_ROOT, split="train" if train else "test", target_type="identity",
                                              transform=tf, download=False)
        self.targets = [0] * len(self.ds)
    def __len__(self): return len(self.ds)
    def __getitem__(self, i): return self.ds[i][0], 0


def get_dataset(name, train):
    if name == "celeba":                                        # stage 3 (official FSVAE_large, 64x64); no random flip for analysis
        return _CelebAImages(train)
    if _PREPROC["mode"] == "pad":
        tf = Tr.Compose([Tr.Pad(2), Tr.ToTensor()])             # 28x28 -> 32x32, pixels in [0,1]
    else:                                                       # official FSVAE: Resize((32,32)) (PIL bilinear), pixels in [0,1]
        tf = Tr.Compose([Tr.Resize((32, 32)), Tr.ToTensor()])
    if name == "mnist":
        return torchvision.datasets.MNIST(f"{OLD}/data", train=train, transform=tf)
    if name == "fmnist":
        return torchvision.datasets.FashionMNIST(f"{TRD}/data", train=train, transform=tf)
    raise ValueError(f"unknown dataset {name} (add it here; downloads need approval)")


class OwnSVAE:
    """Self-built FSVAE-like Spiking VAE (~/exp_monotonicity/model.py, read-only)."""
    kind = "own"

    def __init__(self, ckpt, dev="cuda"):
        from model import SpikingVAE, readouts
        self._readouts = readouts
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        self.T = ck["args"]["T"]; self.dev = dev
        self.m = SpikingVAE(T=self.T).to(dev); self.m.load_state_dict(ck["state"]); self.m.eval()
        self.latent = self.m.latent; self.train_args = ck.get("args", {})

    def noise(self, seeds, T=None):
        T = T or self.T
        return torch.stack([torch.rand(T, self.latent, generator=torch.Generator().manual_seed(int(s))) for s in seeds]).to(self.dev)

    def noise_prefix_ok(self, seed, t):
        return bool(torch.equal(self.noise([seed])[:, :t], self.noise([seed], T=t)))

    @torch.no_grad()
    def run(self, x, U, n_steps=None):
        o = self.m(x, U[:, :n_steps] if n_steps else U, n_steps=n_steps)
        return dict(xh=self._readouts(o["I"]).flatten(2), q=o["q"], z=o["z"])


class OfficialFSVAE:
    """Official FSVAE (Kamata et al., AAAI 2022), third_party/FullySpikingVAE @ ffadb3d, MIT license; code not modified.

    x̂_t (results/stage2/PLAN.md §3.1): official readout applied at step t,
        x̂_t = tanh( sum_{s<=t} 0.8^(t-s) * o_s ),  o = final_layer output (N,C,H,W,T);  x̂_T == official output.
    Returned on the PROTOCOL pixel scale [0,1] as (x̂_t + 1)/2.  Input: x in [0,1] -> 2x-1 (official SetRange).
    Noise (PLAN §3.2): the posterior picks one of k candidate spikes per latent channel and step. The official code draws
    the index with the global torch.randint; here the posterior loop is re-implemented with the same math but takes
    the indices U (B,T,C) in 0..k-1 from one CPU torch.Generator per sample (row t = step t -> prefix-consistent).
    check_official_equiv() verifies bit-equality with the official forward when fed the official randint draws.
    """
    kind = "fsvae"
    REPO = "/mnt/ssd2/dzy/exp_paper/third_party/FullySpikingVAE"

    def __init__(self, ckpt, dev="cuda"):
        import sys, json, yaml
        if self.REPO not in sys.path: sys.path.append(self.REPO)
        run_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(ckpt))))   # <run>/checkpoint/<name>/x.pth
        meta = json.load(open(os.path.join(run_dir, "run_meta.json")))
        cfg_path = meta["argv_main"][meta["argv_main"].index("-config") + 1]
        cfg_path = cfg_path if os.path.isabs(cfg_path) else os.path.join(self.REPO, cfg_path)
        cfg = yaml.safe_load(open(cfg_path))["Network"]
        import global_v as glv
        glv.init(dict(cfg), [0])
        import fsvae_models.fsvae as fsvae
        self.m = (fsvae.FSVAELarge() if cfg["model"] == "FSVAE_large" else fsvae.FSVAE()).to(dev)
        try: sd = torch.load(ckpt, map_location=dev, weights_only=True)
        except TypeError: sd = torch.load(ckpt, map_location=dev)          # torch 1.7 (official env) has no weights_only
        self.m.load_state_dict(sd); self.m.eval()
        self.T = cfg["n_steps"]; self.latent = cfg["latent_dim"]; self.k = cfg["k"]; self.dev = dev
        self.train_args = dict(meta, config=cfg, config_path=cfg_path)
        _PREPROC["mode"] = "resize"

    def noise(self, seeds, T=None):
        T = T or self.T
        return torch.stack([torch.randint(0, self.k, (T, self.latent), generator=torch.Generator().manual_seed(int(s)))
                            for s in seeds]).to(self.dev)

    def noise_prefix_ok(self, seed, t):
        return bool(torch.equal(self.noise([seed])[:, :t], self.noise([seed], T=t)))

    def _forward(self, x01, U, Tr):
        m = self.m; post = m.posterior; k = self.k
        xin = (2 * x01 - 1).unsqueeze(-1).repeat(1, 1, 1, 1, Tr)                       # (B,C,H,W,Tr)
        h = torch.flatten(m.encoder(xin), start_dim=1, end_dim=3)
        lat = m.before_latent_layer(h)                                                 # (B,LAT,Tr)
        B, C = lat.shape[:2]
        off = torch.arange(0, B * C * k, k, device=lat.device)
        pick = lambda q_t, t: q_t.reshape(B * C * k)[U[:, t, :].reshape(B * C) + off].view(B, C, 1)
        zm = post.initial_input.repeat(B, 1, 1)                                        # z_0 = 0
        for t in range(Tr - 1):                                                        # same loop as official forward
            q_t = post.layers(torch.cat([lat[..., :t + 1], zm], dim=1))[..., -1]
            zm = torch.cat([zm, pick(q_t, t)], dim=-1)
        q = post.layers(torch.cat([lat, zm], dim=1))                                   # (B,LAT*k,Tr)
        z = torch.cat([pick(q[..., t], t) for t in range(Tr)], dim=-1)                 # (B,LAT,Tr)
        r = m.decoder_input(z).view(B, m.hidden_dims[-1], 2, 2, Tr)
        o = m.final_layer(m.decoder(r))                                                # (B,C,H,W,Tr)
        coef = m.membrane_output_layer.coef                                            # (1,1,1,1,T) = 0.8^(T-1-s), the model's own buffer
        xs = [torch.tanh(torch.sum(o[..., :t] * coef[..., self.T - t:], dim=-1))       # last t entries = 0.8^(t-1-s): readout at step t
              for t in range(1, Tr + 1)]
        return torch.stack(xs, 1), q.view(B, C, k, Tr), z

    @torch.no_grad()
    def run(self, x, U, n_steps=None):
        Tr = n_steps or self.T
        xh, q, z = self._forward(x, U[:, :Tr], Tr)
        return dict(xh=((xh + 1) / 2).flatten(2), q=q.mean(2).transpose(1, 2), z=z.transpose(1, 2))

    @torch.no_grad()
    def check_official_equiv(self, x01, seed=0):
        """Run the official forward with torch.randint recorded, feed the draws as U, compare bit-wise."""
        import random as _r
        rec = []; orig = torch.randint
        def rr(*a, **kw):
            v = orig(*a, **kw); rec.append(v.clone()); return v
        torch.manual_seed(seed); _r.seed(seed); torch.randint = rr
        try:
            xr, qz, pz, sz = self.m((2 * x01 - 1).unsqueeze(-1).repeat(1, 1, 1, 1, self.T), scheduled=False)
        finally:
            torch.randint = orig
        B = x01.shape[0]
        U = torch.stack([r.view(B, self.latent) for r in rec], 1).to(self.dev)        # (B,T,LAT)
        xh, q, z = self._forward(x01, U, self.T)
        return dict(n_draws=len(rec), xT_maxdiff=float((xh[:, -1] - xr).abs().max()), q_equal=bool(torch.equal(q, qz)),
                    z_equal=bool(torch.equal(z, sz)))


def load(kind, ckpt, dev="cuda"):
    if kind == "own":
        _PREPROC["mode"] = "pad"
        return OwnSVAE(ckpt, dev)
    if kind == "fsvae":
        return OfficialFSVAE(ckpt, dev)
    raise ValueError(f"unknown model kind {kind}")
