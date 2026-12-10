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


def get_dataset(name, train):
    tf = Tr.Compose([Tr.Pad(2), Tr.ToTensor()])                 # 28x28 -> 32x32, pixels in [0,1]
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


def load(kind, ckpt, dev="cuda"):
    if kind == "own":
        return OwnSVAE(ckpt, dev)
    raise ValueError(f"unknown model kind {kind}")
