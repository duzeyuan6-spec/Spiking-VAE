# Download CelebA (user-approved 2026-12-11) via torchvision 0.8.2 (official env; requests-based Google Drive download, md5-checked).
# Target: fsvae_runs/data/celeba/ only.
import torchvision, time
t = time.time()
ds = torchvision.datasets.CelebA(root="/mnt/ssd2/dzy/exp_paper/fsvae_runs/data", split="all", download=True)
print("ok", len(ds), "images", round(time.time() - t), "s", flush=True)
