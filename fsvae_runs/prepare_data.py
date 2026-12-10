"""Build torchvision-0.8.2 'processed' files from the read-only raw MNIST/FashionMNIST of earlier phases (no download)."""
import os, torch
from torchvision.datasets.mnist import read_image_file, read_label_file
SRC = {"MNIST": "/mnt/ssd2/dzy/exp_monotonicity/data/MNIST/raw", "FashionMNIST": "/mnt/ssd2/dzy/exp_tradeoff/data/FashionMNIST/raw"}
for name, raw in SRC.items():
    out = f"/mnt/ssd2/dzy/exp_paper/fsvae_runs/data/{name}/processed"; os.makedirs(out, exist_ok=True)
    for split, pre in (("training", "train"), ("test", "t10k")):
        d = (read_image_file(f"{raw}/{pre}-images-idx3-ubyte"), read_label_file(f"{raw}/{pre}-labels-idx1-ubyte"))
        torch.save(d, f"{out}/{split}.pt"); print(name, split, tuple(d[0].shape), d[0].dtype)
