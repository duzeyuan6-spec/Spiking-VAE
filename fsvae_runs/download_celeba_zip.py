# CelebA img_align_celeba.zip (Google Drive id 0B7EVK8r0v71pZjFTYXZWM3FlRnM, the file torchvision uses), user-approved 2026-12-11.
# torchvision 0.8.2 cannot pass Drive's "virus scan warning" page for large files; this submits that page's own form
# (drive.usercontent.google.com/download, confirm=t) and checks torchvision's md5. Writes only fsvae_runs/data/celeba/.
import requests, hashlib, re, sys, time
D = "/mnt/ssd2/dzy/exp_paper/fsvae_runs/data/celeba"; FID = "0B7EVK8r0v71pZjFTYXZWM3FlRnM"; MD5 = "00d2c5bc6d35e252742224ab0c1e8fcb"
s = requests.Session()
page = s.get("https://drive.google.com/uc", params=dict(id=FID, export="download"), timeout=60).text
uuid = re.search(r'name="uuid" value="([^"]+)"', page); params = dict(id=FID, export="download", confirm="t")
if uuid: params["uuid"] = uuid.group(1)
r = s.get("https://drive.usercontent.google.com/download", params=params, stream=True, timeout=60)
total = int(r.headers.get("content-length", 0)); print("status", r.status_code, "size", total, r.headers.get("content-type"), flush=True)
if "text/html" in r.headers.get("content-type", ""): print(r.text[:2000]); sys.exit(1)
h = hashlib.md5(); n = 0; t = time.time(); last = 0
with open(f"{D}/img_align_celeba.zip.part", "wb") as f:
    for ch in r.iter_content(1 << 20):
        f.write(ch); h.update(ch); n += len(ch)
        if time.time() - last > 10: last = time.time(); print(f"{n / 1e6:.0f}/{total / 1e6:.0f} MB {n / 1e6 / (time.time() - t):.1f} MB/s", flush=True)
print("md5", h.hexdigest(), "expected", MD5, flush=True)
if h.hexdigest() != MD5: sys.exit(2)
import os; os.replace(f"{D}/img_align_celeba.zip.part", f"{D}/img_align_celeba.zip"); print("ok", n, flush=True)
