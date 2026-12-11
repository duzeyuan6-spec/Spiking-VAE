# 第 3 步计划：更复杂的数据集（CelebA 优先，CIFAR-10 备选）——本步只做测速，不训练（2026-12-11）

## 0. 要你确认的事
1. **下载数据集**（必须先得到你的同意）：首选 CelebA；如果改用 CIFAR-10，就下载 CIFAR-10。具体见第 2 节。
2. 下载以后先做哪个方案（第 4 节）。我的建议是**方案 A**：用官方已经训练好的 CelebA 模型做评估，不训练，约 1 小时。

## 1. 测速结果（已完成，没有下载任何数据）
- 脚本：`speedtest_stage3.py`。用官方代码（未修改，@ ffadb3d）的训练步，输入是随机张量。配置与官方 yaml 一致：batch 250、T = 16、AdamW、MMD 损失、scheduled sampling。
- 环境：envs/fsvae_official（torch 1.7.1），GPU 1（RTX A6000 48 GB），测前用 nvidia-smi 确认空闲。每个配置先热身 5 次、再计时 30 次，共约 4 分钟。
- 结果在 `results/stage3/speedtest_{CelebA,CIFAR10}.json`，日志在 `logs/speedtest_stage3_*.log`。
- **没有包括数据读取**：CelebA 的 JPEG 解码 + CenterCrop + Resize 由 8 个 worker 并行完成。按需要每秒约 100 张图估计，通常不会成为瓶颈，但没有实测。

| 配置 | 模型 | 输入 | 参数量 | 每次迭代（单独占一张卡） | 显存峰值 |
|---|---|---|---|---|---|
| CelebA（官方 yaml） | FSVAE_large | 3×64×64 | 6.68 M | **2.44 s** | **35.7 GB** |
| CIFAR-10（官方 yaml） | FSVAE | 3×32×32 | 4.05 M | **0.76 s** | **9.5 GB** |
| （参考）MNIST，第 2 步测速 | FSVAE | 1×32×32 | — | 约 0.5–0.8 s | 约 11 GB（两个模型同卡时的总量） |

**官方预训练的 CelebA 模型**：仓库自带 `demo_checkpoint/fsvae_celeba_demo.pth`（26.9 MB，MIT 许可，2021 年 12 月加入仓库）。
- 已经确认它能完整载入 FSVAELarge，所有参数名都匹配。
- 评估时一次前向（batch 250）用 0.49 s。
- 论文和 README 都没有说明它用的是哪个训练种子，也没有说明它是不是 Table 1 所用的那个模型。

## 2. 数据集（下载前需要你同意）

| | CelebA | CIFAR-10 |
|---|---|---|
| 来源 | torchvision `CelebA(download=True)`，从 Google Drive 下载（官方主页 mmlab.ie.cuhk.edu.hk/projects/CelebA.html 链接的同一组文件） | torchvision `CIFAR10(download=True)`，从 https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz 下载 |
| 文件 | img_align_celeba.zip（约 1.44 GB，md5 00d2c5bc…），加上 5 个标注/划分文本文件（共约 50 MB） | cifar-10-python.tar.gz（约 170 MB） |
| 解压后 | 约 1.7 GB，202,599 张 JPEG | 约 180 MB |
| 划分 | train 162,770 / valid 19,867 / test 19,962 | train 50,000 / test 10,000 |
| 放置位置 | `~/exp_paper/fsvae_runs/data/celeba/`（只放在这个目录，不动其他地方） | `~/exp_paper/fsvae_runs/data/cifar-10-batches-py/` |
| 许可 | 仅限非商业研究用途（CelebA 协议） | 无特别限制 |
| 风险 | Google Drive 经常因为配额限制下载失败。如果失败，我会停下来问你，不会自己去找第三方镜像 | 基本没有 |

- 磁盘：/mnt/ssd2 还剩 1.6 TB，空间足够。
- FID 和 AE-FD 需要的参照统计量（celeba_valid、cifar10_test 等）以及 AE-FD 的特征权重已经在官方仓库里，不需要另外下载。

## 3. 论文参照值（arXiv 2110.00375v3，Table 1，FSVAE）
MNIST 那一行与第 2 步使用的数值逐项一致，说明这次提取是对的。

| 数据集 | 重建 | IS | FID | AE-FD |
|---|---|---|---|---|
| CelebA（64×64） | 0.051 | 3.697 | 101.6 | 112.9 |
| CIFAR-10（32×32） | 0.066 | 2.945 | 175.5 | 133.9 |

论文没有说明训练时长和所用 GPU（我能读到的部分里没有）。

## 4. 方案与时间（都还没开始，每一项单独请你确认）

| 方案 | 内容 | 单个模型 | 总 GPU 时间 | 墙钟时间 | 能回答什么 |
|---|---|---|---|---|---|
| **A（建议先做）** | 不训练，直接用官方预训练的 CelebA 模型：① 按 Table 1 的口径算重建/IS/FID/AE-FD（复现检查）；② 用 analyze_model.py 做完整的 P1–P4 分析，再做 §8 的 LTT 和 §10 的固定步数对照 | 指标约 10 分钟；分析估计 25–40 分钟（前向计算量约为 MNIST 官方模型的 3–5 倍） | **约 1 GPU 小时** | 约 1 小时（1 张卡） | CelebA 上 1 个模型（1 个训练种子）的 P1、P3、P4、P2（只有采样种子），不能看训练种子之间的变化 |
| B | 用官方配置在 CelebA 上训练 3 个种子，150 轮 | 652 次迭代/轮 × 2.44 s ≈ 26.5 分钟/轮 → **约 66 小时**，再加每轮约 1 分钟的测试和最后一轮的指标 | **约 200 GPU 小时** | 3 张卡并行**约 2.8–3 天**。显存 35.7 GB，一张卡只能放一个模型 | 和第 2 步一样完整：多个训练种子，P2 的结论可以推广 |
| C（备选） | 用官方配置在 CIFAR-10 上训练 3 个种子 | 200 次迭代/轮 × 0.76 s ≈ 2.5 分钟/轮 → **约 6.5 小时** | **约 20 GPU 小时** | 3 张卡各一个约 7 小时；两个模型共用一张卡会慢 2–3 倍（第 2 步实测），所以不建议共用 | 同 B，但数据集是 CIFAR-10 |

- 方案 B 和 C 的分析：每个模型约 15–40 分钟，LTT 和 §10 只用 CPU，各要几分钟。
- 目前可用的卡：1、2、3 号经常空闲；0、4、5、6、7 号在被别人使用。方案 B 要连续占 3 张卡大约 3 天。

## 5. 方案 A 需要写的适配（下载并获得同意以后才做）
- `adapters.get_dataset` 增加 `celeba`：CenterCrop(148) → Resize(64) → [0,1]。**去掉**官方 test loader 里的 RandomHorizontalFlip：官方测试也做随机翻转，但分析时需要每次输入相同的图像。这一点写进 PROTOCOL §7 的备注。
- 用官方 test split 的前 10000 张作为 eval 集；train/aux 按 PROTOCOL §1 的下标从 train split 取。
- `OfficialFSVAE` 适配层要支持 FSVAE_large（3 通道、64×64），并且重新做 §7 的三项检查：与官方前向逐位等价、截断等价、噪声前缀一致。
- 复现判定沿用第 2 步的标准（重建 ±10%、IS ±5%、FID ±15%、AE-FD ±20%），在跑之前写进 PLAN。

## 6. 复现方式
```bash
cd ~/exp_paper
for c in CelebA CIFAR10; do CUDA_VISIBLE_DEVICES=1 PYTHONPATH= envs/fsvae_official/bin/python speedtest_stage3.py --cfg $c --iters 30; done
```

## 7. 方案 A 的预登记（2026-12-11，用户已同意方案 A；登记时图像还没下载，没有看过任何 CelebA 结果）
**模型：** 官方预训练的 `demo_checkpoint/fsvae_celeba_demo.pth`，配置用 NetworkConfigs/CelebA.yaml（FSVAE_large，T=16，latent 128，k=20）。只读复用：运行目录 `fsvae_runs/fsvae_celeba_demo/` 下用软链接指向它。

**复现判定**（沿用第 2 步的规则，以论文 Table 1 CelebA 一行为参照）：

| 指标 | 论文 | 判定范围 |
|---|---|---|
| 测试重建（[-1,1] 尺度，官方 test() 的口径） | 0.051 | ±10% → 0.0459–0.0561 |
| IS | 3.697 | ±5% → 3.512–3.882 |
| FID（clean-fid，celeba_valid 参照统计） | 101.6 | ±15% → 86.4–116.8 |
| AE-FD | 112.9 | ±20% → 90.3–135.5 |

- **成功**：重建和 IS 都在范围内，并且 FID、AE-FD 中至少一个在范围内。
- **部分成功**：只有重建在范围内。
- **失败**：重建不在范围内。失败时停下来报告，不继续做分析。

说明：这个模型是作者自己训练的，所以这里检查的是"我们的数据、预处理和评估流程"，而不是训练能否复现。

**计算口径：**
- 重建：用官方 `load_celebA` 的 test loader（含官方的 RandomHorizontalFlip，种子 12345）。与官方 test() 相同，在 [-1,1] 尺度上按 batch 平均 MSE，test split 共 19,962 张。
- IS 的主口径：main_fsvae 最后一轮的设置（batch 256 × 10），与第 2 步相同。另外报告 demo.py 的设置（batch 64 × 40）。
- FID 和 AE-FD 各生成 5000 张。种子 12345。用 `eval_official_metrics.py`（只改了 map_location）和新脚本 `eval_official_recon.py`。

**P1–P4 分析：**
- 用 `analyze_model.py --kind fsvae --dataset celeba`，同一份 PROTOCOL。
- eval 集 = test split 前 10000 张；train 集 = train split 的第 2000–12000 张；aux = train split 的第 0–2000 张。
- 预处理：CenterCrop(148) → Resize(64) → [0,1]，**不做**随机翻转（写进 PROTOCOL §7 的备注）。
- §7 的三项检查（与官方逐位等价、截断等价、噪声前缀一致）都要通过才能继续。
- 然后用同样的脚本做 §8 LTT、§10 固定步数对照和 §9 (a)–(c)。§9 的 H2 需要 24 个模型的横截面，所以这里只把这个模型的点画进图里，不重新检验 H2。
- 结论只对这 1 个模型（1 个训练种子，种子未知）成立。
