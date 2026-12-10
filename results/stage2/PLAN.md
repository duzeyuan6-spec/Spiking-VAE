# 第 2 步计划：官方 FSVAE（Kamata, Mukuta, Harada, AAAI 2022）

日期：2026-12-10　|　状态：**待确认，尚未克隆或安装任何东西**

## 1. 代码来源

**仓库**
- 地址：https://github.com/kamata1729/FullySpikingVAE（论文摘要中给出的官方实现）。
- 论文：arXiv:2110.00375v3（AAAI 2022）。

**许可证**
- MIT License，仓库里有 `LICENSE` 文件，版权行为 "Copyright (c) 2021 Hiromichi Kamata"。
- 允许复制、修改和再发布。条件是保留版权声明。
- 我们不改官方代码，只在外面包一层，并在论文里引用。

**固定的 commit**
- commit 号：`ffadb3d4bf4fe02927acb241ac11e6ad693c22dc`。
- 日期：2023-05-03，提交信息为 "Update README.md"，是 master 的最新提交（用 `git ls-remote` 查到，没有克隆）。
- 这个提交只改了 README 的链接，代码和上一个提交 c1f7b84 相同。

**放置位置**
- 克隆到 `~/exp_paper/third_party/FullySpikingVAE`，检出上述 commit。
- 这个目录视为只读，并写进 `.gitignore`。
- 我们的仓库里记录它的 commit 号。

## 2. 环境（需要你同意）

**服务器上没有 conda。** 我检查过 PATH 和家目录，都没有 conda。有 `uv`（/usr/local/bin/uv），也有 CUDA 11.5/11.6/12.8。

- **方案：** 不装 conda，用 uv 建一个独立环境，名字叫 `fsvae_official`，路径为 `~/exp_paper/envs/fsvae_official`。
- **如果你坚持用 conda：** 需要先在家目录装 Miniconda（约 100 MB 下载），这一项也要你另外同意。

**官方 `requirements.txt` 里的版本互相冲突。**
- 文件写的是 `torch==1.7.1` 加 `torchvision==0.9.2`，但 torchvision 0.9.x 只配 torch 1.8.x。
- 两个选择：

| 选项 | Python | torch | torchvision | 说明 |
|---|---|---|---|---|
| **A（推荐）** | 3.8 | 1.7.1+cu110 | 0.8.2+cu110 | 保留官方钉住的 torch 版本。cu110 的 sm_80 二进制可以在 A6000（sm_86）上运行。 |
| B | 3.8 | 1.8.2+cu111（LTS） | 0.9.2+cu111 | 保留官方钉住的 torchvision 版本。 |

**要安装的东西**（全部装在 `~/exp_paper/envs/` 下，不动系统和其他环境）：
- **uv 管理的 Python 3.8：** 由 `uv python install 3.8` 下载，约 30 MB，装在 `~/.local/share/uv/python/`。
- **pip 包：**
  - torch 和 torchvision（按上面的选项）；
  - `pyyaml tqdm matplotlib scipy pandas tensorboard`；
  - `clean-fid==0.1.35`。
- **pycuda：** 官方 `main_fsvae.py` 只用它调一次 `cuda.init()`。
  - 先试 `pip install pycuda`，用 /usr/local/cuda-11.6 的 nvcc 编译。
  - 如果编译失败，就不装。改用一个包装脚本，在 `sys.modules` 里放一个空的 `pycuda.driver`，再用 runpy 执行官方脚本，官方代码一行不改。
- **会自动下载的模型权重**（第一次计算 IS/FID 时）：
  - torchvision 的 `inception_v3` 预训练权重，约 104 MB；
  - clean-fid 的 Inception 特征模型，约 92 MB；
  - 都放在 `~/.cache/`。
- **FID 和 AE-FD 的参考统计：** 用仓库自带的 `metrics/stats_fid/`、`metrics/stats/` 和 `metrics/stat_checkpoints/`。`init_fid_stats.py` 会把前者拷进**本环境**的 cleanfid 包目录。
- **数据：** 不重新下载。在运行目录里建 `./data/MNIST` 和 `./data/FashionMNIST` 两个软链接，分别指向 `$OLD/data/MNIST` 和 `$TRD/data/FashionMNIST`。这两份数据已经是 torchvision 的格式，`download=True` 检查到文件存在就不会下载。
- **磁盘：** 约 5 GB。/mnt/ssd2 还剩 1.6 TB。

**分析环境**
- 和其他所有模型一样，`analyze_model.py` 仍然在现有的 `$PY`（torch 2.5.1）里运行。官方模型代码是纯 PyTorch，用适配层导入。
- 第 3.5 节的检查会确认：同一个 checkpoint 在 1.7.1 和 2.5.1 两个环境下的输出一致。

## 3. 适配层（`adapters.py` 新增 `OfficialFSVAE`）

先说明官方模型和我们自己的模型有哪些结构差异。这些都来自读 ffadb3d 的源码：

| 方面 | 官方 FSVAE | 我们自己的模型 |
|---|---|---|
| 张量布局 | (N,C,H,W,T)，时间在最后一维 | — |
| 卷积 | `tdConv`/`tdConvTranspose` 是核为 (k,k,1) 的 3D 卷积，时间维不做卷积 | — |
| LIF | 用 Python 循环按 t 更新：u_t = 0.25·u_{t−1}·(1−o_{t−1}) + I_t，阈值 0.2，硬复位 | — |
| BatchNorm | `tdBatchNorm` 在 eval 模式下逐元素使用 running stats | — |
| 输入 | 图像 resize 到 32×32 后线性映射到 [−1,1]，每一步重复输入同一张图 | 补边到 32×32 |
| 潜变量采样 | 每个潜通道有 k=20 个候选 LIF 神经元，每一步用 `torch.randint(0,20)` 随机挑一个的脉冲作为 z_t。π_t = 这 20 个脉冲的均值 | 伯努利采样 |
| 输出 | `tanh(Σ_s 0.8^{T−1−s}·o_s)`：最后一层是不发放的膜电位，按指数衰减加权 | sigmoid(累计电流 / t) |

### 3.1 时间流水线 / 截断读出 x̂_t

**问题：** 官方只在 T 读出一次。另外，`decode` 里 `view(..., self.n_steps)`、后验的 `range(self.n_steps−1)` 和 `MembraneOutputLayer.coef` 都写死为 T=16，不能直接只跑 t 步。

**做法：** 跑完整的 T 步，用 hook 取 `final_layer` 的逐步输出 o_s，形状为 (N,C,H,W,T)。然后用递推 m_t = 0.8·m_{t−1} + o_t 得到
x̂_t = tanh(Σ_{s≤t} 0.8^{t−s}·o_s)。

- 这正是官方注释里"阈值为无穷大的 LIF 神经元在时刻 t 的膜电位"，t=T 时和官方输出逐位相同。
- 为了和 PROTOCOL 的像素尺度 [0,1] 一致，统一用 (x̂_t+1)/2 去算 L、R'、D。
- **预先说明的风险：** 这样定义的 x̂_t 在 t 小的时候幅度偏小（偏灰），早期的 L_t 可能比我们的模型差很多。这是官方读出方式本身的性质，不做修正。如果你希望另外做一个归一化读出 tanh(m_t·Σ_{s≤T}0.8^{T−s} / Σ_{s≤t}0.8^{t−s}) 作为敏感性分析，需要现在登记。

**截断等价检查**（§7.2，阈值 ≤1e-5）：
- 用一个"真的只跑 t 步"的版本：把模型、后验和 decoder 里的 n_steps 临时改成 t，coef 改成 0.8^{t−1−s}，输入只给前 t 步，同时给定相同的前 t 步随机索引。
- 把它的输出和完整 T 步在第 t 步读出的 x̂_t 对比，检查所有 t。
- 这个检查能成立，是因为所有层在时间上都是因果的：卷积不跨时间，LIF 只依赖过去，eval 模式的 BN 是逐元素的，后验的自回归网络也只看 ≤t 的输入。适配层会实际验证，不靠推理。

### 3.2 随机数控制

**问题：** 官方用全局 CPU RNG，每个 batch 在每一步调一次 `torch.randint(0, k, (B·C,))`，所以样本之间的随机数互相耦合，换 batch 大小或者样本顺序都会改变结果，不满足 PROTOCOL §1 的"每条轨迹一个种子"。

**做法：**
- 适配层不调用官方后验的 `forward`，而是用同样的数学重写一遍：
  - 先跑自回归循环，得到 z_{<T}；
  - 再对整个序列重算一遍 q_z；
  - 最后按索引选出 z_t。
  这个重写版本接受外部给定的索引 U，形状为 (B,C,T)，取值在 0..19。
- U 的生成规则：第 i 个样本、第 k 条轨迹的种子为 b + 10000·k + i，用一个 CPU `torch.Generator` 一次性生成 `randint(0, 20, (C, T))`，第 t 步只用第 t 列。这样前缀随机数一致（§7.3）自动成立。
- **和官方实现等价的检查：** 设定全局种子，跑官方的 `forward`，同时用 monkeypatch 记录它每次 `randint` 的结果，把这些索引整理成 U 交给重写版本。要求两者的 x̂_T、q_z、z 都逐位相同。如果不同，就停下来汇报。
- `noise_prefix_ok(seed, t)`：检查生成 t 列和生成 T 列时，前 t 列是否相同。

### 3.3 输出给 analyze_model 的量

- `xh` = (x̂_t+1)/2，形状 (B,T,P)；
- `q` = π_t = q_z 对 k 取平均，形状 (B,C,T)，用于 post_kl、post_l1、post_ent；
- `z` = 采样得到的 z_t。

post_kl 和以前一样，按 exp_calibration 的定义只用 q̄_t，不用官方的先验 p_z。

### 3.4 数据（需要你决定）

官方把 28×28 的图 **resize** 到 32×32，我们的 PROTOCOL §1 是**补边**到 32×32。官方模型就是在 resize 后的图上训练的，所以：
- **推荐：** 官方模型评估时用官方的 resize 变换。
- 在 PROTOCOL §7 加一行说明"图像预处理由适配层给出"。我们自己的模型完全不受影响。
- 代价：官方模型和我们模型的 L 不是对同一组目标图计算的。跨模型直接比较 L 时要注明这一点。P1–P4 都是在模型内部比较，不受影响。

### 3.5 跨环境一致性

- 同一个官方 checkpoint，用固定的 batch 和固定的 U，分别在 fsvae_official（torch 1.7.1）和 `$PY`（torch 2.5.1）里跑。
- 报告 x̂_T 的最大差异，以及 z 翻转的比例。
- 脉冲网络可能因为浮点差异让少数脉冲翻转。只要 x̂_T 的平均差异 <1e-4 就接受，并记录下来。否则停下来汇报。

## 4. 复现官方 MNIST 结果

**训练与评估**
- **训练：** 用官方脚本，不改代码：
  `python main_fsvae.py repro_mnist_s0 -config NetworkConfigs/MNIST.yaml -device 0`
  - 配置：150 个 epoch，batch 250，T=16，latent 128，k=20，AdamW（lr 1e-3，wd 1e-3），MMD 损失，scheduled sampling。
- **种子：** 官方的种子设置在 `global_v.py` 里，我还没读到。克隆后会先确认。
  - 如果官方没有固定种子，就用包装脚本设 `torch.manual_seed`、`np.random.seed` 和 `random.seed`，种子为 0/1/2，官方代码不改。
- **评估：** 用官方的 `test()` 和三个指标函数，对最后一个 epoch 和 `best.pth` 各算一次：
  - 重建损失：测试集上的 MSE，图像尺度为 [−1,1]；
  - IS：用 `get_inception_score`，取 batch_times=10；
  - FID：clean-fid 生成 5000 张；
  - AE-FD：生成 5000 张。

**论文报告的数值**（Table 1，单次运行，没有给出 ± 或运行次数）

| 数据集 | 模型 | 重建损失 | IS | FID | AE-FD |
|---|---|---|---|---|---|
| MNIST | FSVAE | 0.031 | 6.209 | 97.06 | 35.54 |
| Fashion-MNIST | FSVAE | 0.031 | 4.551 | 90.12 | 15.75 |

列的顺序我对照了正文核对过：图注说"MNIST/FMNIST 上 FID 优于 ANN，CelebA 上 AE-FD 优于 ANN"。按上面的列顺序，这两条都和数字吻合。

**复现成功的判定标准**（预先固定。论文没有给方差，所以容差按指标本身的抽样波动来定）：

| 指标 | 容差 | MNIST 的接受区间 | 理由 |
|---|---|---|---|
| 重建损失 | ±10% | [0.0279, 0.0341] | 确定性量，只受训练随机性影响 |
| IS | ±5% | [5.90, 6.52] | 约 2560 张样本，分组标准差通常 <2% |
| FID | ±15% | [82.5, 111.6] | 5000 张时 FID 对采样和训练种子敏感 |
| AE-FD | ±20% | [28.4, 42.6] | 低维特征上的 Fréchet 距离，波动更大 |

- **成功：** 重建损失和 IS 都在区间内，并且 FID、AE-FD 中至少有一个在区间内。
- **部分成功：** 只有重建损失在区间内。如实报告，不调参重跑。
- **失败：** 重建损失不在区间内。停下来排查环境和数据，向你汇报后再决定。
- 判定以最后一个 epoch 的 checkpoint 为准，`best.pth`（按测试损失选）只作参考。理由是用测试集挑 checkpoint 有信息泄漏，而论文没有说明用的是哪一个。
- FMNIST 的 3 个种子也会算同样的四个指标，对照论文的数值，但只作为参考，不作为判定标准。

## 5. 训练计划和时间

**训练的模型**

| 用途 | 模型 | 说明 |
|---|---|---|
| 复现 | MNIST s0 | 官方脚本，每个 epoch 都算 IS/FID/AE-FD（官方的默认行为） |
| 多种子 | MNIST s1、s2；FMNIST s0、s1、s2 | 也用官方脚本，但包装脚本让 IS/FID/AE-FD 只在最后一个 epoch 计算，以节省时间。训练过程本身不变。 |

一共 6 个模型。官方配置是 150 个 epoch，第 1 步我们自己的模型是 100 个 epoch，这里保留官方设置。

**时间估计**（目前还没有实测，要靠速度测试确定）
- 官方模型有 k=20 倍的后验通道，后验是自回归循环，LIF 也是 Python 循环，预计每个 epoch 比我们的模型慢 1.5–3 倍，约 1–3 分钟。复现那一次还要加上每个 epoch 的 IS/FID/AE-FD，约 1–2 分钟。
- 每个模型 150 个 epoch：约 3–8 小时（不算指标），复现那一次约 5–12 小时。
- 用空闲的卡（目前 1、2、3、4、7 号空闲），每张卡 1–2 个模型，**墙钟时间约 8–14 小时，总 GPU 时间约 25–55 小时**。
- 评估：6 次 `analyze_model.py`，因为模型更大，预计每次 10–20 分钟，一共不到 1 小时。

**速度测试：** 克隆并装好环境后，先在 1 张空闲卡上跑 MNIST 2 个 epoch，用 `-checkpoint` 不动，计时，约 5–10 分钟。用实测数字更新上面的估计，再向你报告并等你确认，然后才开始正式训练。

## 6. 第 2 步完成后的输出

- **对比表：** P1–P4 并排比较（我们的 baseline、linear、mix，以及官方 FSVAE，各 3 个种子）。
- **补充分析：** 按 PROTOCOL §8 跑 LTT，覆盖第 1 步的 18 个模型和第 2 步的 6 个模型。
- **报告：** `results/stage2/REPORT.md`（中文），末尾给出 P1–P4 的判定，并记录 git commit。

## 7. 需要你确认的事项

1. 克隆官方仓库到 `~/exp_paper/third_party/`，固定 commit ffadb3d。
2. 用 uv 建环境 `fsvae_official`（不用 conda），选 A（torch 1.7.1+cu110，推荐）或 B（torch 1.8.2+cu111），并安装第 2 节列出的包，其中 pycuda 编译失败就用空模块替代。
3. 允许第一次算 IS/FID 时自动下载 Inception 权重（约 200 MB，放在 `~/.cache`）。
4. 官方模型评估时用官方的 resize 预处理（第 3.4 节）。
5. x̂_t 的定义（第 3.1 节），以及是否要加归一化读出作为敏感性分析。
6. 复现的判定标准（第 4 节）。
7. 先做速度测试（约 10 分钟），之后再报告正式训练的时间并等你确认。
