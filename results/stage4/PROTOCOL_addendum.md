# 第 4 步预登记：两个消融（PROTOCOL.md 的附加部分）

登记时间：2026-12-14，**在运行任何消融之前**。PROTOCOL.md 本身不改动。

登记前唯一看过的新数字：有限样本校正项 B'/(n+1) 占 α 的比例。这个比例只用 aux 集算，和消融结果无关；它的取值写在 §4 里，用来写预测。

## 1. 范围和数据
**模型，共 25 个：**
- 第 1 步自建的 18 个：{MNIST, FMNIST} × {final, linear, mix} × 训练种子 {0, 1, 2}；
- 第 2 步官方 FSVAE 6 个：{MNIST, FMNIST} × 种子 {0, 1, 2}；
- 第 3 步官方预训练 CelebA 1 个，训练种子未知，记为 −1。

**数据：** 只读已有缓存，不重新生成任何东西。
- 各模型目录下的 `cache_eval.npz`（10000 张图，轨迹 k=0，`Rp8`）、`cache_aux.npz`、`learned_eval.npy`。
- 由此得到逐图像的 D_t 和 D̃_t，定义见 PROTOCOL §2。25 个模型的缓存都在，所以不需要 `results/stage4/perimage/`。

**与 PROTOCOL 相同的设置：**
- B' = aux 集上 D̃ 的最大值；
- α = c · mean_aux(D̃_1)，c ∈ {0.0025, 0.0075, 0.025, 0.05, 0.125, 0.25, 0.5}；
- 200 次 5000/5000 划分，`np.random.default_rng(20261209)` 依次取 `permutation(10000)`，前 5000 个做校准；
- n = 5000，LTT 的 δ = 0.1，τ 网格同 §3，t_min = 1。

## 2. 配置
| 维度 | 取值 |
|---|---|
| 方法 | **CRC**（§3）；**LTT**（§8：Hoeffding–Bentkus p 值 + 固定顺序检验） |
| 分数 | **static**：静态 horizon，即 §10 的随机化固定步数，u ∈ {16.00, 15.99, …, 1.00}；**learned**：§4 的学到的分数，用已有的 `learned_eval.npy` |
| 消融 | A0、A1、A2，见下 |

**A0 完整方法（对照）：** 与已有代码完全相同。
- 损失 ℓ = min(D̃_{T*}, B')。
- CRC：取满足 (n/(n+1))·R̂ + B'/(n+1) ≤ α 的最激进阈值。learned 取最大的 τ，static 取最小的 u。
- LTT：用 HB p 值做固定顺序检验。learned 按 τ 从小到大检验，static 按 u 从 16 往下检验。

**A1 去掉包络：** 损失改为 ℓ₁ = min(D_{T*}, B')，即原始 D 截断。B 就是 B'，因为 max D̃ = max D。其余与 A0 完全相同：CRC 的校正项、LTT 的 p 值、网格和检验顺序都不变。
- static 的损失：(1−f)·min(D_{⌊u⌋}, B') + f·min(D_{⌈u⌉}, B')。

**A2 不做有限样本校正：** 损失与 A0 相同（带包络）。
- CRC：取满足 R̂ ≤ α 的最激进阈值，去掉 n/(n+1) 和 B'/(n+1) 两项。
- LTT：不用 p 值，按同样的固定顺序依次检查 "R̂ ≤ α"，取开头连续满足的最后一个阈值。
- 推论：带包络时，每张图的损失对 τ 单调不减、对 u 单调不增，R̂ 也单调。所以 A2 下 CRC 和 LTT 应该选出**完全相同**的阈值。这一点也作为一项检查。

**不可行：**
- A0 和 A1 中，如果某次划分上连最保守的阈值（τ 网格最小值，或 u = 16）都不满足条件，这个配置就记为不可行（`feasible = False`）。这时退回到走满 T 步：û = T，风险为 0。
- A2 总是可行的，因为最保守阈值的 R̂ = 0。

## 3. 指标（在每次划分的测试半边上计算，再对 200 次划分汇总）
- **评估用的风险：**
  - A0 和 A2 用它们要控制的损失 ℓ = min(D̃_{T*}, B') 在测试半边上的均值。
  - A1 按要求用**原始风险**：D_{T*} 在测试半边上的均值，不截断，不取包络。
- `mean_ratio` 和 `max_ratio`：测试风险 / α 在 200 次划分上的均值和最大值。
- `frac_exceed`：测试风险 > α 的划分所占比例。
- `uhat_mean`：认证 horizon 在 200 次划分上的均值。
  - static 是选出的 u，它的期望步数就是 u。
  - learned 是测试半边上的平均停止步数 E[T*]。
- `horizon_change_pct`：100 · (û_Ak − û_A0) / û_A0，比较的是同一个（模型, 方法, 分数, c）。A0 自己为 0。
- `feasible`：在要求的列之外加这一列，用来区分"不可行、退回 T"和"真的选了 T"。

**输出：** `results/stage4/ablation.csv`，共 25 × 3 × 2 × 2 × 7 = 2100 行。列依次为 model, family, dataset, objective, seed, ablation, method, score, c, alpha, mean_ratio, max_ratio, frac_exceed, uhat_mean, horizon_change_pct, feasible。

## 4. 健全性检查（不通过就停下来报告，不做后续分析）
A0 必须逐行复现已有结果，四舍五入到小数点后 3 位后相同（|差| < 5e-4）。

| 对照项 | 已有结果的来源 |
|---|---|
| learned + CRC：步数和 ratio_trunc_alpha | 各模型的 `crc.csv` |
| learned + LTT：步数、截断风险 / α 和 frac_trunc | `stage2/ltt/ltt_all.csv`、`stage3/ltt/ltt_all.csv` |
| static + CRC / LTT：û 和 frac_trunc | `stage2/ltt_fixed/ltt_fixed_all.csv`、`stage3/ltt_fixed/ltt_fixed_all.csv` |

只要有一行对不上，就停下来。

## 5. 预测（登记时写下，结果不论是否符合都如实报告）
**校正项的大小（只用 aux 集）：** B'/(n+1) 占 α 的比例，25 个模型的中位数（最小–最大）：

| c | 比例 |
|---|---|
| 0.0025 | 0.26（0.11–0.74） |
| 0.0075 | 0.087 |
| 0.025 | 0.026 |
| 0.05 | 0.013 |
| 0.125 | 0.005 |
| 0.25 | 0.003 |
| 0.5 | 0.001（0.001–0.004） |

**A0：**
- CRC 在所有可行配置上 mean_ratio ≤ 1。
- LTT 在所有可行配置上 frac_exceed ≤ 0.1。
- 不可行的配置应该和已有结果一样：CRC 只在 α < B'/(n+1) 时不可行；LTT 的 learned 有 6 个不可行组合（FMNIST linear/mix 的 6 个模型在 c = 0.0025 时，见第 2 步 §8），static 的情况以 ltt_fixed 的结果为准。

**A1 去掉包络：**
- **(a) 风险是否超出 α：**
  - CRC 的有效性要求损失对阈值单调，原始 D 不满足，所以理论保证不再成立。但 D_t 的均值随 t 几乎单调，所以预测超出很少：在可行配置中，mean_ratio > 1 的不超过 5%，最大 mean_ratio ≤ 1.10。
  - LTT 的固定顺序检验不需要单调性，保证对 min(D, B') 仍然成立。预测 frac_exceed ≤ 0.1 基本都成立，最多因为不截断评估、个别配置到 0.15。
- **(b) 包络多花的 horizon：** A1 的 û 比 A0 短。预测 horizon_change_pct 的中位数在 −1% 到 −8% 之间；c 越小，缩短越多；static 和 learned 量级相近。

**A2 不做有限样本校正：**
- CRC 和 LTT 选出的阈值完全相同（见 §2 的推论）。
- **相对 A0 CRC：** horizon 的变化只在小 c 时明显。c = 0.0025 时中位数为 −3% 到 −10%；c ≥ 0.125 时 |变化| < 0.5%。
- **相对 A0 LTT：** horizon 缩短 3% 到 12%。依据是已有结果里 LTT 比 CRC 多 5–8% 的步数。
- **风险：** 测试风险围绕 α 波动，mean_ratio 约为 0.95–1.02，max_ratio 普遍 > 1。frac_exceed 的中位数在 0.3–0.6 之间，明显高于 A0 CRC，也远高于 LTT 允许的 δ = 0.1。

## 6. 汇总方式（写进 REPORT.md）
**分组：** 对每个（消融, 方法, 分数），在 25 个模型 × 7 个 c 上汇总：

| 量 | 报告什么 |
|---|---|
| mean_ratio | 均值和最大值；在可行配置中 > 1 的个数 |
| frac_exceed | 均值和最大值；在可行配置中 > 0.1 的个数 |
| horizon_change_pct | 中位数和范围，并按 c 分开 |

**表述：**
- 每条结论都注明模型数、数据集和划分次数。
- 同一训练方式的 3 个训练种子不独立。
- CelebA 只有 1 个模型。

## 7. 实现
- 新脚本：`exp_stage4/ablate.py`。
- 输出：`results/stage4/`。
- 只用 CPU。已有的代码和结果都不改动。
