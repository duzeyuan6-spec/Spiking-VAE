# 第 2 步：环境、适配层检查与速度测试（2026-12-10）

## 1. 克隆与环境

**官方仓库**
- 位置：`third_party/FullySpikingVAE`，commit `ffadb3d4bf4fe02927acb241ac11e6ad693c22dc`。
- 官方代码未做任何修改。

**环境**
- 名称：`envs/fsvae_official`，用 uv 建立。
- 版本：Python 3.8.20，torch 1.7.1+cu110，torchvision 0.8.2+cu110。
- 完整的包列表：`fsvae_runs/env_freeze_fsvae_official.txt`。

**相对计划的偏差**（都只影响这个新环境）：

| # | 问题 | 处理 |
|---|---|---|
| 1 | pycuda 用 cuda-11.6 编译失败（C++ 构建错误） | 按事先同意的备选方案，用 `fsvae_runs/stubs/pycuda` 的空模块替代。官方代码只用它初始化 CUDA 和打印设备信息。 |
| 2 | numpy 1.24 与 torch 1.7.1 的 tensorboard 直方图不兼容 | 固定 numpy==1.23.5 |
| 3 | pillow 10 删除了 `Image.ANTIALIAS`，tensorboard 写图时报错 | 固定 pillow==9.5.0 |

**数据**
- torchvision 0.8.2 读 `processed/*.pt` 格式。我用它自带的读取函数，从旧阶段的只读 raw 文件生成了这两个文件（`fsvae_runs/prepare_data.py`），放在 `fsvae_runs/data/`。
- 没有下载任何数据，也没有改动旧目录。

**自动下载的文件**
- 下载内容：
  - `~/.cache/torch/hub/checkpoints/inception_v3_google-1a9a5a14.pth`（IS 用）；
  - `/tmp/inception-2015-12-05.pt`（95.6 MB，clean-fid 用）。
- clean-fid 的下载位置在源码里写死为 /tmp，这是唯一写到 home 目录以外的文件。

**包装脚本 `run_official_fsvae.py`**
- 官方代码本身没有设置任何随机种子。包装脚本统一设置 `random`、`numpy`、`torch` 和 `torch.cuda` 的种子。
- 可选只在最后一个 epoch 计算 IS、FID 和 AE-FD。
- 用 runpy 执行官方的 `main_fsvae.py`。

## 2. 适配层检查（`check_fsvae_adapter.py`）

**被测模型和数据**
- 模型：MNIST 训练 1 个 epoch 的官方 checkpoint，只用于检查。
- 数据：测试集前 250 张图。

| 检查 | torch 2.5.1（分析环境） | torch 1.7.1（官方环境） |
|---|---|---|
| 与官方 forward 等价（录下官方的 randint 当作 U） | q、z **逐位相同**；x̂_T 最大差 5.7e-7 | q、z 逐位相同；x̂_T 最大差 5.6e-7 |
| 截断等价（真正只跑 t 步 vs 在第 t 步读出） | 4.2e-7 ✓ | 默认设置下为 **0.99 ✗**；关闭 TF32 后为 3.0e-7 ✓ |
| 前缀随机数一致 | ✓ | ✓ |

**说明**
1. x̂_T 不能做到逐位相同，原因是官方代码自己用同一个种子跑两次，x̂_T 就有 6.3e-7 的差异，来自 GPU 卷积和矩阵乘法的浮点不确定性。读出部分直接用模型自己的 `coef` 缓冲区，在同样的 o 上和官方逐位相同。所以等价性的判据改为：q、z 逐位相同，x̂ 的差异不超过官方自身重复运行的差异（约 1e-6）。
2. **TF32 问题：** torch 1.7.1 在 Ampere 卡（A6000）上默认用 TF32 做矩阵乘法，输出会随 batch 大小变化，脉冲网络因此会翻转，截断检查失败。torch 2.5.1 默认关闭了矩阵乘法的 TF32，可以通过检查。
   - **决定：** 和其他所有模型一样，`analyze_model.py` 在 torch 2.5.1 里运行（默认设置）。
   - 官方训练保持官方原样，即 torch 1.7.1 的默认设置，矩阵乘法用 TF32。这会写进最终报告。
3. **跨环境一致性：** 两个环境生成的 U 完全相同。都用 FP32 时，同一个 checkpoint、同一组 U 下，x̂ 的平均差为 6.2e-6，低于计划里定的阈值 1e-4。最大差为 0.68，来自少数脉冲翻转。

## 3. 速度测试

**设置**
- 卡：1 号卡，测试时空闲。
- 任务：MNIST，2 个 epoch，每个 epoch 都计算 IS、AE-FD 和 FID。
- 时间：12:23–12:33。

| 阶段 | epoch 0 | epoch 1 |
|---|---|---|
| 训练（240 个迭代） | 3.1 分钟（同时间在跑适配层检查，有 CPU 争用） | 2.1 分钟 |
| 测试集 | 10 秒 | 约 10 秒 |
| IS + AE-FD + FID | 2.8 分钟（含首次下载权重） | 1.2 分钟 |

- 显存约 11 GB/模型，GPU 利用率约 55%：Python 的时间循环是瓶颈。
- 损失：test recons（[−1,1] 尺度）在 epoch 0 为 0.158，epoch 1 为 0.129。论文最终值是 0.031，2 个 epoch 不足以说明问题。

**全程估计（150 个 epoch）**

| 运行 | 每个 epoch | 单个模型总时长 |
|---|---|---|
| MNIST s0 复现，每个 epoch 都算指标 | 2.1–3.1 分钟 + 1.2 分钟 | 约 8.5–11 小时 |
| 其余 5 个，只在最后算指标 | 2.1–3.1 分钟 | 约 5.5–8 小时 |
