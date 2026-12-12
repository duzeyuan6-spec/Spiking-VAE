# Spiking VAE 自适应停止：分析实验

研究问题：随机脉冲生成模型（Spiking VAE / FSVAE）中，逐样本自适应停止（用 CRC / LTT 校准风险）实际能节省多少时间步。

## 命题
- **P1**：CRC 风险控制成立
- **P2**：提前停止风险的方差来源（采样种子还是图像）取决于模型
- **P3**：逐样本 oracle 上限有限，实用分数只拿到一小部分
- **P4**：计算量相同时时间步优于并行轨迹

## 目录
| 路径 | 内容 |
|---|---|
| `PROTOCOL.md` | 固定的评估协议（§8–§10 为后加的预登记分析） |
| `results/stage0/` … `results/stage3/` | 各步报告（REPORT.md 等）和逐模型结果表（csv/json） |
| `results/APPENDIX_deviations.md` | 附录 A：与预登记的偏差汇总 |
| `figures/` | 图 1–10、作图脚本、作图数据 |
| `*.py`, `*.sh` | 评估、校准、汇总脚本（入口 `analyze_model.py`、`adapters.py`） |
| `fsvae_runs/` | 官方 FSVAE 运行的元数据和事后指标（json） |

## 不在仓库里的内容
checkpoint、评估缓存（npz/npy）、日志、数据集（MNIST / FMNIST / CelebA）、Python 环境，以及官方 FSVAE 代码（kamata1729/FullySpikingVAE @ ffadb3d，MIT）。重新运行的命令、种子和环境版本写在各步 REPORT.md 的"复现"一节。
