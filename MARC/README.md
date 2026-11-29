# MARC-TTA (Seed 1, C/D)

这是已完成 Seed 1 正式单流运行的 MARC 版本包，当前整理为待上传目录，尚未推送到远端仓库。

## 本版本方法

- 启用 A/B GT 训练的 Memory Pro：108 维运行时特征、五折 HGB、KEEP/SWAP 动作决策。
- 沿用 MARC 原有 Source Anchor 融合：`w = sigmoid(4 × anatomy_score)`，`p = w × candidate + (1 − w) × source`。
- 不启用独立的 LVC / Source Anchor Pro（18 维 Commit/Rollback HGB）。
- 源模型为 Source V2 Seed 1；Memory 容量 40、TopK 5、CCD seed 202、batch size 1。
- 只运行 C/D 混合流：800 张图像各访问两次，共 1600 步；G 完全不参与推理。
- 在线预测不读取 C/D GT；独立评分器在推理完成并校验回执后读取 GT。

### 如何核对 CAM 的训练来源

`manifests/AB_source_hgb_folds.csv` 列出 208 张参与 CAM 离线学习的源域图像（A 域 81 张、B 域 127 张）及五折归属。训练回执记录了原始训练行和冻结模型的 SHA-256，推理回执记录了实跑加载的模型 SHA-256。原始逐动作训练行未随包发布。

预测入口调用 `src/frozen_cam.py` 生成候选动作并用冻结模型评分。`manifests/CD_case_fold_map.csv` 将测试病例映射到预先确定的模型编号，同一病例的两次访问使用同一模型。训练配置中的旧脚本名记录了该路由规则的来源。训练回执里的配置和特征文件哈希对应原始训练记录，本发布包内文件的哈希见 `SHA256SUMS`。

## 本次实跑指标

| 范围 | OD Dice | OC Dice | Macro Dice | Macro IoU | ASSD |
|---|---:|---:|---:|---:|---:|
| C（800 次访问） | 83.22% | 83.53% | **83.38%** | 72.51% | 4.570 |
| D（800 次访问） | 83.00% | 82.91% | **82.96%** | 71.89% | 4.320 |
| C/D 两域等权平均 | 83.11% | 83.22% | **83.17%** | 72.20% | 4.445 |
| 首次访问（800 张） | 82.87% | 82.70% | **82.78%** | 71.66% | 4.486 |
| 第二次访问（800 张） | 83.36% | 83.75% | **83.56%** | 72.74% | 4.403 |

这是单 Seed 结果，不代表三 Seed 均值，也不包含 SicTTA/ARC-TTA 对照。历史 87.19% 属于旧版结果，不与本次结果混算。

本次精确评分、逐病例 CSV、预测和回执位于 `results/runs/seed1_cd_only_1600_20261107/`。可读摘要为 `results/seed1_memory_only_metrics.json`。日志为 `results/run_logs/seed1_cd_only_1600_20261107.log`。

## 数据与顺序说明

C/D 清单保留旧 CDG 清单中的 C/D 相对顺序；原顺序使用过源模型质量分数进行难度平衡，因此该测试顺序不能称为完全标签盲。G 域未进入本次清单或推理。包中不含原始图像或 C/D GT；C/D GT 仅由独立 scorer 在推理完成后读取。

## 目录内容

- `scripts/run_memory_only_cd.py`：固定 Seed 1 的正式推理入口。
- `scripts/score_memory_only_cd.py`：独立评分入口。
- `src/`、`third_party/`：运行代码和依赖快照；共享依赖来源见 `src/runtime_support/DEPENDENCY_SOURCES.json`。
- `checkpoints/seed1/source.pt`：冻结 Source V2 Seed 1 权重。
- `artifacts/ab_only_rebuild/frozen_pro/seed1/mar/`：A/B-only Memory Pro 五折 HGB 和训练回执。
- `manifests/`：A/B 训练清单、五折映射、C/D 流清单和 fold 路由。
- `audit/`：训练来源、隔离检查和包审计记录。
- `results/`：实跑预测、回执、逐病例评分和汇总指标。

## 复现

准备 Fundus-doFE 数据（目录含 `Domain1` 至 `Domain4`）。推理需要 A/B 源域图像以计算源 RGB 统计、C/D 目标图像；评分阶段还需要 C/D GT。数据不随包分发。安装环境后，在 tmux 会话中从包目录运行（下例假设仓库位于 `$HOME/COTTA-MS`）：

```bash
conda env create -f environment.yml
conda activate marc-seed1-cd
export MARC_DATA_ROOT=/path/to/Fundus-doFE
export MARC_GPU=0
cd "$HOME/COTTA-MS/marctta_release/packages/MARC"
tmux new -s marc-seed1
# 在 tmux 窗口内执行：
bash scripts/run_seed1_cd.sh
```

启动脚本会为每次运行生成独立标签、拒绝覆盖已有结果，并在推理完成后自动评分。运行包含完整 1600 步流；C/D GT 只由推理后的独立评分器读取。A100 可使用 CUDA 12.1 对应环境；仍需在目标服务器上确认驱动、数据哈希和实际运行情况。本包尚未在另一台 A100 上做过远程端到端验证。记录本次实跑的日志、回执中保留了原服务器路径作溯源；启动脚本不依赖这些历史路径。

清单中的 C/D 顺序是冻结历史协议顺序，不能用于声称完全标签盲的测试。

## 上传前仍需人工确认

检查模型权重、第三方代码和数据集相关许可，以及仓库目标与贡献者信息。该目录和配套压缩包已整理，但尚未上传或推送。
