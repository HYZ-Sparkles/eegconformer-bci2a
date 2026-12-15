# EEG-Conformer on BCI IV-2a: Reproduction & Lightweight Improvements

> **当前分支：`improve/layer-cut-1`**
> 在 `main` 基座上新增变体 `src/eegconformer_repro/variants/layer-cut-1.py`（自注意力层数 `num_layers`: 6 → 1）及全量实验结果 `results/layer-cut-1/`。FLOPs 降幅 **23.68%**，参数降幅 **12.49%**，9 受试者 × 3 种子配对主读数 **+0.31** 点（非劣单侧 *p* = 0.0218 < 0.05），三个次读数均未反转。注：本分支全量读数来自较早的基座版本，与当前 `main` 基座的差异仅在计时与对比记账逻辑。详见 [docs/improvements/layer-cut-1.md](docs/improvements/layer-cut-1.md)。

> **Abstract**
> This repository provides an end-to-end, bit-reproducible implementation of **EEG-Conformer** (Song et al., *IEEE TNSRE* 2023) on the **BCI Competition IV-2a** motor imagery benchmark, together with a frozen paired-comparison harness for evaluating lightweight and accuracy-oriented model variants. Across 9 subjects × 3 seeds (27 runs), our reproduction achieves **78.64%** mean best-epoch test accuracy (κ = **0.7152**), closely matching the paper's reported **78.66%** (κ = **0.7155**). Under the same frozen protocol, we evaluate 14 improvement directions and verify two lightweight improvements that reduce single-window FLOPs by more than 20% while passing non-inferiority testing (margin *a* = 0.75 pp, one-sided *p* < 0.05) with no secondary-metric reversal:
> - **`layer-cut-1`** (`num_layers`: 6 → 1): **−23.68% FLOPs**, **−12.49% params**, **+0.31 pp** paired accuracy (*p* = 0.0218).
> - **`filter-time-17`** (`filter_time_length`: 25 → 17): **−21.77% FLOPs**, **+0.04 pp** paired accuracy (*p* = 0.0297).

---

## 分支导航

| 分支 | 内容 |
| --- | --- |
| `repro` | 基准模型 EEG-Conformer 在 BCI IV-2a 上的完整复现代码、结果与复现报告 |
| `main` | 改进基座：冻结面校验、配对比较（`compare`）、复杂度账本（`ledger`）、全部已完结方向记录与负结果数据 |
| `improve/layer-cut-1` | 成功改进变体 1：自注意力层数 6 → 1（FLOPs −23.68%，主读数 +0.31 点，非劣通过） |
| `improve/filter-time-17` | 成功改进变体 2：时域卷积核长 25 → 17（FLOPs −21.77%，主读数 +0.04 点，非劣通过） |

---

## 环境、数据与复现

### 环境

只需 [uv](https://docs.astral.sh/uv/)。Python 3.11 与全部依赖由 uv 装进项目目录内的 `.venv/`：

```bash
uv sync
uv run eegconformer-repro env
```

查看全部 CLI 子命令（`env` / `data` / `train` / `batch` / `summarize` / `report` / `compare`）及各子命令参数说明：

```bash
uv run eegconformer-repro --help
uv run eegconformer-repro <subcommand> --help
```

测试与类型检查：

```bash
uv run pytest
uv run ty check
```

### 数据

BCI IV-2a 原始数据放在 `data/`（不随仓库分发），需下载官方两个压缩包：

| 内容 | 来源 | 落位 |
| --- | --- | --- |
| 18 个原始 GDF（9 受试者 × 2 会话，420 MB） | `https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip` | `data/BCICIV_2a_gdf/A01T.gdf` … `A09E.gdf` |
| 18 份官方类别标签（7 KB） | `https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip` | `data/true_labels/A01T.mat` … `A09E.mat` |

校验与预处理检查：

```bash
uv run eegconformer-repro data check
uv run eegconformer-repro data prepare
```

预处理与作者实现一致：以试次起始事件（768）为 0 点取 [2, 6] 秒（1000 采样点 × 22 路 EEG）；4–40 Hz 带通（6 阶 Chebyshev II、阻带 60 dB、零相位 `filtfilt`）；全局 Z-score 标准化（仅用会话 1 统计量套用到两个会话）。训练时每 step 做 S&R（Segmentation & Recombination，8 段 × 125 采样点，生成 72 个增强试次与 72 个真实试次拼接）。

### 复现命令

```bash
uv run eegconformer-repro train --subject S01 --seed 0 --epochs 2000
uv run eegconformer-repro batch --subjects S01 S02 S03 S04 S05 S06 S07 S08 S09 --seeds 0 1 2 --epochs 2000
uv run eegconformer-repro summarize
uv run eegconformer-repro report
```

支持断点续跑（`--resume`），每 50 轮及收到 `Ctrl-C` / `SIGTERM` 时原子保存检查点；`batch` 幂等跳过已完成任务并自动续跑未完成任务。

---

## 改进基座与评估协议

所有变体在 `src/eegconformer_repro/variants/` 下注册，共享同一套冻结基准臂（`results/S01..S09`）与配对比较命令：

```bash
uv run eegconformer-repro compare --variant results/<slug> --stage full
```

- **冻结面**：数据与预处理、评估协议、训练轮数（2000）、随机种子（0 / 1 / 2）、读数定义与评估集统计量在启动时自动校验，防止静默漂移（见 `docs/adr/0001-frozen-baseline-and-fresh-readings.md`）。
- **分阶段评估**：`Pilot`（3 受试者 × 种子 0，验工程与崩盘线）→ `半全量`（9 受试者 × 种子 0，初筛）→ `全量`（9 受试者 × 3 种子 = 27 次配对比较）。
- **判定阈值**（见 `docs/adr/0002-judgement-thresholds.md` 与 `docs/adr/0007-gate-timing-and-ledger-alignment.md`）：
  - **更准**：全量主读数配对均值 ≥ +0.75 个百分点，且三个次读数（末轮、逐轮平均、平台读数）均未超过单侧反转容差（`0.6 × 合并 SD`）。
  - **更轻**：参数量或单窗 FLOPs 降幅 ≥ 20%，主读数通过非劣检验（单侧 *t* 检验拒绝 H₀: mean(d) ≤ −0.75，*p* < 0.05），且次读数无反转。
  - **更省**：独占窗口下锚点归一化耗时节省 ≥ 10%，且通过非劣检验与次读数反转检查。
  - **环境极限**：训练显存峰值 ≤ 3 GB（扣除锚点模型），独占窗口下单次训练时长 ≤ 2820 s。
- **独占计时口径**：`train` 与 `batch` 提供 `--exclusive-timing` 开关，用于声明本次运行在独占 GPU 窗口进行（记录 `gpu_slots = 1, exclusive_window = true`）。

---

## 尝试过的方向

共完结 14 个方向：2 个判为**改进**、3 个全量**负结果**、9 个在立项前 / Pilot / 半全量阶段**弃用**。完整 14 方向总表与详细分析见 [docs/improvements/README.md](docs/improvements/README.md)。

| 方向 | 目标 | 改动 | 结论 | 关键读数 |
| --- | --- | --- | --- | --- |
| [layer-cut-1](docs/improvements/layer-cut-1.md) | 更轻 | `num_layers` 6 → 1 | **改进** | FLOPs −23.68%，参数 −12.49%，主读数 +0.31 点（*p* = 0.0218） |
| [filter-time-17](docs/improvements/filter-time-17.md) | 更轻 | `filter_time_length` 25 → 17 | **改进** | FLOPs −21.77%，主读数 +0.04 点（*p* = 0.0297） |
| [erase-augment](docs/improvements/erase-augment.md) | 更准 | S&R 后随机时窗擦除（333 采样点） | 负结果 | 主读数 +0.71 点（未达 +0.75 阈值） |
| [trend-head](docs/improvements/trend-head.md) | 更轻 | DTTA 聚合 + 40→256→32 MLP 分类头 | 负结果 | 参数 −77.81%，主读数 −1.74 点（非劣未过，*p* = 0.8900） |
| [pool-stride-75](docs/improvements/pool-stride-75.md) | 更轻 | `pool_time_stride` 15 → 75（13 词元） | 负结果 | FLOPs −25.16%，主读数 −1.23 点（非劣未过，*p* = 0.9451） |

> 注：`layer-cut-1` 的全量读数来自较早的基座版本，与当前 `main` 基座的差异仅在计时与对比记账逻辑，不影响模型、数据、准确率与参数量。

---

## 基准测试信息

详细逐受试者对照与曲线见 [docs/reproduction/report.md](docs/reproduction/report.md) 与 [results/summary.md](results/summary.md)。

- **复现成绩**（9 受试者 × 3 种子）：平均最高点测试准确率 **78.64%**（论文 78.66%，差 −0.02 点），平均 Kappa **0.7152**（论文 0.7155），9/9 受试者与论文偏差均在 10 个百分点以内；平均最后一轮准确率 **68.81%**。
- **评估规则说明**：原论文与作者代码在固定 2000 轮训练中每轮评估会话 2 并取**最高点**作为主读数。该规则会引入约 10 个百分点的峰值-末轮落差，因此本项目在配对比较中同时追踪最高点（主读数）与末轮、逐轮平均、平台读数三个次读数。
- **基准模型画像**：
  - 参数量：**789,572**（分类头第一层 624,896）
  - 单时间窗 FLOPs（batch 1、eval、仅前向）：CUDA **62,031,680** / CPU **58,459,520**
  - 训练显存峰值：约 **267.6 MiB**
  - 单次 2000 轮训练平均耗时：**563.60 s**（27 次均值）
- **软件环境**：Python 3.11、PyTorch 2.11.0+cu126、braindecode 2.1.0、MNE 1.13.2。

---

## 参考文献

1. Song, Y., Zheng, Q., Liu, B., & Gao, X. (2023). EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 31, 710–719. (`10.1109/tnsre.2022.3230250`)
2. Brunner, C., Leeb, R., Müller-Putz, G., Schlögl, A., & Pfurtscheller, G. (2008). BCI Competition 2008 – Graz data set A. *Institute for Knowledge Discovery, Graz University of Technology*.
3. Lawhern, V. J., et al. (2018). EEGNet: A Compact Convolutional Network for EEG-based Brain-Computer Interfaces. *Journal of Neural Engineering*, 15(5), 056013. (`10.1088/1741-2560/15/5/056013`)
4. Chen, X., et al. (2023). Toward Reliable Signals Decoding for EEG: A Benchmark Study to EEGNeX. *Biomedical Signal Processing and Control*. (`10.1016/j.bspc.2023.105651`)
5. Wang, J., et al. (2023). IFNet: An Interactive Frequency Convolutional Neural Network for Enhancing Motor Imagery Decoding. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*. (`10.1109/tnsre.2023.3257319`)
6. Han, C., et al. (2024/2025). EDPNet: An Efficient Dual Prototype Network for Motor Imagery EEG Decoding (*arXiv:2407.03177*) / A Spatial-Spectral and Temporal Dual Prototype Network for Motor Imagery Brain-Computer Interface. *Knowledge-Based Systems*. (`10.1016/j.knosys.2025.113315`)
7. DBConformer: Dual-Branch Convolutional Transformer for EEG Decoding. *IEEE Journal of Biomedical and Health Informatics* (2025). (`10.1109/jbhi.2025.3622725`)
8. A Lightweight Physiology-Inspired Neural Dynamics Framework for Motor Imagery EEG Decoding. *Neurocomputing* (2026/2027). (`10.1016/j.neucom.2026.135627`)

---

## License

[MIT](LICENSE)
