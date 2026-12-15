# eegconformer-repro

复现基准模型 EEG-Conformer 在 BCI IV-2a 上的成绩。术语见 `GLOSSARY.md`。

## 环境

只需 [uv](https://docs.astral.sh/uv/)。Python 3.11 与全部依赖由 uv 装进项目目录内的 `.venv/`（解释器由 uv 自己管理，不写入系统），PyPI 镜像与 PyTorch CUDA 轮子镜像写在 `pyproject.toml` 的 `[[tool.uv.index]]`：

```
uv sync
```

打印 Python、torch、CUDA 是否可用及显卡型号、braindecode、mne 的版本：

```
uv run eegconformer-repro env
```

查看全部 CLI 子命令（`env` / `data` / `train` / `batch` / `summarize` / `report`）及各子命令参数说明：

```
uv run eegconformer-repro --help
uv run eegconformer-repro <subcommand> --help
```

## 测试与类型检查

```
uv run pytest
uv run ty check
```

## 数据

BCI IV-2a 原始数据放在 `data/`（已被 git 忽略），两个来源都要：

| 内容 | 来源 | 落位 |
| --- | --- | --- |
| 18 个原始 GDF（9 受试者 × 2 会话，420 MB） | `https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip` | `data/BCICIV_2a_gdf/A01T.gdf` … `A09E.gdf` |
| 18 份官方类别标签（7 KB） | `https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip` | `data/true_labels/A01T.mat` … `A09E.mat` |

第二份不能省：GDF 里只有会话 1 带类别 cue（事件 769 / 770 / 771 / 772），会话 2 只有 783「cue unknown」，评估会话的标签是赛后单独发布的，就是这份 7 KB 的 `true_labels.zip`（作者代码里 `preprocessing/BCIIV2a.m` 加载的 `true_labels` 目录）。

```
uv run eegconformer-repro data check
uv run eegconformer-repro data prepare
```

`data check` 逐个检查 36 个文件的齐全、可读与结构（GDF 25 通道 / 250 Hz / 288 试次，标签 288 个且每类 72），缺失时打印获取指引并返回非零。`data prepare` 走完整的数据管线，逐受试者逐会话打印试次数与类别分布，并对会话 1 交叉校验「GDF cue 事件推出的标签」与「官方标签」是否一致（9 个受试者均 100%）；试次数、类别分布或 cue 一致率不对就返回非零。`train` 在开始前对本次受试者跑同一套校验，数据不可用时打印原因与获取指引，不会把 MNE 的原始堆栈抛给用户。

时间窗按作者代码 `preprocessing/BCIIV2a.m`：以试次起始事件（768）为 0 点，取第 500–1499 个采样点（即事件后 [2, 6] 秒、1000 个采样点），只保留 22 路 EEG、丢弃 3 路 EOG；会话 1 的 288 试次用于训练、会话 2 的 288 试次用于测试。预处理两步：4–40 Hz 带通（6 阶 Chebyshev II 型、阻带 60 dB、`filtfilt` 零相位，逐试次逐通道，系数与作者 MATLAB 的 `cheby2(6,60,[8 80]/250)` 完全一致）；全局标准化（会话 1 全部试次、全部通道、全部采样点算单一均值与标准差，原样套用到两个会话，与作者代码 `np.mean(self.allData)` / `np.std(self.allData)` 一致）。预处理在 float64 下完成，训练张量转 float32。

## 训练与产物

```
uv run eegconformer-repro train --subject S01 --seed 0 --epochs 2000
```

默认数据源是 `data/` 下的 BCI IV-2a 时间窗（`--data-root` 可换根目录）；`--toy-data` 换成玩具张量（22 通道 × 1000 采样点 × 4 类），仅供快速验证。默认即论文与作者代码的配置：braindecode 的 EEGConformer（卷积核 40、时间卷积核长 25、池化核 75 步 15、6 层自注意力 10 头、dropout 0.5 / 0.5 / 0.5 / 0.3），Adam、lr 2e-4、β=(0.5, 0.999)、无权重衰减、无学习率调度、batch 72、2000 轮。`--tiny-model` 换成极小模型；`--epochs` `--batch-size` `--checkpoint-interval` `--device` `--output` `--resume` 可覆盖。每一项的来源等级（论文页码 / 作者代码位置 / braindecode 参数名 / 自定）见 `docs/reproduction/hyperparameters.md`。

每个训练 step 都做 S&R（Segmentation & Recombination，分段重组），照作者代码 `ExP.interaug`：从标准化后的训练集为每个类别随机抽 18 个试次，每个增强试次由 8 段 × 125 个采样点组成，第 j 段取自同类随机试次的第 j 段（时间顺序保留），72 个增强试次整体重排后与真实的 72 个试次拼接，一起前向，所以每步实际算 144 个试次的交叉熵。增强用的随机源是独立的 `np.random.RandomState(seed)`，同种子可复现。

产物落在 `<output>/<subject>/seed-<seed>/`，格式固定如下：

- `curve.csv`：每轮一行，列固定为 `epoch,train_loss,train_accuracy,test_loss,test_accuracy,epoch_seconds`，每轮写入后立即落盘。`train_accuracy` 是为与论文 Fig. 2（画的是训练损失与训练准确率）对照而记的；`train_loss` / `train_accuracy` 是该轮所有 batch 按试次数加权的均值，试次包含真实试次与 S&R 增强试次（作者代码只打印最后一个 batch 的值，见 `docs/reproduction/hyperparameters.md` 的差异表）
- `metrics.json`：`subject` `seed` `epochs_completed` `data` `config` `curve` `augmentation` `best` `last` `mean_test_accuracy` `parameters` `flops` `timing` `memory` `environment`；`best` / `last` 各含 `epoch` `test_accuracy` `test_loss` `kappa` `confusion` `per_class_accuracy`，κ = (准确率 − 1/类别数) / (1 − 1/类别数)，`confusion` 是会话 2 全部 288 试次的 4 × 4 混淆矩阵（行真实、列预测，类别顺序同 `CUE_CLASSES`：左手 / 右手 / 双脚 / 舌），`per_class_accuracy` 是其对角线除以行和；这两项供汇总命令生成诊断附录，训练本身不再重新前向。只在训练跑满本次 `--epochs` 时写出，所以它代表「完整结果」
- `checkpoint.pt`：中断时的检查点（见下节），只保留最新一份，被 `*.pt` 忽略，训练正常结束时删除

`data` 记录这次训练吃的是什么数据：真实数据写 `source` `subject` 与 `data prepare` 同一份报告（每会话试次数与类别分布、cue 一致率、带通参数、标准化的均值与标准差），玩具张量写 `{"source": "toy"}`，直接调 `run_training` 而未说明时写 `{"source": "unspecified"}`。`augmentation` 记录这次训练用的增强（`method`、段数、每段采样点、每步增强试次数），从 `metrics.json` 就能看出 S&R 是否开着。

`parameters.total` 与论文配置手算值 789572（分类头第一层 624896），相差超过 1% 时，`parameters.notes` 写明原因（通常是用了非论文的模型配置）。`flops.per_window` 由 `torch.utils.flop_counter.FlopCounterMode` 统计，口径写在 `flops.scope`（单个时间窗、batch 1、eval、仅前向），工具写在 `flops.method`，设备写在 `flops.device`——计数器只认实际执行的算子，注意力在 CUDA 上走融合核而 CPU 路径不计，所以同一模型 CUDA 报 62031680、CPU 报 58459520；`memory.max_gpu_bytes` 取 `torch.cuda.max_memory_allocated`，口径写在 `memory.method`。

## 断点继续与批处理

训练每 `--checkpoint-interval` 轮（默认 50）与收到 Ctrl-C / SIGTERM 时把检查点写到 `<output>/<subject>/seed-<seed>/checkpoint.pt`，只保留最新一份（先写 `checkpoint.partial.pt` 再原子替换，杀进程不会留下半份）。检查点含轮次、模型权重、优化器状态、python random / numpy / torch / cuda 四路随机状态、batch 顺序与 S&R 的随机源状态、截至当前的逐轮曲线与累计耗时；含模型权重，被 `.gitignore` 的 `*.pt` 忽略。

中断后同一条命令加 `--resume` 就从最新检查点接着跑。续跑先把 `curve.csv` 截到检查点那一轮再往下写，所以曲线不会有重复或缺失行；batch 顺序、S&R 抽样、dropout 等全部随机性从恢复的状态继续，因此续跑曲线与不间断训练逐位一致（CPU 与 GPU 都已实测，`cudnn.deterministic` 已开）。

续跑会校验检查点记下的受试者、种子与其余训练配置（`epochs`、`checkpoint_interval`、`device` 除外），对不上直接报错而不是静默跑出一份对不上的曲线；`--epochs` 小于检查点轮次同样报错。中断若发生在某一轮**中途**（如 Windows 上的 Ctrl-Break），检查点不会被这一轮中途的权重覆盖，续跑从上一份检查点继续并重算这一轮；跑到 `--epochs` 那一轮后不再理会停止请求，保证完整结果一定写出 `metrics.json`。

```
uv run eegconformer-repro train --subject S01 --seed 0 --resume
```

收到中断信号时命令先保存再退出，退出码 130，并打印已保存到第几轮。

批处理按受试者 × 种子逐个调用训练入口，重复执行幂等：`metrics.json` 已跑满本次 `--epochs` 的任务跳过，有检查点的续跑，其余从头开始，所以中断后重跑同一条命令就能恢复进度。真实数据每个受试者只加载一次，多个种子共用。

```
uv run eegconformer-repro batch --subjects S01 S02 --seeds 0 1 --epochs 2000
```

`--subjects` 默认全部 9 个受试者，`--seeds` 默认 `0`；`--tiny-model` `--toy-data` `--checkpoint-interval` `--device` `--output` `--data-root` 与 `train` 同义。

## 汇总、对账与判定

```
uv run eegconformer-repro summarize
```

只读取 `<output>/<subject>/seed-<seed>/metrics.json` 与 `curve.csv`，不重新训练，对任意已存在的受试者 × 种子集合都能生成汇总（缺的不补、不报错；没有 `metrics.json` 的种子目录视为未完成而跳过）。论文数字读 `docs/paper/bci-iv-2a-table2.csv`（`--paper-table` 可换文件）的 `Conformer` 行，每行自带 `table` `page` 两列，对照表直接引用它们。产物写在 `<output>/` 下，入库：

- `summary.json`：逐受试者的论文准确率、各种子的最高点 / 最后一轮 / κ / 耗时 / 显存（含来源文件路径），各种子读数的 mean / std / 极差（在 `across_seeds` 下），偏差与是否在容差内，以及判定及其依据（判据阈值、9 受试者平均、容差内人数、缺少的受试者）
- `summary.md`：判定表、逐受试者「论文 vs 我们」对照表（准确率、偏差、κ、最后一轮，多种子时附 ± 标准差，标准差是总体标准差、分母为种子数；论文只给平均 κ，逐受试者的 κ 列是按同一公式换算的我们的最高点处的值）、种子间差异、耗时与显存
- `diagnostics.md` 与 `diagnostics/<subject>.png`：只在判定为**未通过**时生成；判定为通过时删除旧的附录，不完整时不改动已有文件

判据按 spec 在最高点读数上计算：9 受试者平均准确率落在 75.5%–81%，且逐受试者与论文偏差不超过 10 个点的至少 7/9 个，两者都满足才「通过」；任一受试者缺结果就是「不完整」而不是「未通过」（补齐后重新运行即可），此时判据的「实际」一栏注明参与计算的受试者人数，对照表不输出「平均」行——部分受试者的均值不与论文的 9 人平均并排。9 个受试者都只有 1 个种子时是「初步判定」，9 个都在且各有 3 个及以上种子时按种子均值给「最终判定」。偏差与平均都以 0.01 个百分点为单位比较，与表格里显示的数字一致（均值先按种子取两位小数再平均，偏差用同一个均值减论文值，所以读者用表里的数字相减不会对不上）。

诊断附录逐受试者给出：逐轮曲线图（测试准确率、训练准确率、训练损失三栏，每种子的读数各一条线，测试准确率栏的虚线是论文该受试者的准确率），以及最高点轮与最后一轮的混淆矩阵和逐类准确率表（每种各一份）。

## 复现报告

```
uv run eegconformer-repro report
```

只读取已落盘的结果，先刷新汇总（`summary.json` `summary.md`），再写出 `docs/reproduction/report.md` 与逐受试者曲线图 `docs/reproduction/figures/<subject>.png`，不重新训练。报告九个章节：判定、从原始 GDF 到最终数字的流程、逐受试者对照与曲线、基准模型画像（参数量分项、FLOPs、耗时、显存）、「2000 轮取最高点」这条评估规则及其对数字的影响、超参来源等级（把 `docs/reproduction/hyperparameters.md` 原样嵌入，避免两处维护）、软件与硬件环境、数字溯源（每个数字对应哪个文件的哪个字段）、重跑命令。

`--output` `--paper-table` 与 `summarize` 同义，`--report` 换报告路径，`--hyperparameters` 换来源等级表。报告里的数字全部从结果文件读出，不手工录入；重跑训练后重跑这个命令即可刷新。

## 目录

- `src/eegconformer_repro/`：包与命令行入口
- `tests/`：pytest
- `docs/paper/`：从论文里录入的表格与图上的数字
- `docs/reproduction/`：复现依据与产出：超参来源等级表、复现报告 `report.md` 与逐受试者曲线 `figures/`
- `results/`：每次训练的逐轮曲线与指标，入库；其中的 `checkpoint.pt` 被 git 忽略。`summarize` 的产物 `summary.json` `summary.md` 与未通过时的 `diagnostics.md` `diagnostics/` 也在这里
- `data/`：BCI IV-2a 原始 GDF 与官方标签，已被 git 忽略
