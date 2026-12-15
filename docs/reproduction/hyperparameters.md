# 超参来源等级表

来源等级四级，由高到低：**论文**（页码）→ **作者代码**（仓库与函数位置）→ **braindecode 默认**（参数名）→ **自定**（spec 决定）。

作者代码取自 `https://github.com/eeyhsong/EEG-Conformer`（`main` 分支的 `conformer.py`，463 行，2026-12-09 读取）。论文指 IEEE TNSRE 31 (2023) 710–719 的 EEG-Conformer 原文，页码为期刊页码；论文里抽不出来的是表格与图，已录入 `docs/paper/`。

默认配置即作者配置：`TrainingConfig` 与 `ModelConfig` 里凡有默认值的字段，默认值就是下表的取值，不需要任何覆盖；`subject` 与 `seed` 没有默认值，由 CLI 必填。

## 配置字段 → 来源

| 配置字段 | 取值 | 来源等级 | 位置 | 备注 |
| --- | --- | --- | --- | --- |
| `TrainingConfig.subject` | S01–S09 | 自定 | CLI `--subject` | 论文 §IV-A p.713 的 9 个受试者；作者代码用下标 `nsub` 循环 1–9 |
| `TrainingConfig.seed` | 无默认值，由 CLI 必填 | 自定 | CLI `--seed` | 论文未写；作者代码 `main()` 用 `np.random.randint(2021)` 为每个受试者随机取种子，不可复算，故改为显式传入并写入结果 |
| `TrainingConfig.variant` | baseline | 自定 | CLI `--variant` | 变体 slug；复现阶段恒为 `baseline`，改进阶段由方向声明（spec §6.3） |
| `TrainingConfig.config_name` | default | 自定 | CLI `--config` | 变体的预登记配置名；每个方向恰好 1 个（spec §4.3 规则 4） |
| `TrainingConfig.epochs` | 2000 | 论文 | §IV-E p.714「train ... for 2000 epochs」 | 作者代码 `ExP.__init__` 的 `n_epochs = 2000` 一致 |
| `TrainingConfig.batch_size` | 72 | 作者代码 | `ExP.__init__` 的 `self.batch_size = 72` | 论文没写 batch 大小；§IV-B p.713 只说增强数据「of the same size as the batch」 |
| `TrainingConfig.learning_rate` | 2e-4 | 论文 | §IV-C p.714「learning rate ... of 0.0002」 | 作者代码 `self.lr = 0.0002` 一致 |
| `TrainingConfig.betas` | (0.5, 0.999) | 论文 | §IV-C p.714「β1 and β2 of ... 0.5, and 0.999」 | 作者代码 `self.b1 = 0.5` / `self.b2 = 0.999` 一致 |
| `TrainingConfig.weight_decay` | 0 | 作者代码 | `ExP.train` 的 `torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(self.b1, self.b2))` | 论文没写；作者代码不传 `weight_decay`，即 PyTorch 默认 0 |
| `TrainingConfig.sr_segments` | 8 | 论文 | §IV-B p.713 的 Ns，§IV-C p.714「the Ns in S&R to 8」 | 作者代码 `ExP.interaug` 里直接写死 `for rj in range(8)`，没有取参数 |
| `TrainingConfig.checkpoint_interval` | 50 | 自定 | spec「断点继续」的「固定间隔（不超过 50 轮）」 | 作者代码没有检查点；50 轮 ≈ 14 秒（0.28 s/轮，实测见报告的「耗时与显存」），中断最多丢 14 秒进度；检查点约 10 MB（模型 + 优化器），不进 git |
| `TrainingConfig.device` | auto | 自定 | CLI `--device` | 作者代码硬编码 `torch.cuda.FloatTensor`；我们允许 CPU，因为 CPU 上的逐轮一致性是断点续跑的验收口径 |
| `TrainingConfig.model` | `ModelConfig()` | 论文 | §IV-C p.714 的 N=6、h=10 与 §III 的模型描述 | 其余字段见下 |
| `ModelConfig.n_chans` | 22 | 论文 | §IV-A p.713「twenty-two Ag/AgCl electrodes」 | Table I p.712 的 `ch = 22`；`preprocessing/BCIIV2a.m` 取 `1:22` |
| `ModelConfig.n_times` | 1000 | 论文 | §IV-A p.713「[2, 6] seconds of each trial」 | 250 Hz × 4 s；作者代码 `Pos+500 : Pos+1499` |
| `ModelConfig.n_outputs` | 4 | 论文 | §IV-A p.713 的四类运动想象 | 作者代码 `self.c_dim = 4` 与 `ClassificationHead` 的最后一层 `nn.Linear(32, 4)` |
| `ModelConfig.n_filters_time` | 40 | 论文 | Table I p.712「Temporal Conv 1 → k」且 k = 40，Fig. 1 p.712 同 | braindecode `EEGConformer(n_filters_time=40)`；作者代码 `PatchEmbedding(emb_size=40)` |
| `ModelConfig.filter_time_length` | 25 | 论文 | Table I p.712「kernel (1, 25)」 | 作者代码 `nn.Conv2d(1, 40, (1, 25), (1, 1))` |
| `ModelConfig.pool_time_length` | 75 | 论文 | Table I p.712「Avg Pooling kernel (1, 75)」 | Fig. 6 p.716 显示 45–135 落在平台内；作者代码 `nn.AvgPool2d((1, 75), (1, 15))` |
| `ModelConfig.pool_time_stride` | 15 | 论文 | Table I p.712「stride (1, 15)」 | 作者代码 `nn.AvgPool2d((1, 75), (1, 15))` |
| `ModelConfig.num_layers` | 6 | 论文 | §IV-C p.714「the execution times N of self-attention to 6」 | braindecode `EEGConformer(num_layers=6)`；作者代码 `Conformer(depth=6)` |
| `ModelConfig.num_heads` | 10 | 论文 | §IV-C p.714「the number of heads h to 10」 | braindecode `EEGConformer(num_heads=10)`；作者代码 `TransformerEncoderBlock` 默认 `num_heads=10` |
| `ModelConfig.drop_prob` | 0.5 | 作者代码 | `PatchEmbedding` 的 `nn.Dropout(0.5)` | 论文没写 dropout；braindecode 的 `drop_prob` 用于卷积嵌入的 dropout |
| `ModelConfig.att_drop_prob` | 0.5 | 作者代码 | `TransformerEncoderBlock` 的 `drop_p=0.5` 与 `forward_drop_p=0.5` | 论文没写；braindecode 的 `att_drop_prob` 同时用于注意力 dropout、前馈 dropout 与两个残差后的 dropout |

## 流程设置 → 来源

这些是训练流程上的设置，不是配置字段，因此不在这两个 dataclass 里。

| 设置 | 取值 | 来源等级 | 位置 | 备注 |
| --- | --- | --- | --- | --- |
| 通道与采样 | 只保留 22 路 EEG，丢弃 3 路 EOG，250 Hz 不重采样 | 论文 | §IV-A p.713「twenty-two Ag/AgCl electrodes」与「sampled at 250 Hz」 | GDF 实际有 25 通道（含 3 路 EOG）；作者代码 `preprocessing/BCIIV2a.m` 取 `1:22`；原始就是 250 Hz，无需重采样 |
| GDF 读取与事件提取 | MNE `read_raw_gdf` 读原始 GDF；事件码 768 是试次起始，769 / 770 / 771 / 772 是四类 cue | 自定 | spec「数据」的「用 MNE 读取」与「事件代码 769 / 770 / 771 / 772 依次映射」 | 论文只说用了 GDF，没写读取方式；作者代码读的是别人转好的 `.mat`，所以这一层是我们按论文描述自行实现的 |
| 时间窗锚点与类别映射 | 以试次起始事件（768）为 0 点，取第 500–1499 个采样点；769 / 770 / 771 / 772 → 左手 / 右手 / 双脚 / 舌 | 论文 | §IV-A p.713「[2, 6] seconds of each trial」与四类运动想象 | 作者代码 `Pos+500 : Pos+1499` 与 `get_source_data` 的 `labels==1…4` 一致；作者代码里 `Pos` 就是 768 的位置 |
| 会话 2 标签来源 | 会话 2 的类别标签取自官方单独发布的 `true_labels`；会话 1 的标签与 GDF 里的 cue 事件交叉校验，一致率 100% | 自定 | spec「数据」的获取顺序；`bciciv2a.py` 的 `read_labels` 与 `load_windows` | 会话 2 的 GDF 里 288 个 cue 全是 783「cue unknown」，没有类别；作者代码 `preprocessing/BCIIV2a.m` 也是 `load('…true_labels/A0xT.mat')` 那份 |
| 伪迹试次 | 不剔除：被标记为伪迹（事件 1023）的试次全部保留，每会话仍是 288 个试次 | 论文 | §IV-A p.713「The first session was used for training and the second session for test」的 288 试次口径 | 论文与作者代码都没有剔除逻辑；BCI IV-2a 的 1023 标记是记录方的伪迹提示，剔除会让试次数与论文不一致，所以保留并在报告里说明 |
| NaN 兜底 | 时间窗内的 NaN 置 0 | 作者代码 | `preprocessing/BCIIV2a.m` 的 `isnan` 处理 | 实现为 `np.nan_to_num(windows, nan=0.0)`；实测 BCI IV-2a 上没有命中 |
| 带通频段与阶数 | 4–40 Hz，6 阶 | 论文 | §IV-A p.713「4–40 Hz bandpass filter … sixth-order Chebyshev Type II filter」 | 作者代码 `preprocessing/BCIIV2a.m` 的 `cheby2(6, 60, [4 40]/fs*2)` 一致 |
| 滤波器设计与实现 | Chebyshev II，阻带 60 dB，零相位（`filtfilt`） | 作者代码 | `preprocessing/BCIIV2a.m` 的 `cheby2(6, 60, …)` 与 `filtfilt` | `cheby2` 是 MATLAB 函数，Python 侧用 `scipy.signal.cheby2` + `filtfilt` 按同一设计实现；四个参数落盘在 `metrics.json` 的 `data.bandpass`（`passband_hz` / `order` / `stopband_db` / `phase`） |
| 标准化 | 全局 Z-score：均值与标准差只用会话 1 全部试次、全部通道、全部采样点算一次，原样套用到两个会话 | 作者代码 | `preprocessing/BCIIV2a.m` 里 `np.mean` / `np.std` 作用在会话 1 的整块数据上 | 论文只说 normalize，没写统计范围；统计量落盘在 `metrics.json` 的 `data.standardization`（`mean` / `std` / `source`） |
| 损失函数 | 交叉熵，对真实 + 增强的全部试次取均值 | 论文 | Eq. 4 p.713 | 作者代码 `self.criterion_cls = torch.nn.CrossEntropyLoss()`；每一步 72 真实 + 72 增强 = 144 个试次一起算 |
| 优化器 | Adam | 论文 | §IV-C p.714 | 作者代码 `torch.optim.Adam` |
| 学习率调度 | 无，全程常数 2e-4 | 作者代码 | `ExP.train` 声明了 `curr_lr = self.lr` 但从未使用，也没有 `scheduler` | 论文没写调度 |
| S&R 每步生成量 | 每类 18 个、共 72 个增强试次，每个训练 step 重新生成 | 论文 | §IV-B p.713「generate the augmented data of the same size as the batch in each iteration」 | 作者代码 `ExP.interaug(self.allData, self.allLabel)` 在 batch 循环内部调用；每类数量 = `int(batch_size / 4)` |
| S&R 分段规则 | 8 段 × 125 采样点；第 j 段取自同类随机试次的第 j 段，保持时间顺序 | 论文 | §IV-B p.713「equally divided into Ns segments, then randomly concatenated while maintaining the original time order」 | 作者代码 `tmp_aug_data[ri, :, :, rj*125:(rj+1)*125] = tmp_data[rand_idx[rj], :, :, rj*125:(rj+1)*125]` |
| S&R 数据来源 | 标准化后的整个训练集（会话 1 的 288 试次） | 作者代码 | `ExP.interaug` 的入参是 `self.allData` / `self.allLabel` | 不是只用当前 batch |
| 增强试次的标签 | 与来源试次同类 | 论文 | §IV-B p.713「training samples of the same category」 | 作者代码 `aug_label.append(tmp_label[:int(batch_size / 4)])`，同类标签都相同 |
| S&R 增强批次的顺序 | 按类拼好后整体随机重排 | 作者代码 | `ExP.interaug` 的 `aug_shuffle = np.random.permutation(len(aug_data))` | 论文没写；拼接后的顺序对 BatchNorm 与交叉熵均值无影响，按作者代码保留 |
| 训练 / 测试会话 | 会话 1 全部 288 试次训练，会话 2 全部 288 试次测试，不划验证集 | 论文 | §IV-A p.713「The first session was used for training and the second session for test」 | 作者代码 `get_source_data` 只读 `A0xT` 与 `A0xE` 两份；`ExP.train` 里 `# ! please please recheck if you need validation set` 是作者自己的存疑注释 |
| 评估频率 | 每轮结束后在会话 2 全部 288 试次上评估一次 | 作者代码 | `ExP.train` 的 `if (e + 1) % 1 == 0:` | 论文只给最终数字，没说评估频率 |
| 判据读数 | 最高点（`best`）+ 最后一轮（`last`）+ 逐轮平均（`mean_test_accuracy`）；判据只在最高点上算 | 自定 | spec 的复现判据 | 作者代码同时打印 `bestAcc` 与 `averAcc`，论文 Table II 每格只有一个数（按最高点理解）；三个数都落盘，避免二次解释 |
| 复现判据 | 9 受试者平均最高点准确率落在 75.5%–81%，且逐受试者与论文偏差不超过 10 个点的至少 7/9；全 9 人齐才判通过 / 未通过，否则不完整；9 人齐且各有 3 个及以上种子才按种子均值给最终判定，否则都是初步判定 | 自定 | spec「复现判据与诊断」 | 阈值在 `verdict.py` 顶部；偏差与平均按 0.01 个百分点比较，与 `summary.md` 里显示的数字一致 |
| 混淆矩阵与逐类准确率 | 最高点轮与最后一轮各一份，会话 2 全部 288 试次，4 × 4（行真实、列预测），逐类准确率 = 对角线 / 行和 | 作者代码 | `ExP.train` 保存 `bestAcc` 那轮的 `Y_true` / `Y_pred` 供画混淆矩阵 | 作者只存逐试次预测向量、不存矩阵；我们直接落盘矩阵与逐类准确率到 `metrics.json`，诊断附录据此生成，不需要重新前向 |
| 汇总 | `summarize` 只读 `metrics.json` 与 `curve.csv`，按受试者聚合各种子给 mean / std / 极差，与 Table II 逐受试者并排，按判据写判定；未通过时生成诊断附录（逐受试者曲线图、混淆矩阵、逐类准确率） | 自定 | spec「指标」的汇总与「接口」的汇总命令 | 论文只给每受试者一个准确率与一个平均 κ，所以逐受试者的 κ 列是我们的换算值，κ 只在平均一行对账 |
| 分类头 dropout | 0.5 / 0.3 | 作者代码 | `ClassificationHead` 的 `nn.Dropout(0.5)` 与 `nn.Dropout(0.3)` | braindecode 的 `_FullyConnected` 把这两个值写死成默认值 `drop_prob_1=0.5` / `drop_prob_2=0.3`，不暴露为 `EEGConformer` 的构造参数，所以无法从 `ModelConfig` 覆盖；已核对与作者代码一致 |
| 模型内部其余部分 | 卷积后 BatchNorm + ELU，注意力前 LayerNorm，前馈 GELU（expansion 4），全局平均池化 | 论文 | Fig. 1 p.712、Table I p.712、§III p.712–713 | braindecode 2.1.0 的 `EEGConformer` 用 `nn.ELU` / `nn.GELU`，与作者代码同名同义 |
| 数值精度 | float32，不混合精度 | 作者代码 | `ExP.__init__` 的 `self.Tensor = torch.cuda.FloatTensor` | 预处理在 float64 下完成，喂给模型的张量转 float32 |
| 数据并行 | 单卡直接前向 | 作者代码 | `nn.DataParallel(self.model, device_ids=[0])` | 单卡下 `DataParallel` 只是包装，结果与直接前向相同 |
| 随机性与确定性 | python random、numpy、torch、cuda 四路按种子设置；`cudnn.benchmark = False`、`cudnn.deterministic = True` | 作者代码 | `conformer.py` 模块顶部的 `cudnn` 两行，`main()` 里的四路种子 | 实测：开启后同种子两次 GPU 训练的 20 轮曲线逐位一致；不开启时第 8 轮起就分叉（见下方 spec 更正） |
| 断点继续 | 每 `checkpoint_interval` 轮与收到 SIGINT / SIGTERM 时保存检查点，只保留最新一份；训练完成时删除检查点；`--resume` 从最新检查点恢复 | 自定 | spec「断点继续」与「接口」的两种模式 | 作者代码没有检查点。检查点含模型权重、优化器状态、调度器状态（变体声明 `scheduler` 钩子时）、python / numpy / torch / cuda 四路随机状态、batch 顺序与 S&R 的随机源状态、截至当前的逐轮曲线与累计耗时；恢复后 CPU 上续跑曲线与不间断训练逐位一致 |
| 批处理调度 | 按受试者 × 种子逐个执行：`metrics.json` 显示已跑满本次轮数则跳过，有检查点则续跑，否则从头开始 | 自定 | spec「接口」的批处理入口 | 重复执行幂等，中断后一条命令恢复进度；中断时命令以 130 退出 |

## 论文与作者代码的差异

逐项核对后**没有发现实质性冲突**：论文写明的每一个数（lr、β、N、h、Ns、2000 轮、[2, 6] 秒、[4, 40] Hz、22 通道、两个会话各自训练与测试、交叉熵、Adam）都与作者代码一致。下面两类情况单列。

论文没写、由作者代码确定的：

| 项 | 论文 | 作者代码 | 取舍 |
| --- | --- | --- | --- |
| batch 大小 | 未写 | 72 | 取作者代码的 72 |
| dropout 取值 | 未写 | 卷积嵌入 0.5、注意力 0.5、前馈 0.5、分类头 0.5 / 0.3 | 取作者代码 |
| 学习率调度 | 未写 | 无，常数 2e-4 | 取作者代码：不加调度器 |
| weight decay | 未写 | 无（0） | 取作者代码 |
| 评估频率与读数 | 只给每受试者一个准确率 | 每轮评估，同时报告最高点与逐轮平均 | 三个读数都落盘；判据用最高点，与 Table II 的单个数对应 |
| 种子 | 未写 | `main()` 里 `np.random.randint(2021)` 随机取 | 改为 CLI 显式传入（spec 要求可复算），种子的取值范围与数量由第二阶段 3 个种子决定 |

论文表述含糊、由作者代码给出确定解释的：

| 项 | 论文原文 | 歧义 | 作者代码的解释 |
| --- | --- | --- | --- |
| S&R 的第 j 段是否来自同一个试次 | 「the training samples of the same category are equally divided into Ns segments, then randomly concatenated while maintaining the original time order」 | 「randomly concatenated」可以理解为「同类别内各试次切段后随机拼」或「单个试次内切段后重排」 | 每段独立从同类随机试次里抽：一个增强试次的 8 段通常来自 8 个不同试次，只有时间顺序（第 j 段留在第 j 段位置）被保留 |

## 作者代码与我们的差异

这些是作者代码与我们的实现不同的地方，都不改变「训练设置照作者代码」这一条，逐条记下取舍理由。

下表各项都是实现层面的取舍，来源等级统一为**自定**：作者代码只给出一种做法，我们选了另一种等价做法。

| 项 | 作者代码 | 我们 | 理由 |
| --- | --- | --- | --- |
| S&R 的随机源 | 全局 `np.random` | 独立的 `np.random.RandomState(seed)` | 分布等价；独立状态让断点续跑只需保存一份 numpy 状态，不会被其他 numpy 调用扰动 |
| 每段抽样的随机消耗 | 每段都调 `np.random.randint(0, n, 8)` 再取第 `rj` 个，即每段消耗 8 个随机数 | 每段消耗 1 个随机数 | 抽样分布完全相同（8 个独立同分布的下标里取第 j 个，等价于独立抽 1 个）；不追求与作者代码的随机流逐位一致——numpy 版本不同本来也做不到 |
| 训练集打乱 | `get_source_data` 里用 `np.random.permutation` 打乱一次，之后所有轮次固定 | 每轮用 `torch.randperm` 重新打乱 | 等价：S&R 每段都随机抽同类试次，池内顺序不影响增强分布；每轮重排更接近作者用 `DataLoader(shuffle=True)` 的本意 |
| 训练损失 / 训练准确率的口径 | 打印的是**最后一个 batch**（含增强，144 个试次）的 loss 与 acc | 全 epoch 所有 batch 按试次数加权的均值（含增强） | 曲线用于与论文 Fig. 2 对照走势，不是逐位对账；口径写在 `curve.csv` 的说明里 |
| 测试集前向 | 288 个试次一次前向 | 按 batch 72 分批 | eval 模式下 BatchNorm 用运行统计量、无 dropout，分批与整批结果相同 |
| 标签编码 | 1–4，训练前减 1 | 0–3 | 交叉熵等价 |
| 增强试次数与 batch 不整除时 | 固定用 `self.batch_size`：每类 `int(batch_size / 4)`，总数可能少于 batch | 用真实 batch 的试次数：每类 `floor(本批试次数 / 4)`，末批不满时以末批为准 | 288 试次 ÷ 72 整除，两者结果相同；不整除时我们的增强量与当前这一批的大小匹配 |
| 最佳轮次的逐试次预测 | 保存 `bestAcc` 那轮的 `Y_true` / `Y_pred` 供画混淆矩阵 | 落盘最高点轮与最后一轮的混淆矩阵与逐类准确率（不存逐试次预测向量） | 混淆矩阵是诊断附录要的东西；矩阵比逐试次预测小得多，且作者代码也不会把 `Y_true` / `Y_pred` 用于训练 |

确定性设置说明：作者代码 `conformer.py` 顶部实际设了 `cudnn.benchmark = False` 与 `cudnn.deterministic = True`。实测（S01、种子 0、20 轮、RTX 3050）：不开启时同种子两次训练的测试准确率从第 8 轮起分叉（最高点 0.6111 / 0.6007 / 0.6146）；开启后两次逐轮逐位一致（最高点均为 0.6042），单轮耗时从 0.33 s 升到 0.34 s（+3%）。因此按作者代码开启确定性，确保同种子在任何机器上可复算。
