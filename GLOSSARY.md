# 轻量 EEG 时序建模

在公开基准测试上复现基准模型，并以可核实的方式改进它。本表统一文档、代码标识符与汇报的用语：中文规范词 + 英文别名，代码标识符直接取英文，未入表的词不得用简称，通用机器学习概念不收。

## Language

### 数据与信号

**BCI IV-2a**:
基准数据集：Graz 科技大学采集的 4 类运动想象 EEG；9 受试者 × 2 会话 × 每会话 288 试次，22 通道，250 Hz。
_Avoid_: 2a, Dataset I（论文内部编号）, BNCI2014_001（MOABB 文件名）

**通道 (Channel)**:
一个电极位置上记录到的一路 EEG；BCI IV-2a 是 22 通道。
_Avoid_: 电极（指信号时）, 导联, channel（模型语境）

**采样率 (Sampling rate)**:
每秒记录的采样点数；BCI IV-2a 是 250 Hz。
_Avoid_: 采样频率

**采样点 (Sample)**:
一个通道在一个时间点上的一个数值（μV）。
_Avoid_: 样本

**受试者 (Subject)**:
被记录 EEG 的人；BCI IV-2a 编号 S01–S09。
_Avoid_: 被试, 患者, 用户

**会话 (Session)**:
同一受试者在另一天的一次完整录制；BCI IV-2a 每人 2 个会话。
_Avoid_: run, 第几次

**试次 (Trial)**:
一次带标签的实验片段，如「想象左手 4 秒」；BCI IV-2a 每会话 288 试次。
_Avoid_: 样本, epoch, 段

**时间窗 (Window)**:
模型一次输入的连续采样点；BCI IV-2a 上每试次取 [2, 6] 秒 → 22 × 1000 个采样点。
_Avoid_: epoch, 片段, 段

### 任务与评估

**运动想象 (Motor imagery, MI)**:
受试者不动、只在脑中做动作，运动皮层的电节律随之变化；BCI IV-2a 的 4 类为左手 / 右手 / 双脚 / 舌。
_Avoid_: MI 任务（中英叠用）

**评估协议 (Protocol)**:
规定哪些数据用于训练、哪些用于测试、允许用什么信息做选择。
_Avoid_: 划分, 设置, split

**受试者内跨会话 (Within-subject, cross-session)**:
同一受试者：会话 1 训练、会话 2 测试；论文 78.66% 即此协议。
_Avoid_: subject-dependent, 被试内

**跨受试者 (Cross-subject, LOSO)**:
留一个受试者整体做测试、其余训练（leave-one-subject-out）；对应「零校准」场景。
_Avoid_: subject-independent, 域泛化, 跨被试

**基准测试 (Benchmark)**:
数据集 + 评估协议 + 指标的固定组合，所有模型共用的「考卷 + 判卷规则」。
_Avoid_: 基准（单用）, 数据集（指整体时）

**基准模型 (Baseline)**:
改进所对比的参照模型及其在基准测试上的正式成绩；本项目特指 EEG-Conformer on BCI IV-2a 的复现版。
_Avoid_: 基准（单用）, 基线, 参考模型, SOTA

**复现 (Reproduction)**:
用作者实现 + 论文设定的流程，得到能与论文表格逐项对比的数字。
_Avoid_: 复刻, 重新实现 (reimplementation)

### EEG-Conformer 专属

**卷积核 (Filter)**:
模型里时间卷积或空间卷积的核数（论文 k=40）；模型语境下不叫「通道」。
_Avoid_: 通道（模型语境）, channel（模型语境）

**词元 (Token)**:
池化后送入自注意力的、一个时间位置上的特征向量；BCI IV-2a 配置下 61 个。
_Avoid_: patch, 切片, 片段

**S&R (Segmentation & Recombination，分段重组)**:
论文的数据增强：把同类训练试次切成 Ns=8 段再随机拼接，每个 batch 现场生成等量增强试次。
_Avoid_: 数据增强（泛指）, 增广

### 指标

**Kappa (Cohen's κ)**:
扣除随机猜中后的正确比例；4 类时 κ = (准确率 − 0.25) / 0.75，论文 78.66% ↔ 0.7155。
_Avoid_: 卡帕, κ 值

### 项目流程

**探索方向 (Direction)**:
一条有文献依据的改进假设，包含预期收益、成本与风险。
_Avoid_: 想法, idea, 方案

**Pilot**:
少数受试者、单种子的小实验，只回答「有没有信号」，不产出成果。
_Avoid_: 预实验, 试跑, demo

**文献依据 (Paper basis)**:
支持某断言的公开论文及页码；无依据的断言不成立。
_Avoid_: 引用, 参考, 出处

**负结果 (Negative result)**:
被实验否定的方向的一页记录，保留以防重做。
_Avoid_: 失败, 废弃, 无用
