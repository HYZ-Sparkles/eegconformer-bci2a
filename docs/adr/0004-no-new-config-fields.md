# 0004 变体不许新增配置字段，要参数写模块常量

- 状态：已采纳（2026-12-12）
- 影响：`config.py`、`variants/*.py`

## 背景

变体通过配置白名单声明会改动的字段，且这些字段必须真实存在于 `ModelConfig` 或 `TrainingConfig` 中。实践中发现，部分方向试图为实现里的模块常量虚构不存在的配置字段：

- `ModelConfig.gate_kernel`
- `ModelConfig.head_lags`
- `ModelConfig.filter_time_length_dilation`
- `ModelConfig.dtcm_dilations`

它们都是「实现里其实用模块常量，但为了看起来可配，写成了配置字段」，容易与冻结面校验冲突。

## 决定

1. 变体的白名单**只允许**：已有字段（`ModelConfig.X` / `TrainingConfig.X`，必须在 dataclass 里真实存在），或「无」。**没有新增字段的通道。**
2. 需要可调参数就写模块常量，并在方向说明里写清取值。
3. 白名单为空时，正文里出现的 `ModelConfig.*` / `TrainingConfig.*` 同样要过冻结面与存在性校验：写到冻结字段判打回，写到不存在的字段判打回。
4. 确实需要动 `config.py` 的，走新增 ADR 的提案路径。

## 后果

- 幻影字段从两个方向（白名单 / 正文）都被堵死。
- 某些需要调参的方向需要通过模块常量实现——想让膨胀率、核长成为可配参数，就只能开 ADR。这是有意的：配置字段一旦可配，就变成冻结面的一部分，文档与归类测试要一起动。
- `metrics.json` 里的 `config` 字段与基准臂保持同构，跨方向对比不会因为多出字段而失真。
