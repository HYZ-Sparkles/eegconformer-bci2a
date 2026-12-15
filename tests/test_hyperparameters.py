import re
from dataclasses import MISSING, fields
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "reproduction" / "hyperparameters.md"
SOURCE_LEVELS = {"论文", "作者代码", "braindecode 默认", "自定"}


def config_fields() -> set[str]:
    from eegconformer_repro.config import ModelConfig, TrainingConfig

    names = set()
    for cls in (TrainingConfig, ModelConfig):
        for item in fields(cls):
            names.add(f"{cls.__name__}.{item.name}")
    return names


def read_doc() -> str:
    return DOC.read_text(encoding="utf-8")


def section(title: str) -> list[str]:
    lines = read_doc().splitlines()
    start = next(index for index, line in enumerate(lines) if line.strip() == f"## {title}")
    body = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    return body


def table_rows(title: str) -> list[list[str]]:
    rows = [line for line in section(title) if line.strip().startswith("|")]
    cells = [[cell.strip() for cell in row.strip().strip("|").split("|")] for row in rows]
    body = []
    for index, row in enumerate(cells):
        if index == 0:
            continue
        if all(set(cell) <= set("-: ") for cell in row):
            continue
        body.append(row)
    return body


def test_every_config_field_has_a_row_with_a_source_level():
    rows = table_rows("配置字段 → 来源")
    documented = {row[0].strip("`") for row in rows}

    assert documented == config_fields()


def test_every_config_row_names_a_source_level_and_a_location():
    for row in table_rows("配置字段 → 来源"):
        assert len(row) >= 5, row
        assert row[2] in SOURCE_LEVELS, row
        assert row[3] not in {"", "—"}, row


def test_documented_default_values_match_the_code():
    from eegconformer_repro.config import ModelConfig, TrainingConfig

    for cls in (TrainingConfig, ModelConfig):
        for item in fields(cls):
            if item.default is MISSING or not isinstance(item.default, (int, float)):
                continue
            row = next(row for row in table_rows("配置字段 → 来源") if row[0].strip("`") == f"{cls.__name__}.{item.name}")
            numbers = [float(number) for number in re.findall(r"\d+\.?\d*(?:e-?\d+)?", row[1])]
            assert float(item.default) in numbers, (item.name, row[1])


def test_paper_versus_author_code_differences_are_listed_separately():
    rows = table_rows("论文与作者代码的差异")
    assert rows
    for row in rows:
        assert len(row) >= 3, row


def test_deviations_from_the_author_code_are_listed_separately():
    rows = table_rows("作者代码与我们的差异")
    assert rows
    for row in rows:
        assert len(row) >= 3, row


def test_doc_records_where_the_author_code_was_read():
    text = read_doc()
    assert "eeyhsong/EEG-Conformer" in text
    assert "conformer.py" in text


def test_preprocessing_settings_have_a_source_level():
    rows = {row[0]: row for row in table_rows("流程设置 → 来源")}

    for name in (
        "通道与采样",
        "GDF 读取与事件提取",
        "时间窗锚点与类别映射",
        "会话 2 标签来源",
        "伪迹试次",
        "NaN 兜底",
        "带通频段与阶数",
        "滤波器设计与实现",
        "标准化",
    ):
        row = rows[name]
        assert row[2] in SOURCE_LEVELS, row
        assert row[3] not in {"", "—"}, row
