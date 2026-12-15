import csv
from dataclasses import dataclass
from pathlib import Path

from eegconformer_repro.bciciv2a import SUBJECTS

TABLE2_FILE = Path("docs/paper/bci-iv-2a-table2.csv")
REPRODUCTION_TARGET = "Conformer"


@dataclass(frozen=True)
class PaperReference:
    method: str
    table: str
    page: int
    accuracy_percent: dict[str, float]
    average_percent: float
    kappa: float

    @property
    def location(self) -> str:
        return f"Table {self.table}，p.{self.page}，{self.method} 行"


def read_reference(path: Path, method: str = REPRODUCTION_TARGET) -> PaperReference:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = {row["method"]: row for row in csv.DictReader(stream)}
    if method not in rows:
        raise ValueError(f"{path} 里没有「{method}」这一行，可选：{', '.join(rows)}")
    row = rows[method]
    return PaperReference(
        method=method,
        table=row["table"],
        page=int(row["page"]),
        accuracy_percent={subject: float(row[subject]) for subject in SUBJECTS},
        average_percent=float(row["average"]),
        kappa=float(row["kappa"]),
    )
