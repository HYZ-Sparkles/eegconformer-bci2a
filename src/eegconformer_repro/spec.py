import subprocess
from pathlib import Path

SPEC_VERSION = "improve-spec v1"
SPEC_FILE = Path("docs") / "adr" / "0002-judgement-thresholds.md"
UNKNOWN = "unknown"


def repo_root() -> Path | None:
    root = _git(["rev-parse", "--show-toplevel"], None)
    return None if root is None else Path(root)


def spec_commit() -> str:
    root_path = repo_root()
    if root_path is None:
        return UNKNOWN
    if not (root_path / SPEC_FILE).is_file():
        return UNKNOWN
    commit = _git(["log", "-1", "--format=%h", "--", SPEC_FILE.as_posix()], root_path)
    return UNKNOWN if commit is None else commit


def _git(arguments: list[str], cwd: Path | None) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    text = completed.stdout.strip()
    return text or None
