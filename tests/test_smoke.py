import io
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import eegconformer_repro
from eegconformer_repro.cli import build_parser, main
from eegconformer_repro.environment import Environment, format_environment

BASE_ENVIRONMENT = Environment(
    python="3.11.18",
    torch="2.11.0+cu126",
    cuda_build=None,
    gpus=(),
    braindecode="2.1.0",
    mne="1.30.0",
    cpu="Intel64 Family 6 Model 154",
)


def test_cli_entry_is_instantiable_with_env_command():
    parser = build_parser()
    assert parser.prog == "eegconformer-repro"
    assert parser.parse_args(["env"]).command == "env"


def test_env_command_prints_runtime_versions():
    output = io.StringIO()
    assert main(["env"], output) == 0
    python, torch, cuda, braindecode, mne = output.getvalue().splitlines()
    assert re.fullmatch(r"python 3\.11\.\d+", python)
    assert re.fullmatch(r"torch \d+\.\d+\.\d+\+cu\d+", torch)
    assert re.fullmatch(r"cuda (\d+\.\d+ available, .+|unavailable)", cuda)
    assert re.fullmatch(r"braindecode \d+\.\d+\.\d+", braindecode)
    assert re.fullmatch(r"mne \d+\.\d+\.\d+", mne)


def test_format_environment_without_gpu():
    assert format_environment(BASE_ENVIRONMENT).splitlines()[2] == "cuda unavailable"


def test_format_environment_with_gpus():
    env = replace(BASE_ENVIRONMENT, cuda_build="12.6", gpus=("NVIDIA GeForce RTX 3050 Laptop GPU",))
    lines = format_environment(env).splitlines()
    assert lines == [
        "python 3.11.18",
        "torch 2.11.0+cu126",
        "cuda 12.6 available, NVIDIA GeForce RTX 3050 Laptop GPU",
        "braindecode 2.1.0",
        "mne 1.30.0",
    ]


def test_module_entry_runs_the_same_cli(tmp_path):
    finished = subprocess.run(
        [sys.executable, "-m", "eegconformer_repro", "env"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )

    assert finished.returncode == 0
    assert finished.stdout.splitlines()[0].startswith("python ")
