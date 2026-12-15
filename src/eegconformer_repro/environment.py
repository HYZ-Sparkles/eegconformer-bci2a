import platform
from dataclasses import dataclass
from importlib.metadata import version

import torch


@dataclass(frozen=True)
class Environment:
    python: str
    torch: str
    cuda_build: str | None
    gpus: tuple[str, ...]
    braindecode: str
    mne: str
    cpu: str


def current_environment() -> Environment:
    available = torch.cuda.is_available()
    return Environment(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda_build=torch.version.cuda if available else None,
        gpus=tuple(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())) if available else (),
        braindecode=version("braindecode"),
        mne=version("mne"),
        cpu=platform.processor() or platform.machine(),
    )


def format_environment(env: Environment) -> str:
    cuda = f"cuda {env.cuda_build} available, {', '.join(env.gpus)}" if env.gpus else "cuda unavailable"
    return "\n".join(
        [
            f"python {env.python}",
            f"torch {env.torch}",
            cuda,
            f"braindecode {env.braindecode}",
            f"mne {env.mne}",
        ]
    )
