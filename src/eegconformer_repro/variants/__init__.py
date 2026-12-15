import importlib.util
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from hashlib import sha1, sha256
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from torch import nn

from eegconformer_repro.config import ModelConfig, TrainingConfig
from eegconformer_repro.frozen import VARIANT_RESERVED_FIELDS

VARIANTS_DIR = Path(__file__).resolve().parent
VARIANTS_ENV = "EEGCONFORMER_VARIANTS_DIR"
HOOK_NAMES = ("optimizer", "loss", "scheduler", "augment")
STATUSES = ("active", "negative")
Claim = Literal["accurate", "lighter", "cheaper"]
CLAIMS: tuple[Claim, ...] = ("accurate", "lighter", "cheaper")
DEFAULT_CLAIM: Claim = "accurate"
CONFIG_HOOKS_KEY = "hooks"
RESERVED_FIELDS = VARIANT_RESERVED_FIELDS
MODEL_FIELDS = frozenset(item.name for item in fields(ModelConfig))
TRAINING_FIELDS = frozenset(item.name for item in fields(TrainingConfig))

_MODULES: dict[Path, ModuleType] = {}


class VariantError(ValueError):
    pass


@dataclass(frozen=True)
class Variant:
    name: str
    status: str
    claim: Claim
    claim_declared: bool
    configs: dict[str, dict]
    build: Callable[[ModelConfig], nn.Module]
    hooks: tuple[str, ...]
    ledger: dict | None
    module: ModuleType

    def digest(self) -> str:
        path = getattr(self.module, "__file__", None)
        if path is None:
            return ""
        return sha256(Path(path).read_bytes()).hexdigest()

    def config_entry(self, config_name: str) -> dict:
        return self.configs.get(config_name, {})

    def resolve_config_name(self, requested: str | None) -> str:
        if requested is not None:
            if requested not in self.configs:
                raise VariantError(
                    f"变体 {self.name} 没有配置 {requested}，"
                    f"可选：{', '.join(sorted(self.configs)) or '（无）'}"
                )
            return requested
        if not self.configs:
            return "default"
        if len(self.configs) > 1:
            raise VariantError(
                f"变体 {self.name} 声明了 {len(self.configs)} 个配置，最多 1 个；请用 --config 指定"
            )
        return next(iter(self.configs))

    def hook(self, hook_name: str) -> Callable[..., Any] | None:
        if hook_name not in self.hooks:
            return None
        return getattr(self.module, hook_name)

    def hook_options(self, config_name: str) -> dict:
        return dict(self.config_entry(config_name).get(CONFIG_HOOKS_KEY, {}))

    def enabled_hooks(self, config_name: str) -> dict[str, dict | None]:
        options = self.hook_options(config_name)
        return {name: options.get(name) for name in self.hooks}

    def apply(self, config: TrainingConfig) -> TrainingConfig:
        entry = self.config_entry(config.config_name)
        model_overrides = {
            key: value
            for key, value in entry.items()
            if key != CONFIG_HOOKS_KEY and key in MODEL_FIELDS
        }
        training_overrides = {
            key: value
            for key, value in entry.items()
            if key != CONFIG_HOOKS_KEY and key in TRAINING_FIELDS
        }
        applied = replace(config, **training_overrides)
        return replace(applied, model=replace(applied.model, **model_overrides))


def discover(directory: Path | None = None) -> dict[str, Path]:
    root = _directory(directory)
    found: dict[str, Path] = {}
    for path in sorted(root.glob("*.py")):
        if path.name == "__init__.py":
            continue
        found[path.stem] = path
    return found


def resolve_variant(slug: str, directory: Path | None = None) -> Variant:
    available = discover(directory)
    path = available.get(slug)
    if path is None:
        raise VariantError(
            f"未知变体 {slug}，可选：{', '.join(sorted(available)) or '（无）'}"
        )
    return load_variant(path)


def load_variant(path: Path) -> Variant:
    path = Path(path)
    module = _load_module(path)
    name = getattr(module, "NAME", None)
    if name != path.stem:
        raise VariantError(f"变体 {path.name} 的 NAME 是 {name!r}，必须与文件名 {path.stem!r} 一致")
    status = getattr(module, "STATUS", None)
    if status not in STATUSES:
        raise VariantError(f"变体 {name} 的 STATUS 是 {status!r}，只能是 {STATUSES} 之一")
    claim = getattr(module, "CLAIM", DEFAULT_CLAIM)
    if claim not in CLAIMS:
        raise VariantError(
            f"变体 {name} 的 CLAIM 是 {claim!r}，只能是 {', '.join(CLAIMS)} 之一"
        )
    build = getattr(module, "build", None)
    if not callable(build):
        raise VariantError(f"变体 {name} 缺少可调用的 build")
    declared = _hooks(module, name)
    configs = getattr(module, "CONFIGS", None)
    if not isinstance(configs, dict):
        raise VariantError(f"变体 {name} 的 CONFIGS 必须是 dict，当前是 {type(configs).__name__}")
    if len(configs) > 1:
        raise VariantError(f"变体 {name} 声明了 {len(configs)} 个配置，最多 1 个")
    for config_name, entry in configs.items():
        if not isinstance(config_name, str) or not isinstance(entry, dict):
            raise VariantError(f"变体 {name} 的 CONFIGS 必须是 配置名 → dict")
        _validate_entry(name, config_name, entry)
        undeclared = set(entry.get(CONFIG_HOOKS_KEY, {})) - set(declared)
        if undeclared:
            raise VariantError(
                f"变体 {name} 的 {config_name}.hooks 声明了 {', '.join(sorted(undeclared))}，"
                "但 HOOKS 里没有它，这些超参不会生效"
            )
    _reject_module_attributes(module, name)
    ledger = getattr(module, "LEDGER", None)
    if ledger is not None and not isinstance(ledger, dict):
        raise VariantError(f"变体 {name} 的 LEDGER 必须是 dict 或缺省")
    return Variant(
        name=name,
        status=status,
        claim=claim,
        claim_declared=hasattr(module, "CLAIM"),
        configs=dict(configs),
        build=build,
        hooks=declared,
        ledger=None if ledger is None else dict(ledger),
        module=module,
    )


def _directory(directory: Path | None) -> Path:
    if directory is not None:
        return Path(directory)
    override = os.environ.get(VARIANTS_ENV)
    return VARIANTS_DIR if not override else Path(override)


def _hooks(module: ModuleType, name: str) -> tuple[str, ...]:
    hooks = getattr(module, "HOOKS", ())
    if isinstance(hooks, str) or not isinstance(hooks, (tuple, list)):
        raise VariantError(f"变体 {name} 的 HOOKS 必须是钩子名序列")
    declared = tuple(hooks)
    for hook_name in declared:
        if hook_name not in HOOK_NAMES:
            raise VariantError(
                f"变体 {name} 声明了未知钩子 {hook_name}，可选：{', '.join(HOOK_NAMES)}"
            )
        if not callable(getattr(module, hook_name, None)):
            raise VariantError(f"变体 {name} 的 HOOKS 声明了 {hook_name}，但没有同名可调用属性")
    return declared


def _reject_module_attributes(module: ModuleType, name: str) -> None:
    for attribute, value in vars(module).items():
        if isinstance(value, nn.Module):
            raise VariantError(
                f"变体 {name} 暴露了 nn.Module 属性 {attribute}；"
                "账本只统计 build 返回的模块，钩子不得另持模块"
            )


def _validate_entry(name: str, config_name: str, entry: dict) -> None:
    for key, value in entry.items():
        if key == CONFIG_HOOKS_KEY:
            if not isinstance(value, dict):
                raise VariantError(f"变体 {name} 的 {config_name}.hooks 必须是 dict")
            for hook_name in value:
                if hook_name not in HOOK_NAMES:
                    raise VariantError(
                        f"变体 {name} 的 {config_name}.hooks 含未知钩子 {hook_name}，"
                        f"可选：{', '.join(HOOK_NAMES)}"
                    )
            continue
        if key in RESERVED_FIELDS:
            raise VariantError(
                f"变体 {name} 的 {config_name} 试图覆盖 {key}，"
                "它是运行参数或冻结字段，不由变体声明"
            )
        if key not in MODEL_FIELDS and key not in TRAINING_FIELDS:
            raise VariantError(
                f"变体 {name} 的 {config_name} 含未知字段 {key}，"
                "不在 ModelConfig / TrainingConfig 里"
            )


def _load_module(path: Path) -> ModuleType:
    resolved = path.resolve()
    cached = _MODULES.get(resolved)
    if cached is not None:
        return cached
    module_name = f"eegconformer_variant_{sha1(str(resolved).encode()).hexdigest()[:12]}"
    specification = importlib.util.spec_from_file_location(module_name, resolved)
    if specification is None or specification.loader is None:
        raise VariantError(f"无法从 {resolved} 加载变体")
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    try:
        specification.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    _MODULES[resolved] = module
    return module
