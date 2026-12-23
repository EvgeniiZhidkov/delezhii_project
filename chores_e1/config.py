"""Explicit experiment settings, independent of notebook globals."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}: ожидается положительное целое")


@dataclass(frozen=True)
class Setting:
    n_agents: int = 3
    n_items: int = 6

    def __post_init__(self):
        positive_int(self.n_agents, "n_agents")
        positive_int(self.n_items, "n_items")

    @property
    def label(self):
        return f"{self.n_agents}×{self.n_items}"

    @property
    def allocations(self):
        return self.n_agents ** self.n_items


@dataclass(frozen=True)
class ReferenceConfig:
    max_allocations: int = 10_000
    chunk_size: int = 2048

    def __post_init__(self):
        positive_int(self.max_allocations, "max_allocations")
        positive_int(self.chunk_size, "chunk_size")


@dataclass(frozen=True)
class ModelConfig:
    label: str = "Codex"
    model: str | None = None
    reasoning_effort: str | None = None
    timeout: float = 180.0
    backend: str = "codex"
    max_tokens: int | None = None
    json_mode: bool = False

    def __post_init__(self):
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Задайте непустую метку модели")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("model: непустое имя модели либо None")
        if self.backend not in ("codex", "api"):
            raise ValueError("backend должен быть codex или api")
        if self.backend == "api" and self.model is None:
            raise ValueError("Укажите имя модели DeepSeek для backend='api'")
        if self.reasoning_effort not in {None, "minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError("Неизвестный reasoning_effort")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout должен быть положительным и конечным")
        if not isinstance(self.json_mode, bool) or (self.json_mode and self.backend != "api"):
            raise ValueError("json_mode — логический параметр DeepSeek API")
        if self.max_tokens is not None:
            if self.backend != "api":
                raise ValueError("max_tokens поддерживается только для DeepSeek API")
            positive_int(self.max_tokens, "max_tokens")
            if self.max_tokens > 393_216:
                raise ValueError("max_tokens не может превышать 393216")


@dataclass(frozen=True)
class ExperimentConfig:
    settings: tuple[Setting, ...] = (Setting(),)
    n_base: int = 5
    seed: int = 20261109
    paper_lambda: int = 20
    ratios: tuple[int, ...] = (2, 5, 10)
    groups: tuple[str, ...] = ("paper", "uniform", "r=2", "r=5", "r=10")
    repeats: int = 1
    row_total: float = 100.0
    atol: float = 1e-9
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    models: tuple[ModelConfig, ...] = ()  # no model calls by default
    output_dir: str = "runs"
    prompt_variants: tuple[str, ...] = ("ef1_welfare",)
    jobs: int = 1
    explain_deviations: bool = False
    explanation_limit: int | None = 5
    retry_max_tokens: int | None = None
    kinds: tuple[str, ...] = ("goods", "chores")
    api_budget_cny: float | None = None
    api_input_cny_per_million: float = 2.0
    api_output_cny_per_million: float = 8.0
    api_input_limit: int = 4096
    explanation_input_limit: int = 8192
    explanation_max_tokens: int | None = None

    def __post_init__(self):
        positive_int(self.n_base, "n_base")
        positive_int(self.repeats, "repeats")
        positive_int(self.jobs, "jobs")
        for field in ("api_input_limit", "explanation_input_limit"):
            positive_int(getattr(self, field), field)
        for field in ("api_input_cny_per_million", "api_output_cny_per_million", "api_budget_cny"):
            value = getattr(self, field)
            if field == "api_budget_cny" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field} должен быть положительным и конечным")
        if self.api_budget_cny is not None and any(m.backend == "api" and m.max_tokens is None for m in self.models):
            raise ValueError("Для контроля расходов задайте max_tokens для всех моделей API")
        if self.explanation_max_tokens is not None:
            positive_int(self.explanation_max_tokens, "explanation_max_tokens")
            if self.explanation_max_tokens > 393216:
                raise ValueError("explanation_max_tokens не может превышать 393216")
        if self.explanation_limit is not None:
            positive_int(self.explanation_limit, "explanation_limit")
        if self.retry_max_tokens is not None:
            positive_int(self.retry_max_tokens, "retry_max_tokens")
            if self.retry_max_tokens > 393216 or any(
                m.backend == "api" and self.retry_max_tokens <= (m.max_tokens or 65536)
                for m in self.models
            ):
                raise ValueError("retry_max_tokens должен превышать исходный лимит и быть не больше 393216")
        if type(self.explain_deviations) is not bool:
            raise ValueError("explain_deviations: ожидается логическое значение")
        kinds = self.kinds
        if (not isinstance(kinds, (tuple, list)) or not kinds
                or any(kind not in ("goods", "chores") for kind in kinds)
                or len(set(kinds)) != len(kinds)):
            raise ValueError("kinds: выберите разные постановки из goods и chores")
        object.__setattr__(self, "kinds", tuple(kinds))
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed: неотрицательное целое")
        if type(self.paper_lambda) is not int or not 0 <= self.paper_lambda < 50:
            raise ValueError("paper_lambda: целое от 0 до 49")
        if not self.settings or any(not isinstance(s, Setting) for s in self.settings):
            raise ValueError("settings: непустой набор Setting")
        if len(set(self.settings)) != len(self.settings):
            raise ValueError("settings содержат повторы")
        if any(type(r) is not int or r <= 1 for r in self.ratios) or tuple(sorted(set(self.ratios))) != tuple(self.ratios):
            raise ValueError("ratios: разные целые > 1 по возрастанию")
        allowed = {"paper", "uniform", "no_ef", "no_efx", *(f"r={r}" for r in self.ratios)}
        if not self.groups or any(g not in allowed for g in self.groups) or len(set(self.groups)) != len(self.groups):
            raise ValueError("groups: непустой набор разных групп из paper, uniform, no_ef, no_efx и ratios")
        if "no_ef" in self.groups and any(setting.n_agents < 2 for setting in self.settings):
            raise ValueError("Группа no_ef требует хотя бы двух участников")
        if "no_efx" in self.groups:
            from .data import no_efx_chore_counts
            if any(s.n_agents < 4 or s.n_items != sum(no_efx_chore_counts(s.n_agents)) for s in self.settings):
                raise ValueError("Группа no_efx требует n ≥ 4 и m = n + 1 + 4⌈n/2⌉")
        if not math.isfinite(self.row_total) or self.row_total <= 0:
            raise ValueError("row_total: положительное конечное число")
        if not math.isfinite(self.atol) or not 0 < self.atol <= 1e-6:
            raise ValueError("atol: число в (0, 1e-6]")
        from .prompts import PROMPT_VARIANTS, model_method
        from .reference import ALGORITHM_LABELS
        variants = self.prompt_variants
        if (not isinstance(variants, (tuple, list)) or not variants
                or any(not isinstance(v, str) or v not in PROMPT_VARIANTS for v in variants)
                or len(set(variants)) != len(variants)):
            raise ValueError(f"prompt_variants: выберите разные варианты из {', '.join(PROMPT_VARIANTS)}")
        object.__setattr__(self, "prompt_variants", tuple(variants))
        labels = [m.label for m in self.models]
        reserved = {"Точный ориентир", "Эвристика", *ALGORITHM_LABELS}
        methods = [model_method(label, variant, self.prompt_variants)
                   for label in labels for variant in self.prompt_variants]
        if (len(set(labels)) != len(labels) or set(labels) & reserved
                or len(set(methods)) != len(methods) or set(methods) & reserved):
            raise ValueError("Метки моделей должны различаться с метками алгоритмов")

    def record(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, record):
        data = dict(record)
        if "settings" in data:
            data["settings"] = tuple(Setting(**s) for s in data["settings"])
        if "reference" in data:
            # Old journals also stored settings for the removed solver.
            data["reference"] = ReferenceConfig(**{
                key: data["reference"][key]
                for key in ("max_allocations", "chunk_size") if key in data["reference"]
            })
        if "models" in data:
            data["models"] = tuple(ModelConfig(**m) for m in data["models"])
        for key in ("groups", "ratios", "prompt_variants"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path):
        import json
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
