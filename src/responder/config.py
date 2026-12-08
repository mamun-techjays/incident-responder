"""Configuration (SPEC §9): model aliases and agent settings, loaded into frozen models.

Nothing is read at import time; callers pass the file path. API keys never live here: they come
from the environment and only the LLM layer uses them.
"""

import os
import re
from collections.abc import MutableMapping
from pathlib import Path
from typing import Final, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from responder.errors import ConfigError

DEFAULT_MODELS_PATH: Final = Path("config/models.yaml")
DEFAULT_AGENT_PATH: Final = Path("config/agent.yaml")
DEFAULT_ENV_PATH: Final = Path(".env")

_ENV_LINE: Final = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)")

ReasoningEffort = Literal["minimal", "low", "medium", "high"]


class _Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelConfig(_Config):
    """One alias. There is deliberately no temperature (ADR-0005)."""

    model: str = Field(pattern=r"^[a-z0-9_-]+/\S+$")  # LiteLLM string: <provider>/<model id>
    reasoning_effort: ReasoningEffort | None = None
    structured_output: Literal["json_schema", "json_object"] = "json_schema"
    price_in_per_mtok: float = Field(ge=0)
    price_out_per_mtok: float = Field(ge=0)


class ModelsConfig(_Config):
    default: str
    models: dict[str, ModelConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _default_exists(self) -> Self:
        if self.default not in self.models:
            raise ValueError(f"default alias {self.default!r} is not one of {sorted(self.models)}")
        return self

    def resolve(self, alias: str | None = None) -> ModelConfig:
        name = alias or self.default
        if name not in self.models:
            raise ConfigError(f"unknown model alias {name!r}; known: {', '.join(self.models)}")
        return self.models[name]


class BudgetConfig(_Config):
    max_tool_calls: int = Field(ge=1)
    max_llm_calls: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    max_fix_attempts: int = Field(ge=0)
    max_cost_usd: float = Field(gt=0)


class VerifyConfig(_Config):
    wait_min: int = Field(ge=1)
    window_min: int = Field(ge=1)


class ContextConfig(_Config):
    max_tokens_per_tool_result: int = Field(ge=100)
    max_history_tokens: int = Field(default=12_000, ge=1_000)  # T2.4: superseded results shrink


class AgentConfig(_Config):
    budget: BudgetConfig
    verify: VerifyConfig
    context: ContextConfig


def load_models_config(path: Path = DEFAULT_MODELS_PATH) -> ModelsConfig:
    return load_yaml(path, ModelsConfig)


def load_agent_config(path: Path = DEFAULT_AGENT_PATH) -> AgentConfig:
    return load_yaml(path, AgentConfig)


def load_yaml[M: BaseModel](path: Path, model: type[M]) -> M:
    """A YAML file validated as `model`. Any problem is a `ConfigError` naming the file."""
    try:
        raw = yaml.safe_load(path.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML ({exc})") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors(include_url=False, include_input=False)
        )
        raise ConfigError(f"{path}: {problems}") from exc


def load_env_file(
    path: Path = DEFAULT_ENV_PATH, environ: MutableMapping[str, str] | None = None
) -> list[str]:
    """Put `KEY=VALUE` lines from an env file into the environment; return the names set.

    Variables already set win, so the shell can override the file. A missing file is fine. Lines
    may start with `export `; blank lines and `#` comments are skipped; one pair of matching
    quotes around a value is removed. There are no inline comments or escapes. A bad line raises
    `ConfigError` naming its number but never its text, which may hold a key. Nothing is applied
    from a file with a bad line, and values are never logged.
    """
    target = os.environ if environ is None else environ
    if not path.is_file():
        return []
    pairs: list[tuple[str, str]] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENV_LINE.fullmatch(line)
        if match is None:
            raise ConfigError(f"{path}:{number}: not a KEY=VALUE line")
        key, value = match[1], match[2].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        pairs.append((key, value))
    loaded = []
    for key, value in pairs:
        if key not in target:
            target[key] = value
            loaded.append(key)
    return loaded
