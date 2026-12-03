"""Configuration (SPEC §9): model aliases and agent settings, loaded into frozen models.

Nothing is read at import time; callers pass the file path. API keys never live here: they come
from the environment and only the LLM layer uses them.
"""

from pathlib import Path
from typing import Final, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from responder.errors import ConfigError

DEFAULT_MODELS_PATH: Final = Path("config/models.yaml")
DEFAULT_AGENT_PATH: Final = Path("config/agent.yaml")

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


class AgentConfig(_Config):
    budget: BudgetConfig
    verify: VerifyConfig
    context: ContextConfig


def load_models_config(path: Path = DEFAULT_MODELS_PATH) -> ModelsConfig:
    return _load(path, ModelsConfig)


def load_agent_config(path: Path = DEFAULT_AGENT_PATH) -> AgentConfig:
    return _load(path, AgentConfig)


def _load[C: _Config](path: Path, model: type[C]) -> C:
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
