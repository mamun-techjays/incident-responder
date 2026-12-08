"""Run settings read from the environment (ADR-0007), shared by the CLI and the UI.

- `RESPONDER_TRACE_DIR`: where run traces are written (default `traces`).
- `RESPONDER_LLM=fake`: run the offline scripted model instead of a configured model alias. Any
  other non-empty value is a config error.
- `RESPONDER_LANGFUSE=1` turns on the Langfuse export (ADR-0012); it then needs
  `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` (default
  `http://localhost:3000`, the local Docker stack in `deploy/langfuse/`). `0` or empty is off.

The edges load their env file first, so these can come from `.env`.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, SecretStr

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_models_config
from responder.errors import ConfigError
from responder.incident import ModelInfo
from responder.llm.client import LLMClient

DEFAULT_TRACE_DIR: Final = "traces"
FAKE_LLM: Final = "fake"
DEFAULT_LANGFUSE_URL: Final = "http://localhost:3000"


class LangfuseSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    public_key: str
    secret_key: SecretStr  # never printed: repr shows '**********'
    base_url: str


def langfuse_settings(environ: Mapping[str, str] | None = None) -> LangfuseSettings | None:
    """None unless `RESPONDER_LANGFUSE=1`; then the keys must be set."""
    env = os.environ if environ is None else environ
    switch = env.get("RESPONDER_LANGFUSE", "")
    if switch in ("", "0"):
        return None
    if switch != "1":
        raise ConfigError(f"RESPONDER_LANGFUSE must be 1, 0 or empty, not {switch!r}")
    missing = [k for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY") if not env.get(k)]
    if missing:
        raise ConfigError(f"RESPONDER_LANGFUSE=1 needs {' and '.join(missing)} (see .env.example)")
    return LangfuseSettings(
        public_key=env["LANGFUSE_PUBLIC_KEY"],
        secret_key=SecretStr(env["LANGFUSE_SECRET_KEY"]),
        base_url=env.get("LANGFUSE_BASE_URL") or DEFAULT_LANGFUSE_URL,
    )


def trace_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get("RESPONDER_TRACE_DIR") or DEFAULT_TRACE_DIR)


def offline(environ: Mapping[str, str] | None = None) -> bool:
    """True if `RESPONDER_LLM=fake` asks for the offline scripted model."""
    env = os.environ if environ is None else environ
    choice = env.get("RESPONDER_LLM", "")
    if choice and choice != FAKE_LLM:
        raise ConfigError(f"RESPONDER_LLM must be {FAKE_LLM!r} or empty, not {choice!r}")
    return choice == FAKE_LLM


def model_aliases(environ: Mapping[str, str] | None = None) -> list[str]:
    """The aliases a run may pick, the default first; offline, only the scripted model."""
    if offline(environ):
        return [SCRIPTED_MODEL.alias]
    config = load_models_config()
    return [config.default, *(alias for alias in config.models if alias != config.default)]


def open_model(
    alias: str | None, environ: Mapping[str, str] | None = None
) -> tuple[LLMClient, ModelInfo]:
    """The client for `alias` (None: the default) and what to record about it.

    Offline, the scripted model runs whatever the alias.
    """
    if offline(environ):
        return scripted_llm(), SCRIPTED_MODEL
    # Imported here: loading litellm takes a second, and only real model runs need it.
    from responder.llm.litellm_client import LiteLLMClient

    client = LiteLLMClient(alias, load_models_config())
    info = ModelInfo(
        alias=client.alias,
        model=client.config.model,
        reasoning_effort=client.config.reasoning_effort,
    )
    return client, info
