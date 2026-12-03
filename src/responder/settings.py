"""Run settings read from the environment (ADR-0007), shared by the CLI and the UI.

- `RESPONDER_TRACE_DIR`: where run traces are written (default `traces`).
- `RESPONDER_LLM=fake`: run the offline scripted model instead of a configured model alias. Any
  other non-empty value is a config error.

The edges load their env file first, so these can come from `.env`.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_models_config
from responder.errors import ConfigError
from responder.incident import ModelInfo
from responder.llm.client import LLMClient

DEFAULT_TRACE_DIR: Final = "traces"
FAKE_LLM: Final = "fake"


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
