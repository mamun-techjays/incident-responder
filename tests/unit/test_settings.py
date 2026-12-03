"""Run settings from the environment, shared by the CLI and the UI (ADR-0007)."""

from pathlib import Path

import pytest

from responder.agent.scripted import SCRIPTED_MODEL
from responder.config import load_models_config
from responder.errors import ConfigError
from responder.llm.fake import FakeLLM
from responder.settings import DEFAULT_TRACE_DIR, model_aliases, offline, open_model, trace_dir


def test_trace_dir_defaults_to_traces() -> None:
    assert trace_dir({}) == Path(DEFAULT_TRACE_DIR)
    assert trace_dir({"RESPONDER_TRACE_DIR": ""}) == Path(DEFAULT_TRACE_DIR)
    assert trace_dir({"RESPONDER_TRACE_DIR": "/x/y"}) == Path("/x/y")


def test_offline_only_for_fake() -> None:
    assert offline({"RESPONDER_LLM": "fake"})
    assert not offline({})
    assert not offline({"RESPONDER_LLM": ""})
    with pytest.raises(ConfigError, match="RESPONDER_LLM"):
        offline({"RESPONDER_LLM": "real"})


def test_model_aliases_put_the_default_first() -> None:
    config = load_models_config()

    aliases = model_aliases({})

    assert aliases[0] == config.default
    assert sorted(aliases) == sorted(config.models)


def test_offline_offers_only_the_scripted_model() -> None:
    assert model_aliases({"RESPONDER_LLM": "fake"}) == [SCRIPTED_MODEL.alias]


def test_open_model_offline_is_the_scripted_model_whatever_the_alias() -> None:
    llm, info = open_model("primary", {"RESPONDER_LLM": "fake"})

    assert isinstance(llm, FakeLLM)
    assert info == SCRIPTED_MODEL


def test_open_model_uses_the_configured_alias() -> None:
    config = load_models_config()

    _, info = open_model(None, {})

    assert info.alias == config.default
    assert info.model == config.models[config.default].model
    assert info.reasoning_effort == config.models[config.default].reasoning_effort


def test_open_model_rejects_an_unknown_alias() -> None:
    with pytest.raises(ConfigError, match="nope"):
        open_model("nope", {})
