"""Config loading and validation (T1.4, SPEC §9)."""

from pathlib import Path

import pytest

from responder.config import load_agent_config, load_env_file, load_models_config
from responder.errors import ConfigError

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "config" / "models.yaml"
AGENT = REPO / "config" / "agent.yaml"


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_repo_models_config_loads() -> None:
    config = load_models_config(MODELS)

    assert config.default == "primary"
    assert config.resolve().model == "gemini/gemini-3.8-flash"
    assert {alias: m.model for alias, m in config.models.items()} == {
        "primary": "gemini/gemini-3.8-flash",
        "small": "gemini/gemini-3.5-flash-lite",
        "large": "gemini/gemini-4-carbon",
    }
    assert all(m.reasoning_effort == "low" for m in config.models.values())  # ADR-0005


def test_resolve_unknown_alias_lists_the_known_ones() -> None:
    config = load_models_config(MODELS)

    with pytest.raises(ConfigError, match="primary"):
        config.resolve("huge")


def test_temperature_is_rejected(tmp_path: Path) -> None:
    """ADR-0005: no temperature is sent, so the config may not set one."""
    text = (
        "default: a\n"
        "models:\n"
        "  a: {model: openai/x, temperature: 0, price_in_per_mtok: 1, price_out_per_mtok: 1}\n"
    )

    with pytest.raises(ConfigError, match="temperature"):
        load_models_config(_write(tmp_path, text))


ALIAS = "{model: openai/x, price_in_per_mtok: 1, price_out_per_mtok: 1}"


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        (f"default: b\nmodels:\n  a: {ALIAS}\n", "default"),
        (
            "default: a\nmodels:\n  a: {model: openai/x, price_in_per_mtok: -1, "
            "price_out_per_mtok: 1}\n",
            "price_in_per_mtok",
        ),
        (
            "default: a\nmodels:\n  a: {model: gpt-x, price_in_per_mtok: 1, "
            "price_out_per_mtok: 1}\n",
            "model",
        ),
        (
            "default: a\nmodels:\n  a: {model: openai/x, reasoning_effort: extreme, "
            "price_in_per_mtok: 1, price_out_per_mtok: 1}\n",
            "reasoning_effort",
        ),
        ("default: a\nmodels: {}\n", "models"),
        ("- just\n- a list\n", "mapping"),
    ],
    ids=[
        "default-missing",
        "negative-price",
        "no-provider",
        "bad-effort",
        "no-models",
        "not-mapping",
    ],
)
def test_invalid_models_config_is_a_config_error(tmp_path: Path, text: str, needle: str) -> None:
    with pytest.raises(ConfigError, match=needle):
        load_models_config(_write(tmp_path, text))


def test_missing_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_models_config(tmp_path / "nope.yaml")


def test_repo_agent_config_loads() -> None:
    config = load_agent_config(AGENT)

    assert config.budget.max_tool_calls == 12
    assert config.budget.max_llm_calls == 20
    assert config.budget.max_tokens == 60_000
    assert config.budget.max_fix_attempts == 2
    assert config.budget.max_cost_usd == 0.50
    assert (config.verify.wait_min, config.verify.window_min) == (5, 5)
    assert config.context.max_tokens_per_tool_result == 1500


def test_invalid_agent_config_is_a_config_error(tmp_path: Path) -> None:
    text = AGENT.read_text().replace("max_tool_calls: 12", "max_tool_calls: 0")

    with pytest.raises(ConfigError, match="max_tool_calls"):
        load_agent_config(_write(tmp_path, text))


# --- .env loading (T1.6) -------------------------------------------------------------------------


def test_env_file_sets_only_variables_that_are_not_already_set(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "\n"
        "OPENAI_API_KEY=sk-test-1\n"
        "export GEMINI_API_KEY='g-test'\n"
        'RESPONDER_TRACE_DIR="traces dir"\n'
        "EMPTY=\n"
        "ALREADY=from-file\n"
    )
    environ = {"ALREADY": "from-shell"}

    loaded = load_env_file(env_file, environ)

    assert loaded == ["OPENAI_API_KEY", "GEMINI_API_KEY", "RESPONDER_TRACE_DIR", "EMPTY"]
    assert environ == {
        "ALREADY": "from-shell",
        "OPENAI_API_KEY": "sk-test-1",
        "GEMINI_API_KEY": "g-test",
        "RESPONDER_TRACE_DIR": "traces dir",
        "EMPTY": "",
    }


def test_a_missing_env_file_is_fine(tmp_path: Path) -> None:
    environ: dict[str, str] = {}

    assert load_env_file(tmp_path / "absent.env", environ) == []
    assert environ == {}


@pytest.mark.parametrize("line", ["not a pair", "1BAD=x", "SPACE KEY=x", "=value"])
def test_a_bad_env_line_names_the_line_but_never_echoes_it(tmp_path: Path, line: str) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"GOOD=1\n{line}\n")
    environ: dict[str, str] = {}

    with pytest.raises(ConfigError) as raised:
        load_env_file(env_file, environ)

    assert ":2:" in str(raised.value)
    assert line not in str(raised.value)
    assert environ == {}  # nothing is applied from a broken file
