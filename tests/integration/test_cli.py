"""The `responder` CLI (T1.6, SPEC §10), offline: the scripted model via `RESPONDER_LLM=fake`.

Every invocation passes `--env-file` pointing at a test file, so the real `.env` is never read.
"""

from pathlib import Path

import pytest
from click.testing import Result
from typer.testing import CliRunner

from responder import cli, settings
from responder.cli import app, printable
from responder.config import BudgetConfig, load_agent_config
from responder.llm.fake import FakeLLM
from responder.observability.trace import read_trace
from responder.sim.generator import generate
from responder.types import FaultType

pytestmark = pytest.mark.integration

RUN = ["run", "--seed", "7", "--fault", "bad_config_deploy", "--difficulty", "medium"]
SCENARIO = generate(7, FaultType.BAD_CONFIG_DEPLOY, "medium")[1]
CULPRIT = SCENARIO.ground_truth.culprit_ref or ""


def _invoke(
    tmp_path: Path, *args: str, llm: str | None = "fake", env_file_text: str = ""
) -> Result:
    env_file = tmp_path / "test.env"
    env_file.write_text(env_file_text)
    env = {"RESPONDER_LLM": llm, "RESPONDER_TRACE_DIR": str(tmp_path / "traces")}
    if "RESPONDER_TRACE_DIR" in env_file_text:
        env["RESPONDER_TRACE_DIR"] = None  # let the env file set it
    return CliRunner().invoke(app, ["--env-file", str(env_file), *args], env=env)


def _trace_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.jsonl"))


# --- sim --------------------------------------------------------------------------------------


def test_sim_list_shows_faults_and_difficulties(tmp_path: Path) -> None:
    result = _invoke(tmp_path, "sim", "list")

    assert result.exit_code == 0, result.output
    assert "bad_config_deploy" in result.output
    lines = result.output.splitlines()
    for fault in ("bad_config_deploy", "memory_leak", "missing_index"):
        assert any(fault in line and "supported" in line for line in lines), fault
    assert any("expired_cert" in line and "planned" in line for line in lines)
    assert "easy" in result.output and "medium" in result.output


def test_sim_show_hides_the_answer_unless_asked(tmp_path: Path) -> None:
    args = ["sim", "show", "--seed", "7", "--fault", "bad_config_deploy", "--difficulty", "medium"]

    hidden = _invoke(tmp_path, *args)
    shown = _invoke(tmp_path, *args, "--truth")

    assert hidden.exit_code == 0 and shown.exit_code == 0
    assert SCENARIO.alert.title in hidden.output
    assert "Ground truth" not in hidden.output
    assert "Ground truth" in shown.output and "rollback_deploy" in shown.output
    assert all(herring in shown.output for herring in SCENARIO.red_herrings)


# --- run --------------------------------------------------------------------------------------


def test_run_prints_a_cited_diagnosis_and_writes_a_trace(tmp_path: Path) -> None:
    result = _invoke(tmp_path, *RUN, "--model", "primary")

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Diagnosis: bad_config_deploy in api" in out
    assert "Evidence" in out and "tc_" in out
    assert "db.pool.max_connections: 100 -> 5" in out  # what a citation points at
    assert f'rollback_deploy {{"deploy_id": "{CULPRIT}"}}' in out
    assert "not applied" in out
    traces = _trace_files(tmp_path / "traces")
    assert len(traces) == 1 and str(traces[0]) in out
    assert read_trace(traces[0])[-1].type == "run_end"


def test_run_reads_settings_from_the_env_file(tmp_path: Path) -> None:
    elsewhere = tmp_path / "from-env-file"

    result = _invoke(tmp_path, *RUN, env_file_text=f"RESPONDER_TRACE_DIR={elsewhere}\n")

    assert result.exit_code == 0, result.output
    assert len(_trace_files(elsewhere)) == 1


def test_approval_flag_is_accepted_but_unused_before_m2(tmp_path: Path) -> None:
    result = _invoke(tmp_path, *RUN, "--approve", "auto")

    assert result.exit_code == 0, result.output
    assert "approval is not used" in result.output


def test_unknown_model_alias_is_a_usage_error(tmp_path: Path) -> None:
    result = _invoke(tmp_path, *RUN, "--model", "nope", llm=None)

    assert result.exit_code == 2
    assert "nope" in result.output
    assert _trace_files(tmp_path / "traces") == []


def test_unsupported_difficulty_is_a_usage_error(tmp_path: Path) -> None:
    result = _invoke(
        tmp_path, "run", "--seed", "7", "--fault", "bad_config_deploy", "--difficulty", "hard"
    )

    assert result.exit_code == 2
    assert "hard" in result.output


def test_a_failed_model_call_prints_one_line_and_no_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "scripted_llm", lambda: FakeLLM([], alias="fake"))

    result = _invoke(tmp_path, *RUN)

    assert result.exit_code == 2
    assert "error:" in result.output and "exhausted" in result.output
    assert "Traceback" not in result.output


def test_a_budget_stop_exits_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = load_agent_config()
    tight = real.model_copy(
        update={"budget": BudgetConfig(**{**real.budget.model_dump(), "max_tool_calls": 2})}
    )
    monkeypatch.setattr(cli, "load_agent_config", lambda: tight)

    result = _invoke(tmp_path, *RUN)

    assert result.exit_code == 3
    assert "budget" in result.output


def test_untrusted_text_is_printed_without_control_characters() -> None:
    assert printable("ok\x1b[31m red\x07\nnext\tcol\x9b") == "ok?[31m red? next col?"
