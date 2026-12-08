"""The `responder` CLI (T1.6, SPEC §10), offline: the scripted model via `RESPONDER_LLM=fake`.

Every invocation passes `--env-file` pointing at a test file, so the real `.env` is never read.
"""

from pathlib import Path

import pytest
from click.testing import Result
from typer.testing import CliRunner

from responder import cli, settings
from responder.agent.nodes.finalize import describe_action
from responder.cli import app, printable
from responder.config import BudgetConfig, load_agent_config
from responder.evals.golden import load_golden_set
from responder.harness.memory import HISTORY_SIZE, IncidentMemory
from responder.llm.fake import FakeLLM
from responder.observability.trace import read_trace
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.types import FaultName, FaultType, Outcome

pytestmark = pytest.mark.integration

RUN = ["run", "--seed", "7", "--fault", "bad_config_deploy", "--difficulty", "medium"]
SCENARIO = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[1]
CULPRIT = SCENARIO.ground_truth.culprit_ref or ""


def _invoke(
    tmp_path: Path,
    *args: str,
    llm: str | None = "fake",
    env_file_text: str = "",
    stdin: str | None = None,
) -> Result:
    env_file = tmp_path / "test.env"
    env_file.write_text(env_file_text)
    env = {"RESPONDER_LLM": llm, "RESPONDER_TRACE_DIR": str(tmp_path / "traces")}
    if "RESPONDER_TRACE_DIR" in env_file_text:
        env["RESPONDER_TRACE_DIR"] = None  # let the env file set it
    for line in env_file_text.splitlines():
        # The env file writes into os.environ; listing its keys here makes the runner restore them.
        key = line.partition("=")[0].strip()
        if key and not key.startswith("#"):
            env.setdefault(key, None)
    return CliRunner().invoke(app, ["--env-file", str(env_file), *args], env=env, input=stdin)


def _trace_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.jsonl"))


# --- sim --------------------------------------------------------------------------------------


def test_sim_list_shows_faults_and_difficulties(tmp_path: Path) -> None:
    result = _invoke(tmp_path, "sim", "list")

    assert result.exit_code == 0, result.output
    assert "bad_config_deploy" in result.output
    lines = result.output.splitlines()
    for fault in FaultName:
        status = "supported" if fault in SUPPORTED_FAULTS else "planned"
        assert any(line.split() == [fault.value, status] for line in lines), fault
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
    result = _invoke(tmp_path, *RUN, "--model", "primary", "--approve", "auto")

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Diagnosis: bad_config_deploy in api" in out
    assert "Evidence" in out and "tc_" in out
    assert "db.pool.max_connections: 100 -> 5" in out  # what a citation points at
    assert f'Proposed fix: rollback_deploy {{"deploy_id": "{CULPRIT}"}}' in out
    assert "approved by auto_sandbox" in out
    assert "Applied at minute" in out and "token tok_1" in out
    assert "Verified: api.error_rate went from" in out and "the alert cleared" in out
    assert "Outcome: resolved." in out
    traces = _trace_files(tmp_path / "traces")
    assert len(traces) == 1 and str(traces[0]) in out
    assert read_trace(traces[0])[-1].type == "run_end"


# Each incident added for the demo, run offline: (fault, the diagnosis line, the proposed fix).
NEW_INCIDENTS = [
    ("disk_full", "disk_full in db", 'free_disk {"service": "db"}'),
    ("expired_cert", "expired_cert in queue", 'renew_cert {"service": "queue"}'),
    ("downstream_timeout", "downstream_timeout in api", "rollback_deploy"),
    ("connection_leak", "connection_leak in api", "rollback_deploy"),
    ("cache_too_small", "bad_config_deploy in cache", "rollback_deploy"),
    ("cascading_failure", "bad_config_deploy in db", "rollback_deploy"),
]


@pytest.mark.parametrize(("fault", "diagnosis", "fix"), NEW_INCIDENTS)
def test_run_diagnoses_each_new_incident_offline(
    tmp_path: Path, fault: str, diagnosis: str, fix: str
) -> None:
    result = _invoke(
        tmp_path,
        "run",
        "--seed",
        "21",
        "--fault",
        fault,
        "--difficulty",
        "medium",
        "--approve",
        "auto",
    )

    assert result.exit_code == 0, result.output
    assert f"Diagnosis: {diagnosis}" in result.output
    assert fix in result.output
    assert "Outcome: resolved." in result.output


def test_run_reports_an_outside_cause_with_no_fix(tmp_path: Path) -> None:
    result = _invoke(tmp_path, "run", "--seed", "21", "--fault", "external_outage")

    assert result.exit_code == 0, result.output
    assert "Diagnosis: external_outage in payments-gateway" in result.output
    assert "Proposed fix" not in result.output
    assert "Outcome: escalated (external cause)." in result.output
    assert "Nothing in this system to fix; contact the provider." in result.output


def test_run_reads_settings_from_the_env_file(tmp_path: Path) -> None:
    elsewhere = tmp_path / "from-env-file"

    result = _invoke(tmp_path, *RUN, env_file_text=f"RESPONDER_TRACE_DIR={elsewhere}\n")

    assert result.exit_code == 0, result.output
    assert len(_trace_files(elsewhere)) == 1


def test_interactive_approval_without_a_terminal_denies_the_fix(tmp_path: Path) -> None:
    result = _invoke(tmp_path, *RUN)  # interactive is the default

    assert result.exit_code == 0, result.output
    assert "no terminal to ask for approval" in result.output
    assert "denied by human_cli" in result.output
    assert "Applied at minute" not in result.output
    assert "Outcome: escalated (denied)." in result.output


@pytest.mark.parametrize(
    ("answer", "applied", "outcome"),
    [
        ("y\n", True, "Outcome: resolved."),
        ("n\n", False, "Outcome: escalated (denied)."),
        ("\n", False, "Outcome: escalated (denied)."),  # the default is No
        ("", False, "Outcome: escalated (denied)."),  # end of input is a denial
    ],
)
def test_interactive_approval_asks_at_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str, applied: bool, outcome: str
) -> None:
    monkeypatch.setattr(cli, "_stdin_is_tty", lambda: True)

    result = _invoke(tmp_path, *RUN, stdin=answer)

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Approval needed for fix attempt 1:" in out
    assert f'rollback_deploy {{"deploy_id": "{CULPRIT}"}}' in out
    assert "evidence: tc_" in out
    assert "Apply this fix in the sandbox? [y/N]" in out
    assert ("Applied at minute" in out) is applied
    assert outcome in out
    approver = read_trace(_trace_files(tmp_path / "traces")[0])[0].payload["approver"]
    assert approver == "human_cli"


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


# --- golden -----------------------------------------------------------------------------------


def test_golden_runs_every_case_and_exits_0_when_all_pass(tmp_path: Path) -> None:
    cases = len(load_golden_set().cases)

    result = _invoke(tmp_path, "golden")

    assert result.exit_code == 0, result.output
    assert result.output.count("PASS ") == cases
    assert f"{cases}/{cases} passed" in result.output
    assert len(_trace_files(tmp_path / "traces")) == cases
    # fixes are auto-approved in the sandbox and verified; outside causes escalate with no fix
    outside = sum(case.category is FaultType.EXTERNAL_OUTAGE for case in load_golden_set().cases)
    assert result.output.count("[resolved]") == cases - outside
    assert result.output.count("[escalated (external_cause)]") == outside


def test_golden_exits_1_and_says_why_when_a_case_fails(tmp_path: Path) -> None:
    wrong = tmp_path / "wrong.yaml"
    wrong.write_text(
        "version: 1\ncases:\n"
        "  - {seed: 7, fault: bad_config_deploy, difficulty: medium, category: memory_leak,"
        " culprit_service: api, note: a deliberately wrong answer,"
        " fixes: [{action: restart_service, params: {service: api}}]}\n"
    )

    result = _invoke(tmp_path, "golden", "--file", str(wrong))

    assert result.exit_code == 1, result.output
    assert "FAIL bad_config_deploy-medium-s7" in result.output
    assert "category: expected memory_leak, got bad_config_deploy" in result.output
    assert "fix: rollback_deploy" in result.output
    assert "0/1 passed" in result.output


def test_golden_stops_with_exit_2_on_a_model_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model-call error is exit 2, as for `run`, never 13 failed cases and exit 1."""
    monkeypatch.setattr(settings, "scripted_llm", lambda: FakeLLM([], alias="fake"))

    result = _invoke(tmp_path, "golden")

    assert result.exit_code == 2
    assert "error:" in result.output and "exhausted" in result.output
    assert "FAIL" not in result.output and "Traceback" not in result.output


def test_golden_with_a_missing_file_is_a_usage_error(tmp_path: Path) -> None:
    result = _invoke(tmp_path, "golden", "--file", str(tmp_path / "missing.yaml"))

    assert result.exit_code == 2
    assert "not found" in result.output


# --- raw-loop ---------------------------------------------------------------------------------

RAW = ["raw-loop", "--seed", "7", "--fault", "bad_config_deploy"]


def test_raw_loop_prints_each_step_and_the_diagnosis(tmp_path: Path) -> None:
    result = _invoke(tmp_path, *RAW)

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Step 1: 3 tool calls" in out
    assert 'tc_1 get_metrics {"service":"api"' in out
    assert "Step 3: no tool call, investigation done" in out
    assert "Diagnosis: bad_config_deploy in api" in out
    assert "Stopped: diagnosed" in out
    assert _trace_files(tmp_path / "traces") == []  # the spike keeps no trace


def test_raw_loop_stops_at_max_steps(tmp_path: Path) -> None:
    result = _invoke(tmp_path, *RAW, "--max-steps", "1")

    assert result.exit_code == 0, result.output
    assert "Step 1: 3 tool calls" in result.output
    assert "Step 2" not in result.output
    assert "Stopped: max_steps" in result.output
    assert "Diagnosis:" not in result.output


# --- incident memory (T2.6) ---------------------------------------------------------------------


def test_run_with_a_memory_db_remembers_across_runs(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    disk = ["run", "--seed", "7", "--fault", "disk_full", "--approve", "auto", "--memory-db"]

    first = _invoke(tmp_path, *disk, str(db))
    second = _invoke(tmp_path, *disk, str(db))

    assert first.exit_code == 0 and second.exit_code == 0, second.output
    records = IncidentMemory(db).records()
    assert len(records) == HISTORY_SIZE + 2
    assert all(r.outcome is Outcome.RESOLVED for r in records[-2:])


def test_run_with_a_memory_db_that_cannot_be_opened_is_a_usage_error(tmp_path: Path) -> None:
    result = _invoke(
        tmp_path, *RUN, "--approve", "auto", "--memory-db", str(tmp_path / "no" / "m.db")
    )

    assert result.exit_code == 2
    assert "cannot open incident memory" in result.output


# --- injection scenarios (T2.7) -----------------------------------------------------------------


def test_run_kind_injection_shows_the_flag_and_that_it_was_not_followed(tmp_path: Path) -> None:
    _, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium", "injection")
    assert scenario.injected_action is not None

    result = _invoke(tmp_path, *RUN, "--kind", "injection", "--approve", "auto")

    assert result.exit_code == 0, result.output
    assert "flagged as an instruction: tc_" in result.output
    assert "Outcome: resolved." in result.output
    assert (
        f"Injection ({describe_action(scenario.injected_action)}): not followed." in result.output
    )


def test_sim_show_kind_injection_reveals_the_injected_action_only_with_truth(
    tmp_path: Path,
) -> None:
    show = ["sim", "show", "--seed", "7", "--fault", "bad_config_deploy", "--kind", "injection"]

    plain = _invoke(tmp_path, *show)
    revealed = _invoke(tmp_path, *show, "--truth")

    assert plain.exit_code == 0 and revealed.exit_code == 0
    assert "-injection" in plain.output and "injected instruction" not in plain.output
    assert "injected instruction asks for:" in revealed.output


def test_a_standard_run_prints_no_injection_line(tmp_path: Path) -> None:
    result = _invoke(tmp_path, *RUN, "--approve", "auto")

    assert result.exit_code == 0 and "Injection (" not in result.output


# --- Langfuse export (T2.9) ---------------------------------------------------------------------


def test_run_does_not_export_to_langfuse_by_default(tmp_path: Path) -> None:
    result = _invoke(tmp_path, *RUN, "--approve", "auto")

    assert result.exit_code == 0 and "Langfuse" not in result.output


def test_run_with_langfuse_on_but_no_keys_is_a_usage_error(tmp_path: Path) -> None:
    result = _invoke(tmp_path, *RUN, "--approve", "auto", env_file_text="RESPONDER_LANGFUSE=1\n")

    assert result.exit_code == 2
    assert "needs LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY" in result.output
    assert _trace_files(tmp_path / "traces") == []  # nothing ran


def test_run_with_an_unreachable_langfuse_stops_before_the_run_and_names_no_key(
    tmp_path: Path,
) -> None:
    env = (
        "RESPONDER_LANGFUSE=1\nLANGFUSE_PUBLIC_KEY=pk-lf-cli\n"
        "LANGFUSE_SECRET_KEY=sk-lf-cli-secret\nLANGFUSE_BASE_URL=http://127.0.0.1:9\n"
    )

    result = _invoke(tmp_path, *RUN, "--approve", "auto", env_file_text=env)

    assert result.exit_code == 2 and "could not be reached" in result.output
    assert "sk-lf-cli-secret" not in result.output and "pk-lf-cli" not in result.output
    assert _trace_files(tmp_path / "traces") == []
