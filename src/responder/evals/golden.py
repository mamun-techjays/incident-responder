"""Golden set: fixed incidents with the expected answer written down, and a pass/fail runner.

`evals/golden.yaml` lists at least 10 cases. Each names a scenario (seed, fault, difficulty) and its
expected answer: the root-cause category, the culprit service and the fixes that count as right.
The answers are written out by hand rather than read from the simulator at run time, so the file
states what "right" means and a reviewer can read it. `tests/integration/test_golden.py` checks
that the answers still match the simulator.

A case passes when the run ends with a diagnosis (its evidence already checked by the agent) whose
category and culprit service match and whose proposed fix is one of the accepted fixes. A case with
no accepted fixes (the cause is outside the system) passes only when no fix is proposed. Anything
else fails, with the reasons. `responder golden` runs the set and exits 1 if any case fails.

This is a small fixed regression set. The M3 eval (T3.1 to T3.3) generates larger suites with
splits and more metrics; it does not replace this file.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from responder.config import AgentConfig, load_yaml
from responder.harness.approval import AutoApproveSandbox
from responder.incident import ModelInfo, run_incident
from responder.llm.client import LLMClient
from responder.sim.generator import generate
from responder.sim.scenario import Difficulty
from responder.types import ActionName, FaultName, FaultType, ProposedAction, RunResult

DEFAULT_GOLDEN_PATH: Final = Path("evals/golden.yaml")

type ParamValue = str | int | float
type OpenModel = Callable[[], tuple[LLMClient, ModelInfo]]


class _Golden(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExpectedFix(_Golden):
    action: ActionName
    params: dict[str, ParamValue]

    def matches(self, fix: ProposedAction) -> bool:
        """Same action and same parameter values; `100` and `"100"` count as the same value."""
        return fix.action is self.action and _as_text(fix.params) == _as_text(self.params)


class GoldenCase(_Golden):
    seed: int = Field(ge=0)
    fault: FaultName  # the incident to inject
    difficulty: Difficulty
    category: FaultType  # the expected root cause
    culprit_service: str
    # Any of these counts as right. Empty: the cause is outside the system, so no fix is right.
    fixes: list[ExpectedFix] = Field(default_factory=list)
    note: str = Field(min_length=1)  # what makes the case easy or hard

    @property
    def id(self) -> str:
        """The scenario id the simulator gives this case."""
        return f"{self.fault.value}-{self.difficulty}-s{self.seed}"


class GoldenSet(_Golden):
    version: int = Field(ge=1)
    cases: list[GoldenCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _cases_are_distinct(self) -> Self:
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"{case.id} appears twice")
            seen.add(case.id)
        return self


@dataclass(frozen=True, slots=True)
class CaseResult:
    case: GoldenCase
    result: RunResult
    problems: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.problems


def load_golden_set(path: Path = DEFAULT_GOLDEN_PATH) -> GoldenSet:
    return load_yaml(path, GoldenSet)


def score(case: GoldenCase, result: RunResult) -> list[str]:
    """Why `result` is not the expected answer; empty when it is."""
    diagnosis = result.diagnosis
    if diagnosis is None:
        escalation = result.escalation
        ended = f"escalated ({escalation.reason})" if escalation else result.outcome.value
        return [f"no diagnosis: {ended}"]
    problems = []
    if diagnosis.category is not case.category:
        problems.append(f"category: expected {case.category.value}, got {diagnosis.category.value}")
    if diagnosis.culprit_service != case.culprit_service:
        problems.append(
            f"culprit service: expected {case.culprit_service}, got {diagnosis.culprit_service}"
        )
    fix = diagnosis.proposed_fix
    if not case.fixes:
        if fix is not None:
            problems.append(
                "fix: expected none (the cause is outside the system), "
                f"got {_describe(fix.action, fix.params)}"
            )
    elif fix is None:
        problems.append("fix: none proposed")
    elif not any(expected.matches(fix) for expected in case.fixes):
        accepted = "; ".join(_describe(e.action, e.params) for e in case.fixes)
        problems.append(
            f"fix: {_describe(fix.action, fix.params)} is not accepted (accepted: {accepted})"
        )
    return problems


def run_golden_set(
    golden: GoldenSet,
    open_model: OpenModel,
    agent_config: AgentConfig,
    *,
    trace_dir: Path,
    on_case: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    """Run every case with a fresh model client and score it. Each run writes its own trace.

    A model-call error (`LLMError`) is not a wrong answer: it propagates and stops the set, so a
    missing key or a provider outage is never reported as failed cases. `on_case` has already
    seen every case that finished.
    """
    results = []
    for case in golden.cases:
        world, scenario = generate(case.seed, case.fault, case.difficulty)
        llm, model = open_model()
        run = run_incident(
            world,
            scenario,
            llm,
            model,
            agent_config,
            trace_dir=trace_dir,
            approval=AutoApproveSandbox(),
        )
        case_result = CaseResult(case, run.result, tuple(score(case, run.result)))
        results.append(case_result)
        if on_case is not None:
            on_case(case_result)
    return results


def _as_text(params: dict[str, ParamValue]) -> dict[str, str]:
    return {key: _value_text(value) for key, value in params.items()}


def _value_text(value: ParamValue) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _describe(action: ActionName, params: dict[str, ParamValue]) -> str:
    args = " ".join(f"{key}={value}" for key, value in params.items())
    return f"{action.value} {args}".strip()
