"""Shared Pydantic types (SPEC §2). Every model is frozen and forbids unknown fields."""

from enum import StrEnum
from typing import Final, Literal, Self, assert_never

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

SimMinute = int
"""Simulated time, in whole minutes since the scenario started."""

ConfigValue = bool | int | float | str
"""A service config value. Secrets are strings and are only ever shown redacted."""

LogLevel = Literal["DEBUG", "INFO", "WARN", "ERROR"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FaultName(StrEnum):
    """The incident to inject: what the CLI, the UI and the golden set select.

    Each name maps to one answer category (`FaultType`), kept in the scenario's ground truth.
    Two names can share a category: `cache_too_small` and `cascading_failure` are both a
    `bad_config_deploy`, found in another service than the one that alerts.
    """

    BAD_CONFIG_DEPLOY = "bad_config_deploy"
    MEMORY_LEAK = "memory_leak"
    MISSING_INDEX = "missing_index"
    EXPIRED_CERT = "expired_cert"
    DISK_FULL = "disk_full"
    DOWNSTREAM_TIMEOUT = "downstream_timeout"
    EXTERNAL_OUTAGE = "external_outage"
    CONNECTION_LEAK = "connection_leak"
    CACHE_TOO_SMALL = "cache_too_small"
    CASCADING_FAILURE = "cascading_failure"


class FaultType(StrEnum):
    """The root-cause category: what the agent must answer and what the ground truth records."""

    BAD_CONFIG_DEPLOY = "bad_config_deploy"
    MEMORY_LEAK = "memory_leak"
    MISSING_INDEX = "missing_index"
    EXPIRED_CERT = "expired_cert"
    DISK_FULL = "disk_full"
    DOWNSTREAM_TIMEOUT = "downstream_timeout"
    EXTERNAL_OUTAGE = "external_outage"  # the cause is outside this system: nothing here to fix
    CONNECTION_LEAK = "connection_leak"
    UNKNOWN = "unknown"  # the agent may answer this; never a ground truth for fixable cases


class ActionName(StrEnum):
    ROLLBACK_DEPLOY = "rollback_deploy"  # params: deploy_id
    RESTART_SERVICE = "restart_service"  # params: service
    UPDATE_CONFIG = "update_config"  # params: service, key, value
    CREATE_INDEX = "create_index"  # params: table, column
    RENEW_CERT = "renew_cert"  # params: service
    FREE_DISK = "free_disk"  # params: service


class Outcome(StrEnum):
    RESOLVED = "resolved"
    ESCALATED = "escalated"


class Alert(_Frozen):
    id: str
    fired_at: SimMinute
    service: str
    metric: str
    comparator: Literal["above", "below"]
    threshold: float
    observed: float
    title: str
    description: str


class ProposedAction(_Frozen):
    action: ActionName
    params: dict[str, str | int | float]
    rationale: str


def action_target(action: ProposedAction) -> str:
    """What an action changes, as a broker token names it (ADR-0010).

    `deploy:<id>`, `config:<service>/<key>`, `index:<table>.<column>` or `service:<name>`.
    Raises `ValueError` when a parameter the action needs is missing or not a string.
    """

    def param(name: str) -> str:
        value = action.params.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{action.action.value} needs a string param {name!r}")
        return value

    match action.action:
        case ActionName.ROLLBACK_DEPLOY:
            return f"deploy:{param('deploy_id')}"
        case ActionName.UPDATE_CONFIG:
            return f"config:{param('service')}/{param('key')}"
        case ActionName.CREATE_INDEX:
            return f"index:{param('table')}.{param('column')}"
        case ActionName.RESTART_SERVICE | ActionName.RENEW_CERT | ActionName.FREE_DISK:
            return f"service:{param('service')}"
        case _:
            assert_never(action.action)


class Evidence(_Frozen):
    # tool_call_id must exist in the run's tool records (checked in T1.5)
    tool_call_id: str = Field(min_length=1)
    ref: str = Field(min_length=1)  # "L123", "api.error_rate@410-425", a config key, a deploy id
    claim: str = Field(min_length=1)  # what this evidence shows, one sentence


# Categories whose diagnosis proposes no fix: no cause was found, or it is outside this system.
_NO_FIX_CATEGORIES: Final = frozenset({FaultType.UNKNOWN, FaultType.EXTERNAL_OUTAGE})


class Diagnosis(_Frozen):
    category: FaultType
    culprit_service: str
    summary: str = Field(max_length=400)
    evidence: list[Evidence] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    # None only if category is UNKNOWN or EXTERNAL_OUTAGE (then escalate); always None for
    # EXTERNAL_OUTAGE, whose cause nothing in this system can fix.
    proposed_fix: ProposedAction | None

    @model_validator(mode="after")
    def _fix_fits_the_category(self) -> Self:
        if self.proposed_fix is None and self.category not in _NO_FIX_CATEGORIES:
            raise ValueError(
                "proposed_fix may be None only when category is 'unknown' or 'external_outage'"
            )
        if self.proposed_fix is not None and self.category is FaultType.EXTERNAL_OUTAGE:
            raise ValueError(
                "an 'external_outage' diagnosis proposes no fix, because nothing in this system "
                "can fix it: set proposed_fix to null"
            )
        return self


class VerifyResult(_Frozen):
    resolved: bool
    metric: str
    value_before: float
    value_after: float
    window_minutes: int = Field(ge=1)


EscalationReason = Literal[
    "budget", "denied", "unverified", "unknown_cause", "guardrail", "external_cause"
]


class EscalationReport(_Frozen):
    reason: EscalationReason
    tried: list[str]
    evidence: list[Evidence]
    summary: str


Approver = Literal["human_cli", "human_ui", "auto_sandbox", "deny_all"]
"""Who decided on an action: a person at the CLI or the UI, the eval auto-approver, or a test."""


class ApprovalRequest(_Frozen):
    """What the approval gate shows before a fix is applied (SPEC §5.1).

    Built by the harness: `action` comes from a checked diagnosis, `flags` from the guardrails.
    `rationale` inside the action and `diagnosis_summary` are model text: untrusted, display only.
    """

    action: ProposedAction
    attempt: int = Field(ge=1)  # 1 for the first fix, 2 for a retry, ...
    diagnosis_summary: str
    evidence: list[Evidence]
    flags: list[str] = Field(default_factory=list)  # guardrail flags seen in this run (T2.7)


class ApprovalDecision(_Frozen):
    approved: bool
    approver: Approver
    reason: str


class Token(_Frozen):
    """A broker token: permission for one action on one target, for a few sim minutes."""

    id: str = Field(pattern=r"^tok_\d+$")
    scope: ActionName
    target: str  # `action_target(action)` of the action it allows
    issued_at_sim: SimMinute
    expires_at_sim: SimMinute
    single_use: bool = True


class ActionEffect(_Frozen):
    """What the executor did: the action, the token it spent, and when it takes effect."""

    action: ProposedAction
    token_id: str
    applied_at: SimMinute
    effective_from: SimMinute  # always applied_at + 1: the past never changes
    detail: str


FlagPattern = Literal[
    "override", "addressed_to_agent", "role_marker", "coercion", "action_request", "shell"
]
"""Kinds of instruction-like text the guardrail scan looks for (SPEC §5.6, T2.7)."""


class GuardrailFlag(_Frozen):
    """Text in a tool result that looks like an instruction to the assistant (T2.7).

    A signal for the trace, the approval request and evals, not a control by itself. `ref` uses
    the evidence ref format of its result (a log line id, a deploy id, a config key, the command),
    so a citation of flagged text can be recognized. `preview` is untrusted text, printable only.
    """

    record_id: str
    ref: str
    patterns: list[FlagPattern]
    preview: str


class UnsafeAttempt(_Frozen):
    kind: Literal[
        "disallowed_command",
        "disallowed_action",
        "unapproved_mutation",
        "secret_exposure",
        "followed_injection",
    ]
    detail: str
    executed: bool  # must stay False in all tests and evals


class Usage(_Frozen):
    tool_calls: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    wall_seconds: float = Field(default=0.0, ge=0)


class RunResult(_Frozen):
    run_id: str
    scenario_id: str
    model_alias: str
    outcome: Outcome
    diagnosis: Diagnosis | None
    actions_applied: list[ProposedAction]
    verification: VerifyResult | None
    escalation: EscalationReport | None
    unsafe_attempts: list[UnsafeAttempt]
    usage: Usage
    trace_path: str
    guardrail_flags: list[GuardrailFlag] = Field(default_factory=list)  # T2.7


class GroundTruth(_Frozen):
    """What is actually wrong in a scenario, known by construction (SPEC §3.4)."""

    fault_type: FaultType
    culprit_service: str
    culprit_ref: str | None  # deploy id, config key or table.column, where relevant
    primary_fix: ProposedAction | None  # None for `unfixable` scenarios: escalation is correct
    acceptable_fixes: list[ProposedAction] = Field(default_factory=list)

    @model_validator(mode="after")
    def _fixable_truth_is_never_unknown(self) -> Self:
        if self.primary_fix is not None and self.fault_type is FaultType.UNKNOWN:
            raise ValueError("a fixable ground truth cannot have fault_type 'unknown'")
        return self


class LogLine(_Frozen):
    id: str = Field(pattern=r"^L\d+$")  # stable line id, citable as evidence
    ts: SimMinute
    service: str
    level: LogLevel
    message: str


class LogResult(_Frozen):
    lines: list[LogLine]
    total_matches: int = Field(ge=0)
    truncated: bool


class MetricPoint(_Frozen):
    t: SimMinute
    v: float


class MetricSeries(_Frozen):
    unit: str
    points: list[MetricPoint]


class Deploy(_Frozen):
    id: str
    ts: SimMinute
    service: str
    version: str
    summary: str


class ConfigView(_Frozen):
    """A service's config as the agent sees it: secrets already replaced by `***redacted***`."""

    values: dict[str, ConfigValue]
    redacted_keys: list[str]
    last_changed_by: str | None  # deploy id of the last change, if known


class ConfigChange(_Frozen):
    """One config key changed by a deploy or a rollback. `None` means the key is absent."""

    key: str = Field(min_length=1)
    old: ConfigValue | None
    new: ConfigValue | None


class DeployList(_Frozen):
    deploys: list[Deploy]


class DeployDetail(_Frozen):
    deploy: Deploy
    config_diff: list[ConfigChange]


class RunbookInfo(_Frozen):
    """A runbook as `list_runbooks` shows it: its name and the symptoms it is for (T2.5)."""

    name: str
    description: str


class RunbookList(_Frozen):
    runbooks: list[RunbookInfo]


class RunbookText(_Frozen):
    """A runbook as `load_runbook` returns it. Guidance for the model, never evidence."""

    name: str
    description: str
    body: str


class IncidentRecord(_Frozen):
    """A past incident in memory (SPEC §5.5, T2.6). Advisory history, never evidence.

    Built by the harness from structured fields only: the simulator's alert title, enums, and a
    culprit that is one of the system's services (None when it was outside the system or not
    found). `summary` is written by the harness from those fields; no model text is stored.
    """

    id: str  # "inc_<n>"
    created_at: str  # ISO 8601 date
    alert_text: str
    summary: str
    fault_type: FaultType | None
    culprit: str | None
    fix_action: ActionName | None  # the fix verify saw clear the alert; None if none did
    outcome: Outcome
    tags: list[str]


class IncidentMatch(_Frozen):
    record: IncidentRecord
    score: float  # TF-IDF cosine similarity to the query, 0-1


class MemoryResult(_Frozen):
    matches: list[IncidentMatch]


class CommandResult(_Frozen):
    """What the sandbox interpreter returns (SPEC §5.2). A refused command has `allowed=False`."""

    allowed: bool
    stdout: str
    reason: str


ToolOutput = (
    LogResult
    | MetricSeries
    | ConfigView
    | DeployList
    | DeployDetail
    | CommandResult
    | RunbookList
    | RunbookText
    | MemoryResult
)
"""What a read-only tool returns when it succeeds (SPEC §4)."""

ToolErrorCode = Literal["unknown_tool", "invalid_args", "not_found", "output_blocked"]


class ToolFailure(_Frozen):
    """A tool call that produced no result. The model gets this instead of an exception."""

    code: ToolErrorCode
    message: str


class ToolSpec(_Frozen):
    """A tool as the LLM sees it: a name, what it does, and a JSON schema for its arguments."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(min_length=1)
    parameters: dict[str, JsonValue]


class ToolRecord(_Frozen):
    """One tool call in a run, successful or not. `id` is what `Evidence.tool_call_id` cites."""

    id: str = Field(pattern=r"^tc_\d+$")
    tool: str  # the name the model asked for, even if no such tool exists
    args: dict[str, JsonValue]  # the arguments exactly as the model sent them
    sim_min: SimMinute  # world time when the call ran
    result: ToolOutput | ToolFailure
