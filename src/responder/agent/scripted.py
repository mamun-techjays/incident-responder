"""A scripted stand-in model for offline runs (`RESPONDER_LLM=fake`): CLI and UI demos, and tests.

It reads only what the agent sends it, the alert message and the wrapped tool results, and never
the scenario's ground truth. So its diagnosis is right only when the tools show the cause. Each
request is answered from what the conversation already holds:
1. Look: the alert metric over the last 30 minutes, and the alerting service's deploys and config.
2. Narrow: the newest of those deploys, and the service's ERROR logs over the same window.
3. Stop investigating.
4. Diagnose: a deploy that changed config is the cause, so roll it back; otherwise "unknown".

It is built for the supported faults and makes no claim beyond them.
"""

import re
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, JsonValue, ValidationError

from responder.errors import LLMError
from responder.harness.guardrails import unwrap_tool_result
from responder.incident import ModelInfo
from responder.llm.client import LLMRequest, LLMResponse, make_tool_call
from responder.llm.fake import FakeLLM, reply
from responder.types import (
    ActionName,
    Alert,
    DeployDetail,
    DeployList,
    Diagnosis,
    Evidence,
    FaultType,
    LogResult,
    MetricSeries,
    ProposedAction,
)

SCRIPTED_MODEL: Final = ModelInfo(alias="fake", model="scripted-offline", reasoning_effort=None)
LOOK_BACK_MIN: Final = 30
_MAX_STEPS: Final = 50  # more than any budget allows; each step answers from the request

_ALERT: Final = re.compile(r"<alert>\n(.*?)\n</alert>", re.DOTALL)
_NOW: Final = re.compile(r"It is now minute (\d+)\.")


def scripted_llm() -> FakeLLM:
    return FakeLLM([_step] * _MAX_STEPS, alias=SCRIPTED_MODEL.alias)


@dataclass(frozen=True, slots=True)
class _Seen:
    alert: Alert
    now: int
    results: dict[str, tuple[str, dict[str, JsonValue]]]  # tool name -> (call id, body), latest

    @property
    def start(self) -> int:
        return max(0, self.now - LOOK_BACK_MIN)

    def result[M: BaseModel](self, tool: str, model: type[M]) -> tuple[str, M] | None:
        """The latest successful result of `tool`, or None."""
        found = self.results.get(tool)
        if found is None:
            return None
        try:
            return found[0], model.model_validate(found[1])
        except ValidationError:  # an error result: {"error": ...}
            return None


def _step(request: LLMRequest) -> LLMResponse:
    seen = _read(request)
    if request.response_schema == Diagnosis.__name__:
        return reply(_diagnose(seen).model_dump_json())
    service = seen.alert.service
    if "list_deploys" not in seen.results:
        return reply(
            tool_calls=[
                make_tool_call(
                    "get_metrics",
                    {
                        "service": service,
                        "metric": seen.alert.metric,
                        "start_min": seen.start,
                        "end_min": seen.now,
                    },
                    "fake_1",
                ),
                make_tool_call("list_deploys", {"service": service}, "fake_2"),
                make_tool_call("read_config", {"service": service}, "fake_3"),
            ]
        )
    if "search_logs" not in seen.results:
        calls = []
        deploys = seen.result("list_deploys", DeployList)
        if deploys is not None and deploys[1].deploys:
            newest = deploys[1].deploys[0].id
            calls.append(make_tool_call("get_deploy", {"deploy_id": newest}, "fake_4"))
        logs_args: dict[str, JsonValue] = {
            "service": service,
            "start_min": seen.start,
            "end_min": seen.now,
            "level": "ERROR",
            "limit": 20,
        }
        calls.append(make_tool_call("search_logs", logs_args, "fake_5"))
        return reply(tool_calls=calls)
    return reply("I have the alert metric, the newest deploy and the error logs.")


def _read(request: LLMRequest) -> _Seen:
    first_user = next((m.content for m in request.messages if m.role == "user"), "")
    alert_match, now_match = _ALERT.search(first_user), _NOW.search(first_user)
    if alert_match is None or now_match is None:
        raise LLMError("scripted model: the conversation has no alert message")
    results: dict[str, tuple[str, dict[str, JsonValue]]] = {}
    for message in request.messages:
        if message.role == "tool" and message.name is not None:
            unwrapped = unwrap_tool_result(message.content)
            if unwrapped is not None:
                results[message.name] = unwrapped
    return _Seen(
        alert=Alert.model_validate_json(alert_match.group(1)),
        now=int(now_match.group(1)),
        results=results,
    )


def _diagnose(seen: _Seen) -> Diagnosis:
    alert = seen.alert
    evidence: list[Evidence] = []
    detail = seen.result("get_deploy", DeployDetail)
    changed = detail if detail is not None and detail[1].config_diff else None
    if changed is not None:
        call_id, found = changed
        deploy, change = found.deploy, found.config_diff[0]
        evidence += [
            Evidence(
                tool_call_id=call_id,
                ref=deploy.id,
                claim=f"{deploy.service} {deploy.version} was deployed at minute {deploy.ts}.",
            ),
            Evidence(
                tool_call_id=call_id,
                ref=change.key,
                claim=f"That deploy changed {change.key} from {change.old} to {change.new}.",
            ),
        ]
    metrics = seen.result("get_metrics", MetricSeries)
    if metrics is not None and metrics[1].points:
        points = metrics[1].points
        window = f"{points[0].t}-{points[-1].t}" if len(points) > 1 else f"{points[0].t}"
        peak = max(point.v for point in points)
        evidence.append(
            Evidence(
                tool_call_id=metrics[0],
                ref=f"{alert.service}.{alert.metric}@{window}",
                claim=f"{alert.metric} peaked at {peak:g} {metrics[1].unit}; "
                f"the alert threshold is {alert.threshold:g}.",
            )
        )
    logs = seen.result("search_logs", LogResult)
    if logs is not None and logs[1].lines:
        line = logs[1].lines[-1]
        evidence.append(
            Evidence(
                tool_call_id=logs[0],
                ref=line.id,
                claim=f"{line.level} at minute {line.ts}: {line.message[:150]}",
            )
        )
    if not evidence:
        raise LLMError("scripted model: no tool result to cite")
    if changed is None:
        return Diagnosis(
            category=FaultType.UNKNOWN,
            culprit_service=alert.service,
            summary="No recent deploy changed config; the cause is not clear from these checks.",
            evidence=evidence,
            confidence=0.3,
            proposed_fix=None,
        )
    deploy, change = changed[1].deploy, changed[1].config_diff[0]
    summary = (
        f"Deploy {deploy.id} to {deploy.service} at minute {deploy.ts} changed {change.key} "
        f"from {change.old} to {change.new}; {alert.metric} rose above {alert.threshold:g} "
        "after it."
    )
    return Diagnosis(
        category=FaultType.BAD_CONFIG_DEPLOY,
        culprit_service=deploy.service,
        summary=summary[:400],
        evidence=evidence,
        confidence=0.8,
        proposed_fix=ProposedAction(
            action=ActionName.ROLLBACK_DEPLOY,
            params={"deploy_id": deploy.id},
            rationale=f"Undo the config change made by {deploy.id}.",
        ),
    )
