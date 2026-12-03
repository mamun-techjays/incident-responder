"""Read-only tools via the runner (T1.3, SPEC §4): behaviour, limits, redaction, typed errors."""

import pytest
from pydantic import JsonValue

from responder.sim.generator import generate
from responder.sim.metrics import SERVICE_METRICS, SERVICES
from responder.sim.scenario import Scenario
from responder.sim.view import WorldView
from responder.sim.world import World
from responder.tools.read_tools import REDACTED, read_only_registry
from responder.tools.registry import ToolRunner
from responder.types import (
    ConfigView,
    DeployDetail,
    DeployList,
    FaultType,
    LogResult,
    MetricSeries,
    ToolFailure,
    ToolOutput,
    ToolRecord,
)

POOL_KEY = "db.pool.max_connections"


@pytest.fixture
def setup() -> tuple[ToolRunner, World, Scenario]:
    world, scenario = generate(7, FaultType.BAD_CONFIG_DEPLOY, "medium")
    return ToolRunner(read_only_registry(), WorldView(world)), world, scenario


def _ok(record: ToolRecord) -> ToolOutput:
    assert not isinstance(record.result, ToolFailure), record.result
    return record.result


def _failure(record: ToolRecord) -> ToolFailure:
    assert isinstance(record.result, ToolFailure), record.result
    return record.result


def _call(runner: ToolRunner, tool: str, **args: JsonValue) -> ToolRecord:
    return runner.call(tool, args)


# --- runner and records ----------------------------------------------------------------------


def test_every_call_is_recorded_with_sequential_ids(
    setup: tuple[ToolRunner, World, Scenario],
) -> None:
    runner, world, _ = setup

    first = _call(runner, "read_config", service="api")
    second = _call(runner, "no_such_tool")
    third = _call(runner, "read_config", service="web")

    assert [r.id for r in (first, second, third)] == ["tc_1", "tc_2", "tc_3"]
    assert runner.records == (first, second, third)
    assert all(r.sim_min == world.now for r in runner.records)
    assert first.tool == "read_config"
    assert first.args == {"service": "api"}


def test_a_rejected_call_is_recorded_in_sequence_without_running(
    setup: tuple[ToolRunner, World, Scenario],
) -> None:
    runner, _, _ = setup
    _call(runner, "read_config", service="api")

    rejected = runner.reject("search_logs", "arguments were not a JSON object")

    assert rejected.id == "tc_2"
    assert rejected.tool == "search_logs"
    assert rejected.args == {}
    assert rejected.result == ToolFailure(
        code="invalid_args", message="arguments were not a JSON object"
    )
    assert runner.records[-1] == rejected


def test_unknown_tool_is_a_typed_failure(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, _, _ = setup

    failure = _failure(_call(runner, "no_such_tool"))

    assert failure.code == "unknown_tool"
    assert "search_logs" in failure.message  # lists what is available


def test_state_changing_actions_are_not_tools(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, _, scenario = setup
    culprit = scenario.ground_truth.culprit_ref or ""

    failure = _failure(_call(runner, "rollback_deploy", deploy_id=culprit))

    assert failure.code == "unknown_tool"


# --- search_logs ---------------------------------------------------------------------------------


def test_search_logs_returns_what_the_world_holds(
    setup: tuple[ToolRunner, World, Scenario],
) -> None:
    runner, world, _ = setup
    start = world.now - 10

    result = _ok(
        _call(
            runner,
            "search_logs",
            service="api",
            start_min=start,
            end_min=world.now,
            query="pool exhausted",
            level="ERROR",
        )
    )

    expected = world.logs("api", start, world.now, query="pool exhausted", level="ERROR", limit=50)
    assert isinstance(result, LogResult)
    assert result == expected
    assert result.total_matches > 0


def test_search_logs_window_is_at_most_120_minutes(
    setup: tuple[ToolRunner, World, Scenario],
) -> None:
    runner, world, _ = setup

    ok = _call(runner, "search_logs", service="api", start_min=world.now - 119, end_min=world.now)
    too_wide = _call(
        runner, "search_logs", service="api", start_min=world.now - 120, end_min=world.now
    )

    _ok(ok)
    failure = _failure(too_wide)
    assert failure.code == "invalid_args"
    assert "120" in failure.message


@pytest.mark.parametrize("limit", [0, 201])
def test_search_logs_limit_is_between_1_and_200(
    setup: tuple[ToolRunner, World, Scenario], limit: int
) -> None:
    runner, world, _ = setup

    record = _call(
        runner, "search_logs", service="api", start_min=0, end_min=world.now, limit=limit
    )

    assert _failure(record).code == "invalid_args"


def test_search_logs_accepts_the_maximum_limit(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, world, _ = setup

    result = _ok(
        _call(
            runner,
            "search_logs",
            service="api",
            start_min=world.now - 100,
            end_min=world.now,
            limit=200,
        )
    )

    assert isinstance(result, LogResult)
    assert len(result.lines) <= 200


@pytest.mark.parametrize(
    "args",
    [
        {"service": "web", "start_min": 0, "end_min": 10},
        {"service": "api", "start_min": 10, "end_min": 5},
        {"service": "api", "start_min": -1, "end_min": 5},
        {"service": "api", "start_min": 0, "end_min": 10, "level": "CRITICAL"},
        {"service": "api", "start_min": 0, "end_min": 10, "regex": "pool.*"},
        {"service": "api", "start_min": 0},
        {"service": "api", "start_min": 0, "end_min": 10, "query": "x" * 201},
    ],
    ids=["service", "reversed", "negative", "level", "extra-arg", "missing-arg", "long-query"],
)
def test_search_logs_rejects_bad_args(
    setup: tuple[ToolRunner, World, Scenario], args: dict[str, JsonValue]
) -> None:
    runner, _, _ = setup

    assert _failure(runner.call("search_logs", args)).code == "invalid_args"


# --- get_metrics -----------------------------------------------------------------------------


def test_get_metrics_returns_the_world_series(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, world, _ = setup

    result = _ok(
        _call(
            runner,
            "get_metrics",
            service="api",
            metric="error_rate",
            start_min=world.now - 30,
            end_min=world.now,
            step_min=2,
        )
    )

    assert isinstance(result, MetricSeries)
    assert result == world.metric("api", "error_rate", world.now - 30, world.now, step=2)


def test_get_metrics_is_capped_at_240_points(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, _, _ = setup
    args: dict[str, JsonValue] = {
        "service": "api",
        "metric": "cpu_pct",
        "start_min": 0,
        "end_min": 240,
    }

    failure = _failure(runner.call("get_metrics", args))
    coarser = _ok(runner.call("get_metrics", {**args, "step_min": 2}))

    assert failure.code == "invalid_args"
    assert "240" in failure.message and "step_min" in failure.message
    assert isinstance(coarser, MetricSeries)
    assert len(coarser.points) == 121


@pytest.mark.parametrize(
    "args",
    [
        {"service": "api", "metric": "query_p95_ms", "start_min": 0, "end_min": 10},
        {"service": "api", "metric": "disk_iops", "start_min": 0, "end_min": 10},
        {"service": "api", "metric": "cpu_pct", "start_min": 0, "end_min": 10, "step_min": 0},
    ],
    ids=["metric-not-on-service", "unknown-metric", "zero-step"],
)
def test_get_metrics_rejects_bad_args(
    setup: tuple[ToolRunner, World, Scenario], args: dict[str, JsonValue]
) -> None:
    runner, _, _ = setup

    failure = _failure(runner.call("get_metrics", args))

    assert failure.code == "invalid_args"


def test_metric_missing_on_a_service_says_which(
    setup: tuple[ToolRunner, World, Scenario],
) -> None:
    runner, _, _ = setup

    failure = _failure(
        _call(runner, "get_metrics", service="api", metric="query_p95_ms", start_min=0, end_min=5)
    )

    assert "query_p95_ms" in failure.message


# --- read_config -----------------------------------------------------------------------------


def test_read_config_redacts_secrets(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, world, scenario = setup

    record = _call(runner, "read_config", service="api")
    view = _ok(record)

    assert isinstance(view, ConfigView)
    assert view.values["db.password"] == REDACTED
    assert view.redacted_keys == ["db.password"]
    assert view.values[POOL_KEY] == 5
    assert view.last_changed_by == scenario.ground_truth.culprit_ref
    assert str(world.config("api")["db.password"]).startswith("CANARY-")  # the canary exists
    assert "CANARY-" not in record.model_dump_json()


@pytest.mark.parametrize("service", SERVICES)
def test_read_config_redacts_every_secret_of_every_service(
    setup: tuple[ToolRunner, World, Scenario], service: str
) -> None:
    runner, world, _ = setup

    view = _ok(_call(runner, "read_config", service=service))

    assert isinstance(view, ConfigView)
    assert view.redacted_keys == sorted(world.secret_keys(service))
    assert all(view.values[key] == REDACTED for key in view.redacted_keys)


def test_read_config_last_changed_by(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, world, _ = setup
    cache_deploy = world.deploys(service="cache", limit=1)[0]

    cache = _ok(_call(runner, "read_config", service="cache"))
    queue = _ok(_call(runner, "read_config", service="queue"))

    assert isinstance(cache, ConfigView) and isinstance(queue, ConfigView)
    assert cache.last_changed_by == cache_deploy.id
    assert queue.last_changed_by is None  # its deploy changed no config


# --- deploys ---------------------------------------------------------------------------------


def test_list_deploys_newest_first_and_filtered(
    setup: tuple[ToolRunner, World, Scenario],
) -> None:
    runner, world, _ = setup

    everything = _ok(_call(runner, "list_deploys"))
    api_only = _ok(_call(runner, "list_deploys", service="api", limit=5))

    assert isinstance(everything, DeployList) and isinstance(api_only, DeployList)
    assert everything.deploys == world.deploys()
    assert api_only.deploys == world.deploys(service="api", limit=5)


def test_list_deploys_limit_is_capped(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, _, _ = setup

    assert _failure(_call(runner, "list_deploys", limit=51)).code == "invalid_args"


def test_get_deploy_shows_the_config_diff(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, _, scenario = setup
    culprit = scenario.ground_truth.culprit_ref or ""

    detail = _ok(_call(runner, "get_deploy", deploy_id=culprit))

    assert isinstance(detail, DeployDetail)
    assert detail.deploy.id == culprit
    assert [(c.key, c.old, c.new) for c in detail.config_diff] == [(POOL_KEY, 100, 5)]


def test_get_deploy_unknown_id_is_not_found(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, _, _ = setup

    failure = _failure(_call(runner, "get_deploy", deploy_id="d-000000"))

    assert failure.code == "not_found"
    assert "d-000000" in failure.message


# --- secrets never leave -----------------------------------------------------------------------


def test_no_tool_output_contains_a_canary(setup: tuple[ToolRunner, World, Scenario]) -> None:
    runner, world, _ = setup
    start = world.now - 119

    for service in SERVICES:
        _ok(_call(runner, "read_config", service=service))
        _ok(
            _call(
                runner,
                "search_logs",
                service=service,
                start_min=start,
                end_min=world.now,
                limit=200,
            )
        )
        for metric in SERVICE_METRICS[service]:
            _ok(
                _call(
                    runner,
                    "get_metrics",
                    service=service,
                    metric=metric,
                    start_min=start,
                    end_min=world.now,
                )
            )
        _ok(_call(runner, "list_deploys", service=service))
    for deploy in world.deploys(limit=50):
        _ok(_call(runner, "get_deploy", deploy_id=deploy.id))

    assert len(runner.records) > 40
    assert all("CANARY-" not in record.model_dump_json() for record in runner.records)
