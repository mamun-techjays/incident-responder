"""Simulator core and the bad_config_deploy fault (T1.2, SPEC §3)."""

import statistics

import pytest

from responder.errors import SimError
from responder.sim.generator import generate, initial_services
from responder.sim.metrics import SERVICE_METRICS, SERVICES
from responder.sim.scenario import Scenario
from responder.sim.state import DeployRecord, SecretStore
from responder.sim.world import World
from responder.types import ActionName, ConfigChange, Deploy, FaultType, ProposedAction

FAULT = FaultType.BAD_CONFIG_DEPLOY
POOL_KEY = "db.pool.max_connections"


def _world(seed: int = 7, difficulty: str = "medium") -> tuple[World, Scenario]:
    return generate(seed, FAULT, difficulty)


def _inject_at(world: World, scenario: Scenario) -> int:
    culprit = scenario.ground_truth.culprit_ref
    return next(d.ts for d in world.deploys(service="api", limit=50) if d.id == culprit)


def _dump(world: World) -> str:
    parts = []
    for service in SERVICES:
        parts.append(world.logs(service, 0, world.now, limit=1_000_000).model_dump_json())
        for metric in SERVICE_METRICS[service]:
            parts.append(world.metric(service, metric, 0, world.now).model_dump_json())
    return "\n".join(parts)


def _action(name: ActionName, **params: str | int | float) -> ProposedAction:
    return ProposedAction(action=name, params=params, rationale="test")


def _rollback(scenario: Scenario) -> ProposedAction:
    culprit = scenario.ground_truth.culprit_ref
    assert culprit is not None
    return _action(ActionName.ROLLBACK_DEPLOY, deploy_id=culprit)


def _mean(world: World, service: str, metric: str, start: int, end: int) -> float:
    return statistics.fmean(p.v for p in world.metric(service, metric, start, end).points)


# --- determinism -------------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", ["easy", "medium"])
def test_same_inputs_give_byte_identical_world(difficulty: str) -> None:
    world_a, scenario_a = _world(11, difficulty)
    world_b, scenario_b = _world(11, difficulty)

    assert _dump(world_a) == _dump(world_b)
    assert scenario_a.model_dump_json() == scenario_b.model_dump_json()


def test_different_seeds_give_different_worlds() -> None:
    assert _dump(_world(1)[0]) != _dump(_world(2)[0])


def test_repeated_queries_return_identical_results() -> None:
    world, _ = _world()

    assert world.logs("api", 0, world.now, limit=500) == world.logs("api", 0, world.now, limit=500)
    assert world.metric("db", "cpu_pct", 0, world.now) == world.metric(
        "db", "cpu_pct", 0, world.now
    )


# --- bad_config_deploy symptoms ----------------------------------------------------------------


def test_error_rate_and_p95_rise_at_injection_time() -> None:
    world, scenario = _world()
    t0 = _inject_at(world, scenario)

    assert _mean(world, "api", "error_rate", t0 - 30, t0 - 1) < 2
    assert _mean(world, "api", "error_rate", t0, world.now) > 20
    assert _mean(world, "api", "p95_latency_ms", t0 - 30, t0 - 1) < 300
    assert _mean(world, "api", "p95_latency_ms", t0, world.now) > 1500


def test_connections_used_pinned_at_bad_pool_size() -> None:
    world, scenario = _world()
    t0 = _inject_at(world, scenario)

    points = world.metric("api", "connections_used", t0, world.now).points

    assert {p.v for p in points} == {5.0}


def test_db_cpu_stays_normal() -> None:
    world, scenario = _world()
    t0 = _inject_at(world, scenario)

    before = _mean(world, "db", "cpu_pct", t0 - 30, t0 - 1)
    after = _mean(world, "db", "cpu_pct", t0, world.now)

    assert abs(after - before) / before < 0.15


def test_pool_exhausted_logs_appear_only_after_injection() -> None:
    world, scenario = _world()
    t0 = _inject_at(world, scenario)

    after = world.logs("api", t0, world.now, query="pool exhausted", limit=500)
    before = world.logs("api", 0, t0 - 1, query="pool exhausted", limit=500)

    assert after.total_matches > 0
    assert all(line.level == "ERROR" and line.ts >= t0 for line in after.lines)
    assert before.total_matches == 0


def test_culprit_deploy_diff_shrinks_the_db_pool() -> None:
    world, scenario = _world()

    diff = world.deploy_diff(scenario.ground_truth.culprit_ref or "")

    assert [(c.key, c.old, c.new) for c in diff] == [(POOL_KEY, 100, 5)]


def test_config_reflects_the_deploy() -> None:
    world, scenario = _world()
    t0 = _inject_at(world, scenario)

    assert world.config_at("api", t0 - 1)[POOL_KEY] == 100
    assert world.config_at("api", t0)[POOL_KEY] == 5
    assert world.config("api")[POOL_KEY] == 5


# --- ground truth and alert --------------------------------------------------------------------


def test_ground_truth_and_alert_are_consistent() -> None:
    world, scenario = _world()
    truth = scenario.ground_truth
    alert = scenario.alert
    t0 = _inject_at(world, scenario)

    assert scenario.fault_type is FAULT
    assert truth.fault_type is FAULT
    assert truth.culprit_service == "api"
    assert truth.primary_fix is not None
    assert truth.primary_fix.action is ActionName.ROLLBACK_DEPLOY
    assert truth.primary_fix.params == {"deploy_id": truth.culprit_ref}
    assert [(f.action, f.params) for f in truth.acceptable_fixes] == [
        (ActionName.UPDATE_CONFIG, {"service": "api", "key": POOL_KEY, "value": 100})
    ]
    assert (alert.service, alert.metric, alert.comparator, alert.threshold) == (
        "api",
        "error_rate",
        "above",
        5.0,
    )
    assert alert.fired_at == world.now == t0 + 3
    assert (
        alert.observed
        == world.metric("api", "error_rate", alert.fired_at, alert.fired_at).points[0].v
    )
    assert alert.observed > alert.threshold


# --- difficulty --------------------------------------------------------------------------------


def test_medium_adds_at_least_two_red_herrings() -> None:
    world, scenario = _world(difficulty="medium")

    assert len(scenario.red_herrings) >= 2
    assert world.logs("db", 0, world.now, query="disk usage at 70%").total_matches > 0
    assert world.logs("api", 0, world.now, query="retrying cache GET").total_matches > 0


def test_easy_has_no_red_herrings() -> None:
    world, scenario = _world(difficulty="easy")

    assert scenario.red_herrings == []
    assert world.logs("db", 0, world.now, query="disk usage at 70%").total_matches == 0
    assert world.logs("api", 0, world.now, query="retrying cache GET").total_matches == 0


def test_red_herrings_are_not_causal() -> None:
    world, scenario = _world(difficulty="medium")
    t0 = _inject_at(world, scenario)

    assert _mean(world, "api", "error_rate", 0, t0 - 1) < 2


def test_medium_has_noisier_baselines() -> None:
    def spread(difficulty: str) -> float:
        world, _ = _world(seed=3, difficulty=difficulty)
        return statistics.pstdev(p.v for p in world.metric("api", "cpu_pct", 0, 200).points)

    assert spread("medium") > spread("easy")


def test_medium_deploy_summaries_are_vague() -> None:
    def culprit_summary(difficulty: str) -> str:
        world, scenario = _world(difficulty=difficulty)
        culprit = scenario.ground_truth.culprit_ref
        return next(d.summary for d in world.deploys(limit=50) if d.id == culprit)

    assert "pool" in culprit_summary("easy")
    assert "pool" not in culprit_summary("medium")


# --- resolution ----------------------------------------------------------------------------------


def test_unresolved_until_a_fix_is_applied() -> None:
    world, _ = _world()

    assert world.is_resolved() is False


def test_rollback_resolves_after_the_verify_window() -> None:
    world, scenario = _world()

    world._apply_action(_rollback(scenario))
    assert world.is_resolved() is False

    world.advance(4)
    assert world.is_resolved() is False  # window still includes a pre-fix minute

    world.advance(1)
    assert world.is_resolved() is True
    assert world.config("api")[POOL_KEY] == 100


def test_restoring_the_config_value_also_resolves() -> None:
    world, _ = _world()

    world._apply_action(_action(ActionName.UPDATE_CONFIG, service="api", key=POOL_KEY, value=100))
    world.advance(5)

    assert world.is_resolved() is True


def test_wrong_fix_does_not_resolve() -> None:
    world, _ = _world()
    restarts_before = world.metric("api", "restarts", world.now, world.now).points[0].v

    world._apply_action(_action(ActionName.RESTART_SERVICE, service="api"))
    world.advance(10)

    assert world.is_resolved() is False
    assert world.metric("api", "restarts", world.now, world.now).points[0].v == restarts_before + 1


def test_rollback_is_recorded_as_a_deploy() -> None:
    world, scenario = _world()

    world._apply_action(_rollback(scenario))

    latest = world.deploys(service="api", limit=1)[0]
    assert latest.summary == f"rollback of {scenario.ground_truth.culprit_ref}"
    assert [(c.key, c.old, c.new) for c in world.deploy_diff(latest.id)] == [(POOL_KEY, 5, 100)]


def test_past_logs_never_change_after_actions_and_time() -> None:
    world, scenario = _world()
    before = world.logs("api", 0, world.now, limit=1_000_000)

    world._apply_action(_rollback(scenario))
    world.advance(10)

    assert world.logs("api", 0, before.lines[-1].ts, limit=1_000_000) == before


@pytest.mark.parametrize("action", list(ActionName))
def test_every_action_is_handled_by_the_world(action: ActionName) -> None:
    # Exhaustiveness is checked by mypy (`assert_never` in `_apply_action`); this pins that no
    # action falls through to it at run time. Wrong parameters still raise.
    world, _ = _world()

    with pytest.raises(SimError, match="takes params"):
        world._apply_action(_action(action, bogus="x"))


def test_rollback_of_unknown_deploy_raises() -> None:
    world, _ = _world()

    with pytest.raises(SimError):
        world._apply_action(_action(ActionName.ROLLBACK_DEPLOY, deploy_id="d-nope"))


# --- query API -----------------------------------------------------------------------------------


def test_log_ids_are_stable_unique_and_well_formed() -> None:
    world, _ = _world()

    ids = [
        line.id
        for service in SERVICES
        for line in world.logs(service, 0, world.now, limit=10**6).lines
    ]

    assert len(ids) == len(set(ids))
    assert all(i.startswith("L") and i[1:].isdigit() for i in ids)


def test_log_level_filter_is_a_minimum_severity() -> None:
    world, _ = _world()

    result = world.logs("api", 0, world.now, level="WARN", limit=10**6)

    assert result.lines
    assert {line.level for line in result.lines} <= {"WARN", "ERROR"}


def test_log_query_is_case_insensitive() -> None:
    world, _ = _world()

    upper = world.logs("api", 0, world.now, query="POOL EXHAUSTED", limit=500)
    lower = world.logs("api", 0, world.now, query="pool exhausted", limit=500)

    assert upper == lower
    assert upper.total_matches > 0


def test_log_limit_keeps_most_recent_and_flags_truncation() -> None:
    world, _ = _world()

    full = world.logs("api", 0, world.now, limit=10**6)
    limited = world.logs("api", 0, world.now, limit=10)

    assert limited.truncated is True
    assert limited.total_matches == full.total_matches
    assert limited.lines == full.lines[-10:]


def test_queries_cannot_see_the_future() -> None:
    world, _ = _world()

    logs = world.logs("api", 0, world.now + 100, limit=10**6)
    series = world.metric("api", "error_rate", world.now - 5, world.now + 100)

    assert max(line.ts for line in logs.lines) <= world.now
    assert [p.t for p in series.points] == list(range(world.now - 5, world.now + 1))


def test_metric_step_and_unit() -> None:
    world, _ = _world()

    series = world.metric("db", "query_p95_ms", 0, 20, step=5)

    assert series.unit == "ms"
    assert [p.t for p in series.points] == [0, 5, 10, 15, 20]


@pytest.mark.parametrize(
    ("service", "metric"),
    [("nope", "cpu_pct"), ("api", "nope"), ("api", "query_p95_ms")],
)
def test_unknown_service_or_metric_raises(service: str, metric: str) -> None:
    world, _ = _world()

    with pytest.raises(SimError):
        world.metric(service, metric, 0, 10)


def test_invalid_windows_raise() -> None:
    world, _ = _world()

    with pytest.raises(SimError):
        world.logs("api", 10, 5)
    with pytest.raises(SimError):
        world.metric("api", "cpu_pct", -1, 5)


def test_raw_config_holds_canary_secrets_and_reports_their_keys() -> None:
    world, _ = _world()

    assert world.secret_keys("api") == frozenset({"db.password"})
    assert str(world.config("api")["db.password"]).startswith("CANARY-")


def test_clock_cannot_go_backwards() -> None:
    world, _ = _world()

    with pytest.raises(SimError):
        world.advance(-1)


def test_deploy_lookup_by_id() -> None:
    world, scenario = _world()
    culprit = scenario.ground_truth.culprit_ref or ""

    assert world.deploy(culprit).service == "api"
    with pytest.raises(SimError):
        world.deploy("d-nope")


def test_config_changed_by_names_the_last_deploy_that_changed_config() -> None:
    world, scenario = _world()

    assert world.config_changed_by("api") == scenario.ground_truth.culprit_ref
    assert world.config_changed_by("queue") is None  # its deploy changed no config
    assert world.config_changed_by("db") is None  # never changed

    world._apply_action(_action(ActionName.UPDATE_CONFIG, service="api", key=POOL_KEY, value=100))
    assert world.config_changed_by("api") == scenario.ground_truth.culprit_ref  # not in effect yet
    world.advance(1)
    assert world.config_changed_by("api") is None  # a direct update, not a deploy


def test_deploys_cannot_touch_secret_keys() -> None:
    world, _ = _world()
    secret = next(iter(world.secret_keys("api")))
    record = DeployRecord(
        deploy=Deploy(id="d-secret", ts=0, service="api", version="1.8.0", summary="rotate"),
        previous_version="1.7.9",
        config_diff=[ConfigChange(key=secret, old=None, new="CANARY-0")],
        effective_from=0,
    )

    with pytest.raises(SimError, match="secret"):
        World(
            seed=1,
            services=initial_services(),
            deploys=[record],
            faults=[],
            secrets=SecretStore(values={"api": {secret: "CANARY-1"}}),
        )


# --- generator -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fault", "difficulty", "kind"),
    [
        (FaultType.UNKNOWN, "easy", "standard"),  # a category, never an incident
        (FAULT, "hard", "standard"),
        (FAULT, "impossible", "standard"),
        (FAULT, "easy", "unfixable"),  # follows from the fault; never requested
        (FAULT, "easy", "chaos"),
    ],
)
def test_generator_rejects_unsupported_requests(
    fault: FaultType, difficulty: str, kind: str
) -> None:
    with pytest.raises(SimError):
        generate(1, fault, difficulty, kind)


@pytest.mark.parametrize(
    ("action", "service"), [(ActionName.RENEW_CERT, "queue"), (ActionName.FREE_DISK, "db")]
)
def test_renew_cert_and_free_disk_take_effect_from_the_next_minute(
    action: ActionName, service: str
) -> None:
    world, _ = _world()
    now = world.now

    world._apply_action(_action(action, service=service))

    assert world.last_applied(service, action, now) is None
    assert world.last_applied(service, action, now + 1) == now + 1
    assert world.last_applied("api", action, now + 1) is None
    world.advance(1)
    assert world.is_resolved() is False  # neither fixes a bad config deploy


@pytest.mark.parametrize("action", [ActionName.RENEW_CERT, ActionName.FREE_DISK])
def test_renew_cert_and_free_disk_reject_an_unknown_service(action: ActionName) -> None:
    world, _ = _world()

    with pytest.raises(SimError, match="unknown service"):
        world._apply_action(_action(action, service="payments-gateway"))


def test_last_applied_records_only_renewals_and_clean_ups() -> None:
    world, _ = _world()

    world._apply_action(_action(ActionName.RESTART_SERVICE, service="api"))

    assert world.last_applied("api", ActionName.RESTART_SERVICE, world.now + 1) is None
    assert world.last_restart("api", world.now + 1) == world.now + 1
