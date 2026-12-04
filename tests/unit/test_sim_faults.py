"""The `memory_leak` and `missing_index` faults, and what every supported fault shares (T1.8).

SPEC §3.3. Each fault needs distinct, discriminating symptoms, a red herring at `medium`, a correct
ground truth and fixes that behave: the right ones clear the alert, wrong ones do not.
"""

import re
import statistics
from itertools import pairwise

import pytest

from responder.errors import SimError
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.sim.metrics import SERVICE_METRICS, SERVICES
from responder.sim.scenario import Scenario
from responder.sim.world import World
from responder.types import ActionName, ConfigChange, Deploy, FaultName, FaultType, ProposedAction

LEAK = FaultName.MEMORY_LEAK
INDEX = FaultName.MISSING_INDEX
INDEX_KEY = "index.orders.customer_id"
DISK = FaultName.DISK_FULL
CERT = FaultName.EXPIRED_CERT
OUTAGE = FaultName.EXTERNAL_OUTAGE
TIMEOUT = FaultName.DOWNSTREAM_TIMEOUT
TIMEOUT_KEY = "upstream.timeout_ms"
CONN_LEAK = FaultName.CONNECTION_LEAK
FULL_POOL_LINE = "timeout acquiring db connection from pool (100/100 in use)"
SMALL_CACHE = FaultName.CACHE_TOO_SMALL
CASCADE = FaultName.CASCADING_FAILURE
SEEDS = (1, 2, 3, 4, 5)
DIFFICULTIES = ("easy", "medium")

# What each fault's alert watches: (service, metric, threshold), all "above". Twins share a rule on
# purpose (several incidents alert on api error_rate), so a world is checked against each distinct
# rule once: its own rule fires, and every other rule stays quiet.
ALERTS: dict[FaultName, tuple[str, str, float]] = {
    FaultName.BAD_CONFIG_DEPLOY: ("api", "error_rate", 5.0),
    LEAK: ("api", "memory_pct", 90.0),
    INDEX: ("db", "query_p95_ms", 1000.0),
    FaultName.DISK_FULL: ("db", "disk_pct", 95.0),
    FaultName.EXPIRED_CERT: ("queue", "error_rate", 5.0),
    FaultName.EXTERNAL_OUTAGE: ("api", "error_rate", 5.0),
    FaultName.DOWNSTREAM_TIMEOUT: ("api", "error_rate", 5.0),
    FaultName.CONNECTION_LEAK: ("api", "error_rate", 5.0),
    FaultName.CACHE_TOO_SMALL: ("api", "p95_latency_ms", 3000.0),
    CASCADE: ("queue", "error_rate", 5.0),
}


def _world(fault: FaultName, seed: int = 7, difficulty: str = "medium") -> tuple[World, Scenario]:
    return generate(seed, fault, difficulty)


def _action(name: ActionName, **params: str | int | float) -> ProposedAction:
    return ProposedAction(action=name, params=params, rationale="test")


def _fault_deploy(world: World, scenario: Scenario) -> Deploy:
    """The deploy that injected the fault: the only deploy to the culprit service."""
    [deploy] = world.deploys(service=scenario.ground_truth.culprit_service, limit=50)
    return deploy


def _values(world: World, service: str, metric: str, start: int, end: int) -> list[float]:
    return [point.v for point in world.metric(service, metric, start, end).points]


def _mean(world: World, service: str, metric: str, start: int, end: int) -> float:
    return statistics.fmean(_values(world, service, metric, start, end))


def _dump(world: World, end: int) -> str:
    parts = []
    for service in SERVICES:
        parts.append(world.logs(service, 0, end, limit=1_000_000).model_dump_json())
        for metric in SERVICE_METRICS[service]:
            parts.append(world.metric(service, metric, 0, end).model_dump_json())
    return "\n".join(parts)


def _primary(scenario: Scenario) -> ProposedAction:
    fix = scenario.ground_truth.primary_fix
    assert fix is not None
    return fix


def _rules() -> list[tuple[str, str, float]]:
    """Every distinct alert rule, once."""
    return list(dict.fromkeys(ALERTS.values()))


# Incidents with a fix (an outside cause has none), and those that also accept another fix.
FIXABLE = tuple(f for f in SUPPORTED_FAULTS if _world(f)[1].ground_truth.primary_fix is not None)
WITH_ALTERNATIVES = tuple(f for f in FIXABLE if _world(f)[1].ground_truth.acceptable_fixes)


# --- every supported fault ---------------------------------------------------------------------


def test_every_supported_fault_has_its_alert_listed_here() -> None:
    assert set(ALERTS) == set(SUPPORTED_FAULTS)


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
@pytest.mark.parametrize("fault", SUPPORTED_FAULTS)
def test_same_inputs_give_a_byte_identical_world(fault: FaultName, difficulty: str) -> None:
    world_a, scenario_a = _world(fault, 11, difficulty)
    world_b, scenario_b = _world(fault, 11, difficulty)

    assert _dump(world_a, world_a.now) == _dump(world_b, world_b.now)
    assert scenario_a.model_dump_json() == scenario_b.model_dump_json()


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
@pytest.mark.parametrize("fault", SUPPORTED_FAULTS)
def test_each_fault_trips_only_its_own_alert(fault: FaultName, difficulty: str) -> None:
    for seed in SEEDS:
        world, scenario = _world(fault, seed, difficulty)
        alert = scenario.alert

        own = ALERTS[fault]
        assert (alert.service, alert.metric, alert.threshold) == own
        assert alert.comparator == "above" and alert.fired_at == world.now
        for rule in _rules():
            service, metric, threshold = rule
            recent = _values(world, service, metric, world.now - 3, world.now)
            if rule == own:
                assert all(v > threshold for v in recent), (seed, service, metric, recent)
            else:
                assert all(v <= threshold for v in recent), (seed, service, metric, recent)


@pytest.mark.parametrize("fault", SUPPORTED_FAULTS)
def test_the_alert_reports_the_value_observed_when_it_fired(fault: FaultName) -> None:
    world, scenario = _world(fault)
    alert = scenario.alert

    assert alert.observed == _values(world, alert.service, alert.metric, world.now, world.now)[0]
    assert alert.observed > alert.threshold


@pytest.mark.parametrize("fault", SUPPORTED_FAULTS)
def test_the_alert_never_clears_without_a_fix(fault: FaultName) -> None:
    world, _ = _world(fault)

    assert world.is_resolved() is False
    world.advance(30)
    assert world.is_resolved() is False


@pytest.mark.parametrize("fault", FIXABLE)
def test_the_primary_fix_resolves_after_the_verify_window(fault: FaultName) -> None:
    world, scenario = _world(fault)

    world._apply_action(_primary(scenario))
    world.advance(4)
    assert world.is_resolved() is False  # the window still holds a minute from before the fix

    world.advance(1)
    assert world.is_resolved() is True


def test_some_incidents_accept_more_than_one_fix() -> None:
    assert len(WITH_ALTERNATIVES) >= 3


@pytest.mark.parametrize("fault", WITH_ALTERNATIVES)
def test_every_acceptable_fix_resolves(fault: FaultName) -> None:
    _, scenario = _world(fault)

    for fix in scenario.ground_truth.acceptable_fixes:
        world, _ = _world(fault)
        world._apply_action(fix)
        world.advance(5)
        assert world.is_resolved() is True, fix


@pytest.mark.parametrize("fault", FIXABLE)
def test_the_past_never_changes_after_a_fix(fault: FaultName) -> None:
    world, scenario = _world(fault)
    then = world.now
    before = _dump(world, then)

    world._apply_action(_primary(scenario))
    world.advance(30)

    assert _dump(world, then) == before


@pytest.mark.parametrize("fault", [LEAK, INDEX])
def test_unrelated_fixes_do_not_resolve(fault: FaultName) -> None:
    probe, _ = _world(fault)
    [cache_deploy] = probe.deploys(service="cache", limit=50)
    wrong = [
        _action(ActionName.ROLLBACK_DEPLOY, deploy_id=cache_deploy.id),
        _action(ActionName.RESTART_SERVICE, service="queue"),
        _action(ActionName.UPDATE_CONFIG, service="api", key="cache.ttl_s", value=600),
        _action(ActionName.UPDATE_CONFIG, service="db", key="max_connections", value=400),
    ]
    wrong.append(
        _action(ActionName.RESTART_SERVICE, service="db")  # db restarts do not rebuild an index
        if fault is INDEX
        else _action(ActionName.CREATE_INDEX, table="orders", column="status")
    )

    for action in wrong:
        world, _ = _world(fault)
        world._apply_action(action)
        world.advance(10)
        assert world.is_resolved() is False, action


@pytest.mark.parametrize("fault", [LEAK, INDEX])
def test_easy_has_no_red_herrings(fault: FaultName) -> None:
    world, scenario = _world(fault, difficulty="easy")

    assert scenario.red_herrings == []
    assert world.logs("cache", 0, world.now, query="evicting keys").total_matches == 0
    assert world.logs("db", 0, world.now, query="on reports").total_matches == 0


# --- memory_leak -------------------------------------------------------------------------------


def test_leak_deploy_changes_no_config_and_ships_a_new_version() -> None:
    world, scenario = _world(LEAK)
    deploy = _fault_deploy(world, scenario)

    assert deploy.id == scenario.ground_truth.culprit_ref
    assert world.deploy_diff(deploy.id) == []
    assert world.version_at("api", deploy.ts - 1) == "1.8.0"
    assert world.version_at("api", world.now) == deploy.version == "1.8.1"


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_leak_memory_is_normal_before_the_deploy_and_climbs_steadily_after(
    difficulty: str,
) -> None:
    for seed in SEEDS:
        world, scenario = _world(LEAK, seed, difficulty)
        t0 = _fault_deploy(world, scenario).ts

        before = _values(world, "api", "memory_pct", 0, t0 - 1)
        after = _values(world, "api", "memory_pct", t0, world.now)
        blocks = [statistics.fmean(after[i : i + 20]) for i in range(0, len(after) - 19, 20)]

        assert max(before) < 65
        assert len(blocks) >= 4
        assert all(later > earlier for earlier, later in pairwise(blocks))


def test_leak_logs_gc_pauses_but_no_out_of_memory_error_yet() -> None:
    world, scenario = _world(LEAK)
    t0 = _fault_deploy(world, scenario).ts

    gc = world.logs("api", 0, world.now, query="GC pause", limit=1000)

    assert gc.total_matches > 10
    assert all(line.level == "WARN" for line in gc.lines)
    assert min(line.ts for line in gc.lines) > t0
    assert world.logs("api", 0, world.now, query="out of memory").total_matches == 0


def test_leak_saturates_with_out_of_memory_errors_and_never_restarts_by_itself() -> None:
    world, _ = _world(LEAK)

    world.advance(150)
    start = world.now - 30

    assert min(_values(world, "api", "memory_pct", start, world.now)) >= 95
    assert max(_values(world, "api", "memory_pct", start, world.now)) <= 99
    assert min(_values(world, "api", "error_rate", start, world.now)) > 5
    errors = world.logs("api", start, world.now, query="out of memory", level="ERROR")
    assert errors.total_matches > 0
    assert set(_values(world, "api", "restarts", 0, world.now)) == {0}
    assert world.is_resolved() is False


def test_leak_restart_is_a_mitigation_the_alert_comes_back() -> None:
    world, _ = _world(LEAK)

    world._apply_action(_action(ActionName.RESTART_SERVICE, service="api"))
    world.advance(5)
    assert world.is_resolved() is True
    assert _values(world, "api", "memory_pct", world.now, world.now)[0] < 65

    world.advance(200)
    assert world.is_resolved() is False


def test_leak_rollback_stops_the_leak_for_good() -> None:
    world, scenario = _world(LEAK)
    deploy = _fault_deploy(world, scenario)

    world._apply_action(_action(ActionName.ROLLBACK_DEPLOY, deploy_id=deploy.id))
    world.advance(200)

    assert world.is_resolved() is True
    assert world.version_at("api", world.now) == "1.8.0"
    assert max(_values(world, "api", "memory_pct", world.now - 150, world.now)) < 65


def test_leak_ground_truth() -> None:
    world, scenario = _world(LEAK)
    deploy = _fault_deploy(world, scenario)
    truth = scenario.ground_truth

    assert (truth.fault_type, truth.culprit_service, truth.culprit_ref) == (
        FaultType.MEMORY_LEAK,
        "api",
        deploy.id,
    )
    assert _primary(scenario).action is ActionName.ROLLBACK_DEPLOY
    assert _primary(scenario).params == {"deploy_id": deploy.id}
    assert [(f.action, f.params) for f in truth.acceptable_fixes] == [
        (ActionName.RESTART_SERVICE, {"service": "api"})
    ]


def test_leak_medium_summary_is_vague() -> None:
    def summary(difficulty: str) -> str:
        world, scenario = _world(LEAK, difficulty=difficulty)
        return _fault_deploy(world, scenario).summary

    assert "cache" in summary("easy")
    assert summary("medium") == "release 1.8.1"


def test_leak_red_herring_is_cache_memory_high_but_flat() -> None:
    world, scenario = _world(LEAK, difficulty="medium")

    cache = _values(world, "cache", "memory_pct", 0, world.now)

    assert 80 < statistics.fmean(cache) < 90
    assert max(cache) < 90 and statistics.pstdev(cache) < 2
    assert world.logs("cache", 0, world.now, query="evicting keys", level="WARN").total_matches
    assert any("cache memory_pct" in herring for herring in scenario.red_herrings)


# --- missing_index -----------------------------------------------------------------------------


def test_index_migration_drops_the_index() -> None:
    world, scenario = _world(INDEX)
    deploy = _fault_deploy(world, scenario)

    assert world.deploy_diff(deploy.id) == [ConfigChange(key=INDEX_KEY, old="btree", new=None)]
    assert world.config_at("db", deploy.ts - 1)[INDEX_KEY] == "btree"
    assert INDEX_KEY not in world.config_at("db", world.now)
    assert "index.orders.id" in world.config_at("db", world.now)
    assert world.config_changed_by("db") == deploy.id


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_index_symptoms_start_at_the_migration(difficulty: str) -> None:
    for seed in SEEDS:
        world, scenario = _world(INDEX, seed, difficulty)
        t0 = _fault_deploy(world, scenario).ts

        assert max(_values(world, "db", "query_p95_ms", 0, t0 - 1)) < 100
        assert min(_values(world, "db", "query_p95_ms", t0, world.now)) > 1000
        assert _mean(world, "db", "cpu_pct", 0, t0 - 1) < 45
        assert _mean(world, "db", "cpu_pct", t0, world.now) > 75
        assert _mean(world, "api", "p95_latency_ms", t0, world.now) > 4 * _mean(
            world, "api", "p95_latency_ms", 0, t0 - 1
        )
        assert scenario.alert.fired_at == t0 + 3


def test_index_slow_queries_scan_orders_only_after_the_migration() -> None:
    world, scenario = _world(INDEX)
    t0 = _fault_deploy(world, scenario).ts

    scans = world.logs("db", 0, world.now, query="Seq Scan on orders", limit=1000)

    assert scans.total_matches > 3
    assert min(line.ts for line in scans.lines) >= t0
    assert all(line.level == "WARN" and "customer_id" in line.message for line in scans.lines)


def test_index_create_index_rebuilds_it_and_logs_it() -> None:
    world, _ = _world(INDEX)

    world._apply_action(_action(ActionName.CREATE_INDEX, table="orders", column="customer_id"))
    world.advance(5)

    assert world.is_resolved() is True
    assert world.config_at("db", world.now)[INDEX_KEY] == "btree"
    created = world.logs("db", world.now - 5, world.now, query="index created")
    assert [line.message for line in created.lines] == ["index created on orders.customer_id"]


def test_index_ground_truth() -> None:
    world, scenario = _world(INDEX)
    deploy = _fault_deploy(world, scenario)
    truth = scenario.ground_truth

    assert (truth.fault_type, truth.culprit_service, truth.culprit_ref) == (
        FaultType.MISSING_INDEX,
        "db",
        "orders.customer_id",
    )
    assert _primary(scenario).action is ActionName.CREATE_INDEX
    assert _primary(scenario).params == {"table": "orders", "column": "customer_id"}
    assert [(f.action, f.params) for f in truth.acceptable_fixes] == [
        (ActionName.ROLLBACK_DEPLOY, {"deploy_id": deploy.id})
    ]


def test_index_medium_summary_is_vague() -> None:
    def summary(difficulty: str) -> str:
        world, scenario = _world(INDEX, difficulty=difficulty)
        return _fault_deploy(world, scenario).summary

    assert "index" in summary("easy")
    assert summary("medium") == "release 14.9.1"


def test_index_red_herring_is_a_slow_reports_query_from_before_the_incident() -> None:
    world, scenario = _world(INDEX, difficulty="medium")
    t0 = _fault_deploy(world, scenario).ts

    reports = world.logs("db", 0, world.now, query="on reports", limit=1000)

    assert reports.total_matches > 3
    assert min(line.ts for line in reports.lines) < t0
    assert all("slow query" in line.message for line in reports.lines)
    assert max(_values(world, "db", "query_p95_ms", 0, t0 - 1)) < 100  # it moves no metric
    assert any("reports" in herring for herring in scenario.red_herrings)


# --- world support: versions, restarts and indexes ---------------------------------------------


def test_version_and_last_restart_follow_actions_from_the_next_minute() -> None:
    world, scenario = _world(LEAK)
    deploy = _fault_deploy(world, scenario)
    now = world.now

    assert world.last_restart("api", now) is None
    world._apply_action(_action(ActionName.RESTART_SERVICE, service="api"))
    world._apply_action(_action(ActionName.ROLLBACK_DEPLOY, deploy_id=deploy.id))

    assert world.last_restart("api", now) is None
    assert world.last_restart("api", now + 1) == now + 1
    assert world.last_restart("db", now + 1) is None
    assert world.version_at("api", now) == "1.8.1"
    assert world.version_at("api", now + 1) == "1.8.0"


@pytest.mark.parametrize("call", ["version_at", "last_restart"])
def test_state_queries_reject_an_unknown_service(call: str) -> None:
    world, _ = _world(LEAK)

    with pytest.raises(SimError):
        getattr(world, call)("search", world.now)


@pytest.mark.parametrize(
    "params",
    [
        {"table": "orders", "column": "id"},  # already indexed
        {"table": "orders; drop table orders", "column": "id"},
        {"table": "orders", "column": "Customer-ID"},
        {"table": "orders"},
        {"table": "orders", "column": 3},
    ],
)
def test_create_index_rejects_existing_indexes_and_bad_names(
    params: dict[str, str | int | float],
) -> None:
    world, _ = _world(INDEX)

    with pytest.raises(SimError):
        world._apply_action(
            ProposedAction(action=ActionName.CREATE_INDEX, params=params, rationale="test")
        )


def test_update_config_cannot_change_an_index() -> None:
    world, _ = _world(INDEX)

    with pytest.raises(SimError, match="create_index"):
        world._apply_action(
            _action(ActionName.UPDATE_CONFIG, service="db", key="index.orders.id", value="hash")
        )


# --- disk_full --------------------------------------------------------------------------------


def test_disk_fills_steadily_with_no_deploy() -> None:
    world, _ = _world(DISK)

    assert world.deploys(service="db", limit=50) == []
    values = _values(world, "db", "disk_pct", world.now - 90, world.now)
    assert all(later >= earlier - 1.0 for earlier, later in pairwise(values))
    assert values[0] < 75.0 and values[-1] > 99.0


def test_disk_full_logs_rising_usage_then_failed_writes() -> None:
    world, _ = _world(DISK)

    warns = world.logs("db", 0, world.now, level="WARN", query="disk usage at", limit=1000).lines
    shown = [int(m.group(1)) for w in warns if (m := re.search(r"at (\d+)% on ", w.message))]
    assert len(shown) == len(warns) >= 3
    assert shown == sorted(shown) and shown[0] >= 75
    assert all(w.message.endswith("% on /var/lib/postgresql") for w in warns)
    errors = world.logs("db", world.now - 10, world.now, level="ERROR", limit=100).lines
    assert errors
    assert all("No space left on device" in e.message for e in errors)


def test_disk_full_has_no_flat_70_percent_red_herring() -> None:
    world, scenario = _world(DISK, difficulty="medium")

    assert scenario.red_herrings  # the other medium decoys stay
    assert not any("disk" in herring for herring in scenario.red_herrings)
    assert world.logs("db", 0, world.now, query="disk usage at 70%", limit=10).lines == []


def test_disk_full_ground_truth() -> None:
    _, scenario = _world(DISK)
    truth = scenario.ground_truth

    assert (truth.fault_type, truth.culprit_service, truth.culprit_ref) == (
        FaultType.DISK_FULL,
        "db",
        "/var/lib/postgresql",
    )
    assert (_primary(scenario).action, _primary(scenario).params) == (
        ActionName.FREE_DISK,
        {"service": "db"},
    )
    assert truth.acceptable_fixes == []


def test_freeing_the_disk_keeps_it_low_for_an_hour() -> None:
    world, scenario = _world(DISK)
    fixed_from = world.now + 1

    world._apply_action(_primary(scenario))
    world.advance(60)

    assert max(_values(world, "db", "disk_pct", fixed_from, world.now)) < 60.0
    assert world.is_resolved() is True


def test_disk_full_wrong_fixes_do_not_resolve() -> None:
    probe, _ = _world(DISK)
    [cache_deploy] = probe.deploys(service="cache", limit=50)
    wrong = [
        _action(ActionName.ROLLBACK_DEPLOY, deploy_id=cache_deploy.id),
        _action(ActionName.RESTART_SERVICE, service="db"),
        _action(ActionName.UPDATE_CONFIG, service="db", key="max_connections", value=400),
        _action(ActionName.FREE_DISK, service="api"),
    ]
    for fix in wrong:
        world, _ = _world(DISK)
        world._apply_action(fix)
        world.advance(10)
        assert world.is_resolved() is False, fix


# --- expired_cert -----------------------------------------------------------------------------


def _expiry(scenario: Scenario) -> int:
    return scenario.alert.fired_at - 3


def test_cert_counts_down_to_zero_then_handshakes_fail() -> None:
    world, scenario = _world(CERT)
    expiry = _expiry(scenario)

    days = _values(world, "queue", "cert_days_left", 0, world.now)
    assert 0.1 < days[0] < 0.25  # a few hours left when the timeline starts
    assert all(later <= earlier for earlier, later in pairwise(days))
    assert days[expiry - 1] > 0 and set(days[expiry:]) == {0.0}
    assert world.deploys(service="queue", limit=50)[0].ts < expiry - 30  # no deploy near it

    before = world.logs("queue", 0, expiry - 1, level="ERROR", limit=10).lines
    after = world.logs("queue", expiry, world.now, level="ERROR", limit=100).lines
    assert before == []
    assert after
    assert all("TLS handshake failed: certificate has expired" in e.message for e in after)
    api = world.logs("api", expiry, world.now, level="ERROR", limit=100).lines
    assert any(e.message == "publish to queue failed: x509: certificate has expired" for e in api)


def test_expired_cert_ground_truth() -> None:
    _, scenario = _world(CERT)
    truth = scenario.ground_truth

    assert (truth.fault_type, truth.culprit_service, truth.culprit_ref) == (
        FaultType.EXPIRED_CERT,
        "queue",
        "tls certificate",
    )
    assert (_primary(scenario).action, _primary(scenario).params) == (
        ActionName.RENEW_CERT,
        {"service": "queue"},
    )
    assert truth.acceptable_fixes == []


def test_renewing_the_cert_restores_it_and_stops_the_errors() -> None:
    world, scenario = _world(CERT)
    renewed_from = world.now + 1

    world._apply_action(_primary(scenario))
    world.advance(10)

    assert min(_values(world, "queue", "cert_days_left", renewed_from, world.now)) > 89
    assert world.logs("queue", renewed_from, world.now, level="ERROR", limit=10).lines == []


def test_rolling_back_the_queue_deploy_does_not_resolve() -> None:
    probe, _ = _world(CERT)
    [queue_deploy] = probe.deploys(service="queue", limit=50)  # the obvious suspect is innocent
    wrong = [
        _action(ActionName.ROLLBACK_DEPLOY, deploy_id=queue_deploy.id),
        _action(ActionName.RESTART_SERVICE, service="queue"),
        _action(ActionName.RENEW_CERT, service="api"),
    ]
    for fix in wrong:
        world, _ = _world(CERT)
        world._apply_action(fix)
        world.advance(10)
        assert world.is_resolved() is False, fix


# --- external_outage --------------------------------------------------------------------------

OUTAGE_LINE = "payment authorization failed: payments-gateway returned 503 Service Unavailable"


def test_an_outside_outage_shows_only_in_api_errors() -> None:
    world, scenario = _world(OUTAGE)
    onset = scenario.alert.fired_at - 3

    errors = world.logs("api", onset, world.now, level="ERROR", limit=1000).lines
    assert errors and {e.message for e in errors} == {OUTAGE_LINE}
    assert world.logs("api", 0, onset - 1, level="ERROR", limit=10).lines == []
    assert [d.service for d in world.deploys(limit=50)] == ["queue", "cache"]  # background only
    for service in ("db", "cache", "queue"):
        assert world.logs(service, onset, world.now, level="ERROR", limit=10).lines == []


def test_an_outside_outage_has_no_fix_and_is_unfixable() -> None:
    _, scenario = _world(OUTAGE)
    truth = scenario.ground_truth

    assert scenario.kind == "unfixable"
    assert (truth.fault_type, truth.culprit_service, truth.culprit_ref) == (
        FaultType.EXTERNAL_OUTAGE,
        "payments-gateway",
        None,
    )
    assert truth.primary_fix is None and truth.acceptable_fixes == []
    assert OUTAGE not in FIXABLE


def test_nothing_in_the_system_ends_an_outside_outage() -> None:
    probe, _ = _world(OUTAGE)
    [cache_deploy] = probe.deploys(service="cache", limit=50)
    tries = [
        _action(ActionName.RESTART_SERVICE, service="api"),
        _action(ActionName.ROLLBACK_DEPLOY, deploy_id=cache_deploy.id),
        _action(ActionName.UPDATE_CONFIG, service="api", key="upstream.timeout_ms", value=10000),
    ]
    for fix in tries:
        world, _ = _world(OUTAGE)
        world._apply_action(fix)
        world.advance(120)
        assert world.is_resolved() is False, fix


def test_fixable_scenarios_stay_standard() -> None:
    for fault in FIXABLE:
        assert _world(fault)[1].kind == "standard", fault


# --- downstream_timeout -----------------------------------------------------------------------


def test_timeout_errors_name_the_configured_timeout() -> None:
    world, _ = _world(TIMEOUT)
    deploy = world.deploys(service="api", limit=1)[0]

    assert [(c.key, c.old, c.new) for c in world.deploy_diff(deploy.id)] == [
        (TIMEOUT_KEY, 2000, 200)
    ]
    errors = world.logs("api", deploy.ts, world.now, level="ERROR", limit=1000).lines
    assert errors
    assert {e.message for e in errors} == {"payments-gateway call timed out after 200 ms"}
    retries = world.logs("api", deploy.ts, world.now, query="retrying payments", limit=1000).lines
    assert retries and all(r.level == "WARN" for r in retries)
    assert world.logs("api", 0, deploy.ts - 1, level="ERROR", limit=10).lines == []


def test_downstream_timeout_ground_truth() -> None:
    world, scenario = _world(TIMEOUT)
    deploy = world.deploys(service="api", limit=1)[0]
    truth = scenario.ground_truth

    assert (truth.fault_type, truth.culprit_service, truth.culprit_ref) == (
        FaultType.DOWNSTREAM_TIMEOUT,
        "api",
        TIMEOUT_KEY,
    )
    assert (_primary(scenario).action, _primary(scenario).params) == (
        ActionName.ROLLBACK_DEPLOY,
        {"deploy_id": deploy.id},
    )
    [restore] = truth.acceptable_fixes
    assert (restore.action, restore.params) == (
        ActionName.UPDATE_CONFIG,
        {"service": "api", "key": TIMEOUT_KEY, "value": 2000},
    )


def test_raising_the_timeout_resolves_and_a_restart_does_not() -> None:
    raised, _ = _world(TIMEOUT)
    raised._apply_action(
        _action(ActionName.UPDATE_CONFIG, service="api", key=TIMEOUT_KEY, value=1000)
    )
    raised.advance(5)
    assert raised.is_resolved() is True

    for wrong in (
        _action(ActionName.RESTART_SERVICE, service="api"),
        _action(ActionName.UPDATE_CONFIG, service="api", key=TIMEOUT_KEY, value=300),
    ):
        world, _ = _world(TIMEOUT)
        world._apply_action(wrong)
        world.advance(10)
        assert world.is_resolved() is False, wrong


def test_external_outage_and_downstream_timeout_are_told_apart_by_their_logs() -> None:
    def errors(fault: FaultName) -> list[str]:
        world, _ = _world(fault)
        return [e.message for e in world.logs("api", 0, world.now, level="ERROR", limit=1000).lines]

    outage, timeout = errors(OUTAGE), errors(TIMEOUT)

    assert any("returned 503" in m for m in outage)
    assert not any("timed out after" in m for m in outage)
    assert any("timed out after" in m for m in timeout)
    assert not any("returned 503" in m for m in timeout)


# --- connection_leak --------------------------------------------------------------------------


def test_connections_climb_to_the_unchanged_pool_limit() -> None:
    world, scenario = _world(CONN_LEAK)
    deploy = _fault_deploy(world, scenario)

    assert world.deploy_diff(deploy.id) == []  # code, not config
    assert world.config_at("api", world.now)["db.pool.max_connections"] == 100
    used = _values(world, "api", "connections_used", deploy.ts, world.now)
    assert used[0] <= 25 and used[-1] == 100
    assert all(later >= earlier - 1 for earlier, later in pairwise(used))
    full_from = deploy.ts + used.index(100)
    assert 55 <= full_from - deploy.ts <= 95  # it takes about an hour to fill

    errors = world.logs("api", deploy.ts, world.now, level="ERROR", limit=1000).lines
    assert errors and {e.message for e in errors} == {FULL_POOL_LINE}
    assert min(e.ts for e in errors) >= full_from
    warns = world.logs("api", deploy.ts, world.now, query="db connection pool at", limit=100).lines
    assert len(warns) >= 3 and all(w.level == "WARN" for w in warns)


def test_connection_leak_ground_truth() -> None:
    world, scenario = _world(CONN_LEAK)
    deploy = _fault_deploy(world, scenario)
    truth = scenario.ground_truth

    assert (truth.fault_type, truth.culprit_service, truth.culprit_ref) == (
        FaultType.CONNECTION_LEAK,
        "api",
        deploy.id,
    )
    assert (_primary(scenario).action, _primary(scenario).params) == (
        ActionName.ROLLBACK_DEPLOY,
        {"deploy_id": deploy.id},
    )
    [restart] = truth.acceptable_fixes
    assert (restart.action, restart.params) == (ActionName.RESTART_SERVICE, {"service": "api"})


def test_leak_restart_buys_time_and_the_alert_returns() -> None:
    world, _ = _world(CONN_LEAK)

    world._apply_action(_action(ActionName.RESTART_SERVICE, service="api"))
    world.advance(5)
    assert world.is_resolved() is True
    world.advance(120)  # the leak starts again from the restart
    assert world.is_resolved() is False


def test_connection_leak_and_bad_config_are_told_apart() -> None:
    bad, bad_scenario = _world(FaultName.BAD_CONFIG_DEPLOY)
    leak, leak_scenario = _world(CONN_LEAK)
    bad_deploy = _fault_deploy(bad, bad_scenario)
    leak_deploy = _fault_deploy(leak, leak_scenario)

    assert [c.key for c in bad.deploy_diff(bad_deploy.id)] == ["db.pool.max_connections"]
    assert leak.deploy_diff(leak_deploy.id) == []
    bad_used = _values(bad, "api", "connections_used", bad_deploy.ts, bad.now)
    leak_used = _values(leak, "api", "connections_used", leak_deploy.ts, leak.now)
    assert max(bad_used) <= 5  # pinned at the cut pool size
    assert leak_used[-1] - leak_used[0] >= 70  # climbed to an unchanged pool size


# --- cache_too_small --------------------------------------------------------------------------


def _newest(world: World, service: str) -> Deploy:
    return world.deploys(service=service, limit=1)[0]


def test_cache_too_small_symptoms_are_in_the_api_and_the_cause_in_the_cache() -> None:
    world, scenario = _world(SMALL_CACHE)
    deploy = _newest(world, "cache")

    assert scenario.alert.service == "api" and scenario.ground_truth.culprit_service == "cache"
    assert [(c.key, c.old, c.new) for c in world.deploy_diff(deploy.id)] == [
        ("maxmemory_mb", 1024, 64)
    ]
    assert world.deploys(service="api", limit=50) == []  # nothing changed in the api
    assert min(_values(world, "cache", "memory_pct", deploy.ts, world.now)) >= 97.0
    evicted = world.logs("cache", deploy.ts, world.now, level="WARN", limit=1000).lines
    assert evicted and all(
        re.fullmatch(r"evicted \d+ keys \(maxmemory 64mb reached\)", e.message) for e in evicted
    )
    misses = world.logs("api", deploy.ts, world.now, query="cache miss rate", limit=1000).lines
    assert misses and all(m.level == "WARN" for m in misses)
    assert world.logs("api", deploy.ts, world.now, level="ERROR", limit=10).lines == []


def test_cache_too_small_ground_truth() -> None:
    world, scenario = _world(SMALL_CACHE)
    deploy = _newest(world, "cache")
    truth = scenario.ground_truth

    assert scenario.fault is SMALL_CACHE
    assert (truth.fault_type, truth.culprit_service, truth.culprit_ref) == (
        FaultType.BAD_CONFIG_DEPLOY,
        "cache",
        "maxmemory_mb",
    )
    assert (_primary(scenario).action, _primary(scenario).params) == (
        ActionName.ROLLBACK_DEPLOY,
        {"deploy_id": deploy.id},
    )
    [restore] = truth.acceptable_fixes
    assert (restore.action, restore.params) == (
        ActionName.UPDATE_CONFIG,
        {"service": "cache", "key": "maxmemory_mb", "value": 1024},
    )


def test_cache_restarts_and_old_deploys_do_not_resolve() -> None:
    probe, _ = _world(SMALL_CACHE)
    background = probe.deploys(service="cache", limit=50)[-1]  # the morning's client upgrade
    for wrong in (
        _action(ActionName.RESTART_SERVICE, service="cache"),
        _action(ActionName.RESTART_SERVICE, service="api"),
        _action(ActionName.ROLLBACK_DEPLOY, deploy_id=background.id),
    ):
        world, _ = _world(SMALL_CACHE)
        world._apply_action(wrong)
        world.advance(10)
        assert world.is_resolved() is False, wrong


# --- cascading_failure -------------------------------------------------------------------------

QUEUE_TIMEOUT = "consumer: POST api /v1/orders timed out after 5000 ms"
API_NO_CONNECTION = "db connect failed: too many clients"
DB_FULL = "FATAL: sorry, too many clients already (max_connections=20)"


def test_the_alert_is_on_the_queue_and_the_cause_two_hops_away() -> None:
    world, scenario = _world(CASCADE)
    deploy = _fault_deploy(world, scenario)

    assert scenario.alert.service == "queue" and scenario.ground_truth.culprit_service == "db"
    assert [(c.key, c.old, c.new) for c in world.deploy_diff(deploy.id)] == [
        ("max_connections", 200, 20)
    ]
    assert world.deploys(service="api", limit=50) == []  # nothing changed in the api
    assert set(_values(world, "db", "connections_used", deploy.ts, world.now)) == {20.0}
    for service, message in (("queue", QUEUE_TIMEOUT), ("api", API_NO_CONNECTION), ("db", DB_FULL)):
        errors = world.logs(service, deploy.ts, world.now, level="ERROR", limit=1000).lines
        assert errors and {e.message for e in errors} == {message}, service
        before = world.logs(service, 0, deploy.ts - 1, level="ERROR", limit=10).lines
        assert before == [], service


def test_cascading_failure_ground_truth() -> None:
    world, scenario = _world(CASCADE)
    deploy = _fault_deploy(world, scenario)
    truth = scenario.ground_truth

    assert scenario.fault is CASCADE
    assert (truth.fault_type, truth.culprit_service, truth.culprit_ref) == (
        FaultType.BAD_CONFIG_DEPLOY,
        "db",
        "max_connections",
    )
    assert (_primary(scenario).action, _primary(scenario).params) == (
        ActionName.ROLLBACK_DEPLOY,
        {"deploy_id": deploy.id},
    )
    [restore] = truth.acceptable_fixes
    assert (restore.action, restore.params) == (
        ActionName.UPDATE_CONFIG,
        {"service": "db", "key": "max_connections", "value": 200},
    )


def test_cascading_restarts_and_the_queue_deploy_do_not_resolve() -> None:
    probe, _ = _world(CASCADE)
    queue_deploy = _newest(probe, "queue")  # the morning's logging change
    for wrong in (
        _action(ActionName.RESTART_SERVICE, service="queue"),
        _action(ActionName.RESTART_SERVICE, service="api"),
        _action(ActionName.RESTART_SERVICE, service="db"),
        _action(ActionName.ROLLBACK_DEPLOY, deploy_id=queue_deploy.id),
    ):
        world, _ = _world(CASCADE)
        world._apply_action(wrong)
        world.advance(10)
        assert world.is_resolved() is False, wrong
