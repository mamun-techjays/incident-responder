"""Checks on a proposed fix before approval (T2.1, SPEC §5.1, ENGINEERING C4)."""

import pytest

from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.sim.view import WorldView
from responder.sim.world import World
from responder.tools.actions import PARAMS, validate_action
from responder.types import ActionName, FaultName, ProposedAction

BAD_CONFIG = FaultName.BAD_CONFIG_DEPLOY


def _world(fault: FaultName = BAD_CONFIG, seed: int = 7) -> World:
    return generate(seed, fault, "medium")[0]


def _action(name: ActionName, /, **params: str | int | float) -> ProposedAction:
    return ProposedAction(action=name, params=params, rationale="test")


def _problems(world: World, name: ActionName, /, **params: str | int | float) -> tuple[str, ...]:
    return validate_action(WorldView(world), _action(name, **params))


def _fault_deploy_id(world: World) -> str:
    [deploy] = world.deploys(service="api", limit=50)
    return deploy.id


def test_every_action_has_its_params_listed() -> None:
    assert set(PARAMS) == set(ActionName)


@pytest.mark.parametrize("fault", SUPPORTED_FAULTS)
def test_every_ground_truth_fix_passes(fault: FaultName) -> None:
    world, scenario = generate(7, fault, "medium")
    truth = scenario.ground_truth
    fixes = [truth.primary_fix, *truth.acceptable_fixes] if truth.primary_fix else []

    for fix in fixes:
        assert validate_action(WorldView(world), fix) == (), fix


@pytest.mark.parametrize(
    ("name", "params"),
    [
        (ActionName.ROLLBACK_DEPLOY, {}),
        (ActionName.ROLLBACK_DEPLOY, {"deploy_id": "d-1", "service": "api"}),
        (ActionName.UPDATE_CONFIG, {"service": "api", "key": "cache.ttl_s"}),
        (ActionName.CREATE_INDEX, {"table": "orders"}),
        (ActionName.RESTART_SERVICE, {"name": "api"}),
    ],
)
def test_wrong_param_names_are_refused(name: ActionName, params: dict[str, str]) -> None:
    [problem] = _problems(_world(), name, **params)

    assert "takes exactly the params" in problem


@pytest.mark.parametrize(
    "name", [ActionName.RESTART_SERVICE, ActionName.RENEW_CERT, ActionName.FREE_DISK]
)
@pytest.mark.parametrize("service", ["payments-gateway", "API", "", "api; rm -rf /"])
def test_service_actions_need_a_known_service(name: ActionName, service: str) -> None:
    [problem] = _problems(_world(), name, service=service)

    assert "service must be one of" in problem


@pytest.mark.parametrize(
    "name", [ActionName.RESTART_SERVICE, ActionName.RENEW_CERT, ActionName.FREE_DISK]
)
def test_service_actions_pass_for_a_known_service(name: ActionName) -> None:
    assert _problems(_world(), name, service="queue") == ()


def test_rollback_needs_a_known_deploy() -> None:
    [problem] = _problems(_world(), ActionName.ROLLBACK_DEPLOY, deploy_id="d-000000")

    assert "not a deploy in this system" in problem


def test_rollback_needs_a_string_deploy_id() -> None:
    [problem] = _problems(_world(), ActionName.ROLLBACK_DEPLOY, deploy_id=7)

    assert "must be a string" in problem


def test_a_deploy_cannot_be_rolled_back_twice() -> None:
    world = _world()
    deploy_id = _fault_deploy_id(world)
    world._apply_action(_action(ActionName.ROLLBACK_DEPLOY, deploy_id=deploy_id))

    [problem] = _problems(world, ActionName.ROLLBACK_DEPLOY, deploy_id=deploy_id)

    assert "already rolled back" in problem


def test_update_config_refuses_a_secret_key() -> None:
    [problem] = _problems(
        _world(), ActionName.UPDATE_CONFIG, service="api", key="db.password", value="x"
    )

    assert "secret" in problem


def test_update_config_refuses_an_index_key() -> None:
    [problem] = _problems(
        _world(), ActionName.UPDATE_CONFIG, service="db", key="index.orders.id", value="btree"
    )

    assert "create_index" in problem


def test_update_config_refuses_an_unknown_key() -> None:
    [problem] = _problems(
        _world(), ActionName.UPDATE_CONFIG, service="api", key="pool.size", value=100
    )

    assert "no config key" in problem


@pytest.mark.parametrize(
    ("key", "value"),
    [("db.pool.max_connections", "100"), ("db.pool.max_connections", 1.5), ("log.level", 3)],
)
def test_update_config_keeps_the_value_type(key: str, value: str | float) -> None:
    [problem] = _problems(_world(), ActionName.UPDATE_CONFIG, service="api", key=key, value=value)

    assert "expects a" in problem


def test_update_config_refuses_a_value_that_is_already_set() -> None:
    [problem] = _problems(
        _world(), ActionName.UPDATE_CONFIG, service="api", key="db.pool.max_connections", value=5
    )

    assert "already has that value" in problem


def test_update_config_refuses_an_unknown_service() -> None:
    [problem] = _problems(
        _world(), ActionName.UPDATE_CONFIG, service="web", key="log.level", value="debug"
    )

    assert "service must be one of" in problem


@pytest.mark.parametrize(
    ("table", "column"), [("Orders", "customer_id"), ("orders", "customer id"), ("1x", "y")]
)
def test_create_index_needs_identifiers(table: str, column: str) -> None:
    [problem] = _problems(_world(), ActionName.CREATE_INDEX, table=table, column=column)

    assert "lower-case identifiers" in problem


def test_create_index_refuses_an_index_that_exists() -> None:
    [problem] = _problems(_world(), ActionName.CREATE_INDEX, table="orders", column="customer_id")

    assert "already exists" in problem


def test_create_index_passes_for_the_dropped_index() -> None:
    world = _world(FaultName.MISSING_INDEX)

    assert _problems(world, ActionName.CREATE_INDEX, table="orders", column="customer_id") == ()
