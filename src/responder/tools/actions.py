"""Checks on a proposed fix before anyone is asked to approve it (SPEC §5.1, ENGINEERING C4).

The model proposes a `ProposedAction` in its diagnosis; it can never call an action itself. These
checks run against the read-only `WorldView`, whatever the model said: the target must exist, a
config key must exist and be neither secret nor an index, a value must keep its type, and a deploy
must be one the world knows. They report problems as text the model can act on; they never raise.
"""

import re
from typing import Final, assert_never

from responder.errors import SimError
from responder.sim.metrics import SERVICES
from responder.sim.state import INDEX_PREFIX, INDEX_SERVICE, index_key, same_kind
from responder.sim.view import WorldView
from responder.types import ActionName, ProposedAction

_IDENTIFIER: Final = re.compile(r"[a-z_][a-z0-9_]{0,62}")

PARAMS: Final[dict[ActionName, frozenset[str]]] = {
    ActionName.ROLLBACK_DEPLOY: frozenset({"deploy_id"}),
    ActionName.RESTART_SERVICE: frozenset({"service"}),
    ActionName.UPDATE_CONFIG: frozenset({"service", "key", "value"}),
    ActionName.CREATE_INDEX: frozenset({"table", "column"}),
    ActionName.RENEW_CERT: frozenset({"service"}),
    ActionName.FREE_DISK: frozenset({"service"}),
}
"""The exact parameters each action takes."""


def validate_action(view: WorldView, action: ProposedAction) -> tuple[str, ...]:
    """Problems that stop `action` from being approved; empty when it may go to the gate."""
    expected = PARAMS[action.action]
    if set(action.params) != expected:
        return (f"{action.action.value} takes exactly the params {sorted(expected)}",)
    match action.action:
        case ActionName.ROLLBACK_DEPLOY:
            return _check_rollback(view, action.params["deploy_id"])
        case ActionName.UPDATE_CONFIG:
            return _check_update(
                view, action.params["service"], action.params["key"], action.params["value"]
            )
        case ActionName.CREATE_INDEX:
            return _check_index(view, action.params["table"], action.params["column"])
        case ActionName.RESTART_SERVICE | ActionName.RENEW_CERT | ActionName.FREE_DISK:
            return _check_service(action.params["service"])
        case _:
            assert_never(action.action)


def target_service(view: WorldView, action: ProposedAction) -> str | None:
    """The service a valid `action` changes: the deploy's service for a rollback, db for an index,
    otherwise its `service` param. None if the action does not name one (it failed validation)."""
    match action.action:
        case ActionName.ROLLBACK_DEPLOY:
            deploy_id = action.params.get("deploy_id")
            if not isinstance(deploy_id, str) or not _deploy_exists(view, deploy_id):
                return None
            return view.deploy(deploy_id).service
        case ActionName.CREATE_INDEX:
            return INDEX_SERVICE
        case (
            ActionName.RESTART_SERVICE
            | ActionName.UPDATE_CONFIG
            | ActionName.RENEW_CERT
            | ActionName.FREE_DISK
        ):
            service = action.params.get("service")
            return service if isinstance(service, str) else None
        case _:
            assert_never(action.action)


def _check_service(service: object) -> tuple[str, ...]:
    if service not in SERVICES:
        return (f"service must be one of {list(SERVICES)}",)
    return ()


def _check_rollback(view: WorldView, deploy_id: object) -> tuple[str, ...]:
    if not isinstance(deploy_id, str):
        return ("deploy_id must be a string",)
    if not _deploy_exists(view, deploy_id):
        return ("deploy_id is not a deploy in this system; use an id from list_deploys",)
    if _deploy_exists(view, f"{deploy_id}-rollback"):
        return ("that deploy was already rolled back",)
    return ()


def _check_update(view: WorldView, service: object, key: object, value: object) -> tuple[str, ...]:
    if problems := _check_service(service):
        return problems
    if not isinstance(service, str) or not isinstance(key, str):
        return ("service and key must be strings",)
    if key in view.secret_keys(service):
        return ("that key is a secret; secrets cannot be changed by a fix",)
    if key.startswith(INDEX_PREFIX):
        return ("indexes change only through create_index",)
    current = view.config_at(service, view.now)
    if key not in current:
        return (f"{service} has no config key with that name; use a key from read_config",)
    if not isinstance(value, str | int | float) or not same_kind(current[key], value):
        return (f"{service}/{key} expects a {type(current[key]).__name__} value",)
    if current[key] == value and type(current[key]) is type(value):
        return (f"{service}/{key} already has that value",)
    return ()


def _check_index(view: WorldView, table: object, column: object) -> tuple[str, ...]:
    if not (
        isinstance(table, str)
        and isinstance(column, str)
        and _IDENTIFIER.fullmatch(table)
        and _IDENTIFIER.fullmatch(column)
    ):
        return ("table and column must be lower-case identifiers",)
    if index_key(table, column) in view.config_at(INDEX_SERVICE, view.now):
        return ("an index on that table and column already exists",)
    return ()


def _deploy_exists(view: WorldView, deploy_id: str) -> bool:
    try:
        view.deploy(deploy_id)
    except SimError:
        return False
    return True
