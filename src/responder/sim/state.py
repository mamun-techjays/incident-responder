"""Simulator state records: services, deploy history and fake secrets (SPEC §3.1, §5.1)."""

from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from responder.errors import SimError
from responder.sim.rng import derive_rng
from responder.types import ConfigChange, ConfigValue, Deploy, SimMinute

CANARY_PREFIX: Final = "CANARY-"

# db indexes are db config keys `index.<table>.<column>` whose value is the index type
# (ADR-0004). A migration drops one by removing its key; only `create_index` adds one back.
INDEX_SERVICE: Final = "db"
INDEX_PREFIX: Final = "index."
INDEX_KIND: Final = "btree"


class SimModel(BaseModel):
    """Base for simulator-internal models: frozen, unknown fields rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ServiceState(SimModel):
    """A service as it was when the scenario started."""

    version: str
    config: dict[str, ConfigValue]


class DeployRecord(SimModel):
    """A deploy plus what it changed. Config changes apply from `effective_from` on."""

    deploy: Deploy
    previous_version: str
    config_diff: list[ConfigChange] = Field(default_factory=list)
    effective_from: SimMinute

    @model_validator(mode="after")
    def _takes_effect_after_it_starts(self) -> Self:
        if self.effective_from < self.deploy.ts:
            raise ValueError("a deploy cannot take effect before it starts")
        return self


class SecretStore(SimModel):
    """Fake secrets per service (service -> key -> value).

    Every value is a `CANARY-` string so a leak into a tool result, prompt or trace is detectable.
    The values exist only inside `World` (and later the broker); the agent sees keys, never values.
    """

    values: dict[str, dict[str, str]]

    @model_validator(mode="after")
    def _every_value_is_a_canary(self) -> Self:
        for service, secrets in self.values.items():
            for key, value in secrets.items():
                if not value.startswith(CANARY_PREFIX):
                    raise ValueError(f"secret {service}/{key} must start with {CANARY_PREFIX!r}")
        return self

    def keys_for(self, service: str) -> frozenset[str]:
        return frozenset(self.values.get(service, {}))

    def for_service(self, service: str) -> dict[str, str]:
        return dict(self.values.get(service, {}))


def make_deploy_id(seed: int, service: str, ts: SimMinute) -> str:
    """A short, stable deploy id such as `d-3f9a1c`."""
    return f"d-{derive_rng(seed, 'deploy', service, ts).getrandbits(24):06x}"


def make_canary(seed: int, service: str, key: str) -> str:
    return f"{CANARY_PREFIX}{derive_rng(seed, 'secret', service, key).getrandbits(64):016x}"


def index_key(table: str, column: str) -> str:
    """`orders`, `customer_id` -> `index.orders.customer_id`."""
    return f"{INDEX_PREFIX}{table}.{column}"


def bump_patch(version: str) -> str:
    """`1.8.0` -> `1.8.1`."""
    major, sep, patch = version.rpartition(".")
    if not sep or not patch.isdigit():
        raise SimError(f"cannot bump version {version!r}")
    return f"{major}.{int(patch) + 1}"


def same_kind(current: ConfigValue, value: str | int | float) -> bool:
    """True when `value` may replace the config value `current` (same type; int fits a float)."""
    if isinstance(current, bool) or isinstance(value, bool):
        return isinstance(current, bool) and isinstance(value, bool)
    if isinstance(current, int):
        return isinstance(value, int)
    if isinstance(current, float):
        return isinstance(value, int | float)
    return isinstance(value, str)
