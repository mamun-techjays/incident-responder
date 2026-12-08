"""A service's config as the agent may see it: secret values replaced (SPEC §4, ENGINEERING C6).

Shared by `read_config` and the sandbox's `config-show`, so there is one redaction rule.
"""

from typing import Final

from responder.sim.view import WorldView
from responder.types import ConfigView

REDACTED: Final = "***redacted***"


def redacted_config(world: WorldView, service: str) -> ConfigView:
    """Current config of `service`; secret keys are listed with the value `***redacted***`."""
    secret_keys = sorted(world.secret_keys(service))
    values = world.config_at(service, world.now)  # never includes secret values
    values.update(dict.fromkeys(secret_keys, REDACTED))
    return ConfigView(
        values=dict(sorted(values.items())),
        redacted_keys=secret_keys,
        last_changed_by=world.config_changed_by(service),
    )
