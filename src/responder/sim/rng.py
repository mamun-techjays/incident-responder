"""Deterministic random streams for the simulator (SPEC §3.1).

Every random choice draws from a fresh generator derived from `(seed, *labels)`. A value therefore
depends only on what it describes (for example "the api cpu_pct jitter at minute 42"), never on
how many other values were drawn before it or in which order queries ran. The global `random`
generator and the wall clock are never used.
"""

import hashlib
from random import Random


def derive_rng(seed: int, *labels: str | int) -> Random:
    """Return a new generator seeded from `seed` and the labels that name the stream."""
    key = ":".join(str(part) for part in (seed, *labels))
    digest = hashlib.sha256(key.encode()).digest()
    return Random(int.from_bytes(digest[:8], "big"))
