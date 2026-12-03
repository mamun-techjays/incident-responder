"""Cost of a call from the price table in `config/models.yaml` (SPEC §7, §9)."""

from typing import Final

from responder.config import ModelConfig

_PER_MTOK: Final = 1_000_000


def cost_usd(tokens_in: int, tokens_out: int, price: ModelConfig) -> float:
    """USD for one call. Output tokens include reasoning tokens."""
    return (tokens_in * price.price_in_per_mtok + tokens_out * price.price_out_per_mtok) / _PER_MTOK
