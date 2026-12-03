"""Shared pytest fixtures. Tests run offline: no network, no API keys."""

import os

# LiteLLM fetches a model price map from the internet at import time unless told not to. Tests
# never touch the network, and prices come from config/models.yaml anyway.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
