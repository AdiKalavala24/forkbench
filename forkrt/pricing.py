"""Price table and cost function.

All prices are USD per 1M tokens; `storage` is USD per 1M tokens per hour of
explicit-cache storage.

VERIFY these against the current provider pricing page before trusting any
dollar figure. They are list prices for the paid tier at <=200k-token prompts
and change over time. On the free tier nothing is billed, so every cost this
module computes is a *shadow cost*: what the same traffic would cost on the
paid tier.

Assumption (conservative, flagged): creating an explicit cache is billed as
normal input tokens at the `inp` price, on top of the hourly storage charge.
"""
from __future__ import annotations

from forkrt.types import Usage

PRICES: dict[str, dict[str, float]] = {
  "gemini-2.5-flash": {"inp": 0.30, "cached": 0.03, "write": 0.30, "out": 2.50, "storage": 1.00},
  "gemini-2.5-flash-lite": {"inp": 0.10, "cached": 0.01, "write": 0.10, "out": 0.40, "storage": 1.00},
  "gemini-2.5-pro": {"inp": 1.25, "cached": 0.125, "write": 1.25, "out": 10.00, "storage": 4.50},
  # Offline mock: mirrors gemini-2.5-flash so simulated costs have a familiar scale.
  "mock": {"inp": 0.30, "cached": 0.03, "write": 0.30, "out": 2.50, "storage": 1.00},
}


def cost(model: str, usage: Usage, storage_token_seconds: float = 0.0, create_tokens: int = 0) -> float:
  p = PRICES[model]
  per_token = (
    p["inp"] * usage.input_uncached
    + p["cached"] * usage.input_cached
    + p["write"] * usage.cache_write
    + p["out"] * usage.output
    + p["inp"] * create_tokens
  )
  storage = p["storage"] * storage_token_seconds / 3600.0
  return (per_token + storage) / 1e6
