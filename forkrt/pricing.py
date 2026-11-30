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

DEFAULT_MODEL = "gemini-3.8-flash"


class NoPriceTable(KeyError):
  def __init__(self, model: str):
    super().__init__(model)
    self.model = model

  def __str__(self) -> str:
    return f"no price table for {self.model}"


PRICES: dict[str, dict[str, float]] = {
  # Introductory rates, valid through 2026-12-31. On 2027-01-01 they double to
  # inp 1.50, cached 0.15, write 1.50, out 7.50, storage 1.00. VERIFY against
  # Google's pricing page before trusting any figure.
  "gemini-3.8-flash": {"inp": 0.75, "cached": 0.075, "write": 0.75, "out": 3.75, "storage": 0.50},
  # Standard tier, checked 2026-11-30 against ai.google.dev/gemini-api/docs/pricing
  # and the Google Cloud pricing page. No implicit-cache minimum is published for
  # this model, so it has no MIN_IMPLICIT_CACHE_TOKENS entry (bench.run warns).
  "gemini-3.5-flash-lite": {"inp": 0.30, "cached": 0.03, "write": 0.30, "out": 2.50, "storage": 1.00},
  "gemini-2.5-flash": {"inp": 0.30, "cached": 0.03, "write": 0.30, "out": 2.50, "storage": 1.00},
  "gemini-2.5-flash-lite": {"inp": 0.10, "cached": 0.01, "write": 0.10, "out": 0.40, "storage": 1.00},
  "gemini-2.5-pro": {"inp": 1.25, "cached": 0.125, "write": 1.25, "out": 10.00, "storage": 4.50},
  # Offline mock: mirrors gemini-2.5-flash so simulated costs have a familiar scale.
  "mock": {"inp": 0.30, "cached": 0.03, "write": 0.30, "out": 2.50, "storage": 1.00},
}


# Smallest prompt prefix (tokens) a provider will serve from its implicit
# cache. A shared prefix below this never gets cache hits. Verify against the
# provider's caching docs.
MIN_IMPLICIT_CACHE_TOKENS: dict[str, int] = {
  "gemini-3.8-flash": 4096,
  "gemini-2.5-flash": 1024,
  "gemini-2.5-pro": 4096,
  # Matches MockBackend's default min_cache_tokens.
  "mock": 1024,
}


def min_cache_tokens(model: str) -> int | None:
  """Minimum implicit-cache prefix for model, or None if unknown."""
  return MIN_IMPLICIT_CACHE_TOKENS.get(model)


def has_price(model: str) -> bool:
  return model in PRICES


def cost(model: str, usage: Usage, storage_token_seconds: float = 0.0, create_tokens: int = 0) -> float:
  """Shadow cost in USD. Raises NoPriceTable for unknown models rather than guessing."""
  if model not in PRICES:
    raise NoPriceTable(model)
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
