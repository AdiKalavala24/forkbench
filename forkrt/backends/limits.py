"""Client-side pacing and a hard call budget, as a wrapper around any backend."""
from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Awaitable, Callable

from forkrt.backends.base import Backend
from forkrt.backends.mock import estimate_tokens
from forkrt.errors import BudgetExceeded
from forkrt.types import Msg, PrefixHandle, Request, Response, Tool


class RateLimiter:
  """Sliding-window limit on requests and input tokens per minute.

  Waiters are served in order (the lock is held while sleeping). A single
  request larger than the whole token budget is let through on an empty
  window rather than blocking forever.
  """

  def __init__(
    self,
    rpm: int | None = None,
    tpm: int | None = None,
    window_s: float = 60.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
  ):
    self.rpm = rpm
    self.tpm = tpm
    self.window_s = window_s
    self.clock = clock
    self.sleep = sleep
    self.events: deque[tuple[float, int]] = deque()
    self.lock = asyncio.Lock()

  async def acquire(self, tokens: int) -> float:
    """Wait until a request of `tokens` input tokens fits; return seconds waited."""
    waited = 0.0
    async with self.lock:
      while True:
        now = self.clock()
        while self.events and self.events[0][0] <= now - self.window_s:
          self.events.popleft()
        req_ok = self.rpm is None or len(self.events) < self.rpm
        used = sum(t for _, t in self.events)
        tok_ok = self.tpm is None or not self.events or used + tokens <= self.tpm
        if req_ok and tok_ok:
          self.events.append((now, tokens))
          return waited
        delay = max(self.events[0][0] + self.window_s - now, 0.01)
        await self.sleep(delay)
        waited += delay


class CallBudget:
  def __init__(self, max_calls: int | None):
    self.max_calls = max_calls
    self.used = 0

  def take(self) -> None:
    if self.max_calls is not None and self.used >= self.max_calls:
      raise BudgetExceeded(f"--max-calls {self.max_calls} reached after {self.used} model calls")
    self.used += 1


class LimitedBackend(Backend):
  """Applies a shared CallBudget and RateLimiter to every generate call of `inner`."""

  def __init__(self, inner: Backend, budget: CallBudget | None = None, limiter: RateLimiter | None = None):
    self.inner = inner
    self.budget = budget
    self.limiter = limiter
    self.throttle_wait_s = 0.0

  @property
  def model(self) -> str:
    return self.inner.model

  @property
  def supports_explicit(self) -> bool:
    return self.inner.supports_explicit

  @property
  def last_prefix_error(self) -> str | None:
    return self.inner.last_prefix_error

  async def generate(self, req: Request) -> Response:
    if self.budget is not None:
      self.budget.take()
    if self.limiter is not None:
      # Counts the full input, cached or not: assume the provider's TPM limit does too.
      self.throttle_wait_s += await self.limiter.acquire(estimate_tokens(req.system, req.tools, req.msgs))
    return await self.inner.generate(req)

  async def open_prefix(self, system: str, msgs: list[Msg], tools: list[Tool], ttl_s: int) -> PrefixHandle | None:
    return await self.inner.open_prefix(system, msgs, tools, ttl_s)

  async def close_prefix(self, h: PrefixHandle) -> None:
    await self.inner.close_prefix(h)
