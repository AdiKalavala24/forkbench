"""Deterministic offline backend that models provider prompt caching.

Tokens are estimated as len(text) // 4 per segment. A request is split into
segments (system, tools JSON, each message part) and chain-hashed, so each
segment boundary identifies one exact prefix.

Implicit mode: a prefix becomes cacheable only AFTER a request containing it
completes. Requests that start before that pay full price, which is exactly
what makes a cache stampede visible. The cached count is the longest committed
prefix that is at least `min_cache_tokens` long.

Explicit mode: open_prefix pins system + tools + the given messages
immediately; every request carrying that handle gets cached = handle.tokens.
"""
from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import time
from typing import Callable

from forkrt.backends.base import Backend
from forkrt.types import Msg, Part, PrefixHandle, Request, Response, Tool, Usage, render

Responder = Callable[[Request], list[Part]]


def tokens(text: str) -> int:
  return len(text) // 4


def tools_json(tools: list[Tool]) -> str:
  return json.dumps([{"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools], sort_keys=True)


def segments(system: str, tools: list[Tool], msgs: list[Msg]) -> tuple[list[str], list[int]]:
  """Return the segment texts and, per message, the index of its last segment + 1."""
  segs = ["system:" + system, "tools:" + tools_json(tools)]
  ends = []
  for m in msgs:
    for p in m.parts:
      segs.append(f"{m.role}:" + render(p))
    ends.append(len(segs))
  return segs, ends


def estimate_tokens(system: str, tools: list[Tool], msgs: list[Msg]) -> int:
  """Same len // 4 per-segment estimate the mock bills with; real tokenizers differ."""
  return sum(tokens(s) for s in segments(system, tools, msgs)[0])


def chain(segs: list[str]) -> tuple[list[str], list[int]]:
  """Chain hashes and cumulative token counts after each segment."""
  hashes, cums = [], []
  h, cum = "", 0
  for s in segs:
    h = hashlib.sha256((h + "\x00" + s).encode()).hexdigest()
    cum += tokens(s)
    hashes.append(h)
    cums.append(cum)
  return hashes, cums


def default_responder(req: Request) -> list[Part]:
  return [Part("text", text="ok")]


class MockBackend(Backend):
  def __init__(
    self,
    responder: Responder = default_responder,
    explicit: bool = False,
    min_cache_tokens: int = 1024,
    latency_scale: float = 1.0,
    model: str = "mock",
  ):
    self.responder = responder
    self.supports_explicit = explicit
    self.min_cache_tokens = min_cache_tokens
    self.latency_scale = latency_scale
    self.model = model
    self.last_prefix_error = None
    self.committed: set[str] = set()
    self.pinned: dict[str, str] = {}
    self.requests: list[Request] = []
    self._ids = itertools.count()

  def _latency(self, uncached: int, cached: int, output: int) -> float:
    return self.latency_scale * (0.002 + uncached * 2e-6 + cached * 2e-7 + output * 1e-4)

  async def generate(self, req: Request) -> Response:
    self.requests.append(req)
    segs, ends = segments(req.system, req.tools, req.msgs)
    hashes, cums = chain(segs)
    total = cums[-1]
    if req.prefix is not None:
      want = self.pinned.get(req.prefix.name)
      if want is None:
        raise KeyError(f"unknown or closed prefix {req.prefix.name}")
      if hashes[ends[req.prefix.n_msgs - 1] - 1] != want:
        raise ValueError("request does not start with the pinned prefix")
      cached = req.prefix.tokens
    else:
      cached = 0
      for h, c in zip(reversed(hashes), reversed(cums)):
        if h in self.committed:
          cached = c if c >= self.min_cache_tokens else 0
          break
    parts = self.responder(req)
    output = sum(tokens(render(p)) for p in parts) or 1
    t0 = time.monotonic()
    await asyncio.sleep(self._latency(total - cached, cached, output))
    latency = time.monotonic() - t0
    # The request has completed: its whole prompt is now cacheable.
    self.committed.update(hashes)
    usage = Usage(input_uncached=total - cached, input_cached=cached, output=output)
    return Response(parts=parts, usage=usage, latency_s=latency)

  async def open_prefix(self, system: str, msgs: list[Msg], tools: list[Tool], ttl_s: int) -> PrefixHandle | None:
    if not self.supports_explicit:
      self.last_prefix_error = "explicit caching disabled on this mock"
      return None
    segs, _ = segments(system, tools, msgs)
    hashes, cums = chain(segs)
    if cums[-1] < self.min_cache_tokens:
      self.last_prefix_error = f"prefix has {cums[-1]} tokens, below minimum {self.min_cache_tokens}"
      return None
    name = f"mockcache/{next(self._ids)}"
    self.pinned[name] = hashes[-1]
    self.last_prefix_error = None
    return PrefixHandle(name=name, n_msgs=len(msgs), tokens=cums[-1])

  async def close_prefix(self, h: PrefixHandle) -> None:
    self.pinned.pop(h.name, None)
