"""Gemini backend (google-genai SDK).

Caching differences vs Anthropic that matter for forking:

- No breakpoints. Anthropic caches up to an explicit cache_control marker;
  Gemini's implicit cache matches the longest previously seen prefix on its
  own. You cannot say "cache up to here".
- Implicit caching is best-effort. A hit is never guaranteed, so always read
  usage_metadata.cached_content_token_count instead of assuming one.
- Usage accounting differs. Gemini's prompt_token_count INCLUDES cached tokens
  (uncached = prompt - cached). Anthropic's input_tokens EXCLUDES cached reads
  and reports cache writes separately (cache_creation_input_tokens) with a
  write premium. Gemini has no per-request write charge.
- Explicit caches (caches.create) have a TTL and an hourly storage charge, and
  the system instruction and tools must live INSIDE the cache: a request that
  uses cached_content may not also send system_instruction or tools.
- Whether explicit caching is available on the free tier is unconfirmed;
  open_prefix returns None on any error and the runtime falls back to implicit.

Model families:
- gemini-3*: thinking is controlled by thinking_config.thinking_level (default
  LOW). thinking_budget is never sent (sending both is a 400), and temperature
  is left at the provider default, as Google recommends for Gemini 3.
- older (2.5): thinking_budget=0 (Flash / Flash-Lite; 2.5 Pro cannot disable
  thinking and gets the provider default) and temperature 0.
"""
from __future__ import annotations

import asyncio
import os
import random
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as gt

from forkrt.backends.base import Backend
from forkrt.errors import is_daily_quota
from forkrt.pricing import DEFAULT_MODEL
from forkrt.types import Msg, Part, PrefixHandle, Request, Response, Tool, Usage

RETRY_CODES = {429, 500, 503}
# Gemini 3 strictly validates thought signatures on function-call parts and
# rejects calls without one. Synthetic calls we construct (the fork tail) have
# none, so they carry the documented bypass value. UNTESTED against the live API.
SKIP_SIGNATURE = b"skip_thought_signature_validator"
THINKING_LEVELS = {"MINIMAL", "LOW", "MEDIUM", "HIGH"}
_DEFAULT = object()


class GeminiBackend(Backend):
  supports_explicit = True

  def __init__(
    self,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    thinking_budget: Any = _DEFAULT,
    thinking_level: str = "LOW",
    max_retries: int = 5,
    base_backoff_s: float = 2.0,
    client: Any = None,
  ):
    self.model = model
    self.gen3 = model.startswith("gemini-3")
    if self.gen3:
      if thinking_budget is not _DEFAULT:
        raise ValueError(f"{model} takes thinking_level, not thinking_budget (sending both is a 400)")
      thinking_budget = None
      thinking_level = thinking_level.upper()
      if thinking_level not in THINKING_LEVELS:
        raise ValueError(f"thinking_level must be one of {sorted(THINKING_LEVELS)}, got {thinking_level!r}")
    elif thinking_budget is _DEFAULT:
      # 0 disables thinking on 2.5 Flash / Flash-Lite; 2.5 Pro cannot disable
      # thinking, so it gets the provider default (None).
      thinking_budget = None if "pro" in model else 0
    self.thinking_budget = thinking_budget
    self.thinking_level = thinking_level if self.gen3 else None
    self.max_retries = max_retries
    self.base_backoff_s = base_backoff_s
    self.last_prefix_error = None
    self._api_key = api_key
    self._client = client

  @property
  def client(self):
    if self._client is None:
      self._client = genai.Client(api_key=self._api_key or os.environ.get("GEMINI_API_KEY"))
    return self._client

  # ---- conversion ----

  def _part(self, p: Part) -> gt.Part:
    if p.kind == "text":
      return gt.Part(text=p.text)
    if p.kind == "call":
      part = gt.Part(function_call=gt.FunctionCall(name=p.name, args=p.args))
      if self.gen3:
        part.thought_signature = SKIP_SIGNATURE
      return part
    response = p.result if isinstance(p.result, dict) else {"result": p.result}
    return gt.Part(function_response=gt.FunctionResponse(name=p.name, response=response))

  def to_content(self, m: Msg) -> gt.Content:
    # Model turns keep their native Content so thought signatures round-trip.
    if m.role == "model" and m.raw is not None:
      return m.raw
    return gt.Content(role=m.role, parts=[self._part(p) for p in m.parts])

  def to_tools(self, tools: list[Tool]) -> list[gt.Tool]:
    if not tools:
      return []
    decls = [gt.FunctionDeclaration(name=t.name, description=t.description, parameters_json_schema=t.parameters) for t in tools]
    return [gt.Tool(function_declarations=decls)]

  def _config(self, req: Request) -> gt.GenerateContentConfig:
    kw: dict[str, Any] = {
      "max_output_tokens": req.max_tokens,
      "automatic_function_calling": gt.AutomaticFunctionCallingConfig(disable=True),
    }
    if self.gen3:
      # No temperature and never thinking_budget for Gemini 3.
      kw["thinking_config"] = gt.ThinkingConfig(thinking_level=self.thinking_level)
    else:
      kw["temperature"] = 0
      if self.thinking_budget is not None:
        kw["thinking_config"] = gt.ThinkingConfig(thinking_budget=self.thinking_budget)
    if req.prefix is not None:
      # System instruction and tools live inside the cache and must be omitted.
      kw["cached_content"] = req.prefix.name
    else:
      kw["system_instruction"] = req.system
      tools = self.to_tools(req.tools)
      if tools:
        kw["tools"] = tools
    return gt.GenerateContentConfig(**kw)

  @staticmethod
  def parse(resp: Any) -> tuple[list[Part], Usage, Any]:
    parts: list[Part] = []
    content = resp.candidates[0].content if resp.candidates else None
    for p in (content.parts if content and content.parts else []):
      if p.thought:
        continue
      if p.function_call is not None:
        parts.append(Part("call", name=p.function_call.name, args=dict(p.function_call.args or {})))
      elif p.text:
        parts.append(Part("text", text=p.text))
    um = resp.usage_metadata
    prompt = (um.prompt_token_count or 0) if um else 0
    cached = (um.cached_content_token_count or 0) if um else 0
    output = ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0
    return parts, Usage(input_uncached=prompt - cached, input_cached=cached, output=output), content

  # ---- backend API ----

  async def generate(self, req: Request) -> Response:
    msgs = req.msgs[req.prefix.n_msgs:] if req.prefix is not None else req.msgs
    contents = [self.to_content(m) for m in msgs]
    config = self._config(req)
    retries, backoff = 0, 0.0
    for attempt in range(self.max_retries + 1):
      t0 = time.monotonic()
      try:
        resp = await self.client.aio.models.generate_content(model=self.model, contents=contents, config=config)
      except genai_errors.APIError as e:
        # A per-day quota will not reset within any reasonable backoff.
        if e.code not in RETRY_CODES or is_daily_quota(e) or attempt == self.max_retries:
          raise
        delay = self.base_backoff_s * 2 ** attempt + random.uniform(0, self.base_backoff_s)
        retries += 1
        backoff += delay
        await asyncio.sleep(delay)
        continue
      # Latency of the successful attempt only.
      latency = time.monotonic() - t0
      break
    parts, usage, content = self.parse(resp)
    return Response(parts=parts, usage=usage, latency_s=latency, retries=retries, backoff_s=backoff, raw=content)

  async def open_prefix(self, system: str, msgs: list[Msg], tools: list[Tool], ttl_s: int) -> PrefixHandle | None:
    try:
      kw: dict[str, Any] = {
        "system_instruction": system,
        "contents": [self.to_content(m) for m in msgs],
        "ttl": f"{int(ttl_s)}s",
      }
      gtools = self.to_tools(tools)
      if gtools:
        kw["tools"] = gtools
      cache = await self.client.aio.caches.create(model=self.model, config=gt.CreateCachedContentConfig(**kw))
      tokens = cache.usage_metadata.total_token_count if cache.usage_metadata else 0
      self.last_prefix_error = None
      return PrefixHandle(name=cache.name, n_msgs=len(msgs), tokens=tokens or 0)
    except Exception as e:
      self.last_prefix_error = f"{type(e).__name__}: {e}"
      return None

  async def close_prefix(self, h: PrefixHandle) -> None:
    await self.client.aio.caches.delete(name=h.name)
