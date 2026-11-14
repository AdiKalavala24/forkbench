"""Offline checks of the Gemini adapter against the installed google-genai SDK. No network."""
import asyncio

import pytest

gt = pytest.importorskip("google.genai.types")
from google.genai import errors

from forkrt.backends.gemini import SKIP_SIGNATURE, GeminiBackend
from forkrt.runtime import FORK_TOOL
from forkrt.types import PrefixHandle, Request, model_call, user_result, user_text


def test_sdk_fields_exist():
  checks = {
    gt.FunctionDeclaration: ["parameters_json_schema"],
    gt.GenerateContentConfig: ["cached_content", "thinking_config", "automatic_function_calling", "system_instruction", "tools"],
    gt.ThinkingConfig: ["thinking_budget"],
    gt.CreateCachedContentConfig: ["ttl", "tools", "system_instruction", "contents"],
    gt.Part: ["thought_signature", "thought"],
    gt.GenerateContentResponseUsageMetadata: ["cached_content_token_count", "thoughts_token_count", "prompt_token_count", "candidates_token_count"],
    gt.CachedContentUsageMetadata: ["total_token_count"],
  }
  missing = [(c.__name__, f) for c, fs in checks.items() for f in fs if f not in c.model_fields]
  assert missing == []


def test_config_with_and_without_prefix():
  be = GeminiBackend("gemini-2.5-flash", client=object())
  msgs = [user_text("hi"), model_call("fork", {"directives": ["a"]}), user_result("fork", {"x": 1})]
  cfg = be._config(Request("sys", msgs, [FORK_TOOL]))
  assert cfg.system_instruction == "sys" and cfg.tools and cfg.thinking_config.thinking_budget == 0
  assert cfg.automatic_function_calling.disable is True and cfg.temperature == 0
  cfg = be._config(Request("sys", msgs, [FORK_TOOL], prefix=PrefixHandle("cachedContents/x", 1, 5000)))
  assert cfg.system_instruction is None and cfg.tools is None and cfg.cached_content == "cachedContents/x"
  assert be.to_content(msgs[1]).parts[0].thought_signature is None
  assert GeminiBackend("gemini-2.5-pro", client=object()).thinking_budget is None


MSGS = [user_text("hi"), model_call("fork", {"directives": ["a"]}), user_result("fork", {"x": 1})]


def test_gemini3_config_uses_thinking_level_and_no_temperature():
  for model in ["gemini-3.8-flash", "gemini-3-pro-preview"]:
    be = GeminiBackend(model, client=object())
    for prefix in [None, PrefixHandle("cachedContents/x", 1, 5000)]:
      cfg = be._config(Request("sys", MSGS, [FORK_TOOL], prefix=prefix))
      assert cfg.thinking_config.thinking_level == gt.ThinkingLevel.LOW
      assert cfg.thinking_config.thinking_budget is None
      assert cfg.temperature is None
      dumped = cfg.model_dump(exclude_none=True)
      assert "temperature" not in dumped and "thinking_budget" not in dumped["thinking_config"]
    assert be.to_content(MSGS[1]).parts[0].thought_signature == SKIP_SIGNATURE
  cfg = GeminiBackend("gemini-3.8-flash", thinking_level="high", client=object())._config(Request("s", MSGS, []))
  assert cfg.thinking_config.thinking_level == gt.ThinkingLevel.HIGH
  with pytest.raises(ValueError, match="thinking_level"):
    GeminiBackend("gemini-3.8-flash", thinking_level="extreme", client=object())
  with pytest.raises(ValueError, match="not thinking_budget"):
    GeminiBackend("gemini-3.8-flash", thinking_budget=0, client=object())


def test_older_models_keep_thinking_budget_and_temperature_zero():
  for model, budget in [("gemini-2.5-flash", 0), ("gemini-2.5-flash-lite", 0), ("gemini-2.5-pro", None)]:
    be = GeminiBackend(model, thinking_level="HIGH", client=object())
    cfg = be._config(Request("sys", MSGS, [FORK_TOOL]))
    assert cfg.temperature == 0
    if budget is None:
      assert cfg.thinking_config is None
    else:
      assert cfg.thinking_config.thinking_budget == 0 and cfg.thinking_config.thinking_level is None
    assert be.to_content(MSGS[1]).parts[0].thought_signature is None


def test_parse_skips_thoughts_and_splits_usage():
  r = gt.GenerateContentResponse(
    candidates=[gt.Candidate(content=gt.Content(role="model", parts=[
      gt.Part(text="hmm", thought=True), gt.Part(text="ans"),
      gt.Part(function_call=gt.FunctionCall(name="fork", args={"directives": ["q"]})),
    ]))],
    usage_metadata=gt.GenerateContentResponseUsageMetadata(
      prompt_token_count=1000, cached_content_token_count=800, candidates_token_count=10, thoughts_token_count=5),
  )
  parts, usage, raw = GeminiBackend.parse(r)
  assert [p.kind for p in parts] == ["text", "call"] and parts[0].text == "ans"
  assert (usage.input_uncached, usage.input_cached, usage.output) == (200, 800, 15)
  assert raw is r.candidates[0].content


class _Ns:
  pass


def _client(models=None, caches=None):
  c = _Ns()
  c.aio = _Ns()
  c.aio.models, c.aio.caches = models, caches
  return c


def test_retries_then_succeeds_and_prefix_failure_returns_none():
  class Models:
    n = 0

    async def generate_content(self, model, contents, config):
      self.n += 1
      if self.n == 1:
        raise errors.ServerError(503, {"error": {"code": 503, "message": "overloaded"}})
      if self.n == 2:
        raise errors.ClientError(429, {"error": {"code": 429, "message": "quota"}})
      return gt.GenerateContentResponse(
        candidates=[gt.Candidate(content=gt.Content(role="model", parts=[gt.Part(text="ok")]))],
        usage_metadata=gt.GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=1))

  class Caches:
    async def create(self, **kw):
      raise errors.ClientError(400, {"error": {"code": 400, "message": "too small"}})

  be = GeminiBackend(client=_client(Models(), Caches()), base_backoff_s=0.001)
  r = asyncio.run(be.generate(Request("s", [user_text("hi")], [])))
  assert r.parts[0].text == "ok" and r.retries == 2 and r.backoff_s > 0
  assert asyncio.run(be.open_prefix("s", [user_text("x")], [], 60)) is None
  assert "too small" in be.last_prefix_error


def test_non_retryable_error_raises():
  class Models:
    async def generate_content(self, model, contents, config):
      raise errors.ClientError(400, {"error": {"code": 400, "message": "bad"}})

  be = GeminiBackend(client=_client(Models()), base_backoff_s=0.001)
  with pytest.raises(errors.ClientError):
    asyncio.run(be.generate(Request("s", [user_text("hi")], [])))


def test_daily_quota_429_is_not_retried():
  class Models:
    n = 0

    async def generate_content(self, model, contents, config):
      self.n += 1
      raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": "Quota exceeded for quota metric, quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"}})

  models = Models()
  be = GeminiBackend(client=_client(models), base_backoff_s=0.001)
  with pytest.raises(errors.ClientError):
    asyncio.run(be.generate(Request("s", [user_text("hi")], [])))
  assert models.n == 1
