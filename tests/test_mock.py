import asyncio

from forkrt.backends.mock import MockBackend
from forkrt.types import Request, user_text

BIG = "x" * 8000  # 2000 tokens


def req(*texts, prefix=None):
  return Request(system="sys", msgs=[user_text(t) for t in texts], tools=[], prefix=prefix)


def test_implicit_cache_only_after_completion():
  async def main():
    be = MockBackend(latency_scale=0)
    first = await be.generate(req(BIG, "a"))
    second = await be.generate(req(BIG, "b"))
    return first, second
  first, second = asyncio.run(main())
  assert first.usage.input_cached == 0
  assert second.usage.input_cached >= 2000
  assert second.usage.input_uncached < 10


def test_concurrent_requests_miss_cache():
  async def main():
    be = MockBackend(latency_scale=0)
    return await asyncio.gather(*(be.generate(req(BIG, str(i))) for i in range(4)))
  rs = asyncio.run(main())
  assert all(r.usage.input_cached == 0 for r in rs)


def test_short_prefix_not_cached():
  async def main():
    be = MockBackend(latency_scale=0)
    await be.generate(req("short", "a"))
    return await be.generate(req("short", "b"))
  assert asyncio.run(main()).usage.input_cached == 0


def test_explicit_prefix_and_fallback():
  async def main():
    be = MockBackend(explicit=True, latency_scale=0)
    h = await be.open_prefix("sys", [user_text(BIG)], [], ttl_s=60)
    r = await be.generate(req(BIG, "q", prefix=h))
    await be.close_prefix(h)
    tiny = await be.open_prefix("sys", [user_text("tiny")], [], ttl_s=60)
    return h, r, tiny, be.last_prefix_error
  h, r, tiny, err = asyncio.run(main())
  assert r.usage.input_cached == h.tokens >= 2000
  assert tiny is None and "below minimum" in err
