import asyncio
import json

from forkrt.backends.mock import MockBackend
from forkrt.pricing import cost
from forkrt.runtime import Runtime
from forkrt.types import Part, Tool


ADD = Tool("add", "Add two ints.", {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}})


def last_result(req):
  last = req.msgs[-1].parts[-1]
  return last.result if last.kind == "result" else None


def test_agent_loop_executes_tools_and_accounts_usage(tmp_path):
  def responder(req):
    res = last_result(req)
    if res is None:
      return [Part("call", name="add", args={"a": 2, "b": 3})]
    return [Part("text", text=f"sum={res}")]

  async def main():
    rt = Runtime(MockBackend(responder, latency_scale=0), "sys", [ADD], {"add": lambda a: a["a"] + a["b"]})
    return rt, await rt.run("add 2 and 3")

  rt, answer = asyncio.run(main())
  assert answer == "sum=5"
  t = rt.totals()
  assert t["calls"] == 2 and t["usage"].output > 0
  assert rt.total_cost() > 0
  path = tmp_path / "trace.jsonl"
  rt.dump_trace(str(path))
  rows = [json.loads(l) for l in path.read_text().splitlines()]
  assert [r["node"] for r in rows] == ["root", "root"]


def test_unknown_tool_and_handler_error_become_results():
  def responder(req):
    res = last_result(req)
    if res is None:
      return [Part("call", name="nope", args={}), Part("call", name="add", args={})]
    return [Part("text", text=json.dumps(req.msgs[-1].parts[0].result) + json.dumps(res))]

  async def main():
    rt = Runtime(MockBackend(responder, latency_scale=0), "sys", [ADD], {"add": lambda a: a["a"] + a["b"]})
    return await rt.run("go")

  answer = asyncio.run(main())
  assert "unknown tool nope" in answer and "KeyError" in answer


# ---- forking ----

from forkrt.runtime import ForkSpawner, Node
from forkrt.types import model_call, render, user_text

CONTEXT = "shared context " * 1000  # ~3750 tokens


def fork_responder(req):
  """Root forks on its first turn; children answer from their directive."""
  last = req.msgs[-1].parts[-1]
  if req.tag == "root":
    if last.kind == "text":
      return [Part("call", name="fork", args={"directives": ["a", "b", "c"]})]
    return [Part("text", text=",".join(last.result["answers"]))]
  if last.kind == "result" and last.name == "fork":
    if "error" in last.result:
      return [Part("text", text="survived")]
    d = last.result["directive"]
    if d == "deep":
      return [Part("call", name="fork", args={"directives": ["x", "y"]})]
    return [Part("text", text=f"done:{d}")]
  return [Part("text", text="?")]


def scripted_root(n):
  return Node(id="root", depth=0, history=[
    user_text("Task:\n" + CONTEXT),
    model_call("fork", {"directives": [f"d{i}" for i in range(n)]}),
  ])


def run_scripted(n, **kw):
  async def main():
    be = MockBackend(fork_responder, **{"latency_scale": 0, **kw.pop("backend_kw", {})})
    rt = Runtime(be, "sys", **kw)
    root = scripted_root(n)
    out = await rt.dispatch_fork(root, root.history[-1].parts[0].args)
    return rt, be, out
  return asyncio.run(main())


def test_model_initiated_fork_answers_in_order():
  async def main():
    rt = Runtime(MockBackend(fork_responder, latency_scale=0), "sys")
    return await rt.run("Task:\n" + CONTEXT)
  assert asyncio.run(main()) == "done:a,done:b,done:c"


def test_primed_fork_beats_unprimed():
  n = 6
  rt_u, _, out_u = run_scripted(n, priming=False)
  rt_p, _, out_p = run_scripted(n, priming=True)
  assert out_u == out_p == {"answers": [f"done:d{i}" for i in range(n)]}
  cached_u = [r.usage.input_cached for r in rt_u.records]
  cached_p = [r.usage.input_cached for r in rt_p.records]
  assert sum(cached_u) == 0
  assert sum(1 for c in cached_p if c > 0) == n - 1
  assert rt_p.total_cost() < rt_u.total_cost()


def test_shared_prefix_identical_and_siblings_isolated():
  n = 4
  _, be, _ = run_scripted(n)
  root = scripted_root(n)
  shared = [render(p) for m in root.history[:-1] for p in m.parts]
  for req in be.requests:
    rendered = [render(p) for m in req.msgs for p in m.parts]
    assert rendered[:len(shared)] == shared
    own = req.msgs[-1].parts[0].result["directive"]
    tail = "".join(rendered[len(shared):])
    assert own in tail
    assert not any(f'"d{i}"' in tail for i in range(n) if f"d{i}" != own)
  assert len({(r.system, json.dumps([t.name for t in r.tools])) for r in be.requests}) == 1


def test_child_fork_at_depth_cap_gets_error_and_survives():
  def responder(req):
    last = req.msgs[-1].parts[-1]
    if req.tag == "root" and last.kind == "text":
      return [Part("call", name="fork", args={"directives": ["deep", "a"]})]
    return fork_responder(req)

  async def main():
    rt = Runtime(MockBackend(responder, latency_scale=0), "sys", max_depth=1)
    return rt, await rt.run("Task:\n" + CONTEXT)

  rt, answer = asyncio.run(main())
  assert answer == "survived,done:a"
  assert all(r.depth <= 1 for r in rt.records)
  assert "fork" in [t.name for t in rt.declared_tools]


def test_no_deadlock_when_priming_child_raises():
  def responder(req):
    if req.tag == "root.0":
      raise RuntimeError("boom")
    return fork_responder(req)

  async def main():
    rt = Runtime(MockBackend(responder, latency_scale=0), "sys", priming=True)
    root = scripted_root(4)
    return await asyncio.wait_for(rt.dispatch_fork(root, root.history[-1].parts[0].args), timeout=5)

  import pytest
  with pytest.raises(RuntimeError, match="boom"):
    asyncio.run(main())


def test_child_exception_propagates_and_cancels_siblings():
  started, finished = [], []

  class Slow(MockBackend):
    async def generate(self, req):
      started.append(req.tag)
      if req.tag == "root.1":
        raise ConnectionError("down")
      await asyncio.sleep(5)
      finished.append(req.tag)
      return await super().generate(req)

  async def main():
    rt = Runtime(Slow(fork_responder, latency_scale=0), "sys", priming=False)
    root = scripted_root(4)
    try:
      await asyncio.wait_for(rt.dispatch_fork(root, root.history[-1].parts[0].args), timeout=2)
    finally:
      await asyncio.sleep(0)
    return rt

  import pytest
  with pytest.raises(ConnectionError, match="down"):
    asyncio.run(main())
  assert sorted(started) == ["root.0", "root.1", "root.2", "root.3"] and finished == []


def test_model_driven_run_propagates_child_failure():
  def responder(req):
    if req.tag.startswith("root."):
      raise ValueError("child exploded")
    return fork_responder(req)

  async def main():
    return await Runtime(MockBackend(responder, latency_scale=0), "sys").run("Task:\n" + CONTEXT)

  import pytest
  with pytest.raises(ValueError, match="child exploded"):
    asyncio.run(main())


# ---- explicit caching ----

def test_explicit_mode_caches_all_children_and_charges_storage():
  n = 4
  rt, _, out = run_scripted(n, explicit=True, backend_kw={"explicit": True, "latency_scale": 0.01})
  assert out == {"answers": [f"done:d{i}" for i in range(n)]}
  assert len(rt.records) == n
  for r in rt.records:
    assert r.prefix is not None
    assert r.usage.input_cached / (r.usage.input_cached + r.usage.input_uncached) > 0.9
  t = rt.totals()
  assert t["explicit_fallbacks"] == 0 and t["explicit_errors"] == []
  assert t["cache_create_tokens"] > 0 and t["storage_token_seconds"] > 0
  assert rt.total_cost() > cost("mock", t["usage"])


def test_explicit_falls_back_when_prefix_below_minimum():
  n = 3
  rt, be, out = run_scripted(n, explicit=True, backend_kw={"explicit": True, "min_cache_tokens": 10**6})
  assert out == {"answers": [f"done:d{i}" for i in range(n)]}
  t = rt.totals()
  assert t["explicit_fallbacks"] == 1 and "below minimum" in t["explicit_errors"][0]
  assert t["cache_create_tokens"] == 0 and t["storage_token_seconds"] == 0
  assert all(r.prefix is None for r in rt.records)
  assert be.pinned == {}


def test_explicit_falls_back_when_open_prefix_raises():
  class Broken(MockBackend):
    async def open_prefix(self, *a, **kw):
      raise ConnectionError("no network")

  async def main():
    rt = Runtime(Broken(fork_responder, explicit=True, latency_scale=0), "sys", explicit=True)
    root = scripted_root(2)
    return rt, await rt.dispatch_fork(root, root.history[-1].parts[0].args)

  rt, out = asyncio.run(main())
  assert out == {"answers": ["done:d0", "done:d1"]}
  assert rt.explicit_fallbacks == 1 and "no network" in rt.explicit_errors[0]
