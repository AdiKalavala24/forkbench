import asyncio
import json

from forkrt.backends.mock import MockBackend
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
