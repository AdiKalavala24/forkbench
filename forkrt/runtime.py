"""Agent runtime: the generate / tool-call loop and usage accounting."""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

from forkrt.backends.base import Backend
from forkrt.pricing import cost
from forkrt.types import Msg, Part, PrefixHandle, Request, Tool, Usage, user_text

Handler = Callable[[dict[str, Any]], Any | Awaitable[Any]]


@dataclass
class Node:
  id: str
  depth: int
  history: list[Msg]
  parent: str | None = None
  prefix: PrefixHandle | None = None
  answer: str = ""


@dataclass
class CallRecord:
  node: str
  depth: int
  tag: str
  n_msgs: int
  usage: Usage
  latency_s: float
  retries: int
  backoff_s: float
  prefix: str | None
  t_start: float
  t_end: float


class Runtime:
  def __init__(
    self,
    backend: Backend,
    system: str,
    tools: list[Tool] | None = None,
    handlers: dict[str, Handler] | None = None,
    concurrency: int = 8,
    max_turns: int = 8,
    max_tokens: int = 1024,
  ):
    self.backend = backend
    self.system = system
    self.tools = list(tools or [])
    self.handlers = dict(handlers or {})
    self.sem = asyncio.Semaphore(concurrency)
    self.max_turns = max_turns
    self.max_tokens = max_tokens
    self.records: list[CallRecord] = []
    self.t0 = time.monotonic()

  # Declared tools never vary between nodes, so they stay inside the shared prefix.
  @property
  def declared_tools(self) -> list[Tool]:
    return self.tools

  async def _generate(self, node: Node):
    req = Request(
      system=self.system,
      msgs=node.history,
      tools=self.declared_tools,
      max_tokens=self.max_tokens,
      prefix=node.prefix,
      tag=node.id,
    )
    # The semaphore bounds in-flight provider calls only; it is never held
    # while a node waits on its children.
    async with self.sem:
      t_start = time.monotonic() - self.t0
      resp = await self.backend.generate(req)
      t_end = time.monotonic() - self.t0
    self.records.append(CallRecord(
      node=node.id,
      depth=node.depth,
      tag=req.tag,
      n_msgs=len(req.msgs),
      usage=resp.usage,
      latency_s=resp.latency_s,
      retries=resp.retries,
      backoff_s=resp.backoff_s,
      prefix=node.prefix.name if node.prefix else None,
      t_start=t_start,
      t_end=t_end,
    ))
    return resp

  async def execute(self, node: Node, call: Part) -> Any:
    fn = self.handlers.get(call.name)
    if fn is None:
      return {"error": f"unknown tool {call.name}"}
    try:
      out = fn(call.args)
      if inspect.isawaitable(out):
        out = await out
      return out
    except Exception as e:
      return {"error": f"{type(e).__name__}: {e}"}

  async def run_node(self, node: Node) -> str:
    for _ in range(self.max_turns):
      resp = await self._generate(node)
      node.history.append(Msg("model", resp.parts, raw=resp.raw))
      calls = [p for p in resp.parts if p.kind == "call"]
      if not calls:
        node.answer = "".join(p.text for p in resp.parts if p.kind == "text")
        return node.answer
      results = [Part("result", name=c.name, result=await self.execute(node, c)) for c in calls]
      node.history.append(Msg("user", results))
    node.answer = "[max turns reached]"
    return node.answer

  async def run(self, prompt: str) -> str:
    root = Node(id="root", depth=0, history=[user_text(prompt)])
    return await self.run_node(root)

  def totals(self) -> dict[str, Any]:
    usage = Usage()
    for r in self.records:
      usage = usage + r.usage
    return {
      "calls": len(self.records),
      "usage": usage,
      "retries": sum(r.retries for r in self.records),
      "backoff_s": sum(r.backoff_s for r in self.records),
      "latencies": [r.latency_s for r in self.records],
    }

  def total_cost(self) -> float:
    return cost(self.backend.model, self.totals()["usage"])

  def dump_trace(self, path: str) -> None:
    with open(path, "a") as f:
      for r in self.records:
        f.write(json.dumps(asdict(r)) + "\n")
