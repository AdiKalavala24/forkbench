"""Agent runtime: the generate / tool-call loop, forking and usage accounting.

A fork spawns N children that continue from the parent's conversation. All
children share an identical leading prefix so the provider's prompt cache can
serve it:

- shared prefix = parent.history[:-1], everything before the model turn that
  emitted the fork call;
- each child's tail = a synthetic model call fork(directives=[its own
  directive]) plus a user function result {role, directive, instruction}, so
  siblings never see each other's directives;
- the system prompt and tool declarations are never changed for children. The
  depth cap is enforced by answering a too-deep fork call with an error result,
  not by removing the fork tool, which would break the cached prefix.

Caching modes:
- implicit (default): with priming on, child 0 runs its first request to
  completion before its siblings start, so the provider has committed the
  shared prefix by the time they send theirs. Without the gate all N children
  start at once and each pays full price (a cache stampede).
- explicit: the shared prefix is pinned once with backend.open_prefix(), every
  child request carries the handle, and the cache is closed when the children
  finish. Storage is accounted as tokens x seconds held. If open_prefix
  returns None (free tier, below the minimum size, any error) the fork falls
  back to implicit caching and records the reason.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

from forkrt.backends.base import Backend
from forkrt.pricing import cost
from forkrt.types import Msg, Part, PrefixHandle, Request, Tool, Usage, model_call, user_result, user_text

Handler = Callable[[dict[str, Any]], Any | Awaitable[Any]]

FORK_TOOL = Tool(
  name="fork",
  description=(
    "Split work across parallel copies of yourself. Each directive starts one child that sees "
    "this whole conversation so far and works only on its own directive. Returns the children's "
    "answers in directive order."
  ),
  parameters={
    "type": "object",
    "properties": {"directives": {"type": "array", "items": {"type": "string"}, "description": "One task per child."}},
    "required": ["directives"],
  },
)

CHILD_INSTRUCTION = (
  "You are a forked child. Everything above is shared context from your parent. Work only on your "
  "directive and reply with a concise final answer as plain text."
)


@dataclass
class Node:
  id: str
  depth: int
  history: list[Msg]
  parent: str | None = None
  prefix: PrefixHandle | None = None
  answer: str = ""


@dataclass
class ChildSpec:
  history: list[Msg]
  # The leading messages this child shares with its siblings (may be empty).
  shared_msgs: list[Msg]


class Spawner:
  """Builds child histories from a parent node and its fork directives."""

  def children(self, parent: Node, directives: list[str]) -> list[ChildSpec]:
    raise NotImplementedError


class ForkSpawner(Spawner):
  def children(self, parent: Node, directives: list[str]) -> list[ChildSpec]:
    shared = parent.history[:-1]
    specs = []
    for d in directives:
      tail = [
        model_call(FORK_TOOL.name, {"directives": [d]}),
        user_result(FORK_TOOL.name, {"role": "child", "directive": d, "instruction": CHILD_INSTRUCTION}),
      ]
      specs.append(ChildSpec(history=list(shared) + tail, shared_msgs=shared))
    return specs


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
    spawner: Spawner | None = None,
    max_depth: int = 1,
    priming: bool = True,
    explicit: bool = False,
    ttl_s: int = 600,
  ):
    self.backend = backend
    self.system = system
    self.tools = list(tools or [])
    self.handlers = dict(handlers or {})
    self.sem = asyncio.Semaphore(concurrency)
    self.max_turns = max_turns
    self.max_tokens = max_tokens
    self.spawner = spawner or ForkSpawner()
    self.max_depth = max_depth
    self.priming = priming
    self.explicit = explicit
    self.ttl_s = ttl_s
    self.storage_token_seconds = 0.0
    self.cache_create_tokens = 0
    self.explicit_fallbacks = 0
    self.explicit_errors: list[str] = []
    self.records: list[CallRecord] = []
    self.t0 = time.monotonic()

  # Declared tools never vary between nodes, so they stay inside the shared prefix.
  @property
  def declared_tools(self) -> list[Tool]:
    return self.tools + [FORK_TOOL]

  async def _generate(self, node: Node):
    req = Request(
      system=self.system,
      # Snapshot: the node's history keeps growing after this request is sent.
      msgs=list(node.history),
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
    if call.name == FORK_TOOL.name:
      return await self.dispatch_fork(node, call.args)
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

  async def run_node(self, node: Node, primed: asyncio.Event | None = None) -> str:
    """Agent loop. If `primed` is given it is set once this node's first request completes."""
    try:
      for _ in range(self.max_turns):
        resp = await self._generate(node)
        if primed is not None:
          primed.set()
        node.history.append(Msg("model", resp.parts, raw=resp.raw))
        calls = [p for p in resp.parts if p.kind == "call"]
        if not calls:
          node.answer = "".join(p.text for p in resp.parts if p.kind == "text")
          return node.answer
        results = [Part("result", name=c.name, result=await self.execute(node, c)) for c in calls]
        node.history.append(Msg("user", results))
      node.answer = "[max turns reached]"
      return node.answer
    finally:
      # Never leave siblings waiting on a priming child that failed.
      if primed is not None:
        primed.set()

  async def _run_children(self, children: list[Node], prime: bool) -> list[str]:
    """Run children and return their answers in order.

    A child exception is never turned into an answer: the first one cancels
    the remaining siblings and propagates, so callers see the failure.
    """
    async def gated(child: Node, wait: asyncio.Event | None, primed: asyncio.Event | None) -> str:
      if wait is not None:
        await wait.wait()
      return await self.run_node(child, primed)

    if prime and len(children) > 1:
      # Implicit-cache priming: child 0 completes its first request (which
      # commits the shared prefix to the provider cache) before siblings start.
      gate = asyncio.Event()
      coros = [gated(children[0], None, gate)] + [gated(c, gate, None) for c in children[1:]]
    else:
      coros = [gated(c, None, None) for c in children]
    tasks = [asyncio.create_task(c) for c in coros]
    try:
      await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    finally:
      # Also reached if the caller is cancelled: never leave orphaned children running.
      pending = [t for t in tasks if not t.done()]
      for t in pending:
        t.cancel()
      await asyncio.gather(*pending, return_exceptions=True)
    # Retrieve every exception (so asyncio does not log the others), raise the first.
    errors = [t.exception() for t in tasks if not t.cancelled()]
    first = next((e for e in errors if e is not None), None)
    if first is not None:
      raise first
    return [t.result() for t in tasks]

  async def dispatch_fork(self, node: Node, args: dict[str, Any]) -> Any:
    if node.depth >= self.max_depth:
      return {"error": f"fork depth cap ({self.max_depth}) reached at depth {node.depth}; answer directly instead"}
    directives = args.get("directives")
    if not isinstance(directives, list) or not directives or not all(isinstance(d, str) for d in directives):
      return {"error": "fork needs a non-empty list of string directives"}
    specs = self.spawner.children(node, directives)
    children = [
      Node(id=f"{node.id}.{i}", depth=node.depth + 1, history=spec.history, parent=node.id)
      for i, spec in enumerate(specs)
    ]
    shared = specs[0].shared_msgs
    handle = await self._open_prefix(shared) if self.explicit and shared else None
    for c in children:
      c.prefix = handle
    try:
      # A pinned prefix is already cached, so the priming gate would only add latency.
      answers = await self._run_children(children, prime=self.priming and bool(shared) and handle is None)
    finally:
      if handle is not None:
        await self._close_prefix(handle)
    return {"answers": answers}

  async def _open_prefix(self, shared: list[Msg]) -> PrefixHandle | None:
    err = None
    try:
      handle = await self.backend.open_prefix(self.system, shared, self.declared_tools, self.ttl_s)
    except Exception as e:
      handle, err = None, f"{type(e).__name__}: {e}"
    if handle is None:
      self.explicit_fallbacks += 1
      self.explicit_errors.append(err or self.backend.last_prefix_error or "open_prefix returned None")
      return None
    self.cache_create_tokens += handle.tokens
    return handle

  async def _close_prefix(self, handle: PrefixHandle) -> None:
    try:
      await self.backend.close_prefix(handle)
    except Exception as e:
      self.explicit_errors.append(f"close_prefix: {type(e).__name__}: {e}")
    # Accounts the time actually held. If a provider bills the full TTL
    # regardless of early deletion this underestimates storage; keep ttl_s short.
    self.storage_token_seconds += handle.tokens * (time.monotonic() - handle.created)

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
      "storage_token_seconds": self.storage_token_seconds,
      "cache_create_tokens": self.cache_create_tokens,
      "explicit_fallbacks": self.explicit_fallbacks,
      "explicit_errors": list(self.explicit_errors),
    }

  def total_cost(self) -> float:
    return cost(self.backend.model, self.totals()["usage"], self.storage_token_seconds, self.cache_create_tokens)

  def dump_trace(self, path: str) -> None:
    with open(path, "a") as f:
      for r in self.records:
        f.write(json.dumps(asdict(r)) + "\n")
