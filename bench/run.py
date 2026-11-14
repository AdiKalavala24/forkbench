"""Benchmark runner: forking vs naive sub-agent spawning on repo questions.

The parent is scripted (it has already read the repo and emitted a fork call),
so every run measures only what the N children cost.

  python -m bench.run --backend mock --repo-path ../requests_repo
  GEMINI_API_KEY=... python -m bench.run --backend gemini -n 4 --repeats 1
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import secrets
import statistics
import sys
import time
from pathlib import Path

from bench.repo import build_brief, load_repo, make_questions, norm
from bench.spawners import READ_REPO, BriefSpawner, RereadSpawner
from forkrt.backends.base import Backend
from forkrt.backends.limits import CallBudget, LimitedBackend, RateLimiter
from forkrt.backends.mock import MockBackend, estimate_tokens
from forkrt.errors import fatal_reason
from forkrt.pricing import DEFAULT_MODEL, NoPriceTable, min_cache_tokens
from forkrt.runtime import FORK_TOOL, ForkSpawner, Node, Runtime
from forkrt.types import Part, Request, model_call, render, user_result, user_text

STRATEGIES = {
  "naive_reread": {"spawner": "reread", "priming": False, "explicit": False},
  "naive_brief": {"spawner": "brief", "priming": False, "explicit": False},
  "fork_unprimed": {"spawner": "fork", "priming": False, "explicit": False},
  "fork_primed": {"spawner": "fork", "priming": True, "explicit": False},
  "fork_explicit": {"spawner": "fork", "priming": True, "explicit": True},
}

SYSTEM = (
  "You are a careful code analysis agent. You answer questions about a Python repository using only "
  "the source you have been shown. If the answer is not in your context, reply exactly: unknown."
)
TASK = "Answer a batch of questions about this repository. Read the repository first, then split the questions across forked children."
QID = re.compile(r"\[q\d{2}\]")
MAX_TURNS = 4


def make_system() -> str:
  # A fresh nonce per run keeps provider caches from earlier runs from leaking in.
  return f"[run {secrets.token_hex(8)}] {SYSTEM}"


def scripted_history(repo_text: str, directives: list[str]) -> list:
  """The scripted parent: it has read the repo and emitted one fork call."""
  return [
    user_text(TASK),
    model_call(READ_REPO.name, {}),
    user_result(READ_REPO.name, {"repo": repo_text}),
    model_call(FORK_TOOL.name, {"directives": directives}),
  ]


def shared_prefix_tokens(repo_text: str) -> int:
  """Estimated size of what fork children share: system + tools + history[:-1]."""
  return estimate_tokens(make_system(), [READ_REPO, FORK_TOOL], scripted_history(repo_text, [])[:-1])


def cache_warning(model: str, prefix_tokens: int) -> str | None:
  minimum = min_cache_tokens(model)
  if minimum is None:
    return (f"WARNING: no implicit-cache minimum known for {model}; cannot tell whether the "
            f"~{prefix_tokens}-token shared prefix is cacheable.")
  if prefix_tokens < minimum:
    return (f"WARNING: the shared prefix is ~{prefix_tokens} tokens (len/4 estimate), below the {minimum}-token "
            f"implicit-cache minimum for {model}. Fork strategies will likely get no cache hits.")
  return None


def make_spawner(cfg: dict, repo_text: str, brief: str):
  return {"fork": ForkSpawner, "reread": lambda: RereadSpawner(repo_text), "brief": lambda: BriefSpawner(brief)}[cfg["spawner"]]()


def plan_sweep(strategies: list[str], ns: list[int], repeats: int, repo_text: str, items, brief: str, seed: int) -> dict:
  """Planned model calls and estimated input tokens (len/4, before caching discounts)."""
  tools = [READ_REPO, FORK_TOOL]
  system = make_system()
  calls = tokens = 0
  for s in strategies:
    cfg = STRATEGIES[s]
    for n in ns:
      directives = [q["text"] for q in make_questions(items, n, seed)]
      root = Node(id="root", depth=0, history=scripted_history(repo_text, directives))
      specs = make_spawner(cfg, repo_text, brief).children(root, directives)
      per_run = sum(estimate_tokens(system, tools, spec.history) for spec in specs)
      if cfg["explicit"]:
        # Creating the explicit cache processes the shared prefix once more.
        per_run += estimate_tokens(system, tools, specs[0].shared_msgs)
      calls += len(specs) * repeats
      tokens += per_run * repeats
  return {"runs": len(strategies) * len(ns) * repeats, "calls": calls, "max_calls": calls * MAX_TURNS, "input_tokens": tokens}


def format_plan(plan: dict, strategies: list[str], ns: list[int], repeats: int, model: str) -> str:
  return "\n".join([
    f"PLAN: {plan['runs']} runs on {model} = {len(strategies)} strategies x n in {ns} x {repeats} repeats",
    f"  strategies: {', '.join(strategies)}",
    f"  model calls: {plan['calls']} (one per child; up to {plan['max_calls']} if every child uses all {MAX_TURNS} turns)",
    f"  estimated input tokens: {plan['input_tokens']:,} (len/4 estimate, before caching discounts)",
  ])


class SweepAborted(RuntimeError):
  pass


class RunFailed(RuntimeError):
  """The run produced no usable measurement even though nothing raised."""


def check_run(out: dict, rt: Runtime, n_questions: int) -> list[str]:
  """Guard against failures that were swallowed instead of raised."""
  if "error" in out:
    raise RunFailed(f"fork was rejected: {out['error']}")
  answers = out.get("answers", [])
  if not rt.records:
    raise RunFailed("zero model calls were made")
  if len(answers) != n_questions or not all(isinstance(a, str) for a in answers):
    raise RunFailed(f"expected {n_questions} string answers, got {answers!r:.200}")
  # Every child must have made at least one call; one that did not can only
  # have an answer derived from an exception, not from the model.
  called = {r.node for r in rt.records}
  silent = [f"root.{i}" for i in range(n_questions) if f"root.{i}" not in called]
  if silent:
    raise RunFailed(f"children made no model calls: {', '.join(silent)}")
  return answers


def mock_responder(questions: list[dict]):
  """Answers correctly only if the repo is in context, or (file_of only) if the brief is."""
  by_id = {q["id"]: q for q in questions}

  def respond(req: Request) -> list[Part]:
    parts = [p for m in req.msgs for p in m.parts]
    # Structural checks: question texts themselves mention '### FILE:'.
    is_repo = [p.kind == "result" and p.name == READ_REPO.name for p in parts]
    has_repo = any(is_repo)
    texts = [render(p) for p, repo in zip(parts, is_repo) if not repo]
    has_brief = any("Repository digest" in t for t in texts)
    q = None
    for t in reversed(texts):
      ids = QID.findall(t)
      if ids:
        q = by_id.get(ids[-1])
        break
    if q is None:
      return [Part("text", text="unknown")]
    if has_repo or (has_brief and q["kind"] == "file_of"):
      return [Part("text", text=q["answer"])]
    return [Part("text", text="unknown")]

  return respond


def make_backend(args, questions: list[dict]) -> Backend:
  if args.backend == "mock":
    return MockBackend(mock_responder(questions), explicit=True, latency_scale=args.latency_scale, model=args.model)
  from forkrt.backends.gemini import GeminiBackend
  return GeminiBackend(model=args.model, thinking_level=args.thinking_level)


async def run_one(args, strategy: str, n: int, repeat: int, repo_text: str, items, brief: str) -> dict:
  cfg = STRATEGIES[strategy]
  questions = make_questions(items, n, args.seed)
  backend = make_backend(args, questions)
  guards = getattr(args, "guards", None)
  if guards is not None:
    backend = LimitedBackend(backend, *guards)
  system = make_system()
  spawner = make_spawner(cfg, repo_text, brief)
  rt = Runtime(
    backend, system, tools=[READ_REPO], handlers={READ_REPO.name: lambda a: {"repo": repo_text}},
    concurrency=args.concurrency, max_turns=MAX_TURNS, max_tokens=256, spawner=spawner,
    priming=cfg["priming"], explicit=cfg["explicit"], ttl_s=args.ttl,
  )
  directives = [q["text"] for q in questions]
  root = Node(id="root", depth=0, history=scripted_history(repo_text, directives))
  t0 = time.monotonic()
  out = await rt.dispatch_fork(root, {"directives": directives})
  wall = time.monotonic() - t0
  answers = check_run(out, rt, len(questions))
  correct = sum(norm(a) == norm(q["answer"]) for a, q in zip(answers, questions))
  t = rt.totals()
  u = t["usage"]
  try:
    shadow_cost, cost_note = rt.total_cost(), None
  except NoPriceTable as e:
    # Never fall back to some other model's prices.
    shadow_cost, cost_note = None, str(e)
  if args.trace:
    Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
    rt.dump_trace(args.trace)
  return {
    "strategy": strategy,
    "n": n,
    "repeat": repeat,
    "backend": args.backend,
    "model": backend.model,
    "wall_s": round(wall, 4),
    "calls": t["calls"],
    "input_uncached": u.input_uncached,
    "input_cached": u.input_cached,
    "output": u.output,
    "cached_frac": round(u.input_cached / max(1, u.input_cached + u.input_uncached), 4),
    "cache_create_tokens": t["cache_create_tokens"],
    "shadow_cost_usd": shadow_cost,
    "cost_note": cost_note,
    "p50_call_latency_s": round(statistics.median(t["latencies"]), 4) if t["latencies"] else None,
    "retries": t["retries"],
    "throttle_wait_s": round(backend.throttle_wait_s, 3) if isinstance(backend, LimitedBackend) else 0.0,
    "backoff_s": round(t["backoff_s"], 3),
    "explicit_fallbacks": t["explicit_fallbacks"],
    "explicit_error": t["explicit_errors"][0] if t["explicit_errors"] else None,
    "accuracy": round(correct / len(questions), 4) if questions else None,
  }


async def main_async(args) -> None:
  repo_text, items = load_repo(args.repo_path, args.subdir)
  if not items:
    sys.exit(f"no .py files under {args.repo_path}/{args.subdir}")
  brief = build_brief(items)
  strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
  unknown = [s for s in strategies if s not in STRATEGIES]
  if unknown:
    sys.exit(f"unknown strategies: {unknown}")
  ns = [int(x) for x in args.n.split(",")]
  plan = plan_sweep(strategies, ns, args.repeats, repo_text, items, brief, args.seed)
  print(format_plan(plan, strategies, ns, args.repeats, args.model), flush=True)
  if args.max_calls is not None and plan["calls"] > args.max_calls:
    raise SweepAborted(f"the plan needs {plan['calls']} model calls, more than --max-calls {args.max_calls}. Nothing was run")
  # Shared by every run: the budget also stops runs whose children take extra turns.
  limiter = RateLimiter(args.rpm, args.tpm) if args.rpm or args.tpm else None
  args.guards = (CallBudget(args.max_calls), limiter) if args.max_calls is not None or limiter else None
  warning = cache_warning(args.model, shared_prefix_tokens(repo_text))
  if warning:
    print(warning, file=sys.stderr, flush=True)
  jobs = [(s, n, r) for s in strategies for n in ns for r in range(args.repeats)]
  # Shuffled so provider-side drift (load, rate limits) hits all strategies equally.
  random.Random(args.seed).shuffle(jobs)
  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  with out.open("a") as f:
    for i, (s, n, r) in enumerate(jobs):
      fatal = None
      try:
        row = await run_one(args, s, n, r, repo_text, items, brief)
      except Exception as e:
        row = {"strategy": s, "n": n, "repeat": r, "backend": args.backend, "error": f"{type(e).__name__}: {e}"}
        fatal = fatal_reason(e, args.model)
      f.write(json.dumps(row) + "\n")
      f.flush()
      if "error" in row:
        status = f"ERROR {row['error'][:200]}"
      else:
        c = row["shadow_cost_usd"]
        price = f"cost=${c:.5f}" if c is not None else f"cost=n/a ({row['cost_note']})"
        status = f"{price} cached={row['cached_frac']:.0%} acc={row['accuracy']}"
      print(f"[{i + 1}/{len(jobs)}] {s} n={n} r={r}: {status}", flush=True)
      if fatal:
        # Every later run would fail the same way; stop instead of burning quota.
        raise SweepAborted(f"{fatal}. Aborted after {i + 1}/{len(jobs)} runs; rows so far are in {out}.")


def parse_args(argv=None):
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--backend", choices=["mock", "gemini"], default="mock")
  p.add_argument("--model", default=None, help=f"default: mock, or {DEFAULT_MODEL} for --backend gemini")
  p.add_argument("--repo-path", default="../requests_repo")
  p.add_argument("--subdir", default="src/requests")
  p.add_argument("-n", default="1,4,8,16", help="comma-separated child counts")
  p.add_argument("--repeats", type=int, default=3)
  p.add_argument("--concurrency", type=int, default=8)
  p.add_argument("--out", default="results/bench.jsonl")
  p.add_argument("--strategies", default=",".join(STRATEGIES))
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--ttl", type=int, default=300, help="explicit cache TTL in seconds")
  p.add_argument("--thinking-level", default="LOW", choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"],
                 type=str.upper, help="gemini-3 models only (default LOW); older models use thinking_budget=0")
  p.add_argument("--latency-scale", type=float, default=1.0, help="mock backend only")
  p.add_argument("--max-calls", type=int, default=None,
                 help="abort before starting if the plan exceeds this many model calls; also a hard cap while running")
  p.add_argument("--rpm", type=int, default=None, help="client-side limit on model requests per minute")
  p.add_argument("--tpm", type=int, default=None, help="client-side limit on estimated input tokens per minute")
  p.add_argument("--trace", default=None, help="append per-call JSONL traces to this path")
  args = p.parse_args(argv)
  if args.model is None:
    args.model = DEFAULT_MODEL if args.backend == "gemini" else "mock"
  if args.backend == "gemini" and not os.environ.get("GEMINI_API_KEY"):
    p.error("--backend gemini needs GEMINI_API_KEY in the environment")
  return args


def main(argv=None) -> None:
  try:
    asyncio.run(main_async(parse_args(argv)))
  except SweepAborted as e:
    print(f"\nSWEEP ABORTED: {e}", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
  main()
