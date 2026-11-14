"""Plain-text summary of benchmark rows: medians over repeats, per N, per strategy.

  python -m bench.report results/bench.jsonl [--out report.txt]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict

from bench.run import STRATEGIES
from forkrt.pricing import has_price

BASELINE = "naive_reread"


def _median(rows: list[dict], key: str) -> float | None:
  vals = [r[key] for r in rows if r.get(key) is not None]
  return statistics.median(vals) if vals else None


def _fmt(v: float | None, spec: str, pre: str = "", post: str = "") -> str:
  return "n/a" if v is None else f"{pre}{format(v, spec)}{post}"


def _errors(failed: list[dict]) -> list[str]:
  """Error rows grouped by message, most frequent first."""
  counts = Counter(r.get("error") for r in failed)
  where: dict[str, set[str]] = defaultdict(set)
  for r in failed:
    where[r.get("error")].add(f"{r.get('strategy')} n={r.get('n')}")
  lines = [f"Failed runs: {len(failed)}"]
  for msg, k in counts.most_common():
    lines.append(f"  {k}x {msg}")
    lines.append(f"     in: {', '.join(sorted(where[msg]))}")
  return lines


def summarize(rows: list[dict]) -> str:
  ok = [r for r in rows if "error" not in r]
  failed = [r for r in rows if "error" in r]
  if not ok:
    return "\n".join([f"forkbench report: {len(rows)} runs, none succeeded"] + _errors(failed)) + "\n"
  backends = sorted({f"{r.get('backend')}/{r.get('model')}" for r in ok})
  lines = [f"forkbench report: {len(rows)} runs ({len(failed)} failed), backend {', '.join(backends) or 'n/a'}"]
  if any(r.get("backend") == "mock" for r in rows):
    lines.append("SIMULATED: these numbers come from the offline mock backend. They show the shape of the result,")
    lines.append("not real provider costs, latencies or accuracy.")
  lines.append("Costs are shadow costs at list prices (see forkrt/pricing.py); medians over repeats.")

  groups: dict[tuple[int, str], list[dict]] = defaultdict(list)
  for r in ok:
    groups[(r["n"], r["strategy"])].append(r)
  order = {s: i for i, s in enumerate(STRATEGIES)}
  for n in sorted({k[0] for k in groups}):
    strategies = sorted({s for k, s in groups if k == n}, key=lambda s: order.get(s, 99))
    base = _median(groups.get((n, BASELINE), []), "shadow_cost_usd")
    lines.append("")
    lines.append(f"N = {n}")
    for s in strategies:
      g = groups[(n, s)]
      c = _median(g, "shadow_cost_usd")
      unpriced = sorted({r.get("model") for r in g if not has_price(r.get("model") or "")})
      if unpriced:
        price = f"cost: no price table for {', '.join(map(str, unpriced))}"
      else:
        rel = f"{c / base:.2f}x {BASELINE}" if base and c is not None else f"no {BASELINE} baseline"
        price = f"cost {_fmt(c, '.5f', pre='$')} ({rel})"
      lines.append(
        f"  {s}: {price}, cached {_fmt(_median(g, 'cached_frac'), '.0%')}, "
        f"accuracy {_fmt(_median(g, 'accuracy'), '.0%')}, wall {_fmt(_median(g, 'wall_s'), '.2f', post='s')}, "
        f"p50 call {_fmt(_median(g, 'p50_call_latency_s'), '.2f', post='s')}, runs {len(g)}"
      )
      retries = sum(r.get("retries", 0) for r in g)
      if retries:
        lines.append(f"    note: {retries} retries, {sum(r.get('backoff_s', 0) for r in g):.1f}s total backoff")
      fell = [r for r in g if r.get("explicit_fallbacks")]
      if fell:
        lines.append(f"    note: explicit caching fell back to implicit in {len(fell)}/{len(g)} runs: {fell[0].get('explicit_error')}")

  if failed:
    lines.append("")
    lines += _errors(failed)
  return "\n".join(lines) + "\n"


def main(argv=None) -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("path")
  p.add_argument("--out", default=None)
  args = p.parse_args(argv)
  with open(args.path) as f:
    rows = [json.loads(line) for line in f if line.strip()]
  text = summarize(rows)
  if args.out:
    with open(args.out, "w") as f:
      f.write(text)
  print(text, end="")
  if not any("error" not in r for r in rows):
    sys.exit(1)


if __name__ == "__main__":
  main()
