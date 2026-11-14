"""Plain-text summary of benchmark rows: medians over repeats, per N, per strategy.

  python -m bench.report results/bench.jsonl [--out report.txt]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

from bench.run import STRATEGIES

BASELINE = "naive_reread"


def _median(rows: list[dict], key: str) -> float | None:
  vals = [r[key] for r in rows if r.get(key) is not None]
  return statistics.median(vals) if vals else None


def summarize(rows: list[dict]) -> str:
  ok = [r for r in rows if "error" not in r]
  failed = [r for r in rows if "error" in r]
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
      rel = f"{c / base:.2f}x {BASELINE}" if base else f"no {BASELINE} baseline"
      cached = _median(g, "cached_frac")
      acc = _median(g, "accuracy")
      wall = _median(g, "wall_s")
      p50 = _median(g, "p50_call_latency_s")
      lines.append(
        f"  {s}: cost ${c:.5f} ({rel}), cached {cached:.0%}, accuracy {acc:.0%}, "
        f"wall {wall:.2f}s, p50 call {p50:.2f}s, runs {len(g)}"
      )
      retries = sum(r.get("retries", 0) for r in g)
      if retries:
        lines.append(f"    note: {retries} retries, {sum(r.get('backoff_s', 0) for r in g):.1f}s total backoff")
      fell = [r for r in g if r.get("explicit_fallbacks")]
      if fell:
        lines.append(f"    note: explicit caching fell back to implicit in {len(fell)}/{len(g)} runs: {fell[0].get('explicit_error')}")

  if failed:
    lines.append("")
    lines.append("Failed runs:")
    for r in failed:
      lines.append(f"  {r.get('strategy')} n={r.get('n')} repeat={r.get('repeat')}: {r['error']}")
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


if __name__ == "__main__":
  main()
