"""Build the static project page from the committed live results.

  python web/build.py [--data data/live] [--out _site]

Every number on the page is computed here from data/live/*.jsonl, so the page
cannot drift from the data. Shadow costs come from forkrt.pricing, the same
price table the benchmark uses.
"""
from __future__ import annotations

import argparse
import html
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forkrt.pricing import PRICES, cost  # noqa: E402
from forkrt.types import Usage  # noqa: E402

BASELINE = "naive_reread"
ORDER = ["naive_reread", "naive_brief", "fork_unprimed", "fork_primed", "fork_explicit"]
LABELS = {
  "naive_reread": "Naive: re-read",
  "naive_brief": "Naive: brief",
  "fork_unprimed": "Fork, unprimed",
  "fork_primed": "Fork, primed",
  "fork_explicit": "Fork, explicit",
}
REPO_URL = "https://github.com/AdiKalavala24/forkbench"


def load(path: Path) -> list[dict]:
  with open(path) as f:
    return [json.loads(line) for line in f if line.strip()]


def row_cost(r: dict) -> float:
  """Shadow cost for one run.

  Rows from runs on an unpriced model carry shadow_cost_usd = null. Those are
  recomputed from the logged tokens, which is exact only when no explicit cache
  was created (no storage was held). Anything else is refused, not estimated.
  """
  if r.get("shadow_cost_usd") is not None:
    return r["shadow_cost_usd"]
  if r.get("cache_create_tokens"):
    raise ValueError(f"cannot recompute cost for a run that created an explicit cache: {r['strategy']} n={r['n']}")
  usage = Usage(input_uncached=r["input_uncached"], input_cached=r["input_cached"], output=r["output"])
  return cost(r["model"], usage)


def summarize(rows: list[dict]) -> dict:
  ok = [r for r in rows if "error" not in r]
  groups: dict[tuple[int, str], list[dict]] = defaultdict(list)
  for r in ok:
    groups[(r["n"], r["strategy"])].append(r)
  out: dict[int, dict[str, dict]] = {}
  for n in sorted({n for n, _ in groups}):
    base = statistics.median(row_cost(r) for r in groups[(n, BASELINE)])
    out[n] = {}
    for s in ORDER:
      g = groups.get((n, s))
      if not g:
        continue
      c = statistics.median(row_cost(r) for r in g)
      cached = [r["cached_frac"] for r in g]
      out[n][s] = {
        "cost": c,
        "rel": c / base,
        "cached": statistics.median(cached),
        "cached_min": min(cached),
        "cached_max": max(cached),
        "accuracy": statistics.median(r["accuracy"] for r in g),
        "calls_per_child": statistics.median(r["calls"] / r["n"] for r in g),
        "runs": len(g),
      }
  return out


def pct(v: float) -> str:
  return f"{v:.0%}"


def pct_range(m: dict) -> str:
  lo, hi = pct(m["cached_min"]), pct(m["cached_max"])
  return pct(m["cached"]) if lo == hi else f"{pct(m['cached'])} ({lo}–{hi})"


# ---------------------------------------------------------------- chart

def bar_path(x0: float, y: float, w: float, h: float, r: float = 4.0) -> str:
  """Horizontal bar: square at the baseline, 4px rounded data end."""
  r = min(r, w, h / 2)
  return (f"M{x0:.1f},{y:.1f}H{x0 + w - r:.1f}Q{x0 + w:.1f},{y:.1f} {x0 + w:.1f},{y + r:.1f}"
          f"V{y + h - r:.1f}Q{x0 + w:.1f},{y + h:.1f} {x0 + w - r:.1f},{y + h:.1f}H{x0:.1f}Z")


def chart_panel(n: int, stats: dict[str, dict]) -> str:
  label_w, plot_w, right = 116, 184, 48
  row_h, bar_h, top, axis_h = 34, 20, 26, 26
  rows = list(stats.items())
  width = label_w + plot_w + right
  height = top + row_h * len(rows) + axis_h
  xmax = 1.25

  def x(v: float) -> float:
    return label_w + plot_w * v / xmax

  parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="Child input cost relative to naive re-read at N = {n}">']
  parts.append(f'<text class="panel-title" x="0" y="14">N = {n} children</text>')
  plot_bottom = top + row_h * len(rows)
  for t in (0, 0.5, 1.0):
    cls = "axis" if t == 0 else "grid"
    parts.append(f'<line class="{cls}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 4}" y2="{plot_bottom}"/>')
    parts.append(f'<text class="tick" x="{x(t):.1f}" y="{plot_bottom + 16}" text-anchor="middle">{t:g}×</text>')
  for i, (s, m) in enumerate(rows):
    y = top + i * row_h + (row_h - bar_h) / 2
    kind = "fork" if s.startswith("fork") else "naive"
    tip = json.dumps({
      "title": f"{LABELS[s]}, N = {n}",
      "rows": [
        [f"{m['rel']:.2f}×", "cost vs naive re-read"],
        [f"${m['cost']:.4f}", "shadow cost, median"],
        [pct_range(m), "input served from cache"],
        [pct(m["accuracy"]), "accuracy"],
        [str(m["runs"]), "runs"],
      ],
    })
    parts.append(f'<text class="row-label" x="{label_w - 10}" y="{y + bar_h / 2 + 4:.1f}" text-anchor="end">'
                 f'{html.escape(LABELS[s])}</text>')
    parts.append(f'<g class="bar {kind}" tabindex="0" data-tip="{html.escape(tip)}" '
                 f'aria-label="{html.escape(LABELS[s])}: {m["rel"]:.2f} times the cost of naive re-read">'
                 f'<rect class="hit" x="{label_w}" y="{top + i * row_h}" width="{plot_w + right}" height="{row_h}"/>'
                 f'<path d="{bar_path(label_w, y, x(m["rel"]) - label_w, bar_h)}"/></g>')
    parts.append(f'<text class="value" x="{x(m["rel"]) + 6:.1f}" y="{y + bar_h / 2 + 4:.1f}">{m["rel"]:.2f}×</text>')
  parts.append("</svg>")
  return "".join(parts)


def table(summary: dict[int, dict[str, dict]]) -> str:
  head = ("<thead><tr><th scope=\"col\">N</th><th scope=\"col\">Strategy</th><th scope=\"col\">Cached input</th>"
          "<th scope=\"col\">Accuracy</th><th scope=\"col\">Calls per child</th><th scope=\"col\">Shadow cost</th>"
          "<th scope=\"col\">vs re-read</th><th scope=\"col\">Runs</th></tr></thead>")
  body = []
  for n, stats in summary.items():
    for s, m in stats.items():
      body.append(
        f"<tr><td>{n}</td><td><code>{s}</code></td><td>{pct_range(m)}</td><td>{pct(m['accuracy'])}</td>"
        f"<td>{m['calls_per_child']:.2g}</td><td>${m['cost']:.4f}</td><td>{m['rel']:.2f}×</td><td>{m['runs']}</td></tr>")
  return f"<table>{head}<tbody>{''.join(body)}</tbody></table>"


# ---------------------------------------------------------------- diagram

def diagram(n: int, cached_ratio: float, measured_rel: float) -> str:
  """Naive vs forked children, bar length = billed input, to scale.

  A full-price read of the shared part is the full bar; a cached read is that
  bar times the provider's cached/input price ratio. The question or task is
  well under 1% of the repo, so it is drawn as a minimum-width sliver.
  """
  label_x, full_w, sliver, gap = 58, 258, 4, 2
  row0, pitch, h = 32, 32, 20
  height = row0 + pitch * (n - 1) + h + 4

  def bar(cls: str, x: float, w: float, y: float, r: float = 4) -> str:
    return f'<rect class="{cls}" x="{x:.1f}" y="{y}" width="{w:.1f}" height="{h}" rx="{min(r, w / 2):.1f}"/>'

  def panel(title: str, rows: list[str], aria: str, caption: str) -> str:
    return (f'<figure><svg viewBox="0 0 330 {height}" role="img" aria-label="{html.escape(aria)}">'
            f'<text class="d-title" x="0" y="16">{title}</text>{"".join(rows)}</svg>'
            f'<figcaption>{caption}</figcaption></figure>')

  naive_rows, fork_rows = [], []
  for i in range(n):
    y = row0 + i * pitch
    label = f'<text class="d-label" x="0" y="{y + 14}">child {i + 1}</text>'
    naive_rows.append(label + bar("full", label_x, sliver, y, 1.5) + bar("full", label_x + sliver + gap, full_w, y))
    w = full_w if i == 0 else full_w * cached_ratio
    fork_rows.append(label + bar("full" if i == 0 else "cached", label_x, w, y) + bar("full", label_x + w + gap, sliver, y, 1.5))

  fork_total = 1 + (n - 1) * cached_ratio
  theory = fork_total / n
  naive = panel(
    "Naive sub-agents", naive_rows,
    f"Naive sub-agents: each of {n} children is billed for its question and the full repository at full price.",
    f"Each prompt starts with a different question, so no two share a prefix. "
    f"<strong>Billed: {n} full reads of the repository.</strong>")
  fork = panel(
    "Forked sub-agents", fork_rows,
    f"Forked sub-agents: child 1 is billed for the full shared conversation; children 2 to {n} are billed "
    f"{cached_ratio:.0%} of that, because it comes from cache.",
    f"Child 1 runs first and pays for the shared conversation once. Its siblings send the same bytes, "
    f"and the provider serves them from cache. <strong>Billed: {fork_total:.1f} full reads, "
    f"{theory:.2f}× naive in theory.</strong> The sweep measured {measured_rel:.2f}× at N = {n}.")
  return naive + fork


# ---------------------------------------------------------------- page

def build(data_dir: Path, out_dir: Path) -> dict:
  manifest = json.loads((data_dir / "manifest.json").read_text())
  sweep = load(data_dir / manifest["sweep"])
  pilot = load(data_dir / manifest["pilot"])
  summary = summarize(sweep)
  model = manifest["model"]
  p = PRICES[model]

  explicit = [r for r in pilot if r["strategy"] == "fork_explicit"]
  explicit_error = explicit[0].get("explicit_error") if explicit else None
  limit_name = "TotalCachedContentStorageTokensPerModelFreeTier"
  if not explicit_error or limit_name not in explicit_error:
    raise ValueError("pilot data no longer shows the free-tier explicit-cache refusal; update the page text")

  big_n = max(summary)
  small_n = min(summary)
  b, s_ = summary[big_n], summary[small_n]
  forks_big = [b[k] for k in ("fork_primed", "fork_unprimed")]
  values = {
    "model": model,
    "date": manifest["date"],
    "tier": manifest["tier"],
    "workload": manifest["workload"],
    "repo_url": REPO_URL,
    "data_url": f"{REPO_URL}/tree/main/data/live",
    "big_n": big_n,
    "small_n": small_n,
    "hero": f"{b['fork_primed']['rel']:.2f}×",
    "fork_big_lo": f"{min(f['rel'] for f in forks_big):.2f}",
    "fork_big_hi": f"{max(f['rel'] for f in forks_big):.2f}",
    "fork_big_acc": pct(min(f["accuracy"] for f in forks_big)),
    "fork_big_cached": pct(b["fork_primed"]["cached"]),
    "small_primed_rel": f"{s_['fork_primed']['rel']:.2f}",
    "small_unprimed_rel": f"{s_['fork_unprimed']['rel']:.2f}",
    "small_primed_min": pct(s_["fork_primed"]["cached_min"]),
    "small_unprimed_max": pct(s_["fork_unprimed"]["cached_max"]),
    "brief_rel": f"{max(summary[n]['naive_brief']['rel'] for n in summary):.2f}",
    "brief_acc_lo": pct(min(summary[n]["naive_brief"]["accuracy"] for n in summary)),
    "brief_acc_hi": pct(max(summary[n]["naive_brief"]["accuracy"] for n in summary)),
    "brief_calls": f"{statistics.median(summary[n]['naive_brief']['calls_per_child'] for n in summary):.2g}",
    "repeats": max(m["runs"] for st in summary.values() for m in st.values()),
    "price_in": f"{p['inp']:.2f}",
    "price_cached": f"{p['cached']:.2f}",
    "price_out": f"{p['out']:.2f}",
    "charts": "".join(chart_panel(n, st) for n, st in summary.items()),
    "diagram": diagram(small_n, p["cached"] / p["inp"], s_["fork_primed"]["rel"]),
    "cached_share": f"{p['cached'] / p['inp']:.0%}",
    "repo_k": f"{statistics.median(r['input_uncached'] / r['n'] for r in sweep if r['strategy'] == BASELINE) / 1000:.0f}k",
    "table": table(summary),
  }
  page = Template((Path(__file__).parent / "template.html").read_text()).substitute(values)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "index.html").write_text(page)
  (out_dir / ".nojekyll").write_text("")
  return summary


def main(argv=None) -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--data", type=Path, default=ROOT / "data" / "live")
  ap.add_argument("--out", type=Path, default=ROOT / "_site")
  args = ap.parse_args(argv)
  build(args.data, args.out)
  print(f"wrote {args.out / 'index.html'}")


if __name__ == "__main__":
  main()
