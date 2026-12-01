import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("web_build", ROOT / "web" / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def _row(**kw):
  r = {"strategy": "naive_reread", "n": 4, "model": "gemini-3.5-flash-lite", "input_uncached": 1000,
       "input_cached": 0, "output": 10, "cache_create_tokens": 0, "shadow_cost_usd": None,
       "cached_frac": 0.0, "accuracy": 1.0, "calls": 4}
  r.update(kw)
  return r


def test_builds_from_committed_data(tmp_path):
  summary = build.build(ROOT / "data" / "live", tmp_path)
  page = (tmp_path / "index.html").read_text()
  assert not re.search(r"\$\{?[A-Za-z_]", page)  # no unsubstituted template variables
  for n, stats in summary.items():
    assert stats["naive_reread"]["rel"] == pytest.approx(1.0)
    for s in stats:
      assert f"{stats[s]['rel']:.2f}×" in page
  assert (tmp_path / ".nojekyll").exists()


def test_recomputed_cost_uses_price_table():
  from forkrt.pricing import PRICES
  p = PRICES["gemini-3.5-flash-lite"]
  r = _row(input_uncached=1_000_000, input_cached=1_000_000, output=1_000_000)
  assert build.row_cost(r) == pytest.approx(p["inp"] + p["cached"] + p["out"])


def test_logged_cost_wins_over_recompute():
  assert build.row_cost(_row(shadow_cost_usd=0.123)) == 0.123


def test_refuses_to_recompute_when_an_explicit_cache_was_held():
  with pytest.raises(ValueError, match="explicit cache"):
    build.row_cost(_row(cache_create_tokens=5000))


def test_error_rows_are_left_out_of_the_summary():
  rows = [_row(), _row(strategy="fork_primed", input_uncached=300, input_cached=700),
          _row(strategy="fork_primed", error="boom")]
  summary = build.summarize(rows)
  assert summary[4]["fork_primed"]["runs"] == 1
