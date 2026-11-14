from bench.repo import build_brief, make_questions, norm

ITEMS = [
  ("pkg/a.py", "def alpha(x, y=3, *args, z='hi', **kw):\n  pass\n\ndef dup():\n  pass\n\nclass C:\n  def beta(self):\n    pass\n"),
  ("pkg/b.py", "def dup():\n  pass\n\ndef beta(a):\n  pass\n\ndef gamma(a, b=None, *, c):\n  pass\n\nZ = 1\n"),
]


def test_questions_use_unique_module_level_functions():
  qs = make_questions(ITEMS, 10, seed=0)
  # dup is defined twice and beta is also a method name, so only alpha and gamma qualify.
  assert sorted(q["func"] for q in qs) == ["alpha", "gamma"]
  assert all(q["text"].startswith(q["id"]) for q in qs)
  by = {q["func"]: q for q in qs}
  assert by["alpha"]["kind"] == "file_of" or by["gamma"]["kind"] == "file_of"


def test_nparams_and_default_answers():
  qs = make_questions(ITEMS * 1, 30, seed=3)
  for q in qs:
    if q["kind"] == "nparams":
      assert q["answer"] == {"alpha": "3", "gamma": "3"}[q["func"]]
    if q["kind"] == "default":
      assert (q["func"], q["answer"]) == ("alpha", "3")


def test_default_pool_exhaustion_falls_back_to_file_of():
  items = [("m.py", "".join(f"def f{i}(a, b):\n  pass\n" for i in range(9)))]
  qs = make_questions(items, 9, seed=1)
  assert len(qs) == 9
  assert not any(q["kind"] == "default" for q in qs)
  assert sum(q["kind"] == "file_of" for q in qs) == 6


def test_norm_and_brief():
  assert norm(" `'UTF-8'`. ") == "utf-8"
  brief = build_brief(ITEMS)
  assert "pkg/a.py: alpha, dup, C" in brief and "pkg/b.py: dup, beta, gamma, Z" in brief
  assert "def " not in brief


def test_naive_spawners_share_no_prefix():
  from bench.spawners import BriefSpawner, RereadSpawner
  from forkrt.runtime import Node
  from forkrt.types import render

  parent = Node(id="root", depth=0, history=[])
  for spawner in (RereadSpawner("REPO"), BriefSpawner("BRIEF")):
    specs = spawner.children(parent, ["[q00] one", "[q01] two"])
    assert [s.shared_msgs for s in specs] == [[], []]
    firsts = [render(s.history[0].parts[0]) for s in specs]
    assert firsts[0] != firsts[1] and "[q00]" in firsts[0]
  reread = RereadSpawner("REPO").children(parent, ["[q00] one"])[0]
  assert reread.history[-1].parts[0].result == {"repo": "REPO"}


def _fake_repo(tmp_path):
  pkg = tmp_path / "src" / "pkg"
  pkg.mkdir(parents=True)
  for i in range(4):
    body = "".join(f"def fn_{i}_{j}(a, b=7, *, c='x'):\n  return a\n\n" for j in range(6))
    (pkg / f"mod{i}.py").write_text(body + "# padding\n" * 400)
  return tmp_path


def test_runner_writes_rows_and_catches_errors(tmp_path, monkeypatch):
  import json
  from bench import run

  repo = _fake_repo(tmp_path)
  out = tmp_path / "rows.jsonl"
  real = run.run_one

  async def flaky(args, strategy, *rest):
    if strategy == "naive_brief":
      raise RuntimeError("boom")
    return await real(args, strategy, *rest)

  monkeypatch.setattr(run, "run_one", flaky)
  run.main(["--repo-path", str(repo), "--subdir", "src/pkg", "-n", "1,3", "--repeats", "1",
            "--out", str(out), "--latency-scale", "0"])
  rows = [json.loads(l) for l in out.read_text().splitlines()]
  assert len(rows) == 10
  errors = [r for r in rows if "error" in r]
  assert len(errors) == 2 and all(r["strategy"] == "naive_brief" and "boom" in r["error"] for r in errors)
  ok = {(r["strategy"], r["n"]): r for r in rows if "error" not in r}
  assert all(r["accuracy"] == 1.0 for r in ok.values())
  assert ok[("fork_explicit", 3)]["explicit_fallbacks"] == 0 and ok[("fork_explicit", 3)]["cache_create_tokens"] > 0
  assert ok[("fork_primed", 3)]["input_cached"] > 0 and ok[("fork_unprimed", 3)]["input_cached"] == 0
  assert ok[("naive_reread", 3)]["input_cached"] == 0


def test_report_medians_relative_cost_and_fallback_note():
  from bench.report import summarize

  base = {"backend": "mock", "model": "mock", "n": 4, "cached_frac": 0.0, "accuracy": 1.0, "wall_s": 1.0,
          "p50_call_latency_s": 0.5, "retries": 0, "backoff_s": 0, "explicit_fallbacks": 0, "explicit_error": None}
  rows = [
    {**base, "strategy": "naive_reread", "repeat": 0, "shadow_cost_usd": 1.0},
    {**base, "strategy": "naive_reread", "repeat": 1, "shadow_cost_usd": 3.0},
    {**base, "strategy": "naive_reread", "repeat": 2, "shadow_cost_usd": 2.0},
    {**base, "strategy": "fork_explicit", "repeat": 0, "shadow_cost_usd": 0.5, "explicit_fallbacks": 1, "explicit_error": "too small"},
    {"strategy": "fork_primed", "n": 4, "repeat": 0, "backend": "mock", "error": "RuntimeError: x"},
  ]
  text = summarize(rows)
  assert "SIMULATED" in text and "N = 4" in text
  assert "naive_reread: cost $2.00000 (1.00x naive_reread)" in text
  assert "fork_explicit: cost $0.50000 (0.25x naive_reread)" in text
  assert "fell back to implicit in 1/1 runs: too small" in text
  assert "1x RuntimeError: x" in text and "in: fork_primed n=4" in text
  assert "|" not in text


def test_report_handles_none_metrics_and_groups_errors(tmp_path):
  import json

  import pytest

  from bench.report import main, summarize

  ok = {"strategy": "fork_primed", "n": 4, "repeat": 0, "backend": "mock", "model": "mock", "shadow_cost_usd": None,
        "cached_frac": 0.0, "accuracy": 0.0, "wall_s": 0.3, "p50_call_latency_s": None}
  err = lambda s, msg: {"strategy": s, "n": 4, "repeat": 0, "backend": "gemini", "error": msg}
  text = summarize([ok, err("naive_reread", "ClientError: 404"), err("fork_primed", "ClientError: 404"), err("fork_primed", "boom")])
  assert "p50 call n/a," in text and "cost n/a (" in text
  assert "Failed runs: 3" in text and "2x ClientError: 404" in text and "1x boom" in text
  assert text.index("2x ClientError: 404") < text.index("1x boom")

  only_errors = tmp_path / "e.jsonl"
  only_errors.write_text("\n".join(json.dumps(r) for r in [err("a", "401"), err("b", "401")]) + "\n")
  with pytest.raises(SystemExit) as exc:
    main([str(only_errors)])
  assert exc.value.code == 1
  text = summarize([err("a", "401"), err("b", "401")])
  assert "none succeeded" in text and "2x 401" in text and "N = " not in text


class FakeAPIError(Exception):
  def __init__(self, code, message):
    super().__init__(f"{code} {message}")
    self.code = code


def _sweep_with_error(tmp_path, monkeypatch, exc):
  import json
  from bench import run

  repo = _fake_repo(tmp_path)
  out = tmp_path / "rows.jsonl"

  async def failing(*a, **kw):
    raise exc

  monkeypatch.setattr(run, "run_one", failing)
  code = None
  try:
    run.main(["--repo-path", str(repo), "--subdir", "src/pkg", "-n", "1,2", "--repeats", "1",
              "--out", str(out), "--latency-scale", "0"])
  except SystemExit as e:
    code = e.code
  return code, [json.loads(l) for l in out.read_text().splitlines()]


def test_failed_runs_print_error_not_zero_cost(tmp_path, monkeypatch, capsys):
  code, rows = _sweep_with_error(tmp_path, monkeypatch, RuntimeError("x" * 500))
  printed = capsys.readouterr().out
  assert code is None and len(rows) == 10
  assert "cost=" not in printed and printed.count("ERROR RuntimeError: x") == 10
  assert all(len(line.split("ERROR ", 1)[1]) == 200 for line in printed.splitlines() if line.startswith("["))


def test_sweep_aborts_on_fatal_errors(tmp_path, monkeypatch, capsys):
  import pytest

  cases = [
    (FakeAPIError(400, "API key not valid. Please pass a valid API key. API_KEY_INVALID"), "API key was rejected"),
    (FakeAPIError(401, "UNAUTHENTICATED"), "authentication failed"),
    (FakeAPIError(403, "PERMISSION_DENIED"), "permission denied"),
    (FakeAPIError(404, "models/gemini-9 is not found"), "'mock' is misspelled, retired"),
    (FakeAPIError(429, "Quota exceeded for quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"), "daily quota"),
    (FakeAPIError(429, "limit reached: requests per day"), "daily quota"),
  ]
  for i, (exc, cause) in enumerate(cases):
    code, rows = _sweep_with_error(tmp_path / str(i), monkeypatch, exc)
    err = capsys.readouterr().err
    assert code == 2 and len(rows) == 1 and "error" in rows[0], exc
    assert "SWEEP ABORTED" in err and cause in err and "Aborted after 1/10 runs" in err


def test_sweep_continues_on_transient_errors(tmp_path, monkeypatch):
  for i, exc in enumerate([FakeAPIError(429, "GenerateRequestsPerMinutePerProject"), FakeAPIError(400, "bad request"),
                           FakeAPIError(503, "overloaded")]):
    code, rows = _sweep_with_error(tmp_path / str(i), monkeypatch, exc)
    assert code is None and len(rows) == 10


def test_backend_that_always_raises_produces_error_rows(tmp_path, monkeypatch):
  import json
  from bench import run
  from forkrt.backends.mock import MockBackend

  class Dead(MockBackend):
    async def generate(self, req):
      raise ConnectionError("backend unreachable")

  monkeypatch.setattr(run, "make_backend", lambda args, qs: Dead(latency_scale=0))
  out = tmp_path / "rows.jsonl"
  run.main(["--repo-path", str(_fake_repo(tmp_path)), "--subdir", "src/pkg", "-n", "1,3", "--repeats", "1",
            "--out", str(out), "--latency-scale", "0"])
  rows = [json.loads(l) for l in out.read_text().splitlines()]
  assert len(rows) == 10
  assert all(r.get("error") == "ConnectionError: backend unreachable" for r in rows)
  assert not any("accuracy" in r for r in rows)


def test_run_with_no_calls_is_marked_failed(tmp_path, monkeypatch):
  import json
  from bench import run
  from forkrt.runtime import Runtime

  async def no_calls(self, node, args):
    return {"answers": [""] * len(args["directives"])}

  monkeypatch.setattr(Runtime, "dispatch_fork", no_calls)
  out = tmp_path / "rows.jsonl"
  run.main(["--repo-path", str(_fake_repo(tmp_path)), "--subdir", "src/pkg", "-n", "2", "--repeats", "1",
            "--strategies", "fork_primed", "--out", str(out), "--latency-scale", "0"])
  rows = [json.loads(l) for l in out.read_text().splitlines()]
  assert rows == [{"strategy": "fork_primed", "n": 2, "repeat": 0, "backend": "mock",
                   "error": "RunFailed: zero model calls were made"}]


def test_check_run_rejects_silent_children():
  import pytest
  from bench.run import RunFailed, check_run
  from forkrt.runtime import CallRecord, Runtime
  from forkrt.backends.mock import MockBackend
  from forkrt.types import Usage

  rt = Runtime(MockBackend(), "sys")
  rt.records.append(CallRecord("root.0", 1, "root.0", 3, Usage(), 0, 0, 0, None, 0, 0))
  assert check_run({"answers": ["a"]}, rt, 1) == ["a"]
  with pytest.raises(RunFailed, match="root.1"):
    check_run({"answers": ["a", ""]}, rt, 2)
  with pytest.raises(RunFailed, match="expected 3"):
    check_run({"answers": ["a"]}, rt, 3)
  with pytest.raises(RunFailed, match="rejected"):
    check_run({"error": "fork depth cap"}, rt, 1)


def test_thinking_level_flag_reaches_gemini_backend(monkeypatch):
  from bench import run

  monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-key")
  args = run.parse_args(["--backend", "gemini", "--model", "gemini-3.8-flash", "--thinking-level", "medium"])
  assert args.thinking_level == "MEDIUM"
  be = run.make_backend(args, [])
  assert be.thinking_level == "MEDIUM" and be.thinking_budget is None and be._client is None
  assert run.parse_args([]).thinking_level == "LOW"


def test_pricing_for_default_model_and_unknown_models():
  import pytest
  from forkrt.pricing import DEFAULT_MODEL, PRICES, NoPriceTable, cost
  from forkrt.types import Usage

  assert DEFAULT_MODEL == "gemini-3.8-flash"
  assert PRICES[DEFAULT_MODEL] == {"inp": 0.75, "cached": 0.075, "write": 0.75, "out": 3.75, "storage": 0.50}
  m = 1_000_000
  assert cost(DEFAULT_MODEL, Usage(m, m, 0, m)) == pytest.approx(0.75 + 0.075 + 3.75)
  assert cost(DEFAULT_MODEL, Usage(), storage_token_seconds=3600 * m) == pytest.approx(0.50)
  with pytest.raises(NoPriceTable, match="no price table for gemini-9-ultra"):
    cost("gemini-9-ultra", Usage(1, 0, 0, 0))


def test_default_model_flags(monkeypatch):
  from bench import run
  from forkrt.backends.gemini import GeminiBackend

  monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-key")
  assert run.parse_args(["--backend", "gemini"]).model == "gemini-3.8-flash"
  assert run.parse_args([]).model == "mock"
  assert GeminiBackend(client=object()).model == "gemini-3.8-flash"


def test_unpriced_model_reports_no_price_table(tmp_path, capsys):
  import json
  from bench import report, run

  out = tmp_path / "rows.jsonl"
  run.main(["--repo-path", str(_fake_repo(tmp_path)), "--subdir", "src/pkg", "-n", "2", "--repeats", "1",
            "--strategies", "naive_reread,fork_primed", "--model", "unpriced-model", "--out", str(out),
            "--latency-scale", "0"])
  assert "cost=n/a (no price table for unpriced-model)" in capsys.readouterr().out
  rows = [json.loads(l) for l in out.read_text().splitlines()]
  assert all(r["shadow_cost_usd"] is None and r["cost_note"] == "no price table for unpriced-model" for r in rows)
  text = report.summarize(rows)
  assert text.count("cost: no price table for unpriced-model") == 2 and "$" not in text.split("N = 2")[1]


def test_min_cache_table_and_prefix_warning(tmp_path, capsys):
  from bench import run
  from bench.repo import load_repo
  from forkrt.pricing import min_cache_tokens

  assert [min_cache_tokens(m) for m in ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.5-pro", "nope"]] == [4096, 1024, 4096, None]
  assert run.cache_warning("gemini-3.8-flash", 5000) is None
  assert "below the 4096-token" in run.cache_warning("gemini-3.8-flash", 3000)
  assert "no implicit-cache minimum known for nope" in run.cache_warning("nope", 3000)

  big = _fake_repo(tmp_path / "big")
  tiny = tmp_path / "tiny"
  (tiny / "src" / "pkg").mkdir(parents=True)
  (tiny / "src" / "pkg" / "m.py").write_text("".join(f"def f{i}(a, b=1):\n  pass\n" for i in range(6)))
  big_tokens = run.shared_prefix_tokens(load_repo(str(big), "src/pkg")[0])
  tiny_tokens = run.shared_prefix_tokens(load_repo(str(tiny), "src/pkg")[0])
  assert tiny_tokens < 1024 < big_tokens

  def sweep(repo, model):
    run.main(["--repo-path", str(repo), "--subdir", "src/pkg", "-n", "1", "--repeats", "1", "--strategies",
              "fork_primed", "--out", str(tmp_path / "rows.jsonl"), "--latency-scale", "0", "--model", model])
    return capsys.readouterr().err

  err = sweep(tiny, "gemini-2.5-flash")
  assert f"~{tiny_tokens} tokens" in err and "below the 1024-token implicit-cache minimum for gemini-2.5-flash" in err
  assert "WARNING" not in sweep(big, "gemini-2.5-flash")
  assert "no implicit-cache minimum known for unknown-model" in sweep(big, "unknown-model")


# ---- budget guards and throttles ----

def test_rate_limiter_paces_requests_and_tokens():
  import asyncio
  from forkrt.backends.limits import RateLimiter

  def run(limiter, sizes):
    async def main():
      return [await limiter.acquire(s) for s in sizes]
    return asyncio.run(main())

  def fake():
    now = [0.0]

    async def sleep(d):
      now[0] += d
    return now, (lambda: now[0]), sleep

  now, clock, sleep = fake()
  assert run(RateLimiter(rpm=2, clock=clock, sleep=sleep), [1, 1, 1]) == [0, 0, 60]
  now, clock, sleep = fake()
  waits = run(RateLimiter(tpm=100, clock=clock, sleep=sleep), [60, 30, 60, 500])
  assert waits == [0, 0, 60, 60]  # 500 > tpm passes once the window is empty


def test_call_budget_is_a_hard_cap():
  import asyncio

  import pytest
  from forkrt.backends.limits import CallBudget, LimitedBackend
  from forkrt.backends.mock import MockBackend
  from forkrt.errors import BudgetExceeded, fatal_reason
  from forkrt.types import Request, user_text

  be = LimitedBackend(MockBackend(latency_scale=0, model="m"), CallBudget(2))
  assert be.model == "m"

  async def main():
    for _ in range(3):
      await be.generate(Request("s", [user_text("hi")], []))

  with pytest.raises(BudgetExceeded, match="--max-calls 2 reached after 2") as exc:
    asyncio.run(main())
  assert "call budget exhausted" in fatal_reason(exc.value)


def _sweep_args(tmp_path, *extra):
  return ["--repo-path", str(_fake_repo(tmp_path)), "--subdir", "src/pkg", "-n", "1,2", "--repeats", "2",
          "--out", str(tmp_path / "rows.jsonl"), "--latency-scale", "0", *extra]


def test_plan_is_printed_and_max_calls_aborts_before_starting(tmp_path, capsys):
  import pytest
  from bench import run

  with pytest.raises(SystemExit) as exc:
    run.main(_sweep_args(tmp_path, "--max-calls", "29"))
  out, err = capsys.readouterr()
  assert exc.value.code == 2
  assert "PLAN: 20 runs on mock = 5 strategies x n in [1, 2] x 2 repeats" in out
  assert "model calls: 30 (one per child; up to 120" in out and "estimated input tokens:" in out
  assert "needs 30 model calls, more than --max-calls 29. Nothing was run" in err
  assert not (tmp_path / "rows.jsonl").exists() or (tmp_path / "rows.jsonl").read_text() == ""

  run.main(_sweep_args(tmp_path / "ok", "--max-calls", "30", "--rpm", "10000", "--tpm", "100000000"))
  rows = (tmp_path / "ok" / "rows.jsonl").read_text().splitlines()
  assert len(rows) == 20 and all('"error"' not in r and '"throttle_wait_s"' in r for r in rows)


def test_plan_token_estimate_scales_with_strategy(tmp_path):
  from bench import run
  from bench.repo import build_brief, load_repo

  text, items = load_repo(str(_fake_repo(tmp_path)), "src/pkg")
  brief = build_brief(items)
  plan = lambda s, n: run.plan_sweep([s], [n], 1, text, items, brief, 0)
  prefix = run.shared_prefix_tokens(text)
  assert plan("naive_reread", 2)["input_tokens"] > 2 * prefix
  assert plan("fork_explicit", 2)["input_tokens"] > plan("fork_primed", 2)["input_tokens"] >= 2 * prefix
  assert plan("naive_brief", 2)["input_tokens"] < prefix
  assert plan("fork_primed", 2)["calls"] == 2 and plan("fork_primed", 2)["max_calls"] == 8


def test_runtime_budget_stops_sweep_when_plan_underestimates(tmp_path, monkeypatch, capsys):
  import json

  from bench import run

  monkeypatch.setattr(run, "plan_sweep", lambda *a: {"runs": 1, "calls": 0, "max_calls": 0, "input_tokens": 0})
  code = None
  try:
    run.main(_sweep_args(tmp_path, "--max-calls", "1", "--strategies", "fork_primed", "-n", "2", "--repeats", "1"))
  except SystemExit as e:
    code = e.code
  assert code == 2 and "call budget exhausted" in capsys.readouterr().err
  rows = [json.loads(l) for l in (tmp_path / "rows.jsonl").read_text().splitlines()]
  assert len(rows) == 1 and "BudgetExceeded" in rows[0]["error"]
