# forkbench

A small Python runtime where an agent can **fork itself**: N children branch off the parent's conversation and share one leading prefix, so the provider's prompt cache serves that prefix instead of every child re-processing it. Includes a benchmark that compares forking with naive sub-agent spawning.

The Gemini backend is first. An Anthropic backend is planned (see Next steps).

**Project page:** <https://adikalavala24.github.io/forkbench/>. It is built by `web/build.py` from the result files in `data/live/` and deployed by `.github/workflows/pages.yml`, so every number on it traces to committed data.

> **Status:** one small live sweep has run on the Gemini free tier (`gemini-3.5-flash-lite`, N = 4 and 8, 3 repeats). See [First live results](#first-live-results). Everything else has been checked only on the offline mock backend. `docs/mock_report.txt` is **simulated**: it shows the shape of the result, not real costs, latencies or accuracy.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q

# Workload: the psf/requests source, cloned next to this repo (not committed)
git clone --depth 1 https://github.com/psf/requests ../requests_repo

# Offline sweep on the mock backend (simulated numbers)
python -m bench.run --backend mock --repo-path ../requests_repo --out results/mock.jsonl
python -m bench.report results/mock.jsonl

# Live sweep on Gemini (needs a key; start small, it costs money on the paid tier)
export GEMINI_API_KEY=...
python -m bench.run --backend gemini --model gemini-3.8-flash -n 4 --repeats 1 \
  --concurrency 4 --max-calls 40 --rpm 10 --out results/gemini.jsonl --trace results/gemini_trace.jsonl
python -m bench.report results/gemini.jsonl
```

`bench.run` flags: `--backend mock|gemini`, `--model`, `--repo-path`, `--subdir` (default `src/requests`), `-n` (default `1,4,8,16`), `--repeats` (3), `--concurrency` (8), `--out`, `--strategies` (comma-separated), `--seed`, `--ttl` (explicit-cache TTL, seconds), `--thinking-level` (Gemini 3, default `LOW`), `--latency-scale` (mock only), `--trace` (per-call JSONL).

**Budget guards.** Every sweep first prints its plan: runs, strategies, repeats, planned model calls (one per child, and the worst case if every child uses all its turns) and estimated input tokens (len/4, before caching discounts). `--max-calls N` aborts before anything runs if the plan exceeds N calls. It also stays in force as a hard cap during the sweep, so children that take extra turns cannot exceed it. `--rpm` / `--tpm` pace requests and estimated input tokens client-side, over a sliding 60 s window shared by all runs. Use them on the free tier instead of running into 429s; time spent waiting is recorded as `throttle_wait_s`, and it is included in `wall_s`. The sweep aborts (exit 2) on the first invalid-key, 401, 403, 404 or per-day-quota error. Other errors become per-run error rows.

Each run appends one JSON row to `--out` and flushes it. If a run fails, it writes an error row and the sweep continues.

## How a fork works

```
parent.history = [u0, m0, u1, ..., m_fork]          m_fork = model turn that called fork(directives=[d0..dN-1])
shared prefix  = parent.history[:-1]                 identical bytes for every child

child i        = shared prefix
                 + model:  fork(directives=[d_i])                       (synthetic call, own directive only)
                 + user:   fork result {role: child, directive: d_i, instruction}
```

- **Byte-identical prefix.** Every child sends the same system prompt, the same tool declarations and the same leading messages. Siblings never see each other's directives.
- **Tools and system prompt are never changed for children.** The depth cap (`max_depth`) is enforced by returning an error result to a too-deep `fork` call. Removing the `fork` tool would change the tool declarations, and those are part of the cached prefix.
- **Priming gate (implicit caching).** Child 0 runs its first request to completion before its siblings start (an `asyncio.Event`). If all N children started at once, the provider would not have the prefix cached yet and each child would pay full price (a *cache stampede*). The gate is released in a `finally`, so a failing child 0 cannot deadlock its siblings.
- **Failures propagate.** The first child exception cancels its siblings and is re-raised from `dispatch_fork`. It is never turned into an answer. In the benchmark, a run with zero model calls, a missing answer, or a child that made no call is recorded as an error row.
- **Explicit caching.** `open_prefix()` pins the shared prefix (system + tools + messages) once, and every child request carries the handle. `close_prefix()` runs in a `finally`. Storage is accounted as tokens × seconds held, and creation as input tokens. If `open_prefix` returns `None` or raises (free tier, prefix below the minimum size, any API error), the fork falls back to implicit caching and records `explicit_fallbacks` and the error string. It never crashes.
- **Concurrency.** A semaphore bounds in-flight `generate` calls only. It is never held while a parent waits on its children, so nested forks cannot deadlock on it.

```python
from forkrt.backends.gemini import GeminiBackend
from forkrt.runtime import Runtime

rt = Runtime(GeminiBackend("gemini-3.8-flash"), system="...", tools=[...], handlers={...},
             max_depth=1, priming=True, explicit=False)
answer = await rt.run("...")      # the model decides when to call fork
print(rt.totals(), rt.total_cost())
rt.dump_trace("trace.jsonl")
```

## Layout

| Path | What |
| --- | --- |
| `forkrt/types.py` | Neutral `Part`/`Msg`/`Tool`/`Usage`/`Request`/`Response`/`PrefixHandle` |
| `forkrt/pricing.py` | Price table and `cost()` (shadow cost) |
| `forkrt/backends/base.py` | `Backend` interface: `generate`, `open_prefix`, `close_prefix` |
| `forkrt/backends/mock.py` | Deterministic offline backend with a prefix-cache model |
| `forkrt/backends/gemini.py` | google-genai adapter |
| `forkrt/runtime.py` | Agent loop, `ForkSpawner`, priming gate, depth cap, explicit-cache handling, accounting |
| `bench/repo.py` | Repo loader, AST question generator, lossy brief |
| `bench/spawners.py` | Naive baselines: `RereadSpawner`, `BriefSpawner` |
| `bench/run.py`, `bench/report.py` | Sweep runner and plain-text report |
| `data/live/` | Committed live result rows and a manifest describing the run |
| `web/build.py`, `web/template.html` | Static project page, generated from `data/live/` (`python web/build.py`, output in `_site/`) |

## The benchmark

**Workload.** The `.py` files under `--subdir` are joined as `### FILE: <relpath>\n<source>` (about 54k mock tokens for `requests/src/requests`). The AST yields ground-truth questions about module-level functions whose names are unique across the repo. There are three kinds, asked round-robin: which file defines it, how many parameters it takes (positional + keyword-only), and the first literal non-None default. Each kind draws from its own pool, and when the `default` pool runs out the generator falls back to `file_of`.

**Scripted parent.** The parent's history is fixed: `[user task, model read_repo(), user <repo>, model fork(directives)]`. Each run calls `dispatch_fork` directly, so it measures **only the children's cost**. Each run puts a random nonce in the system prompt so provider caches from earlier runs cannot leak in. The order of (strategy × N × repeat) jobs is shuffled so drift hits all strategies equally.

**Strategies.**

| Strategy | Child context | Caching |
| --- | --- | --- |
| `naive_reread` | `[question, read_repo(), <repo>]`. The question comes first, so children share no prefix | none possible |
| `naive_brief` | lossy brief (file → top-level names) + question | none (too small) |
| `fork_unprimed` | shared prefix + own fork tail | implicit, all children start together |
| `fork_primed` | same | implicit, child 0 primes the cache first |
| `fork_explicit` | same | explicit cache pinned for the fork |

**Row fields:** strategy, n, wall_s, calls, input_uncached, input_cached, output, cached_frac, cache_create_tokens, shadow_cost_usd, p50_call_latency_s, retries, backoff_s, explicit_fallbacks, explicit_error, accuracy.

**The mock backend.** Tokens are `len // 4` per segment, and segments (system, tools JSON, each message part) are chain-hashed. In implicit mode a prefix becomes cacheable only *after* a request containing it completes, which makes the stampede visible. The cached count is the longest committed prefix of at least 1024 tokens. In explicit mode the prefix is pinned immediately. Latency is simulated with invented coefficients. The mock responder answers correctly only if the repo is in context, or if only the brief is present and the question is `file_of`. Otherwise it answers "unknown". So accuracy on the mock is a property of the context layout, not of any model.

What `docs/mock_report.txt` illustrates (**simulated**): `fork_unprimed` costs about the same as `naive_reread` until N exceeds `--concurrency`, when later waves hit the cache. `fork_primed` caches N−1 children. `fork_explicit` caches every child but pays creation and storage, so it costs more than naive at N=1. `naive_brief` is cheapest but loses accuracy. Real providers will differ.

## Gemini caching notes

These are also in the header of `forkrt/backends/gemini.py`.

- **No breakpoints.** Anthropic caches up to an explicit `cache_control` marker. Gemini's implicit cache matches previously seen prefixes on its own.
- **Implicit caching is best-effort.** Always read `usage_metadata.cached_content_token_count`. Never assume a hit.
- **Minimum cacheable prefix.** `MIN_IMPLICIT_CACHE_TOKENS` in `forkrt/pricing.py` lists them: gemini-3.8-flash 4096, gemini-2.5-flash 1024, gemini-2.5-pro 4096. Before a sweep, `bench.run` estimates the shared prefix (len/4) and warns if it is below the model's minimum, or if the model has no entry.
- **Usage accounting differs.** Gemini's `prompt_token_count` *includes* cached tokens (uncached = prompt − cached), and output = candidates + thoughts tokens. Anthropic's `input_tokens` *excludes* cached reads and reports cache writes separately, with a write premium.
- **Explicit caches** have a TTL and an hourly storage charge. The system instruction and tools must live *inside* the cache. A request that uses `cached_content` sends only the messages after the cached ones and omits `system_instruction` and `tools`.
- **Free tier:** explicit caching is not available there. Creating a cache on `gemini-3.5-flash-lite` returned `429 RESOURCE_EXHAUSTED: TotalCachedContentStorageTokensPerModelFreeTier ... limit=0`. The runtime fell back to implicit caching and recorded the reason, as designed.
- Adapter defaults: automatic function calling disabled. **Gemini 3** (`gemini-3*`): `thinking_config.thinking_level` (default `LOW`, `--thinking-level` on `bench.run`), never `thinking_budget` (sending both is a 400), and temperature left at the provider default, as Google recommends. Synthetic fork-call parts carry a dummy thought signature because Gemini 3 rejects function calls without one. **Older models**: temperature 0 and `thinking_budget=0` (works on 2.5 Flash and Flash-Lite. 2.5 Pro cannot disable thinking, so it gets the provider default). Thought parts are skipped in the output, but the native `Content` is kept in `Msg.raw` so thought signatures round-trip. 429/500/503 are retried with exponential backoff plus jitter, and latency is measured for the successful attempt only.

**Pricing** (`forkrt/pricing.py`): list prices for the paid tier at ≤200k-token prompts. **Verify them against the current Gemini pricing page before trusting any dollar figure.** The default model, `gemini-3.8-flash`, is priced at its introductory rates, valid through 2026-12-31 (per 1M tokens: input $0.75, cached $0.075, output $3.75, storage $0.50/hour). They double on 2027-01-01. A model with no entry in the table gets `shadow_cost_usd: null`, and the report prints "no price table for <model>". It never borrows another model's prices. On the free tier every figure is a *shadow cost*: what the traffic would cost if billed. Conservative assumption (flagged): creating an explicit cache is billed at the normal input price. Storage is accounted for the time actually held. If the provider bills the full TTL even when a cache is deleted early, this underestimates storage, so keep `--ttl` short.

## What is verified and what is not

Verified offline:
- The runtime, fork semantics, priming gate, depth cap, explicit-cache fallback and accounting (`tests/test_runtime.py`, mock backend). This includes: children answer in order, primed beats unprimed, explicit mode caches >90% for every child, the shared prefix is identical with siblings isolated, a child at the depth cap gets an error and survives, a priming child that raises neither deadlocks nor is swallowed, and child failures propagate as error rows.
- The mock cache model (`tests/test_mock.py`), the question generator and runner (`tests/test_bench.py`). The generator yields 16 questions on `requests` for every seed tried.
- The Gemini adapter against the installed `google-genai` SDK (2.31.0), with no network (`tests/test_gemini_offline.py`). Checked: every class and field used exists, request and cache configs build, cached requests omit system and tools, response parsing skips thoughts and splits usage, retry and backoff work on 429/503, and `open_prefix` returns `None` on error.

Verified live (free tier, `gemini-3.5-flash-lite`, see [First live results](#first-live-results)):
- End-to-end calls through the adapter, including Gemini 3 `thinking_level` and the dummy `thought_signature` on synthetic fork-call parts. Every request in the sweep was accepted.
- Implicit caching serves the shared fork prefix, and the explicit-cache fallback works when the free tier refuses to create a cache.

**Not verified:**
- Explicit caching on the paid tier: cache creation, storage billing and the minimum cacheable size.
- Whether priming reliably helps. The live data is too noisy to tell (see below).
- Larger N, other models, and runs that are not throttled.
- The price table values beyond the date they were checked.

## First live results

One sweep on the Gemini **free tier**: `gemini-3.5-flash-lite`, `thinking_level=LOW`, N ∈ {4, 8}, 3 repeats each, `psf/requests` (`src/requests`, ~58k tokens per child). No retries occurred. `fork_explicit` was dropped after a single N=4 run showed the free tier cannot create explicit caches. That run fell back to implicit caching and matched `fork_primed`.

Medians over 3 runs. Costs are **shadow costs** at Standard paid-tier list prices (input $0.30, cached $0.03, output $2.50 per 1M tokens). They were computed from the logged token counts. No explicit cache was created, so storage is zero.

| N | Strategy | Cached | Accuracy | Shadow cost | vs `naive_reread` |
| --- | --- | --- | --- | --- | --- |
| 4 | `naive_reread` | 0% | 100% | $0.0699 | 1.00× |
| 4 | `naive_brief` | 0% | 50% | $0.0727 | 1.04× |
| 4 | `fork_unprimed` | 47% (24–71%) | 100% | $0.0402 | 0.58× |
| 4 | `fork_primed` | 71% (47–71%) | 100% | $0.0255 | 0.36× |
| 8 | `naive_reread` | 0% | 100% | $0.1397 | 1.00× |
| 8 | `naive_brief` | 0% | 75% | $0.1453 | 1.04× |
| 8 | `fork_unprimed` | 83% (71–83%) | 100% | $0.0358 | 0.26× |
| 8 | `fork_primed` | 83% | 100% | $0.0356 | 0.25× |

What this shows, and what it does not:
- **Forking cuts child input cost sharply on a real provider**, to about a quarter of naive re-reading at N=8. It does so without losing accuracy. A cached fraction of 71% at N=4 means 3 of 4 children hit the cache. At N=8 the ceiling is 7 of 8 children, and the runs reached 83%.
- **Priming:** at N=4 it helped in the median (0.36× vs 0.58×), but one primed run still had only 47% cached, and one unprimed run reached 71%. At N=8 the two are indistinguishable, which is likely because `--rpm` throttling staggered the requests anyway. More repeats, without throttling, are needed.
- **`naive_brief` is not cheaper on a real model.** The brief children still have the `read_repo` tool (tool declarations are never changed), and the model calls it. So they pay for the brief *and* the full repo, over about 2 calls per child, and are still less accurate. On the mock, brief looked cheapest only because the mock never calls tools.
- **Wall time is not meaningful here.** It is dominated by the client-side `--rpm` throttle (runs cluster at about 60, 120 and 180 s).
- This is one small sweep, on one model, on the free tier. Treat it as a sanity check, not a benchmark.

## Next steps

- **Anthropic adapter:** put `cache_control` on the last block of the shared prefix (the end of `parent.history[:-1]`). Account `cache_creation_input_tokens` at the write premium and `cache_read_input_tokens` separately (Anthropic `input_tokens` excludes both). The priming gate matters there too.
- **Supabase trace sink:** stream `CallRecord`s and run rows to a table instead of local JSONL.
- **Model-driven parent:** a workload where the parent builds state over several turns (tool calls, intermediate findings) before it decides to fork. That would measure the end-to-end benefit, including the parent's own cost, and not just child cost.
- More live runs: more repeats at N=4 and N=8 without throttling to settle the priming question, N=16, `fork_explicit` on the paid tier, and the default `gemini-3.8-flash`.
- A brief baseline that is actually lossy on a real model, for example one that withholds `read_repo`. That would change the tool declarations, so it would have to be documented as a deliberate exception.
