# System Architecture

## End-to-End Request Flow

```mermaid
flowchart TD
    Req["POST /v1/plan"] --> Adm{"Admission Control\nSemaphore(max_in_flight=64)"}
    Adm -- "locked()" --> E429["429 overloaded + X-Cost-USD=0"]
    Adm -- "acquired" --> Bud["Create RequestBudget(cap)\n& deadline = now + REQUEST_TIMEOUT_S"]
    Bud --> TO["asyncio.timeout(deadline - now)"]

    TO --> An["Step 1: analyze\nActor, activities, <=6 queries"]
    An --> Ret["Step 2: retrieve (threadpool)"]

    subgraph Retrieval ["Hybrid Retrieval + Conflict Filtering"]
        Act["active_docs(AS_OF_DATE)\nExcludes superseded docs 10, 13"] --> Dual["BM25 + Batched Dense BGE\n(onnx_threads=2, 1 embed call)"]
        Dual --> RRF["RRF Fusion (k=60)\n+ activity_slots (4)"]
        RRF --> Rer{"Rerank Semaphore(2)\nwait <= 3000ms?"}
        Rer -- "acquired" --> Cross["MiniLM Cross-Encoder\n(top 24 candidates)"]
        Rer -- "timeout" --> Shed["Load-shed to fused order\nreason='rerank_shed', counter++"]
        Cross --> Exp["Amendment Expansion\n(adds active amenders e.g. 08->05, 02->01)"]
        Shed --> Exp
    end

    Ret --> Ctx["Format [C1..Ck] with doc, page, status, date"]
    Ctx --> Dr["Step 3: draft\nConflict rule: in_force & newest date wins"]
    Dr --> Gr["Step 4: ground (deterministic)\nExact norm or rapidfuzz >= 92; drops ungrounded"]
    Gr --> OQ["Step 5: oqcheck (if open_questions)\nRe-search final_k=4 + promote grounded items"]
    OQ --> Vf["Step 6: verify\n1 LLM call over (claim, quote) pairs"]
    Vf --> Resp["200 PlanResponse + Exact X-* Spend Headers"]
    TO -- "TimeoutError" --> E504["504 timeout + Release unsettled reservation"]

    subgraph Gateway ["LLMGateway Decorator Chain (per step / model fallback)"]
        direction LR
        BPeek["CircuitBreaker\nCLOSED/OPEN/HALF_OPEN\n(5 fails/30s, 20s cooldown)"] --> Res["Two-Phase Budget\nreserve(worst) before send"]
        Res --> Lim["SlidingWindowLimiter\nrpm*0.9 / tpm*0.9\nreconcile() -> completion ts"]
        Lim --> Retry["Retry + Full-Jitter Backoff\nbase 0.5s, cap 8s, Retry-After"]
        Retry --> Http["httpx AsyncClient\ntimeout=min(cfg, deadline-now)"]
    end

    An -.-> Gateway
    Dr -.-> Gateway
    OQ -.-> Gateway
    Vf -.-> Gateway
```

## Core Design Mechanisms

### 1. Gateway Decorator Chain and Provider-Agnostic Adapters
- `build_adapter(cfg, pool)` in `src/planner/llm/registry.py` selects `OpenAIChatAdapter` or `AnthropicMessagesAdapter` solely by `cfg.api`, sharing one `httpx.AsyncClient` per `base_url` via `ClientPool`.
- For each model in a step's fallback chain (`config/selected.yaml`), `LLMGateway.complete()` applies:
  1. **Circuit Breaker (`breaker.py`)**: `is_available()` peeks without mutating state; `allow()` allows one probe when transitioning `OPEN -> HALF_OPEN`. Threshold: `5` retryable failures in `30s`, `20s` cooldown. `ProviderClientError` (4xx) releases a probe without counting as a breaker failure.
  2. **Two-Phase Budget Reservation (`ledger.py`)**: Under a single process `asyncio.Lock`, `RequestBudget.reserve(worst)` checks both per-request `cap_usd` (`DEFAULT_MAX_COST_USD=0.05`) and global `TOTAL_BUDGET_USD` (`5`). After the call:
     - **Success**: `commit(actual, in_tok, out_tok)` transfers reserved cost to actual `spent`.
     - **Timeout (`ProviderTimeoutError`)**: `commit(cost(est_in, 0), est_in, 0)` conservatively charges estimated input tokens.
     - **Server / Rate-Limit / Client Error / `CancelledError`**: `release(res)` returns the full reservation (`asyncio.shield` on cancellation) so `ledger.reserved` returns to `0`.
  3. **Sliding-Window Limiter (`ratelimit.py`)**: Uses a strict 60s deque (not a token bucket) capped at `floor(rpm * 0.9)` and `floor(tpm * 0.9)`. Rejects oversized prompts immediately with `RequestTooLargeError`. On success, `Permit.reconcile(actual_tokens)` adjusts recorded token volume AND advances the entry timestamp to completion time so client-side window expiration never leads server-side clocks under high concurrency.
  4. **Full-Jitter Retry & Fallback**: Retries up to `attempts_per_model` (`3` in `pipeline.yaml`) with `uniform(0, min(8, 0.5 * 2^attempt))` honoring `Retry-After`, then falls back to the next model in the chain.

### 2. Admission Control & Deadline Enforcement
- **Admission (`api/app.py`)**: `POST /v1/plan` checks `asyncio.Semaphore(max_in_flight=64)` non-blockingly (`if st.semaphore.locked(): raise OverloadedError()`), shedding excess traffic immediately with `429 overloaded` and `0` LLM spend.
- **Deadline (`api/app.py`, `orchestrator.py`)**: Each request sets `deadline = now + REQUEST_TIMEOUT_S` (`90s` default) and wraps orchestration in `asyncio.timeout(deadline - now)`. Any step or threadpool timeout cancels cleanly and returns `504 timeout`.
- **Spend Visibility**: `RequestBudget` lives on `request.state` so every `/v1/plan` response (`200` and all error handlers `400`/`402`/`429`/`500`/`502`/`503`/`504`) emits exact `X-Request-Id`, `X-Cost-USD`, `X-Input-Tokens`, and `X-Output-Tokens` headers.

### 3. Conflict Resolution & Active-Document Filtering
- **Temporal & Supersession Filtering (`corpus.py`)**: `active_docs(as_of)` computes active IDs dynamically from `config/corpus.yaml` dates (`date <= as_of` and no superseding document has `date <= as_of`). On `2026-12-10`, Docs `10` (superseded by `11`) and `13` (superseded by `14`) are excluded before BM25 and dense scoring.
- **Amendment Expansion**: When active documents retrieved have active amenders (e.g., `02` amending `01`, `08` amending `05`/`06`), `Retriever._expand()` appends the top `2` fused chunks from each amender.
- **Draft & Grounding Enforcement**: `prompts/draft.md` instructs the model to follow `in_force` and newer-dated blocks on conflicts; `grounding.py` rejects any citation pointing outside `active_docs(as_of)` or failing exact / `rapidfuzz >= 92` quote alignment.

## Measured Baselines (`reports/`)

### Corpus & Retrieval (`data/processed/ingest_report.json`, `reports/retrieval_eval.csv`)
- **Corpus**: 16 documents -> `1,510` chunks (`data/raw/*.pdf`, `data/converted/06_*.pdf`, `data/converted/07_*.pdf`; Doc 16 stripped `145,276` deleted redline chars; Doc 03/16 include OCR chunks).
- **Retrieval Benchmark (`eval/retrieval_gold.jsonl`, 20 queries)**:

| Config | Recall@5 | Recall@12 | MRR@12 | Mean Latency (ms) |
|---|---:|---:|---:|---:|
| `bm25` | 0.85 | 0.90 | 0.5017 | 16.76 |
| `dense` | 0.65 | 0.80 | 0.4743 | 23.13 |
| `hybrid` | 0.80 | 0.95 | 0.5131 | 21.57 |
| `hybrid+rerank` | 0.95 | 1.00 | 0.6354 | 2295.26 |
| `hybrid+rerank+expansion` | 0.95 | 1.00 | 0.6354 | 2435.85 |

### Pipeline Evaluation (`reports/eval_summary.csv`, `reports/eval_dev.json`)
- **Dev Split (18 scenarios total: 14 judged, 4 `judge_failed`)**: `quality_mean = 0.6295` (95% CI `[0.5505, 0.7214]`), `key_point_recall_mean = 0.3714`, `citation_recall_mean = 0.5714`, `category_mean = 0.8571`, `hallucination_rate_micro = 0.0175`, `cost_usd_mean = $0.003414`, `latency_p50 = 10,667.5 ms`, `latency_p95 = 69,379.7 ms`.

### Mock Load Test Summary (`reports/load_test.md`)
- Cluster mock capacity: `108` RPM across `mock-fast` (60*0.9), `mock-strong` (30*0.9), `mock-claude` (30*0.9); `0` mock rate-limit violations and `0` failed checks across all 7 scenarios A–G:
  - **Retrieve Optimization (25 concurrent, Scenario A)**: `p50` dropped from `25,004.8 ms` to `3,336.4 ms`, `p95` from `43,493.4 ms` to `7,760.0 ms` via batched query embeddings, `onnx_threads: 2`, and `rerank_max_wait_ms: 3000` (`rerank_shed = 21/25`).
  - **Scenario D (100% 500 chaos on `mock-strong`)**: Circuit breaker opened cleanly; `21/25` succeeded (`200`), `4/25` typed `429` due to healthy capacity `81 < ~100` calls needed.
  - **Scenario E (120s hang on `mock-strong`)**: Model `timeout_s=5s` triggered failover (`5` timeouts logged, `20/25` `200`, max latency `69,301 ms <= 91,000 ms`).
  - **Scenario F (`TOTAL_BUDGET_USD=0.018`)**: `5` succeeded (`$0.01378950` spent), `20` stopped with `402 budget_exhausted`, `reserved = 0`.
  - **Scenario G (`MAX_IN_FLIGHT=10`, 40 concurrent)**: `10` admitted (`200`), `30` shed immediately (`429 overloaded`), `0` `5xx`.
