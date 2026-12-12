# Compliance Planner

Citation-grounded SEBI and NSE algorithmic trading & Research Analyst compliance planner built with FastAPI, hybrid BM25 + dense retrieval + cross-encoder reranking, a provider-agnostic LLM gateway, and an isolated Python client SDK.

## Table of Contents

- [What It Does](#what-it-does)
- [Quickstart](#quickstart)
- [Test With Your Own Claude / OpenAI Keys](#test-with-your-own-claude--openai-keys)
- [Configuration](#configuration)
- [Using Your Own Models (OpenAI / Anthropic)](#using-your-own-models-openai--anthropic)
- [HTTP API](#http-api)
- [CLI Reference](#cli-reference)
- [Client Package](#client-package)
- [Load Testing and Chaos Profile](#load-testing-and-chaos-profile)
- [Tests](#tests)
- [Results and Write-up](#results-and-write-up)
- [Known Limitations](#known-limitations)

## What It Does

Given a business scenario (10–4000 characters), the service runs a multi-step grounded pipeline over 16 SEBI/NSE regulatory documents (1,510 chunks indexed in `data/processed/chunks.jsonl`):

1. **Analyze**: Extracts the regulated actor, proposed activities, and up to 6 retrieval queries.
2. **Retrieve**: Computes active documents for `AS_OF_DATE` (excluding superseded circulars `10` and `13`), runs BM25 + batched dense BGE (`BAAI/bge-small-en-v1.5`) search fused with RRF, expands active amendments, preserves activity-query slots, and applies bounded cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) with load-shedding.
3. **Draft**: Produces structured `plan`, `not_allowed`, and `open_questions` JSON citing exact context IDs and <=30-word verbatim quotes.
4. **Ground**: Deterministically verifies every citation against active document chunks (exact normalized match or `rapidfuzz` alignment `>= 92`), dropping unsupported claims.
5. **Open-Question Check (`oqcheck`)**: Re-queries the corpus for any draft `open_questions` and promotes grounded answers into `plan`.
6. **Verify**: Checks each `(claim, quote)` pair in one LLM call (degrading gracefully if verify fails).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the request flow diagram and empirical metrics.

## Quickstart

### Docker Compose (Recommended)

```bash
cp .env.example .env   # Add GROQ_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY
docker compose build
docker compose up -d
curl http://127.0.0.1:8000/readyz
```

To run locally without external LLM API keys using the built-in mock server (`port 8001` for `planner-mock`, `port 9000` for `mock-llm`):

```bash
docker compose --profile chaos up -d
curl http://127.0.0.1:8001/readyz
```

### Local `.venv`

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
planner serve
```

## Test With Your Own Claude / OpenAI Keys

The committed results use free-tier models (Groq, Gemini, OpenRouter), whose daily caps limited how much could be tested. To run the same pipeline on paid models:

1. Copy the env file: `cp .env.example .env`.
2. In `.env`, under **Paid keys: Claude (Anthropic) and ChatGPT (OpenAI)**, fill in:
   ```
   ANTHROPIC_API_KEY=sk-ant-...
   OPENAI_API_KEY=sk-...
   ```
   Either one is enough. Models whose key is empty are skipped.
3. In the same block, uncomment the four lines that switch to the paid model files:
   ```
   MODELS_CONFIG=config/examples/models.openai-anthropic.yaml
   SELECTED_CONFIG=config/examples/selected.openai-anthropic.yaml
   JUDGE_CHAIN=claude-sonnet-5-5
   DEFAULT_MAX_COST_USD=0.10
   ```
   With only an OpenAI key, set `JUDGE_CHAIN=openai-large` and remove the Claude ids from `selected.openai-anthropic.yaml`.
4. Check the OpenAI `model` names and both providers' prices in [`config/examples/models.openai-anthropic.yaml`](config/examples/models.openai-anthropic.yaml); the OpenAI entries are placeholders.
5. Run:
   ```bash
   planner optimize --dry-run                   # no API calls: shows which models fit each step
   planner eval --split all                     # all 24 scenarios -> reports/eval_all.json
   planner optimize --min-quality 0.8 --budget-usd 5   # optional: search model chains
   ```
   Or start the service with `docker compose up -d` and call `/v1/plan`.

Details on every model field are in [Using Your Own Models](#using-your-own-models-openai--anthropic).

## Configuration

| File | Purpose |
|---|---|
| `config/models.yaml` | Provider endpoints (`openai` / `anthropic`), list pricing per 1M tokens (used for cost optimization), and free-tier RPM/TPM/RPD/TPD limits. |
| `config/selected.yaml` | Ordered fallback chains per step (`analyze`, `draft`, `verify`). Mounted read-only in `docker-compose.yml` so changes only require container restart. |
| `config/pipeline.yaml` | Retrieval (`bm25_k1`, `per_query_k`, `rrf_k`, `rerank_candidates`, `rerank_max_concurrency`, `rerank_max_wait_ms`, `onnx_threads`, `final_k`, `activity_slots`), reliability (`attempts_per_model`, backoff, breaker, `limit_safety`), step token limits, `max_in_flight`, and `eval` weights. |
| `config/corpus.yaml` | Corpus document metadata, dates, `supersedes` / `amends` links, precedence (`1` SEBI Reg, `2` SEBI Circular, `3` NSE Circular, `4` FAQ), `redline` flag, and boilerplate regexes. |
| `config/models.mock.yaml` / `config/selected.mock.yaml` | Mock provider definitions (`http://127.0.0.1:9000/v1`) used by load tests and the `chaos` compose profile. |

### Environment Variables (`.env` / `Settings`)

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | unset | Provider secrets. Any name works: each model reads the variable named in its `api_key_env`. Models whose variable is unset are dropped at startup. |
| `MODELS_CONFIG` | `config/models.yaml` | Path to model definitions YAML. |
| `SELECTED_CONFIG` | `config/selected.yaml` | Path to per-step fallback chains YAML. |
| `PIPELINE_CONFIG` | `config/pipeline.yaml` | Path to retrieval/reliability/eval YAML. |
| `TOTAL_BUDGET_USD` | `5` | Process-wide spend ceiling enforced atomically by `Ledger`. |
| `DEFAULT_MAX_COST_USD` | `0.05` | Default per-request budget cap when `max_cost_usd` is omitted. |
| `AS_OF_DATE` | today (`date.today`) | Reference date used to compute active vs superseded documents. |
| `REQUEST_TIMEOUT_S` | `90.0` | End-to-end request deadline enforced via `asyncio.timeout`. |
| `MAX_IN_FLIGHT` | `null` (uses `pipeline.yaml: 64`) | Optional override for concurrent `/v1/plan` admission semaphore. |
| `JUDGE_CHAIN` | unset (uses `pipeline.yaml: eval.judge_chain`) | Comma-separated model ids for the evaluation judge, e.g. `claude-sonnet-5-5`. Used by `planner eval` and `planner optimize`. |

## Using Your Own Models (OpenAI / Anthropic)

The service, `planner eval` and `planner optimize` all use model ids, never provider names. Three places name models, and all three must name models you have keys for:

| Where | What it holds | What fails if it names a model you can't use |
|---|---|---|
| `models.yaml` (`MODELS_CONFIG`) | Every model you can call: endpoint, key variable, price, limits | Nothing; models without a key are skipped with a warning |
| `selected.yaml` (`SELECTED_CONFIG`) | Fallback chain per step (`analyze`, `draft`, `verify`) | `/readyz` returns `503` and `/v1/plan` cannot run that step |
| `eval.judge_chain` in `pipeline.yaml`, or `JUDGE_CHAIN` | The fixed judge that scores answers | `planner eval` and `planner optimize` stop with an error naming the problem |

At startup the service logs one line for each model id in `selected.yaml` that is undefined or has no key, and for each step left without a usable model.

### Steps

1. Put your keys in `.env`, for example `OPENAI_API_KEY=...` and `ANTHROPIC_API_KEY=...`.
2. Start from the example files, which define three Claude models and two OpenAI models:
   - [`config/examples/models.openai-anthropic.yaml`](config/examples/models.openai-anthropic.yaml)
   - [`config/examples/selected.openai-anthropic.yaml`](config/examples/selected.openai-anthropic.yaml)

   In the models file, set each `model` to a model your account can call. Set `price_per_million_tokens` and `limits` to your current prices and account tier. The OpenAI names and prices in the example are placeholders.
3. Point the app at them and pick a judge. In `.env`:
   ```
   MODELS_CONFIG=config/examples/models.openai-anthropic.yaml
   SELECTED_CONFIG=config/examples/selected.openai-anthropic.yaml
   JUDGE_CHAIN=claude-sonnet-5-5
   DEFAULT_MAX_COST_USD=0.10
   ```
   Each call reserves its worst case (full `max_tokens` plus `extra_output_tokens`) against the request's cap before it runs. With the example prices, a Sonnet or `openai-large` draft can need more than the default $0.05, so raise the cap or send `max_cost_usd` per request.
   Keep the judge fixed across runs so scores stay comparable. It should not be the model being tested for drafting.
4. Check the setup without spending anything:
   ```bash
   planner optimize --dry-run --models claude-haiku-5-5,claude-sonnet-5-5,openai-small,openai-large
   ```
   This prints the measured prompt size of each step and which models fit it.
5. Run the search. It writes the chosen chains to the file named by `SELECTED_CONFIG`, which the service then reads:
   ```bash
   planner optimize --min-quality 0.8 --budget-usd 5 --models claude-haiku-5-5,claude-sonnet-5-5,openai-small,openai-large
   planner eval --split all
   ```
6. Restart the service (`docker compose up -d --force-recreate` reloads `config/`).

### Model fields (`models.yaml`)

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Your name for the model. `selected.yaml`, `judge_chain` and `--models` use this id. Must be unique. |
| `api` | yes | `openai` (POST `{base_url}/chat/completions`, also used for Groq, Gemini and OpenRouter) or `anthropic` (POST `{base_url}/messages`). |
| `base_url` | yes | API root, e.g. `https://api.openai.com/v1` or `https://api.anthropic.com/v1`. |
| `api_key_env` | yes | Name of the environment variable that holds the key. The key itself never goes in YAML. |
| `model` | yes | Model name sent to the provider. |
| `price_per_million_tokens.input` / `.output` | yes | USD per 1M tokens. Used for per-request budget caps, `X-Cost-USD` and the optimizer's cost ranking. |
| `limits.requests_per_minute` / `tokens_per_minute` | yes | Your account limits. The limiter waits rather than exceed them, and rejects a request too large to ever fit (`tokens_per_minute × limit_safety`). |
| `limits.requests_per_day` / `tokens_per_day` | no | Daily caps, for free tiers. |
| `supports_json_mode` | no (`false`) | `openai` only. Sends `response_format: {"type": "json_object"}`. Without it, the prompt alone asks for JSON and a repair call fixes bad output. |
| `reasoning_effort` | no | `openai`: sent as `reasoning_effort`. `anthropic`: sent as `output_config.effort`. Use `low` for this pipeline. |
| `temperature` | no (`0` for `openai`, none for `anthropic`) | Set to `null` for models that reject sampling parameters: current Claude models and OpenAI reasoning models. |
| `max_tokens_param` | no (`max_tokens`) | `openai` only. Set to `max_completion_tokens` for OpenAI reasoning models. |
| `extra_output_tokens` | no (`0`) | Added to every step's `max_tokens` for models whose thinking or reasoning tokens count as output. Without it, a thinking model can run out of tokens before it writes the JSON. |
| `timeout_s` | no (`60`) | Per-call timeout. |

Step output limits (`steps.*.max_tokens`) are in `pipeline.yaml`. A model can be used for a step only if the step's input plus its `max_tokens` plus `extra_output_tokens` fits the model's per-minute token limit.

## HTTP API

All `/v1/plan` responses (both `200` and errors) include exact accounting headers: `X-Request-Id`, `X-Cost-USD`, `X-Input-Tokens`, and `X-Output-Tokens`.

- `POST /v1/plan`: Submit `{ "scenario": "...", "max_cost_usd": 0.05 }`.
- `GET /healthz`: Liveness check (`200 {"status": "ok"}`).
- `GET /readyz`: Readiness check (`200` when every enabled step has >=1 keyed model, else `503`).
- `GET /v1/usage`: Process ledger totals (`spent`, `reserved`, `total` as exact Decimal strings, plus token counts).
- `GET /v1/status`: Per-model circuit breaker state, active 60s window request/token counts, and cumulative `rerank_shed` count.

### Request / Response Example

Real answer for scenario S01, produced by the configured free-tier models (trimmed to the first items of each list; full answers for S01–S03 are in [`examples/`](examples/)):

```bash
curl -s -X POST http://127.0.0.1:8000/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"scenario":"A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?"}'
```

Success (`200`):
```json
{
  "plan": [
    {
      "step": "Require each retail client to provide a static IP address (primary, and optionally a secondary for redundancy) that will be mapped to their API keys for API access.",
      "why": "Both NSE circulars mandate static IP whitelisting for any client using API access for algorithmic trading.",
      "citations": [
        {
          "document": "11_NSE_2026-04-30_Trading-Software-Circular.pdf",
          "page": 41,
          "quote": "clients must mandatorily provide the stockbroker with a static IP address(es) which will be mapped to the API keys"
        }
      ]
    },
    {
      "step": "Register every client Python strategy with the Exchange under the \"Client Direct API\" category before deployment, except strategies developed by a tech-savvy retail investor that remain within the OPS threshold.",
      "why": "NSE requires registration of all retail algorithms under Client Direct API, with the sole exception for tech-savvy investors within the OPS threshold.",
      "citations": [
        {
          "document": "11_NSE_2026-04-30_Trading-Software-Circular.pdf",
          "page": 43,
          "quote": "Trading Member seeking registration for providing algos to retail investors is allowed to provide the same under new category “Client Direct API” and members will need to register each algo with the Exchange with the only exception of “Tech Savvy retail investor (within OPS threshold)”"
        }
      ]
    }
  ],
  "not_allowed": [
    {
      "what": "Allow clients to run Python strategies via open/unrestricted API access without unique API keys and static IP whitelisting.",
      "alternative": "Provide API access only through unique vendor/client-specific API keys with static IP whitelisting by the broker.",
      "citations": [
        {
          "document": "11_NSE_2026-04-30_Trading-Software-Circular.pdf",
          "page": 46,
          "quote": "Trading Member shall not permit open APIs and allow access only through a unique vendor client specific API key and static IP whitelisted by the broker"
        }
      ]
    }
  ],
  "open_questions": [
    {
      "question": "What are the exact eligibility criteria a retail client must fulfil to be permitted to use the API/Algo Provider facility?",
      "why_unclear": "Context states the broker must ensure \"only clients who fulfil the eligibility criteria are permitted\" (C5) but does not enumerate the criteria in the provided blocks."
    }
  ],
  "usage": {
    "cost_usd": 0.007933,
    "input_tokens": 12873,
    "output_tokens": 3100,
    "latency_ms": 78062,
    "models": [
      {
        "step": "analyze",
        "model": "groq-gpt-oss-20b"
      },
      {
        "step": "draft",
        "model": "openrouter-nemotron"
      },
      {
        "step": "oqcheck",
        "model": "gemini-flash-lite"
      },
      {
        "step": "verify",
        "model": "gemini-flash-lite"
      }
    ]
  }
}
```

Error (`400` / `402` / `429` / `500` / `502` / `503` / `504`):
```json
{"error": {"type": "budget_exhausted", "message": "global budget exceeded: ..."}}
```

## CLI Reference

Console entry points defined in `pyproject.toml`:

- `planner serve`: Starts `uvicorn` (`1` worker on `0.0.0.0:8000`).
- `planner ingest`: Processes all 16 corpus documents into `data/processed/chunks.jsonl` and `data/processed/ingest_report.json` (with per-character redline stripping on Doc 16 and RapidOCR fallback).
- `planner retrieval-eval`: Evaluates `bm25`, `dense`, `hybrid`, `hybrid+rerank`, and `hybrid+rerank+expansion` on `eval/retrieval_gold.jsonl` and writes `reports/retrieval_eval.csv`.
- `planner eval` (or `planner-eval`):
  - `--eval PATH` (default `eval/scenarios.jsonl`)
  - `--split all|dev|holdout` (default `all`)
  - `--concurrency INT` (default `2`)
- `planner optimize` (or `optimize`):
  - `--eval PATH` (default `eval/scenarios.jsonl`)
  - `--min-quality FLOAT` (default `0.8`)
  - `--budget-usd FLOAT` (default `5.0`)
  - `--split all|dev|holdout` (default `dev`)
  - `--concurrency INT` (default `2`)
  - `--dry-run`: Print calibration/candidate/RPD plan with no live evaluations
  - `--models TEXT`: Comma-separated model IDs
  - `--screen-n INT` (default `6`)
  - `--rungs TEXT` (default `"6,12"`)
  - `--max-evals INT`
  - `--seed INT` (default `7`)

## Client Package

A zero-repo-dependency Python client lives in [client/](client/) (`nubra-planner-client`, import name `planner_client`, Python `>=3.10`, dependencies `httpx` and `pydantic>=2`):

```bash
pip install ./client
```

Provides `PlannerClient` (sync) and `AsyncPlannerClient` (async) with typed exceptions (`InvalidRequestError`, `BudgetExceededError`, `RateLimitedError`, `OverloadedError`, `BadModelOutputError`, `UpstreamUnavailableError`, `GatewayTimeoutError`, `InternalServerError`, `APIConnectionError`), `ResponseMeta` parsed from `X-*` headers, and full-jitter exponential backoff retries on `429`, `503`, `504`, and connection errors. See [client/README.md](client/README.md).

## Load Testing and Chaos Profile

`tests/load/run_load.py` launches `tools/mock_llm/server.py` and the planner service across 7 scenarios (25 and 50 concurrent baseline, 30% 500s, 100% 500 breaker trip, 120s hang timeout failover, tiny global budget exhaustion, and `max_in_flight=10` admission shedding):

```bash
python tests/load/run_load.py
```

Latest verified results in [reports/load_test.md](reports/load_test.md): `0` mock rate-limit violations and `0` failed assertions across A–G, with exact header-to-ledger Decimal cost and token parity on every scenario.

## Tests

```bash
# Repo unit + ASGITransport integration tests (82 tests)
pytest -q

# Standalone client tests
pytest -q client/tests -c client/pyproject.toml
```

## Results and Write-up

The 2-page write-up is in [`docs/writeup.pdf`](docs/writeup.pdf).

### Evaluation on all 24 scenarios

`planner eval --split all` with the committed `config/selected.yaml` (draft chain: `openrouter-nemotron` → `gemini-3.6-flash` → `gemini-flash-lite`) and the fixed judge `gemini-3.1-flash-lite`. Full report: [`reports/eval_all.json`](reports/eval_all.json); summary: [`reports/eval_summary.csv`](reports/eval_summary.csv).

| Split | n | Plan failed | Judge failed | Quality (95% CI) | Key-point recall | Citation recall | Category | Hallucination | Cost / answer | p50 latency | p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 24 | 0 | 0 | 0.769 [0.70, 0.84] | 0.70 | 0.62 | 0.83 | 0.5% | $0.0066 | 26.3 s | 77.6 s |
| dev (S01–S18) | 18 | 0 | 0 | 0.780 [0.70, 0.86] | 0.72 | 0.58 | 0.89 | 0.7% | $0.0068 | 28.4 s | 82.5 s |
| holdout (S19–S24) | 6 | 0 | 0 | 0.736 [0.61, 0.86] | 0.64 | 0.74 | 0.67 | 0.0% | $0.0059 | 11.3 s | 29.2 s |

Nemotron drafted 17 of 24 answers; 7 fell back to a Gemini model, after bad JSON from Nemotron or rate limits.

**How the numbers are computed**
- **Quality** = 0.4·key-point recall + 0.2·citation recall + 0.2·category + 0.2·(1 − hallucination rate), scored by the judge against each scenario's gold key points and citations.
- **Failures count.** A scenario whose plan fails (budget, all models failed, bad output, timeout) scores 0 on every quality metric and stays in the mean. A scenario whose *judge* call fails is excluded from quality but counted in `judge_failed`.
- **Latency** is wall-clock time for one `/v1/plan` call: from the start of `plan_with_details` to the assembled answer. It includes retrieval, reranking, every LLM step, rate-limiter waits and retries, and excludes the judge. p50/p95 are taken over all answered scenarios, run 2 at a time. Free-tier rate limits dominate it: Nemotron's free endpoint alone takes 30–70 s per draft.
- **Cost** is the per-answer cost at the list prices in `config/models.yaml`; the runs themselves used free tiers. Judge cost is reported separately (`judge_cost_usd`).

**Caveat on the judge.** The score depends on the judge model. `gemini-3.1-flash-lite` was chosen because it is the only free model with a daily quota large enough to judge all 24 scenarios in one run and is not used to draft. It is a small model and appears lenient: on S01–S06 it gave 0.73 and found no unsupported claims, while `gemini-4-hydrogen` (free tier: 20 requests/day, too few for a full run) gave similar Nemotron drafts 0.65 and flagged 21% of claims as unsupported. Treat 0.77 as an upper estimate; a run with a stronger judge (see [Test With Your Own Claude / OpenAI Keys](#test-with-your-own-claude--openai-keys)) is the reliable check against the 0.8 bar.

### Other reports
- `reports/optimize.csv`: model-chain search (run of 2026-12-10, judge `groq-gpt-oss-120b`: best 0.614 on 18 dev scenarios, `infeasible` against 0.8).
- `reports/retrieval_eval.csv`: hybrid + rerank recall@12 1.00.
- `reports/load_test.md`: 25–50 concurrent requests, provider faults, budget caps.
- [`examples/`](examples/): full answers for S01–S03.

## Known Limitations

- **Free-tier quotas decide what can be tested.** Measured limits: Groq 8k tokens/minute per model (too small for the ~9k-token draft prompt, so Groq models only analyze and verify); OpenRouter 50 requests/day across all free models; `gemini-4-hydrogen` 20 requests/day; daily caps reset at midnight Pacific (Gemini) and midnight UTC (OpenRouter). Optimizer run 3 exhausted Groq's daily caps and was discarded. Limits for the newer Gemini models in `config/models.yaml` are estimates where not measured.
- **0.8 not shown under a strict judge.** The full run reaches 0.769 under a lenient small judge; the optimizer reached 0.614 under `groq-gpt-oss-120b`. Weakest metric: citation recall (0.62) and key-point recall on some scenarios (S02 scores 0.30: the answer misses that a Blackbox RA must empanel as an Algo Provider and register each strategy for an Algo ID, and cites none of the expected passages).
- **Nemotron JSON.** The free Nemotron endpoint has no JSON mode; about 1 in 4 drafts came back malformed and fell back to the next model. Its reasoning is switched off through `extra_body` because the free endpoint ignores `reasoning_effort`.
- **Latency.** p95 is 78 s with free endpoints, close to `REQUEST_TIMEOUT_S` (90 s). Paid endpoints remove most of the waiting.
- **CPU rerank load-shedding**: Cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) is bounded by `rerank_max_concurrency: 2` and sheds requests waiting longer than `rerank_max_wait_ms: 3000` back to fused RRF order (`rerank_shed`: 21/25 at 25 concurrent, 44/50 at 50 concurrent) to preserve request latency under `REQUEST_TIMEOUT_S`.
- **Single-model fixed judge**: `pipeline.yaml` pins `eval.judge_chain: [gemini-3.1-flash-lite]` with no fallback so evaluation scoring stays comparable across runs, meaning rate-limit failures on the judge mark scenarios `judge_failed` rather than switching judges. Override with `JUDGE_CHAIN`.
