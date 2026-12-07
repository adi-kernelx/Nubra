from __future__ import annotations

import csv
from datetime import date
import json
from pathlib import Path
import time
from typing import Any

from planner.config import Settings
from planner.retrieval.retriever import Retriever

CONFIGS: list[tuple[str, dict[str, bool]]] = [
    ("bm25", {"use_bm25": True, "use_dense": False, "use_rerank": False, "expand_amendments": False}),
    ("dense", {"use_bm25": False, "use_dense": True, "use_rerank": False, "expand_amendments": False}),
    ("hybrid", {"use_bm25": True, "use_dense": True, "use_rerank": False, "expand_amendments": False}),
    ("hybrid+rerank", {"use_bm25": True, "use_dense": True, "use_rerank": True, "expand_amendments": False}),
    ("hybrid+rerank+expansion", {"use_bm25": True, "use_dense": True, "use_rerank": True, "expand_amendments": True}),
]


def load_gold(path: Path = Path("eval/retrieval_gold.jsonl")) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_retrieval_eval(
    gold_path: Path = Path("eval/retrieval_gold.jsonl"),
    out_csv: Path = Path("reports/retrieval_eval.csv"),
    as_of: date | None = None,
) -> list[dict[str, Any]]:
    eval_date = as_of or Settings().AS_OF_DATE
    gold = load_gold(gold_path)
    retriever = Retriever()
    dense = retriever._ensure_dense()
    retriever._ensure_reranker()
    print(f"Dense index build_time_s={dense.build_time_s:.2f} embeddings_bytes={dense.emb_path.stat().st_size}")

    rows: list[dict[str, Any]] = []
    per_query_last: list[tuple[float, dict[str, Any], list[tuple[str, int]]]] = []

    for name, flags in CONFIGS:
        hits5 = 0
        hits12 = 0
        rr_sum = 0.0
        latencies: list[float] = []
        q_records: list[tuple[float, dict[str, Any], list[tuple[str, int]]]] = []

        for item in gold:
            expected = {(e["doc"], e["page"]) for e in item["expected"]}
            t0 = time.perf_counter()
            res = retriever.search([item["query"]], as_of=eval_date, **flags)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            returned = [(r.chunk.doc_id, r.chunk.page) for r in res]
            rank = next((i + 1 for i, dp in enumerate(returned[:12]) if dp in expected), None)
            if rank is not None:
                hits12 += 1
                rr_sum += 1.0 / rank
                if rank <= 5:
                    hits5 += 1
            q_records.append(((1.0 / rank) if rank else 0.0, item, returned[:3]))

        n = len(gold)
        rows.append(
            {
                "config": name,
                "recall_at_5": round(hits5 / n, 4),
                "recall_at_12": round(hits12 / n, 4),
                "mrr_at_12": round(rr_sum / n, 4),
                "mean_latency_ms": round(sum(latencies) / n, 2),
            }
        )
        per_query_last = q_records

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["config", "recall_at_5", "recall_at_12", "mrr_at_12", "mean_latency_ms"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'config':<24} {'R@5':>7} {'R@12':>7} {'MRR@12':>8} {'Latency(ms)':>12}")
    for r in rows:
        print(f"{r['config']:<24} {r['recall_at_5']:>7.4f} {r['recall_at_12']:>7.4f} {r['mrr_at_12']:>8.4f} {r['mean_latency_ms']:>12.2f}")

    worst = sorted(per_query_last, key=lambda x: x[0])[:3]
    print("\nWorst 3 queries (hybrid+rerank+expansion):")
    for rr, item, top3 in worst:
        exp = [(e["doc"], e["page"]) for e in item["expected"]]
        print(f"  {item['id']} (RR={rr:.3f}): {item['query']} | expected={exp} | top3={top3}")
    return rows
