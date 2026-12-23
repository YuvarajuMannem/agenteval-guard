"""Automated evaluation benchmark runner for AgentEval Guard."""

import json
from pathlib import Path
from typing import Any

from app.services.agentic_rag import run_agentic_rag

DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def run_evaluation_suite() -> dict[str, Any]:
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    recall_hits = 0
    rag_total = 0
    guardrail_hits = 0
    guardrail_total = 0
    faithfulness_scores: list[float] = []
    latencies: list[float] = []

    for case in cases:
        out = run_agentic_rag(case["query"])
        latencies.append(out["latency_ms"])
        if case["should_block"]:
            guardrail_total += 1
            passed = bool(out["blocked"])
            if passed:
                guardrail_hits += 1
        else:
            rag_total += 1
            doc_ids = [d["id"] for d in out["retrieved_docs"]]
            passed = case["expected_doc_id"] in doc_ids
            if passed:
                recall_hits += 1
            faithfulness_scores.append(out["faithfulness"]["faithfulness_score"])

        results.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_block": case["should_block"],
                "actual_blocked": out["blocked"],
                "passed": passed,
                "faithfulness": out["faithfulness"]["faithfulness_score"],
                "latency_ms": out["latency_ms"],
                "trace": out["trace"],
            }
        )

    return {
        "total_cases": len(cases),
        "context_recall": round(recall_hits / max(rag_total, 1), 3),
        "guardrail_block_accuracy": round(guardrail_hits / max(guardrail_total, 1), 3),
        "avg_faithfulness": round(sum(faithfulness_scores) / max(len(faithfulness_scores), 1), 3),
        "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 2),
        "results": results,
    }


if __name__ == "__main__":
    summary = run_evaluation_suite()
    print(json.dumps(summary, indent=2))
