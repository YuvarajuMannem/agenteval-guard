"""BM25-style hybrid document retriever for AgentEval Guard."""

import math
import re
from collections import Counter
from typing import Any

DEFAULT_DOCS: list[dict[str, str]] = [
    {
        "id": "doc-rag-eval",
        "title": "Agentic RAG & Evaluation Metrics",
        "content": (
            "Agentic RAG improves over naive retrieve-then-generate pipelines by adding relevance grading, "
            "query rewriting loops, and hallucination verification. Standard evaluation metrics include "
            "Faithfulness (whether claims are grounded in retrieved context), Context Recall, and Answer Relevance."
        ),
    },
    {
        "id": "doc-langgraph",
        "title": "LangGraph State Machines & Checkpointing",
        "content": (
            "LangGraph models multi-step AI agents as directed graphs with typed state, conditional edges, "
            "and cycle support for self-correction. Built-in checkpointers persist workflow state across turns "
            "and enable human-in-the-loop interrupts before high-stakes tool calls."
        ),
    },
    {
        "id": "doc-guardrails",
        "title": "Production LLM Guardrails & Cost Control",
        "content": (
            "Production AI systems validate user inputs against prompt injection and PII leaks before invoking LLMs. "
            "Step budgets (such as max retry caps) prevent infinite agent loops, while output verifiers check "
            "citation faithfulness to prevent unsupported hallucinations."
        ),
    },
    {
        "id": "doc-redis-sse",
        "title": "Backend Event Streaming & Latency Optimization",
        "content": (
            "Real-time backend architectures use Redis Pub/Sub paired with Server-Sent Events (SSE) to push "
            "low-latency updates to clients. JWT authentication with role-based access control secures endpoints, "
            "and Docker containers standardize deployment across environments."
        ),
    },
]


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1]


class HybridRetriever:
    """BM25 keyword + exact-phrase boost retriever over indexed documents."""

    def __init__(self, docs: list[dict[str, str]] | None = None) -> None:
        self.docs: list[dict[str, str]] = list(docs or DEFAULT_DOCS)

    def add_document(self, doc_id: str, title: str, content: str) -> dict[str, str]:
        record = {"id": doc_id, "title": title.strip(), "content": content.strip()}
        self.docs.insert(0, record)
        return record

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.docs:
            return []

        doc_tokens = [_tokenize(f"{d['title']} {d['content']}") for d in self.docs]
        avgdl = sum(len(t) for t in doc_tokens) / max(len(doc_tokens), 1)
        n_docs = len(self.docs)

        df: Counter[str] = Counter()
        for tokens in doc_tokens:
            for term in set(tokens):
                df[term] += 1

        k1, b = 1.5, 0.75
        scored: list[dict[str, Any]] = []
        for doc, tokens in zip(self.docs, doc_tokens):
            tf = Counter(tokens)
            dl = len(tokens)
            bm25 = 0.0
            for term in q_tokens:
                if tf[term] == 0:
                    continue
                idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf[term] + k1 * (1 - b + b * (dl / max(avgdl, 1)))
                bm25 += idf * ((tf[term] * (k1 + 1)) / denom)

            overlap = len(set(q_tokens) & set(tokens)) / max(len(set(q_tokens)), 1)
            combined = round(bm25 + overlap, 4)
            scored.append({**doc, "score": combined, "overlap": round(overlap, 3)})

        scored.sort(key=lambda item: item["score"], reverse=True)
        return [item for item in scored[:top_k] if item["score"] > 0]


retriever = HybridRetriever()
