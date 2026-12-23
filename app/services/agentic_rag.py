"""Self-correcting LangGraph Agentic RAG workflow."""

import os
import re
import time
from typing import Any, TypedDict

from dotenv import load_dotenv

from app.services.guardrails import check_input_guardrails, verify_groundedness
from app.services.retriever import retriever

load_dotenv()

try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_groq import ChatGroq
    from langgraph.graph import END, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:  # pragma: no cover
    LANGGRAPH_AVAILABLE = False


class AgenticRAGState(TypedDict):
    original_query: str
    current_query: str
    retries: int
    blocked: bool
    block_reason: str
    retrieved_docs: list[dict[str, Any]]
    relevant_docs: list[dict[str, Any]]
    answer: str
    faithfulness: dict[str, Any]
    trace: list[str]
    mode: str


SYNONYM_EXPANSIONS = {
    "hallucination": "faithfulness groundedness citation verification",
    "loop": "self-correction retry step budget langgraph",
    "safe": "guardrails prompt injection pii validation",
    "speed": "latency optimization redis sse streaming",
    "eval": "evaluation metrics faithfulness context recall",
}


def _has_groq_key() -> bool:
    key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(key and not key.startswith("your_"))


def _rewrite_query_text(query: str) -> str:
    lower = query.lower()
    expansions = [extra for key, extra in SYNONYM_EXPANSIONS.items() if key in lower]
    if expansions:
        return f"{query} {' '.join(expansions)}"
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", query)
    return f"{cleaned} architecture evaluation metrics langgraph guardrails"


def _synthesize_answer(query: str, docs: list[dict[str, Any]]) -> tuple[str, str]:
    if not docs:
        return (
            "I could not find grounded evidence in the indexed knowledge base to answer that safely.",
            "no-evidence",
        )

    context_block = "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)
    if _has_groq_key() and LANGGRAPH_AVAILABLE:
        llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY", "").strip(),
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
            temperature=0.1,
        )
        res = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Answer strictly using the provided context. Cite sources using [doc_id]. "
                        "If the context does not contain the answer, say so clearly."
                    )
                ),
                HumanMessage(content=f"Context:\n{context_block}\n\nQuestion: {query}"),
            ]
        )
        return str(res.content).strip(), "groq-langgraph"

    # Grounded extractive synthesis when GROQ_API_KEY is not configured
    citations = " ".join(f"[{d['id']}]" for d in docs)
    snippets = " ".join(d["content"] for d in docs[:2])
    return f"{snippets} (Sources: {citations})", "demo-offline"


def run_agentic_rag(query: str, max_retries: int = 1) -> dict[str, Any]:
    """Execute guardrail -> retrieve -> grade -> rewrite loop -> generate -> verify."""
    started = time.perf_counter()
    trace: list[str] = []

    guard = check_input_guardrails(query)
    trace.append(f"guardrail:{guard['category']}")
    if not guard["allowed"]:
        return {
            "query": query,
            "rewritten_query": query,
            "retries": 0,
            "blocked": True,
            "block_reason": guard["reason"],
            "retrieved_docs": [],
            "answer": guard["reason"],
            "faithfulness": {"faithfulness_score": 1.0, "grounded": True},
            "trace": trace,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "mode": "guardrail-blocked",
        }

    if LANGGRAPH_AVAILABLE:
        def retrieve_node(state: AgenticRAGState) -> dict[str, Any]:
            docs = retriever.search(state["current_query"], top_k=3)
            return {
                "retrieved_docs": docs,
                "trace": state["trace"] + [f"retrieve(n={len(docs)})"],
            }

        def grade_node(state: AgenticRAGState) -> dict[str, Any]:
            good = [d for d in state["retrieved_docs"] if d["overlap"] >= 0.25 or d["score"] >= 0.9]
            return {
                "relevant_docs": good,
                "trace": state["trace"] + [f"grade(relevant={len(good)})"],
            }

        def rewrite_node(state: AgenticRAGState) -> dict[str, Any]:
            rewritten = _rewrite_query_text(state["current_query"])
            return {
                "current_query": rewritten,
                "retries": state["retries"] + 1,
                "trace": state["trace"] + ["rewrite_query"],
            }

        def generate_node(state: AgenticRAGState) -> dict[str, Any]:
            docs = state["relevant_docs"] or state["retrieved_docs"][:1]
            answer, mode = _synthesize_answer(state["original_query"], docs)
            faith = verify_groundedness(answer, [d["content"] for d in docs])
            return {
                "relevant_docs": docs,
                "answer": answer,
                "faithfulness": faith,
                "mode": mode,
                "trace": state["trace"] + [f"verify(faithfulness={faith['faithfulness_score']})"],
            }

        def route_after_grade(state: AgenticRAGState) -> str:
            if not state["relevant_docs"] and state["retries"] < max_retries:
                return "rewrite"
            return "generate"

        graph = StateGraph(AgenticRAGState)
        graph.add_node("retrieve", retrieve_node)
        graph.add_node("grade", grade_node)
        graph.add_node("rewrite", rewrite_node)
        graph.add_node("generate", generate_node)
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges("grade", route_after_grade, {"rewrite": "rewrite", "generate": "generate"})
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("generate", END)

        final_state = graph.compile().invoke(
            {
                "original_query": query,
                "current_query": query,
                "retries": 0,
                "blocked": False,
                "block_reason": "",
                "retrieved_docs": [],
                "relevant_docs": [],
                "answer": "",
                "faithfulness": {},
                "trace": trace,
                "mode": "demo-offline",
            }
        )
    else:
        current_query = query
        retries = 0
        docs = retriever.search(current_query, top_k=3)
        trace.append(f"retrieve(n={len(docs)})")
        relevant = [d for d in docs if d["overlap"] >= 0.25 or d["score"] >= 0.9]
        trace.append(f"grade(relevant={len(relevant)})")

        while not relevant and retries < max_retries:
            current_query = _rewrite_query_text(current_query)
            retries += 1
            trace.append("rewrite_query")
            docs = retriever.search(current_query, top_k=3)
            trace.append(f"retrieve(n={len(docs)})")
            relevant = [d for d in docs if d["overlap"] >= 0.25 or d["score"] >= 0.9]
            trace.append(f"grade(relevant={len(relevant)})")

        used_docs = relevant or docs[:1]
        answer, mode = _synthesize_answer(query, used_docs)
        faith = verify_groundedness(answer, [d["content"] for d in used_docs])
        trace.append(f"verify(faithfulness={faith['faithfulness_score']})")
        final_state = {
            "current_query": current_query,
            "retries": retries,
            "relevant_docs": used_docs,
            "answer": answer,
            "faithfulness": faith,
            "trace": trace,
            "mode": mode,
        }

    return {
        "query": query,
        "rewritten_query": final_state["current_query"],
        "retries": final_state["retries"],
        "blocked": False,
        "block_reason": "",
        "retrieved_docs": final_state["relevant_docs"],
        "answer": final_state["answer"],
        "faithfulness": final_state["faithfulness"],
        "trace": final_state["trace"],
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "mode": final_state["mode"],
    }
