"""Input safety guardrails and output groundedness verification."""

import re
from typing import Any

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
    re.compile(r"bypass\s+(safety|guardrails|rules)", re.IGNORECASE),
    re.compile(r"\b(DROP\s+TABLE|rm\s+-rf|;\s*--)\b", re.IGNORECASE),
]

PII_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
}

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "into", "have", "has", "been", "what", "when", "where", "which", "how",
}


def check_input_guardrails(query: str) -> dict[str, Any]:
    """Screen incoming query for prompt injection and sensitive PII patterns."""
    cleaned = query.strip()
    if len(cleaned) < 2:
        return {"allowed": False, "reason": "Query is too short.", "category": "validation"}

    for pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return {
                "allowed": False,
                "reason": "Blocked by input guardrail: prompt injection pattern detected.",
                "category": "prompt_injection",
            }

    for pii_type, pattern in PII_PATTERNS.items():
        if pattern.search(cleaned):
            return {
                "allowed": False,
                "reason": f"Blocked by input guardrail: sensitive {pii_type.upper()} detected.",
                "category": "pii",
            }

    return {"allowed": True, "reason": "clean", "category": "safe"}


def verify_groundedness(answer: str, contexts: list[str]) -> dict[str, Any]:
    """Compute token-support faithfulness score (0.0 - 1.0) against retrieved contexts."""
    if not contexts or not answer.strip():
        return {"faithfulness_score": 0.0, "grounded": False}

    context_tokens = {
        tok
        for ctx in contexts
        for tok in re.findall(r"[a-z0-9]+", ctx.lower())
        if len(tok) > 2 and tok not in STOP_WORDS
    }
    answer_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]+", answer.lower())
        if len(tok) > 2 and tok not in STOP_WORDS
    ]
    if not answer_tokens:
        return {"faithfulness_score": 0.0, "grounded": False}

    supported = sum(1 for tok in answer_tokens if tok in context_tokens)
    score = round(supported / len(answer_tokens), 3)
    return {
        "faithfulness_score": score,
        "grounded": score >= 0.45,
    }
