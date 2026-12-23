# AgentEval Guard

**AgentEval Guard** is a self-correcting **Agentic RAG** platform with **input/output safety guardrails**, **document relevance grading**, **query rewriting**, **hallucination/groundedness checking**, and an automated **evaluation benchmark suite** (`eval/`).

**Live Demo:** https://agenteval-guard.vercel.app

---

## Why I Built This (Interview Architecture)

Basic RAG (`Retrieve -> Generate`) breaks when queries are vague, retrieved chunks are noisy, or users attempt prompt injection. AgentEval Guard implements a multi-step **LangGraph** state machine with programmatic quality checks:

```text
User Query
   |
   v
[1. Input Guardrail] --(Prompt Injection / PII)--> [Blocked Safely]
   |
   v
[2. Hybrid Retriever (BM25 + Term Overlap)]
   |
   v
[3. Relevance Grader] --(Low Score & retries < 2)--> [4. Query Rewriter] --+
   |                                                                      |
   +<---------------------------------------------------------------------+
   | (Relevant Context)
   v
[5. Answer Generator (Groq / Fallback)]
   |
   v
[6. Groundedness / Citation Verifier] ---> Response + Trace + Metrics
```

---

## Tech Stack

- **Backend:** Python 3.12, FastAPI, Pydantic
- **Agent Orchestration:** LangGraph, LangChain, Groq API (`langchain-groq`)
- **Retrieval & Guardrails:** Custom BM25 + TF-IDF scorer, regex/heuristic prompt-injection & PII detector, claim-to-context groundedness scorer
- **Evaluation:** Golden 10-case benchmark suite (`eval/run_eval.py`) measuring **Faithfulness**, **Context Recall**, **Guardrail Block Rate**, and **Latency**

---

## Run Locally & Run Evaluation Benchmark

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env

# Run automated eval suite:
python eval/run_eval.py

# Run unit tests:
python -m unittest discover -s tests -v

# Start web UI & API:
uvicorn app.main:app --reload --port 8003
```

Open `http://localhost:8003`.
