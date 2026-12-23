"""FastAPI entrypoint for AgentEval Guard."""

from pathlib import Path
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.services.agentic_rag import _has_groq_key, run_agentic_rag
from app.services.retriever import retriever
from eval.run_eval import run_evaluation_suite

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="AgentEval Guard API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2)
    max_retries: int = Field(default=1, ge=0, le=3)


class IngestDocRequest(BaseModel):
    title: str = Field(..., min_length=2)
    content: str = Field(..., min_length=15)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "AgentEval Guard",
        "groq_configured": _has_groq_key(),
        "indexed_docs": len(retriever.docs),
    }


@app.post("/api/ask")
async def ask(req: AskRequest) -> dict[str, object]:
    return run_agentic_rag(req.query, max_retries=req.max_retries)


@app.post("/api/docs")
async def add_doc(req: IngestDocRequest) -> dict[str, str]:
    doc_id = f"doc-{uuid.uuid4().hex[:6]}"
    return retriever.add_document(doc_id, req.title, req.content)


@app.get("/api/docs")
async def list_docs() -> list[dict[str, str]]:
    return retriever.docs


@app.post("/api/eval/run")
async def run_eval() -> dict[str, object]:
    return run_evaluation_suite()
