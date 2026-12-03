"""HTTP routes for questions, health, sources, evaluation, and feedback."""

import json
from pathlib import Path

from fastapi import APIRouter

from ..pipeline import run_pipeline
from ..schemas import AnswerResult, AskRequest

router = APIRouter()
FEEDBACK_PATH = Path("feedback.jsonl")
EVAL_RESULTS = Path("eval/results")


@router.post("/ask", response_model=AnswerResult)
def ask(request: AskRequest) -> AnswerResult:
    """Answer one question through the single pipeline entry point."""

    return run_pipeline(
        request.question,
        request.config,
        metadata_filters=request.metadata_filters,
    )


@router.get("/health")
def health() -> dict:
    """Return service readiness metadata."""

    return {"status": "ok"}


@router.get("/sources")
def sources() -> dict:
    """Return the source registry location until ingestion creates records."""

    path = Path("data_sources.yaml")
    return {"path": str(path), "configured": path.exists()}


@router.get("/evaluation")
def evaluation() -> dict:
    """List available evaluation result directories."""

    if not EVAL_RESULTS.exists():
        return {"runs": []}
    return {"runs": sorted(path.name for path in EVAL_RESULTS.iterdir() if path.is_dir())}


@router.post("/feedback")
def feedback(payload: dict) -> dict:
    """Append anonymous local feedback as JSON Lines."""

    with FEEDBACK_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return {"stored": True}
