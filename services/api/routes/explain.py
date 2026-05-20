"""RAG-powered clinical explanation endpoints."""

from fastapi import APIRouter
from services.api.schemas import ExplainRequest, ExplainResponse
from services.rag.chain import get_explain_chain

router = APIRouter(prefix="/explain", tags=["Explainability"])


@router.post("/", response_model=ExplainResponse)
def explain_prediction(req: ExplainRequest):
    """Generate a clinical explanation for an ECG classification using RAG."""
    chain = get_explain_chain()
    result = chain.explain(
        prediction=req.prediction,
        bpm=req.bpm,
        confidence=req.confidence,
        patient_context=req.patient_context,
    )
    return ExplainResponse(
        explanation=result["explanation"],
        clinical_context=result["clinical_context"],
        sources=result["sources"],
        recommendations=result["recommendations"],
    )
