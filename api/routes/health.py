from fastapi import APIRouter, Request

from api.schemas.responses import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    models = getattr(request.app.state, "models", None)
    if models is None:
        return HealthResponse(status="loading", models_loaded=False)
    unavailable = ["cls_accuracy"] if models.cls_accuracy is None else []
    return HealthResponse(status="ok", models_loaded=True, models_unavailable=unavailable)
