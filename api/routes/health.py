from fastapi import APIRouter, Request

from api.schemas.responses import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    loaded = (
        hasattr(request.app.state, "models")
        and request.app.state.models is not None
    )
    return HealthResponse(
        status="ok" if loaded else "loading",
        models_loaded=loaded,
    )
