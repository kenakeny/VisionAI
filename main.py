from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from api.dependencies import limiter
from api.routes import health, inference, metrics, models
from api.services.loader import load_all_models

_STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = load_all_models()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="VisionAI",
        description="Animal detection, classification, and segmentation for individual images and batches.",
        version="1.1.0",
        lifespan=lifespan,
    )

    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.include_router(health.router, tags=["Health"])
    app.include_router(metrics.router, tags=["Observability"])
    app.include_router(models.router, prefix="/api/v1", tags=["Models"])
    app.include_router(inference.router, prefix="/api/v1", tags=["Inference"])

    @app.get("/", response_class=FileResponse, include_in_schema=False)
    async def workspace():
        return FileResponse(_STATIC_DIR / "index.html", media_type="text/html")

    return app


app = create_app()
