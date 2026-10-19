from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from api.services.metrics import metrics_collector

router = APIRouter()


@router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics(request: Request) -> PlainTextResponse:
    """Expose live inference counters and latency histograms in Prometheus text format."""
    models = getattr(request.app.state, "models", None)
    models_loaded = models is not None
    unavailable = 1 if (models is not None and models.cls_accuracy is None) else 0
    payload = metrics_collector.render(
        models_loaded=models_loaded,
        unavailable_count=unavailable,
    )
    return PlainTextResponse(
        content=payload,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
