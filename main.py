from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from api.dependencies import limiter
from api.routes import health, inference
from api.services.loader import load_all_models

_STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all models once at startup. Startup fails fast if weights are missing."""
    app.state.models = load_all_models()
    yield
    # Models are garbage-collected on shutdown — no explicit cleanup needed


def create_app() -> FastAPI:
    app = FastAPI(
        title="VisionAI",
        description=(
            "Multi-task animal recognition API. "
            "Supports object detection, image classification, and instance segmentation "
            "across 8 animal classes. Speed/accuracy mode routing per task."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        swagger_favicon_url="/static/favicon.svg",
    )

    # Static files (favicon, etc.)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    # Rate limiter must be registered before routes so the decorator can find it
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    app.include_router(health.router, tags=["Health"])
    app.include_router(inference.router, prefix="/api/v1", tags=["Inference"])

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def landing():
        return _LANDING_HTML

    return app


_LANDING_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VisionAI</title>
  <link rel="icon" type="image/svg+xml" href="/static/favicon.svg" />
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 2rem;
    }

    .card {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 16px;
      padding: 3rem 3.5rem;
      max-width: 640px;
      width: 100%;
      text-align: center;
    }

    .logo {
      width: 100%;
      max-width: 360px;
      height: auto;
      margin: 0 auto 1.5rem;
      display: block;
      border-radius: 10px;
    }

    .tagline {
      margin-top: 0.5rem;
      color: #94a3b8;
      font-size: 1rem;
      letter-spacing: 0.5px;
      text-transform: uppercase;
      font-weight: 500;
    }

    .divider {
      border: none;
      border-top: 1px solid #334155;
      margin: 2rem 0;
    }

    .tasks {
      display: flex;
      justify-content: center;
      gap: 1rem;
      flex-wrap: wrap;
      margin-bottom: 2rem;
    }

    .badge {
      background: #0f172a;
      border: 1px solid #38bdf8;
      color: #38bdf8;
      border-radius: 999px;
      padding: 0.3rem 0.9rem;
      font-size: 0.8rem;
      font-weight: 600;
      letter-spacing: 0.4px;
      text-transform: uppercase;
    }

    .links {
      display: flex;
      gap: 1rem;
      justify-content: center;
      flex-wrap: wrap;
    }

    a.btn {
      display: inline-block;
      padding: 0.65rem 1.5rem;
      border-radius: 8px;
      font-size: 0.9rem;
      font-weight: 600;
      text-decoration: none;
      transition: opacity 0.15s;
    }
    a.btn:hover { opacity: 0.85; }

    .btn-primary {
      background: #38bdf8;
      color: #0f172a;
    }

    .btn-secondary {
      background: transparent;
      border: 1px solid #475569;
      color: #cbd5e1;
    }

    .endpoint {
      margin-top: 2rem;
      background: #0f172a;
      border-radius: 8px;
      padding: 1rem 1.25rem;
      text-align: left;
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 0.82rem;
      color: #94a3b8;
      line-height: 1.8;
    }

    .method { color: #34d399; font-weight: 700; }
    .path   { color: #e2e8f0; }
    .dim    { color: #475569; }

    footer {
      margin-top: 2rem;
      color: #475569;
      font-size: 0.78rem;
    }
  </style>
</head>
<body>
  <div class="card">
    <img class="logo" src="/static/Logo.png" alt="VisionAI" />
    <p class="tagline">Seeing the world. Intelligently.</p>

    <hr class="divider" />

    <div class="tasks">
      <span class="badge">Detect</span>
      <span class="badge">Classify</span>
      <span class="badge">Segment</span>
    </div>

    <div class="links">
      <a class="btn btn-primary" href="/docs">Swagger UI</a>
      <a class="btn btn-secondary" href="/redoc">ReDoc</a>
      <a class="btn btn-secondary" href="/health">Health</a>
    </div>

    <div class="endpoint">
      <div><span class="dim">POST</span> <span class="path">/api/v1/predict</span></div>
      <div class="dim" style="margin-top:0.4rem">
        task &nbsp;= detect | classify | segment<br/>
        mode &nbsp;= speed &nbsp;| accuracy<br/>
        file &nbsp;= image (JPG / PNG / WEBP)
      </div>
    </div>
  </div>

  <footer>VisionAI v1.0.0 &nbsp;&middot;&nbsp; Rate limited: 30 req/min per IP</footer>
</body>
</html>"""


app = create_app()
