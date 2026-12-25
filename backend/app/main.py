import app.core.native  # noqa: F401,I001 - must load PyTorch before NumPy/pandas (Windows)
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

import asyncio
import logging
import os

from fastapi import Request

from app.api import admin, auth, chat, dashboard, health, memory, reports, support, twin, predict, research
from app.core.config import get_settings

from app.core.rate_limit import limiter


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        # Load the guideline index in the background so startup is not blocked.
        from app.services.knowledge_retrieval import warm_up

        asyncio.get_running_loop().run_in_executor(None, warm_up)
    yield


settings = get_settings()
app = FastAPI(title="EvoTwin", version="0.1.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix=settings.api_prefix)
app.include_router(chat.router, prefix=settings.api_prefix)
app.include_router(health.router, prefix=settings.api_prefix)
app.include_router(memory.router, prefix=settings.api_prefix)
app.include_router(reports.router, prefix=settings.api_prefix)
app.include_router(twin.router, prefix=settings.api_prefix)
app.include_router(dashboard.router, prefix=settings.api_prefix)
app.include_router(predict.router, prefix=settings.api_prefix)
app.include_router(research.router, prefix=settings.api_prefix)
app.include_router(admin.router, prefix=settings.api_prefix)
app.include_router(support.router, prefix=settings.api_prefix)


@app.middleware("http")
async def record_unhandled_errors(request: Request, call_next):
    """Log unexpected server errors for the support team (no request bodies are stored)."""
    try:
        return await call_next(request)
    except Exception as exc:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        try:
            from app.services.audit import record_system_event

            await record_system_event("error", "api", f"{type(exc).__name__} on {request.method} {request.url.path}")
        except Exception:
            pass
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "EvoTwin"}


@app.get("/api/health")
async def api_health_check():
    return {"status": "ok", "service": "EvoTwin API"}


@app.exception_handler(404)
async def not_found_handler(_, __):
    return JSONResponse(status_code=404, content={"detail": "Not found"})
