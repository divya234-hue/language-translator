import asyncio
import contextlib
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import anyio.to_thread
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.logging_config import setup_logging
from app.middleware import RequestContextMiddleware
from app.routes.errors import register_exception_handlers
from app.routes.translation import router as translation_router
from app.services import translator

setup_logging()
logger = logging.getLogger("app")


@dataclass
class PreloadState:
    pending: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


async def preload_models(state: PreloadState) -> None:
    """Load PRELOAD_MODELS one by one in a worker thread.

    A model that fails is recorded by pair name only (the details are in the
    log, written by the translator) and the others still load; the process
    keeps running, and /ready reports the failure.
    """
    start = time.perf_counter()
    for pair in list(state.pending):
        try:
            await anyio.to_thread.run_sync(translator.load_model, pair)
        except Exception:
            state.failed.append(pair)
        finally:
            state.pending.remove(pair)
    logger.info(
        "preload finished",
        extra={"failed": state.failed, "preload_ms": round((time.perf_counter() - start) * 1000, 1)},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup checks decide readiness. A failed check does not crash the
    # process: /health stays up (it is alive) and /ready reports the reason,
    # so a load balancer stops sending traffic and an operator can see why.
    problems = translator.startup_problems()
    app.state.not_ready_reasons = problems
    app.state.preload = PreloadState()
    engine = get_settings().inference_engine
    if problems:
        logger.error("startup checks failed; not ready", extra={"problems": problems, "engine": engine})
    else:
        logger.info("startup checks passed", extra={"device": translator.resolve_device(), "engine": engine})
        app.state.preload.pending = list(get_settings().preload_models)
    app.state.started = True
    # Preloading runs in the background so /health answers at once; /ready
    # stays 503 until it has finished.
    task = asyncio.create_task(preload_models(app.state.preload)) if app.state.preload.pending else None
    yield
    app.state.started = False  # shutting down: stop receiving new traffic
    if task is not None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


settings = get_settings()
app = FastAPI(title="AI Language Translator API", lifespan=lifespan)
app.state.started = False
app.state.not_ready_reasons = []
app.state.preload = PreloadState()

register_exception_handlers(app)
# Order matters: the last middleware added runs first. CORS is outermost so
# even the request-ID middleware's own 500 responses carry CORS headers.
app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,  # the API uses no cookies or auth headers
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Request-ID"],
    # Let the browser's JS read these response headers (not CORS-safelisted).
    expose_headers=["Retry-After", "X-Request-ID"],
)
app.include_router(translation_router)


@app.get("/")
def read_root():
    return {"message": "AI Language Translator API is running!"}


@app.get("/health")
def health_check():
    """Liveness: the process is up and serving HTTP. Checks nothing else."""
    return {"status": "ok", "message": "Service is healthy"}


@app.get("/ready")
def readiness_check(response: Response):
    """Readiness: may this instance receive translation traffic?

    It means: startup has finished; the runtime checks passed (the engine's
    library is installed, the configured device exists, and with
    CTranslate2 every converted model is present); the models listed in
    PRELOAD_MODELS have loaded; and the app is not shutting down. Other
    models load on their first request (see loaded_models).
    """
    reasons = list(app.state.not_ready_reasons)
    if not app.state.started:
        reasons.append("application is starting or shutting down")
    preload = app.state.preload
    if preload.pending:
        reasons.append(f"loading models: {', '.join(preload.pending)}")
    if preload.failed:
        reasons.append(f"model failed to load: {', '.join(preload.failed)}")
    if reasons:
        response.status_code = 503
        return {"status": "not_ready", "reasons": reasons}
    return {
        "status": "ready",
        "engine": get_settings().inference_engine,
        "device": translator.resolve_device(),
        "loaded_models": translator.loaded_models(),
    }
