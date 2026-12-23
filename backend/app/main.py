import logging
from contextlib import asynccontextmanager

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup checks decide readiness. A failed check does not crash the
    # process: /health stays up (it is alive) and /ready reports the reason,
    # so a load balancer stops sending traffic and an operator can see why.
    problems = translator.runtime_problems()
    app.state.not_ready_reasons = problems
    if problems:
        logger.error("startup checks failed; not ready", extra={"problems": problems})
    else:
        logger.info("startup checks passed", extra={"device": translator.resolve_device()})
    app.state.started = True
    yield
    app.state.started = False  # shutting down: stop receiving new traffic


settings = get_settings()
app = FastAPI(title="AI Language Translator API", lifespan=lifespan)
app.state.started = False
app.state.not_ready_reasons = []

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

    Models load lazily on the first request for each pair, so "ready" does
    not mean models are in memory (see loaded_models). It means startup has
    finished, the runtime checks passed (torch can load the weights, the
    configured device exists) and the app is not shutting down.
    """
    reasons = list(app.state.not_ready_reasons)
    if not app.state.started:
        reasons.append("application is starting or shutting down")
    if reasons:
        response.status_code = 503
        return {"status": "not_ready", "reasons": reasons}
    return {
        "status": "ready",
        "device": translator.resolve_device(),
        "loaded_models": translator.loaded_models(),
    }
