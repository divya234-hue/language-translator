"""Maps domain exceptions to HTTP responses. The only place status codes for
service errors are decided. Responses contain only the exception's
public_message, never internal details."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.exceptions import (
    IncompatibleRuntimeError,
    InferenceError,
    InvalidLanguagePairError,
    ModelUnavailableError,
    TranslatorError,
)
from app.routes.rate_limit import RateLimitExceeded

logger = logging.getLogger("app.errors")

_STATUS_CODES = {
    InvalidLanguagePairError: 400,
    ModelUnavailableError: 503,
    IncompatibleRuntimeError: 503,
    InferenceError: 500,
}


def status_for(exc: TranslatorError) -> int:
    for exc_type, status in _STATUS_CODES.items():
        if isinstance(exc, exc_type):
            return status
    return 500


async def translator_error_handler(request: Request, exc: TranslatorError) -> JSONResponse:
    status = status_for(exc)
    logger.log(
        logging.ERROR if status >= 500 else logging.INFO,
        "request failed",
        extra={"error_type": type(exc).__name__, "status_code": status},
    )
    return JSONResponse(status_code=status, content={"detail": exc.public_message})


async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    logger.info("rate limit exceeded", extra={"retry_after_s": exc.retry_after_seconds})
    return JSONResponse(
        status_code=429,
        content={"detail": f"Too many requests. Please try again in {exc.retry_after_seconds} seconds."},
        headers={"Retry-After": str(exc.retry_after_seconds)},
    )


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default echoes the submitted value ("input") back, which can be
    # the whole text. Keep only where and what went wrong.
    errors = [
        {"loc": list(err.get("loc", [])), "msg": err.get("msg", "Invalid value"), "type": err.get("type", "")}
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(TranslatorError, translator_error_handler)
    app.add_exception_handler(RateLimitExceeded, rate_limit_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
