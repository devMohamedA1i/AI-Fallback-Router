"""FastAPI application exposing an OpenAI-compatible chat endpoint."""

from __future__ import annotations

import json
import secrets
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .router import (
    AllProvidersFailed,
    FallbackRouter,
    NoProvidersError,
    UpstreamClientError,
)


def _error(
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": code,
            }
        },
    )


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the proxy application.

    ``transport`` is injectable so the upstream layer can be exercised without
    network access in tests.
    """

    settings = settings or Settings()
    router = FallbackRouter(
        settings.providers,
        request_timeout=settings.request_timeout,
        retry_backoff=settings.retry_backoff,
        transport=transport,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await router.aclose()

    app = FastAPI(
        title="ai-fallback-router",
        description="OpenAI-compatible proxy with priority-based failover.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.router = router
    app.state.settings = settings

    async def require_auth(request: Request) -> None:
        if settings.api_key is None:
            return
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        if not token:
            token = request.headers.get("x-api-key", "").strip()
        if not token or not secrets.compare_digest(token, settings.api_key):
            raise HTTPException(
                status_code=401,
                detail="invalid proxy API key",
                headers={"www-authenticate": "Bearer"},
            )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        error_type = "invalid_request_error" if exc.status_code < 500 else "server_error"
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": str(exc.detail),
                    "type": error_type,
                    "param": None,
                    "code": None,
                }
            },
            headers=exc.headers,
        )

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "service": "ai-fallback-router",
            "version": "0.1.0",
            "providers": router.provider_count,
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Response:
        if router.provider_count == 0:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reason": "no providers configured"},
            )
        return JSONResponse(
            status_code=200, content={"status": "ready", "providers": router.provider_count}
        )

    @app.get("/v1/models", dependencies=[Depends(require_auth)])
    async def models() -> dict[str, Any]:
        aliases = sorted({alias for provider in router.providers for alias in provider.models})
        return {
            "object": "list",
            "data": [
                {
                    "id": alias,
                    "object": "model",
                    "created": 0,
                    "owned_by": "fallback-router",
                }
                for alias in aliases
            ],
        }

    @app.get("/v1/stats", dependencies=[Depends(require_auth)])
    async def stats() -> dict[str, Any]:
        return router.stats_snapshot()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, _: None = Depends(require_auth)) -> Response:
        raw = await request.body()
        if len(raw) > settings.max_body_bytes:
            return _error(413, "request body is too large", code="payload_too_large")
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return _error(400, "request body must be valid JSON", code="invalid_json")
        if not isinstance(payload, dict):
            return _error(400, "request body must be a JSON object", code="invalid_body")

        model = payload.get("model")
        if not isinstance(model, str) or not model.strip():
            return _error(400, "field 'model' is required", code="missing_model")

        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        response_headers = {"x-request-id": request_id}

        if payload.get("stream"):
            try:
                session = await router.open_stream(payload, request_id=request_id)
            except NoProvidersError:
                return _error(
                    503,
                    "no upstream providers are configured",
                    error_type="server_error",
                    code="no_providers",
                )
            except UpstreamClientError as exc:
                return Response(
                    content=exc.content,
                    status_code=exc.status_code,
                    media_type="application/json",
                    headers={**response_headers, "x-fallback-provider": exc.provider},
                )
            except AllProvidersFailed as exc:
                return _error(
                    502,
                    f"all upstream providers failed after {exc.attempts} attempt(s)",
                    error_type="upstream_error",
                    code="all_providers_failed",
                )

            async def relay() -> AsyncIterator[bytes]:
                try:
                    async for chunk in session.iter_bytes():
                        yield chunk
                finally:
                    await session.aclose()

            return StreamingResponse(
                relay(),
                media_type="text/event-stream",
                headers={
                    **response_headers,
                    "x-fallback-provider": session.provider,
                    "cache-control": "no-cache",
                    "x-accel-buffering": "no",
                },
            )

        try:
            result = await router.complete(payload, request_id=request_id)
        except NoProvidersError:
            return _error(
                503,
                "no upstream providers are configured",
                error_type="server_error",
                code="no_providers",
            )
        except UpstreamClientError as exc:
            return Response(
                content=exc.content,
                status_code=exc.status_code,
                media_type="application/json",
                headers={**response_headers, "x-fallback-provider": exc.provider},
            )
        except AllProvidersFailed as exc:
            return _error(
                502,
                f"all upstream providers failed after {exc.attempts} attempt(s)",
                error_type="upstream_error",
                code="all_providers_failed",
            )

        headers = {
            **response_headers,
            **result.headers,
            "x-fallback-provider": result.provider,
            "x-fallback-attempts": str(result.attempts),
        }
        return Response(
            content=result.content,
            status_code=result.status_code,
            media_type=result.headers.get("content-type", "application/json"),
            headers=headers,
        )

    return app


app = create_app()
