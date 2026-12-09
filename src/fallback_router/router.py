"""Provider selection, retries, and upstream streaming."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from .config import ProviderConfig

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({429, *range(500, 600)})
PROVIDER_AUTH_STATUS = frozenset({401, 403})
FORWARDED_RESPONSE_HEADERS = ("content-type", "x-request-id", "openai-processing-ms")


class RouterError(RuntimeError):
    """Base class for routing failures."""


class NoProvidersError(RouterError):
    """Raised when the proxy has no configured upstreams."""


class AllProvidersFailed(RouterError):
    """Raised after every upstream attempt has failed."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int = 0,
        last_status: int | None = None,
        last_error: str | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_status = last_status
        self.last_error = last_error


class UpstreamClientError(RouterError):
    """A non-retryable 4xx response that should be returned to the caller."""

    def __init__(self, status_code: int, content: bytes, provider: str) -> None:
        super().__init__(f"upstream {provider} returned HTTP {status_code}")
        self.status_code = status_code
        self.content = content
        self.provider = provider


@dataclass(slots=True)
class ProviderStats:
    requests: int = 0
    successes: int = 0
    failures: int = 0
    cooldowns_opened: int = 0


@dataclass(slots=True)
class UpstreamResult:
    provider: str
    status_code: int
    content: bytes
    headers: dict[str, str]
    attempts: int


class StreamSession:
    """An open upstream SSE response owned by the caller."""

    def __init__(self, provider: str, response: httpx.Response, context: Any) -> None:
        self.provider = provider
        self.response = response
        self._context = context
        self._closed = False

    async def iter_bytes(self) -> AsyncIterator[bytes]:
        async for chunk in self.response.aiter_bytes():
            if chunk:
                yield chunk

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._context.__aexit__(None, None, None)
        except Exception:  # pragma: no cover - cleanup must never mask a response
            logger.debug("error while closing upstream stream", exc_info=True)


class FallbackRouter:
    """Route OpenAI-compatible requests over a priority-ordered provider list.

    Providers are tried in ascending ``priority`` order. A provider is retried on
    429, 5xx, and transport errors. A provider whose attempts are exhausted is
    placed in cooldown so subsequent requests skip it. If every provider is in
    cooldown the router fails open and tries them anyway rather than dropping
    traffic.
    """

    def __init__(
        self,
        providers: list[ProviderConfig],
        *,
        request_timeout: float = 120.0,
        retry_backoff: float = 0.25,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._providers = sorted(providers, key=lambda item: (item.priority, item.name))
        self._stats = {provider.name: ProviderStats() for provider in self._providers}
        self._cooldowns: dict[str, float] = {}
        self._request_timeout = request_timeout
        self._retry_backoff = retry_backoff
        self._clock = clock
        self._sleep = sleep
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(request_timeout),
            transport=transport,
        )

    @property
    def providers(self) -> tuple[ProviderConfig, ...]:
        return tuple(self._providers)

    @property
    def provider_count(self) -> int:
        return len(self._providers)

    async def aclose(self) -> None:
        await self._client.aclose()

    def stats_snapshot(self) -> dict[str, Any]:
        now = self._clock()
        providers: list[dict[str, Any]] = []
        for provider in self._providers:
            stats = self._stats[provider.name]
            remaining = max(0.0, self._cooldowns.get(provider.name, 0.0) - now)
            providers.append(
                {
                    "name": provider.name,
                    "priority": provider.priority,
                    "requests": stats.requests,
                    "successes": stats.successes,
                    "failures": stats.failures,
                    "cooldowns_opened": stats.cooldowns_opened,
                    "cooldown_remaining_seconds": round(remaining, 3),
                }
            )
        return {"configured": len(self._providers), "providers": providers}

    def _select_providers(self) -> list[ProviderConfig]:
        now = self._clock()
        available = [
            provider
            for provider in self._providers
            if self._cooldowns.get(provider.name, 0.0) <= now
        ]
        if available:
            return available
        if self._providers:
            # All upstreams are cooling down. Serving a degraded attempt beats
            # returning an immediate failure.
            self._cooldowns.clear()
        return list(self._providers)

    def _open_cooldown(self, provider: ProviderConfig) -> None:
        if provider.cooldown_seconds <= 0:
            return
        self._cooldowns[provider.name] = self._clock() + provider.cooldown_seconds
        self._stats[provider.name].cooldowns_opened += 1
        logger.warning(
            "provider %s cooling down for %.0fs", provider.name, provider.cooldown_seconds
        )

    def _prepare_payload(self, provider: ProviderConfig, payload: dict[str, Any]) -> dict[str, Any]:
        body = dict(payload)
        model = body.get("model")
        if isinstance(model, str):
            body["model"] = provider.models.get(model, model)
        return body

    def _headers(self, provider: ProviderConfig, request_id: str | None = None) -> dict[str, str]:
        headers = {"content-type": "application/json", "accept": "application/json"}
        if provider.api_key:
            headers["authorization"] = f"Bearer {provider.api_key}"
        headers.update(provider.extra_headers)
        if request_id:
            headers.setdefault("x-request-id", request_id)
        return headers

    def _endpoint(self, provider: ProviderConfig) -> str:
        return f"{provider.base_url}/chat/completions"

    def _collect_headers(self, response: httpx.Response) -> dict[str, str]:
        return {
            name: response.headers[name]
            for name in FORWARDED_RESPONSE_HEADERS
            if name in response.headers
        }

    def _backoff(self, attempt: int) -> float:
        return min(self._retry_backoff * (2 ** (attempt - 1)), 5.0)

    async def complete(
        self, payload: dict[str, Any], *, request_id: str | None = None
    ) -> UpstreamResult:
        """Return the first successful non-streaming upstream response."""

        providers = self._select_providers()
        if not providers:
            raise NoProvidersError("no providers are configured")

        attempts = 0
        last_status: int | None = None
        last_error: str | None = None

        for provider in providers:
            body = self._prepare_payload(provider, payload)
            stats = self._stats[provider.name]
            provider_exhausted = False

            for attempt in range(1, provider.max_attempts + 1):
                attempts += 1
                stats.requests += 1
                try:
                    response = await self._client.post(
                        self._endpoint(provider),
                        json=body,
                        headers=self._headers(provider, request_id),
                        timeout=provider.timeout,
                    )
                except httpx.HTTPError as exc:
                    stats.failures += 1
                    last_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("provider %s transport error: %s", provider.name, last_error)
                else:
                    if response.status_code in PROVIDER_AUTH_STATUS:
                        stats.failures += 1
                        last_status = response.status_code
                        last_error = f"upstream returned HTTP {response.status_code}"
                        logger.warning("provider %s rejected credentials", provider.name)
                        provider_exhausted = True
                        break
                    if response.status_code in RETRYABLE_STATUS:
                        stats.failures += 1
                        last_status = response.status_code
                        last_error = f"upstream returned HTTP {response.status_code}"
                        logger.warning(
                            "provider %s returned HTTP %s", provider.name, response.status_code
                        )
                    elif response.status_code >= 400:
                        # Client errors (bad payload, missing model) will fail on
                        # every provider, so return them without falling through.
                        raise UpstreamClientError(
                            response.status_code, response.content, provider.name
                        )
                    else:
                        stats.successes += 1
                        logger.info(
                            "request served by provider %s after %d attempt(s)",
                            provider.name,
                            attempts,
                        )
                        return UpstreamResult(
                            provider=provider.name,
                            status_code=response.status_code,
                            content=response.content,
                            headers=self._collect_headers(response),
                            attempts=attempts,
                        )

                if attempt < provider.max_attempts:
                    await self._sleep(self._backoff(attempt))

            if not provider_exhausted:
                self._open_cooldown(provider)

        raise AllProvidersFailed(
            "all upstream providers failed",
            attempts=attempts,
            last_status=last_status,
            last_error=last_error,
        )

    async def open_stream(
        self, payload: dict[str, Any], *, request_id: str | None = None
    ) -> StreamSession:
        """Open a streaming response, failing over before any bytes are sent."""

        providers = self._select_providers()
        if not providers:
            raise NoProvidersError("no providers are configured")

        body = {**payload, "stream": True}
        attempts = 0
        last_status: int | None = None
        last_error: str | None = None

        for provider in providers:
            provider_body = self._prepare_payload(provider, body)
            stats = self._stats[provider.name]
            provider_exhausted = False

            for attempt in range(1, provider.max_attempts + 1):
                attempts += 1
                stats.requests += 1
                context = self._client.stream(
                    "POST",
                    self._endpoint(provider),
                    json=provider_body,
                    headers=self._headers(provider, request_id),
                    timeout=provider.timeout,
                )
                try:
                    response = await context.__aenter__()
                except httpx.HTTPError as exc:
                    stats.failures += 1
                    last_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("provider %s stream error: %s", provider.name, last_error)
                    if attempt < provider.max_attempts:
                        await self._sleep(self._backoff(attempt))
                    continue

                if response.status_code in RETRYABLE_STATUS:
                    stats.failures += 1
                    last_status = response.status_code
                    last_error = f"upstream returned HTTP {response.status_code}"
                    try:
                        await response.aread()
                    finally:
                        await context.__aexit__(None, None, None)
                    logger.warning(
                        "provider %s stream returned HTTP %s", provider.name, response.status_code
                    )
                    if attempt < provider.max_attempts:
                        await self._sleep(self._backoff(attempt))
                    continue

                if response.status_code in PROVIDER_AUTH_STATUS:
                    stats.failures += 1
                    last_status = response.status_code
                    last_error = f"upstream returned HTTP {response.status_code}"
                    try:
                        await response.aread()
                    finally:
                        await context.__aexit__(None, None, None)
                    logger.warning("provider %s rejected credentials", provider.name)
                    provider_exhausted = True
                    break

                if response.status_code >= 400:
                    try:
                        content = await response.aread()
                    finally:
                        await context.__aexit__(None, None, None)
                    raise UpstreamClientError(response.status_code, content, provider.name)

                stats.successes += 1
                logger.info(
                    "stream served by provider %s after %d attempt(s)", provider.name, attempts
                )
                return StreamSession(provider.name, response, context)

            if not provider_exhausted:
                self._open_cooldown(provider)

        raise AllProvidersFailed(
            "all upstream providers failed",
            attempts=attempts,
            last_status=last_status,
            last_error=last_error,
        )
