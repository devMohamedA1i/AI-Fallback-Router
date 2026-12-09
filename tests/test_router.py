import json
import time

import httpx
import pytest

from fallback_router.config import ProviderConfig
from fallback_router.router import (
    AllProvidersFailed,
    FallbackRouter,
    NoProvidersError,
    UpstreamClientError,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def no_sleep(_: float) -> None:
    return None


def provider(name: str, priority: int = 100, **kwargs) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        base_url=f"https://{name}.test/v1",
        api_key=f"{name}-secret",
        priority=priority,
        **kwargs,
    )


@pytest.fixture
async def make_router():
    routers: list[FallbackRouter] = []

    def factory(
        providers: list[ProviderConfig],
        handler,
        *,
        clock=None,
        backoff: float = 0.0,
    ) -> FallbackRouter:
        router = FallbackRouter(
            providers,
            transport=httpx.MockTransport(handler),
            retry_backoff=backoff,
            clock=clock or time.monotonic,
            sleep=no_sleep,
        )
        routers.append(router)
        return router

    yield factory
    for router in routers:
        await router.aclose()


def sse_body(*chunks: str) -> bytes:
    return "".join(f"data: {chunk}\n\n" for chunk in chunks).encode()


async def test_returns_first_provider_on_success(make_router) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b'{"id":"chatcmpl-1"}',
            headers={"content-type": "application/json", "x-request-id": "upstream-1"},
        )

    router = make_router([provider("primary")], handler)
    result = await router.complete({"model": "m", "messages": []})

    assert result.provider == "primary"
    assert result.status_code == 200
    assert result.content == b'{"id":"chatcmpl-1"}'
    assert result.headers["x-request-id"] == "upstream-1"
    assert result.attempts == 1


async def test_falls_back_across_429_and_500(make_router) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "a.test":
            return httpx.Response(429, json={"error": "slow down"})
        if request.url.host == "b.test":
            return httpx.Response(503, json={"error": "cold"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    providers = [
        provider("a", 10, max_attempts=1),
        provider("b", 20, max_attempts=1),
        provider("c", 30, max_attempts=1),
    ]
    router = make_router(providers, handler)
    result = await router.complete({"model": "m", "messages": []})

    assert result.provider == "c"
    assert result.attempts == 3
    assert calls == ["a.test", "b.test", "c.test"]


async def test_retries_same_provider_before_switching(make_router) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if len(calls) == 1:
            return httpx.Response(500)
        return httpx.Response(200, json={"ok": True})

    router = make_router([provider("a", max_attempts=2)], handler)
    result = await router.complete({"model": "m", "messages": []})

    assert result.provider == "a"
    assert result.attempts == 2
    assert calls == ["a.test", "a.test"]


async def test_transport_errors_trigger_failover(make_router) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "a.test":
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={"ok": True})

    router = make_router(
        [provider("a", 10, max_attempts=1), provider("b", 20, max_attempts=1)], handler
    )
    result = await router.complete({"model": "m", "messages": []})
    assert result.provider == "b"


async def test_all_providers_failing_raises(make_router) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    router = make_router([provider("a", max_attempts=1), provider("b", max_attempts=1)], handler)
    with pytest.raises(AllProvidersFailed) as excinfo:
        await router.complete({"model": "m", "messages": []})

    assert excinfo.value.attempts == 2
    assert excinfo.value.last_status == 500


async def test_provider_auth_failure_switches_without_retry(make_router) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "a.test":
            return httpx.Response(401)
        return httpx.Response(200, json={"ok": True})

    router = make_router(
        [provider("a", 10, max_attempts=3), provider("b", 20, max_attempts=1)], handler
    )
    result = await router.complete({"model": "m", "messages": []})

    assert result.provider == "b"
    assert calls == ["a.test", "b.test"]


async def test_client_error_is_not_retried_or_failed_over(make_router) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(400, json={"error": {"message": "bad model"}})

    router = make_router(
        [provider("a", 10, max_attempts=2), provider("b", 20, max_attempts=1)], handler
    )
    with pytest.raises(UpstreamClientError) as excinfo:
        await router.complete({"model": "m", "messages": []})

    assert excinfo.value.status_code == 400
    assert calls == ["a.test"]


async def test_model_alias_and_headers_are_applied(make_router) -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        captured["authorization"] = request.headers["authorization"]
        captured["team"] = request.headers["x-team"]
        return httpx.Response(200, json={"ok": True})

    p = provider(
        "a",
        models={"fast": "upstream-small"},
        extra_headers={"x-team": "platform"},
    )
    router = make_router([p], handler)
    payload = {"model": "fast", "messages": [], "temperature": 0.2}
    await router.complete(payload)

    assert captured["body"] == {
        "model": "upstream-small",
        "messages": [],
        "temperature": 0.2,
    }
    assert captured["authorization"] == "Bearer a-secret"
    assert captured["team"] == "platform"
    assert payload["model"] == "fast"


async def test_request_id_is_forwarded(make_router) -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request_id"] = request.headers["x-request-id"]
        return httpx.Response(200, json={"ok": True})

    router = make_router([provider("a")], handler)
    await router.complete({"model": "m", "messages": []}, request_id="req-123")
    assert captured["request_id"] == "req-123"


async def test_cooldown_skips_failed_provider_until_it_expires(make_router) -> None:
    clock = FakeClock()
    calls: list[str] = []
    a_status = 500

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal a_status
        calls.append(request.url.host)
        if request.url.host == "a.test":
            return httpx.Response(a_status)
        return httpx.Response(200, json={"ok": True})

    router = make_router(
        [
            provider("a", 10, max_attempts=1, cooldown_seconds=30),
            provider("b", 20, max_attempts=1, cooldown_seconds=30),
        ],
        handler,
        clock=clock,
    )

    assert (await router.complete({"model": "m", "messages": []})).provider == "b"
    assert calls == ["a.test", "b.test"]

    assert (await router.complete({"model": "m", "messages": []})).provider == "b"
    assert calls == ["a.test", "b.test", "b.test"]

    a_status = 200
    clock.advance(31)
    assert (await router.complete({"model": "m", "messages": []})).provider == "a"
    assert calls[-1] == "a.test"


async def test_all_cooling_providers_fail_open(make_router) -> None:
    clock = FakeClock()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(500)
        return httpx.Response(200, json={"ok": True})

    router = make_router(
        [provider("only", max_attempts=1, cooldown_seconds=30)], handler, clock=clock
    )
    with pytest.raises(AllProvidersFailed):
        await router.complete({"model": "m", "messages": []})

    assert (await router.complete({"model": "m", "messages": []})).provider == "only"
    assert calls == 2


async def test_no_providers_raises(make_router) -> None:
    router = make_router([], lambda request: httpx.Response(200))
    with pytest.raises(NoProvidersError):
        await router.complete({"model": "m", "messages": []})


async def test_stats_snapshot(make_router) -> None:
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "a.test":
            return httpx.Response(500)
        return httpx.Response(200, json={"ok": True})

    router = make_router(
        [
            provider("a", 10, max_attempts=1, cooldown_seconds=45),
            provider("b", 20, max_attempts=1),
        ],
        handler,
        clock=clock,
    )
    await router.complete({"model": "m", "messages": []})
    snapshot = router.stats_snapshot()

    assert snapshot["configured"] == 2
    a, b = snapshot["providers"]
    assert a["requests"] == 1
    assert a["failures"] == 1
    assert a["cooldowns_opened"] == 1
    assert a["cooldown_remaining_seconds"] == 45
    assert b["successes"] == 1


async def test_stream_returns_session(make_router) -> None:
    body = sse_body('{"choices":[{"delta":{"content":"he"}}]}', "[DONE]")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    router = make_router([provider("a")], handler)
    session = await router.open_stream({"model": "m", "messages": []})
    chunks = [chunk async for chunk in session.iter_bytes()]
    await session.aclose()

    assert session.provider == "a"
    assert b"".join(chunks) == body


async def test_stream_falls_back_before_first_chunk(make_router) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "a.test":
            return httpx.Response(429)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse_body("[DONE]")
        )

    router = make_router(
        [provider("a", 10, max_attempts=1), provider("b", 20, max_attempts=1)], handler
    )
    session = await router.open_stream({"model": "m", "messages": []})
    assert session.provider == "b"
    assert [chunk async for chunk in session.iter_bytes()]
    await session.aclose()
    assert calls == ["a.test", "b.test"]


async def test_stream_retries_transient_error(make_router) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(500)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse_body("[DONE]")
        )

    router = make_router([provider("a", max_attempts=2)], handler)
    session = await router.open_stream({"model": "m", "messages": []})
    assert session.provider == "a"
    assert calls == 2
    await session.aclose()


async def test_stream_client_error_raises(make_router) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad"})

    router = make_router([provider("a")], handler)
    with pytest.raises(UpstreamClientError) as excinfo:
        await router.open_stream({"model": "m", "messages": []})
    assert excinfo.value.status_code == 400


async def test_stream_all_fail_raises(make_router) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    router = make_router([provider("a", max_attempts=1), provider("b", max_attempts=1)], handler)
    with pytest.raises(AllProvidersFailed):
        await router.open_stream({"model": "m", "messages": []})


async def test_stream_close_is_idempotent(make_router) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse_body("[DONE]")
        )

    router = make_router([provider("a")], handler)
    session = await router.open_stream({"model": "m", "messages": []})
    await session.aclose()
    await session.aclose()
