import httpx
import pytest
from fastapi.testclient import TestClient

from fallback_router.app import create_app
from fallback_router.config import ProviderConfig, Settings


def provider(name: str, priority: int = 100, **kwargs) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        base_url=f"https://{name}.test/v1",
        api_key=f"{name}-secret",
        priority=priority,
        **kwargs,
    )


@pytest.fixture
def make_client():
    def factory(
        providers: list[ProviderConfig],
        handler,
        *,
        api_key: str | None = None,
        max_body_bytes: int = 2_000_000,
    ) -> TestClient:
        settings = Settings(
            providers=providers,
            providers_file=None,
            api_key=api_key,
            retry_backoff=0,
            max_body_bytes=max_body_bytes,
            _env_file=None,
        )
        return TestClient(create_app(settings, transport=httpx.MockTransport(handler)))

    return factory


def completion_payload(stream: bool = False) -> dict:
    return {
        "model": "fast",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
    }


def test_root_and_health(make_client) -> None:
    with make_client([provider("a")], lambda request: httpx.Response(200)) as client:
        assert client.get("/").json()["service"] == "ai-fallback-router"
        assert client.get("/healthz").json() == {"status": "ok"}
        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json() == {"status": "ready", "providers": 1}


def test_readyz_without_providers(make_client) -> None:
    with make_client([], lambda request: httpx.Response(200)) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503


def test_chat_completion_success(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer a-secret"
        return httpx.Response(
            200,
            json={"id": "chatcmpl-1", "choices": [{"message": {"content": "hello"}}]},
        )

    with make_client([provider("a", models={"fast": "small"})], handler) as client:
        response = client.post("/v1/chat/completions", json=completion_payload())

    assert response.status_code == 200
    assert response.json()["id"] == "chatcmpl-1"
    assert response.headers["x-fallback-provider"] == "a"
    assert response.headers["x-fallback-attempts"] == "1"
    assert response.headers["x-request-id"]


def test_chat_completion_falls_back(make_client) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "a.test":
            return httpx.Response(429)
        return httpx.Response(200, json={"id": "from-b"})

    providers = [
        provider("a", 10, max_attempts=1),
        provider("b", 20, max_attempts=1),
    ]
    with make_client(providers, handler) as client:
        response = client.post("/v1/chat/completions", json=completion_payload())

    assert response.status_code == 200
    assert response.json()["id"] == "from-b"
    assert response.headers["x-fallback-provider"] == "b"
    assert response.headers["x-fallback-attempts"] == "2"
    assert calls == ["a.test", "b.test"]


def test_chat_completion_all_fail_returns_openai_error(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with make_client([provider("a", max_attempts=1)], handler) as client:
        response = client.post("/v1/chat/completions", json=completion_payload())

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "all_providers_failed"
    assert response.json()["error"]["type"] == "upstream_error"


def test_chat_completion_without_providers(make_client) -> None:
    with make_client([], lambda request: httpx.Response(200)) as client:
        response = client.post("/v1/chat/completions", json=completion_payload())
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "no_providers"


def test_upstream_client_error_is_passed_through(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "unsupported parameter"}})

    with make_client([provider("a")], handler) as client:
        response = client.post("/v1/chat/completions", json=completion_payload())

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "unsupported parameter"
    assert response.headers["x-fallback-provider"] == "a"


@pytest.mark.parametrize(
    "body",
    [
        b"{not json",
        b"[]",
    ],
)
def test_invalid_request_bodies(make_client, body: bytes) -> None:
    with make_client([provider("a")], lambda request: httpx.Response(200)) as client:
        response = client.post(
            "/v1/chat/completions", content=body, headers={"content-type": "application/json"}
        )
    assert response.status_code == 400
    assert "error" in response.json()


def test_missing_model_is_rejected(make_client) -> None:
    with make_client([provider("a")], lambda request: httpx.Response(200)) as client:
        response = client.post("/v1/chat/completions", json={"messages": []})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "missing_model"


def test_oversized_body_is_rejected(make_client) -> None:
    with make_client(
        [provider("a")], lambda request: httpx.Response(200), max_body_bytes=20
    ) as client:
        response = client.post("/v1/chat/completions", json=completion_payload())
    assert response.status_code == 413


def test_proxy_auth_rejects_missing_and_wrong_keys(make_client) -> None:
    with make_client([provider("a")], lambda request: httpx.Response(200), api_key="top") as client:
        assert client.get("/v1/models").status_code == 401
        assert client.get("/v1/models", headers={"authorization": "Bearer nope"}).status_code == 401
        assert client.get("/v1/models", headers={"authorization": "Bearer top"}).status_code == 200
        assert client.get("/v1/models", headers={"x-api-key": "top"}).status_code == 200
        assert client.get("/healthz").status_code == 200


def test_models_lists_aliases(make_client) -> None:
    providers = [
        provider("a", models={"fast": "a-small", "smart": "a-large"}),
        provider("b", models={"fast": "b-small"}),
    ]
    with make_client(providers, lambda request: httpx.Response(200)) as client:
        response = client.get("/v1/models")

    assert response.status_code == 200
    assert response.json()["object"] == "list"
    assert [item["id"] for item in response.json()["data"]] == ["fast", "smart"]


def test_stats_endpoint(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    with make_client([provider("a")], handler) as client:
        client.post("/v1/chat/completions", json=completion_payload())
        response = client.get("/v1/stats")

    assert response.status_code == 200
    assert response.json()["providers"][0]["successes"] == 1


def test_streaming_passthrough(make_client) -> None:
    body = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    with (
        make_client([provider("a")], handler) as client,
        client.stream(
            "POST", "/v1/chat/completions", json=completion_payload(stream=True)
        ) as response,
    ):
        received = b"".join(response.iter_bytes())
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-fallback-provider"] == "a"

    assert received == body


def test_streaming_falls_back_before_first_chunk(make_client) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "a.test":
            return httpx.Response(429)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"data: [DONE]\n\n",
        )

    providers = [
        provider("a", 10, max_attempts=1),
        provider("b", 20, max_attempts=1),
    ]
    with (
        make_client(providers, handler) as client,
        client.stream(
            "POST", "/v1/chat/completions", json=completion_payload(stream=True)
        ) as response,
    ):
        assert response.headers["x-fallback-provider"] == "b"
        assert b"[DONE]" in b"".join(response.iter_bytes())


def test_streaming_all_fail(make_client) -> None:
    with make_client(
        [provider("a", max_attempts=1)],
        lambda request: httpx.Response(500),
    ) as client:
        response = client.post("/v1/chat/completions", json=completion_payload(stream=True))
    assert response.status_code == 502


def test_unknown_route_uses_openai_error_shape(make_client) -> None:
    with make_client([provider("a")], lambda request: httpx.Response(200)) as client:
        response = client.get("/nope")
    assert response.status_code == 404
    assert response.json()["error"]["message"] == "Not Found"
