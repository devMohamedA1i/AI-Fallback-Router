# ai-fallback-router

An OpenAI-compatible proxy that spreads requests across a priority list of LLM
providers and fails over automatically when a tier is rate-limited, unhealthy, or
unreachable. Point any OpenAI SDK at it and keep a single base URL.

Built in Python for local AI, LLM, and RAG engineering workflows—designed to run offline with deterministic tests and zero paid API dependencies.

## The problem

Free inference tiers and self-hosted model servers fail in different ways: a 429
during peak hours, a 502 while a GPU box warms up, or a connection that times out
before the first token. OpenAI SDKs do not retry across providers. Client code
ends up with custom retry logic, duplicated keys, and no visibility into which
tier actually served a request.

This proxy owns that complexity. It rewrites model aliases per provider, retries
transient failures, opens a cooldown for unhealthy providers, and streams tokens
back without buffering. Requests fall through to the next tier only when it is
safe to do so.

## Quickstart

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Configure providers
cp .env.example .env
cp examples/providers.json providers.json
# edit providers.json and export the provider API keys

# 3. Run
ROUTER_PROVIDERS_FILE=providers.json ROUTER_API_KEY=local-dev fallback-router
```

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer local-dev" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "fast",
    "messages": [{"role": "user", "content": "Explain WAL mode in one sentence."}]
  }'
```

The response carries `x-fallback-provider` (which upstream answered) and
`x-fallback-attempts` (how many attempts it took).

## Provider configuration

Providers are ordered by `priority` (lowest first). A provider entry looks like:

```json
{
  "name": "groq",
  "base_url": "https://api.groq.com/openai/v1",
  "api_key_env": "GROQ_API_KEY",
  "priority": 10,
  "timeout": 60,
  "max_attempts": 2,
  "cooldown_seconds": 30,
  "models": {"fast": "llama-3.1-8b-instant"},
  "extra_headers": {"X-Title": "my-app"}
}
```

| Field | Default | Purpose |
| --- | --- | --- |
| `base_url` | required | OpenAI-compatible root, with or without `/v1` |
| `api_key` / `api_key_env` | none | Upstream credential; the `_env` form keeps keys out of files |
| `models` | `{}` | Request alias to upstream model ID mapping |
| `priority` | `100` | Lower numbers are tried first |
| `timeout` | `60` | Per-request timeout in seconds |
| `max_attempts` | `2` | Attempts against this provider before moving on |
| `cooldown_seconds` | `30` | How long to skip a provider after its attempts are exhausted |
| `extra_headers` | `{}` | Headers such as OpenRouter's ranking headers |

Runtime settings use the `ROUTER_` prefix: `ROUTER_PROVIDERS` (inline JSON),
`ROUTER_PROVIDERS_FILE`, `ROUTER_API_KEY` (optional client auth),
`ROUTER_REQUEST_TIMEOUT`, `ROUTER_RETRY_BACKOFF`, `ROUTER_MAX_BODY_BYTES`,
`ROUTER_HOST`, and `ROUTER_PORT`.

### Failover rules

- **Retry the same provider** on 429, any 5xx, and transport errors, up to
  `max_attempts`, with exponential backoff.
- **Move to the next provider** when attempts are exhausted, or immediately on
  401/403 because the credential is provider-specific.
- **Return 4xx client errors** (bad payload, unknown model) as-is. They would
  fail on every tier and retrying wastes latency.
- **Open a cooldown** after a provider is exhausted. Healthy providers are
  preferred. If every provider is cooling down the router fails open and tries
  them anyway rather than dropping traffic.
- **Streaming** fails over only before the first byte is emitted. Once tokens
  have reached the client the connection is never silently switched.

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | Streaming and non-streaming chat, OpenAI schema |
| `GET` | `/v1/models` | Aliases declared in provider `models` maps |
| `GET` | `/v1/stats` | Per-provider requests, failures, and cooldown state |
| `GET` | `/healthz` | Liveness; always cheap |
| `GET` | `/readyz` | Readiness; 503 when no providers are configured |

When `ROUTER_API_KEY` is set, every `/v1/*` route requires
`Authorization: Bearer <key>` or `X-API-Key: <key>`.

## Architecture

```text
client
  |
  v
FastAPI  -->  FallbackRouter  -->  provider A (priority 10)
                   |                    | 429 / 5xx / timeout
                   |                    v
                   |               provider B (priority 20)
                   |                    | success
                   v                    v
              stats + cooldown     response / SSE relay
```

- `config.py` loads and validates providers from JSON or environment variables.
- `router.py` owns ordering, retries, cooldowns, alias rewriting, and streaming.
- `app.py` exposes the HTTP surface, client auth, body limits, and OpenAI-shaped
  errors. The upstream transport is injectable for tests.
- `cli.py` starts Uvicorn with the same settings the app uses.

## Docker

```bash
docker build -t ai-fallback-router .
docker run --rm -p 8080:8080 \
  -e ROUTER_API_KEY=local-dev \
  -e ROUTER_PROVIDERS_FILE=/config/providers.json \
  -v "$PWD/providers.json:/config/providers.json:ro" \
  -e GROQ_API_KEY \
  ai-fallback-router
```

The image runs as an unprivileged user and exposes a health check against
`/healthz`.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest -q
```

The suite uses `httpx.MockTransport`, so it never calls a real provider. It
covers retries, cooldowns, fail-open behaviour, alias rewriting, auth, streaming
failover, request limits, and the CLI.

## License

Apache-2.0. See [LICENSE](LICENSE).
