"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from .app import create_app
from .config import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fallback-router",
        description="Run an OpenAI-compatible proxy with provider failover.",
    )
    parser.add_argument("--providers", type=Path, help="path to a providers JSON file")
    parser.add_argument("--host", default=None, help="bind address (default: ROUTER_HOST)")
    parser.add_argument("--port", type=int, default=None, help="bind port (default: ROUTER_PORT)")
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["critical", "error", "warning", "info", "debug", "trace"],
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict[str, object] = {}
    if args.providers is not None:
        overrides["providers_file"] = args.providers
    if args.host is not None:
        overrides["host"] = args.host
    if args.port is not None:
        overrides["port"] = args.port
    if args.log_level is not None:
        overrides["log_level"] = args.log_level

    settings = Settings(**overrides)
    if not settings.providers:
        raise SystemExit("no providers configured; set ROUTER_PROVIDERS_FILE or ROUTER_PROVIDERS")
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
