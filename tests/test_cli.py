import pytest

from fallback_router.cli import build_parser, main


def test_parser_accepts_provider_file() -> None:
    args = build_parser().parse_args(
        ["--providers", "providers.json", "--host", "127.0.0.1", "--port", "9000"]
    )
    assert str(args.providers) == "providers.json"
    assert args.host == "127.0.0.1"
    assert args.port == 9000


def test_cli_requires_providers(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.delenv("ROUTER_PROVIDERS", raising=False)
    monkeypatch.delenv("ROUTER_PROVIDERS_FILE", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no providers configured"):
        main([])
