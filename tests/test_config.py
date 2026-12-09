import json

import pytest
from pydantic import ValidationError

from fallback_router.config import ProviderConfig, Settings


def test_base_url_is_normalised() -> None:
    provider = ProviderConfig(name="local", base_url="http://localhost:11434/v1/")
    assert provider.base_url == "http://localhost:11434/v1"


@pytest.mark.parametrize("url", ["ftp://example.com", "example.com", "://bad"])
def test_base_url_requires_http_scheme(url: str) -> None:
    with pytest.raises(ValidationError):
        ProviderConfig(name="bad", base_url=url)


def test_api_key_is_resolved_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PROVIDER_KEY", "secret-from-env")
    provider = ProviderConfig(
        name="remote", base_url="https://example.com/v1", api_key_env="TEST_PROVIDER_KEY"
    )
    assert provider.api_key == "secret-from-env"


def test_missing_environment_key_leaves_key_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_MISSING_KEY", raising=False)
    provider = ProviderConfig(
        name="remote", base_url="https://example.com/v1", api_key_env="TEST_MISSING_KEY"
    )
    assert provider.api_key is None


def test_blank_values_become_none() -> None:
    provider = ProviderConfig(
        name="remote", base_url="https://example.com/v1", api_key="  ", api_key_env=""
    )
    assert provider.api_key is None
    assert provider.api_key_env is None


def test_settings_loads_providers_file(tmp_path) -> None:
    path = tmp_path / "providers.json"
    path.write_text(
        json.dumps(
            [
                {"name": "one", "base_url": "https://one.test/v1", "priority": 5},
                {"name": "two", "base_url": "https://two.test/v1", "priority": 10},
            ]
        ),
        encoding="utf-8",
    )
    settings = Settings(providers=[], providers_file=path, _env_file=None)
    assert [provider.name for provider in settings.providers] == ["one", "two"]


def test_settings_reads_wrapped_providers_file(tmp_path) -> None:
    path = tmp_path / "providers.json"
    path.write_text(
        json.dumps({"providers": [{"name": "one", "base_url": "https://one.test/v1"}]}),
        encoding="utf-8",
    )
    settings = Settings(providers=[], providers_file=path, _env_file=None)
    assert settings.providers[0].name == "one"


def test_settings_rejects_invalid_file_shape(tmp_path) -> None:
    path = tmp_path / "providers.json"
    path.write_text(json.dumps({"providers": "nope"}), encoding="utf-8")
    with pytest.raises(ValidationError):
        Settings(providers=[], providers_file=path, _env_file=None)


def test_settings_rejects_duplicate_names() -> None:
    with pytest.raises(ValidationError, match="duplicate provider names"):
        Settings(
            providers=[
                ProviderConfig(name="same", base_url="https://one.test/v1"),
                ProviderConfig(name="same", base_url="https://two.test/v1"),
            ],
            _env_file=None,
        )


def test_settings_reads_providers_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "ROUTER_PROVIDERS",
        json.dumps([{"name": "env", "base_url": "https://env.test/v1"}]),
    )
    settings = Settings(_env_file=None)
    assert settings.providers[0].name == "env"


def test_blank_proxy_key_becomes_none() -> None:
    settings = Settings(providers=[], api_key="", _env_file=None)
    assert settings.api_key is None
