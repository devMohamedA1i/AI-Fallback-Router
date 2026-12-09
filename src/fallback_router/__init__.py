"""OpenAI-compatible proxy with provider failover."""

from .app import create_app
from .config import ProviderConfig, Settings
from .router import (
    AllProvidersFailed,
    FallbackRouter,
    NoProvidersError,
    UpstreamClientError,
    UpstreamResult,
)

__all__ = [
    "AllProvidersFailed",
    "FallbackRouter",
    "NoProvidersError",
    "ProviderConfig",
    "Settings",
    "UpstreamClientError",
    "UpstreamResult",
    "create_app",
]

__version__ = "0.1.0"
