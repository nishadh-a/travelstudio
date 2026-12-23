"""Provider selection by config only (A12): orchestration code never names a provider. Remote providers are imported
lazily so an offline config never loads them."""
from __future__ import annotations

from travelstudio.inference.providers.local import LocalHeuristicProvider
from travelstudio.inference.providers.null import NullProvider


class ConfigError(ValueError):
    pass


def _require_prices(icfg, name: str) -> None:
    if icfg.price_input_per_mtok is None or icfg.price_output_per_mtok is None:
        raise ConfigError(f"{name} provider needs inference.price_input_per_mtok / price_output_per_mtok")


def build_provider(icfg, tools=None):
    provider = "gemini_api" if icfg.provider == "gemini" else icfg.provider   # legacy value (pre-T25)
    if provider == "null":
        return NullProvider()
    if provider == "local":
        return LocalHeuristicProvider()
    if provider == "gemini_api":
        if icfg.model is None:
            raise ConfigError("gemini_api provider needs a pinned `inference.model` in project.yaml ")
        _require_prices(icfg, "gemini_api")
        from travelstudio.inference.providers.gemini import GeminiProvider
        return GeminiProvider(model=icfg.model, price_in=icfg.price_input_per_mtok,
                              price_out=icfg.price_output_per_mtok, tokens_per_image=icfg.tokens_per_image,
                              overhead=icfg.prompt_overhead_tokens, expected_out=icfg.expected_output_tokens,
                              extra=icfg.generation_extra, max_output_tokens=2 * icfg.expected_output_tokens)
    if provider == "vertex_ai":
        if icfg.model is None:
            raise ConfigError("vertex_ai provider needs a pinned `inference.model` in project.yaml")
        if icfg.gcp_project is None:
            raise ConfigError("vertex_ai provider needs `inference.gcp_project` in project.yaml")
        _require_prices(icfg, "vertex_ai")
        from travelstudio.inference.providers.vertex import VertexAIProvider
        return VertexAIProvider(model=icfg.model, project=icfg.gcp_project, location=icfg.gcp_location,
                                price_in=icfg.price_input_per_mtok, price_out=icfg.price_output_per_mtok,
                                media_resolution=icfg.media_resolution, thinking_level=icfg.thinking_level,
                                max_output_tokens=icfg.max_output_tokens, extra=icfg.generation_extra,
                                gcloud=getattr(tools, "gcloud", "") or "")
    raise ConfigError(f"unknown provider {icfg.provider!r}")
