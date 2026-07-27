"""LLM stage factory: OpenAILLMService against an OpenAI-compatible endpoint, chosen by
OPENROUTER_BASE_URL -- OpenRouter's cloud, or a local Ollama at http://localhost:11434/v1.
Tokens stream so the first sentence reaches TTS before the full answer is done."""
from __future__ import annotations

from pipeline.config import Config


def build_llm(cfg: Config):
    from pipecat.services.openai.llm import OpenAILLMService

    # Optionally pin OpenRouter to a fast backend (e.g. Groq): `Settings.extra` is merged
    # verbatim into the create() call, and the OpenAI SDK forwards `extra_body` into the
    # request JSON -- exactly where OpenRouter reads its `provider` routing hint. Empty knob
    # -> no extra field -> today's unpinned behavior. (OPENROUTER_PROVIDER_ONLY)
    extra = {}
    if cfg.openrouter_provider_only:
        providers = [p.strip() for p in cfg.openrouter_provider_only.split(",") if p.strip()]
        extra = {"extra_body": {"provider": {"only": providers}}}

    # `model=` is deprecated; the model now lives in the `settings=` object.
    # OPENROUTER_MAX_TOKENS caps the reply. Pass it only when set: `settings` is applied as a
    # DELTA (apply_update), so an omitted field keeps pipecat's NOT_GIVEN default (= no cap),
    # whereas passing 0 would cap every reply at zero tokens.
    settings_kwargs = {"model": cfg.openrouter_model, "extra": extra}
    if cfg.openrouter_max_tokens > 0:
        settings_kwargs["max_tokens"] = cfg.openrouter_max_tokens

    return OpenAILLMService(
        api_key=cfg.openrouter_api_key,
        base_url=cfg.openrouter_base_url,
        settings=OpenAILLMService.Settings(**settings_kwargs),
    )
