"""Speech-to-text.

Default: faster-whisper (STT_PROVIDER=faster_whisper) -- CTranslate2 Whisper running fully
offline on the CPU, with its own Silero VAD as the endpoint detector.

Self-segmenting, and that is a design constraint rather than a preference: this pipeline's
transport never pushes VAD user-start/stop frames to the STT (turn-taking runs through Smart
Turn downstream), so a plain SegmentedSTTService would receive audio and never fire.

STT_PROVIDER=deepgram is the cloud alternative (nova-2 streaming). It is a legitimate choice
for a deployment with network budget, but it sends audio off the machine, which the local
default does not.
"""
from __future__ import annotations

from pipeline.config import Config


def build_stt(cfg: Config):
    if cfg.stt_provider == "faster_whisper":
        from local_services.faster_whisper_stt import FasterWhisperSTTService

        return FasterWhisperSTTService(
            model_name=cfg.faster_whisper_model,
            device=cfg.faster_whisper_device,
            compute_type=cfg.faster_whisper_compute_type,
            to_traditional=cfg.faster_whisper_traditional,
            # Whisper's own language code, from the one LANGUAGE knob that also picks the LLM
            # prompt and the greeting -- "zh"/"en", not the "zh-TW"/"en-US" locales Deepgram wants.
            language="zh" if cfg.is_mandarin else cfg.language.lower()[:2],
            endpoint_silence=cfg.faster_whisper_endpoint_silence,
            # Only pause on bot speech when echo-guard is on. Default is OFF: that is
            # echo-guard's own posture (barge-in, use headphones), not a defect here.
            pause_while_bot_speaks=cfg.echo_guard,
        )

    if cfg.stt_provider != "deepgram":
        # Fail loudly rather than silently transcribing on the wrong engine: a typo'd
        # STT_PROVIDER used to fall through to Deepgram (a CLOUD service, and a bill).
        raise ValueError(
            f"STT_PROVIDER={cfg.stt_provider!r} is not supported. Use 'faster_whisper' "
            f"(default, local offline) or 'deepgram' (cloud streaming)."
        )

    from pipecat.services.deepgram.stt import DeepgramSTTService

    language = "zh-TW" if cfg.is_mandarin else "en-US"
    # Pipecat moved per-service tuning into a `settings=` object; the old
    # `live_options=LiveOptions(...)` is deprecated and slated for removal.
    return DeepgramSTTService(
        api_key=cfg.deepgram_api_key,
        settings=DeepgramSTTService.Settings(
            model="nova-2-general",
            language=language,
            smart_format=True,
        ),
    )
