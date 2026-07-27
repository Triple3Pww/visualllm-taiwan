"""Text-to-speech.

XTTS-v2 (Coqui) at tts/xtts-server/, port 8004 -- local, streaming, zero-shot voice cloning
from a single reference clip. Measured 0.337s to first chunk here.

Two caveats belong in the file that selects it:

  * Its licence is CPML -- NON-COMMERCIAL, and permanent: Coqui is defunct, so it will never
    be relicensed.
  * It needs a GPU. On CPU torch it generates SLOWER than realtime (RTF up to 2.96), so a
    streaming turn underruns and the voice pauses mid-reply -- and its CPU TTFB (0.51-0.67s)
    looks BETTER than a healthy GPU run, because TTFB measures when the first sample lands,
    not whether the rest keeps up. Measure RTF, not just TTFB.
"""
from __future__ import annotations

from pipeline.config import Config


def build_tts(cfg: Config):
    if cfg.tts_provider != "xtts":
        # Fail loudly rather than silently speaking in the wrong engine. There is exactly one
        # TTS here; a typo must stop the pipeline, not pick something for you.
        raise ValueError(
            f"TTS_PROVIDER={cfg.tts_provider!r} is not supported. Use 'xtts'."
        )

    from local_services.xtts_tts import XTTSTTSService

    # Native 24 kHz (Pipecat resamples to 16 kHz for the avatar).
    return XTTSTTSService(base_url=cfg.xtts_url, sample_rate=cfg.xtts_sample_rate)
