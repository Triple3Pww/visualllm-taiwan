"""Offline faster-whisper STT that DRIVES ITS OWN TURN-TAKING (self-segmenting).

Same shape as sensevoice_stt.py (this pipeline's transport never pushes VAD frames to the STT --
see that file's header for the full why), but the endpoint detector is Silero VAD's own streaming
`VADIterator` (PyPI `silero-vad`) instead of the banned sherpa zipformer -- this is the
clean-lineage STT swap for the NCU "no China models" track (docs/ENGINEERING-NOTES.md).

faster-whisper (Whisper small/base, CPU, int8) transcribes each buffered utterance at the
endpoint, same as SenseVoice does today. zh output -> Traditional via OpenCC, same pattern.
"""
from __future__ import annotations

import asyncio
import os
import time
from typing import AsyncGenerator

import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.utils.time import time_now_iso8601

# Process-wide model cache -- the pipeline is rebuilt on every WebRTC connect (see
# sensevoice_stt.py's comment for why), and loading Whisper + Silero from disk is not free.
_MODEL_CACHE: dict = {}


def _load_models(model_name: str, device: str, compute_type: str):
    key = (model_name, device, compute_type)
    hit = _MODEL_CACHE.get(key)
    if hit is not None:
        logger.info("faster-whisper STT: reusing cached models (skipped disk load).")
        return hit
    from faster_whisper import WhisperModel
    from silero_vad import load_silero_vad

    whisper = WhisperModel(model_name, device=device, compute_type=compute_type)
    silero = load_silero_vad(onnx=False)
    _MODEL_CACHE[key] = (whisper, silero)
    return whisper, silero


_OPENCC = None


def _get_opencc():
    global _OPENCC
    if _OPENCC is None:
        import opencc
        _OPENCC = opencc.OpenCC("s2twp")
    return _OPENCC


class FasterWhisperSTTService(STTService):
    # Silero's VADIterator is trained on fixed-size 16kHz chunks (512 samples = 32ms).
    _SILERO_CHUNK = 512

    def __init__(self, *, model_name: str = "small", device: str = "cpu",
                 compute_type: str = "int8", to_traditional: bool = True,
                 language: str | None = "zh",
                 endpoint_silence: float = 0.6, pause_while_bot_speaks: bool = False,
                 sample_rate: int | None = None, **kwargs):
        kwargs.setdefault("settings", STTSettings(model=f"faster-whisper-{model_name}",
                                                   language=None, extra={}))
        # Same P54 fix as SenseVoice: our final transcript is already in hand at the endpoint,
        # so the turn strategy shouldn't pay pipecat's 1.0s cloud-STT default wait.
        kwargs.setdefault("ttfs_p99_latency", 0.1)
        super().__init__(sample_rate=sample_rate, **kwargs)

        self._whisper, silero_model = _load_models(model_name, device, compute_type)
        from silero_vad import VADIterator
        # min_silence_duration_ms drives the endpoint; sampling_rate must match what we feed it.
        self._vad_iter = VADIterator(
            silero_model, sampling_rate=16000,
            min_silence_duration_ms=int(endpoint_silence * 1000),
        )

        self._language = language
        # The s2twp (Simplified -> Traditional Taiwanese) pass is a zh-only step. It is a no-op
        # on Latin text, but tie it to the language anyway so an English run can't be reshaped
        # by a Chinese-specific converter left switched on in .env.
        self._cc = _get_opencc() if (to_traditional and (language or "").startswith("zh")) else None
        self._buf = bytearray()
        self._vad_scratch = bytearray()   # accumulates until a full 512-sample chunk is ready
        self._preroll_bytes = int(1.0 * self.sample_rate) * 2 if self.sample_rate else 32000
        self._speaking = False
        self._last_partial = ""
        self._last_interim_t = 0.0
        # Each interim costs a full ~1.0s transcribe on CPU, so it now runs OFF the audio path
        # (see run_stt). FASTER_WHISPER_INTERIMS=0 drops the live partial bubble entirely and
        # buys that CPU back -- worth it on a box also running the avatar and TTS.
        self._interims = os.getenv("FASTER_WHISPER_INTERIMS", "1").lower() not in (
            "0", "false", "no", "off")
        self._interim_min_interval = float(os.getenv("FASTER_WHISPER_INTERIM_INTERVAL", "0.6"))
        self._interim_task: asyncio.Task | None = None
        self._pending_interim = ""
        self._pause_while_bot_speaks = pause_while_bot_speaks
        self._bot_speaking = False
        logger.info(f"faster-whisper STT ready (model={model_name}, device={device}, "
                    f"compute_type={compute_type}, language={language or 'auto-detect'}, "
                    f"traditional={self._cc is not None})")

    def _conv(self, text: str) -> str:
        return self._cc.convert(text) if self._cc else text

    async def _interim(self, pcm: bytes) -> None:
        """Transcribe a snapshot off the audio path; run_stt yields the result on a later call.
        Best-effort by design -- a failed or cancelled interim must never affect the turn."""
        try:
            loop = asyncio.get_running_loop()
            text = await loop.run_in_executor(None, self._transcribe, pcm)
            if text:
                self._pending_interim = text
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("faster-whisper interim failed (ignored)")

    def _feed_vad(self, audio: bytes) -> tuple[bool, bool]:
        """Feed raw PCM16 to Silero in fixed 512-sample chunks. Returns (started, ended) --
        True at most once per call for each, matching one endpoint event per run_stt call
        (the caller polls this every ~20-100ms chunk, same cadence sensevoice_stt.py uses)."""
        import torch

        self._vad_scratch += audio
        started = ended = False
        while len(self._vad_scratch) >= self._SILERO_CHUNK * 2:
            chunk = bytes(self._vad_scratch[: self._SILERO_CHUNK * 2])
            del self._vad_scratch[: self._SILERO_CHUNK * 2]
            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
            event = self._vad_iter(torch.from_numpy(samples), return_seconds=False)
            if event:
                if "start" in event:
                    started = True
                if "end" in event:
                    ended = True
        return started, ended

    def _transcribe(self, pcm: bytes) -> str:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return ""
        # Pin the language instead of letting Whisper auto-detect per segment. This is a
        # single-LANGUAGE deployment (the same knob picks the LLM prompt and the greeting), and
        # detection runs on every utterance: it costs an extra decode pass and, on a short or
        # noisy opener, can land on the wrong language and return transliterated junk. None
        # keeps the old auto-detect behaviour.
        segments, _info = self._whisper.transcribe(
            samples, beam_size=1, vad_filter=False, language=self._language)
        text = "".join(seg.text for seg in segments).strip()
        return self._conv(text)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if self._pause_while_bot_speaks and self._bot_speaking:
            return
        loop = asyncio.get_running_loop()
        now = time.monotonic()

        self._buf += audio
        if not self._speaking and len(self._buf) > self._preroll_bytes:
            del self._buf[:-self._preroll_bytes]

        # Emit whatever the background interim finished since the last call (see below).
        if self._pending_interim:
            itext, self._pending_interim = self._pending_interim, ""
            if itext != self._last_partial:
                self._last_partial = itext
                yield InterimTranscriptionFrame(itext, "", time_now_iso8601())

        started, ended = await loop.run_in_executor(None, self._feed_vad, audio)

        if started and not self._speaking:
            self._speaking = True
            yield VADUserStartedSpeakingFrame()

        if ended:
            if self._interim_task and not self._interim_task.done():
                self._interim_task.cancel()   # don't let a stale interim compete with the final
            if self._speaking:
                text = await loop.run_in_executor(None, self._transcribe, bytes(self._buf))
                if text:
                    yield TranscriptionFrame(text, "", time_now_iso8601())
                yield VADUserStoppedSpeakingFrame()
                self._speaking = False
            self._buf.clear()
            self._vad_iter.reset_states()
            self._last_partial = ""
        elif self._speaking and self._interims and (
            now - self._last_interim_t >= self._interim_min_interval
            and (self._interim_task is None or self._interim_task.done())
        ):
            # Fire-and-forget. Awaiting this inline is what broke STT entirely: a transcribe
            # costs ~1.0s on CPU REGARDLESS of buffer length (Whisper pads to a fixed 30s
            # window), so an interim every 0.4s spent ~1s of wall time per 0.4s of audio.
            # run_stt is awaited per audio frame, so that backpressure starved the whole input
            # path -- the transport began discarding frames, the buffer grew ~20ms per second
            # (measured: 0.7% of real-time), the VAD never saw an endpoint and NOTHING was ever
            # transcribed. The interim only feeds the live "partial" bubble in /studio; it must
            # never delay the audio path. The in-flight guard also stops interims from queueing
            # up behind each other when the box is loaded.
            self._last_interim_t = now
            self._interim_task = asyncio.create_task(self._interim(bytes(self._buf)))

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if not self._pause_while_bot_speaks:
            return
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            if self._bot_speaking:
                self._bot_speaking = False
                self._buf.clear()
                self._vad_iter.reset_states()
                self._speaking = False
                self._last_partial = ""
