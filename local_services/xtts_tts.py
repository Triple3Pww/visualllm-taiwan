"""XTTS-v2 streaming TTS as a Pipecat service (clean-lineage NCU path).

Thin HTTP client, identical wire contract to CosyVoiceTTSService (tts/xtts-server/'s /tts/stream
endpoint streams the same raw 16-bit PCM mono, by construction -- see tts/xtts-server/app.py).
This is intentionally near-duplicate code, not a shared base class: the two providers are a
deliberate fallback switch (CLAUDE.md convention), not multi-provider branching, and keeping them
as separate concrete classes means a future divergence in either wire contract doesn't ripple.
"""
from __future__ import annotations

from typing import AsyncGenerator

import aiohttp
from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
)
from pipecat.services.tts_service import TTSService


class XTTSTTSService(TTSService):
    def __init__(self, *, base_url: str, sample_rate: int = 24000, **kwargs):
        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            **kwargs,
        )
        self._base_url = base_url.rstrip("/")
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def stop(self, frame):
        await super().stop(frame)
        if self._session and not self._session.closed:
            await self._session.close()

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"XTTS TTS [{text}]")
        try:
            await self.start_ttfb_metrics()
            session = await self._get_session()
            payload = {"text": text, "sample_rate": self.sample_rate}
            async with session.post(f"{self._base_url}/tts/stream", json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    yield ErrorFrame(f"XTTS server {resp.status}: {body}")
                    return

                await self.start_tts_usage_metrics(text)
                first = True
                chunk_bytes = int(self.sample_rate * 2 * 0.02)
                # Same P52 whole-sample carry as CosyVoiceTTSService -- HTTP-chunk boundaries can
                # land mid-int16-sample regardless of which server produced the stream.
                carry = b""
                async for chunk in resp.content.iter_chunked(chunk_bytes):
                    if not chunk:
                        continue
                    chunk = carry + chunk
                    cut = len(chunk) & ~1
                    carry = chunk[cut:]
                    chunk = chunk[:cut]
                    if not chunk:
                        continue
                    if first:
                        await self.stop_ttfb_metrics()
                        first = False
                    yield TTSAudioRawFrame(
                        audio=chunk,
                        sample_rate=self.sample_rate,
                        num_channels=1,
                        context_id=context_id,
                    )
        except Exception as e:  # noqa: BLE001
            logger.exception("XTTS TTS failed")
            yield ErrorFrame(f"XTTS TTS error: {e}")
