"""
Local XTTS-v2 TTS -- FastAPI server (clean-lineage NCU path).

  GET  /health     -> {"status": "ok", ...}
  GET  /info       -> JSON service metadata
  POST /tts        {"text": "...", "speed": 1.0}  -> audio/wav
  POST /tts/stream {"text": "...", "sample_rate": 24000} -> raw PCM16 stream (audio/L16)

Same shape as ../cosyvoice-server/app.py (this file is that one, adapted to XTTSEngine's
get_engine() contract -- see tts_engine.py).

Run:
  python -m uvicorn app:app --host 0.0.0.0 --port 8004
"""
import os
import time
import uuid

import numpy as np
import torch
import torchaudio
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

from tts_engine import get_engine

HERE = os.path.dirname(__file__)
OUTDIR = os.path.join(HERE, "outputs")
os.makedirs(OUTDIR, exist_ok=True)

_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    _engine = get_engine()  # load model once at startup
    try:
        t0 = time.perf_counter()
        for _wav, _sr in _engine.synthesize_stream("Hello, warming up."):
            pass
        print(f"[warmup] XTTS warm in {time.perf_counter() - t0:.2f}s", flush=True)
    except Exception as e:  # noqa: BLE001 -- warmup is best-effort, never block startup
        print(f"[warmup] skipped: {e!r}", flush=True)
    yield


app = FastAPI(title="Local XTTS-v2 TTS", version="1.0", lifespan=lifespan)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to synthesize (zh-TW or English)")
    speed: float = Field(1.0, ge=0.5, le=2.0, description="Playback speed multiplier")


class TTSStreamRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to synthesize (zh-TW or English)")
    voice: str = Field("leo", description="Speaker id (engine uses its registered reference)")
    sample_rate: int = Field(24000, ge=8000, le=48000, description="Output PCM sample rate (Hz)")
    speed: float = Field(1.0, ge=0.5, le=2.0, description="Playback speed multiplier")


def _to_pcm16(wav: "torch.Tensor", src_sr: int, dst_sr: int) -> bytes:
    """XTTS float tensor [1, N] (or [N]) -> 16-bit PCM mono bytes, resampled if needed."""
    audio = wav.squeeze(0) if wav.dim() == 2 else wav
    audio = audio.detach().cpu().float()
    if src_sr != dst_sr:
        audio = torchaudio.functional.resample(audio, src_sr, dst_sr)
    pcm = (audio.clamp(-1, 1).numpy() * 32767.0).astype(np.int16)
    return pcm.tobytes()


@app.get("/info")
def info():
    return {"service": "Local XTTS-v2 TTS",
            "endpoints": ["/tts (POST)", "/tts/stream (POST)", "/health"]}


@app.post("/tts/stream")
def tts_stream(req: TTSStreamRequest):
    """Stream raw 16-bit PCM mono as it synthesizes (audio/L16) for the realtime pipeline."""
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine still loading")
    if not (req.text or "").strip():
        raise HTTPException(status_code=400, detail="text is empty")

    def gen():
        for wav, sr in _engine.synthesize_stream(req.text, speed=req.speed):
            yield _to_pcm16(wav, sr, req.sample_rate)

    return StreamingResponse(gen(), media_type="audio/L16")


@app.get("/health")
def health():
    if _engine is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "device": _engine.device, "sample_rate": _engine.sample_rate}


@app.post("/tts")
def tts(req: TTSRequest):
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine still loading")
    try:
        t0 = time.perf_counter()
        wav, sr = _engine.synthesize(req.text, speed=req.speed)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001 -- surface engine failures to the caller
        raise HTTPException(status_code=500, detail=f"synthesis failed: {e}")

    path = os.path.join(OUTDIR, f"tts_{uuid.uuid4().hex}.wav")
    torchaudio.save(path, wav, sr)
    gen = time.perf_counter() - t0
    dur = wav.shape[1] / sr
    return FileResponse(
        path,
        media_type="audio/wav",
        filename="tts.wav",
        headers={
            "X-Generation-Seconds": f"{gen:.3f}",
            "X-Audio-Seconds": f"{dur:.3f}",
            "X-RTF": f"{(gen / dur) if dur else 0:.3f}",
        },
    )
