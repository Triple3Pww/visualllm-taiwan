"""Wav2Lip talking-head server -- clean-lineage avatar path for the NCU track.

Speaks the SAME proto-2 websocket contract as local_services/musetalk_server/app.py (config /
speech_start / speech_end / reset JSON in; binary RGB frames + 16-byte proto-2 headers out), so
the existing pipeline client (local_services/musetalk_video.py) works against this server
unmodified -- just point AVATAR_URL at this process's port instead.

Render quality ceiling: Wav2Lip's face crop is a fixed 96x96px (an architectural constant of the
model, not a tuning knob) -- this is the "96px mouth" the handoff's spike already eye-rejected once
(docs/NCU-CLEAN-LINEAGE-HANDOFF.md Sec 3a, in the source repo). Kept anyway per the professor's
ruling.

No TRT path exists for this model (MuseTalk's TensorRT tooling is MuseTalk-specific) -- this first
pass runs plain PyTorch (or the checkpoint's own TorchScript graph -- see SETUP.md's packaging note).

Knobs: this server reads the SAME engine-neutral AVATAR_* set MuseTalk does (see
local_services/avatar_env.py). The ones it cannot honour -- TRT, GPU_COMPOSITE, FREE_TORCH, the
idle loop, MuseTalk's landmark PAD/MARGIN/PARSING_MODE -- are reported at startup as ignored
rather than silently doing nothing.

(Superseded note, kept because it describes a real trap: this docstring used to say the handler
"omits the steady/live sync-mode branch and the lead-frame cushion, and always behaves like
free-running/live mode". That was true of an earlier TRIMMED handler and became FALSE when the
full pump was ported in -- see stream()'s own docstring. A stale doc that claims sync is broken
sends the next reader off to fix a bug that is not there.)
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from loguru import logger

# The SAME engine-neutral knobs MuseTalk reads (AVATAR_*). Sharing the reader is the point: a
# default that disagrees between the two servers silently changes behaviour when AVATAR_PROVIDER
# is switched, which is exactly how AVATAR_LEAD_FRAMES sat at 6 here and 14 there.
from local_services.avatar_env import avatar_env, frame_size, warn_ignored

# What THIS engine implements. Everything else in avatar_env.SERVER_KNOBS is reported at startup
# as ignored, which is what lets the whole avatar stage use ONE uniform AVATAR_ prefix without a
# knob silently doing nothing: no TensorRT path, no GPU-composite (this pastes directly, with no
# soft mask), no breathing idle loop, and the face crop comes from a prebaked bbox rather than
# MuseTalk's landmark padding, so PAD/MARGIN/PARSING_MODE have no meaning here.
_SUPPORTED = {
    "AVATAR_REF", "AVATAR_BBOX_JSON", "AVATAR_SIZE", "AVATAR_FPS", "AVATAR_SEG_FRAMES",
    "AVATAR_BATCH", "AVATAR_BASE_MAX", "AVATAR_SPLIT", "AVATAR_SPLIT_SIZE",
    "AVATAR_IDLE_WATCHDOG_S", "AVATAR_IDLE_GRACE", "AVATAR_LEAD_FRAMES",
    "AVATAR_END_TAIL_FRAMES", "AVATAR_OUT_Q", "AVATAR_PROFILE",
}

SERVER_DIR = Path(__file__).resolve().parent
AVATAR_REF = Path(avatar_env("AVATAR_REF", "assets/avatar_leo.png")).resolve()
BBOX_JSON = Path(avatar_env("AVATAR_BBOX_JSON", "assets/avatar_leo.bbox.json")).resolve()
CHECKPOINT = SERVER_DIR / "checkpoints" / os.getenv("WAV2LIP_CHECKPOINT", "wav2lip_gan.pth")
IMAGE_SIZE = int(avatar_env("AVATAR_SIZE", "512"))   # output frame px, same knob name as MuseTalk
DEFAULT_FPS = int(avatar_env("AVATAR_FPS", "20"))
FACE_SIZE = 96   # Wav2Lip architectural constant, not configurable
MEL_STEP_SIZE = 16
AUDIO_SR = 16000   # the lip-sync audio rate this server is fed, as MuseTalk's
SEGMENT_FRAMES = int(avatar_env("AVATAR_SEG_FRAMES", "8"))   # render granularity, as MuseTalk's
BATCH_SIZE = int(avatar_env("AVATAR_BATCH", "8"))   # UNet frames per GPU call, as MuseTalk's
IDLE_WATCHDOG_S = float(avatar_env("AVATAR_IDLE_WATCHDOG_S", "3.0"))
_render_lock = asyncio.Lock()      # one GPU inference at a time across the process
_active_closed: asyncio.Event | None = None   # signals the previous connection's pump to stop
# Split mode, same knobs + same wire contract as MuseTalk (musetalk_server/app.py:92-93).
# Load-bearing for any NON-SQUARE portrait: the full-frame path resizes the whole source to
# (size,size), which only preserves proportions when the source is already square -- every
# MuseTalk portrait is (1024x1024, 1310x1310, 1537x1537), but Leo's is 2730x1536 (16:9), so
# full-frame squashes him 1.78x horizontally. Split mode never resizes the whole frame: the
# client paints the background at its NATIVE aspect and composites this crop into the bbox.
SPLIT = avatar_env("AVATAR_SPLIT", "0").lower() in ("1", "true", "yes")
SPLIT_SIZE = int(avatar_env("AVATAR_SPLIT_SIZE", "256"))
BASE_MAX = int(avatar_env("AVATAR_BASE_MAX", "768"))   # source-portrait long-side cap, as MuseTalk


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load()
    yield


app = FastAPI(lifespan=lifespan)


class Wav2LipEngine:
    """Wav2Lip model + a prepared (cached) static-portrait avatar, segment-based inference."""

    def __init__(self, ref_path: Path, bbox_path: Path, checkpoint_path: Path, size: int, fps: int):
        self.ref_path = ref_path
        self.bbox_path = bbox_path
        self.checkpoint_path = checkpoint_path
        self.size = size
        self.fps = fps
        self._ready = False

    def load(self):
        if self._ready:
            return
        import torch

        if str(SERVER_DIR) not in sys.path:
            sys.path.insert(0, str(SERVER_DIR))
        # vendor/audio.py does a bare `from hparams import hparams as hp` (not relative) --
        # needs vendor/ itself on sys.path, not just its parent. See SETUP.md.
        if str(SERVER_DIR / "vendor") not in sys.path:
            sys.path.insert(0, str(SERVER_DIR / "vendor"))
        from vendor import audio as w2l_audio

        self.torch = torch
        self.w2l_audio = w2l_audio
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = self._load_model(self.checkpoint_path)

        # Static portrait + its one-time bbox (Task 6's prep output).
        bbox = json.loads(self.bbox_path.read_text())["bbox"]
        base_bgr = cv2.imread(str(self.ref_path))
        if base_bgr is None:
            raise RuntimeError(f"could not read {self.ref_path}")
        # Cap the source portrait's long side, matching MuseTalk's _cap (musetalk_server/app.py:
        # 387-393) so both servers work in the same coordinate space. Uncapped, split mode ships
        # Leo's native 2730x1536 as the /studio overlay background -- a 5.1MB PNG, 8x the 594KB
        # that P57 had to get off the connect path. The prep script measured the bbox in FULL-RES
        # coords, so it scales with the frame. Raise AVATAR_BASE_MAX for a sharper background.
        h, w = base_bgr.shape[:2]
        m = max(h, w)
        if m > BASE_MAX:
            k = BASE_MAX / m
            base_bgr = cv2.resize(base_bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
            bbox = [int(round(v * k)) for v in bbox]
            logger.info(f"[base] portrait capped {w}x{h} -> {base_bgr.shape[1]}x{base_bgr.shape[0]} "
                        f"(AVATAR_BASE_MAX={BASE_MAX}); bbox -> {bbox}")
        self._x1, self._y1, self._x2, self._y2 = bbox
        self._base_bgr = base_bgr   # source frame at working resolution, BGR (cv2 convention)

        face_crop = base_bgr[self._y1:self._y2, self._x1:self._x2]
        self._face_96 = cv2.resize(face_crop, (FACE_SIZE, FACE_SIZE))

        # The UNet's image input is the SAME every frame of every turn -- the portrait is a
        # static image, so the bottom-masked face + the reference face never change. Build it
        # once here instead of re-copying, re-masking, re-normalising and re-uploading it per
        # frame; only the mel window is actually per-frame.
        self.batch = BATCH_SIZE
        masked = self._face_96.copy()
        masked[FACE_SIZE // 2:] = 0
        img_1 = np.concatenate([masked, self._face_96], axis=2) / 255.0
        self._img_t1 = torch.from_numpy(
            img_1[np.newaxis].transpose(0, 3, 1, 2).astype(np.float32)
        ).to(self.device)

        self._split = SPLIT
        self._split_size = SPLIT_SIZE
        # What actually goes on the wire, in pixels. Split mode ships the fixed square mouth
        # crop; full-frame ships the portrait at its own aspect (see avatar_env.frame_size).
        # /health publishes this so the pipeline can size its WebRTC track from the server's
        # own answer rather than recomputing it.
        self._frame_wh = frame_size(base_bgr.shape[1], base_bgr.shape[0], self.size)
        self._wire_wh = (SPLIT_SIZE, SPLIT_SIZE) if self._split else self._frame_wh
        self._neutral = self._wire_bytes(self._paste(self._face_96, base_bgr.copy()))
        if self._split:
            logger.info(f"[split] AVATAR_SPLIT on: streaming {self._split_size}px mouth crop "
                        f"(bbox={bbox}).")

        self._ready = True
        # Warmup: pay the one-time CUDA context / cuDNN autotune / allocator costs NOW rather
        # than on the user's first turn, the same reason MuseTalkEngine._warmup() exists.
        # Measured before this: the first segment cost mel=650ms + infer=1205ms against ~1ms +
        # ~90ms warm -- 1.85s of a 2.83s time-to-first-frame, paid by whoever speaks first.
        # Runs through the real render_segment path so it warms exactly what a turn will use.
        # Low-amplitude noise, not silence: it must exercise the mel + UNet for real.
        try:
            t_w = time.time()
            probe = (np.random.default_rng(0).standard_normal(AUDIO_SR // 2) * 1e-3).astype(np.float32)
            n_w = len(self.render_segment(probe))
            logger.info(f"Wav2Lip warmup: {n_w} frames in {1000*(time.time()-t_w):.0f}ms")
        except Exception:  # noqa: BLE001 -- warmup is best-effort, never block startup
            logger.exception("Wav2Lip warmup failed (non-fatal; first turn will be cold)")
        warn_ignored("Wav2Lip", _SUPPORTED)
        logger.info(f"Wav2Lip ready. bbox={bbox}, device={self.device}")

    def _load_model(self, checkpoint_path: Path):
        """Load either packaging the checkpoint might be in (see SETUP.md's packaging note):
        a TorchScript-scripted module (what the current Google Drive file actually is), or the
        plain {"state_dict": ...} dict the original repo's inference.py expects."""
        torch = self.torch
        try:
            model = torch.jit.load(str(checkpoint_path), map_location=self.device)
            logger.info("Wav2Lip checkpoint loaded as TorchScript.")
        except RuntimeError:
            from vendor.models import Wav2Lip

            ckpt = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
            state = ckpt.get("state_dict", ckpt)
            state = {k.replace("module.", ""): v for k, v in state.items()}
            model = Wav2Lip()
            model.load_state_dict(state)
            model = model.to(self.device)
            logger.info("Wav2Lip checkpoint loaded as a plain state_dict.")
        model.eval()
        return model

    def _paste(self, face_96_bgr: np.ndarray, base_bgr: np.ndarray) -> np.ndarray:
        """Resize the predicted 96x96 face back into the cached bbox on a fresh copy of the
        base frame -- direct paste, matching the original Wav2Lip inference.py convention
        (no soft alpha mask; MuseTalk's blended composite is a MuseTalk-specific refinement)."""
        resized = cv2.resize(face_96_bgr, (self._x2 - self._x1, self._y2 - self._y1))
        base_bgr[self._y1:self._y2, self._x1:self._x2] = resized
        return base_bgr

    def _frame_to_bytes(self, full_bgr: np.ndarray) -> bytes:
        """Resize the WHOLE, uncropped source frame to the delivered frame size, which keeps the
        SOURCE's aspect ratio (avatar_env.frame_size) -- matches MuseTalkEngine._frame_to_bytes.

        Two rejected alternatives, both tried live: center-square-cropping the source first zooms
        into the middle of a wide portrait ("the avatar img is too big"), and resizing to a flat
        (size,size) squashes it -- Leo 1.78x too narrow, which is the bug this replaced."""
        resized = cv2.resize(full_bgr, self._frame_wh, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return rgb.astype(np.uint8).tobytes()

    def _crop_split(self, full_bgr: np.ndarray) -> bytes:
        """Fixed-size RGB mouth crop for split mode -- matches MuseTalkEngine._crop_split
        (musetalk_server/app.py:576-585). The client un-stretches it into the bbox rect."""
        crop = full_bgr[self._y1:self._y2, self._x1:self._x2]
        out = cv2.resize(crop, (self._split_size, self._split_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()

    def _wire_bytes(self, full_bgr: np.ndarray) -> bytes:
        """What actually goes on the wire: the mouth crop in split mode, else the whole frame.
        Mirrors where MuseTalk makes the same choice (_composite's `return self._crop_split(...)`)."""
        return self._crop_split(full_bgr) if self._split else self._frame_to_bytes(full_bgr)

    def neutral_frame(self) -> bytes:
        """The rest pose, as MuseTalkEngine.neutral_frame(). The pump settles here between
        turns so the face doesn't rest on the last SPOKEN frame (a parted mouth)."""
        return self._neutral

    def samples_for_frames(self, n_frames: int, fps: int | None = None) -> int:
        """Samples that render to EXACTLY n_frames, mirroring MuseTalkEngine.samples_for_frames
        (app.py:473). Size to the frame's UPPER sample boundary: at an fps that doesn't divide
        16000 a truncating int(sr/fps)*n loses a frame per segment, and that deficit accumulates
        until the avatar finishes ahead of the audio (P9)."""
        f = fps or self.fps
        return int(math.ceil(n_frames * AUDIO_SR / max(1, f)))

    def render_segment(self, audio: np.ndarray) -> list[bytes]:
        """One audio segment (float32 [-1,1] @16k) -> list of RGB frame buffers, mirroring
        MuseTalkEngine.render_segment's external contract exactly."""
        prof = avatar_env("AVATAR_PROFILE")
        t0 = time.time()
        # Frame count comes from the REAL audio length, before the padding below.
        n_real = len(audio)
        # Wav2Lip's mel window is MEL_STEP_SIZE columns wide (~0.2s at 80 columns/s). A segment
        # shorter than one window yields too few columns for the chunker to emit ANYTHING, so a
        # short buffer renders 0 frames. That silently swallowed the end-of-turn tail render --
        # the last partial segment of every turn, i.e. the final syllable ("turn rendered 112
        # frames" where 114 were due). Pad the AUDIO up to one window; n_frames still derives
        # from n_real, so the padding adds no frames.
        min_samples = int(math.ceil((MEL_STEP_SIZE + 1) / 80.0 * AUDIO_SR))
        if 0 < len(audio) < min_samples:
            audio = np.concatenate(
                [audio, np.zeros(min_samples - len(audio), dtype=np.float32)])
        try:
            mel = self.w2l_audio.melspectrogram(audio)
        except Exception:  # noqa: BLE001
            logger.exception("mel spectrogram failed; dropping segment")
            return []
        t_mel = time.time()

        # Emit EXACTLY audio_seconds * fps frames. Upstream Wav2Lip's loop walks the mel until
        # a full MEL_STEP_SIZE window no longer fits and then appends one tail chunk, which
        # yields fewer frames than the fps implies: for a 1s segment mel has 81 columns and the
        # stride is 80/20=4, so it produces 17 windows + 1 tail = 18, not 20 -- a systematic 10%
        # frame deficit. That matters here because one fps has to hold across the whole system
        # (server stride, client release clock, main.py video_out_framerate); under-producing
        # frames starves the transport, and under `steady` an underflow stalls the VOICE
        # (P9's frame-deficit class -- lips finishing early is the `live`-mode wording of it).
        # Clamping the last windows to the end of the mel repeats a little context instead of
        # dropping frames, which is what the tail chunk was already doing for one frame.
        n_frames = max(1, int(round(n_real / AUDIO_SR * self.fps)))
        if mel.shape[1] < MEL_STEP_SIZE:
            return []
        mel_idx_multiplier = 80.0 / self.fps
        mel_chunks = []
        for i in range(n_frames):
            start_idx = min(int(i * mel_idx_multiplier), mel.shape[1] - MEL_STEP_SIZE)
            mel_chunks.append(mel[:, start_idx: start_idx + MEL_STEP_SIZE])

        out: list[bytes] = []
        torch = self.torch
        # Run the UNet AVATAR_BATCH frames at a time (MuseTalk batches 8 the same way). Each
        # frame is an independent forward pass -- only the mel window differs -- so batching is
        # pure arithmetic rearrangement: the pixels are unchanged (archive/_wav2lip_batch_test.py
        # asserts that against the batch=1 render, within the 1 LSB a reordered reduction can
        # cost). What it buys is fewer kernel launches and fewer host<->device round trips per
        # segment, which is where a batch=1 loop spends most of its wall clock at this tiny
        # 96x96 face -- the model is far too small to saturate the GPU one frame at a time.
        with torch.no_grad():
            for i in range(0, len(mel_chunks), self.batch):
                chunk = mel_chunks[i:i + self.batch]
                mel_t = torch.from_numpy(
                    np.stack(chunk)[:, np.newaxis, ...].astype(np.float32)
                ).to(self.device)
                # expand(), not repeat(): a stride-0 view of the one prepared face, so a batch
                # of 8 costs no extra copy and no extra VRAM.
                img_t = self._img_t1.expand(len(chunk), -1, -1, -1)

                pred = self.model(mel_t, img_t)
                # One device->host transfer per batch rather than per frame.
                preds = (
                    pred.detach().cpu().numpy().transpose(0, 2, 3, 1) * 255.0
                ).clip(0, 255).astype(np.uint8)

                for pred_np in preds:
                    full = self._paste(pred_np, self._base_bgr.copy())
                    out.append(self._wire_bytes(full))
        if prof:
            logger.info(f"[profile] mel={1000*(t_mel-t0):.0f}ms "
                        f"infer={1000*(time.time()-t_mel):.0f}ms -> {len(out)} frames")
        return out


engine = Wav2LipEngine(AVATAR_REF, BBOX_JSON, CHECKPOINT, IMAGE_SIZE, DEFAULT_FPS)


@app.get("/overlay-assets")
def overlay_assets():
    """One-time compositing assets for the split-mode /studio client: the pristine background
    portrait + the bbox the mouth crop maps into. Same response shape as MuseTalk's endpoint
    (musetalk_server/app.py:1052-1075) -- the /studio compositor is provider-agnostic and
    consumes this unmodified.

    THE only /overlay-assets route. A second one used to be declared further down this file --
    same path, same function name, returning a raw PNG instead of this JSON. FastAPI matches
    the FIRST registration, so this one won 'correctly' by declaration order alone, while the
    dead twin was the one a reader saw last. Any reordering would have silently handed /studio
    a PNG where it expects JSON and broken the compositor."""
    import base64

    if not getattr(engine, "_split", False):
        return JSONResponse({"split": False}, status_code=404)
    bg = engine._base_bgr                            # native-resolution portrait, BGR
    h, w = bg.shape[:2]
    ok, buf = cv2.imencode(".png", bg)               # cv2 writes correct color from BGR
    if not ok:
        return JSONResponse({"error": "encode"}, status_code=500)
    return JSONResponse({
        "split": True,
        "bg_png": base64.b64encode(buf.tobytes()).decode("ascii"),
        "bbox": [int(engine._x1), int(engine._y1), int(engine._x2), int(engine._y2)],
        "bg_size": [int(w), int(h)],
        "split_size": int(engine._split_size),
    })


@app.get("/health")
def health():
    # `frame` is the authoritative WIRE size (w,h) -- the pipeline sizes its WebRTC track and its
    # frame reshape from it, because only this process has the portrait and therefore its aspect.
    # `size` stays as the AVATAR_SIZE knob for backwards compatibility with existing readers.
    return {
        "ok": engine._ready, "avatar": str(AVATAR_REF), "size": IMAGE_SIZE,
        "frame": list(getattr(engine, "_wire_wh", (IMAGE_SIZE, IMAGE_SIZE))),
    }


# --- proto-2 websocket handler: adapted from musetalk_server/app.py's, trimmed to the fields
# this engine actually has (no split-mode/idle-loop -- YAGNI until this provider needs them, and
# no steady/live sync-mode branch -- see the module docstring's "honest gap" note). ---
# MUST match musetalk_server/app.py's FRAME_HDR exactly -- the client (MuseTalkVideoService) is
# shared and hardcodes this 16-byte layout. `<4sB3xQ`: little-endian magic + kind byte + 3 pad
# bytes (native struct alignment puts the following u64 on an 8-byte boundary) + audio_pos u64.
# A mismatched header size silently shifts every byte downstream, corrupting the frame payload
# (found live: a 3-byte-short header produced 786429-byte frames the client couldn't reshape to
# 512x512x3 = 786432, crashing the video RTP sender -- the root cause of "avatar not show").
FRAME_HDR = struct.Struct("<4sB3xQ")
_MTF2_MAGIC = b"MTF2"


def _frame_header(kind: int, audio_pos: int) -> bytes:
    return FRAME_HDR.pack(_MTF2_MAGIC, kind, audio_pos)


@app.websocket("/stream")
async def stream(ws: WebSocket):
    """Ported from musetalk_server/app.py's handler (the pump, the lead-frame prime, the
    A/V-sync markers and the end-of-turn tail render), because the trimmed version this
    replaces free-ran: it drained frames as fast as they rendered and emitted NO markers.

    The shared client (musetalk_video.py) needs both halves. It paces the voice to the frames
    the server reports actually rendering, and it bounds a turn with video_start/video_end --
    which is what activates synced release, drains the turn's trailing voice and runs the close
    fade. With no markers the client's AVATAR_SYNC_FALLBACK_S watchdog eventually gives up and
    dumps the voice UNSYNCED, which is the avatar-and-voice-out-of-sync symptom.
    """
    global _active_closed
    await ws.accept()
    # Session guard: supersede any prior connection so a reconnect can't leave two pumps
    # competing for one socket (MuseTalk learned this as "the freeze").
    if _active_closed is not None:
        _active_closed.set()
    fps = engine.fps
    seg_samples = engine.samples_for_frames(SEGMENT_FRAMES, fps)
    audio_buf = np.zeros(0, dtype=np.float32)
    proto = 1        # bare frames until the client opts into proto 2 via config
    turn_pos = 0     # cumulative REAL 16k samples rendered this turn (proto-2 audio_pos)
    out_q: asyncio.Queue = asyncio.Queue(maxsize=int(avatar_env("AVATAR_OUT_Q", "600")))
    closed = asyncio.Event()
    _active_closed = closed
    loop = asyncio.get_event_loop()
    speaking = asyncio.Event()
    st: dict = {"last_audio": 0.0}
    idle_grace = float(avatar_env("AVATAR_IDLE_GRACE", "0.3"))
    # Readiness prime: frames buffered before a turn starts playing, so a render hiccup is
    # absorbed instead of stalling the voice mid-word.
    # 14, matching musetalk_server: this is ONE engine-neutral knob, and the default must agree
    # between the two servers or switching AVATAR_PROVIDER silently changes the render cushion.
    # It read 6 here and 14 there for a release, invisibly -- the key is not in .env (it settled
    # into a code default on 2026-07-27), so nothing overrode either value.
    lead_frames = int(avatar_env("AVATAR_LEAD_FRAMES", "14"))
    turn_frames = 0

    async def _mark(payload: dict) -> None:
        try:
            await ws.send_text(json.dumps(payload))
        except Exception:  # noqa: BLE001 -- markers are best-effort
            pass

    async def send_frame(fb: bytes, kind: int, pos: int) -> None:
        # Reads `proto` from the enclosing scope each call, so a config arriving after the
        # pump has started is still honored.
        if proto >= 2:
            await ws.send_bytes(_frame_header(kind, pos) + fb)
        else:
            await ws.send_bytes(fb)

    def enqueue(frame: bytes, kind: int = 0, pos: int = 0) -> None:
        # Stay realtime: drop the oldest frame rather than lag behind the voice.
        if out_q.full():
            try:
                out_q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        out_q.put_nowait((frame, kind, pos))

    async def render(segment: np.ndarray, real_len: int | None = None) -> int:
        nonlocal turn_pos
        real = len(segment) if real_len is None else real_len
        async with _render_lock:
            frames = await asyncio.to_thread(engine.render_segment, segment)
        n = len(frames)
        for k, f in enumerate(frames):
            # Cumulative REAL samples covered once frame k is shown -- linear within the
            # segment, exact at its end. Must exclude the speech_end zero-pad.
            pos = turn_pos + (real * (k + 1)) // n if n else turn_pos
            enqueue(f, 0, pos)
        turn_pos += real
        return n

    async def pump():
        """Emit a steady `fps` stream. A frame goes out EVERY tick -- a real render, a held
        re-send of the last one, or the neutral rest pose -- because a gap in the stream is a
        frozen avatar. Held frames are declared (kind 1) rather than guessed at by the client."""
        last = engine.neutral_frame()
        last_pos = 0     # audio_pos of the last REAL frame (held re-sends repeat it)
        nxt = loop.time()
        playing = False
        real_sent = 0
        last_clock = 0
        empty_since = None
        try:
            while not closed.is_set():
                # Re-read fps every tick: the pump is created BEFORE the client's config
                # arrives, so capturing it once would render at the client's fps and emit at
                # the server env's -- silent A/V drift.
                interval = 1.0 / max(1, engine.fps)
                if st.get("seg_restart"):
                    # A new turn began. The client reset its frame buffer, so this segment
                    # MUST be re-marked or it never re-enters synced pairing. Drop the stale
                    # frames: they belong to the turn the client already discarded, so
                    # delivering them would pair old lips with new audio.
                    st["seg_restart"] = False
                    playing = False
                    empty_since = None
                    real_sent = 0
                    last_clock = 0
                    while True:
                        try:
                            out_q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                sp = speaking.is_set()
                # Watchdog: if a speech_end was dropped, don't stay "speaking" forever.
                if sp and out_q.empty() and (loop.time() - st["last_audio"]) > IDLE_WATCHDOG_S:
                    speaking.clear()
                    sp = False

                # Readiness prime: hold until a small lead of frames is buffered, so the
                # voice starts in step with an avatar that can keep up.
                if not playing and sp and out_q.qsize() < lead_frames:
                    await send_frame(last, 1, last_pos)
                    nxt += interval
                    await asyncio.sleep(max(0.0, nxt - loop.time()))
                    continue

                got = None
                try:
                    got = out_q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                if got is not None:
                    last, out_kind, out_pos = got
                    if out_kind == 0:
                        last_pos = out_pos
                    if not playing:
                        playing = True
                        real_sent = 0
                        last_clock = 0
                        await _mark({"type": "video_start"})
                    real_sent += 1
                    empty_since = None
                    if real_sent - last_clock >= 2:
                        last_clock = real_sent
                        await _mark({"type": "video_clock", "frames": real_sent})
                else:
                    out_kind, out_pos = 1, last_pos   # default: a HELD re-send of `last`
                    if playing:
                        now = loop.time()
                        if empty_since is None:
                            empty_since = now
                        # End the segment only when the turn is REALLY over (speech_end AND
                        # drained), never on a brief mid-turn underflow -- that would
                        # re-segment and desync the client.
                        elif not sp and now - empty_since >= idle_grace:
                            playing = False
                            empty_since = None
                            await _mark({"type": "video_end"})
                    elif not sp:
                        # Settle to the rest pose between turns. Without this the face rests
                        # on the last SPOKEN frame (a parted mouth) and the client's close
                        # crossfade caches that as its target, making the fade a no-op.
                        last = engine.neutral_frame()
                        out_kind, out_pos = 2, 0
                await send_frame(last, out_kind, out_pos)
                nxt += interval
                await asyncio.sleep(max(0.0, nxt - loop.time()))
        except Exception:  # noqa: BLE001
            pass

    pump_task = asyncio.create_task(pump())

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                evt = json.loads(msg["text"])
                kind = evt.get("type")
                if kind == "config":
                    fps = int(evt.get("fps", fps))
                    engine.fps = fps
                    seg_samples = engine.samples_for_frames(SEGMENT_FRAMES, fps)
                    if int(evt.get("proto", 1)) >= 2:
                        proto = 2
                        await _mark({"type": "proto", "v": 2})
                    logger.info(f"[stream] config: fps={fps} proto={proto} "
                                f"seg={seg_samples} samples ({SEGMENT_FRAMES} frames)")
                elif kind == "speech_start":
                    turn_frames = 0
                    turn_pos = 0                 # proto-2 audio_pos restarts with the turn
                    st["seg_restart"] = True     # force a fresh video_start for this turn
                    speaking.set()
                    st["last_audio"] = loop.time()
                elif kind in ("reset", "speech_end"):
                    # Render the FINAL partial buffer so the last syllable isn't dropped.
                    if kind == "speech_end" and len(audio_buf) > 0:
                        f_final = max(1, math.ceil(len(audio_buf) / AUDIO_SR * fps))
                        seg_len = engine.samples_for_frames(f_final, fps)
                        pad = max(0, seg_len - len(audio_buf))
                        real_tail = len(audio_buf)   # pos must exclude the zero-pad
                        seg = (np.concatenate([audio_buf, np.zeros(pad, np.float32)])
                               if pad else audio_buf)
                        turn_frames += await render(seg, real_len=real_tail)
                    audio_buf = np.zeros(0, dtype=np.float32)
                    speaking.clear()
                    if kind == "reset":
                        # Barge-in flush: drop the interrupted turn's already-rendered frames,
                        # or the pump keeps streaming them and the avatar lip-moves with no
                        # voice (and stragglers bleed into the next turn).
                        st["seg_restart"] = True
                    if kind == "speech_end":
                        logger.info(f"[stream] turn rendered {turn_frames} frames")
                        tail = int(avatar_env("AVATAR_END_TAIL_FRAMES", "0"))
                        for _ in range(max(0, tail)):
                            enqueue(engine.neutral_frame(), 2, 0)
                continue

            data = msg.get("bytes")
            if not data:
                continue
            speaking.set()                        # defensive: audio implies a turn
            st["last_audio"] = loop.time()
            pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            audio_buf = np.concatenate([audio_buf, pcm])
            while len(audio_buf) >= seg_samples:
                seg = audio_buf[:seg_samples]
                audio_buf = audio_buf[seg_samples:]
                turn_frames += await render(seg)

    except WebSocketDisconnect:
        logger.info("Wav2Lip client disconnected.")
    except Exception:  # noqa: BLE001
        logger.exception("Wav2Lip stream error")
    finally:
        closed.set()
        await asyncio.gather(pump_task, return_exceptions=True)


if __name__ == "__main__":
    import uvicorn

    # ws_ping_interval/timeout=None, exactly as musetalk_server does. The pump now sends frames
    # continuously at `fps`, so the socket is never idle and the keepalive ping buys nothing --
    # but its write RACES the pump's high-rate send_bytes and kills the connection after a turn
    # or two (AssertionError in websockets' _drain_helper). This server got away without it only
    # while it had no pump: frames went out in bursts, so the race rarely landed. Porting the
    # pump ported the race with it.
    uvicorn.run(
        app, host="0.0.0.0", port=int(os.getenv("WAV2LIP_PORT", "8003")),
        ws_ping_interval=None, ws_ping_timeout=None,
    )
