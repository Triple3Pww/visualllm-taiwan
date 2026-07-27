"""Standalone smoke test: drive the wav2lip server's /stream websocket end-to-end
(proto-2 handshake, real audio in, real frames out) -- not just the offline render_segment call.
"""
import asyncio
import json
import struct
import sys

import numpy as np
import soundfile as sf
import websockets

WS_URL = "ws://127.0.0.1:8003/stream"
CLIP = sys.argv[1] if len(sys.argv) > 1 else "samples/zh_question.wav"


async def main():
    audio, sr = sf.read(CLIP, dtype="int16")
    assert sr == 16000

    async with websockets.connect(WS_URL, max_size=None) as ws:
        await ws.send(json.dumps({"type": "config", "proto": 2}))
        # The pump streams idle frames from the moment the socket opens (so the face is alive
        # before any speech), so the ack is not necessarily the FIRST message back -- skip any
        # binary frames while waiting for it rather than assuming message order.
        ack = None
        while ack is None:
            msg = await ws.recv()
            if isinstance(msg, str):
                ack = json.loads(msg)
        print("handshake ack:", ack)
        assert ack == {"type": "proto", "v": 2}

        await ws.send(json.dumps({"type": "speech_start"}))
        # Send the whole clip as raw PCM16 bytes, chunked.
        pcm = audio.tobytes()
        chunk = 3200  # 100ms @16k
        for i in range(0, len(pcm), chunk):
            await ws.send(pcm[i:i + chunk])
            await asyncio.sleep(0.02)
        await ws.send(json.dumps({"type": "speech_end"}))

        frames = []
        try:
            async with asyncio.timeout(8):
                while True:
                    msg = await ws.recv()
                    if isinstance(msg, str):
                        continue        # A/V-sync marker (video_start/clock/end), not a frame
                    # Must match wav2lip_server/app.py's FRAME_HDR (the proto-2 header): 16 bytes.
                    magic, kind, audio_pos = struct.unpack("<4sB3xQ", msg[:16])
                    assert magic == b"MTF2"
                    payload = msg[16:]
                    frames.append((kind, audio_pos, len(payload)))
                    if len(frames) >= 15:
                        break
        except TimeoutError:
            pass

        print(f"received {len(frames)} frames")
        assert frames, "no frames received"
        print("first 3:", frames[:3])
        # Exact size, not just non-zero -- a header/framing mismatch (found live once already)
        # produces a short-by-N-bytes payload that only breaks downstream at the reshape step.
        # /health's `frame` is the server's own account of its wire size, and covers BOTH modes:
        # the fixed square mouth crop under AVATAR_SPLIT=1, and the portrait at its own aspect
        # (NOT a square, and not AVATAR_SIZE on both axes) under AVATAR_SPLIT=0. This used to
        # read /overlay-assets and assume 512 when that 404'd, which was wrong for any
        # AVATAR_SIZE != 512 and is wrong for every non-square portrait.
        import urllib.request
        with urllib.request.urlopen("http://127.0.0.1:8003/health") as r:
            fw, fh = json.load(r)["frame"]
        expected = fw * fh * 3
        assert all(p == expected for _, _, p in frames), f"payload size != {expected}"


asyncio.run(main())
