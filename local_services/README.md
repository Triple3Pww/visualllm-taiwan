# local_services

The local pieces of the pipeline: the Pipecat client wrappers, the GPU model servers they
talk to, and the custom browser client.

## Pipecat client wrappers

Dropped into the pipeline by the factories in `pipeline/stages/*.py`, chosen by `.env`.

| Module | Class | Stage |
|--------|-------|-------|
| `faster_whisper_stt.py` | `FasterWhisperSTTService` | offline STT (`STT_PROVIDER=faster_whisper`), in-process on CPU, ~0 VRAM. Self-segmenting: it carries its own Silero VAD because the transport never pushes VAD frames to the STT |
| `xtts_tts.py` | `XTTSTTSService` | streaming TTS (HTTP client) against `tts/xtts-server/` |
| `avatar_client.py` | `AvatarVideoService` | the lip-sync avatar (websocket client) — **owns the A/V sync**; read it before touching sync |

`avatar_client.py` carries no engine name on purpose: it speaks the proto-2 wire contract, and
the engine sits at the other end of the socket, selected by `AVATAR_URL`.

## Servers

| Folder | Port | Interpreter | Talks to |
|--------|------|-------------|----------|
| `wav2lip_server/` | 8003 | system python | `AvatarVideoService` |
| `config_panel/` | 7870 | system python | the browser — edits `.env` + restarts the stack |

**The TTS server is not here** — it lives at **`tts/xtts-server/`** (repo root) on `:8004`, in its
own venv (`coqui-tts` pins `transformers<5` while the pipeline runs 5.x).

`wav2lip_server/` needs a checkpoint that is **not committed** (~145 MB) — see its `SETUP.md`.
There is no TensorRT path for this model; it runs plain PyTorch or the checkpoint's own
TorchScript graph.

Which server a given `.env` selects is decided in exactly one place, `service_registry.py`, which
the two PowerShell launchers and the config panel all read. Do not restate that mapping anywhere
else: two copies of it is how a launcher starts one engine while `.env` selects another.

## Browser client

`studio_client/` (`/studio/`) — a self-contained vanilla-JS page, no build step, mounted by
`pipeline/main.py`. It speaks the same `POST /api/offer` SmallWebRTC signaling as the prebuilt
`/client` bundle, and additionally does the split-mode mouth-crop compositing, the chat
transcript, and the receive-side jitter buffer + phone-loudspeaker route — all fed by
`GET /client/ice-config`.

**`/client` (the pipecat prebuilt bundle) is unsupported while `AVATAR_SPLIT=1`** — it cannot
composite, so it would show a floating mouth crop. Use `/studio/`.

## VRAM

XTTS (~2.9 GB) and Wav2Lip share one card. Neither is large, but they contend for compute during
a turn: the TTS is synthesizing while the renderer is rendering, which is why the renderer cannot
promise a frame rate and why the A/V sync is structural rather than assumed. See `PAPER-NOTES.md`
§4.
