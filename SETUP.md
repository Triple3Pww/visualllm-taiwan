# Setup

Three environments, because they cannot be one: the pipeline runs `transformers` 5.x while
coqui-tts pins `<5`, and the avatar server wants its own torch build. Install them in order.

Windows-oriented throughout — the launchers are PowerShell and the paths below are Windows
paths. Nothing is fundamentally Windows-only except those, but nobody has run it elsewhere,
so treat Linux as untested rather than supported.

## 0. What you need

- **Python 3.11**
- **An NVIDIA GPU with CUDA.** Not optional: see step 2.
- **An OpenRouter API key** (https://openrouter.ai/keys) — the LLM is the one cloud stage.
- ~4 GB of disk for weights.

## 1. The pipeline environment (system Python)

```powershell
python -m pip install -r requirements.txt
```

Whisper weights download on first use and cache under `~/.cache/huggingface`.

Verify every fragile import resolves — this needs no keys and no network:

```powershell
python -m scripts.preflight
```

## 2. The TTS server (its own venv)

```powershell
python -m venv E:\Claude\_envs\xtts
E:\Claude\_envs\xtts\Scripts\python.exe -m pip install -r tts\xtts-server\requirements.txt
```

Use a real path, **not one under `%TEMP%`** — Windows cleans that directory and will leave you
with a venv missing its `pyvenv.cfg`.

Three things about this install that will otherwise cost you an afternoon, all documented at
the top of that requirements file:

- **The GPU is not optional.** On CPU torch, XTTS generates *slower than realtime* (measured
  RTF 1.58 short / 2.96 long — a 9.9 s reply took 29.3 s), so a streaming turn underruns and
  the voice pauses mid-sentence. Its CPU TTFB (0.51–0.67 s) looks *better* than a healthy GPU
  run, because TTFB measures when the first sample lands, not whether the rest keeps up. **If
  you benchmark this, measure RTF.**
- **`torch` / `torchaudio` / `torchcodec` are a matched set** (`2.11.0+cu128`). Installing one
  alone breaks the others.
- **`torchcodec` is never imported at runtime.** It exists only to satisfy an import *presence*
  check (`find_spec(...) is not None`). A torchcodec whose DLL fails to load is fine here — do
  not go hunting for a loadable one.

## 3. The avatar server

It runs in the **pipeline's** environment, so it only needs its own packages plus a checkpoint.

```powershell
python -m pip install -r local_services\wav2lip_server\requirements.txt
```

Then fetch the checkpoint (~145 MB, deliberately not committed):

```powershell
python -m pip install gdown
mkdir local_services\wav2lip_server\checkpoints
python -m gdown "https://drive.google.com/uc?id=15G3U08c8xsCkOqQxE38Z2XXDnPcOptNk" -O local_services\wav2lip_server\checkpoints\wav2lip_gan.pth
```

The Drive link can rate-limit; if it does, wait or download it in a browser to that path.

**Packaging note, worth knowing before it confuses you:** the file behind that ID is a
**TorchScript-scripted module**, not the `{"state_dict": ...}` dict the original Wav2Lip repo
expects — Google Drive contents drift over the years. `app.py` tries `torch.jit.load()` first
and falls back to the plain-dict path, so either packaging works with no code change.

## 4. Configure

```powershell
copy .env.example .env
```

Then set `OPENROUTER_API_KEY` in `.env`. Everything else has a working default.

`.env` holds only the knobs that are still a real choice. Settled values live as code
defaults and are listed, with their reasoning, in the trailing block of `.env.example` — that
block is the authoritative record of what is a default and why.

## 5. Run

```powershell
.\scripts\launch.ps1
```

That brings up TTS → avatar → pipeline → config panel and opens `/studio/`. The launcher window
is the off switch: press Enter (or close it) to stop everything.

To run a stage by hand, see the three commands in [`README.md`](README.md#quickstart). One
detail matters there: **`XTTS_PROMPT_WAV` must be an absolute path in the OS environment before
the TTS server starts.** The server's working directory is its own folder, so a repo-relative
path resolves one level too deep and dies with a bare libsndfile "System error". The launchers
absolutize it for you; a hand-started server does not.

## 6. Using your own face and voice

**Portrait.** Put an image in `assets/`, then bake its face box — the runtime server has no
face detector, by design, so the box is computed once, offline:

```powershell
python -m venv E:\Claude\_envs\w2l_prep
E:\Claude\_envs\w2l_prep\Scripts\python.exe -m pip install -r local_services\wav2lip_server\prep\requirements.txt
E:\Claude\_envs\w2l_prep\Scripts\python.exe local_services\wav2lip_server\prep\detect_face.py assets\your_portrait.png
```

(Its own venv because it pins `mediapipe<0.10.30` for the legacy `solutions` API.)

Then point `AVATAR_REF` and `AVATAR_BBOX_JSON` at the two files.

A non-square portrait is fine — the delivered frame keeps the source aspect ratio. A **static**
portrait is required: the face box is computed once, so a moving source would drift out of it.

**Voice.** XTTS clones zero-shot from a single clean clip, 6–20 s, no transcript needed. Put it
in `tts/xtts-server/` and point `XTTS_PROMPT_WAV` at it.

To make the pair swappable from the config panel, add them as an entry in
`local_services/config_panel/server.py::PRESETS`.

Only use a face and a voice you have the right to use. A portrait plus a voice clip of a real
person is a working impersonation kit.

## Troubleshooting

| Symptom | Cause |
|---|---|
| Avatar shows, bot silent | `:8004` is not up. The pipeline log says "Cannot connect to host". |
| Voice pauses mid-reply | XTTS is on CPU. Check the TTS server log names a CUDA device. |
| "Server not reachable at :8003" | Avatar server down — most often the checkpoint was never fetched (step 3). |
| White page at `/studio` | Open it **with** the trailing slash: `/studio/`. |
| Junk user turns, bot interrupts itself | The mic is hearing the speakers. Use headphones. |
| Avatar frozen after a reconnect | The avatar server is single-client. Close the other tab fully. |
