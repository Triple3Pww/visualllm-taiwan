# VisualLLm (clean-lineage)

A real-time conversational agent that turns your speech into a photoreal talking-head answer —
speech recognition, language model, speech synthesis, and lip-synchronized video — streaming
end to end on a single consumer GPU. You talk; a face answers, in sync, in about three seconds.

Everything except the language model runs locally: no audio and no video leaves the machine.

**No component here is a China-origin model or a derivative of one.** That constraint is the
reason this repo exists as a separate stack; what it cost is written down honestly in
[`PAPER-NOTES.md`](PAPER-NOTES.md) §2 and §7, not glossed over.

## The stack

| Stage | Component | Origin | Runs |
|-------|-----------|--------|------|
| VAD | Silero VAD | Silero (RU/US, MIT) | in-process, CPU |
| STT | faster-whisper (CTranslate2 Whisper) | SYSTRAN (FR) / OpenAI (US) | in-process, CPU |
| LLM | `meta-llama/llama-4-scout` via OpenRouter, pinned to Groq | Meta (US) | cloud |
| TTS | XTTS-v2 | Coqui (DE) | local server, `:8004`, **GPU** |
| Avatar | Wav2Lip | IIIT Hyderabad (IN) | local server, `:8003`, GPU |

Licences differ sharply between these — two of them forbid commercial use. See
[`LICENSE-NOTES.md`](LICENSE-NOTES.md) before building anything on this.

## Ports

| Port | What |
|------|------|
| 7860 | the pipeline, and the browser client at **`/studio/`** (trailing slash required) |
| 8003 | avatar server |
| 8004 | TTS server |
| 7870 | web config panel — edit `.env` and restart from a browser |

## Quickstart

Install first — see [`SETUP.md`](SETUP.md); it is not `pip install -r requirements.txt` alone,
because the TTS server needs its own virtualenv and the avatar needs a checkpoint download.

Then, from the repo root:

```powershell
.\scripts\launch.ps1        # brings up TTS -> avatar -> pipeline -> config panel, opens /studio/
```

Or start the three processes yourself, in this order:

```powershell
# 1. TTS  (from tts\xtts-server, with XTTS_PROMPT_WAV set to an ABSOLUTE path)
E:\Claude\_envs\xtts\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8004

# 2. Avatar
python -u -m local_services.wav2lip_server.app

# 3. Pipeline
python -m pipeline.main      # then open http://localhost:7860/studio/
```

Check the wiring without keys or network at any time:

```bash
python -m scripts.preflight
```

## Measuring it

The repo ships the latency harness used to produce the figures in `PAPER-NOTES.md` §6 — an
~11-stage waterfall from the moment you stop speaking to the moment sound reaches your ear:

```bash
python -m scripts.measure --turns 5 --btail 60
```

Read `PAPER-NOTES.md` §5 before trusting a row: the harness has two traps that produce
plausible-looking wrong numbers, and TTFO is structurally blind to everything before
end-of-turn.

## Configuration

`.env` holds the knobs that are still a real choice; everything decided is a code default,
listed with its reasoning in the trailing block of [`.env.example`](.env.example). Copy that
file to `.env` and set `OPENROUTER_API_KEY`.

The config panel at `:7870` edits `.env` in place (comments preserved) and restarts the right
services. Which server a given `.env` selects is decided in exactly one place,
`local_services/service_registry.py`, which the launchers and the panel all read.

## Limitations

Stated plainly, because each one will otherwise be discovered the hard way:

- **The avatar's mouth is 96×96 px.** That is an architectural constant of Wav2Lip, not a
  setting. It is visibly softer than what a larger-crop model produces. This engine is the
  answer to a constraint, not an upgrade.
- **XTTS needs a GPU.** On CPU it generates slower than realtime and the voice pauses
  mid-reply — while its TTFB still looks good, so the obvious metric will not warn you.
- **The TTS and the renderer share one GPU**, so the renderer cannot promise a frame rate.
  This is why A/V sync here is structural rather than assumed (`PAPER-NOTES.md` §4).
- **Single-client and unauthenticated.** The avatar server serves one connection; a second
  browser tab displaces the first. Do not expose this without putting something in front of it.
- **Windows-only** in practice. The launchers are PowerShell and the paths are Windows paths.
- **Use headphones.** Barge-in is on by default and the mic stays live, so on speakers the
  system transcribes its own voice.
