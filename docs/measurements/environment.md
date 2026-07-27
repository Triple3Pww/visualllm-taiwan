# Measurement environment

The conditions `zh_run_01.json` was taken under. Read this before quoting any number from it:
the figures describe **this** machine, and two of the rows are not what they first appear.

- **Date:** 2026-07-28
- **Commit:** `70547d5`
- **GPU:** NVIDIA GeForce RTX 5060 Ti, 16 GB (Blackwell, sm_120), driver 591.44
- **OS:** Windows 11 Pro
- **Python:** 3.11.9 (pipeline); XTTS in its own venv, torch 2.11.0+cu128

## Stack

| Stage | Component | Where |
|---|---|---|
| VAD | Silero | in-process |
| STT | faster-whisper `small`, device `cpu`, `int8`, endpoint silence 0.6 s | in-process |
| LLM | `meta-llama/llama-4-scout` via OpenRouter, `provider.only=Groq` | cloud |
| TTS | XTTS-v2, **device `cuda`** (confirmed via `/health`) | `:8004` |
| Avatar | Wav2Lip, `wav2lip_gan.pth` | `:8003` |

## Config

`LANGUAGE=zh`, `AVATAR_SIZE=512`, `AVATAR_FPS=14`, `AVATAR_SPLIT=0`, `AVATAR_LEAD_FRAMES=14`
(code default), `AVATAR_SYNC_MODE=steady` (code default), `AVATAR_BATCH=8`,
`OPENROUTER_MAX_TOKENS=500`, `ALLOW_INTERRUPTIONS=1`, `ECHO_GUARD=0`.

Portrait: `assets/avatar_studio_match.png` (square) → delivered frame **512×512**, confirmed by
the avatar server's `/health` (`frame: [512, 512]`).

## How it was driven

```
python -m scripts.measure --no-browser --turns 5 --btail 60 --blead 8
```

5 turns, one session, all from the same synthetic Mandarin prompt
(`samples/zh_question.wav` — "什麼是人工智慧? 請詳細說明。").

`--btail 60` exceeds the bot's reply length; below that each turn interrupts the last and the
render row inflates into a fake "session degradation". `--blead 8` clears the ~5 s ICE
handshake, so no turn is lost. Both were checked, not assumed.

## XTTS real-time factor (measured separately, same session)

| Case | chars | audio | wall | **RTF** | TTFB |
|---|---|---|---|---|---|
| short | 10 | 2.55 s | 1.00 s | **0.391** | 0.314 s |
| medium | 38 | 7.66 s | 2.64 s | **0.345** | 0.157 s |
| long | 85 | 17.92 s | 7.70 s | **0.429** | 0.165 s |

RTF is recorded because TTFB cannot distinguish a healthy stream from one that under-runs: on
CPU this engine answers its first chunk *faster* (0.51–0.67 s) while generating slower than
realtime, so the voice pauses mid-reply. All three cases here are far below 1.0, which is what
makes this run valid.

## Two rows that do NOT mean what they look like

**The 2.15 s Capture row is a driver artifact, not a system cost.** It is the pre-t0 span
(end of speech → turn fires). The synthetic prompt contains a comma pause, and Smart Turn
re-polls once per VAD pause: the trace shows a `COMPLETE` at −1.93 s that did *not* end the
turn, then the real one at −0.10 s. Real human speech does not produce this. **Judge pre-t0
only from `--observe` on real speech**; the harness's own documentation says so, and this run
is a textbook instance.

**The browser rows are estimates.** `--no-browser` means no real Chromium and no playout
beacon, so "Browser jitter buffer" is honestly `unknown` and "Browser decode + playout"
(0.15 s) is the probe's estimate, not a measurement. Only the log-derived and probe rows
(through Transport) are measured here.

Everything from `STT finalize` through `Transport + encode + network` is measured.

## Not established by this run

One machine, one session, one language, one question, five turns, one portrait. This is a
demonstration of the architecture's latency, not a study. No comparison against another stack
was run, and no quality or accuracy measurement of any kind was taken.
