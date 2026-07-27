# VisualLLm (clean-lineage) — notes for a write-up

Everything needed to describe this system accurately, written for someone who did not build it.
It covers what the system is, why each component was chosen, how the pieces fit, how latency was
measured, what was measured, and what is not established.

Where a claim rests on a measurement, the measurement is in `docs/measurements/`. Where a claim
does not, it says so.

---

## 1. What this system is

A real-time conversational agent that turns a user's speech into a photoreal talking-head
answer. Speech recognition, language generation, speech synthesis and lip-synchronized video
all run streaming, end to end, on one consumer GPU. The user speaks; a face answers, in sync,
in roughly three seconds of wall time from the end of their utterance to sound in their ear.

Every stage except the language model runs locally: no audio and no video leaves the machine.

The contribution is **architectural, not model-level**. Every component is off-the-shelf. What
the system demonstrates is a way of composing them that meets a conversational latency budget
on hardware a person can own, and an audio–visual synchronization design that makes lip drift
structurally impossible rather than heuristically corrected.

### 1.1 The stack

| Stage | Component | Origin | Licence | Where it runs |
|---|---|---|---|---|
| Voice activity detection | Silero VAD | Silero (RU/US) | MIT | in-process, CPU |
| Speech-to-text | faster-whisper (CTranslate2 Whisper `small`, int8) | SYSTRAN (FR) / OpenAI (US) | MIT | in-process, CPU |
| Language model | `meta-llama/llama-4-scout` via OpenRouter, pinned to Groq | Meta (US) | Llama Community | cloud |
| Text-to-speech | XTTS-v2 | Coqui (DE) | **CPML — non-commercial** | local server `:8004`, GPU |
| Talking head | Wav2Lip | IIIT Hyderabad (IN) | **research-only weights** | local server `:8003`, GPU |
| Orchestration | Pipecat 1.3.0 | Daily (US) | BSD-2 | in-process |
| Transport | WebRTC (aiortc), VP8 video + Opus audio | — | — | in-process |

Three processes: the pipeline (which also serves the browser client), the TTS server, and the
avatar server. They are separate processes because two of them own GPU models with incompatible
Python dependencies — not for scaling reasons.

---

## 2. Why these components — the lineage constraint

This stack exists to satisfy one requirement: **no model of Chinese origin, including
derivatives of Chinese base models.** It is a fork of a system whose default components were
largely Chinese-origin, and each stage was replaced independently.

| Stage | Replaced | With | What the swap cost |
|---|---|---|---|
| STT | SenseVoice + a streaming zipformer endpoint detector | faster-whisper + Silero VAD | Not measured comparatively. The replacement needed its own endpoint detector — see below. |
| TTS | CosyVoice (streaming, on vLLM) | XTTS-v2 | **Licence:** Apache-2.0 → CPML non-commercial, permanently. |
| Avatar | MuseTalk (256 px mouth region) | Wav2Lip (96 px) | **Visible quality.** A real regression, discussed in §7. |
| LLM | — | unchanged | Nothing; it was already clean. |

### 2.1 The STT replacement forced a design constraint

This pipeline's transport never pushes VAD user-start/stop frames to the STT — turn-taking is
decided downstream, semantically, by Pipecat's Smart Turn analyzer. A conventional segmented STT
service therefore receives audio and *never fires*, because nothing ever tells it the user
stopped.

So the STT must **self-segment**: `faster_whisper_stt.py` runs its own Silero VAD purely as an
endpoint detector, and transcribes each buffered utterance when that endpoint trips. This is a
structural property of the architecture, not a preference — any STT swapped in here must carry
one.

A related, less obvious cost: a streaming STT that does not declare its own latency inherits
Pipecat's default estimate for a *cloud* service. In the predecessor system that was a flat
1.0 s of dead wait on every single turn, spent after the transcript was already in hand. The
lesson generalizes: **a default that describes someone else's service is billed to you silently.**

### 2.2 The licence inversion

Worth stating plainly because it inverts the usual expectation: the constraint was about model
*origin*, and it was satisfied — but the swap made the system **more legally restricted**, not
less. XTTS-v2 is CPML, non-commercial, and permanently so (Coqui is defunct, so no entity
remains that could relicense it). Wav2Lip's weights are research-only. What they replaced was
largely Apache-2.0.

The stack is fine for research, a paper, a demo, or internal evaluation. It cannot be used
commercially as-is. Full table: `LICENSE-NOTES.md`.

### 2.3 The honest framing of the avatar

**No open-weights, non-Chinese, real-time, photoreal 2D talking-head model exists** that matches
what was replaced. Wav2Lip is the answer to a constraint, not an upgrade. Anyone reporting on
this system should say so rather than presenting the swap as neutral.

---

## 3. Streaming architecture

The pipeline is a linear Pipecat graph; frames stream through it:

```
mic → transport.input() (+ Silero VAD) → STT → aggregator.user()
    → LLM (streamed, sentence-aggregated) → TTS → Avatar → TtfoMeter
    → transport.output() → browser
      aggregator.assistant() records the bot turn
```

**Every stage overlaps its successor.** The language model's first sentence reaches the
synthesizer before the rest of the answer has been generated; the synthesizer's first audio
chunk reaches the renderer before that sentence has finished synthesizing; the renderer's first
frames reach the browser before the reply is complete.

This is the whole reason the budget is reachable. A serial composition of the *same* components
— transcribe, then generate, then synthesize, then render — would spend the three-second budget
several times over, because each stage's full-output latency scales with the length of the
reply. Streaming replaces "sum of stage durations" with "sum of stage *first-output* latencies",
and only the latter is bounded.

Two consequences that shape the rest of the design:

- **The first sentence is special.** Only its latency reaches the user. Everything after it is
  synthesized and rendered while earlier audio is still playing.
- **Latency is dominated by fixed costs, not throughput.** Once the pipeline is streaming, going
  faster means removing fixed waits, not making models faster.

---

## 4. Audio–visual synchronization

### 4.1 The problem is created by running locally

A cloud architecture never faces this: the synthesizer and the renderer are different machines.
Here they **contend for the same GPU**. The renderer therefore *cannot promise a frame rate* —
its throughput depends on what the synthesizer happens to be doing. Any design that assumes a
stable frame rate will drift.

### 4.2 The design: each frame declares the audio it covers

Every frame the avatar server sends is self-describing. It carries a 16-byte header:

```
struct: "<4sB3xQ"    →   magic "MTF2" | kind:u8 | 3 pad | audio_pos:u64 (little-endian)

kind      0 = real render, 1 = held re-send, 2 = idle/neutral
audio_pos cumulative 16 kHz samples of this turn's audio covered once this frame is shown
```

The client releases voice **paired to `audio_pos`** — the renderer's own account of what it
rendered — rather than computing a position from frame index and frame rate.

The argument worth making: this converts synchronization from something *maintained* into
something *carried in the data*. Index arithmetic (`frame i ↔ audio i/fps`) is correct only
while the two processes agree on `fps` and no frame is dropped or repeated. Both assumptions
fail in practice — a config change can leave the two processes on different frame rates, and a
contended GPU produces held frames. Under a declared `audio_pos`, neither can shift the mapping,
because the mapping is not being recomputed.

Held frames are likewise *declared* (`kind=1`) rather than inferred. The predecessor guessed
them by byte-comparing consecutive frames — correct almost always, and silently wrong when a
genuinely identical frame occurred.

### 4.3 Video-master vs audio-master

Two strategies, `AVATAR_SYNC_MODE`:

- **`steady` (used for all measurements here)** — video-master. The voice is buffered and
  released paced to the frames the server reports rendering. The start is synchronized. If the
  render underflows, **the voice pauses** and the lips stay correct.
- **`live`** — audio-master. The voice is forwarded immediately and the lips are best-effort,
  trailing ~0.75 s. It never pauses.

This is a genuine trade, not a default with a wrong side: the failure modes are a brief pause
versus a persistent lip lag, and which is worse is a perceptual judgement.

**A note that matters for describing failures accurately:** "the lips drift behind the voice" is
`live`-mode language. Under `steady`, the same underlying condition — the renderer falling below
the frame budget — appears as a *voice pause*. The same root cause presents as two different
symptoms depending on the mode.

### 4.4 One coupling that is load-bearing

Pipecat only reads the per-frame sync tags when the transport is **non-live**. With
`video_out_is_live=True` the tagged frames are silently dropped and the video free-runs. So
`video_out_is_live` is derived from the sync mode rather than set independently. A silent no-op
is the failure mode here, not an error.

---

## 5. Measurement methodology

### 5.1 The waterfall

`scripts/measure` attributes latency across ~11 stages from the true microphone moment to the
user's ear. Each row is tagged with its source:

| Row | Source |
|---|---|
| Capture: speech-end → t0 | driver (pre-t0) |
| STT finalize → LLM · LLM first token · LLM→TTS flush · TTS first chunk · Avatar first frame · lead-hold | pipeline log |
| Transport + encode + network | headless WebRTC probe (arrival) |
| Browser jitter buffer | browser `getStats` beacon |
| Browser decode + playout | browser WebAudio onset beacon |

A row whose anchor is missing renders **`unknown`**. It is never backfilled and never estimated
into the total. This is deliberate: a fabricated row is worse than an absent one.

### 5.2 TTFO is structurally blind to half the delay

The project's headline metric, TTFO, measures end-of-turn → first output. **Its stopwatch starts
at t0, so it can never see the cost of *deciding* t0.**

What the user actually feels is `pre-t0 + post-t0`. In the predecessor system that blind spot
concealed a full second of dead wait per turn (§2.1) — a real, felt delay that the metric was
constitutionally unable to report. Any latency claim about a conversational system should say
which side of t0 it covers.

### 5.3 Check a row against its physics floor before optimising it

The single most useful rule the harness produced. A row far above its floor is more likely to be
an instrument error than a system cost. In the predecessor system a "transport" row read 0.41 s
over a loopback hop whose physical floor is ~0.03 s — 13× over budget. It was the measuring
instrument, not the network; the real transport cost was ~0.13 s and already at its floor. The
knob the row named as its lever could not have moved it in any case, because it capped video
bitrate while the voice travels on a separate audio track.

Corollary: **instrument the seam rather than arguing about it.**

### 5.4 A measured difference is not automatically a perceived one

The predecessor system twice produced a *measured* waveform difference, inferred a perceptual
defect from it, and shipped a change the human eye then rejected — and once, the reverse: a
config rejected on measurement grounds was in fact fine to look at. The rule that survives is
symmetrical: the human eye is the arbiter in **both** directions, and a difference you can
measure is not yet a difference anyone can perceive.

This is why the run below was gated on a human watching the avatar render *before* any number
was recorded. The harness cannot see a sheared or squashed picture — in the predecessor system,
four green offline tests passed while the delivered video was visibly broken.

### 5.5 Two traps in the harness itself

- `--btail` must exceed the bot's reply length, or each driven turn interrupts the previous one,
  the render row inflates, and the result fakes a "session degradation" effect that is not there.
- `--blead` must exceed the ICE handshake (~5 s), or the first turn of every run is lost.

Both are checked in the run below rather than assumed.

---

## 6. Results

**Hardware: NVIDIA RTX 5060 Ti, 16 GB (Blackwell), Windows 11. This is not your machine.**
Full conditions: `docs/measurements/environment.md`. Raw data: `docs/measurements/zh_run_01.json`.

5 driven turns, Mandarin, one session, commit `70547d5`.

### 6.1 Latency waterfall (median over 5 turns)

| Stage | Δ | cumulative | Source |
|---|---|---|---|
| Capture: speech-end → t0 | +2.15 s | 2.15 s | driver — **artifact, see 6.3** |
| STT finalize → LLM | +0.00 s | 2.15 s | log |
| LLM first token | +0.69 s | 2.84 s | log |
| LLM → TTS (sentence-1 flush) | +0.01 s | 2.86 s | log |
| TTS synth first chunk | +0.27 s | 3.13 s | log |
| Avatar render (first frame) | +0.49 s | 3.61 s | log |
| TTS → bot-start (steady lead-hold) | +0.00 s | 3.62 s | log |
| Transport + encode + network | +0.17 s | 3.79 s | probe |
| Browser jitter buffer | `unknown` | — | not measured this run |
| Browser decode + playout | +0.15 s | 3.94 s | **estimate**, see 6.3 |
| **END-TO-END, user hears** | | **3.94 s** | |

### 6.2 Time-to-first-output (post-t0)

TTFO — end-of-turn to the voice starting, which is the synchronized A/V start under `steady`:

| | value |
|---|---|
| median | **1.465 s** |
| p95 | 1.520 s |
| per-turn | 1.465 / 1.428 / 1.522 / 1.419 / 1.513 s |
| target | 3.0 s — **PASS on every turn** |

Session degradation (warm − fresh): **+0.00 s**. Turn 5 is as fast as turn 1.

Stage medians, t0-relative: LLM receives 0.001 s · LLM first token 0.692 s · TTS receives
0.704 s · TTS first chunk 0.975 s · first rendered frame 1.461 s · bot starts 1.465 s · client
arrival 1.633 s.

### 6.3 What these numbers do and do not say

- **The 2.15 s Capture row is a driver artifact, not a system cost.** The synthetic prompt
  contains a comma pause, and the turn analyzer re-polls once per pause: the trace shows a
  `COMPLETE` at −1.93 s that did not end the turn, then the real one at −0.10 s. Real human
  speech does not produce this. Pre-t0 latency must be judged from `--observe` on real speech.
- **The browser rows are estimates.** No real browser was in the loop (`--no-browser`), so the
  jitter row is honestly `unknown` and the playout row is the probe's estimate. Rows from
  `STT finalize` through `Transport` are measured.
- **The end-to-end figure inherits both caveats.** The measured, defensible number from this run
  is the post-t0 TTFO of **1.465 s median**.

### 6.4 TTS real-time factor

Recorded because TTFB cannot detect a synthesizer that falls behind its own output:

| Case | chars | audio | wall | **RTF** | TTFB |
|---|---|---|---|---|---|
| short | 10 | 2.55 s | 1.00 s | **0.391** | 0.314 s |
| medium | 38 | 7.66 s | 2.64 s | **0.345** | 0.157 s |
| long | 85 | 17.92 s | 7.70 s | **0.429** | 0.165 s |

All well below 1.0, which is what makes the run valid. On CPU the same engine posts a *better*
TTFB (0.51–0.67 s) at RTF up to 2.96 — it answers sooner and then cannot keep up, so the voice
pauses mid-reply. **For any streaming TTS, report RTF alongside TTFB;** TTFB measures when the
first sample lands, not whether the rest arrives in time.

---

## 7. Limitations

Stated at full weight, because each is load-bearing for how the system should be described.

**Avatar quality is a real regression.** Wav2Lip renders a 96×96 px face crop — an architectural
constant of the model, not a setting. It is visibly softer than the 256 px alternative it
replaced, and that alternative was preferred on sight. This is the honest cost of the lineage
constraint, and no amount of transport or resolution tuning addresses it: the animated mouth is
generated at 96 px regardless of the delivered frame size.

**No clean-lineage replacement exists at the quality level of what was removed.** This is a gap
in the open-weights landscape, not an engineering shortfall in this system.

**Licensing is more restrictive than what it replaced** (§2.2). Non-commercial, permanently.

**One GPU, shared.** The synthesizer and renderer contend; the renderer cannot promise a frame
rate. Under `steady` a render shortfall becomes an audible voice pause. A dedicated avatar GPU
is the structural fix and was not available.

**The evidence base is thin.** One machine, one session, one language, one question, five turns,
one portrait. No comparison against another stack. No accuracy, intelligibility, or subjective
quality measurement of any kind. This demonstrates a latency architecture; it is not a study,
and should not be written up as one.

**Not measured at all:** transcription accuracy, speech naturalness, lip-sync accuracy against
ground truth, behaviour under sustained multi-turn load, behaviour on other hardware, and any
comparison to the components that were replaced.

**Operationally:** single-client (a second browser displaces the first), unauthenticated,
Windows-only in practice, and the microphone stays live so speakers cause the system to
transcribe its own voice.

---

## 8. Reproduction

From a clean clone, following `SETUP.md` (three environments — the TTS server cannot share the
pipeline's, and the avatar checkpoint is a separate download):

```bash
python -m pip install -r requirements.txt          # pipeline
python -m scripts.preflight                        # proves imports, needs no keys/network
```

Then bring the stack up in order and measure:

```powershell
.\scripts\launch.ps1                               # TTS -> avatar -> pipeline -> panel
```

```bash
python -m scripts.measure --turns 5 --btail 60 --blead 8
```

Before trusting the output: confirm the TTS server reports `"device":"cuda"` on `/health`, watch
one turn render in a browser at `/studio/`, and read §5.5 for the two `--btail`/`--blead` traps.
Add `--observe` and speak real sentences to judge anything pre-t0.

---

## 9. Figures and tables available

Liftable directly into a write-up:

| # | What | Where | Shows |
|---|---|---|---|
| 1 | Stack table | §1.1 | Component, origin, licence, placement — the system in one view |
| 2 | Lineage/replacement table | §2 | What each swap replaced and what it cost |
| 3 | Pipeline diagram | §3 | The linear streaming graph; supports the overlap argument |
| 4 | Frame-header layout | §4.2 | The synchronization contract, concretely |
| 5 | Latency waterfall | §6.1 | Per-stage attribution, with sources and caveats |
| 6 | TTFO summary | §6.2 | The headline result, with per-turn spread |
| 7 | RTF table | §6.4 | Why TTFB alone is insufficient for streaming TTS |

The raw run is `docs/measurements/zh_run_01.json`; conditions are `environment.md` beside it.
`scripts/measure/report.py` also emits `docs/measure_data.js`, a machine-readable form of the
same run.
