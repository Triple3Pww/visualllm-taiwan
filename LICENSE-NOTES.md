# Licences and model origin

Two separate questions are answered here, and they have different answers: **where each
component comes from**, and **what you are allowed to do with it**. This stack is clean on the
first and *restrictive* on the second.

## Per component

| Component | Origin | Licence | Commercial use |
|---|---|---|---|
| Pipecat (orchestration) | Daily (US) | BSD-2-Clause | Yes |
| Silero VAD | Silero (RU/US) | MIT | Yes |
| faster-whisper (runtime) | SYSTRAN (FR) | MIT | Yes |
| Whisper weights | OpenAI (US) | MIT | Yes |
| OpenCC (zh conversion) | community | Apache-2.0 | Yes |
| `meta-llama/llama-4-scout` via OpenRouter | Meta (US) | Llama Community Licence | Conditional — see Meta's terms |
| **XTTS-v2** | Coqui (DE) | **CPML (Coqui Public Model Licence)** | **NO — non-commercial only** |
| **Wav2Lip weights** | IIIT Hyderabad (IN) | **Research/academic use only** | **NO** |
| Wav2Lip code | IIIT Hyderabad (IN) | MIT | Yes (code only, not the weights) |

Verify each against its upstream before relying on this table; licences change, and this one
was compiled at a point in time.

## The thing worth saying out loud

The constraint that produced this stack was about **model origin**, not about licensing. It was
satisfied — nothing here is a China-origin model or a derivative of one.

But the swap **tightened** the legal terms rather than loosening them. The components this
replaced were largely Apache-2.0, i.e. commercially usable. Two of the replacements are not:

- **XTTS-v2 is CPML — non-commercial, and permanently so.** Coqui is defunct, so there is no
  entity left who could relicense it. This will not change.
- **Wav2Lip's weights are research-only.** The code is MIT; the checkpoint is not.

So: this stack is fine for research, a paper, a demo, or internal evaluation. **It cannot be
used in a commercial product as-is**, and that is a one-way door — anyone planning to
productise this needs a different TTS and a different avatar model, which means re-doing the
part of the work the licences do not constrain.

If you need commercial terms, the two components to replace are exactly the two marked **NO**
above. Everything else already permits it.

## Ethics of the avatar

This system clones a voice from a short clip and animates a face from one photograph. Both are
cheap and both are convincing enough to mislead someone. Use a face and a voice you have the
right to use, and say that a face is synthetic when a viewer would otherwise assume it is not.

The portrait and voice reference shipped in this repo are a generic assistant identity, not a
real identifiable person's likeness.
