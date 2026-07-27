"""XTTS-v2 (Coqui) engine wrapper -- the clean-lineage TTS path for the NCU track.

Same get_engine() contract as ../cosyvoice-server/tts_engine.py so app.py (below) is a
near-verbatim copy: .synthesize(text, speed) -> (wav[1,N], sr); .synthesize_stream(text, speed)
-> yields (wav_chunk, sr).

Setup friction (all pre-solved in the handoff spike, docs/NCU-CLEAN-LINEAGE-HANDOFF.md Sec 1):
- torch >=2.9 routes audio IO through torchcodec (needs system FFmpeg DLLs); monkeypatch
  torchaudio.load/save to soundfile BEFORE importing TTS.
- COQUI_TOS_AGREED=1 must be set before the first model load, or it hangs on an interactive prompt.
- zh path needs pypinyin; OpenCC t2s converts Traditional input to Simplified before synthesis
  (XTTS is zh-cn/Simplified only) -- same P43 fix CosyVoice already uses, reused verbatim.
"""
from __future__ import annotations

import os
import re

os.environ.setdefault("COQUI_TOS_AGREED", "1")

# torchcodec needs system FFmpeg DLLs this box doesn't have; force soundfile-backed IO
# (same fix jaitts/xtts spikes already used) BEFORE importing TTS pulls in torchaudio.
import torchaudio  # noqa: E402
import soundfile as _sf  # noqa: E402
import torch as _torch  # noqa: E402


def _sf_load(path, *a, **k):
    data, sr = _sf.read(str(path), dtype="float32", always_2d=True)
    return _torch.from_numpy(data.T), sr


def _sf_save(path, src, sample_rate, *a, **k):
    _sf.write(str(path), src.detach().cpu().numpy().T, sample_rate)


torchaudio.load = _sf_load
torchaudio.save = _sf_save

from TTS.api import TTS  # noqa: E402

_OPENCC_T2S = None


def _to_simplified(text: str) -> str:
    global _OPENCC_T2S
    if _OPENCC_T2S is None:
        import opencc
        _OPENCC_T2S = opencc.OpenCC("t2s")
    return _OPENCC_T2S.convert(text)


def _is_cjk(text: str) -> bool:
    return any("一" <= ch <= "鿿" for ch in text)


# Punctuation that must SURVIVE: it drives pacing and intonation, and apostrophes are part of
# English words ("don't" must not become "dont"). Everything else non-alphanumeric is stripped.
_KEEP_PUNCT = ".,?!;:'’，。？！；：、…"

# Symbols that carry MEANING get spoken, not deleted -- dropping the % from "50%" silently
# changes what the assistant says. Ordered: the number-aware rules must run before the bare ones.
_NUM_RULES_EN = [
    (re.compile(r"(\d(?:[\d,]*\d)?(?:\.\d+)?)\s*%"), r"\1 percent"),
    (re.compile(r"\$\s*(\d(?:[\d,]*\d)?(?:\.\d+)?)"), r"\1 dollars"),
    (re.compile(r"€\s*(\d(?:[\d,]*\d)?(?:\.\d+)?)"), r"\1 euros"),
    (re.compile(r"£\s*(\d(?:[\d,]*\d)?(?:\.\d+)?)"), r"\1 pounds"),
    (re.compile(r"#\s*(\d+)"), r"number \1"),
]
_NUM_RULES_ZH = [
    (re.compile(r"(\d(?:[\d,]*\d)?(?:\.\d+)?)\s*%"), r"百分之\1"),   # 50% -> 百分之50
    (re.compile(r"\$\s*(\d(?:[\d,]*\d)?(?:\.\d+)?)"), r"\1美元"),
]
# A spoken URL is useless ("h t t p s colon slash slash..."), and stripping it piecemeal leaves
# a dangling "https:". Drop the whole token.
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.I)
# Arrows go BEFORE the symbol->word map, or "=>" would come out as "equals".
_ARROWS = re.compile(r"[-=]{1,2}>|<[-=]{1,2}|[→←⇒⇐↔]")
_WORD_EN = {"&": " and ", "+": " plus ", "=": " equals ", "@": " at "}
_WORD_ZH = {"&": "和", "+": "加", "=": "等于", "@": "at"}
# Dashes become a comma so the PAUSE they imply survives; a hyphen inside a word just goes
# (well-known -> well known, which reads identically).
_DASHES = re.compile(r"\s*[—–]\s*|\s+-\s+")
# GPT tokens generated before the FIRST audio chunk is decoded -- the whole of the streaming
# first-chunk latency, and independent of text length. Coqui defaults to 20; measured in-process
# on this box: 20 -> 0.284s TTFB, 10 -> 0.176s, 5 -> 0.094s. Smaller also means more overlap-add
# joins per utterance and a slower TOTAL synthesis (20 -> RTF 0.31, 5 -> RTF 0.41), so 10 is the
# balance: half the wait, still ~3x faster than realtime so the avatar never starves.
_STREAM_CHUNK = int(os.getenv("XTTS_STREAM_CHUNK", "10"))


def _strip_symbols(text: str) -> str:
    """Remove anything XTTS reads badly, keeping meaning and prosody.

    XTTS-v2 handles symbols poorly: it spells them out ("asterisk"), stalls, or emits noise,
    and one stray '*' is enough to corrupt the sentence around it. The LLM system prompt
    already asks for no emojis/bullets/formatting, but models emit markdown, emoji and stray
    punctuation anyway -- a prompt is not an enforcement mechanism, so normalise at the last
    point before synthesis, the way _to_simplified already does for Traditional zh (P43).

    Kept: letters, digits, whitespace, sentence punctuation (ASCII + CJK), apostrophes.
    Spoken: % $ EUR GBP # & + = @ become words, so numbers keep their meaning.
    Dropped: emoji, markdown (* _ ` ~ #), brackets, pipes, slashes, arrows, bullets, math signs.
    """
    if not text:
        return text
    zh = _is_cjk(text)
    text = _URL.sub(" ", text)
    text = _ARROWS.sub(" ", text)
    for pat, rep in (_NUM_RULES_ZH if zh else _NUM_RULES_EN):
        text = pat.sub(rep, text)
    for sym, word in (_WORD_ZH if zh else _WORD_EN).items():
        text = text.replace(sym, word)
    text = _DASHES.sub(", ", text)
    # Everything still non-alphanumeric and not kept punctuation becomes a space. CJK
    # ideographs are alphanumeric to str.isalnum(), so this keeps Chinese intact.
    text = "".join(c if (c.isalnum() or c.isspace() or c in _KEEP_PUNCT) else " " for c in text)
    # " ，" / " ," left where a removed symbol sat before punctuation -- CJK marks included, or
    # a stripped （bracket） leaves the sentence-final ！ floating off the last character.
    text = re.sub(r"\s+([.,?!;:，。？！；：、])", r"\1", text)
    text = re.sub(r"([.,;:，。；：])\1+", r"\1", text)   # ",," from stripped decoration
    return re.sub(r"\s{2,}", " ", text).strip()


class XTTSEngine:
    NATIVE_SR = 24000

    def __init__(self, ref_wav: str, ref_lang: str = "zh-cn"):
        self.device = "cuda" if _torch.cuda.is_available() else "cpu"
        self.sample_rate = self.NATIVE_SR
        self._tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
        self._ref_wav = ref_wav
        # Cache conditioning latents ONCE (0.39s per the handoff spike), not per turn.
        gpt_cond_latent, speaker_embedding = self._tts.synthesizer.tts_model.get_conditioning_latents(
            audio_path=[ref_wav]
        )
        self._gpt_cond_latent = gpt_cond_latent
        self._speaker_embedding = speaker_embedding

    def _lang_for(self, text: str) -> str:
        return "zh-cn" if _is_cjk(text) else "en"

    def synthesize(self, text: str, speed: float = 1.0):
        text = _strip_symbols(text)
        if not text:
            raise ValueError("text contained no speakable characters")
        lang = self._lang_for(text)
        if lang == "zh-cn":
            text = _to_simplified(text)
        out = self._tts.synthesizer.tts_model.inference(
            text=text, language=lang,
            gpt_cond_latent=self._gpt_cond_latent,
            speaker_embedding=self._speaker_embedding,
            speed=speed,
        )
        wav = _torch.tensor(out["wav"]).unsqueeze(0)
        return wav, self.sample_rate

    def synthesize_stream(self, text: str, speed: float = 1.0):
        text = _strip_symbols(text)
        if not text:
            return    # nothing speakable (e.g. a bare "***") -- skip the piece, don't fail the turn
        lang = self._lang_for(text)
        if lang == "zh-cn":
            text = _to_simplified(text)
        chunks = self._tts.synthesizer.tts_model.inference_stream(
            text=text, language=lang,
            gpt_cond_latent=self._gpt_cond_latent,
            speaker_embedding=self._speaker_embedding,
            stream_chunk_size=_STREAM_CHUNK,
            speed=speed,
        )
        for chunk in chunks:
            yield (chunk.unsqueeze(0) if chunk.dim() == 1 else chunk), self.sample_rate


_engine: XTTSEngine | None = None


def get_engine() -> XTTSEngine:
    global _engine
    if _engine is None:
        ref = os.environ.get("XTTS_PROMPT_WAV")
        if not ref:
            raise RuntimeError("XTTS_PROMPT_WAV env var must point at a reference clip")
        _engine = XTTSEngine(ref_wav=ref)
    return _engine
