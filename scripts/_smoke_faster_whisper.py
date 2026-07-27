"""Standalone smoke test: faster-whisper transcribes a known reference clip, no pipeline."""
import sys

# Windows console is cp1252 by default; reconfigure so zh text can print (same fix main.py uses).
sys.stdout.reconfigure(encoding="utf-8")

import soundfile as sf

from faster_whisper import WhisperModel

path = sys.argv[1] if len(sys.argv) > 1 else "samples/zh_question.wav"
audio, sr = sf.read(path, dtype="float32")
assert sr == 16000, f"expected 16kHz, got {sr}"

model = WhisperModel("small", device="cpu", compute_type="int8")
segments, info = model.transcribe(audio, beam_size=1)
text = "".join(seg.text for seg in segments).strip()
print(f"[faster-whisper] lang={info.language} text={text!r}")
assert text, "empty transcript"
