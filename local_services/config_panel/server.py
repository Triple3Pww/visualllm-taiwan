"""Config panel: a tiny web UI to view/edit .env and restart the pipeline, so the system
can be reconfigured from a browser (incl. remotely over Tailscale) without hand-editing the
file or touching the shell. Stdlib only; single-client; reads/writes the repo .env IN PLACE,
preserving comments + inline annotations (it only swaps the VALUE of known keys).

Run from the repo root with the SYSTEM python (the one that has pipecat, since Restart spawns
`python -m pipeline.main`):   python -m local_services.config_panel.server   -> http://localhost:7870
ASCII-only source.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from local_services import service_registry

PORT = 7870
REPO = Path(__file__).resolve().parents[2]   # .../visualllm
ENV = REPO / ".env"
_HTML = Path(__file__).parent / "index.html"
# Raw stdout/stderr of the panel-restarted pipeline. Lives with every other log under logs\
# (it used to be a stray scratchpad_pipeline.log in the repo root).
_PIPELINE_LOG = REPO / "logs" / "pipeline_restart.out.log"

# The page is one card per SECTION, in this order -- the same split .env uses, so the file and
# the panel read the same way. Within a card the curated fields show and the advanced ones fold
# into a <details>, which is why a stage's knobs are never spread across two places.
# `cards` names the action cards (preset / split) that belong to that section;
# those restart a service rather than just writing .env, so they stay separate controls.
SECTIONS = [
    {"id": "core",     "label": "Core",              "cards": []},
    {"id": "turn",     "label": "Turn-taking",       "cards": []},
    {"id": "stt",      "label": "Speech to text",    "cards": []},
    {"id": "llm",      "label": "Language model",    "cards": []},
    {"id": "tts",      "label": "Voice (TTS)",       "cards": []},
    {"id": "avatar",   "label": "Avatar",            "cards": ["presetCard", "avatarSplitCard"]},
    {"id": "delivery", "label": "Delivery / network", "cards": []},
]

# Fields the panel exposes. group: curated | advanced. section: which SECTIONS card it lands in.
# type: select -> options; text -> free.
# Each maps 1:1 to a .env KEY. Unknown keys in .env are left untouched.
#
# "when": show the field only if every listed key currently holds one of the listed values
# (evaluated CLIENT-side against unsaved edits too, so it reacts as you change provider).
# A "*substr*" value matches by substring. Hidden != disabled: a hidden field's .env value is
# left exactly as it was, so switching provider never rewrites the other provider's setup.
#
# Settled knobs are NOT here -- they are code defaults (see .env.example's trailing block).
FIELDS = [
    # --- curated (the ones changed most) ---
    {"key": "LANGUAGE", "group": "curated", "section": "core", "label": "Language", "type": "select",
     "options": ["zh", "en"],
     "help": "STT/LLM/voice language. Sets the Whisper language, the LLM system prompt and the "
             "connect greeting together."},
    {"key": "ALLOW_INTERRUPTIONS", "group": "curated", "section": "core", "label": "Barge-in", "type": "select",
     "options": ["1", "0"],
     "help": "1 = your speech cuts the bot off mid-reply and flushes the turn; 0 = it always finishes."},

    {"key": "STT_PROVIDER", "group": "curated", "section": "stt", "label": "STT provider", "type": "select",
     "options": ["faster_whisper", "deepgram"],
     "help": "faster_whisper = local, offline, on the CPU (default -- no audio leaves the "
             "machine); deepgram = cloud streaming, needs a key and a network round-trip."},
    {"key": "FASTER_WHISPER_MODEL", "group": "advanced", "section": "stt", "label": "Whisper model",
     "type": "text", "options": ["tiny", "base", "small", "medium"],
     "when": {"STT_PROVIDER": ["faster_whisper"]},
     "help": "Bigger = more accurate, slower. 'small' is the tested default."},
    {"key": "FASTER_WHISPER_ENDPOINT_SILENCE", "group": "advanced", "section": "stt",
     "label": "Whisper segment silence (s)", "type": "text", "options": ["0.4", "0.6", "0.8"],
     "when": {"STT_PROVIDER": ["faster_whisper"]},
     "help": "Trailing silence before a segment is transcribed. Higher = whole utterances "
             "(Whisper garbles tiny fragments), lower = snappier. Default 0.6."},
    {"key": "DEEPGRAM_API_KEY", "group": "curated", "section": "stt", "label": "Deepgram key", "type": "text",
     "when": {"STT_PROVIDER": ["deepgram"]}, "help": "Cloud STT key."},

    {"key": "LLM_PROVIDER", "group": "curated", "section": "llm", "label": "LLM provider", "type": "select",
     "options": ["openrouter"],
     "help": "Any OpenAI-compatible endpoint -- OpenRouter's cloud or a local Ollama, decided by "
             "the base URL below."},
    {"key": "OPENROUTER_MODEL", "group": "curated", "section": "llm", "label": "Chat model", "type": "text",
     "options": ["meta-llama/llama-4-scout", "meta-llama/llama-3.3-70b-instruct",
                 "google/gemini-2.5-flash-lite"],
     "when": {"LLM_PROVIDER": ["openrouter"]},
     "help": "Baseline = llama-4-scout (Groq, fast, clean Traditional zh, ~5x cheaper than 70b)."},
    {"key": "OPENROUTER_PROVIDER_ONLY", "group": "curated", "section": "llm", "label": "Pin LLM backend", "type": "text",
     "options": ["Groq", ""],
     "when": {"LLM_PROVIDER": ["openrouter"], "OPENROUTER_BASE_URL": ["*openrouter.ai*"]},
     "help": "Pin OpenRouter to one fast backend -- kills the LLM-hop tail. Empty = full pool with "
             "failover. Meaningless against a local Ollama base URL, so it hides there."},
    {"key": "OPENROUTER_MAX_TOKENS", "group": "curated", "section": "llm", "label": "Reply cap (tokens)", "type": "text",
     "options": ["300", "500", "0"], "when": {"LLM_PROVIDER": ["openrouter"]},
     "help": "Hard cap on reply length. Long replies leave TTS residue on the shared GPU and cost "
             "the NEXT turn ~1s (P56), so this is a latency knob too. 0 = uncapped."},

    {"key": "TTS_PROVIDER", "group": "curated", "section": "tts", "label": "TTS provider", "type": "select",
     "options": ["xtts"],
     "help": "XTTS-v2 at :8004 (tts/xtts-server). CPML NON-COMMERCIAL, permanently, and it needs "
             "a GPU -- on CPU it generates slower than realtime and the voice pauses mid-reply."},
    {"key": "XTTS_URL", "group": "advanced", "section": "tts", "label": "XTTS URL", "type": "text",
     "when": {"TTS_PROVIDER": ["xtts"]},
     "help": "Where tts/xtts-server listens. Keep 127.0.0.1, never localhost: the server binds "
             "IPv4-only and Windows resolves ::1 first, costing ~2s per request (P57)."},
    # (No speaker-id field: the server has ONE registered reference voice, set by XTTS_PROMPT_WAV.
    #  The real voice control is the "Avatar preset" card, which swaps it. A free-text speaker
    #  knob here would do nothing but mislead.)

    {"key": "VAD_STOP_SECS", "group": "curated", "section": "turn", "label": "VAD end-of-turn silence (s)", "type": "text",
     "options": ["0.3", "0.5", "0.8", "1.0"],
     "help": "Silence the VAD must hear before it calls end-of-speech. Lower = snappier reply, too low cuts "
             "you off at a mid-sentence pause. NOTE: with interruptions on, end-of-TURN is decided by the Smart "
             "Turn v3 analyzer -- this feeds it, so it shapes responsiveness rather than dictating it. Never "
             "shows in TTFO (the stopwatch starts when the turn ends) but you wait for it. Default 0.5."},

    # --- advanced ---
    {"key": "OPENROUTER_BASE_URL", "group": "advanced", "section": "llm", "label": "Chat base URL", "type": "text",
     "options": ["https://openrouter.ai/api/v1", "http://localhost:11434/v1"],
     "when": {"LLM_PROVIDER": ["openrouter"]},
     "help": "Cloud OpenRouter, or a local Ollama's OpenAI-compatible endpoint."},
    {"key": "OPENROUTER_API_KEY", "group": "advanced", "section": "llm", "label": "OpenRouter key", "type": "text",
     "when": {"LLM_PROVIDER": ["openrouter"], "OPENROUTER_BASE_URL": ["*openrouter.ai*"]}},
    {"key": "AVATAR_PROVIDER", "group": "curated", "section": "avatar", "label": "Avatar model",
     "type": "select", "options": ["wav2lip"],
     "help": "Which lip-sync engine renders the face. Wav2Lip serves :8003 and renders a 96px "
             "mouth region -- a real quality ceiling, not a tuning knob. The URL and the server "
             "to start both follow from this; leave Avatar URL empty unless the engine runs on "
             "another host."},
    {"key": "AVATAR_URL", "group": "advanced", "section": "avatar", "label": "Avatar URL", "type": "text",
     "options": ["http://127.0.0.1:8003"],
     "help": "Normally EMPTY: the URL is derived from the model above, so the two can never "
             "silently disagree. Set it only to reach a server on another host/port -- a port "
             "contradicting the model is warned about at startup. Keep 127.0.0.1, never "
             "localhost: the server binds IPv4-only and Windows resolves ::1 first, costing ~2s "
             "per request (P57)."},
    {"key": "AVATAR_REF", "group": "advanced", "section": "avatar", "label": "Avatar portrait", "type": "text",
     "options": ["assets/avatar_studio_match.png"],
     "help": "The portrait the avatar drives. Normally set by the Avatar preset card below; the "
             "list is what is in assets/. Server-side -- needs the avatar server relaunched, not "
             "just the pipeline Restart."},
    {"key": "AVATAR_SIZE", "group": "advanced", "section": "avatar", "label": "Frame px", "type": "text",
     "options": ["256", "512"],
     "help": "In split mode this only sizes the intermediate composite (the mouth is model-native "
             "256, the background is the pristine still), so 256 costs no visible quality."},
    {"key": "AVATAR_FPS", "group": "advanced", "section": "avatar", "label": "FPS", "type": "text",
     "options": ["8", "10", "12", "14", "16", "20"],
     "help": "What this shared GPU sustains. MUST match the avatar server -- a mismatch drifts A/V."},
    {"key": "VAD_START_SECS", "group": "advanced", "section": "turn", "label": "VAD start-of-turn speech (s)", "type": "text",
     "options": ["0.1", "0.2", "0.3"], "help": "Speech needed before the VAD calls start-of-turn. Default 0.2."},
    {"key": "VAD_CONFIDENCE", "group": "advanced", "section": "turn", "label": "VAD confidence", "type": "text",
     "options": ["0.5", "0.7", "0.9"],
     "help": "Silero score above which a frame counts as speech. RAISE on a noisy mic that false-triggers; "
             "lower if a quiet voice is missed. Default 0.7."},
    {"key": "VAD_MIN_VOLUME", "group": "advanced", "section": "turn", "label": "VAD min volume", "type": "text",
     "options": ["0.4", "0.6", "0.8"],
     "help": "Volume gate below which audio is never speech. Raise to ignore background noise. Default 0.6."},
    {"key": "WEBRTC_PUBLIC", "group": "advanced", "section": "delivery", "label": "Public WebRTC", "type": "select",
     "options": ["0", "1"],
     "help": "0 = tailnet/LAN only, and the fast default: 1 makes ICE wait ~8.5s gathering STUN/TURN "
             "candidates a direct peer never uses. Set 1 only for a genuine public link (P57)."},
    {"key": "WEBRTC_ICE_SUBNET", "group": "advanced", "section": "delivery", "label": "ICE subnet", "type": "text",
     "options": ["100.64.0.0/10", "0"],
     "help": "Pin ICE to the Tailscale interface so dead adapters don't win a pair. 0 = advertise all "
             "(required on a box without Tailscale)."},
    {"key": "WEBRTC_VIDEO_BITRATE_MAX", "group": "advanced", "section": "delivery", "label": "Max video bitrate", "type": "text"},
    {"key": "CLIENT_JITTER_BUFFER_MS", "group": "advanced", "section": "delivery", "label": "Jitter buffer (ms)", "type": "text",
     "help": "Local viewing = minimal; raise to 250-400 for a remote/WAN viewer."},
]
_KNOWN = {f["key"] for f in FIELDS}
# A field whose section does not exist would render nowhere -- silently missing from the page,
# with .env still holding the key. Fail at import instead of shipping an invisible knob.
_SECTION_IDS = {s["id"] for s in SECTIONS}
_orphans = sorted(f["key"] for f in FIELDS if f.get("section") not in _SECTION_IDS)
assert not _orphans, f"FIELDS with unknown/missing section: {_orphans}"

# Servers to show health for: label -> port. Computed PER REQUEST from the live .env, because the
# selected engines decide which ports even exist. A hardcoded port map once lit a red dot for a
# perfectly healthy server on a different port, and had no dot at all for another -- a health
# indicator that names the wrong process is worse than none.
def ports() -> dict:
    plan = service_registry.resolve(read_env())
    out = {"pipeline": 7860}
    for stage in ("tts", "avatar"):
        svc = plan.get(stage)
        if svc:
            out[svc["name"]] = svc["port"]
    out["ollama"] = 11434
    return out


# --------------------------------------------------------------------------- env IO
def read_env() -> dict:
    """key -> current value (inline `# comment` stripped), for known keys present in .env."""
    vals = {}
    if not ENV.exists():
        return vals
    for line in ENV.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([A-Z0-9_]+)\s*=(.*)$", line)
        if not m:
            continue
        key, rest = m.group(1), m.group(2)
        val = rest.split("#", 1)[0].strip()   # none of our values contain '#'
        vals[key] = val
    return vals


def write_env(updates: dict) -> list:
    """Swap the VALUE of each known key in place, preserving the rest of the line
    (alignment + inline comment). Returns the list of keys actually changed."""
    lines = ENV.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = []
    seen = set()
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)([A-Z0-9_]+)(\s*=)(.*?)(\r?\n)?$", line)
        if not m:
            continue
        indent, key, eq, rest, nl = m.groups()
        nl = nl or "\n"
        if key not in updates:
            continue
        seen.add(key)
        new_val = str(updates[key])
        # keep an inline comment if there was one
        if "#" in rest:
            cur_val, comment = rest.split("#", 1)
            pad = cur_val[len(cur_val.rstrip()):] or "   "
            new_rest = f"{new_val}{pad}#{comment}"
        else:
            new_rest = new_val
        old_val = rest.split("#", 1)[0].strip()
        if old_val != new_val:
            lines[i] = f"{indent}{key}{eq}{new_rest}{nl}"
            changed.append(key)
    # append any updated keys that weren't already in the file. Make sure the file ENDS with a
    # newline first: splitlines(keepends=True) leaves the last line WITHOUT one when the file has
    # no trailing newline, so "".join would weld the new key onto it
    # (AVATAR_DUMP_DELIVERED=0AVATAR_PRESET=nimbus -- corrupting the old value AND losing the
    # new key). Only bites when writing a key that is not already in .env, which is precisely
    # what the preset / avatar-split buttons do.
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    for key, val in updates.items():
        if key not in seen:
            lines.append(f"{key}={val}\n")
            changed.append(key)
    ENV.write_text("".join(lines), encoding="utf-8")
    return changed


# --------------------------------------------------------------------------- status / restart
def port_up(port: int) -> bool:
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=8).stdout
    except Exception:  # noqa: BLE001
        return False
    return any((f":{port} " in ln and "LISTENING" in ln) for ln in out.splitlines())


def status() -> dict:
    return {name: port_up(p) for name, p in ports().items()}


def _pids_on(port: int) -> list:
    """PIDs LISTENING on a port, via netstat (PowerShell cmdlets are slow to spawn here)."""
    pids = set()
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=8).stdout
    except Exception:  # noqa: BLE001
        return []
    for ln in out.splitlines():
        if f":{port} " in ln and "LISTENING" in ln:
            parts = ln.split()
            if parts and parts[-1].isdigit():
                pids.add(parts[-1])
    return list(pids)


def restart_pipeline() -> dict:
    """Kill whatever listens on :7860, then start a fresh detached `python -m pipeline.main`.
    Always returns a JSON-able dict (never raises) so the panel shows a clean message."""
    try:
        for pid in _pids_on(7860):
            # Native TerminateProcess, not `taskkill`/PowerShell: those can hang for tens of
            # seconds on this box under CPU load (the bug that made Restart error out); the
            # Win32 call returns instantly.
            try:
                if os.name == "nt":
                    PROCESS_TERMINATE = 0x0001
                    h = ctypes.windll.kernel32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
                    if h:
                        ctypes.windll.kernel32.TerminateProcess(h, 1)
                        ctypes.windll.kernel32.CloseHandle(h)
                else:
                    os.kill(int(pid), 9)
            except Exception:  # noqa: BLE001
                pass
        time.sleep(2)
        DETACHED = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        _PIPELINE_LOG.parent.mkdir(exist_ok=True)
        log = open(_PIPELINE_LOG, "ab")
        subprocess.Popen(
            [sys.executable, "-m", "pipeline.main"], cwd=str(REPO),
            stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            creationflags=DETACHED if os.name == "nt" else 0,
        )
        for _ in range(40):  # wait up to ~40s for it to bind :7860
            time.sleep(1)
            if port_up(7860):
                return {"ok": True, "message": "pipeline restarted (bound :7860)"}
        return {"ok": False, "message": "started, but :7860 not up in 40s -- check logs/pipeline_restart.out.log"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": f"restart failed: {type(e).__name__}: {e}"}


# --------------------------------------------------------------------------- avatar output (split)
def read_split() -> bool:
    """True if AVATAR_SPLIT is on in .env (stream only the mouth crop; /studio composites it).

    read_env() parses .env directly rather than the OS env (the panel edits the FILE, and must
    show what the file says, including unsaved-elsewhere state)."""
    env = read_env()
    raw = env.get("AVATAR_SPLIT", "0")
    return (raw or "0").strip().lower() in ("1", "true", "yes", "on")


def _health_ok(url: str) -> bool:
    """True when a server's /health answers with ok. Empty url = no health endpoint = False."""
    if not url:
        return False
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            body = json.loads(r.read().decode("utf-8"))
            return bool(body.get("ok") or body.get("status") == "ok")
    except Exception:  # noqa: BLE001
        return False


def restart_avatar() -> dict:
    """Kill the SELECTED avatar engine's port and relaunch that engine, propagating .env into the
    child (both avatar servers read OS env ONLY -- no python-dotenv in either environment).

    An AVATAR_SPLIT change alters what the server STREAMS, and the pipeline-only Restart never
    touches the avatar server, so a split toggle needs this. Which engine that is comes from
    service_registry, NOT from a constant here: a hardcoded port + interpreter once wrote the new
    AVATAR_SPLIT to .env and then restarted the WRONG server, leaving the live one on the old
    value -- exactly the size mismatch that renders no video while the voice is fine.
    """
    plan = service_registry.resolve(read_env())
    svc = plan.get("avatar")
    if not svc:
        return {"ok": False, "message": "AVATAR_PROVIDER=%r is not a known engine"
                                        % plan.get("avatar_provider")}
    # Refuse rather than start something doomed: a missing checkpoint/bbox/interpreter is a fact
    # the user can act on, while a relaunch that dies 40s later just reads as "the panel is broken".
    problems = [p for p in plan["problems"] if p.startswith(svc["name"] + ":")]
    if problems:
        return {"ok": False, "message": "cannot start %s -- %s" % (svc["name"], "; ".join(problems))}
    try:
        for pid in _pids_on(svc["port"]):
            try:
                if os.name == "nt":
                    PROCESS_TERMINATE = 0x0001
                    h = ctypes.windll.kernel32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
                    if h:
                        ctypes.windll.kernel32.TerminateProcess(h, 1)
                        ctypes.windll.kernel32.CloseHandle(h)
                else:
                    os.kill(int(pid), 9)
            except Exception:  # noqa: BLE001
                pass
        time.sleep(2)
        env = dict(os.environ)
        env.update(read_env())   # .env values win; the avatar server reads OS env only
        DETACHED = 0x00000008 | 0x00000200
        (REPO / "logs").mkdir(exist_ok=True)
        log = open(REPO / "logs" / "avatar_restart.log", "ab")
        subprocess.Popen(
            [svc["python"]] + list(svc["argv"]),
            cwd=svc["cwd"], stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            creationflags=DETACHED if os.name == "nt" else 0, env=env,
        )
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": f"avatar relaunch failed: {type(e).__name__}: {e}"}
    for _ in range(90):  # model load + TRT + warmup: give ~90s
        time.sleep(1)
        if _health_ok(svc["health"]):
            return {"ok": True, "message": "%s restarted (:%d ready)" % (svc["name"], svc["port"])}
    return {"ok": False, "message": "%s relaunched, but :%d not healthy in ~90s -- check "
                                    "logs/avatar_restart.log" % (svc["name"], svc["port"])}


def restart_tts() -> dict:
    """Restart whichever TTS engine .env selects: a kill + relaunch of the registry's entry.

    Everything that restarts TTS goes through here, and the engine comes from the registry
    rather than a constant, so the panel can never restart one server while a different one
    serves the voice the user actually hears."""
    plan = service_registry.resolve(read_env())
    svc = plan.get("tts")
    if not svc:
        return {"ok": False, "message": "TTS_PROVIDER=%r is not a known engine"
                                        % plan.get("tts_provider")}
    problems = [p for p in plan["problems"] if p.startswith(svc["name"] + ":")]
    if problems:
        return {"ok": False, "message": "cannot start %s -- %s" % (svc["name"], "; ".join(problems))}
    _kill_port(svc["port"])
    time.sleep(2)
    try:
        env = dict(os.environ)
        env.update(read_env())   # the server reads OS env only (XTTS_PROMPT_WAV lives there)
        env.update(svc.get("env_overrides") or {})   # repo-relative paths -> absolute (its cwd differs)
        DETACHED = 0x00000008 | 0x00000200
        (REPO / "logs").mkdir(exist_ok=True)
        log = open(REPO / "logs" / ("%s_restart.log" % svc["name"]), "ab")
        subprocess.Popen(
            [svc["python"]] + list(svc["argv"]),
            cwd=svc["cwd"], stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            creationflags=DETACHED if os.name == "nt" else 0, env=env,
        )
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": f"{svc['name']} relaunch failed: {type(e).__name__}: {e}"}
    for _ in range(60):  # model load: ~120s budget
        time.sleep(2)
        if _health_ok(svc["health"]):
            return {"ok": True, "message": "%s restarted (:%d ready)" % (svc["name"], svc["port"])}
    return {"ok": False, "message": "%s relaunched, but :%d not healthy in ~120s -- check "
                                    "logs/%s_restart.log" % (svc["name"], svc["port"], svc["name"])}


# --------------------------------------------------------------------------- avatar presets
# One GPU = one live avatar, so an "avatar preset" is a full backend swap: portrait (AVATAR_REF),
# cloned voice, and language. /studio/ is the single custom client page for every preset.
#
# A preset is engine-INDEPENDENT as an identity (a face + a voice + a language) but the assets it
# needs are engine-SPECIFIC: XTTS clones zero-shot from a clip and needs no transcript, while
# Wav2Lip additionally needs a prebaked face bbox (its runtime has no mediapipe). So the assets
# live under `voice`/`env` per engine, and apply_preset REFUSES, naming the missing path, when
# the live stack cannot serve one -- a preset that reports ok: True while changing neither the
# face nor the voice is the failure this shape prevents.
#
# To add your own: drop a portrait in assets/, bake a bbox with
# local_services/wav2lip_server/prep/detect_face.py, put a clean 6-20s voice clip in
# tts/xtts-server/, and add an entry here.
PRESETS = {
    "nimbus": {
        "label": "Nimbus -- AI assistant",
        "page": "/studio/",
        "env": {"AVATAR_REF": "assets/avatar_studio_match.png",
                "AVATAR_BBOX_JSON": "assets/avatar_studio_match.bbox.json",
                "LANGUAGE": "zh", "LLM_PROVIDER": "openrouter"},
        "voice": {"xtts": {"wav": "tts/xtts-server/nimbus_ref.wav"}},
    },
}


def read_preset() -> str:
    """Active preset name from .env (AVATAR_PRESET), default 'nimbus'."""
    p = read_env().get("AVATAR_PRESET", "").strip().lower()
    return p if p in PRESETS else "nimbus"


def _kill_port(port: int) -> None:
    """Native TerminateProcess for whatever LISTENs on a port (taskkill/PowerShell hang under
    load here -- the documented gotcha). Used to FREE the GPU before the ordered preset relaunch."""
    for pid in _pids_on(port):
        try:
            if os.name == "nt":
                h = ctypes.windll.kernel32.OpenProcess(0x0001, False, int(pid))  # PROCESS_TERMINATE
                if h:
                    ctypes.windll.kernel32.TerminateProcess(h, 1)
                    ctypes.windll.kernel32.CloseHandle(h)
            else:
                os.kill(int(pid), 9)
        except Exception:  # noqa: BLE001
            pass


def apply_preset(name: str) -> dict:
    """Swap the whole avatar backend to a preset: portrait, cloned voice, language -> then relaunch
    the three GPU services in the SAFE ORDER: free the avatar's VRAM first, then TTS, THEN the
    avatar, THEN the pipeline. The order is INSURANCE, not a requirement -- P15's "vLLM needs the
    card mostly free" crash was re-measured 2026-07-17 and does NOT reproduce (vLLM budgets
    total_card * util and ignores other processes; it loads fine second at util 0.07 and 0.30, wall
    ~0.79). Kept because it costs nothing and the avatar must restart here anyway to pick up the new
    portrait. Long (model reload + TRT + warmup ~2-4 min); the panel warns before calling.

    WHICH engines get restarted comes from the live .env, so this works on any provider pair."""
    name = (name or "").strip().lower()
    if name not in PRESETS:
        return {"ok": False, "message": "unknown preset %r" % name}
    preset = PRESETS[name]
    env = read_env()
    plan = service_registry.resolve(env)
    tts_engine = plan.get("tts_provider")
    avatar_svc = plan.get("avatar")

    # REFUSE, naming the exact missing thing. A preset that cannot be served by the live stack
    # must not report success: this returned ok: True while changing neither the face nor the
    # voice, which is the same "control surface that cannot fail visibly" failure as P60.
    voice = (preset["voice"] or {}).get(tts_engine)
    if voice is None:
        return {"ok": False, "message": "preset %r has no voice for TTS_PROVIDER=%r (have: %s)"
                % (name, tts_engine, ", ".join(sorted(preset["voice"])))}
    missing = []
    if tts_engine == "xtts" and not (REPO / voice["wav"]).exists():
        missing.append("voice clip %s" % (REPO / voice["wav"]))
    for key in ("AVATAR_REF", "AVATAR_BBOX_JSON"):
        rel = preset["env"].get(key)
        # The bbox is required only by wav2lip -- an engine that finds the face itself would not
        # need one, so this is checked per engine rather than assumed.
        if not rel or (key == "AVATAR_BBOX_JSON" and (avatar_svc or {}).get("name") != "wav2lip"):
            continue
        if not (REPO / rel).exists():
            missing.append("%s %s" % (key, REPO / rel))
    if missing:
        return {"ok": False, "message": "preset %r cannot run on the live stack (%s + %s) -- "
                "missing: %s" % (name, tts_engine, (avatar_svc or {}).get("name"), "; ".join(missing))}

    updates = {**preset["env"], "AVATAR_PRESET": name}
    if tts_engine == "xtts":
        updates["XTTS_PROMPT_WAV"] = voice["wav"]
    write_env(updates)
    if avatar_svc:
        _kill_port(avatar_svc["port"])   # it must restart anyway for the new portrait; freeing it
                                         # first is also VRAM insurance (not required since P15 was
                                         # re-measured 2026-07-17)
    steps, oks = [], []
    for label, fn in ((tts_engine, restart_tts), ("avatar", restart_avatar),
                      ("pipeline", restart_pipeline)):
        r = fn()
        oks.append(bool(r.get("ok")))
        steps.append("%s: %s" % (label, r.get("message", "")))
    return {"ok": all(oks), "preset": name, "page": preset["page"], "message": " | ".join(steps)}


# --------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        # The page IS the tool -- a cached index.html means editing the panel, restarting it, and
        # still being served the old UI (which reads as "my change did nothing"). Nothing here is
        # big enough for caching to matter, and /config must never be stale either.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            if not _HTML.exists():
                return self._send(500, {"error": "index.html missing"})
            return self._send(200, _HTML.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if self.path == "/config":
            return self._send(200, {"fields": FIELDS, "sections": SECTIONS, "values": read_env(),
                                    "split": read_split(), "preset": read_preset(),
                                    "presets": [{"name": k, "label": v["label"], "page": v["page"]}
                                                for k, v in PRESETS.items()]})
        if self.path == "/status":
            return self._send(200, status())
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/save":
            updates = {k: v for k, v in (self._body() or {}).items() if k in _KNOWN}
            if not updates:
                return self._send(400, {"error": "no known keys to save"})
            changed = write_env(updates)
            return self._send(200, {"ok": True, "changed": changed, "values": read_env()})
        if self.path == "/restart":
            return self._send(200, restart_pipeline())
        if self.path == "/avatar-split":
            on = bool((self._body() or {}).get("on"))
            write_env({"AVATAR_SPLIT": "1" if on else "0"})   # persist for the next full launch
            res = restart_avatar()                  # relaunch the avatar with the new AVATAR_SPLIT
            if res.get("ok"):
                pres = restart_pipeline()           # pipeline re-reads .env (video_out size) + reconnects
                res["ok"] = bool(pres.get("ok"))
                res["message"] = "%s; %s" % (res.get("message", ""), pres.get("message", ""))
            res["split"] = read_split()
            return self._send(200, res)
        if self.path == "/preset":
            name = str((self._body() or {}).get("preset", "")).strip()
            res = apply_preset(name)
            res["preset"] = read_preset()
            return self._send(200, res)
        return self._send(404, {"error": "not found"})


def main():
    print("config panel -> http://localhost:%d   (.env at %s)" % (PORT, ENV))
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
