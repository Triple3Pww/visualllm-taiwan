"""Which server PROCESSES a given .env selects -- the single source of truth.

WHY THIS EXISTS
---------------
P60 fixed the pipeline side: pipeline/config.py derives AVATAR_URL from AVATAR_PROVIDER, so the
client can no longer log one engine while another renders. But the layer that STARTS the servers
was never touched, and it hardcoded the answer in two independent places:

  * scripts/run.ps1 printed "Avatar engine: musetalk" and started MuseTalk unconditionally. No
    .ps1 in this repo mentioned :8003 or wav2lip at all.
  * scripts/launch.ps1 skipped CosyVoice when TTS_PROVIDER != cosyvoice -- and then started no
    TTS whatsoever, because there was no other branch.
  * config_panel/server.py hardcoded :8002 + the musetalk conda python, so its Avatar-output card
    restarted MuseTalk while wav2lip served the call, and a preset switch wrote a CosyVoice prompt
    file that XTTS never reads -- and still returned ok: True.

With the clean-lineage stack selected (TTS_PROVIDER=xtts, AVATAR_PROVIDER=wav2lip) that meant
Run VisualLLm.exe produced a silent bot AND no avatar, while both engines happened to be up from
hand-started servers -- so nothing looked broken and MuseTalk sat holding ~3.3GB of VRAM unused.

The obvious fix -- a provider table in PowerShell and another in Python -- re-creates the exact
divergence this repo just paid for: AVATAR_LEAD_FRAMES defaulted to 14 in one avatar server and 6
in the other for a whole release, and nothing caught it (scripts/_config_snapshot.py compares env
knobs, not launch commands). So there is ONE table, here, and PowerShell reads it too:

    python -m local_services.service_registry --json

FAIL LOUDLY, NEVER FALL BACK
----------------------------
resolve() never substitutes a different engine when the selected one cannot run. It returns the
selected service plus a `problems` list naming the exact missing interpreter / env var / file.
That is the P60 acceptance criterion: a control surface that cannot fail visibly will mislead.

Stdlib only, ASCII source: this is imported by the config panel (system python) and executed as a
subprocess by two PowerShell 5.1 scripts.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV_FILE = REPO / ".env"

# Interpreters. Each engine was installed into its own env for a real reason, so none of these
# can be collapsed into "python": musetalk needs its conda env (torch+onnxruntime+TRT), xtts needs
# its own venv (coqui-tts pins transformers<5 while the pipeline runs 5.8.1, and a %TEMP% venv was
# already cleaned by Windows once -- P59), and wav2lip deliberately runs in the pipeline's system
# python (see wav2lip_server/SETUP.md step 4).
MUSETALK_PY = Path(r"E:\miniconda3\envs\musetalk\python.exe")
XTTS_PY = Path(r"E:\Claude\_envs\xtts\Scripts\python.exe")
SYSTEM_PY = "python"

_COSY_SCRIPT_WSL = "/mnt/e/Claude/VisualLLm/tts/cosyvoice-server/run_vllm_server.sh"
_WSL_DISTRO = "Ubuntu"

# The ports a Windows-side launcher owns and may reclaim. CosyVoice's :8001 is deliberately NOT
# here: it lives inside WSL, so a Windows netstat kill would hit the relay, not the server.
PIPELINE_PORT = 7860
CONFIG_PANEL_PORT = 7870


def _service(**kw) -> dict:
    """A service entry. Plain dicts, not dataclasses: this is serialized to JSON for PowerShell."""
    kw.setdefault("requires_env", [])
    kw.setdefault("requires_files", [])
    kw.setdefault("env_paths", [])
    return kw


# ------------------------------------------------------------------ the table
def _tts_services() -> dict:
    return {
        "cosyvoice": _service(
            stage="tts", name="cosyvoice", label="CosyVoice (vLLM, in WSL)",
            kind="wsl_script", port=8001,
            # Health is NOT 127.0.0.1:8001 -- the server runs in WSL and is reached over the WSL
            # NAT IP in COSYVOICE_URL (localhost's relay buffers the audio stream ~2s). launch.ps1
            # heals a stale IP before this is used.
            health_from_env="COSYVOICE_URL",
            wsl_distro=_WSL_DISTRO, wsl_script=_COSY_SCRIPT_WSL,
            requires_env=["COSYVOICE_URL"],
        ),
        "xtts": _service(
            stage="tts", name="xtts", label="XTTS-v2 (clean-lineage)",
            kind="win_python", port=8004,
            health="http://127.0.0.1:8004/health",
            python=str(XTTS_PY),
            argv=["-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8004"],
            cwd=str(REPO / "tts" / "xtts-server"),
            # The engine reads this from the OS env at load time and RAISES without it
            # (tts_engine.py: "XTTS_PROMPT_WAV env var must point at a reference clip").
            requires_env=["XTTS_PROMPT_WAV"],
            # ...and it is written repo-relative in .env, while THIS server runs with cwd =
            # tts/xtts-server (uvicorn must import app:app from there). A relative path would
            # resolve one level too deep and die at startup with a bare "System error" from
            # libsndfile -- measured, not guessed. See env_paths in resolve().
            env_paths=["XTTS_PROMPT_WAV"],
        ),
    }


def _avatar_services(env_get) -> dict:
    checkpoint = env_get("WAV2LIP_CHECKPOINT", "wav2lip_gan.pth")
    return {
        "musetalk": _service(
            stage="avatar", name="musetalk", label="MuseTalk (256px mouth)",
            kind="win_python", port=8002,
            health="http://127.0.0.1:8002/health",
            python=str(MUSETALK_PY),
            argv=["-u", "-m", "local_services.musetalk_server.app"],
            cwd=str(REPO),
            requires_files=[env_get("AVATAR_REF", "assets/avatar_leo.png")],
        ),
        "wav2lip": _service(
            stage="avatar", name="wav2lip", label="Wav2Lip (96px mouth, clean-lineage)",
            kind="win_python", port=8003,
            health="http://127.0.0.1:8003/health",
            python=SYSTEM_PY,
            argv=["-u", "-m", "local_services.wav2lip_server.app"],
            cwd=str(REPO),
            # Wav2Lip cannot find its own face: the runtime server has no mediapipe, so the crop
            # comes from a bbox JSON baked once by prep/detect_face.py. Missing it is a hard stop,
            # not a degraded mode.
            requires_files=[
                env_get("AVATAR_REF", "assets/avatar_leo.png"),
                env_get("AVATAR_BBOX_JSON", "assets/avatar_leo.bbox.json"),
                "local_services/wav2lip_server/checkpoints/" + checkpoint,
            ],
        ),
    }


DEFAULT_TTS = "cosyvoice"
DEFAULT_AVATAR = "musetalk"


# ------------------------------------------------------------------ env
def load_env(path: Path | None = None) -> dict:
    """Parse .env into key -> value, inline `# comment` stripped. Same shape as the config
    panel's reader so the two never disagree about what a line means."""
    vals: dict = {}
    f = path or ENV_FILE
    if not f.exists():
        return vals
    for line in f.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([A-Z0-9_]+)\s*=(.*)$", line)
        if m:
            vals[m.group(1)] = m.group(2).split("#", 1)[0].strip()
    return vals


def _make_getter(env: dict):
    def get(key: str, default: str = "") -> str:
        """.env first, then the OS env, then the default.

        `or default` and not `if is None`: a present-but-EMPTY key is the F11 trap -- KEY= yields
        "" and an empty URL/path is never what anyone meant by writing the line.
        """
        return (env.get(key) or os.environ.get(key) or "").strip() or default
    return get


# ------------------------------------------------------------------ resolve
def _check(svc: dict, get) -> list:
    """Everything that would stop this service from starting, each naming the exact thing."""
    problems = []
    if svc["kind"] == "win_python":
        py = svc["python"]
        if py != SYSTEM_PY and not Path(py).exists():
            problems.append("%s: interpreter not found at %s" % (svc["name"], py))
    for key in svc["requires_env"]:
        if not get(key):
            problems.append("%s: %s is not set (%s needs it before start)" % (svc["name"], key, svc["label"]))
    for rel in svc["requires_files"]:
        if not rel:
            continue
        p = Path(rel)
        if not p.is_absolute():
            p = REPO / rel
        if not p.exists():
            problems.append("%s: missing file %s" % (svc["name"], p))
    return problems


def _env_overrides(svc: dict, get) -> dict:
    """Env values that must differ for THIS server from what .env literally says.

    Today that is one rule: a path knob is written relative to the REPO in .env, but a server whose
    cwd is not the repo root (XTTS runs from tts/xtts-server so uvicorn can import app:app) would
    resolve it one level too deep. Absolutize it here, once, so every caller -- run.ps1,
    launch.ps1, the config panel -- fixes it the same way instead of three times or not at all.
    """
    out = {}
    for key in svc.get("env_paths", []):
        raw = get(key)
        if raw and not Path(raw).is_absolute():
            out[key] = str((REPO / raw).resolve())
    return out


def resolve(env: dict | None = None) -> dict:
    """The launch plan for one .env: which TTS + avatar server to start, and what is wrong.

    Never falls back to another engine. An unserviceable selection is reported, not replaced --
    silently rendering on whatever is listening is the P60 bug this whole module exists to close.
    """
    env = load_env() if env is None else env
    get = _make_getter(env)

    tts_name = get("TTS_PROVIDER", DEFAULT_TTS).lower()
    avatar_name = get("AVATAR_PROVIDER", DEFAULT_AVATAR).lower()
    tts_all = _tts_services()
    avatar_all = _avatar_services(get)

    problems = []
    tts = tts_all.get(tts_name)
    if tts is None:
        problems.append("TTS_PROVIDER=%r is not a known engine (have: %s)"
                        % (tts_name, ", ".join(sorted(tts_all))))
    avatar = avatar_all.get(avatar_name)
    if avatar is None:
        problems.append("AVATAR_PROVIDER=%r is not a known engine (have: %s)"
                        % (avatar_name, ", ".join(sorted(avatar_all))))

    if tts is not None:
        tts = dict(tts)
        if tts.get("health_from_env"):
            base = get(tts["health_from_env"])
            tts["health"] = (base.rstrip("/") + "/health") if base else ""
        problems += _check(tts, get)
        tts["env_overrides"] = _env_overrides(tts, get)
    if avatar is not None:
        avatar = dict(avatar)
        problems += _check(avatar, get)
        avatar["env_overrides"] = _env_overrides(avatar, get)
        # An explicit AVATAR_URL that contradicts the provider is exactly P60's failure wearing a
        # different hat: config.py warns about it, but the LAUNCHER is where someone can still act
        # on it, because it is the thing about to start the other engine.
        url = get("AVATAR_URL")
        if url and (":%d" % avatar["port"]) not in url:
            problems.append("AVATAR_URL=%s contradicts AVATAR_PROVIDER=%s (port %d) -- the "
                            "pipeline will talk to whatever AVATAR_URL names, not the engine "
                            "started here" % (url, avatar_name, avatar["port"]))

    # Ports a Windows launcher may reclaim. Both avatar ports are listed on purpose: the
    # UNSELECTED engine must be stopped, not left holding VRAM on a shared 16GB card.
    stop_ports = [PIPELINE_PORT, CONFIG_PANEL_PORT]
    stop_ports += [s["port"] for s in avatar_all.values()]
    if tts is not None and tts["kind"] == "win_python":
        stop_ports.append(tts["port"])

    return {
        "tts": tts,
        "avatar": avatar,
        "tts_provider": tts_name,
        "avatar_provider": avatar_name,
        "avatar_ports": {n: s["port"] for n, s in avatar_all.items()},
        "stop_ports": sorted(set(stop_ports)),
        "pipeline_port": PIPELINE_PORT,
        "config_panel_port": CONFIG_PANEL_PORT,
        "problems": problems,
        "ok": not problems,
    }


def main(argv: list) -> int:
    if "--json" not in argv:
        print(__doc__.strip().splitlines()[0])
        print("usage: python -m local_services.service_registry --json")
        return 2
    json.dump(resolve(), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
