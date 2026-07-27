"""AVATAR_* knob lookup with a deprecated MUSETALK_* fallback.

WHY THIS EXISTS
---------------
The avatar stage has two interchangeable engines (MuseTalk :8002, Wav2Lip :8003) behind ONE
engine-agnostic proto-2 wire contract, driven by ONE shared pipeline client
(local_services/musetalk_video.py). So the knobs that describe the STAGE -- frame size, fps,
split mode, lead cushion, sync mode -- are engine-neutral by construction: whichever server is
live must read the same value, or switching AVATAR_PROVIDER silently changes behaviour.

Those knobs were originally named MUSETALK_*, because MuseTalk was the only engine. When
Wav2Lip landed it had to reuse the names (its app.py says so: "same knob name as MuseTalk"), and
the result reads as if MuseTalk settings had leaked into a different server. Worse, the naming
hid a real divergence: MUSETALK_LEAD_FRAMES defaulted to 14 in musetalk_server and 6 in
wav2lip_server for a whole release, so switching provider silently more than halved the render
cushion with nothing in .env or the logs to show it.

The 19 engine-neutral knobs are therefore named AVATAR_* now. Knobs that really ARE
MuseTalk-specific (AVATAR_TRT would be a lie -- TensorRT engines are MuseTalk-only, as are
BATCH / PAD_* / PARSING_MODE / SEG_FRAMES / GPU_COMPOSITE / FREE_TORCH / IDLE_FRAMES /
IDLE_GAIN / IDLE_MOTION / EXTRA_MARGIN) KEEP the MUSETALK_ prefix. The prefix now carries
information: MUSETALK_ means "only this engine has it".

COMPATIBILITY
-------------
.env is gitignored and user-owned, and years of docs/plans reference the old names, so a hard
break would silently drop a user's tuned value back to a default -- the exact silent-config
failure this rename exists to prevent. So the legacy name still works and warns once. A
contradiction (both set, different values) warns LOUDLY and AVATAR_ wins: a control surface
that cannot fail visibly will mislead (P60).

Stdlib only, and imported before any chdir: this module is loaded by the pipeline (system
python), the musetalk conda env, and the wav2lip env alike.
"""
from __future__ import annotations

import os

_LEGACY_PREFIX = "MUSETALK_"
_PREFIX = "AVATAR_"

# One warning per key, not per read: several of these are read inside the per-frame pump.
_warned: set[str] = set()


def _warn(msg: str) -> None:
    """loguru when it is available (all three processes use it), stderr otherwise."""
    try:
        from loguru import logger

        logger.warning(msg)
    except Exception:  # noqa: BLE001 -- a deprecation notice must never break startup
        import sys

        print(f"WARNING: {msg}", file=sys.stderr)


def avatar_env(name: str, default: str | None = None) -> str | None:
    """os.getenv(name, default), but an AVATAR_* key also accepts its old MUSETALK_* spelling.

    `name` is always the NEW name, so callers read exactly like os.getenv and the config-snapshot
    scanner (scripts/_config_snapshot.py) extracts the key + default literal unchanged.
    """
    new = os.environ.get(name)
    if not name.startswith(_PREFIX):
        return new if new is not None else default

    legacy_name = _LEGACY_PREFIX + name[len(_PREFIX):]
    old = os.environ.get(legacy_name)

    if new is not None:
        # Both set and disagreeing is a real trap: run.ps1 forwards both spellings, so a stale
        # MUSETALK_ line in .env can sit next to a new AVATAR_ one. Say which one won.
        if old is not None and old != new and legacy_name not in _warned:
            _warned.add(legacy_name)
            _warn(f"{name}={new!r} and deprecated {legacy_name}={old!r} are BOTH set and "
                  f"disagree -- using {name}={new!r}. Delete the {legacy_name} line.")
        return new

    if old is not None:
        if legacy_name not in _warned:
            _warned.add(legacy_name)
            _warn(f"{legacy_name} is deprecated -- rename it to {name} (same meaning). The "
                  f"avatar knobs are engine-neutral now: both MuseTalk and Wav2Lip read them.")
        return old

    return default


def frame_size(src_w: int, src_h: int, size: int) -> tuple[int, int]:
    """Dimensions of the full-frame video an avatar server delivers for a given source portrait:
    the SOURCE's aspect ratio, longest side = `size` (AVATAR_SIZE), both dims even.

    Why not simply (size, size), which is what both servers used to do: a uniform resize of a
    non-square source is exactly how one axis ends up wrong. Every MuseTalk portrait is square
    (1024^2 / 1310^2 / 1537^2) so it never showed, but Leo's 2730x1536 arrived 1.78x too narrow
    -- and because /studio's panel then applies `object-fit: cover`, the squash and the panel's
    own crop compounded into one confusing symptom. Preserving the aspect here lets `cover` fill
    the panel correctly with no client change.

    Why even dims: the VP8/H.264 encoders want even width/height for chroma subsampling.

    Lives here, in the module BOTH servers already share for their knobs, for the P62 reason:
    two implementations of one decision are how AVATAR_LEAD_FRAMES came to default 14 in one
    server and 6 in the other. The pipeline does not re-derive this either -- it reads the
    answer from the server's /health, because only the server has the portrait.
    """
    size = max(2, size // 2 * 2)
    if src_w >= src_h:
        return size, max(2, int(round(size * src_h / src_w)) // 2 * 2)
    return max(2, int(round(size * src_w / src_h)) // 2 * 2), size


def warn_ignored(engine: str, supported: set[str]) -> None:
    """Say so when an AVATAR_* knob is set that THIS engine does not implement.

    This is what makes one uniform AVATAR_ prefix safe. Splitting the prefix (AVATAR_ vs
    MUSETALK_) was the other way to signal "this knob does nothing here", but it encoded a
    snapshot of who had implemented what into the public config surface: AVATAR_BATCH was
    MuseTalk-only merely because Wav2Lip rendered one frame at a time, and under a split prefix
    the knob would have had to be renamed the day that was fixed. It was fixed on 2026-07-28
    (F6) and the knob needed no rename, which is the argument made concrete. Worse, the split
    produced two names for one concept (MUSETALK_SEG_FRAMES vs WAV2LIP_SEGMENT_FRAMES -- same
    meaning, same default).

    So: ONE prefix, and the engine tells you at startup which knobs it is ignoring. A knob that
    silently does nothing is the failure this codebase keeps paying for (P60); a knob that says
    "I am ignoring you" is just a fact you can act on.
    """
    ignored = sorted(k for k in SERVER_KNOBS
                     if k not in supported and os.environ.get(k, "") != "")
    if ignored:
        _warn(f"{engine} does not implement these AVATAR_* knobs, so they are IGNORED here: "
              f"{', '.join(ignored)}. They are set in the environment but change nothing on this "
              f"engine -- switch AVATAR_PROVIDER to use them.")


# Every AVATAR_* knob that an avatar SERVER reads (the union across engines). Deliberately not
# "anything starting with AVATAR_": the pipeline side owns AVATAR_PROVIDER/URL/PRESET and the sync
# knobs, and warning about those here would be noise, not signal. Each server passes the subset it
# actually implements to warn_ignored(); the difference is what gets reported.
SERVER_KNOBS = {
    "AVATAR_REF", "AVATAR_BBOX_JSON", "AVATAR_SIZE", "AVATAR_FPS", "AVATAR_SEG_FRAMES",
    "AVATAR_BATCH", "AVATAR_PAD_LEFT", "AVATAR_PAD_RIGHT", "AVATAR_EXTRA_MARGIN",
    "AVATAR_PARSING_MODE", "AVATAR_BASE_MAX", "AVATAR_SPLIT", "AVATAR_SPLIT_SIZE",
    "AVATAR_IDLE_WATCHDOG_S", "AVATAR_IDLE_GRACE", "AVATAR_IDLE_MOTION", "AVATAR_IDLE_FRAMES",
    "AVATAR_IDLE_GAIN", "AVATAR_LEAD_FRAMES", "AVATAR_END_TAIL_FRAMES", "AVATAR_OUT_Q",
    "AVATAR_PROFILE", "AVATAR_TRT", "AVATAR_GPU_COMPOSITE", "AVATAR_FREE_TORCH",
}
