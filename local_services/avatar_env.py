"""AVATAR_* knob lookup, shared by the avatar server and the pipeline.

WHY THIS EXISTS
---------------
The knobs describe the avatar STAGE -- frame size, fps, split mode, lead cushion, sync mode --
not any one engine. Whichever server is live must read the same value from the same name, or
switching AVATAR_PROVIDER silently changes behaviour. That is not hypothetical: two avatar
servers once defaulted the render cushion to 14 and 6 respectively, for a whole release, with
nothing in .env or the logs to show it.

So there is ONE prefix for the whole stage and ONE reader, here.

A knob an engine does not implement is not silently dropped: each server declares what it
supports and warn_ignored() logs the difference at startup. A knob that quietly does nothing is
the failure this convention exists to prevent; a knob that announces it is ignored is a fact.

Stdlib only, and imported before any chdir: this module is loaded by the pipeline and by the
avatar server alike.
"""
from __future__ import annotations

import os

# One warning per key, not per read: several of these are read inside the per-frame pump.
_warned: set[str] = set()


def _warn(msg: str) -> None:
    """loguru when it is available (both processes use it), stderr otherwise."""
    try:
        from loguru import logger

        logger.warning(msg)
    except Exception:  # noqa: BLE001 -- a startup notice must never break startup
        import sys

        print(f"WARNING: {msg}", file=sys.stderr)


def avatar_env(name: str, default: str | None = None) -> str | None:
    """os.getenv(name, default).

    Every avatar knob is read through this one function so the pipeline and the server can
    never disagree about where a value comes from. Callers read exactly like os.getenv, and the
    config-snapshot scanner (scripts/_config_snapshot.py) extracts the key + default literal
    unchanged.
    """
    return os.environ.get(name, default)


def frame_size(src_w: int, src_h: int, size: int) -> tuple[int, int]:
    """Dimensions of the full-frame video an avatar server delivers for a given source portrait:
    the SOURCE's aspect ratio, longest side = `size` (AVATAR_SIZE), both dims even.

    Why not simply (size, size), which is what the servers used to do: a uniform resize of a
    non-square source is exactly how one axis ends up wrong. A SQUARE portrait hides the bug
    completely, so it survived a long time -- but a 16:9 portrait arrives 1.78x too narrow, and
    because /studio's panel then applies `object-fit: cover`, the squash and the panel's own
    crop compound into one confusing symptom. Preserving the aspect here lets `cover` fill the
    panel correctly with no client change.

    Why even dims: the VP8/H.264 encoders want even width/height for chroma subsampling.

    Lives here, in the module the server and the pipeline already share for their knobs: two
    implementations of one decision are how the render cushion came to default 14 in one server
    and 6 in another. The pipeline does not re-derive this either -- it reads the answer from
    the server's /health, because only the server has the portrait.
    """
    size = max(2, size // 2 * 2)
    if src_w >= src_h:
        return size, max(2, int(round(size * src_h / src_w)) // 2 * 2)
    return max(2, int(round(size * src_w / src_h)) // 2 * 2), size


def warn_ignored(engine: str, supported: set[str]) -> None:
    """Say so when an AVATAR_* knob is set that THIS engine does not implement.

    This is what makes one uniform AVATAR_ prefix safe. The alternative -- a per-engine prefix
    to signal "this knob does nothing here" -- encodes a snapshot of who has implemented what
    into the public config surface, so the knob has to be renamed the day another engine
    implements it. It also produces two names for one concept.

    So: ONE prefix, and the engine tells you at startup which knobs it is ignoring. A knob that
    silently does nothing is the failure this codebase keeps paying for; a knob that says "I am
    ignoring you" is just a fact you can act on.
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
    "AVATAR_BATCH", "AVATAR_BASE_MAX", "AVATAR_SPLIT", "AVATAR_SPLIT_SIZE",
    "AVATAR_IDLE_WATCHDOG_S", "AVATAR_IDLE_GRACE", "AVATAR_LEAD_FRAMES",
    "AVATAR_END_TAIL_FRAMES", "AVATAR_OUT_Q", "AVATAR_PROFILE",
}
