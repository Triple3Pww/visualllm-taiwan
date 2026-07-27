"""Avatar: local audio-driven lip-sync running on the GPU.

The avatar consumes the TTS audio stream and emits a synced video+audio stream.
It is the dominant latency cost, so it runs locally (no cloud round-trip).

Engine: Wav2Lip (IIIT Hyderabad) in local_services/wav2lip_server/, port 8003, driven by
the portrait in AVATAR_REF. The client below is deliberately engine-agnostic -- it speaks
the proto-2 wire contract (16-byte frame header, `audio_pos` pairing), not anything
Wav2Lip-specific, so the URL is what decides which engine actually renders.

Quality ceiling worth knowing before judging the output: Wav2Lip renders a 96px mouth
region.
"""
from __future__ import annotations

from pipeline.config import Config


def _fetch_health(base_url: str) -> dict | None:
    """GET /health. DELIBERATELY NOT CACHED -- ask the server every time.

    A first version cached this per URL, to spend one request per process instead of one per
    connect. It was wrong twice in one session, and both failures were silent:

      * caching a MISS pinned the square fallback for the life of the process, because the avatar
        server and the pipeline start together and the first connect can land while the server is
        still loading its model (`frame=256x256` at 03:01 vs `frame=256x144` at 03:03 in
        pipeline.log);
      * caching a HIT survives an avatar change -- swapping the preset changes the portrait's
        aspect (a 16:9 portrait -> 256x144, a square one -> 256x256), so the remembered size
        becomes the wrong size for the face now on screen.

    Neither shows up as an error. A wrong frame size does not raise; it shears the picture into
    repeats (see _img_size and archive/_img_size_nonsquare_test.py). Against that, the saving was
    one HTTP GET to 127.0.0.1, which is instant (P57 -- that is exactly why the pre-flight check
    could afford to be a plain blocking call). Correctness is simply worth more than a free
    request, so there is no cache here and no cache to invalidate.

    Still only ONE call per caller per connect, and P47.2 still applies: never let this run
    anywhere but the connect path, where a loopback GET is unmeasurable.

    (Uses a 127.0.0.1 base_url, NOT localhost -- see config.avatar_url and P57: on Windows a
    `localhost` connect wastes ~2s failing over IPv6 ::1 before falling back to IPv4.)
    """
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=2) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001 -- a down server is a warning, not a crash
        return None


def resolve_frame_size(cfg: Config) -> tuple[int, int]:
    """The (width, height) the avatar server actually puts on the wire.

    ASKED, not computed. The frame carries the source portrait's aspect ratio and only the
    avatar server has the portrait, so re-deriving it here would put the same decision in two
    processes -- the P62 failure, and this one would surface as an aiortc reshape error rather
    than a warning. main.py sizes the WebRTC track from this and build_avatar tags every frame
    with it; they MUST agree, so they call the same function.

    Falls back to the square when the server is unreachable or too old to report `frame`, which
    is exactly the behaviour that shipped before -- a down avatar server should fail at the
    websocket connect with its own clear message, not here.
    """
    if cfg.avatar_split:
        fallback = (cfg.avatar_split_size, cfg.avatar_split_size)
    else:
        fallback = (cfg.avatar_size, cfg.avatar_size)

    health = _fetch_health(cfg.avatar_url)
    frame = (health or {}).get("frame")
    if isinstance(frame, (list, tuple)) and len(frame) == 2:
        try:
            w, h = int(frame[0]), int(frame[1])
            if w > 0 and h > 0:
                return w, h
        except (TypeError, ValueError):
            pass
    return fallback


def build_avatar(cfg: Config):
    from loguru import logger

    from local_services.avatar_client import AvatarVideoService

    # OUTPUT fps the server pushes (config.avatar_fps). The server
    # frame-drops to this so a sub-realtime GPU stays realtime. INTEGER fps so the
    # server push rate == the transport's video_out_framerate EXACTLY (main.py couples
    # both to config.avatar_fps; a mismatch slowly desyncs A/V).
    fps = cfg.avatar_fps
    # Frame size must match what the server SENDS and main.py's video_out_*; the service tags
    # every frame with this, so a wrong value hands aiortc bad dims. All three now read the
    # server's own answer through resolve_frame_size (see its docstring).
    w, h = resolve_frame_size(cfg)
    _warn_if_server_down(cfg.avatar_url)

    if cfg.avatar_split:
        logger.info(f"Avatar: Wav2Lip SPLIT at {cfg.avatar_url} (fps={fps}, crop={w}x{h})")
    else:
        logger.info(f"Avatar: local Wav2Lip at {cfg.avatar_url} (output fps={fps}, frame={w}x{h})")
    return AvatarVideoService(base_url=cfg.avatar_url, fps=int(fps), image_size=(w, h))


def _warn_if_server_down(base_url: str) -> None:
    """Best-effort pre-flight: warn loudly if the local avatar server isn't up
    yet, so the failure mode is obvious instead of a cryptic websocket error.

    (Uses a 127.0.0.1 base_url, NOT localhost -- see config.avatar_url: on Windows a
    `localhost` connect wastes ~2s failing over IPv6 ::1 before the IPv4 fallback, since
    the server listens on 0.0.0.0 only. With 127.0.0.1 this is ~0ms up / instant-RST down,
    so a plain blocking check no longer stalls the connect.)"""
    from loguru import logger

    # Name the exact command the user needs, including the non-obvious part: the checkpoint is
    # a separate download, so "server not reachable" is often really "weights not fetched".
    start_hint = (
        "  python -m local_services.wav2lip_server.app   (needs a checkpoint -- see "
        "local_services/wav2lip_server/SETUP.md)"
    )

    health = _fetch_health(base_url)   # uncached GET -- see _fetch_health
    if health is None:
        logger.warning(
            f"Avatar server not reachable at {base_url}. Start it first:\n{start_hint}"
        )
    elif health.get("ok"):
        logger.info(f"Avatar server is up at {base_url}.")
    else:
        logger.warning(f"Avatar server at {base_url} is reachable but not ready.")
