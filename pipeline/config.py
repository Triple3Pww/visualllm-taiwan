"""Central configuration: keys, model/voice ids, and the language switch.

One stack: faster-whisper STT -> OpenRouter LLM -> XTTS-v2 TTS -> Wav2Lip avatar.
Everything is read from .env so keys stay out of git. Behavioral knobs:
LANGUAGE (en/zh), TTFO_TARGET_SECONDS, the *_PROVIDER switches, and the AVATAR_* knobs.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from local_services.avatar_env import avatar_env

load_dotenv()


def _get(name: str, default: str | None = None) -> str | None:
    # avatar_env rather than os.getenv so the pipeline and the avatar server read every AVATAR_*
    # knob through one function. Behaves exactly like os.getenv, so _get_float/_get_int inherit
    # it for free and no call site has to know about it.
    val = avatar_env(name, default)
    return val.strip() if isinstance(val, str) else val


def _get_float(name: str, default: str) -> float:
    """Parse a numeric env var, falling back to `default` on blank/garbage.

    os.getenv returns "" (not the default) when a key is present-but-empty in
    .env, so a stray `FOO=` would make float("") blow up at import. Fall back.
    """
    raw = _get(name)
    if raw:
        try:
            return float(raw)
        except ValueError:
            import warnings

            warnings.warn(
                f"{name}={raw!r} is not a number; using default {default}.",
                stacklevel=2,
            )
    return float(default)


def _get_int(name: str, default: str) -> int:
    """Parse an integer env var, falling back to `default` on blank/garbage.

    Mirrors _get_float above: these knobs (OPENROUTER_MAX_TOKENS,
    XTTS_SAMPLE_RATE, AVATAR_SIZE/SPLIT_SIZE) are written by free-text
    config-panel fields, so a typo used to crash the pipeline at import with
    a bare ValueError instead of a clear warning.
    """
    raw = _get(name)
    if raw:
        try:
            return int(raw)
        except ValueError:
            import warnings

            warnings.warn(
                f"{name}={raw!r} is not an integer; using default {default}.",
                stacklevel=2,
            )
    return int(default)


# Each avatar engine serves its own port, and the pipeline-side client is engine-agnostic -- so
# the URL is the ONLY thing that decides which engine actually renders. Keep this mapping the
# single source of truth for that.
_AVATAR_PORTS = {"wav2lip": 8003}


def _resolve_avatar_url() -> str:
    """AVATAR_URL, defaulted from AVATAR_PROVIDER so the two can never silently disagree.

    Without this, a stale AVATAR_URL left pointing at another engine's port makes the log name
    one engine while a different one renders every frame -- the label changes, the engine does
    not. An explicit AVATAR_URL still wins (you may be running a server on another host/port),
    but a port that contradicts the provider is warned about loudly, because the failure is
    otherwise invisible: the avatar just works, as the wrong engine.
    """
    provider = (_get("AVATAR_PROVIDER", "wav2lip") or "wav2lip").lower()
    port = _AVATAR_PORTS.get(provider, 8003)
    raw = _get("AVATAR_URL", "")
    if not raw:
        return f"http://127.0.0.1:{port}"
    # 127.0.0.1, never localhost: the servers bind IPv4-only and Windows resolves ::1 first,
    # wasting ~2s per request (P57).
    url = raw.replace("//localhost:", "//127.0.0.1:")
    if f":{port}" not in url:
        import warnings

        warnings.warn(
            f"AVATAR_URL={url!r} does not use port {port}, which is the {provider} port. "
            f"If a {provider} server is not actually listening there, the avatar will run on "
            f"whatever IS -- i.e. the wrong engine, silently.",
            stacklevel=2,
        )
    return url


@dataclass(frozen=True)
class Config:
    # --- language + targets ---
    language: str = _get("LANGUAGE", "en")  # "en" | "zh" | "th"
    ttfo_target_s: float = _get_float("TTFO_TARGET_SECONDS", "3")

    # --- product mode ---
    # ECHO_GUARD=1 mutes the mic while the bot is speaking (half-duplex). DEFAULT IS 0
    # (barge-in, mic always live; the P44 baseline) -> use headphones (or OS echo cancellation)
    # so the avatar's voice doesn't barge in on itself. The old steady-sync blocker is FIXED
    # (P53, 2026-07-15): the avatar client now holds TTSStoppedFrame until the turn's voice
    # fully drains, so BotStoppedSpeaking fires at true end of speech and the P11 stuck-mute
    # (mic dead after the first turn) can no longer arise. VERIFIED LIVE 2026-07-17 (the first
    # time =1 has ever run here): 3 driven turns under steady gave 3/3 mute->unmute cycles,
    # each unmute 1-2ms after BotStopped, and later turns still triggered -- the mic does not
    # stick. What is still UNJUDGED is whether half-duplex is WANTED: =1 kills barge-in for
    # the bot's whole reply, and replies here run 40-66s. Default stays 0 for that reason, not
    # because it's broken. docs/PROBLEMS-AND-FIXES.md P11/P53.
    echo_guard: bool = (_get("ECHO_GUARD", "0") or "0").lower() in ("1", "true", "yes", "on")

    # ALLOW_INTERRUPTIONS=1 (default) = the user can barge in and cut the bot off mid-reply
    # (pipecat broadcasts an interruption when the user starts speaking). =0 = the bot ALWAYS
    # finishes its turn; user speech during playback never cancels it ("can't interrupt").
    # This is the turn-start strategy's `enable_interruptions` flag -- NOT the mic mute
    # (that's echo_guard); this has no mute state machine at all, so the P11-era mute
    # concerns never applied to it. See main.py.
    allow_interruptions: bool = (_get("ALLOW_INTERRUPTIONS", "1") or "1").lower() in ("1", "true", "yes", "on")

    # --- VAD (Silero, local, always-on) — turn-taking feel vs. perceived latency ---
    # VAD_STOP_SECS is the big one: it is the silence the VAD must SEE before it calls
    # end-of-turn, so it sits ENTIRELY BEFORE the TTFO stopwatch starts (t0 = user-stopped)
    # -- it never shows up in a TTFO number, but the user waits every second of it. Lower =
    # snappier replies; too low and it cuts the user off mid-sentence (a pause between clauses
    # reads as end-of-turn). Raise it if the bot keeps interrupting; lower it to feel faster.
    # The other three are sensitivity: CONFIDENCE/MIN_VOLUME gate what counts as speech at all
    # (raise them on a noisy mic that keeps false-triggering), START_SECS is how much speech is
    # needed to call start-of-turn. Defaults = the values these had hardcoded in stages/vad.py.
    vad_stop_secs: float = _get_float("VAD_STOP_SECS", "0.5")
    vad_start_secs: float = _get_float("VAD_START_SECS", "0.2")
    vad_confidence: float = _get_float("VAD_CONFIDENCE", "0.7")
    vad_min_volume: float = _get_float("VAD_MIN_VOLUME", "0.6")

    # --- STT (Deepgram) ---
    deepgram_api_key: str | None = _get("DEEPGRAM_API_KEY")

    # --- STT provider switch (a deliberate fallback switch, like TTS_PROVIDER) ---
    # faster_whisper = local, offline, CPU (default);
    # deepgram       = cloud streaming (interim partials), for a deployment with network budget.
    stt_provider: str = (_get("STT_PROVIDER", "faster_whisper") or "faster_whisper").lower()

    # --- STT: faster-whisper ---
    # CTranslate2 Whisper, self-segmenting on its own Silero VAD. It carries that endpoint
    # detector because this pipeline's transport never pushes VAD user-start/stop frames to the
    # STT (turn-taking runs through Smart Turn downstream), so a plain segmented service would
    # receive audio and never fire.
    # device/compute: "cpu"+"int8" is the deploy default -- STT is only ~20-40ms live, so a GPU
    # offload buys nothing and costs VRAM the avatar wants.
    faster_whisper_model: str = _get("FASTER_WHISPER_MODEL", "small") or "small"
    faster_whisper_device: str = (_get("FASTER_WHISPER_DEVICE", "cpu") or "cpu").lower()
    faster_whisper_compute_type: str = _get("FASTER_WHISPER_COMPUTE_TYPE", "int8") or "int8"
    faster_whisper_traditional: bool = (
        _get("FASTER_WHISPER_TRADITIONAL", "1") or "1").lower() in ("1", "true", "yes", "on")
    faster_whisper_endpoint_silence: float = _get_float("FASTER_WHISPER_ENDPOINT_SILENCE", "0.6")

    # --- LLM (OpenRouter: one key, any model via OPENROUTER_MODEL) ---
    openrouter_api_key: str | None = _get("OPENROUTER_API_KEY")
    openrouter_base_url: str = _get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    openrouter_model: str = _get("OPENROUTER_MODEL", "google/gemini-2.5-flash-lite")
    # Pin OpenRouter to a specific backend provider (e.g. "Groq") so the LLM hop runs on a
    # low-latency inference host instead of the default transpacific Gemini route: cuts TTFT
    # ~1.1-1.6s (tail to 3.6s) -> ~0.7s tight, the dominant TTFO cost + all its variance.
    # Comma-list allowed. Empty = unpinned (today's behavior). See OPENROUTER_MODEL.
    openrouter_provider_only: str = _get("OPENROUTER_PROVIDER_ONLY", "") or ""
    # Hard cap on the reply length. This key sat in .env for weeks describing itself as a
    # "hard reply cap" while NOTHING read it -- so replies were in fact uncapped, and a
    # rambling 35s answer looked like a mystery latency bug instead of a missing knob.
    # 0/empty = unset (no cap), which is what the old behaviour actually was.
    openrouter_max_tokens: int = _get_int("OPENROUTER_MAX_TOKENS", "0")

    # --- LLM provider ---
    # openrouter = any OpenAI-compatible endpoint. OPENROUTER_BASE_URL decides whether that is
    # OpenRouter's cloud or a local Ollama (http://localhost:11434/v1).
    llm_provider: str = (_get("LLM_PROVIDER", "openrouter") or "openrouter").lower()

    # --- TTS: XTTS-v2 (local streaming server at tts/xtts-server, :8004) ---
    # One engine here, but the switch stays: a typo'd TTS_PROVIDER must RAISE in the factory
    # rather than silently pick whatever is left (it once fell through to a cloud voice, and
    # a bill).
    tts_provider: str = (_get("TTS_PROVIDER", "xtts") or "xtts").lower()
    # 127.0.0.1, NOT localhost, and normalized the same way avatar_url is (P57): the server binds
    # 0.0.0.0 = IPv4 ONLY, while Windows resolves localhost to ::1 FIRST. Measured here 2026-07-27:
    # urllib to localhost:8004 = 2.06s, to 127.0.0.1:8004 = 0.00s -- and under aiohttp it does not
    # fail over at all, it just raises "Cannot connect", so the TTS is silently dead.
    xtts_url: str = _get("XTTS_URL", "http://127.0.0.1:8004").replace(
        "//localhost:", "//127.0.0.1:")
    xtts_sample_rate: int = _get_int("XTTS_SAMPLE_RATE", "24000")

    # --- Avatar (local Wav2Lip talking-head server on port 8003) ---
    # Force IPv4: the :8003 server binds 0.0.0.0 (IPv4 only), and on Windows a `localhost`
    # connect tries IPv6 ::1 FIRST and wastes ~2s failing over to IPv4 on every request. That
    # hits BOTH the build_avatar /health check AND the websockets.connect at connect time --
    # a flat ~2s+2s of Connect latency (measured: urllib localhost 2031ms vs 127.0.0.1 0ms).
    # The DEFAULT is already 127.0.0.1; the .replace() then normalizes a user-supplied
    # localhost too, so neither route can reintroduce the ::1 stall. (P57)
    # The URL is DERIVED from avatar_provider unless explicitly set, so selecting an engine
    # cannot leave you pointed at a different one's port -- a wrong engine must fail, not
    # silently render. An explicit AVATAR_URL still wins (see _resolve_avatar_url, which warns
    # when it disagrees with the provider's port).
    avatar_url: str = _resolve_avatar_url()

    # Which lip-sync ENGINE serves avatar_url. The pipeline-side client is engine-agnostic (the
    # proto-2 wire contract is), so this selects which server process you are expected to have
    # started, and on which port.
    #   wav2lip = IIIT Hyderabad weights, no China-origin lineage. 96px mouth ceiling.
    #             Serves :8003, needs its own checkpoint (wav2lip_server/SETUP.md).
    avatar_provider: str = (_get("AVATAR_PROVIDER", "wav2lip") or "wav2lip").lower()

    @property
    def is_mandarin(self) -> bool:
        return self.language.lower().startswith("zh")

    @property
    def avatar_size(self) -> int:
        """Square output frame px (AVATAR_SIZE, default 512). MUST equal the avatar
        server's size AND the transport's video_out_width/height in main.py -- a
        mismatch hands aiortc the wrong dims. Smaller = far less WAN bandwidth (the
        dominant lever vs jitter), at the cost of a softer face."""
        return _get_int("AVATAR_SIZE", "512")

    @property
    def avatar_split(self) -> bool:
        """Split mode (AVATAR_SPLIT): the avatar server streams only the mouth crop and
        /studio composites it over a pristine still. Default off (full-frame, /client works)."""
        return (_get("AVATAR_SPLIT", "0") or "0").lower() in ("1", "true", "yes", "on")

    @property
    def avatar_split_size(self) -> int:
        """Fixed square px of the streamed mouth crop in split mode (AVATAR_SPLIT_SIZE).
        MUST equal the avatar server's value; the WebRTC track is sized to it."""
        return _get_int("AVATAR_SPLIT_SIZE", "256")

    @property
    def avatar_fps(self) -> float:
        """Output fps the avatar server pushes (AVATAR_FPS, ~20 sustainable); main.py
        couples video_out_framerate to it (and avatar.py passes it to the client) so
        they can never diverge and drift."""
        return _get_float("AVATAR_FPS", "20")

    @property
    def avatar_sync_with_audio(self) -> bool:
        """Whether the avatar pins video to audio (sync_with_audio + non-live transport).
        steady (default) = video-master => non-live transport (is_live=False), pins video
        to audio. live = audio-master => free-running transport (is_live=True). When on,
        main.py sets video_out_is_live=False so pipecat honors the per-frame sync."""
        mode = (_get("AVATAR_SYNC_MODE", "steady") or "steady").lower()
        if mode not in ("steady", "prerender"):
            return False
        return (_get("AVATAR_SYNC_WITH_AUDIO", "1") or "1").lower() in ("1", "true", "yes", "on")

    @property
    def system_prompt(self) -> str:
        if self.is_mandarin:
            # First-sentence-short is a zh TTFO lever (KEPT): the TTS prefills a whole sentence
            # before emitting any audio, so a short opener cuts the first-chunk TTFB. It caps
            # only the OPENER, not the total length -- so a long, detailed answer can still
            # start fast. The 2-3-sentence brevity cap was removed so zh speaks fuller/longer.
            return (
                "你是一個友善、健談的語音助理。"
                "請用自然、口語化、適合朗讀的方式回答，內容要豐富、講得完整一些，"
                "每次回覆大約 5 到 8 句，把重點說清楚，適時補充細節、原因或例子，展開說明，不要只講一兩句就結束，"
                "第一句話要特別短（十個字以內），先點出重點，讓語音能馬上開始，後面幾句再慢慢展開，"
                "避免使用表情符號、條列符號或特殊格式。"
            )
        return (
            "You are a friendly, concise voice assistant. Answer in a natural, "
            "spoken style. Keep sentences short. Do not use emojis, bullet "
            "points, or any special formatting — your text will be read aloud. "
            "Keep every reply brief — at most 2-3 short sentences. If the topic is "
            "big, give the short answer and offer to say more, rather than monologuing."
        )


config = Config()
