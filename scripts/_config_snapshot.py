"""Resolve the EFFECTIVE value of every env-driven config knob, so a refactor that moves a
value from .env into a code default can be proven behavior-identical.

Scans the source for os.getenv / _get / _get_int / _get_float call sites, extracts each key
plus its literal default, then applies .env precedence. Emits JSON.

  python -m scripts._config_snapshot output/config_before.json
  python -m scripts._config_snapshot output/config_after.json
  python -m scripts._config_snapshot --diff output/config_before.json output/config_after.json

The --diff form compares ONLY the "effective" map and exits 1 if anything moved -- that is the
assertion. The "defaults" map is informational and is EXPECTED to change during such a refactor.

ASCII-only source. Stdlib only: it deliberately does NOT import the pipeline or the avatar
server (the latter needs torch).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV = REPO / ".env"

# The files that own a config default. Keep this list in sync when a knob moves house.
SOURCES = [
    "pipeline/config.py",
    "pipeline/main.py",
    "local_services/xtts_tts.py",
    "local_services/avatar_client.py",
    # Both avatar servers, deliberately: they share one knob set (the AVATAR_* names), so a
    # default that DISAGREES between them is a real config bug -- it silently changes behaviour
    # Every avatar server, deliberately: they share one knob set (the AVATAR_* names), so a
    # default that DISAGREES between two of them is a real config bug -- it silently changes
    # behaviour when AVATAR_PROVIDER is switched. Listing them all makes snapshot() mark such a
    # knob "AMBIGUOUS:<a>|<b>" instead of letting it hide. Omitting one server is exactly how
    # AVATAR_LEAD_FRAMES once sat at 6 in one and 14 in another for a whole release.
    "local_services/wav2lip_server/app.py",
]

# os.getenv("KEY", "default") | os.environ.get("KEY", "default") | _get/_get_int/_get_float(...)
# re.S so a call split across lines still matches. The default group is optional (_get("KEY")).
# avatar_env is included because the engine-neutral AVATAR_* knobs go through it; it takes the
# same (KEY, default) shape, so it needs no special handling beyond being named here.
CALL = re.compile(
    r"""(?:os\.getenv|os\.environ\.get|avatar_env|_get_int|_get_float|_get)\(\s*
        ["']([A-Z0-9_]+)["']\s*
        (?:,\s*["']([^"']*)["'])?""",
    re.X | re.S,
)


def read_env() -> dict:
    """key -> value from .env, inline '# comment' stripped. Mirrors the config panel's reader."""
    vals = {}
    if not ENV.exists():
        return vals
    for line in ENV.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([A-Z0-9_]+)\s*=(.*)$", line)
        if m:
            vals[m.group(1)] = m.group(2).split("#", 1)[0].strip()
    return vals


def scan() -> dict:
    """key -> {relative_source_path: default_literal}"""
    found = {}
    for rel in SOURCES:
        path = REPO / rel
        if not path.exists():
            continue
        for key, default in CALL.findall(path.read_text(encoding="utf-8")):
            found.setdefault(key, {})[rel] = default
    return found


def snapshot() -> dict:
    env, defaults = read_env(), scan()
    effective = {}
    for key, sites in defaults.items():
        if key in env:
            effective[key] = env[key]
        else:
            # All call sites should agree; if they don't, record the set so the diff shows it.
            lits = sorted(set(sites.values()))
            effective[key] = lits[0] if len(lits) == 1 else "AMBIGUOUS:" + "|".join(lits)
    # Keys that live in .env but no scanned source reads -- surfaces dead keys.
    for key in env:
        effective.setdefault(key, env[key])
    return {"effective": dict(sorted(effective.items())),
            "defaults": {k: dict(sorted(v.items())) for k, v in sorted(defaults.items())}}


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] == "--diff":
        a = json.loads(Path(args[1]).read_text(encoding="utf-8"))["effective"]
        b = json.loads(Path(args[2]).read_text(encoding="utf-8"))["effective"]
        bad = [(k, a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        for key, before, after in bad:
            print("CHANGED  %-36s %r -> %r" % (key, before, after))
        print("\n%d effective value(s) changed" % len(bad))
        return 1 if bad else 0
    out = Path(args[0]) if args else (REPO / "output" / "config_snapshot.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    snap = snapshot()
    out.write_text(json.dumps(snap, indent=2, sort_keys=True), encoding="utf-8")
    print("wrote %s (%d keys)" % (out, len(snap["effective"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
