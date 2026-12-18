"""Disk cache and call log for every model call (spec B, protocol rule 7).

Each call is keyed by the sha256 of its full request (backend, pinned model/version, state,
questions or prompt). A cached record holds the raw output and is replayed on later runs, so
experiments re-run bit-identically without calling the model again. Every call, hit or miss,
is appended to logs/calls.jsonl: model, version, input hash, tokens, raw output, latency,
cost, timestamp.
"""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache"
LOG_PATH = ROOT / "logs" / "calls.jsonl"
# The live server names its backends with this prefix (cache/live-jev/, cache/live-stt-*/), so its call
# text can be purged by age without touching the research caches that benchmark replays depend on.
LIVE_PREFIX = "live-"


class CacheMiss(RuntimeError):
    """Raised in offline mode when a call is not cached (nothing is sent to a model)."""


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def provider_error(body):
    """A short message from a provider's HTTP error body. Never the body itself: error bodies can echo
    the request, which is the caregiver's conversation."""
    try:
        err = json.loads(body).get("error", "")
    except (ValueError, AttributeError, TypeError):
        return ""
    msg = err.get("message", "") if isinstance(err, dict) else err
    return msg[:120] if isinstance(msg, str) else ""


def purge_expired(hours=None):
    """Delete live-server cache entries older than `hours` (default TRIAGE_CACHE_HOURS, else 12).
    Only LIVE_PREFIX folders are touched. Replays inside one call are minutes apart, so they still hit."""
    if hours is None:
        hours = float(os.environ.get("TRIAGE_CACHE_HOURS", "12"))
    cutoff = time.time() - hours * 3600
    removed = 0
    for f in CACHE_DIR.glob(f"{LIVE_PREFIX}*/**/*"):
        try:
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink()
                removed += 1
        except FileNotFoundError:  # another thread removed it first
            pass
    return removed


def _append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def cached_call(backend, request, fn, offline=False):
    """Return the record for `request`, calling `fn(request) -> (raw_output, meta)` on a miss.

    `meta` carries model_version, input_tokens, output_tokens, cost_usd, context_truncated.
    Failed calls are logged (with the error) but never cached.
    """
    h = sha256_json({"backend": backend, "request": request})
    path = CACHE_DIR / backend / h[:2] / f"{h}.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        record["cache_hit"] = True
    else:
        if offline:
            raise CacheMiss(f"{backend} call {h[:12]} is not cached and offline mode is on")
        base = {"backend": backend, "input_hash": h,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        t0 = time.perf_counter()
        try:
            raw, meta = fn(request)
        except Exception as e:
            _append(LOG_PATH, {**base, "error": f"{type(e).__name__}: {e}",
                                     "latency_ms": (time.perf_counter() - t0) * 1000})
            raise
        record = {**base, **meta, "latency_ms": (time.perf_counter() - t0) * 1000,
                  "latency_measured": "client wall clock around the call (network + inference)",
                  "raw_output": raw, "request": request, "cache_hit": False}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    # STT output is the transcript itself, so it stays in the cache file only (keyed by input_hash).
    _append(LOG_PATH, {k: v for k, v in record.items()
                       if k != "request" and not (k == "raw_output" and "stt-" in backend)})
    return record
