"""Uncached end-to-end speed of every reader through the live server (what the operator waits for).

Plays every live script turn by turn against POST /api/score, as the page does with Auto-send on.
A fresh tag ("ref <nonce>") ends every caregiver line, so no reading is served from the disk cache
(the smart readers send the model only the relevant clauses, so the tag must sit in those clauses). Measures client wall time and the server's reader / decision split per caregiver turn.

Usage (server running: python -m triage live):
    python experiments/latency_live.py [--readers ...] [--name NAME]
Writes runs/latency/<name>/rows.jsonl and summary.json. Development diagnostic: one laptop
(CPU only for Laya), one network; Jev latency includes OpenRouter's network time.
"""
import argparse
import json
import secrets
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
READERS = ["lexical", "laya-smart-fast", "laya-smart", "laya", "jev", "jev-smart"]


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readers", nargs="+", default=READERS)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--name", default=datetime.now().strftime("live-%Y%m%d-%H%M"))
    a = ap.parse_args()
    scripts = yaml.safe_load((ROOT / "configs/live_scripts.yaml").read_text(encoding="utf-8"))["scripts"]
    out = ROOT / "runs/latency" / a.name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for reader in a.readers:
        for s in scripts:
            turns, tag = [], f" ref {secrets.token_hex(4)}"
            for i, line in enumerate(s["lines"]):
                turns.append({"speaker": line["speaker"], "text": line["text"] + (tag if line["speaker"] == "CG" else ""),
                              "t": float(i)})
                if line["speaker"] != "CG":
                    continue
                t0 = time.perf_counter()
                try:
                    r = post(f"{a.url}/api/score", {"reader": reader, "turns": turns, "no_patient_data": True})
                except urllib.error.HTTPError as e:
                    if e.code == 429:  # the server's own rate limit (60/min): wait, then retry once
                        time.sleep(int(e.headers.get("Retry-After", "5")))
                        r = post(f"{a.url}/api/score", {"reader": reader, "turns": turns, "no_patient_data": True})
                    else:
                        raise
                wall = (time.perf_counter() - t0) * 1000
                row = {"reader": reader, "script": s["id"], "turns": len(turns), "wall_ms": round(wall, 1),
                       **{f"{k}_ms": v for k, v in r["timing_ms"].items()},
                       "cache_hit": any(c.get("cache_hit") for c in r["calls"]),
                       "cost_usd": sum(c.get("cost_usd") or 0 for c in r["calls"])}
                rows.append(row)
                print(json.dumps(row), flush=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "readers": {}}
    for reader in a.readers:
        rs = [r for r in rows if r["reader"] == reader]
        w, rd, dc = ([r[k] for r in rs] for k in ("wall_ms", "reader_ms", "decisions_ms"))
        summary["readers"][reader] = {
            "turns_scored": len(rs), "cache_hits": sum(r["cache_hit"] for r in rs),
            "wall_ms_median": statistics.median(w), "wall_ms_p90": pct(w, 0.9), "wall_ms_max": max(w),
            "reader_ms_median": statistics.median(rd), "decisions_ms_median": statistics.median(dc),
            "cost_usd": round(sum(r["cost_usd"] for r in rs), 5)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
