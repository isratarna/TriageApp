"""Label and rank the demo calls once (webapp_spec.md 7.6 mode 1, build plan B10).

Reads the dataset repo's calls/ folder (index.csv + srt/*.srt) and ../dataset/all_calls.jsonl, and appends one row
per call to calls/demo_labels.jsonl. Gemini hears the call's audio and reads its numbered words, and gives only the word numbers where the speaker
changes, plus a score: the text itself never comes from the model, so the labelled lines always join back to the
original transcript. Words, not sentences, because a turn can change mid-sentence with no punctuation.

    python scripts/label_demo_calls.py                 # every call not yet in demo_labels.jsonl (resumable)
    python scripts/label_demo_calls.py --only=ID,ID    # a smoke test on a few calls (printed, not saved)
    python scripts/label_demo_calls.py --out=demo_labels.new.jsonl   # relabel everything into a new file
"""
import argparse
import base64
import csv
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# 22 Dec: flash-lite (even with high thinking) gave "রাতে ঘুমাতে পারে না" in p2bIwfajgRU_01 to the host; only flash split it
# right, so no lite fallback: a call that fails is retried by a rerun, a wrong label would stay. 3.8-flash answered 503.
MODELS = ("gemini-3.5-flash",)
# 22 Dec test on one call: flash (low thinking) 32 s, flash-lite 12 s, same speakers; no thinking budget timed out
THINK = {"gemini-3.5-flash": {"thinkingConfig": {"thinkingLevel": "low"}}}
OUT_NAME = "demo_labels.jsonl"
SCHEMA = {"type": "OBJECT", "required": ["turns", "score", "child", "reason"], "properties": {
    "turns": {"type": "ARRAY", "items": {"type": "OBJECT", "required": ["word", "speaker"], "properties": {
        "word": {"type": "INTEGER"}, "speaker": {"type": "STRING", "enum": ["HW", "CG"]}}}},
    "score": {"type": "INTEGER"}, "child": {"type": "BOOLEAN"}, "reason": {"type": "STRING"}}}

PROMPT = """The audio is the caller's part of a real phone call to a Bangla TV/radio health show (Bangladesh or
Kolkata). Two people speak: the show's HOST (label "HW") and the CALLER (label "CG"). The host greets, asks questions
(age, how many days, which symptoms...), and says short words like "জ্বী", "আচ্ছা", "বলুন". The caller describes the
illness. The doctor's advice is not included. Below is the audio's subtitle text, one subtitle per line with its time,
every word numbered; ">>" before a word means the subtitles mark a change of speaker there (a hint, not always right).
The two people often cut in on each other mid-sentence with no punctuation, so listen to the voices: they decide
who says each word, not how the text reads.

Caller details from the dataset: relation={relation}, patient age={age}, disease={disease}.

Words:
{pieces}

Return JSON:
- "turns": every turn in order, each {{"word": the number of the turn's first word, "speaker": "HW" or "CG"}}.
  The first turn starts at word 1; word numbers increase and stay within 1-{n}. A turn lasts until the next one.
- "score": 0-10, how good this call is as a demo of a health worker questioning a caregiver. Most important: real
  back-and-forth, the host asks questions (age, days of fever, which symptoms) and the caller answers. Next: symptoms
  clearly described. A child as the patient is a bonus, not a rule: an adult call with good back-and-forth beats a
  child call with none. Very short, unclear or one-way calls score 0-3.
- "child": true if the patient is a child (under 18).
- "reason": one short English sentence (at most 15 words) explaining the score."""


def pieces(text):
    """Cut one subtitle cue into words, keeping every character. A '>>' (speaker change) starts a piece and
    is dropped from its text. Returns [{"text", "mark"}]; the texts joined equal the cue without its '>>' marks."""
    out = []
    for k, seg in enumerate(text.split(">>")):
        parts = re.findall(r"^\s+|\S+\s*", seg)
        assert "".join(parts) == seg, seg
        for j, p in enumerate(parts):
            if p.strip():
                out.append({"text": p, "mark": k > 0 and not "".join(parts[:j]).strip()})
            elif out:
                out[-1]["text"] += p  # whitespace between pieces stays with the previous piece
    return out


def parse_srt(text):
    """[(start_s, end_s, text)] from SRT text."""
    def secs(t):
        h, m, rest = t.strip().split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
    cues = []
    for block in re.split(r"\n\s*\n", text.strip().replace("\r\n", "\n")):
        lines = block.split("\n")
        i = next((n for n, line in enumerate(lines) if "-->" in line), None)
        if i is None:
            continue
        a, b = lines[i].split("-->")
        cues.append((secs(a), secs(b), " ".join(lines[i + 1:]).strip()))
    return cues


def timed_pieces(cues):
    """Every cue's pieces, each with a share of the cue's time in proportion to its length."""
    out = []
    for c, (start, end, text) in enumerate(cues):
        ps = [{**p, "cue": c} for p in pieces(text)]
        total = sum(len(p["text"].strip()) for p in ps) or 1
        t = start
        for p in ps:
            d = (end - start) * len(p["text"].strip()) / total
            out.append({**p, "start": round(t, 2), "end": round(t + d, 2)})
            t += d
        if ps:
            out[-1]["text"] = out[-1]["text"].rstrip() + " "  # cues are separate lines: never glue their words
    return out


def speakers_of(turns, n):
    """One speaker per word from turns [{word (1-based first word), speaker}]; a turn lasts until the next one."""
    starts = [t.get("word") for t in turns]
    if not (turns and starts[0] == 1 and all(isinstance(w, int) for w in starts) and starts == sorted(set(starts))
            and starts[-1] <= n and all(t.get("speaker") in ("HW", "CG") for t in turns)):
        raise ValueError(f"bad turns {turns[:10]} for {n} words")
    ends = starts[1:] + [n + 1]
    return [t["speaker"] for t, a, b in zip(turns, starts, ends) for _ in range(a, b)]


def lines_of(tp, speakers):
    """Merge neighbouring pieces with the same speaker into lines [{start, end, speaker, text}]."""
    lines = []
    for p, s in zip(tp, speakers):
        if lines and lines[-1]["speaker"] == s:
            lines[-1]["text"] += p["text"]
            lines[-1]["end"] = p["end"]
        else:
            lines.append({"start": p["start"], "end": p["end"], "speaker": s, "text": p["text"]})
    for prev, line in zip([None] + lines, lines):
        line["text"] = " ".join(line["text"].split())
        if prev and line["start"] < prev["start"]:  # auto-captions can overlap: lines must appear in order
            line["start"] = prev["start"]
            line["end"] = max(line["end"], line["start"])
    return lines


def norm(text):
    return " ".join(text.replace(">>", " ").split())


def ask(prompt, audio):
    """Gemini's JSON answer, from the first model that works; each model tries the .env key list in turn."""
    from triage import speech
    config = {"temperature": 0, "responseMimeType": "application/json", "responseSchema": SCHEMA}
    clip = {"inlineData": {"mimeType": "audio/mpeg", "data": base64.b64encode(audio).decode()}}
    err = None
    for model in MODELS:
        body = json.dumps({"contents": [{"parts": [clip, {"text": prompt}]}],
                           "generationConfig": {**config, **THINK.get(model, {})}}).encode()
        try:
            raw = speech._with_key("GEMINI_API_KEY", lambda k, r429: speech._http(
                f"{speech.GEMINI}/models/{model}:generateContent", body,
                {"x-goog-api-key": k, "Content-Type": "application/json"}, timeout=150, retries=1, retry_429=r429))  # slow: fall to the next model
            text = "".join(p.get("text", "") for p in raw["candidates"][0]["content"]["parts"])
            return json.loads(text), raw.get("modelVersion", model)
        except (RuntimeError, OSError, KeyError, IndexError, ValueError) as e:  # OSError: a read timeout
            err = e
    raise RuntimeError(f"every model failed: {err}")


def label(row, meta, calls_dir):
    cues = parse_srt((calls_dir / row["srt_file"]).read_text(encoding="utf-8"))
    tp = timed_pieces(cues)
    listing = "\n".join(
        f"[{cues[c][0]:.0f}-{cues[c][1]:.0f}s] " + " ".join(f"{'>> ' if p['mark'] else ''}{i + 1}:{p['text'].strip()}"
                                                     for i, p in enumerate(tp) if p["cue"] == c)
        for c in range(len(cues)))
    prompt = PROMPT.format(relation=meta.get("relation") or "?", age=meta.get("patient_age") or "?",
                           disease=row.get("disease_mentioned") or "?", pieces=listing, n=len(tp))
    audio = (calls_dir / row["audio_file"]).read_bytes()
    for attempt in range(2):
        ans, model = ask(prompt, audio)
        try:
            sp = speakers_of(ans.get("turns") or [], len(tp))
            if isinstance(ans.get("score"), int):
                break
            raise ValueError("no score")
        except ValueError:
            if attempt:
                raise
    lines = lines_of(tp, sp)
    # the text never comes from the model; this guards the cutting code (spec acceptance check 12)
    assert norm(" ".join(x["text"] for x in lines)) == norm(" ".join(c[2] for c in cues)), row["call_id"]
    return {"id": row["call_id"], "region": row["region"], "category": row["category"],
            "summary": row["short_summary"], "duration_sec": float(row["duration_sec"] or 0),
            "transcript_source": meta.get("transcript_source"), "audio_file": row["audio_file"],
            "lines": lines, "score": max(0, min(10, ans["score"])), "child": bool(ans["child"]),
            "reason": str(ans["reason"]).strip()[:200],
            "turns": len(lines),  # speaker changes + 1; a tie-breaker after score (captions have no "?")
            "model": model, "made": date.today().isoformat()}


def main(argv=None):
    from triage.__main__ import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", default=os.environ.get("DEMO_CALLS_DIR"), help="the dataset repo's calls/ folder")
    ap.add_argument("--only", type=lambda s: s.split(","), help="comma-separated call ids to label and print; nothing is saved")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=OUT_NAME, help="file name inside --calls to append to")
    a = ap.parse_args(argv)
    if not a.calls:
        sys.exit("set DEMO_CALLS_DIR in .env or pass --calls")
    calls_dir = Path(a.calls)
    rows = [r for r in csv.DictReader(open(calls_dir / "index.csv", encoding="utf-8-sig"))
            if (calls_dir / r["audio_file"]).is_file()]  # the labeller listens; the app shows only calls with audio
    meta = {}
    for line in open(calls_dir.parent / "dataset" / "all_calls.jsonl", encoding="utf-8"):
        r = json.loads(line)
        meta[r["call_id"]] = r
    out = calls_dir / a.out
    if a.only:
        for row in (r for r in rows if r["call_id"] in a.only):
            rec = label(row, meta.get(row["call_id"], {}), calls_dir)
            print(json.dumps(rec, ensure_ascii=False, indent=1))
        return
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [r for r in rows if r["call_id"] not in done]
    print(f"{len(done)} already labelled, {len(todo)} to go", flush=True)
    lock, stats, t0 = threading.Lock(), {"ok": 0, "failed": 0}, time.time()

    def one(row):
        try:
            rec = label(row, meta.get(row["call_id"], {}), calls_dir)
        except Exception as e:  # one bad call must not stop the run; a rerun retries it
            with lock:
                stats["failed"] += 1
                print(f"FAILED {row['call_id']}: {str(e)[:160]}", flush=True)
            return
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["ok"] += 1
            n = stats["ok"] + stats["failed"]
            if n % 10 == 0:
                print(f"[{n}/{len(todo)}] ok {stats['ok']} failed {stats['failed']} {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    print(f"done: ok {stats['ok']} failed {stats['failed']} in {time.time() - t0:.0f}s; rerun to retry failures", flush=True)


if __name__ == "__main__":
    main()
