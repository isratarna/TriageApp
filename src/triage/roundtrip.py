"""ASR round trip:  python -m triage asr-roundtrip --set scripts --engines groq-whisper-v3 gemini-transcribe

Every caregiver line of a benchmark set is spoken by Gemini TTS (several voices), optionally passed
through a simulated phone channel, and transcribed by each STT engine, with and without domain
vocabulary biasing. Outputs in runs/asr/<name>/:
  transcripts.jsonl  one row per (line, voice, channel, engine, bias): ref, hyp, WER, CER, latency
  metrics.json       mean WER/CER and median latency per configuration
  confusions.json    word substitutions (ref -> hyp) with counts, per engine: the evidence base for
                     configs/bangla.yaml asr_variants (derive them from DEVELOPMENT sets only)
  report.md

Bench uses the transcripts as a reading condition: `--conditions asr-run:<name>:<engine>` (see bench.py).
Caveat for the thesis: synthetic speech from one vendor is cleaner and more uniform than callers on
a phone; Gemini TTS -> Gemini Transcribe may also favour one vendor. Real role-play recordings remain
the real test (spec DATA 5).
"""
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from . import speech
from .bench import load_cases
from .cache import ROOT
from .config import load_registry

OUT = ROOT / "runs" / "asr"
BLOCK_ENGINES = ("gemini-transcribe",)  # free tier: 25 requests/day/model (HTTP 429 detail, 2026-10-04)
SEP = "\n\n"  # between caregiver lines in one TTS request (one paragraph each)


def text_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def lines(which):
    """Unique caregiver texts of a set, in first-seen order."""
    seen = {}
    for case in load_cases(which, load_registry()):
        for t in case["turns"]:
            if t["speaker"] == "CG":
                seen.setdefault(t["text"], None)
    return list(seen)


STYLE = ("A parent speaking Bangla on the phone to a health worker. Read each paragraph as a separate "
         "utterance, with a clear two-second pause between paragraphs.")


def run(which="scripts", engines=("groq-whisper-v3", "gemini-transcribe"), voices=("gemini-3.8-flash-lite-tts:Kore",),
        channels=("clean", "phone"), bias=(False, True), name=None, workers=4, batch=12):
    """`voices`: "<tts model>:<voice>" (each TTS model has its own small daily quota on the free tier)."""
    texts = lines(which)
    name = name or f"{which}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    chunks = [texts[i:i + batch] for i in range(0, len(texts), batch)]
    print(f"{len(texts)} caregiver lines -> {len(chunks)} TTS requests per voice (batches of {batch}; cached in cache/tts/)")

    # Units of audio to transcribe: one caregiver line cut at a pause ("line"), or the whole TTS block
    # ("block"), whose transcript is mapped back to lines by word alignment. Engines in BLOCK_ENGINES
    # (tight free-tier request quotas) get blocks; the others get lines, or the block when a block's
    # pauses are not clear enough to cut.
    units = []  # (texts, voice, channel, wav, kind)
    for voice in voices:
        model, _, vname = voice.partition(":")
        for chunk in chunks:
            wav = speech.synthesize(SEP.join(chunk), vname or "Kore", model=model, style=STYLE)
            bounds = speech.split_on_pauses(wav, len(chunk), lengths=[len(x) for x in chunk])
            pieces = [(chunk, wav, "block")]
            if bounds:
                pieces += [([t], speech.clip(wav, *bounds[k]), "line") for k, t in enumerate(chunk)]
            for texts_, w, kind in pieces:
                for channel in channels:
                    seed = int(text_id(SEP.join(texts_) + voice), 16) % 2**32
                    units.append((texts_, voice, channel, w if channel == "clean" else speech.phone_channel(w, seed=seed), kind))
    cut = {tuple(u[0]) for u in units if u[4] == "line"}
    print(f"{len(cut)} of {len(texts)} lines cut at pauses")

    def wanted(unit, engine):
        texts_, kind = unit[0], unit[4]
        if engine in BLOCK_ENGINES:
            return kind == "block"
        return kind == "line" or (kind == "block" and not all((t,) in cut for t in texts_))
    jobs = [(u, e, b) for u in units for e in engines for b in bias if wanted(u, e)]

    def stt(job):
        (texts_, voice, channel, wav, kind), engine, b = job
        base = {"voice": voice, "channel": channel, "engine": engine, "bias": b, "clip": kind}
        try:
            r = speech.transcribe(wav, engine=engine, bias=b)
        except RuntimeError as e:  # recorded, never silently dropped
            return [{**base, "text_id": text_id(t), "ref": t, "error": str(e)} for t in texts_]
        hyps = [r["text"]] if len(texts_) == 1 else map_to_lines(texts_, r["text"])
        out_rows = []
        for t, hyp in zip(texts_, hyps):
            wer, cer = speech.error_rates(t, hyp)
            out_rows.append({**base, "text_id": text_id(t), "ref": t, "hyp": hyp, "wer": round(wer, 4),
                             "cer": round(cer, 4), "latency_ms": r["latency_ms"] if len(texts_) == 1 else None,
                             "cache_hit": r["cache_hit"], "model": r["model"], "quality": r["quality"]})
        return out_rows

    print(f"{len(jobs)} transcription requests")
    with ThreadPoolExecutor(workers) as ex:
        rows = [row for rs in ex.map(stt, jobs) for row in rs]
    with open(out / "transcripts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    groups, conf = defaultdict(list), defaultdict(Counter)
    for r in rows:
        key = f"{r['engine']}|{r['channel']}|bias={r['bias']}"
        groups[key].append(r)
        if "hyp" in r:
            for a, b in speech.align(speech._norm_words(r["ref"]), speech._norm_words(r["hyp"])):
                if a != b:
                    conf[r["engine"]][f"{a or '∅'} -> {b or '∅'}"] += 1
    metrics = {k: {"n": len(v), "errors": sum("error" in r for r in v),
                   "wer": round(statistics.mean(r["wer"] for r in v if "wer" in r), 4) if any("wer" in r for r in v) else None,
                   "cer": round(statistics.mean(r["cer"] for r in v if "cer" in r), 4) if any("cer" in r for r in v) else None,
                   "latency_ms_median": round(statistics.median(r["latency_ms"] for r in v if r.get("latency_ms") and not r.get("cache_hit")), 1)
                   if any(r.get("latency_ms") and not r.get("cache_hit") for r in v) else None}
               for k, v in sorted(groups.items())}
    manifest = {"set": which, "lines": len(texts), "voices": list(voices), "channels": list(channels),
                "engines": list(engines), "bias": list(bias), "tts_style": STYLE, "batch": batch,
                "lines_cut_at_pauses": len(cut), "block_engines": list(BLOCK_ENGINES),
                "whisper_prompt": speech.whisper_prompt(), "vocabulary": speech.vocabulary(),
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "metrics.json").write_text(json.dumps({"manifest": manifest, "metrics": metrics}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "confusions.json").write_text(json.dumps({e: c.most_common() for e, c in conf.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines_md = [f"# ASR round trip: {which} ({len(texts)} caregiver lines)", "",
                "Synthetic speech (Gemini TTS); not a real-caller estimate. WER/CER after NFC, lower case, punctuation removed.", "",
                "| engine | channel | bias | n | errors | WER | CER | median latency (ms, uncached) |", "|---|---|---|---|---|---|---|---|"]
    for k, m in metrics.items():
        e, c, b = k.split("|")
        lines_md.append(f"| {e} | {c} | {b.split('=')[1]} | {m['n']} | {m['errors']} | {m['wer']} | {m['cer']} | {m['latency_ms_median']} |")
    lines_md += ["", "## Most frequent word confusions (ref -> hyp)", ""]
    for e, c in conf.items():
        lines_md.append(f"**{e}**: " + "; ".join(f"{p} ({n})" for p, n in c.most_common(25)))
        lines_md.append("")
    (out / "report.md").write_text("\n".join(lines_md), encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8"))
    return out


def map_to_lines(refs, hyp_text):
    """Split one block transcript into per-line hypotheses: align all reference words (tagged with
    their line) to the hypothesis words; each hypothesis word goes to the line of the reference word
    it aligns with (an inserted word goes to the line before it)."""
    ref_words, owner = [], []
    for k, t in enumerate(refs):
        ws = speech._norm_words(t)
        ref_words += ws
        owner += [k] * len(ws)
    out, line, i = [[] for _ in refs], 0, 0
    for a, b in speech.align(ref_words, speech._norm_words(hyp_text)):
        if a is not None:
            line = owner[i]
            i += 1
        if b is not None:
            out[line].append(b)
    return [" ".join(ws) for ws in out]


def load_hypotheses(name, engine, channel="clean", bias=True, voice=None):
    """{ref text: hyp text} from a round-trip run, for bench's asr-run condition (first voice by default)."""
    path = OUT / name / "transcripts.jsonl"
    if not path.exists():
        raise RuntimeError(f"no ASR round trip named {name!r} (python -m triage asr-roundtrip --name {name})")
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    voice = voice or next((r["voice"] for r in rows), None)
    return {r["ref"]: r["hyp"] for r in rows if r["engine"] == engine and r["channel"] == channel
            and r["bias"] == bias and r["voice"] == voice and "hyp" in r}
