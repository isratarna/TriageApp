"""T24 part 2 (issue #17, gate G1b): a second machine transcript of the dev calls' audio, and word error rates against it.

Reference: Azure Speech fast transcription (bn-BD for Bangladesh calls, bn-IN for Kolkata calls) on member C's own Azure
resource. It is a speech recogniser, not an LLM (Azure's LLM speech is not offered in the regions open to C's student
subscription) and not a human, so these are disagreement rates with a better-resourced machine, not true error rates.

  python experiments/asr_reference.py transcribe [limit]   # dev-A/dev-B audio only; resumable; $2 of the shared cap
  python experiments/asr_reference.py wer                  # markdown table; prints no call text
  python experiments/asr_reference.py wer <name> [...]     # the same for other recognisers (issue #18): runs/t24/asr/<name>/
Run at the repo root with TRIAGE_DATASET_REPO set. Transcripts stay in runs/t24/llm_ref/ (git-ignored).

API (read 2026-12-16): learn.microsoft.com/azure/ai-services/speech-service/fast-transcription-create, api-version
2025-10-15. Price: $0.36 per audio hour (prices.azure.com, japaneast, meter "Fast Transcription Speech To Text").
"""
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np

from t2_wer import edits, words as t2_words  # same folder
from triage.__main__ import load_dotenv
from triage.gen_pool import CostCap

OUT, LEDGER = Path("runs/t24/llm_ref"), Path("runs/gen/cost.json")
USD_PER_HOUR, BUDGET_USD = 0.36, 2.0
LOCALE = {"BD": "bn-BD", "Kolkata": "bn-IN"}


def words(s):
    """Whole Bangla words. T2's `\\w+` does not match vowel signs or the hasanta, so it cuts one word into several pieces."""
    s = unicodedata.normalize("NFC", s or "").replace("\u200c", "").replace("\u200d", "")
    return re.findall(r"[\w\u0980-\u09ff]+", s.lower())


assert words("অনেক জ্বর।") == ["অনেক", "জ্বর"] and len(t2_words("অনেক জ্বর।")) == 4


def git(path):
    return subprocess.run(["git", "-C", os.environ["TRIAGE_DATASET_REPO"], "show", f"origin/main:{path}"],
                          capture_output=True, check=True).stdout


def dev_calls():
    """{call id: calls/index.csv row} for the dev calls only; the dataset repo holds the test calls too."""
    lines = Path("data/real/calls.jsonl").read_text(encoding="utf-8").split("\n")
    split = {c["id"]: c["split"] for c in map(json.loads, filter(None, lines))}
    dev = {i for i, s in split.items() if s in ("dev-A", "dev-B")}
    rows = csv.DictReader(io.StringIO(git("calls/index.csv").decode("utf-8-sig")))
    out = {r["call_id"]: r for r in rows if r["call_id"] in dev}
    assert out.keys() == dev, f"{len(dev - out.keys())} dev calls are missing from calls/index.csv"
    return out


def post(audio, locale):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="definition"\r\n\r\n{json.dumps({"locales": [locale]})}\r\n'
            f'--{b}\r\nContent-Disposition: form-data; name="audio"; filename="call.mp3"\r\n'
            "Content-Type: audio/mpeg\r\n\r\n").encode() + audio + f"\r\n--{b}--\r\n".encode()
    host = os.environ["AZURE_AIS_BASE_URL"].split("//")[1].split("/")[0].replace("services.ai", "cognitiveservices")
    req = urllib.request.Request(f"https://{host}/speechtotext/transcriptions:transcribe?api-version=2025-10-15", data=body,
                                 headers={"Ocp-Apim-Subscription-Key": os.environ["AZURE_AIS_API_KEY"],
                                          "Content-Type": f"multipart/form-data; boundary={b}"})
    for attempt in range(6):
        try:
            return json.load(urllib.request.urlopen(req, timeout=90))
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or attempt == 5:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:200]!r}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == 5:
                raise
        time.sleep(3 * 2 ** attempt)


def transcribe(limit=None):
    load_dotenv()
    calls = dev_calls()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [i for i in sorted(calls) if not (OUT / f"{i}.json").exists()][:limit]
    spent = json.loads(LEDGER.read_text())["spent_usd"]
    cap = CostCap(LEDGER, min(float(os.environ["AZURE_CAP"]), spent + BUDGET_USD), (0.0, 0.0))
    failed = 0
    for i in todo:
        usd = float(calls[i]["duration_sec"]) / 3600 * USD_PER_HOUR
        if not cap.reserve(usd):
            raise SystemExit("cost cap reached")
        loc = LOCALE[calls[i]["region"]]
        try:
            r = post(git(f"calls/{calls[i]['audio_file']}" if not calls[i]["audio_file"].startswith("calls/")
                         else calls[i]["audio_file"]), loc)
        except RuntimeError as e:
            cap.settle(usd, 0.0)
            failed += 1
            print(i, e)
            continue
        cap.settle(usd, r.get("durationMilliseconds", 0) / 3.6e6 * USD_PER_HOUR)
        rec = {"locale": loc, "duration_ms": r.get("durationMilliseconds"),
               "text": " ".join(p["text"] for p in r.get("combinedPhrases", []))}
        tmp = OUT / f"{i}.tmp"
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, OUT / f"{i}.json")
    print(f"{len(todo) - failed} transcribed, {failed} failed; ledger ${cap.spent:.3f}")


def recognisers(names):
    """T24 recognisers (issue #18): word error rate of runs/t24/asr/<name>/<call id>.json against the Azure transcripts."""
    calls = sorted(dev_calls().items())
    ref = [words(json.loads((OUT / f"{i}.json").read_text(encoding="utf-8"))["text"]) for i, _ in calls]
    draw = np.random.default_rng(0).integers(0, len(calls), (2000, len(calls)))
    print("| Recogniser | WER, all dev [95% CI] | Bangladesh | Kolkata | Words heard / reference words |\n|---|---|---|---|---|")
    for name in names:
        hyp = [words(" ".join(x[1] for x in json.loads((OUT.parent / "asr" / name / f"{i}.json").read_text(encoding="utf-8"))["segments"]))
               for i, _ in calls]
        en = np.array([(edits(a, b), len(a), len(b)) for a, b in zip(ref, hyp)])
        b = en[draw].sum(1)
        lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
        reg = [en[[c["region"] == x for _, c in calls]].sum(0) for x in ("BD", "Kolkata")]
        t = en.sum(0)
        print(f"| {name} | {t[0] / t[1]:.3f} [{lo:.3f}, {hi:.3f}] | {reg[0][0] / reg[0][1]:.3f} | {reg[1][0] / reg[1][1]:.3f} | {t[2] / t[1]:.2f} |")


def wer():
    calls = dev_calls()
    table = {r["call_id"]: r for r in csv.DictReader(io.StringIO(git("work/local_asr.csv").decode("utf-8-sig")))
             if r["call_id"] in calls}
    ref = {i: json.loads((OUT / f"{i}.json").read_text(encoding="utf-8"))["text"] for i in calls}
    text = {"Azure reference": ref, "our recogniser": {i: table[i]["transcript_local"] for i in calls},
            "dataset transcript": {i: table[i]["transcript_dataset"] for i in calls}}
    use = [i for i in sorted(calls) if all(words(t[i]) for t in text.values())]
    print(f"{len(use)} of {len(calls)} dev calls have words in all three transcripts.\n")
    for title, split in (("Whole words", words), ("T2's splitting (pieces of words), only for comparison with T2", t2_words)):
        print(f"\n{title}\n")
        print("| Calls | Transcript | Reference | n | Reference words | WER (pooled) [95% CI] | WER per call, median [IQR] |")
        print("|---|---|---|---|---|---|---|")
        for name, region in (("all dev", None), ("Bangladesh", "BD"), ("Kolkata", "Kolkata")):
            ids = [i for i in use if region in (None, calls[i]["region"])]
            for hyp, rf in (("our recogniser", "Azure reference"), ("dataset transcript", "Azure reference"),
                            ("our recogniser", "dataset transcript")):
                en = np.array([(edits(split(text[rf][i]), split(text[hyp][i])), len(split(text[rf][i]))) for i in ids])
                draw = np.random.default_rng(0).integers(0, len(en), (2000, len(en)))
                b = en[draw].sum(1)
                lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
                q = np.percentile(en[:, 0] / en[:, 1], [25, 50, 75])
                print(f"| {name} | {hyp} | {rf} | {len(ids)} | {en[:, 1].sum()} | {en[:, 0].sum() / en[:, 1].sum():.3f} "
                      f"[{lo:.3f}, {hi:.3f}] | {q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}] |")


if __name__ == "__main__":
    if sys.argv[1] == "transcribe":
        transcribe(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif sys.argv[2:]:
        recognisers(sys.argv[2:])
    else:
        wer()
