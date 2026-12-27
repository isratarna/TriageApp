"""Cut callers' names and places out of the real calls: out of the audio and out of the transcript.

Reads the dataset repo's calls/ folder (DEMO_CALLS_DIR; never changed) and data/call_cuts.json, and writes the cleaned
calls to data/real/calls (git-ignored), the only folder the app plays calls from. call_cuts.json holds no names, only
where they are: {call id: {"n": words in the transcript, "words": [word numbers to drop], "cuts": [[start s, end s]]}}.
A call that is not in it, or whose transcript changed since, has not been checked and is left out.

    python scripts/cut_identity.py             # needs ffmpeg on PATH
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CUTS, OUT = ROOT / "data" / "call_cuts.json", ROOT / "data" / "real" / "calls"


def keeps(cuts, dur):
    """The [start, end] stretches of a `dur`-second clip that lie outside `cuts` (sorted, not overlapping)."""
    edges = [0.0] + [t for c in cuts for t in c] + [dur]
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a > 0.02]


def clean(row, mark):
    """The call's row without the marked words, its times moved to fit the shorter audio. None if not checked."""
    if not mark or sum(len(x["text"].split()) for x in row["lines"]) != mark["n"]:
        return None
    drop, k, lines = set(mark["words"]), 0, []
    new = lambda t: round(t - sum(max(0, min(t, b) - a) for a, b in mark["cuts"]), 2)  # noqa: E731
    for x in row["lines"]:
        words = x["text"].split()
        text = " ".join(w for i, w in enumerate(words, k) if i not in drop)
        k += len(words)
        if text:
            lines.append({**x, "start": new(x["start"]), "end": new(x["end"]), "text": text})
    return {**row, "lines": lines, "turns": len(lines), "duration_sec": new(row["duration_sec"])}


def cut_audio(src, dst, cuts):
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                               capture_output=True, text=True, check=True).stdout)
    ks = keeps(cuts, dur)
    graph = ";".join(f"[0:a]atrim={a}:{b},asetpts=PTS-STARTPTS[k{i}]" for i, (a, b) in enumerate(ks))
    graph += ";" + "".join(f"[k{i}]" for i in range(len(ks))) + f"concat=n={len(ks)}:v=0:a=1[out]"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-filter_complex", graph, "-map", "[out]",
                    "-map_metadata", "-1", "-c:a", "libmp3lame", "-q:a", "2", "-f", "mp3", str(tmp)], check=True)
    os.replace(tmp, dst)


def main():
    from triage.__main__ import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", default=os.environ.get("DEMO_CALLS_DIR"), help="the dataset repo's calls/ folder")
    a = ap.parse_args()
    if not a.calls:
        sys.exit("set DEMO_CALLS_DIR in .env or pass --calls")
    src, marks = Path(a.calls), json.loads(CUTS.read_text(encoding="utf-8"))
    rows = {}
    for line in (src / "demo_labels.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r  # a rerun of the labeller may append a newer row for the same call
    rows = [r for r in rows.values() if (src / r["audio_file"]).is_file()]
    done = [r for r in (clean(r, marks.get(r["id"])) for r in rows) if r]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda r: cut_audio(src / r["audio_file"], OUT / r["audio_file"], marks[r["id"]]["cuts"]), done))
    tmp = OUT / "demo_labels.tmp"  # the list goes last: the app never offers a call whose audio is not cut yet
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
    os.replace(tmp, OUT / "demo_labels.jsonl")
    print(f"{len(done)} calls written to {OUT}; {len(rows) - len(done)} left out (not checked)")


if __name__ == "__main__":
    main()
