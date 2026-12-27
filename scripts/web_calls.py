"""Small copies of the cleaned real calls for the online app (Dockerfile copies them in; README, "Put it online").

Reads data/real/calls (written by cut_identity.py: names and places already cut out) and writes data/calls_web with the
same file names, as 24 kbit/s mono MP3 without tags. A call that is no longer in data/real/calls is removed there too.

    python scripts/web_calls.py             # needs ffmpeg on PATH
"""
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "data" / "real" / "calls", ROOT / "data" / "calls_web"


def shrink(name):
    src, out = SRC / name, OUT / name
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:a:0", "-map_metadata", "-1", "-ac", "1",
                    "-ar", "16000", "-b:a", "24k", "-threads", "1", "-f", "mp3", str(tmp)], check=True)
    tmp.replace(out)


def main():
    labels = (SRC / "demo_labels.jsonl").read_text(encoding="utf-8")
    names = {json.loads(line)["audio_file"] for line in labels.splitlines() if line.strip()}
    names = {n for n in names if (SRC / n).is_file()}
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(shrink, sorted(names)))
    for f in OUT.rglob("*.mp3"):
        if f.relative_to(OUT).as_posix() not in names:
            f.unlink()
    shutil.copyfile(SRC / "demo_labels.jsonl", OUT / "demo_labels.jsonl")
    print(f"{len(names)} calls, {sum(f.stat().st_size for f in OUT.rglob('*.mp3')) / 1e6:.0f} MB in {OUT}")


if __name__ == "__main__":
    main()
