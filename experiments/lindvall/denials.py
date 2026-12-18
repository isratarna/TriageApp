"""How often a gold-positive symptom in the Lindvall benchmark is a denial: the patient says they do not have it.
Rough heuristic, first mention only: the doctor asks and the patient's next turn starts with no / nope / nah / not,
or the patient's own turn has a negation shortly before the word. Writes runs/lindvall/denials.md.
    python experiments/lindvall/denials.py
"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATTERNS = {"constipation": r"constipat", "diarrhea": r"diarrh", "nausea": r"nause", "vomiting": r"vomit|throw(n|ing)? up"}


def denied(text, pat):
    turns = [t.strip() for t in text.split("\n") if t.strip()]
    for i, t in enumerate(turns):
        if re.search(pat, t, re.I):
            nxt = turns[i + 1] if i + 1 < len(turns) else ""
            return bool((t.startswith("D:") and re.match(r"P:\s*(no|nope|nah|not)\b", nxt, re.I)) or
                        (t.startswith("P:") and re.search(r"\b(no|not|haven't|don't)\b[^.]{0,30}(" + pat + ")", t, re.I)))
    return False


def main():
    rows = list(csv.DictReader(open(ROOT / "cache/lindvall/detail_data.csv", encoding="utf-8")))
    lines = ["# Gold-positive Lindvall excerpts whose first mention of the symptom is a denial", "",
             "Heuristic (experiments/lindvall/denials.py), not a manual count.", "",
             "| Symptom | Gold-positive excerpts | Denied at first mention | Share |", "|---|---|---|---|"]
    for sym, pat in PATTERNS.items():
        pos = [r for r in rows if sym in r["label"].lower()]
        n = sum(denied(r["text"], pat) for r in pos)
        lines.append(f"| {sym} | {len(pos)} | {n} | {100 * n / len(pos):.0f}% |")
    out = ROOT / "runs/lindvall/denials.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    assert denied("D: Any constipation?\nP: No, none.", PATTERNS["constipation"])
    assert not denied("D: Any constipation?\nP: Yes, for a week.", PATTERNS["constipation"])
    main()
