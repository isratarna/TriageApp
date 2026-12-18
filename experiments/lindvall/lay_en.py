"""Lay-wording condition for the Lindvall robustness test (docs/PLAN_V2.md, T4; rule fixed 14 Dec 2026 before any result).

Source: Open-Access Consumer Health Vocabulary flat file (CHV_concepts_terms_flatfile_20110204.tsv, GPL v2, downloaded by
the PI to cache/lindvall/chv/). Term list per symptom:
  - the concepts (UMLS CUIs) in CUIS below; "trouble drinking fluids" and "other" have none and are left unchanged;
  - not disparaged, not in the incorrect-mappings file, combined CHV score >= 0.6 (the vocabulary's lay-friendliness score);
  - not containing the standard wording (STANDARD below), so the words really change;
  - every word an English dictionary word (CMUdict), which drops abbreviations such as "tatt";
  - word-order variants collapsed to the one with the highest frequency score ("head ache" kept, "ache head" dropped).
Substitution: in patient (P:) turns only, each match of the symptom's standard wording, for symptoms labelled in that
excerpt, is replaced by a term drawn at random from its list (seeded by the excerpt text, seed 0). Rule lists are frozen.

    python experiments/lindvall/lay_en.py  ->  cache/lindvall/noisy/lay-{status,detail}.csv, runs/lindvall/lay_terms.md
"""
import csv
import hashlib
import json
import random
import re
from pathlib import Path

import cmudict

CMU = cmudict.dict()
ROOT = Path(__file__).resolve().parents[2]
CHV = ROOT / "cache/lindvall/chv/CHV_Flatfiles_All_2022"
OUT = ROOT / "cache/lindvall/noisy"
SEED, MIN_SCORE = 0, 0.6
CUIS = {"anxiety": ["C0003467"], "concentration problems": ["C0233417", "C0947509"], "constipation": ["C0009806"],
        "cough": ["C0010200"], "diarrhea": ["C0011991"], "fatigue": ["C0015672"], "fever": ["C0015967"],
        "headache": ["C0018681"], "nausea": ["C0027497"], "numbness and tingling": ["C0028643", "C0030554"],
        "pain": ["C0030193"], "poor appetite": ["C0232462", "C0003123"], "rash": ["C0015230"],
        "shortness of breath": ["C0013404"], "vomiting": ["C0042963"]}
# the benchmark's wording of each symptom, as it appears in patient turns (whole words, case-insensitive)
STANDARD = {"anxiety": r"anxiety|anxious", "concentration problems": r"concentrat\w*", "constipation": r"constipat\w*",
            "cough": r"cough\w*", "diarrhea": r"diarrh\w*", "fatigue": r"fatigue\w*", "fever": r"fevers?",
            "headache": r"headaches?", "nausea": r"nausea\w*|nauseous", "numbness and tingling": r"numb\w*|tingl\w*",
            "pain": r"pains?", "poor appetite": r"(?:poor |no |lost my |loss of )?appetite", "rash": r"rash\w*",
            "shortness of breath": r"short(?:ness)? of breath", "vomiting": r"vomit\w*"}


def key(s):
    return s.strip().lower().replace(" ", "_").replace("-", "_")


def term_lists():
    wrong = {(r["CUI"], r["INCORRECT"].lower()) for r in csv.DictReader(
        open(CHV / "incorrect_mappings_flat_file_2006-Aug-15.tsv", encoding="latin-1"), delimiter="\t")}
    best = {}
    wanted = {c: s for s, cs in CUIS.items() for c in cs}
    for row in csv.reader(open(CHV / "CHV_concepts_terms_flatfile_20110204.tsv", encoding="latin-1"), delimiter="\t"):
        cui, term = row[0], row[1].lower().strip()
        if cui not in wanted or row[7] == "yes" or (cui, term) in wrong or float(row[11]) < MIN_SCORE:
            continue
        sym = wanted[cui]
        if (re.search(rf"\b(?:{STANDARD[sym]})", term) or not re.fullmatch(r"[a-z' ]+", term)
                or not all(w in CMU for w in term.split())):
            continue
        k = (sym, tuple(sorted(term.split())))
        if k not in best or float(row[8]) > best[k][1]:
            best[k] = (term, float(row[8]))
    out = {s: sorted({t for (sym, _), (t, _) in best.items() if sym == s}) for s in CUIS}
    return {s: ts for s, ts in out.items() if ts}


def lay(text, labels, terms, seed=SEED):
    rng = random.Random(f"{seed}:{hashlib.sha256(text.encode()).hexdigest()}")
    syms = [s for s in terms if key(s) in labels]
    lines = []
    for line in text.split("\n"):
        if line.startswith("P: "):
            for s in syms:
                line = re.sub(rf"\b(?:{STANDARD[s]})\b", lambda m, s=s: rng.choice(terms[s]), line, flags=re.I)
        lines.append(line)
    return "\n".join(lines)


def main():
    terms = term_lists()
    sub = json.loads((ROOT / "experiments/lindvall/noisy_subset.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    changed = {}
    for task in ("status", "detail"):
        rows = list(csv.DictReader(open(ROOT / f"cache/lindvall/{task}_data.csv", encoding="utf-8")))
        detail = {r["text"]: {key(x) for x in r["label"].split(";")} for r in
                  csv.DictReader(open(ROOT / "cache/lindvall/detail_data.csv", encoding="utf-8"))}
        with open(OUT / f"lay-{task}.csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["i", "text", "source", "label"])
            wr.writeheader()
            for i in sub[f"{task}_rows"]:
                r = rows[i]
                t = lay(r["text"], detail.get(r["text"], set()), terms)  # status negatives have no symptom labels
                changed[(task, i)] = t != r["text"]
                wr.writerow({"i": i, "text": t, "source": r["source"], "label": r["label"]})
    n = {t: sum(v for (tk, _), v in changed.items() if tk == t) for t in ("status", "detail")}
    md = ["# Lay-wording terms per symptom (experiments/lindvall/lay_en.py)", "",
          f"Consumer Health Vocabulary, combined score >= {MIN_SCORE}, not disparaged; patient turns only. Excerpts changed: "
          f"task 1 {n['status']} of {len(sub['status_rows'])}, task 2 {n['detail']} of {len(sub['detail_rows'])}.", "",
          "| Symptom | Lay terms drawn from |", "|---|---|"]
    md += [f"| {s} | {', '.join(ts)} |" for s, ts in terms.items()]
    (ROOT / "runs/lindvall/lay_terms.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    demo = lay("D: Any fever?\nP: Yes, a fever and a cough.", {"fever"}, {"fever": ["hot"], "cough": ["hack"]})
    assert demo == "D: Any fever?\nP: Yes, a hot and a cough.", demo  # only labelled symptoms, only patient turns
    main()
