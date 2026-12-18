"""T24 part 1 (issue #17): why the offline recogniser's text costs the readers accuracy, on dev-A and dev-B only.

Every present finding that is read correctly on the clean transcript but missed on the recogniser's text gets one category:
  lost     a cue word of the finding is in the clean transcript but not in the recogniser text -> the recogniser lost it
  model    a cue word is in the recogniser text, but the reader still missed the finding       -> a model problem
  unclear  no listed cue word in either text (a paraphrase, or a word missing from our list)
Cue words: configs/bangla.yaml `cues` (findings.yaml's synonyms are still TODO, lexicon.yaml has no symptom words),
matched by the lexical layer's own matcher on the raw text, in any speaker's turn. "asked only" = the cue words are only
in the health worker's turns of the clean transcript, so the finding rests on who asked and who answered, which the
recogniser text (no speakers, every segment tagged CG) cannot show. Prints counts and ids only, never call text.

Usage: TRIAGE_DATASET_REPO=<repo> python experiments/asr_errors.py <bench runs root> [<root> ...] [--ids out.json]
       Each root holds <model>-s<k>--real-dev-{a,b}/rows.jsonl with conditions clean and local-asr; the seeds of a reader
       are averaged. Laya r3n: kaggle_jobs/issue17_asr_errors.json; mmBERT-small: kaggle_jobs/issue17_mmbs.json.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rescore_opus import STATES, opus  # same folder
from select_model import f1
from triage import evaluate as ev
from triage.bangla import _matches_in_clause, clauses, resources
from triage.bench import ROOT_DATA, _local_asr

CATS = ("lost", "model", "unclear")


def cue_in(texts, finding, r):
    return any(_matches_in_clause(c, r, [finding]) for t in texts for c in clauses(t, r))


def category(clean, asr, finding, r):
    if cue_in(asr, finding, r):
        return "model"
    return "lost" if cue_in(clean, finding, r) else "unclear"


def self_check(r):
    assert category(["অনেক জ্বর"], ["অনেক ঝড়"], "fever", r) == "lost"
    assert category(["অনেক জ্বর"], ["জ্বর আছে"], "fever", r) == "model"
    assert category(["শরীর খারাপ"], ["শরীর খারাপ"], "fever", r) == "unclear"


def load(roots, split, key):
    """{reader: {condition: {(case, finding): row}}}, probabilities averaged over the seeds, gold y from `key`."""
    ps, row = defaultdict(list), {}
    dirs = [d for root in roots for d in sorted(Path(root).glob(f"*--real-dev-{split}"))]
    assert dirs, f"no *--real-dev-{split} folder under {roots}"
    for d in dirs:
        for line in open(d / "rows.jsonl", encoding="utf-8"):
            x = json.loads(line)
            k = (x["reader"], x["condition"], x["case"], x["finding"])
            if key is not None:
                if k[2:] not in key:
                    continue
                x["y"] = STATES.index(key[k[2:]])
            ps[k].append(x["p"])
            row[k] = x
    out = defaultdict(lambda: defaultdict(dict))
    for k, p in ps.items():
        out[k[0]][k[1]][k[2:]] = {**row[k], "p": list(np.mean(p, 0))}
    return out


def pred(x):
    return int(np.argmax(x["p"]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("roots", nargs="+")
    a.add_argument("--ids", help="write the classified cells (call id, finding, category; no text) to this file")
    a.add_argument("--B", type=int, default=2000)
    a.add_argument("--per-finding", default="bert", help="the reader of the per-finding table")
    a = a.parse_args()
    r = resources()
    self_check(r)
    lines = (ROOT_DATA / "real" / "calls.jsonl").read_text(encoding="utf-8").split("\n")
    calls = {c["id"]: c for c in map(json.loads, filter(None, lines)) if c.get("turns")}  # no turns: not benched
    assert {c["split"] for c in calls.values()} <= {"dev-A", "dev-B"}, "dev calls only"
    opus_key = {k: v for k, v in opus().items() if k[0] in calls}  # dev calls only
    clean = {i: [t["text"] for t in c["turns"]] for i, c in calls.items()}
    cg = {i: [t["text"] for t in c["turns"] if t["speaker"] == "CG"] for i, c in calls.items()}
    asr = {i: [s[1] for s in _local_asr(i)] for i in calls}
    saved = []
    for kname, key in (("vote", None), ("Opus", opus_key)):
        data = {s: load(a.roots, s, key) for s in "ab"}
        print(f"\n### {kname} key\n\n| Set | Reader | Clean F1 | Recogniser F1 | Difference [95% CI] | Missed-present, clean | Missed-present, recogniser |")
        print("|---|---|---|---|---|---|---|")
        for s in "ab":
            for reader, c in sorted(data[s].items()):
                ks = sorted(c["clean"].keys() & c["local-asr"].keys())
                u = [{"card": k[0], "a": c["local-asr"][k], "b": c["clean"][k]} for k in ks]
                d = ev.cluster_ci(u, lambda us: f1([x["a"] for x in us]) - f1([x["b"] for x in us]), a.B, 0)
                P = [k for k in ks if c["clean"][k]["y"] == 0]
                miss = [sum(pred(c[q][k]) != 0 for k in P) for q in ("clean", "local-asr")]
                print(f"| dev-{s.upper()} | {reader} | {f1([x['b'] for x in u]):.3f} | {f1([x['a'] for x in u]):.3f} | {d['estimate']:+.3f} "
                      f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | {miss[0]}/{len(P)} | {miss[1]}/{len(P)} |")
        print("\n| Set | Reader | Newly missed | lost | model | unclear | asked only | Calls affected | Newly found |\n|---|---|---|---|---|---|---|---|---|")
        per = Counter()
        for s in "ab":
            for reader, c in sorted(data[s].items()):
                n, only, hit, gained = Counter(), 0, set(), 0
                for k, x in sorted(c["clean"].items()):
                    if x["y"] != 0:
                        continue
                    before, after = pred(x) == 0, pred(c["local-asr"][k]) == 0
                    gained += after and not before
                    if not before or after:
                        continue
                    call, fid = k
                    cat = category(clean[call], asr[call], fid, r)
                    ask = cue_in(clean[call], fid, r) and not cue_in(cg[call], fid, r)
                    n[cat] += 1
                    only += ask
                    hit.add(call)
                    if reader == a.per_finding:
                        per[(fid, cat)] += 1
                    saved.append({"key": kname, "set": f"dev-{s.upper()}", "reader": reader, "call": call, "finding": fid,
                                  "category": cat, "asked_only": ask, "recogniser_answer": STATES[pred(c["local-asr"][k])]})
                print(f"| dev-{s.upper()} | {reader} | {sum(n.values())} | " + " | ".join(str(n[q]) for q in CATS)
                      + f" | {only} | {len(hit)} | {gained} |")
        print(f"\n{a.per_finding}, dev-A + dev-B, newly missed cells per finding\n\n| Finding | lost | model | unclear | total |\n|---|---|---|---|---|")
        tot = Counter()
        for (f, _), v in per.items():
            tot[f] += v
        for f, v in sorted(tot.items(), key=lambda t: (-t[1], t[0])):
            print(f"| {f} | " + " | ".join(str(per[(f, q)]) for q in CATS) + f" | {v} |")
    if a.ids:
        Path(a.ids).parent.mkdir(parents=True, exist_ok=True)
        Path(a.ids).write_text(json.dumps(saved, indent=0), encoding="utf-8")


if __name__ == "__main__":
    main()
