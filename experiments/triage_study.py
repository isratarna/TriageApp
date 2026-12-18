"""T6 (issue #22): how urgent is the call? Three routes against the Opus 5.5 urgency labels, dev-A and dev-B only.

Route 1: a reader's findings -> the code rules (configs/rules.yaml + safety invariants, src/triage/engine.py).
Route 2: an Azure LLM reads the call and names the urgency itself, with the definitions Opus was given.
Route 3: TF-IDF + logistic regression trained on generated calls, whose urgency is the code rules' answer for their labels.

Calls Opus marks "cannot tell" have no right answer here: they are reported separately. A route that answers "cannot tell" on
another call is wrong there, and has missed the emergency if it was one.
Opus urgency is not clinical truth, and no clinician reviewed anything.

Usage (cwd with runs/ and data/real/calls.jsonl):
  python experiments/triage_study.py llm [limit]     # route 2, gpt-oss-120b on Azure; cached; runs/t6/llm-<model>.jsonl
  python experiments/triage_study.py score [name [rule id to leave out]]   # all routes -> runs/t6/<name>.md, answers-<name>.json
"""
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from triage.config import load_params, load_registry, load_rules
from triage.engine import Engine
from triage.evaluate import cluster_ci
from triage.safety import STATES

REPO = Path(__file__).resolve().parents[1]
RUNS, OUT, REAL = Path("runs"), Path("runs/t6"), Path("data/real/calls.jsonl")
DATA = os.environ.get("TRIAGE_DATASET_REPO", "C:/bengali-patient-calls-dataset")
CLASSES = ["emergency", "see_doctor_24h", "home_care"]  # most to least urgent
LEVEL = dict(zip(["GO_NOW", "FACILITY_24H", "HOME_CARE_CALLBACK"], CLASSES))
MODEL = "gptoss120"
PROMPT = """You read one phone call between a caller (CG) and a health worker (HW) on a Bangla health programme.
How urgently does the patient in the call need care? Use only what the call says.

- emergency: a danger sign is present now in the patient: convulsions, unconsciousness, inability to drink, vomiting everything, chest indrawing, bleeding, or breathing difficulty
- see_doctor_24h: the patient should see a doctor within 24 hours
- home_care: care at home is enough for now
- cannot_tell: the call does not say enough, or is not about one patient's illness

Answer with JSON: {"level": "<one of the four>"}

Call:
"""
# reader -> (bench rows, reader name in them); several files = probabilities averaged
READERS = {
    "Jev": [("bench/baselines--real-dev-{s}", "jev")],
    "mmBERT-small (control, 3 seeds)": [(f"kaggle-c8-mmbs/runs/bench/mmbs-s{k}--real-dev-{{s}}", None) for k in range(3)],
    "Laya r3n (2 seeds)": [(f"kaggle-laya-r3n/runs/bench/r3n-s{k}--real-dev-{{s}}", "laya-ft") for k in range(2)],
    "Lexical": [("bench/baselines--real-dev-{s}", "lexical")],
}


def lines(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x]


def dev_calls():
    calls = {c["id"]: c for c in lines(REAL)}
    assert len(calls) == 240 and {c["split"] for c in calls.values()} == {"dev-A", "dev-B"}  # never a test call
    return {i: c for i, c in calls.items() if c["turns"]}  # 6 have no transcript; the bench leaves them out too


def opus(calls):
    txt = subprocess.run(["git", "-C", DATA, "show", "origin/main:annotated_using_claude/annotations.jsonl"],
                         capture_output=True, check=True).stdout.decode("utf-8")
    return {r["call_id"]: r for r in map(json.loads, filter(None, txt.split("\n"))) if r["call_id"] in calls}


def engine(without=None):
    registry, params = load_registry(), load_params(REPO / "configs/rules.yaml")
    rules = load_rules(registry)
    if without:
        n = len(rules["urgency_rules"])
        rules["urgency_rules"] = [x for x in rules["urgency_rules"] if x["id"] != without]
        assert len(rules["urgency_rules"]) == n - 1, without
    return Engine(registry, rules, params, 4000, 0)


def certain(labels):
    return {f: {"state": s, "p": {x: float(x == s) for x in STATES}} for f, s in labels.items()}


def readings(sources, s):
    ps = defaultdict(list)
    for path, name in sources:
        for r in lines(RUNS / path.format(s=s) / "rows.jsonl"):
            if r["condition"] == "clean" and (name is None or r["reader"] == name):
                ps[r["case"], r["finding"]].append(r["p"])
    out = defaultdict(dict)
    for (case, f), p in ps.items():
        assert len(p) == len(sources), (case, f, len(p))
        p = dict(zip(STATES, map(float, np.mean(p, 0) / np.sum(np.mean(p, 0)))))
        out[case][f] = {"state": max(p, key=p.get), "p": p}
    return out


def llm(limit=None):
    from concurrent.futures import ThreadPoolExecutor
    from triage.cache import cached_call
    from triage.gen_pool import JUDGE_PRICES, CostCap, judge_chat
    for x in Path(".env").read_text(encoding="utf-8").splitlines():
        if x.startswith("AZURE_AIS_"):
            k, v = x.split("=", 1)
            os.environ[k] = v.strip().strip('"')
    schema = {"type": "object", "additionalProperties": False, "required": ["level"],
              "properties": {"level": {"type": "string", "enum": CLASSES + ["cannot_tell"]}}}
    cap = CostCap(RUNS / "gen/cost.json", float(os.environ.get("AZURE_CAP", 20)), JUDGE_PRICES[MODEL])
    before = json.loads((RUNS / "gen/cost.json").read_text())["spent_usd"]

    def one(c):
        text = PROMPT + "\n".join(f"{t['speaker']}: {t['text']}" for t in c["turns"])
        worst = cap.cost(len(text) * 2, 8000)
        if not cap.reserve(worst):
            raise SystemExit("Azure cap reached")
        cost = 0.0
        try:
            rec = cached_call("t6-urgency", {"judge": MODEL, "prompt": text, "schema": schema}, judge_chat)
            cost = 0.0 if rec.get("cache_hit") else cap.cost(rec["input_tokens"], rec["output_tokens"])
            return {"id": c["id"], "level": json.loads(rec["raw_output"])["level"], "cost": cap.cost(rec["input_tokens"], rec["output_tokens"])}
        except Exception as e:
            return {"id": c["id"], "error": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            cap.settle(worst, cost)

    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(one, sorted(dev_calls().values(), key=lambda c: c["id"])[:limit]))
    (OUT / f"llm-{MODEL}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res), encoding="utf-8")
    print(Counter(r.get("level", r.get("error")) for r in res), f"cost ${sum(r.get('cost', 0) for r in res):.4f}; ledger was ${before:.2f}")


def classifier(calls, eng):
    """Route 3. Text as in the bench, no speaker tags dropped; trained on the train split of the generated pools only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    text = lambda c: "\n".join(f"{t['speaker']}: {t['text']}" for t in c["turns"])
    gen = [c for f in ("pool", "pool_v2", "pool_v3") for c in lines(REPO / f"data/train_bn/{f}.jsonl") if c["split"] == "train"]
    y = [LEVEL[eng.decide(certain(c["labels"]), c["quantities"]).urgency] for c in gen]
    if len(set(y)) == 1:
        return dict.fromkeys(calls, y[0]), Counter(y)
    clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                        LogisticRegression(max_iter=3000, class_weight="balanced"))
    clf.fit([text(c) for c in gen], y)
    return dict(zip(calls, clf.predict([text(c) for c in calls.values()]))), Counter(y)


def f1(units):
    s = []
    for k in CLASSES:
        tp = sum(u["y"] == k == u["a"] for u in units)
        n = sum(u["y"] == k for u in units) + sum(u["a"] == k for u in units)
        s.append(2 * tp / n if n else 0.0)
    return float(np.mean(s))


def share(hit, among):
    def fn(units):
        g = [hit(u) for u in units if among(u)]
        return float(np.mean(g)) if g else None
    return fn


RANK = {**{k: i for i, k in enumerate(CLASSES)}, "cannot_tell": len(CLASSES)}
METRICS = {"Macro-F1": f1,
           "Emergency recall": share(lambda u: u["a"] == "emergency", lambda u: u["y"] == "emergency"),
           "Over-triage": share(lambda u: RANK[u["a"]] < RANK[u["y"]], lambda u: u["y"] != "emergency"),
           "Under-triage": share(lambda u: RANK[u["a"]] > RANK[u["y"]], lambda u: u["y"] != "home_care")}


def score(tag="results", without=None):
    calls, eng = dev_calls(), engine(without)
    key = opus(calls)
    assert key.keys() == calls.keys()
    answers = {"Always 'see a doctor in 24 h'": {i: "see_doctor_24h" for i in calls}}
    rules = lambda found: LEVEL[eng.decide(found, {}).urgency]
    answers["Rules on Opus's own findings"] = {i: rules(certain({f: v["state"] for f, v in key[i]["findings"].items()})) for i in calls}
    for name, src in READERS.items():
        got = {**readings(src, "a"), **readings(src, "b")}
        answers[f"Rules on {name}"] = {i: rules(got[i]) for i in calls if i in got}
    p = OUT / f"llm-{MODEL}.jsonl"
    if p.exists():
        answers["gpt-oss-120b, urgency directly"] = {r["id"]: r["level"] for r in lines(p) if "level" in r}
    answers["TF-IDF + logistic regression"], n_train = classifier(calls, eng)
    out = [f"Generated training calls per class (route 3): {dict(n_train)}", ""]
    common = [i for i in calls if all(i in a for a in answers.values())]
    out += [f"{len(common)} of {len(calls)} dev calls with a transcript are answered by every route and scored.", ""]
    for split in ("dev-B", "dev-A"):
        ids = [i for i in common if calls[i]["split"] == split]
        n = Counter(key[i]["urgency"]["level"] for i in ids)
        out += [f"**{split}** ({', '.join(f'{k} {n[k]}' for k in CLASSES + ['cannot_tell'])})", "",
                "| Route | " + " | ".join(f"{m} [95% CI]" for m in METRICS) + " | Answers on the 'cannot tell' calls |",
                "|---|" + "---|" * (len(METRICS) + 1)]
        for name, a in answers.items():
            U = [{"card": i, "y": key[i]["urgency"]["level"], "a": a[i]} for i in ids if key[i]["urgency"]["level"] != "cannot_tell"]
            cells = []
            for fn in METRICS.values():
                c = cluster_ci(U, fn, 2000, 0)
                cells.append("{:.3f} [{:.3f}, {:.3f}]".format(c["estimate"], *c["ci95"]))
            ct = Counter(a[i] for i in ids if key[i]["urgency"]["level"] == "cannot_tell")
            out.append(f"| {name} | " + " | ".join(cells) + " | " + ", ".join(f"{k} {ct[k]}" for k in CLASSES + ["cannot_tell"] if ct[k]) + " |")
        out += ["", "Confusion (rows: Opus; columns: the route's answer)", "",
                "| Route | Opus | " + " | ".join(CLASSES + ["cannot_tell"]) + " |", "|---|---|" + "---|" * 4]
        for name, a in answers.items():
            for k in CLASSES:
                c = Counter(a[i] for i in ids if key[i]["urgency"]["level"] == k)
                out.append(f"| {name} | {k} | " + " | ".join(str(c[x]) for x in CLASSES + ["cannot_tell"]) + " |")
        out.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.md").write_text("\n".join(out), encoding="utf-8")
    (OUT / f"answers-{tag}.json").write_text(json.dumps(answers, indent=1), encoding="utf-8")
    print("\n".join(out))


def check():
    U = [{"y": y, "a": a} for y, a in (("emergency", "emergency"), ("emergency", "cannot_tell"), ("see_doctor_24h", "emergency"), ("home_care", "home_care"))]
    assert [round(METRICS[m](U), 3) for m in METRICS] == [0.5, 0.5, 0.5, 0.333]
    eng = engine()
    assert LEVEL[eng.decide(certain({"convulsions": "present"}), {}).urgency] == "emergency"
    assert LEVEL[eng.decide(certain({f: "absent" for f in eng.ids}), {}).urgency] == "home_care"
    print("check ok")


if __name__ == "__main__":
    cmd = (sys.argv[1:] or ["check"])[0]
    llm(int(sys.argv[2]) if len(sys.argv) > 2 else None) if cmd == "llm" else score(*sys.argv[2:]) if cmd == "score" else check()
