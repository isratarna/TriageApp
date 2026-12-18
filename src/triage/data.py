"""Data tooling (spec DATA): case cards, splits and the test lock, synthetic dialogues, the
simulated caregiver, human labeling (export, Cohen's kappa, adjudication, gold), and the
de-identification gate for real data (protocol rule 8).
"""
import csv
import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import jsonschema

from .cache import ROOT, sha256_json
from .llm import complete_json

DATA = ROOT / "data"
CARDS, DIALOGUES, GOLD, SPLITS = DATA / "cards", DATA / "dialogues", DATA / "gold", DATA / "splits"
SPLITS_FILE, LOCK_FILE = SPLITS / "splits.json", SPLITS / "test_lock.json"
TRUTH_WORD = {"present": "yes", "absent": "no"}


def schema(name):
    return json.loads((DATA / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- case cards

def validate_card(card, registry):
    """Errors in one case card (empty list = valid)."""
    errors = [f"schema: {e.message}" for e in jsonschema.Draft202012Validator(schema("case_card")).iter_errors(card)]
    for fid, v in card.get("true_findings", {}).items():
        f = registry.get(fid)
        if f is None:
            errors.append(f"unknown finding {fid!r}")
        elif fid == "age":
            errors.append("age goes in age_months, not true_findings")
        elif f["answer_type"] == "choice3" and v not in ("present", "absent"):
            errors.append(f"{fid}: must be present or absent")
        elif f["answer_type"] == "quantity" and type(v) not in (int, float):
            errors.append(f"{fid}: must be a number in {f['unit']}")
    if "measles_without_rash" in card.get("difficulty_tags", []) and card.get("true_findings", {}).get("rash") != "absent":
        errors.append("tag measles_without_rash needs true_findings.rash = absent")
    return errors


def card_template(registry):
    """A blank card for clinicians: every TODO must be replaced before it validates."""
    findings = {fid: "TODO: present | absent" if f["answer_type"] == "choice3" else f"TODO: number in {f['unit']}"
                for fid, f in registry.items() if fid != "age"}
    return {"id": "TODO", "age_months": "TODO", "sex": "TODO: female | male | unspecified",
            "day_of_illness": "TODO", "true_findings": findings, "true_isolate": "TODO: true | false",
            "true_urgency": "TODO: GO_NOW | FACILITY_24H | HOME_CARE_CALLBACK",
            "diagnosis_category": "TODO", "difficulty_tags": [], "author": "TODO",
            "review_status": "PENDING_CLINICIAN_REVIEW"}


def load_cards(approved_only=False):
    cards = {c["id"]: c for c in map(read_json, sorted(CARDS.glob("*.json")))}
    return {k: c for k, c in cards.items() if c["review_status"] == "APPROVED" or not approved_only}


# ---------------------------------------------------------------- splits and the test lock

def make_splits(cards, fractions, seed):
    """{card_id: split}, by case card (never by dialogue), stratified by diagnosis category."""
    by_cat = defaultdict(list)
    for cid in sorted(cards):
        by_cat[cards[cid]["diagnosis_category"]].append(cid)
    rng, out = random.Random(seed), {}
    for cat in sorted(by_cat):
        ids = by_cat[cat]
        rng.shuffle(ids)
        edges, acc = [], 0.0
        for name, frac in fractions.items():
            acc += frac
            edges.append((name, round(acc * len(ids))))
        start = 0
        for name, end in edges:
            out.update({cid: name for cid in ids[start:end]})
            start = end
    return out


def save_splits(assignment, fractions, seed):
    if LOCK_FILE.exists():
        raise RuntimeError("the test set is locked; splits can no longer change")
    write_json(SPLITS_FILE, {"seed": seed, "fractions": fractions, "assignment": assignment,
                             "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def split_of():
    """{card id (or dialogue id, for real calls without a card): split}."""
    return read_json(SPLITS_FILE)["assignment"]


def unit_key(dialogue):
    return dialogue["card_id"] or dialogue["id"]


def _test_files():
    test = {c for c, s in split_of().items() if s == "test"}
    files = [CARDS / f"{c}.json" for c in sorted(test) if (CARDS / f"{c}.json").exists()]
    files += [p for p in sorted(DIALOGUES.glob("*.json")) if unit_key(read_json(p)) in test]
    return {str(p.relative_to(ROOT).as_posix()): file_sha256(p) for p in files}


def lock_test():
    """Record hashes of the split file and every test card and dialogue (protocol rule 6)."""
    if LOCK_FILE.exists():
        raise RuntimeError(f"already locked: {LOCK_FILE}")
    files = _test_files()
    lock = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "splits_sha256": file_sha256(SPLITS_FILE), "files": files, "lock_sha256": sha256_json(files)}
    write_json(LOCK_FILE, lock)
    return lock


def require_lock():
    """Tuning and final runs call this: the test set must be locked and unchanged."""
    if not LOCK_FILE.exists():
        raise RuntimeError("lock the test set first (python -m triage lock-test): no tuning before the lock")
    lock = read_json(LOCK_FILE)
    if file_sha256(SPLITS_FILE) != lock["splits_sha256"] or _test_files() != lock["files"]:
        raise RuntimeError("test set changed since it was locked")
    return lock


def assert_not_test(split_names):
    """Tuning may only use train/calibration data."""
    if "test" in split_names:
        raise RuntimeError("tuning on the test split is not allowed")
    require_lock()


# ---------------------------------------------------------------- dialogues

def validate_dialogue(d):
    return [e.message for e in jsonschema.Draft202012Validator(schema("dialogue")).iter_errors(d)]


def assert_shareable(dialogue):
    """Protocol rule 8: real data goes to a remote API only after documented de-identification."""
    if dialogue["source"] != "synthetic" and dialogue.get("deidentified") is not True:
        raise PermissionError(f"dialogue {dialogue['id']} is real data and not marked de-identified")


def facts(card, registry):
    """Case facts for the generator and caregiver, without diagnosis or triage labels."""
    lines = [f"- Age: {card['age_months']} months", f"- Sex: {card['sex']}",
             f"- Day of illness: {card['day_of_illness']}"]
    for fid, v in card["true_findings"].items():
        f = registry[fid]
        lines.append(f"- {f['en']}: {TRUTH_WORD[v]}" if f["answer_type"] == "choice3" else f"- {f['en']}: {v:g} {f['unit']}")
    return "\n".join(lines)


def realism_plan(card, registry, prompts, seed):
    rng, r = random.Random(seed), prompts["realism"]
    stated = sorted(card["true_findings"])
    present = [f for f in stated if card["true_findings"][f] == "present"]
    plan = [r["always"]]
    for tag in card["difficulty_tags"]:
        pool = present if tag in ("late_disclosure", "contradiction") else stated
        if tag in ("late_disclosure", "contradiction", "missing_info") and pool:
            plan.append(r[tag].format(en=registry[rng.choice(pool)]["en"]))
        elif tag == "dialect":
            plan.append(r[tag].format(dialect=rng.choice(prompts["dialects"])))
        elif tag == "vague_wording":
            plan.append(r[tag])
    return plan


TURNS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["turns"], "properties": {
    "turns": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                         "required": ["speaker", "text"],
                                         "properties": {"speaker": {"type": "string", "enum": ["HW", "CG"]},
                                                        "text": {"type": "string"}}}}}}


def generate_dialogue(card, registry, prompts, variant, seed, llm, offline=False):
    """Synthetic dialogue (spec DATA 2). `llm` = {provider, model, effort?}: a model family that
    is not evaluated. Saves generator model, returned version, full prompt and seed."""
    plan = realism_plan(card, registry, prompts, seed)
    g = prompts["generator"]
    system = g["system"].format(variant_desc=prompts["variants"][variant])
    user = g["user"].format(facts=facts(card, registry), realism="\n".join(f"- {p}" for p in plan))
    out, rec = complete_json(llm["provider"], llm["model"], system, user, TURNS_SCHEMA,
                             effort=llm.get("effort"), tag=f"seed={seed}", offline=offline)
    d = {"id": f"{card['id']}__{variant}__s{seed}", "card_id": card["id"], "variant": variant,
         "source": "synthetic", "noise": "none", "turns": out["turns"],
         "generator": {"provider": llm["provider"], "model": llm["model"], "model_version": rec["model_version"],
                       "seed": seed, "realism": plan, "system": system, "user": user,
                       "card_sha256": sha256_json(card),
                       "prompt_sha256": sha256_json([system, user]), "call_input_hash": rec["input_hash"]}}
    errors = validate_dialogue(d)
    if errors:
        raise ValueError(f"generated dialogue invalid: {errors}")
    return d


class SimulatedCaregiver:
    """Interactive mode (spec DATA 3): answers only what is asked, from the card, in the variant."""
    ASK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["question", "answer"],
                  "properties": {"question": {"type": "string"}, "answer": {"type": "string"}}}

    def __init__(self, card, registry, prompts, variant, llm, offline=False):
        self.registry, self.p, self.llm, self.offline = registry, prompts["caregiver"], llm, offline
        self.system = self.p["system"].format(variant_desc=prompts["variants"][variant], facts=facts(card, registry))
        self.turns = []

    def _call(self, instruction, schema):
        so_far = "\n".join(f"{t['speaker']}: {t['text']}" for t in self.turns) or "(call not started)"
        return complete_json(self.llm["provider"], self.llm["model"], self.system,
                             f"Call so far:\n{so_far}\n\n{instruction}", schema,
                             effort=self.llm.get("effort"), offline=self.offline)

    def opening(self):
        out, rec = self._call(self.p["opening"], TURNS_SCHEMA)
        self.turns += out["turns"]
        return out["turns"], rec

    def ask(self, fid):
        out, rec = self._call(self.p["ask"].format(en=self.registry[fid]["en"]), self.ASK_SCHEMA)
        new = [{"speaker": "HW", "text": out["question"]}, {"speaker": "CG", "text": out["answer"]}]
        self.turns += new
        return new, rec


# ---------------------------------------------------------------- human labeling

def _columns(registry):
    return [fid if f["answer_type"] == "choice3" else f"{fid} [{f['unit']}]" for fid, f in registry.items()]


def export_labels(dialogues, registry, out_dir, annotators=("A", "B")):
    """One blank sheet per annotator. They label caregiver rows independently: P = present,
    A = absent, blank = not said in this utterance; quantity columns take the number stated."""
    cols = ["dialogue_id", "turn", "speaker", "text"] + _columns(registry)
    rows = [{"dialogue_id": d["id"], "turn": i, "speaker": t["speaker"], "text": t["text"]}
            for d in dialogues for i, t in enumerate(d["turns"])]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for a in annotators:
        with open(out_dir / f"labels_{a}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(rows)
    return [out_dir / f"labels_{a}.csv" for a in annotators]


def _read_sheet(path, registry):
    labels = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["speaker"] != "CG":
                continue
            key = (row["dialogue_id"], int(row["turn"]))
            labels[key] = {}
            for fid, col in zip(registry, _columns(registry)):
                v = (row.get(col) or "").strip().upper()
                if registry[fid]["answer_type"] == "choice3":
                    if v not in ("", "P", "A"):
                        raise ValueError(f"{path}: {key} {fid}: {v!r} is not P, A or blank")
                    labels[key][fid] = {"P": "present", "A": "absent", "": None}[v]
                else:
                    labels[key][fid] = float(v) if v else None
    return labels


def cohen_kappa(x, y):
    """Cohen's kappa for two raters' paired labels; None when chance agreement is 1 (undefined)."""
    n = len(x)
    cats = set(x) | set(y)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def compare_labels(path_a, path_b, registry, out_dir):
    """Per-finding kappa over caregiver utterances, and a disagreement sheet for adjudication."""
    a, b = _read_sheet(path_a, registry), _read_sheet(path_b, registry)
    if a.keys() != b.keys():
        raise ValueError("the two sheets cover different utterances")
    keys = sorted(a)
    kappa = {fid: cohen_kappa([a[k][fid] for k in keys], [b[k][fid] for k in keys]) for fid in registry}
    disagreements = [{"dialogue_id": k[0], "turn": k[1], "finding": fid, "A": a[k][fid], "B": b[k][fid],
                      "adjudicated": ""} for k in keys for fid in registry if a[k][fid] != b[k][fid]]
    out_dir = Path(out_dir)
    write_json(out_dir / "kappa.json", {"n_utterances": len(keys), "kappa": kappa})
    with open(out_dir / "disagreements.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["dialogue_id", "turn", "finding", "A", "B", "adjudicated"])
        w.writeheader()
        w.writerows(disagreements)
    return kappa, a, b


def build_gold(a, b, adjudicated_csv, registry, annotators=("A", "B")):
    """Gold per-utterance labels: agreed labels, plus the adjudicator's decision on every
    disagreement ("P", "A", a number, or "none"). Refuses if any disagreement is unresolved."""
    decided = {}
    with open(adjudicated_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            v = row["adjudicated"].strip()
            if not v:
                raise ValueError(f"unresolved: {row['dialogue_id']} turn {row['turn']} {row['finding']}")
            fid = row["finding"]
            value = None if v.lower() == "none" else (
                {"P": "present", "A": "absent"}[v.upper()] if registry[fid]["answer_type"] == "choice3" else float(v))
            decided[(row["dialogue_id"], int(row["turn"]), fid)] = value
    gold = defaultdict(dict)
    for (did, turn), labels in a.items():
        for fid, va in labels.items():
            v = va if va == b[(did, turn)][fid] else decided[(did, turn, fid)]
            if v is not None:
                gold[did].setdefault(turn, {})[fid] = v
    for did, turns in gold.items():
        write_json(GOLD / f"{did}.json", {"dialogue_id": did, "annotators": list(annotators),
                                          "turn_labels": {str(t): v for t, v in sorted(turns.items())}})
    return gold


def load_gold(dialogue_id):
    path = GOLD / f"{dialogue_id}.json"
    return {int(t): v for t, v in read_json(path)["turn_labels"].items()} if path.exists() else None


def gold_state(turn_labels, upto, start=0):
    """{finding: latest labelled value} over turns start..upto: the same "latest explicit statement
    wins" rule as the state manager (U2), so gold and system use one definition."""
    out = {}
    for t in range(start, upto + 1):
        out.update(turn_labels.get(t, {}))
    return out
