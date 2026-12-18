"""LLM-written training calls from code-sampled specifications (COMPLETION_PLAN P5.0c, T1).

Code samples each call's specification: the language variety, a hard pattern, which findings are
stated and their states, and quantities. The LLM only writes the call; the specification is the
label. Each output is checked against its specification (finding turns, final states, numbers,
script) and rejected on any mismatch. A cross-family label judge runs separately (P5.0d).
Real calls never reach this module (PI rule, 2026-12-09).

Output records use the training format of data/synth (turns, labels, quantities, statements), so
`finetune --train-files` reads them unchanged.

API documentation followed (protocol rule 3):
- Azure OpenAI v1 chat completions, key in the `api-key` header, no api-version:
  learn.microsoft.com/azure/ai-foundry/openai/api-version-lifecycle (read 2026-12-11).
- Structured outputs: `response_format: {type: json_schema, json_schema: {name, strict, schema}}`;
  every field required, `additionalProperties: false`; gpt-4.1-mini 2025-04-14 is supported:
  learn.microsoft.com/azure/ai-foundry/openai/how-to/structured-outputs (read 2026-12-11).
- Prices: Azure retail prices API (prices.azure.com), meters "gpt 4.1 mini Inp glbl" $0.0004/1K and
  "gpt 4.1 mini Outp glbl" $0.0016/1K (read 2026-12-11).
"""
import hashlib
import itertools
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .bangla import evidence
from .cache import ROOT, cached_call
from .config import load_registry
from .numbers import candidates, parse

PRICES = {"gpt-4.1-mini": (0.40, 1.60)}  # USD per million (input, output) tokens; see module docstring
MAX_OUT = 3000

# Each variety's share is its number of slots out of 20.
VARIETIES = (["standard colloquial Bangla as spoken in Bangladesh, in Bengali script"] * 6
             + ["Bangla with many English words mixed in (code-mixed), in Bengali script"] * 3
             + ["Banglish: Bangla written in Latin letters with informal, inconsistent spelling"] * 3
             + ["colloquial Bangla as spoken in Kolkata / West Bengal, in Bengali script"] * 2
             + [f"the {d} regional dialect of Bangla, in Bengali script" for d in
                ("Chittagonian", "Sylheti", "Noakhali", "Barishal", "Mymensingh", "Rajshahi")])
PATTERNS = ("plain", "negation", "correction", "sibling_distractor", "numbers", "hedge")
# Round 2 (2026-12-12): patterns aimed at the final model's dev-B errors (docs/paper_draft.md §7): talk that is
# not about the patient (host advice, unanswered questions, an adult's own symptom), indirect descriptions, and
# near-miss phrases behind the most frequent invented findings. near_miss is listed twice: double share.
PATTERNS_V2 = ("host_advice", "unanswered", "other_person", "paraphrase", "near_miss", "near_miss")
ADULTS = ("the caller themself", "the child's father", "the child's grandmother", "the child's uncle")
# Near-miss phrases: talk that sounds like a finding but does not establish it for the patient.
NEAR_MISS = {
    "convulsions": "the child shivers with chills when the fever rises, but no fit or seizure is described",
    "unable_to_drink_or_breastfeed": "the child refuses to swallow the bitter medicine syrup (say nothing about "
                                     "drinking water or milk)",
    "abdominal_pain": "the caller talks about what the child eats and that appetite is lower (no pain is mentioned)",
    "measles_contact": "the caller mentions the child's measles-rubella vaccine card or appointment, without a "
                       "number of doses and without any contact with a sick person",
    "reduced_urine": "the caller mentions taking the child to the toilet or changing a nappy, without saying how "
                     "much or how often the child passes urine",
}
# Round 3 (2026-12-12): the round-1 model's errors on both dev splits, described as kinds of call, never as
# real-call text. Real broadcast calls are often about an adult (the caller, a spouse, a parent), long monologues
# with medicine names, test results and chronic illness; "it won't go away" is a present finding said with a
# negative verb; colds are named with an everyday paired word; many callers ask a general question with no
# patient; a blanket "no, nothing else" answers only what was asked. Round 2 lost recall by being mostly
# not-discussed talk, so round 3 states findings present 70% of the time. Weights by repetition.
PATTERNS_V3 = ("monologue", "monologue", "persisting", "compound_cold", "general_question", "blanket_denial",
               "near_miss_v3", "near_miss_v3")
NEAR_MISS_V3 = {
    "convulsions": "the patient has body aches, shivering with chills or night sweats (no fit, no jerking, no "
                   "loss of consciousness)",
    "abdominal_pain": "the patient has gas, acidity or bowels that do not clear properly, said without any pain",
    "reduced_urine": "the patient feels burning when passing urine, said without anything about how much or how "
                     "often urine is passed",
    "unable_to_drink_or_breastfeed": "the patient has no taste in the mouth or no appetite for food (drinking is "
                                     "never mentioned)",
    "measles_contact": "many people in the area have fever or dengue, or the patient met someone with another "
                       "illness such as covid (measles is never mentioned)",
    "lethargic_or_unconscious": "the patient feels weak and tired but is awake and talking normally",
    "bleeding": "the caller talks about a blood test or a platelet count, with no bleeding anywhere",
}
# Round 4 (2026-12-16, issue #20), three sets for the mmBERT-small arms (#27), again described as kinds of talk only.
# "hardneg": calls where an everyday symptom is named without being a symptom of the patient now: someone else's, from
# an old and cured illness, only asked about; or named in order to deny it. The weights follow the findings the C8
# control invents on the dev sets (counts only; runs/kaggle-c8-mmbs): fever, cough and runny nose most.
# "long": calls of 1,000 to 3,000 mmBERT tokens; the longest call of rounds 1-3 has 277.
PATTERNS_V4 = ("hn_other", "hn_past", "hn_question", "hn_negation")
V3_STYLE = PATTERNS_V3 + PATTERNS_V4 + ("long",)  # broadcast calls about a child or an adult
TRAPS = ("fever", "cough", "runny_nose") * 4 + ("persistent_vomiting",) * 3 + ("convulsions", "red_eyes",
         "malnutrition", "unable_to_drink_or_breastfeed", "eye_clouding", "reduced_urine", "rash",
         "breathing_difficulty", "diarrhoea", "abdominal_pain")
FAMILY = ("a neighbour", "the caller's other child", "the caller's brother", "a relative in the village", "a colleague")
EVERYDAY = ("In the turns, name every symptom with the everyday words of this language variety, never with the English terms or "
            "ids used in this instruction. Only the evidence list uses the ids, spelled exactly as given here.")
TRAP_TEXT = {
    "hn_other": "Other person: for two or three turns the caller talks about {who}, who has {x}. That person is not the "
                "patient. Never say whether the patient has any of it. No evidence entries for it.",
    "hn_past": "Old illness: the caller tells that the patient had {x} in an earlier illness, many months or years ago, "
               "that was treated and went away completely at that time. Make the time clear. Never say whether the patient "
               "has it now. No evidence entries for it.",
    "hn_question": "Only a question: the caller is worried and asks the doctor whether {x} could come later or would be a "
                   "danger sign, and the doctor answers in general. Never say whether the patient has it. No evidence "
                   "entries for it.",
    "hn_negation": "Denial inside a long sentence: the caller names {x} only to say the patient does NOT have it, in the "
                   "middle of a long sentence with other news, with the negative word after the symptom as in spoken "
                   "Bangla. Give one evidence entry (absent) for each.",
}
ADULT_PATIENTS = {"the caller themself": None, "the caller's husband": "man", "the caller's wife": "woman",
                  "the caller's mother": "woman", "the caller's father": "man"}
ADULT_EXCLUDED = {"chest_indrawing", "malnutrition"}  # child-assessment signs, odd for an adult patient
BROADCAST = ("greetings with salam or nomoskar and the caller's (made-up) place name", "the host asks the caller to "
             "turn down the TV volume", "the host says 'we are listening, please say'", "the host thanks the "
             "caller and moves on", "the caller lists medicines by (made-up) brand names and doses",
             "the caller mentions a test result such as CBC, ESR or a dengue test", "the caller mentions a chronic "
             "condition such as high blood pressure, diabetes or gastric trouble")
CALLERS = ("mother", "father", "grandmother", "elder sister", "uncle", "aunt")
MESS = ("the caller hesitates and restarts a sentence", "the host interrupts the caller once",
        "the caller tells a short off-topic story about the family", "the caller asks the doctor a question back",
        "the phone line is bad and the caller repeats something", "the caller gives answers out of order")
QUANT_RANGES = {"fever_days": (1, 10), "age": (3, 144), "mr_vaccine_doses": (0, 2), "respiratory_rate": (30, 70)}
BENGALI = re.compile(r"[ঀ-৿]")
LATIN = re.compile(r"[A-Za-z]")


def sample_specs(n, seed, registry, patterns=PATTERNS):
    """n specifications. Variety x pattern cells are cycled so every pair appears in proportion;
    within a call, each (finding, state) is drawn from the least-used cells so all 23 x 2 stated
    cells fill evenly (not-discussed items come free from every call)."""
    rng = random.Random(seed)
    choice = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
    cells = list(itertools.product(range(len(VARIETIES)), patterns))
    rng.shuffle(cells)
    used = {(f, s): 0 for f in choice for s in ("present", "absent")}
    specs = []
    for i in range(n):
        v, pattern = cells[i % len(cells)]
        v3 = pattern in V3_STYLE
        adult = v3 and rng.random() < 0.5
        k = rng.randint(1, 2) if pattern == "general_question" else rng.randint(3, 5) if pattern == "long" else rng.randint(2, 5)
        stated, traps = {}, []
        if pattern in PATTERNS_V4:
            while len(traps) < 2:
                traps = sorted({rng.choice(TRAPS) for _ in range(2)} - (ADULT_EXCLUDED if adult else set()))
            if pattern == "hn_negation":
                stated = dict.fromkeys(traps, "absent")
                k += 2
        if pattern == "compound_cold":
            stated = {"cough": "present", "runny_nose": "present"}
        if v3 and "fever" not in traps and rng.random() < 0.7:  # real call-ins are mostly about fever
            stated["fever"] = "present" if rng.random() < 0.9 else "absent"
        for _ in range(max(2 if pattern == "blanket_denial" else 0, k - len(stated))):
            state = ("present" if rng.random() < 0.7 else "absent") if v3 else rng.choice(("present", "absent"))
            if pattern == "blanket_denial" and sum(s == "absent" for s in stated.values()) < 2:
                state = "absent"
            free = [f for f in choice if f not in stated and f not in traps and not (adult and f in ADULT_EXCLUDED)]
            low = min(used[f, state] for f in free)
            fid = rng.choice([f for f in free if used[f, state] == low])
            stated[fid] = state
            used[fid, state] += 1
        spec = {"id": f"gen-{seed}-{i:05d}", "variety": VARIETIES[v], "pattern": pattern, "stated": stated,
                "caller": rng.choice(CALLERS), "child_age_months": rng.randint(3, 144),
                "child_sex": rng.choice(("boy", "girl")), "turns": rng.randint(6, 16),
                "mess": rng.sample(MESS, rng.randint(0, 2)), "quantities": {}, "correction": None,
                "distractor": None, "hedge": None}
        if pattern == "correction":
            fid = rng.choice(list(stated))
            spec["correction"] = {"finding": fid, "first": "absent" if stated[fid] == "present" else "present"}
        elif pattern == "sibling_distractor":
            spec["distractor"] = rng.choice([f for f in choice if f not in stated])
        elif pattern == "hedge":
            present = [f for f, s in stated.items() if s == "present"]
            spec["hedge"] = rng.choice(present) if present else None
        elif pattern == "host_advice":
            spec["advice"] = rng.sample([f for f in choice if f not in stated], 3)
        elif pattern == "unanswered":
            spec["unanswered"] = rng.choice([f for f in choice if f not in stated])
        elif pattern == "other_person":
            spec["distractor"] = rng.choice([f for f in choice if f not in stated])
            spec["distractor_person"] = rng.choice(ADULTS)
        elif pattern == "near_miss":
            free = [f for f in NEAR_MISS if f not in stated]
            spec["near_miss"] = rng.choice(free) if free else None
        if v3:
            if adult:
                who = rng.choice(sorted(ADULT_PATIENTS))
                spec["patient_adult"] = {"who": who, "age_years": rng.randint(18, 75),
                                         "sex": ADULT_PATIENTS[who] or rng.choice(("man", "woman"))}
            spec["broadcast"] = rng.sample(BROADCAST, rng.randint(2, 4))
            spec["turns"] = rng.randint(40, 60) if pattern == "long" else rng.randint(4, 14)
            free = [f for f in NEAR_MISS_V3 if f not in stated]
            n_near = 2 if pattern == "near_miss_v3" else 1 if pattern == "monologue" and rng.random() < 0.5 else 0
            spec["near_misses"] = rng.sample(free, min(n_near, len(free)))
            if pattern in PATTERNS_V4:
                spec["traps"], spec["trap_person"] = traps, rng.choice(FAMILY)
            if pattern == "persisting":
                present = [f for f, s in stated.items() if s == "present"] or [next(iter(stated))]
                spec["persisting"] = "fever" if "fever" in present else rng.choice(present)
                stated[spec["persisting"]] = "present"
            elif pattern == "general_question":
                spec["general"] = rng.sample([f for f in choice if f not in stated and f not in spec["near_misses"]], 2)
            elif pattern == "blanket_denial":
                spec["blanket"] = [f for f, s in stated.items() if s == "absent"]
        quants = sorted(q for q in QUANT_RANGES if not adult or q == "fever_days")
        if pattern == "numbers" or rng.random() < 0.2:
            for q in rng.sample(quants, rng.randint(1, min(2, len(quants)))):
                lo, hi = QUANT_RANGES[q]
                spec["quantities"][q] = rng.randint(lo, hi)
        specs.append(spec)
    return specs


SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["turns", "evidence"],
    "properties": {
        "turns": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["speaker", "text"],
            "properties": {"speaker": {"type": "string", "enum": ["HW", "CG"]}, "text": {"type": "string"}}}},
        "evidence": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["finding", "turn", "state"],
            "properties": {"finding": {"type": "string"}, "turn": {"type": "integer"},
                           "state": {"type": "string", "enum": ["present", "absent"]}}}},
    },
}

SYSTEM = """You write realistic transcripts of phone calls to a Bangla TV or radio health call-in show.
HW is the doctor or host; CG is the caller, a relative of a sick child. You follow the specification
exactly: the label of every training example depends on it. People on these calls speak informally,
ramble, repeat themselves and do not use textbook medical words. Never use real names of people."""

SYSTEM_V3 = """You write realistic transcripts of phone calls to a Bangla TV or radio health call-in show, as a
speech recogniser would transcribe the broadcast. HW is the doctor or host; CG is the caller, who asks about a
patient: a child or an adult (sometimes the caller themself). You follow the specification exactly: the label of
every training example depends on it. Real callers ramble in long turns, give background the doctor did not ask
for (medicines, tests, old illnesses), repeat themselves, use everyday words instead of medical terms, and the
host often speaks only briefly. Never use real names of people, places or medicine brands."""


def system_for(spec):
    return TWIN_SYSTEM if spec["pattern"] == "denial_twin" else SYSTEM_V3 if spec["pattern"] in V3_STYLE else SYSTEM


def _quantity_text(q, v):
    return {"fever_days": f"the fever has lasted {v} days",
            "age": f"the child's age is {v} months (say it the way a parent would, in months or years)",
            "mr_vaccine_doses": f"the child has had {v} doses of the measles-rubella (MR) vaccine",
            "respiratory_rate": f"the caller counted {v} breaths in one minute"}[q]


TWIN_SYSTEM = """You edit training transcripts of phone calls to a Bangla health call-in show. HW is the doctor or host; CG
is the caller. You change only what you are told to change and copy every other turn letter by letter."""


def twin_specs(calls, seed, registry):
    """Denial twins: for each training call that states a finding present (and something else too), the same call with
    that one finding asked about and denied. The finding is drawn from the least-used ones, so all 23 fill evenly."""
    rng, used, specs = random.Random(seed), Counter(), []
    for c in rng.sample(calls, len(calls)):
        old = c["gen"]["spec"]
        busy = {(old.get("correction") or {}).get("finding"), old.get("hedge"), old.get("persisting")}
        busy |= {"cough", "runny_nose"} if old["pattern"] == "compound_cold" else set()
        free = [f for f, s in sorted(c["labels"].items()) if s == "present" and f not in busy and f in registry]
        if c["split"] != "train" or len(c["labels"]) < 2 or not free:
            continue
        f = min(free, key=lambda x: (used[x], rng.random()))
        used[f] += 1
        specs.append({**old, "id": f"twin-{seed}-{c['id']}", "pattern": "denial_twin", "source_pattern": old["pattern"],
                      "twin_of": c["id"], "denied": f, "stated": {**c["labels"], f: "absent"}, "source": c})
    return specs


def twin_prompt(spec, registry):
    c, f = spec["source"], spec["denied"]
    same = {k: v for k, v in c["statements"].items() if k != f}
    return "\n".join([
        f"Language variety: {spec['variety']}. Keep it.",
        f"In the call below the caller says the patient HAS this symptom: {f} ({registry[f]['en']}). Rewrite the call so that "
        "the doctor (HW) asks about exactly this symptom in one turn, and the caller (CG) clearly says in the next turn "
        "that the patient does NOT have it. Vary the wording: sometimes a short no, sometimes a full sentence.",
        "Remove or change every other place that says or implies the patient has it, including its effects and medicine "
        "for it. Copy every other turn exactly. You may add at most two turns. Do not add or remove any other symptom.",
        "The other labelled symptoms stay as they are (symptom: [turn, state] in the old call): "
        + (json.dumps(same) if same else "none") + ".",
        EVERYDAY,
        "Return all turns of the new call, and an evidence list: one entry per statement of a labelled symptom, with the "
        f"finding id, the 0-based index of the CG turn in the NEW call, and the state. {f} gets the state absent.",
        "Call:", *(f"{i} {t['speaker']}: {t['text']}" for i, t in enumerate(c["turns"]))])


def prompt(spec, registry):
    if spec["pattern"] == "denial_twin":
        return twin_prompt(spec, registry)
    en = lambda f: registry[f]["en"]
    script = ("Latin letters only, no Bengali script." if spec["variety"].startswith("Banglish") else
              "Bengali script; only English words may stay in Latin letters.")
    a = spec.get("patient_adult")
    who = (f"The patient is {a['who']}, a {a['age_years']}-year-old {a['sex']}." if a else
           f"The patient is a {spec['child_sex']}, {spec['child_age_months']} months old. The caller is the "
           f"patient's {spec['caller']}.")
    lines = [f"Language variety: {spec['variety']}. Every turn must be in this variety. Script: {script}",
             f"{who} Length: about {spec['turns']} turns, HW and CG alternating.",
             f"Symptoms the caller states about the patient{'' if a else ' child'} (state = what the caller finally says):"]
    for f, s in spec["stated"].items():
        lines.append(f"- {f}: {en(f)} -> {s}")
    if spec["correction"]:
        c = spec["correction"]
        lines.append(f"Correction: about {c['finding']}, the caller first says it is {c['first']}, then in a later "
                     f"turn corrects themselves to {spec['stated'][c['finding']]}.")
    if spec["distractor"] and spec.get("distractor_person"):
        lines.append(f"Other person: the caller says that {spec['distractor_person']} has {en(spec['distractor'])} "
                     f"(an adult, not the patient). Never say whether the patient has it.")
    elif spec["distractor"]:
        lines.append(f"Distractor: the caller mentions that a sibling or neighbour's child has "
                     f"{en(spec['distractor'])}. That is NOT about the patient; never say whether the patient has it.")
    if spec.get("advice"):
        lines.append("Host advice: near the end, HW gives general advice and lists warning signs to watch for: "
                     + "; ".join(en(f) for f in spec["advice"]) + ". HW says these only as general signs to look out "
                     "for; the caller never says whether the patient has them, and these get no evidence entries.")
    if spec.get("unanswered"):
        lines.append(f"Unanswered question: HW asks once whether the child has {en(spec['unanswered'])}, but the caller "
                     f"does not answer it and talks about something else; it is never answered. No evidence entry.")
    if spec["pattern"] == "paraphrase":
        lines.append("Paraphrase: describe every present symptom only through what the caller sees the child do or "
                     "feel, in everyday words; never use the symptom's name or a medical word for it.")
    if spec.get("near_miss"):
        lines.append(f"Near miss: {NEAR_MISS[spec['near_miss']]}. This does NOT establish "
                     f"{en(spec['near_miss'])} for the patient; never say whether the patient has it.")
    for f in spec.get("near_misses") or []:
        lines.append(f"Near miss: {NEAR_MISS_V3[f]}. This does NOT establish {en(f)} for the patient; never say "
                     f"whether the patient has it.")
    if spec["pattern"] == "monologue":
        lines.append("Monologue: the caller's first real turn is long (6 to 10 sentences, one run-on stretch) and "
                     "already contains most of the listed symptoms, mixed with background: medicines taken, a test, "
                     "an older illness. The doctor's turns are short.")
    if spec.get("traps"):
        lines.append(TRAP_TEXT[spec["pattern"]].format(who=spec["trap_person"], x=" and ".join(map(en, spec["traps"]))))
    if spec["pattern"] == "long":
        lines.append("LONG call: write at least 40 turns and at least 1,300 words; this is a hard requirement. Most CG turns "
                     "have 3 to 6 sentences: the history day by day, medicines, earlier doctors, tests, food, sleep, school "
                     "or work, travel, costs, family. The doctor explains and gives advice in several longer turns. "
                     "Spread the listed symptoms over the whole call, some early, some late; the caller states every one of them "
                     "clearly at least once. The filler never names "
                     "another symptom: no weakness, appetite, sleepiness, vomiting, cold, rash, eye, stool or urine talk unless "
                     "listed above.")
    if spec["pattern"] in PATTERNS_V4 + ("long",):
        lines.append(EVERYDAY)
        lines.append("Before you answer, check that each of these is said by the caller and has an evidence entry: "
                     + ", ".join(spec["stated"]) + ".")
    if spec.get("persisting"):
        lines.append(f"Persisting: the caller states {spec['persisting']} as something that will not go away, has "
                     f"not stopped or keeps coming back even with medicine, using a negative verb (it has not gone, "
                     f"it is not leaving). It is present.")
    if spec["pattern"] == "compound_cold":
        lines.append("Compound: the caller names cough and runny nose together with the everyday paired word people "
                     "use for a cold-and-cough, inside a longer sentence, not as two separate answers.")
    if spec.get("general"):
        lines.append("General question: the caller's main point is a general question (how to prevent an illness, "
                     "which test to do, when to see a doctor, mosquitoes in the area). While asking, the caller "
                     "or the doctor mentions " + " and ".join(en(f) for f in spec["general"]) + " only in general or "
                     "hypothetical terms ('if a child has ...', 'people get ...'), never about the patient. No "
                     "evidence entries for these.")
    if spec.get("blanket"):
        lines.append("Blanket denial: the doctor asks in ONE question whether the patient has "
                     + ", ".join(en(f) for f in spec["blanket"]) + "; the caller answers all of them with one "
                     "blanket 'no, none of these' and adds that there is no other problem. Give one evidence entry "
                     "per denied symptom, all pointing at that answer turn.")
    if spec.get("broadcast"):
        lines.append("Broadcast realism: " + "; ".join(spec["broadcast"]) + ". These add no symptoms.")
    if spec["hedge"]:
        lines.append(f"Hedge: the caller states {spec['hedge']} uncertainly (a little, maybe, I think), but it is present.")
    if spec["pattern"] == "negation":
        lines.append("Negation: put at least one 'absent' answer inside a long sentence, not as a bare 'no'.")
    for q, v in spec["quantities"].items():
        lines.append(f"Number: {_quantity_text(q, v)}. The caller says this number in a CG turn.")
    if spec["mess"]:
        lines.append("Realism: " + "; ".join(spec["mess"]) + ".")
    others = [f"{f} ({d['en']})" for f, d in registry.items()
              if d["answer_type"] == "choice3" and f not in spec["stated"] and f not in _exempt(spec)]
    lines.append("Do NOT mention any of these for the patient, not even to deny them: " + "; ".join(others) + ".")
    if spec["pattern"] == "general_question":
        lines.append("Apart from the general question above, the doctor asks only about the listed symptoms and "
                     "never runs through a checklist of other symptoms.")
    elif spec["pattern"] in ("host_advice", "unanswered"):
        lines.append("Apart from the host advice or unanswered question above, the doctor asks only about the listed "
                     "symptoms and never runs through a checklist of other symptoms.")
    else:
        lines.append("The doctor asks only about the listed symptoms and never runs through a checklist of other "
                     "symptoms (no 'any rash, cough or vomiting?'). End the call with advice or thanks, not new questions.")
    lines.append("Return the turns, and an evidence list: one entry per statement of a listed symptom, giving the "
                 "finding id, the index (0-based, counting every turn) of the CG turn where the caller says it, and "
                 "the state said there. The index is always a CG turn: when the doctor asks and the caller answers, "
                 "give the caller's answer turn, never the question. A corrected symptom has two entries.")
    return "\n".join(lines)


def _exempt(spec):
    """Unlisted findings a round-2 call mentions on purpose without stating them for the patient (the judges
    still have to read them as not_discussed). Round-1 specs keep their original behaviour: only the distractor."""
    ex = {spec["distractor"]} if spec["distractor"] else set()
    return (ex | set(spec.get("advice") or []) | {x for x in (spec.get("unanswered"), spec.get("near_miss")) if x}
            | set(spec.get("near_misses") or []) | set(spec.get("general") or []) | set(spec.get("traps") or []))


def check(spec, out, registry):
    """(training record, None) or (None, reason). Code, not the model, decides what is kept."""
    turns = out["turns"]
    if len(turns) < 4 or any(not t["text"].strip() for t in turns):
        return None, "too short or empty turn"
    text = " ".join(t["text"] for t in turns)
    ben, lat = len(BENGALI.findall(text)), len(LATIN.findall(text))
    want_latin = spec["variety"].startswith("Banglish")
    share = (lat if want_latin else ben) / max(1, ben + lat)
    if share < (0.8 if want_latin else 0.6 if "English words" in spec["variety"] else 0.9):
        return None, f"script share {share:.2f}"
    statements = {}
    names = {registry[f]["en"].lower(): f for f in spec["stated"]} if spec["pattern"] in V3_STYLE else {}
    for e in out["evidence"]:
        e = {**e, "finding": names.get(e["finding"].lower(), e["finding"])}  # round 3: "Fever" for "fever"
        if e["finding"] not in spec["stated"]:
            return None, f"evidence for unlisted finding {e['finding']}"
        t = e["turn"]
        if 0 <= t < len(turns) - 1 and turns[t]["speaker"] == "HW" and turns[t + 1]["speaker"] == "CG":
            e = {**e, "turn": t + 1}  # the model pointed at the question; the statement is the answer after it
        if not (0 <= e["turn"] < len(turns)) or turns[e["turn"]]["speaker"] != "CG":
            return None, f"bad evidence turn for {e['finding']}"
        statements.setdefault(e["finding"], []).append([e["turn"], e["state"]])
    for f, s in spec["stated"].items():
        sts = sorted(statements.get(f, []))
        if not sts:
            return None, f"no evidence for {f}"
        if sts[-1][1] != s:
            return None, f"final state of {f} is {sts[-1][1]}, spec says {s}"
        statements[f] = sts
    c = spec["correction"]
    if c and [s for _, s in statements[c["finding"]]][:1] != [c["first"]]:
        return None, "correction not realised"
    choice = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
    exempt = _exempt(spec) if spec["pattern"] in PATTERNS_V2 + V3_STYLE + ("denial_twin",) else set()  # round 1 unchanged
    extra = sorted(f for f, ev in evidence(turns, choice).items() if ev and f not in spec["stated"] and f not in exempt)
    if extra:  # free spec check (P5.0d): the lexical layer hears a finding the labels would call not_discussed
        return None, f"lexical layer finds unlisted {extra}"
    if spec["pattern"] == "denial_twin":
        kept = len({t["text"].strip() for t in spec["source"]["turns"]} & {t["text"].strip() for t in turns})
        if kept < 0.5 * len(spec["source"]["turns"]) or len(turns) > len(spec["source"]["turns"]) + 2:
            return None, "twin changed too much"
        if turns[max(0, statements[spec["denied"]][-1][0] - 1)]["speaker"] != "HW":
            return None, "denial does not follow a question"
    cg = "\n".join(t["text"] for t in turns if t["speaker"] == "CG")
    found = candidates(cg)
    quantities = {q: v for q, v in spec["quantities"].items()
                  if any(parse(s, registry[q]["unit"]) == v for s in found)}  # unparsed numbers are dropped, not trusted
    return {"id": spec["id"], "split": "train", "variant": spec["variety"], "structures": [spec["pattern"]],
            "turns": turns, "labels": dict(spec["stated"]), "quantities": quantities, "statements": statements,
            "dropped_quantities": sorted(set(spec["quantities"]) - set(quantities))}, None


class CostCap:
    """Running spend in a file; a request is sent only if spend + in-flight reservations + its own
    worst case stays under the cap, so the cap holds across restarts and parallel workers."""

    def __init__(self, path, cap_usd, price):
        self.path, self.cap, self.price, self.lock, self.reserved = Path(path), cap_usd, price, threading.Lock(), 0.0
        self.spent = json.loads(self.path.read_text())["spent_usd"] if self.path.exists() else 0.0

    def cost(self, n_in, n_out, price=None):
        price = price or self.price
        return (n_in * price[0] + n_out * price[1]) / 1e6

    def reserve(self, worst):
        with self.lock:
            if self.spent + self.reserved + worst > self.cap:
                return False
            self.reserved += worst
            return True

    def settle(self, worst, actual):
        with self.lock:
            self.reserved -= worst
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # ponytail: add to the total on disk, not this process's copy, so concurrent processes sharing the
            # cap all count (a tiny read-modify-write race remains; a file lock if many processes ever share it)
            for attempt in range(20):  # Windows: a scanner or another process holding a file fails briefly
                try:
                    disk = json.loads(self.path.read_text())["spent_usd"] if self.path.exists() else self.spent
                    self.spent = disk + actual
                    tmp = self.path.with_suffix(f".{os.getpid()}.tmp")  # per process: no shared temp file
                    tmp.write_text(json.dumps({"spent_usd": round(self.spent, 6), "cap_usd": self.cap}))
                    os.replace(tmp, self.path)  # write-then-rename: a reader never sees a half-written file
                    break
                except (PermissionError, ValueError):
                    if attempt == 19:
                        raise
                    time.sleep(0.1 * (attempt + 1))


def azure_chat(req):
    """One Azure OpenAI v1 chat completion with a strict JSON schema; retries 429 and 5xx."""
    body = {"model": req["deployment"], "max_tokens": req["max_tokens"], "temperature": req["temperature"],
            "messages": [{"role": "system", "content": req["system"]}, {"role": "user", "content": req["user"]}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "call", "strict": True, "schema": req["schema"]}}}
    url = os.environ["AZURE_OPENAI_BASE_URL"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "api-key": os.environ["AZURE_OPENAI_API_KEY"]}
    for attempt in range(6):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                url, data=json.dumps(body).encode(), headers=headers), timeout=180))
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or attempt == 5:
                raise RuntimeError(f"azure HTTP {e.code}: {e.read()[:300]!r}") from None
            time.sleep(float(e.headers.get("Retry-After") or 2 ** attempt))
        except (urllib.error.URLError, ConnectionError, TimeoutError):  # dropped connection: retry
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    ch = r["choices"][0]
    if ch["finish_reason"] != "stop":
        raise RuntimeError(f"finish_reason={ch['finish_reason']}")
    u = r["usage"]
    return ch["message"]["content"], {"model": req["model"], "model_version": r["model"],
                                      "input_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"],
                                      "request_id": r.get("id"), "context_truncated": False}


def run(n, seed, out_dir, cap_usd=30.0, workers=8, model="gpt-4.1-mini", deployment="mini", temperature=1.0,
        dev_share=0.1, chat=azure_chat, log=print, patterns=PATTERNS, twins_of=None):
    """Generate n calls into out_dir/calls.jsonl (resumable), rejects into rejects.jsonl, spend into
    runs/gen/cost.json (one cap shared by every gen-pool run)."""
    registry = load_registry()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    for name in ("calls.jsonl", "rejects.jsonl"):
        p = out_dir / name
        if p.exists():
            done |= {json.loads(line)["id"] for line in p.read_text(encoding="utf-8").split("\n") if line}
    if twins_of:
        pool = [json.loads(x) for p in twins_of for x in Path(p).read_text(encoding="utf-8").split("\n") if x]
        specs, dev_share = twin_specs(pool, seed, registry)[:n], 0.0  # a twin stays on its source's side: train
    else:
        specs = sample_specs(n, seed, registry, patterns)
    specs = [s for s in specs if s["id"] not in done]
    max_out = 16000 if "long" in patterns else MAX_OUT
    cap = CostCap(ROOT / "runs" / "gen" / "cost.json", cap_usd, PRICES[model])
    prompt_sha = {s: hashlib.sha256((s + json.dumps(SCHEMA)).encode()).hexdigest() for s in (SYSTEM, SYSTEM_V3, TWIN_SYSTEM)}
    write_lock, stats = threading.Lock(), {"kept": 0, "rejected": 0, "failed": 0, "capped": 0}

    def one(spec):
        user = prompt(spec, registry)
        worst = cap.cost(len(system_for(spec) + user) * 2, max_out)  # generous token bound for Bengali text
        if not cap.reserve(worst):
            stats["capped"] += 1
            return
        req = {"model": model, "deployment": deployment, "system": system_for(spec), "user": user, "schema": SCHEMA,
               "max_tokens": max_out, "temperature": temperature}
        try:
            rec = cached_call("llm-azure", req, chat)
        except Exception as e:  # logged by cached_call; counted here, never retried silently with other settings
            cap.settle(worst, 0.0)
            stats["failed"] += 1
            log(f"{spec['id']}: {e}")
            return
        cap.settle(worst, 0.0 if rec.get("cache_hit") else cap.cost(rec["input_tokens"], rec["output_tokens"]))
        call, why = check(spec, json.loads(rec["raw_output"]), registry)
        if call:
            h = int(hashlib.sha256(spec["id"].encode()).hexdigest(), 16) % 1000
            call["split"] = "dev" if h < dev_share * 1000 else "train"
            call["gen"] = {"model": model, "model_version": rec["model_version"], "prompt_sha256": prompt_sha[system_for(spec)],
                           "spec": {k: v for k, v in spec.items() if k != "source"}}
        with write_lock:
            target = out_dir / ("calls.jsonl" if call else "rejects.jsonl")
            row = call or {"id": spec["id"], "reason": why, "spec": {k: v for k, v in spec.items() if k != "source"}, "output": rec["raw_output"]}
            with open(target, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["kept" if call else "rejected"] += 1

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, specs))
    log(f"{stats} spent ${cap.spent:.2f} of ${cap.cap:.2f} cap")
    return stats


# ---------------------------------------------------------------- cross-family label judge (P5.0d)
# The judge reads a generated call without seeing its specification and states all 23 three-way findings;
# a call is kept only if every state equals the specification. Judges (2026-12-11 comparison on 20 pilot
# calls, scratch notes in docs/HANDOFF.md): Gemini 3.5 Flash Lite (Interactions API,
# aistudio.google.com/docs/structured-output: POST v1beta/interactions, x-goog-api-key, Api-Revision
# 2026-05-20, response_format {type: text, mime_type: application/json, schema}); free tier, synthetic calls
# only. Fallback when its daily limit is hit: Llama 3.3 70B on Azure (v1 chat completions, json_object),
# paid, $0.71-0.94 per 1M tokens (prices.azure.com, 2026-12-11; the higher meter is used for the cap).
# Second judge (2026-12-11, PI asked for a stronger one): gpt-oss-120b on Azure AI Services, $0.15/$0.60 per 1M
# (prices.azure.com, japaneast global). A reasoning model: its thinking counts as output, so it gets 8000 tokens,
# and json_object mode returned malformed JSON in a smoke test while strict json_schema parsed 3/3.
# o4-mini was the other candidate: Azure deprecated it on 2026-11-19 (deployment refused).
JUDGE_PRICES = {"llama33": (0.94, 0.94), "gemini-3.5-flash-lite": (0.0, 0.0), "gptoss120": (0.15, 0.60)}
JUDGE_MAX_OUT = {"gptoss120": 8000}


class DailyLimit(RuntimeError):
    pass


def _judge_prompt(call, registry):
    choice = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
    text = "\n".join(f"{t['speaker']}: {t['text']}" for t in call["turns"])
    v3 = call.get("gen", {}).get("spec", {})
    v3 = v3.get("source_pattern", v3.get("pattern")) in V3_STYLE
    return choice, (
        "Read this phone call between a doctor (HW) and a caller (CG) about "
        + ("one patient, a child or an adult, possibly the caller (the patient). General talk, questions about "
           "people in general and the doctor's advice do not count. For each " if v3 else
           "a sick child (the patient). For each ")
        + "symptom below, say what the call establishes about the PATIENT: present (the caller says the patient has "
        "it, even hedged), absent (the caller says the patient does not have it), or not_discussed (never said about "
        "the patient; symptoms of other people do not count). If the caller corrects themselves, use the final "
        "answer. Answer with one JSON object mapping every symptom id to its state.\nSymptoms:\n"
        + "\n".join(f"- {f}: {registry[f]['en']}" for f in choice) + "\n\nCall:\n" + text)


def _post(url, body, headers):
    for attempt in range(6):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(
                url, data=json.dumps(body, ensure_ascii=False).encode(), headers=headers), timeout=240))
        except urllib.error.HTTPError as e:
            msg = e.read()[:400].decode("utf-8", "replace")
            if e.code == 429 and "per day" in msg:
                raise DailyLimit(msg) from None
            if e.code not in (429, 500, 502, 503) or attempt == 5:
                raise RuntimeError(f"HTTP {e.code}: {msg}") from None
            time.sleep(float(e.headers.get("Retry-After") or 5 * 2 ** attempt))
        except (urllib.error.URLError, ConnectionError, TimeoutError):  # dropped connection or DNS: retry
            if attempt == 5:
                raise
            time.sleep(5 * 2 ** attempt)


def judge_chat(req):
    """One judge call -> (raw JSON text, meta). req: {judge, prompt, schema}."""
    if req["judge"].startswith("gemini"):
        raw = _post("https://generativelanguage.googleapis.com/v1beta/interactions",
                    {"model": req["judge"], "input": req["prompt"],
                     "response_format": {"type": "text", "mime_type": "application/json", "schema": req["schema"]}},
                    {"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json",
                     "Api-Revision": "2026-05-20"})
        text = "".join(x.get("text", "") for s in raw.get("steps", []) for x in (s.get("content") or [])
                       if isinstance(x, dict))
        u = raw.get("usage", {})
        return text, {"model": req["judge"], "model_version": req["judge"], "input_tokens": u.get("input_tokens", 0),
                      "output_tokens": u.get("output_tokens", 0), "request_id": raw.get("id"), "context_truncated": False}
    if req["judge"] in JUDGE_MAX_OUT:
        body = {"model": req["judge"], "max_tokens": JUDGE_MAX_OUT[req["judge"]],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "states", "strict": True, "schema": req["schema"]}}}
    else:
        body = {"model": req["judge"], "max_tokens": 1500, "temperature": 0, "response_format": {"type": "json_object"}}
    raw = _post(os.environ["AZURE_AIS_BASE_URL"].rstrip("/") + "/chat/completions",
                {**body, "messages": [{"role": "user", "content": req["prompt"]}]},
                {"api-key": os.environ["AZURE_AIS_API_KEY"], "Content-Type": "application/json"})
    u = raw["usage"]
    return raw["choices"][0]["message"]["content"], {
        "model": req["judge"], "model_version": raw.get("model"), "input_tokens": u["prompt_tokens"],
        "output_tokens": u["completion_tokens"], "request_id": raw.get("id"), "context_truncated": False}


def judge_run(calls_path, out_path, judges=("gemini-3.5-flash-lite", "llama33"), cap_usd=30.0, workers=4,
              chat=judge_chat, log=print):
    """Judge every call in calls_path; agreeing calls go to out_path, each with its judge's name. Resumable.
    Starts with judges[0] and moves to the next judge for the rest once a daily limit is hit."""
    registry = load_registry()
    calls = [json.loads(line) for line in Path(calls_path).read_text(encoding="utf-8").split("\n") if line]
    out_path, log_path = Path(out_path), Path(out_path).with_suffix(".log.jsonl")
    seen = {json.loads(line)["id"] for line in log_path.read_text(encoding="utf-8").split("\n") if line} if log_path.exists() else set()
    todo = [c for c in calls if c["id"] not in seen]
    state = {"judge": 0, "kept": 0, "dropped": 0, "failed": 0}
    lock = threading.Lock()
    # one cap shared by all workers and judges, so in-flight reservations and spend are counted together
    cap = CostCap(ROOT / "runs" / "gen" / "cost.json", cap_usd, (0.0, 0.0))

    def one(call):
        choice, user = _judge_prompt(call, registry)
        schema = {"type": "object", "additionalProperties": False, "required": choice,
                  "properties": {f: {"type": "string", "enum": ["present", "absent", "not_discussed"]} for f in choice}}
        while state["judge"] < len(judges):
            j = judges[state["judge"]]
            price = JUDGE_PRICES[j]
            worst = cap.cost(len(user) * 2, JUDGE_MAX_OUT.get(j, 1500), price)
            if not cap.reserve(worst):
                state["failed"] += 1
                return
            try:
                rec = cached_call("llm-judge", {"judge": j, "prompt": user, "schema": schema}, chat)
            except DailyLimit:
                cap.settle(worst, 0.0)
                with lock:
                    if judges[state["judge"]] == j:
                        log(f"{j}: daily limit reached; switching judge")
                        state["judge"] += 1
                continue
            except Exception as e:
                cap.settle(worst, 0.0)
                state["failed"] += 1
                log(f"{call['id']} {j}: {e}")
                return
            cap.settle(worst, 0.0 if rec.get("cache_hit") else cap.cost(rec["input_tokens"], rec["output_tokens"], price))
            try:
                got = json.loads(rec["raw_output"])
            except ValueError:
                got = {}
            # a symptom the judge leaves out counts as not_discussed (Llama's json_object mode omits some keys)
            diff = {f: [call["labels"].get(f, "not_discussed"), got.get(f, "not_discussed")] for f in choice
                    if got.get(f, "not_discussed") != call["labels"].get(f, "not_discussed")}
            with lock:
                if not diff:
                    with open(out_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({**call, "judge": j}, ensure_ascii=False) + "\n")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": call["id"], "judge": j, "diff": diff}, ensure_ascii=False) + "\n")
                state["kept" if not diff else "dropped"] += 1
            return
        state["failed"] += 1  # every judge exhausted for today; a rerun tomorrow resumes

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    log(f"judged {len(todo)}: {state}")
    return state
