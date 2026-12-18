"""The PI's human labels for real test calls (issue #2, task 4).
  python experiments/label_sheet.py make  -> data/real/label_sheet.xlsx (40 test calls, seeded, both countries)
  python experiments/label_sheet.py read  -> data/real/human.jsonl (bench set real-test-human)
Each row is one call: numbered HW/CG turns, then one column per finding. Cells where both labelling models agreed
are pre-filled; cells where they disagreed are blank and yellow, with each model's answer in the cell note. The PI
checks every cell, lists turn numbers whose speaker tag is wrong, and copies any identifier still in the text
(docs/DEIDENTIFICATION.md layer 6). Everything stays in data/real/ (git-ignored).
"""
import json
import random
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage.config import load_registry  # noqa: E402

CALLS, SHEET, HUMAN = Path("data/real/calls.jsonl"), Path("data/real/label_sheet.xlsx"), Path("data/real/human.jsonl")
STATES = ["present", "absent", "not_discussed"]
FIXED = ["id", "region", "call (numbered turns)"]
TAIL = ["speaker wrong: turn numbers, e.g. 3,5", "identifier left: copy it exactly", "notes"]
N, SEED = 40, 20261211
HELP = """How to label (about 2 minutes per call)

1. Read the call in column C. HW is the show's side (doctor or host); CG is the caller.
   The PATIENT is the person the caller asks about; it may be the caller.
2. For each finding column, choose from the dropdown what the call says about the PATIENT:
   present  - the caller says the patient has it (even hedged: "maybe", "a little")
   absent   - the caller says the patient does not have it
   not_discussed - never said about the patient (other people's symptoms and general advice do not count)
   If the caller corrects themselves, use the final answer.
3. Pre-filled cells: both labelling models agreed. Check them; change any that are wrong.
   Yellow blank cells: the models disagreed (hover to see both answers). You must fill these.
4. If a turn's speaker tag is wrong, write its number in the 'speaker wrong' column (e.g. 3,5).
5. If you see a name, place or phone number still in the text, copy it exactly into 'identifier left'.
6. Save the file. Then tell Claude: it runs  python experiments/label_sheet.py read
"""


def make():
    registry = load_registry()
    choice = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
    calls = [json.loads(x) for x in CALLS.read_text(encoding="utf-8").split("\n") if x]
    pool = [c for c in calls if c["split"] == "test" and c.get("turns") and c.get("silver_raw")]
    rng = random.Random(SEED)
    by_region = {r: sorted((c for c in pool if c["region"] == r), key=lambda c: c["id"]) for r in ("BD", "Kolkata")}
    k_kol = round(N * len(by_region["Kolkata"]) / len(pool))  # keep the test split's country mix
    picked = rng.sample(by_region["BD"], N - k_kol) + rng.sample(by_region["Kolkata"], k_kol)
    wb = Workbook()
    ws = wb.active
    ws.title = "label"
    ws.append(FIXED + [f"{f}\n({registry[f]['en']})" for f in choice] + TAIL)
    dv = DataValidation(type="list", formula1='"' + ",".join(STATES) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    yellow = PatternFill("solid", fgColor="FFF2A8")
    for r, c in enumerate(picked, start=2):
        text = "\n".join(f"{i + 1} {t['speaker']}: {t['text']}" for i, t in enumerate(c["turns"]))
        ws.append([c["id"], c["region"], text])
        a, b = c["silver_raw"]["gpt-4.1-mini"], c["silver_raw"]["llama33"]
        for j, f in enumerate(choice, start=len(FIXED) + 1):
            cell = ws.cell(row=r, column=j)
            dv.add(cell)
            if a[f] == b[f]:
                cell.value = a[f]
            else:
                cell.fill = yellow
                cell.comment = Comment(f"gpt-4.1-mini: {a[f]}\nLlama 3.3: {b[f]}", "models")
        ws.cell(row=r, column=3).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 220
    ws.column_dimensions["C"].width = 90
    for cell in ws[1]:
        cell.font, cell.alignment = Font(bold=True), Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "D2"
    help_ws = wb.create_sheet("how to")
    for line in HELP.split("\n"):
        help_ws.append([line])
    help_ws.column_dimensions["A"].width = 110
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    wb.save(SHEET)
    disputed = sum(c["silver_raw"]["gpt-4.1-mini"][f] != c["silver_raw"]["llama33"][f] for c in picked for f in choice)
    print(f"{SHEET}: {len(picked)} calls ({N - k_kol} BD, {k_kol} Kolkata); {disputed} disputed cells to fill; "
          f"{len(picked) * len(choice) - disputed} pre-filled cells to check")


def read():
    registry = load_registry()
    choice = [f for f, d in registry.items() if d["answer_type"] == "choice3"]
    calls = {c["id"]: c for c in (json.loads(x) for x in CALLS.read_text(encoding="utf-8").split("\n") if x)}
    ws = load_workbook(SHEET)["label"]
    head = [str(c.value).split("\n")[0] for c in ws[1]]
    assert head[:3] == FIXED and head[3:3 + len(choice)] == choice, "sheet columns changed"
    out, problems, ids_left = [], [], 0
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row[0]:
            continue
        cid, vals = row[0], dict(zip(head, row))
        missing = [f for f in choice if vals[f] not in STATES]
        if missing:
            problems.append(f"{cid}: empty or invalid {missing}")
            continue
        turns = [dict(t) for t in calls[cid]["turns"]]
        flips = [int(x) for x in str(vals[TAIL[0]] or "").replace(" ", "").split(",") if x.isdigit()]
        for k in flips:
            turns[k - 1]["speaker"] = {"HW": "CG", "CG": "HW"}[turns[k - 1]["speaker"]]
        left = str(vals[TAIL[1]] or "").strip()
        if left:  # layer 6: remove what the PI found, here and in the shared file
            ids_left += 1
            for t in turns + calls[cid]["turns"]:
                t["text"] = t["text"].replace(left, "[পরিচয়]")
            calls[cid]["text"] = calls[cid]["text"].replace(left, "[পরিচয়]")
        out.append({"id": cid, "labels": {f: vals[f] for f in choice if vals[f] != "not_discussed"},
                    "turns": turns, "speaker_flips": flips, "notes": vals[TAIL[2]]})
    if problems:
        raise SystemExit("fix these cells first:\n" + "\n".join(problems))
    HUMAN.write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in out), encoding="utf-8")
    if ids_left:
        CALLS.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in calls.values()), encoding="utf-8")
    print(f"{HUMAN}: {len(out)} calls; speaker flips in {sum(bool(h['speaker_flips']) for h in out)}; "
          f"identifiers removed in {ids_left}")


if __name__ == "__main__":
    {"make": make, "read": read}[sys.argv[1]]()
