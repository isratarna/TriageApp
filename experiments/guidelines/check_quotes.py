"""Check that every quote in quotes.yaml is on its PDF page, word for word (T15). Needs `pdftotext` and the PDFs.

    python experiments/guidelines/check_quotes.py

Only line breaks and spaces are ignored. Pages are read one at a time: form feeds also occur inside the text of some
PDFs, so splitting a whole document on them gives wrong page numbers.
"""
import functools
import re
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PDFS = HERE.parents[1] / "docs" / "guidelines"


def squash(s):
    return re.sub(r"\s+", "", s)


@functools.cache
def page_text(file, page):
    r = subprocess.run(["pdftotext", "-raw", "-enc", "UTF-8", "-f", str(page), "-l", str(page), str(PDFS / file), "-"],
                       capture_output=True, check=True)
    return squash(r.stdout.decode("utf-8"))


def problems(data, rule_ids):
    out = [f"{r}: no source" for r in rule_ids if not data["rules"].get(r)]
    for rule, sources in data["rules"].items():
        for s in sources:
            doc = data["documents"][s["doc"]]
            out += [f"{rule}: not on page {s['page']} of {s['doc']}: {q!r}"
                    for q in s["quotes"] if squash(q) not in page_text(doc["file"], s["page"])]
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    quotes = yaml.safe_load((HERE / "quotes.yaml").read_text(encoding="utf-8"))
    rules = yaml.safe_load((HERE.parents[1] / "configs" / "rules.yaml").read_text(encoding="utf-8"))
    bad = problems(quotes, [r["id"] for k in ("isolate_rules", "urgency_rules") for r in rules[k]])
    print("\n".join(bad) or f"ok: {sum(len(s['quotes']) for v in quotes['rules'].values() for s in v)} quotes found")
    sys.exit(bool(bad))
