"""Build docs/guidelines/review/index.html (git-ignored): each quote of quotes.yaml beside its PDF page, highlighted,
for a person to confirm. Needs the PDFs and `pip install pypdfium2 pillow`.

    python experiments/guidelines/build_review.py

Answers are keyed q01, q02, ... in the order of quotes.yaml: while answers are out, add quotes only at the end.
"""
import html
import re
import sys
from pathlib import Path

import pypdfium2 as pdfium
from PIL import ImageDraw
import yaml
R = Path(__file__).resolve().parents[2]
G, OUT = R / "docs/guidelines", R / "docs/guidelines/review"
OUT.mkdir(exist_ok=True)
Q = yaml.safe_load((R / "experiments/guidelines/quotes.yaml").read_text(encoding="utf-8"))
rules = yaml.safe_load((R / "configs/rules.yaml").read_text(encoding="utf-8"))
RULE = {r["id"]: r for k in ("isolate_rules", "urgency_rules") for r in rules[k]}
SCALE, misses = 1.9, []

def squash(s): return re.sub(r"[-\s￾­\x02]+", "", s)

def render(file, page, quotes, name):
    pg = pdfium.PdfDocument(G / file)[page - 1]
    tp = pg.get_textpage(); n = tp.count_chars(); t = [tp.get_text_range(i, 1) for i in range(n)]
    keep = [i for i, c in enumerate(t) if squash(c)]
    flat = "".join(squash(t[i])[:1] for i in keep)
    im = pg.render(scale=SCALE).to_pil().convert("RGB"); d = ImageDraw.Draw(im, "RGBA"); H = pg.get_height(); ys = []; pos = 0
    for q in quotes:
        sq = squash(q); at = flat.find(sq, pos)
        if at < 0: at = flat.find(sq)
        pos = max(at, 0)
        if at < 0:
            at = flat.replace("-", "").find(sq.replace("-", "")); misses.append((file, page, q, at))
            if at < 0: continue
        for i in keep[at:at + len(sq)]:
            l, b, r, u = tp.get_charbox(i)
            d.rectangle([l * SCALE - 1, (H - u) * SCALE - 2, r * SCALE + 1, (H - b) * SCALE + 2], fill=(255, 214, 0, 90))
            ys += [(H - u) * SCALE, (H - b) * SCALE]
    im.save(OUT / name, optimize=True)
    return bool(ys)

def when(r): return " and ".join(f"{k} {v if isinstance(v, str) else ' '.join(f'{a} {b}' for a, b in v.items())}" for k, v in r["when"].items()) + " → " + r.get("then", "isolate")

seen, cards = {}, []
for rid, sources in Q["rules"].items():
    for s in sources:
        key = (s["doc"], s["page"], tuple(s["quotes"]))
        seen.setdefault(key, []).append(rid)
for n, ((doc, page, quotes), rids) in enumerate(seen.items(), 1):
    d = Q["documents"][doc]; png = f"q{n:02}.png"
    hit = render(d["file"], page, quotes, png)
    off = d["printed_offset"]; printed = f", printed page {page - off}" if off is not None else ""
    cards.append(f"""<section class="card" data-id="q{n:02}"><div class="txt"><h2>{n}. {html.escape(d['publisher'])}</h2>
<p>{html.escape(d['title'])}, {html.escape(d['edition'])}. <b>PDF page {page}</b>{printed}. <a href="../{d['file']}#page={page}" target="_blank">Open the PDF here</a></p>
<p class="use">Used for: {'; '.join(html.escape(f'{r} ({when(RULE[r])})') for r in rids)}</p>
{''.join(f'<blockquote>{html.escape(q)}</blockquote>' for q in quotes)}
<fieldset><legend>Is the quote exactly what the page says?</legend><label><input type="radio" name="q{n:02}" value="yes"> Yes</label><label><input type="radio" name="q{n:02}" value="no"> No</label>
<input class="note" type="text" placeholder="If no: the right words" aria-label="Correction"></fieldset></div>
<a href="{png}" target="_blank"><img loading="lazy" src="{png}" alt="Page {page}, quote highlighted{'' if hit else ' (highlight missing)'}"></a></section>""")
conf = "".join(f"""<section class="card q" data-id="{c['rules'][0]}"><div class="txt"><h2>{c['rules'][0]}{' (now ' + c['now'] + ')' if c['now'] else ''}</h2><p>{html.escape(c['question'])}</p>
<input class="note" type="text" placeholder="A's pick" aria-label="Pick for {c['rules'][0]}"></div></section>""" for c in Q["conflicts"])
page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Check the guideline quotes</title><style>
*{box-sizing:border-box}:root{color-scheme:light dark}body{font:16px/1.5 system-ui,sans-serif;max-width:1250px;margin:0 auto;padding:24px 20px 90px}
.card{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:22px;border-top:1px solid #8886;padding:22px 0}.card.q{grid-template-columns:1fr}
h1{font-size:1.5rem}h2{font-size:1.05rem;margin:0 0 4px}p{margin:4px 0}.use{font-size:.88rem;opacity:.8}blockquote{margin:10px 0;padding:6px 12px;background:#ffd60033;border-radius:6px}
img{width:100%;border:1px solid #8886;border-radius:6px}fieldset{border:1px solid #8886;border-radius:8px;margin-top:14px;display:flex;gap:16px;flex-wrap:wrap;align-items:center}
.note{flex:1;min-width:220px;padding:7px 9px;font:inherit;width:100%}label{cursor:pointer}footer{position:fixed;inset:auto 0 0;background:Canvas;border-top:1px solid #8886;padding:12px 20px;display:flex;gap:16px;align-items:center;justify-content:center}
button{font:inherit;padding:8px 16px}@media(max-width:800px){.card{grid-template-columns:1fr}}</style>
<h1>Check the guideline quotes</h1><p>For each item, compare the yellow quote with the highlighted page and answer yes or no. Click a page to enlarge it. At the end press "Copy my answers" and paste them into the chat. Answers are kept in this browser.</p>
""" + "".join(cards) + """<h1>For A: where the sources disagree</h1><p>Please ask A to pick. Leave blank what A has not decided.</p>""" + conf + """
<footer><span id="n"></span><button id="c">Copy my answers</button></footer><script>
const K="t15-quotes",A=JSON.parse(localStorage.getItem(K)||"{}"),C=[...document.querySelectorAll(".card")],N=C.filter(c=>!c.matches(".q")).length;
const show=()=>{localStorage.setItem(K,JSON.stringify(A));n.textContent=Object.values(A).filter(x=>x.v).length+" of "+N+" quotes checked"};
for(const c of C){const id=c.dataset.id,a=A[id]??={};for(const r of c.querySelectorAll("[type=radio]")){r.checked=a.v===r.value;r.onchange=()=>{a.v=r.value;show()}}const t=c.querySelector(".note");t.value=a.t||"";t.oninput=()=>{a.t=t.value;show()}}
document.getElementById("c").onclick=async e=>{const s=C.map(c=>{const a=A[c.dataset.id];return c.dataset.id+": "+[a.v,a.t].filter(Boolean).join(" - ")}).filter(x=>!x.endsWith(": ")).join("\\n");await navigator.clipboard.writeText(s);e.target.textContent="Copied"};show()</script></html>"""
(OUT / "index.html").write_text(page, encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print(len(cards), "quotes,", len(Q["conflicts"]), "conflicts; highlight misses:"); [print(" ", m) for m in misses]
