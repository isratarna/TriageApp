"""Download clinical guideline PDFs from official publishers only (T15, docs/PLAN_V2.md).

    python experiments/guidelines/fetch.py            # crawl SEEDS, write docs/guidelines/manifest.json
    python experiments/guidelines/fetch.py --check    # offline self-check of the URL rules

Allowed sites only (re-checked after every redirect), link depth <= 2, robots.txt obeyed, >= 3 s between requests,
generic user agent, PDFs only. The PDFs are git-ignored: cite them, do not redistribute.
Every URL that could not be fetched is listed in the manifest with the reason.
"""
import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import urllib.robotparser
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urldefrag, urljoin, urlsplit, urlunsplit

OUT = Path(__file__).resolve().parents[2] / "docs" / "guidelines"
AGENT = "guideline-fetcher/1.0"
DELAY, MAX_DEPTH, MAX_BYTES = 3.0, 2, 60_000_000
# host suffix -> (publisher, licence note)
SITES = {
    "dghs.gov.bd": ("DGHS Bangladesh", "no licence stated: cite, do not redistribute"),
    "dghs.portal.gov.bd": ("DGHS Bangladesh", "no licence stated: cite, do not redistribute"),
    "mohfw.gov.in": ("MoHFW India (incl. NCVBDC, NCDC)", "no licence checked: cite, do not redistribute"),
    "wbhealth.gov.in": ("West Bengal Health Department", "no licence checked: cite, do not redistribute"),
    "who.int": ("WHO", "per document (all rights reserved or CC BY-NC-SA 3.0 IGO): cite, do not redistribute"),
    "cdc.gov": ("CDC", "mostly US public domain; check the document"),
    "nice.org.uk": ("NICE", "NICE copyright: cite, do not redistribute"),
}
# DGHS keeps its site's files in this bucket; only its own folder is allowed.
DGHS_BUCKET = ("objectstorage.ap-dcc-gazipur-1.oraclecloud15.com",
               "/n/axvjbnqprylg/b/V2Ministry/o/office-dghs/")
_BD = f"https://{DGHS_BUCKET[0]}{DGHS_BUCKET[1]}"
SEEDS = [
    _BD + "2026/7/daee306a-6e29-43c2-9e7e-d605a3995d9e.pdf",
    _BD + "2024/12/9bef3ce862c94ba7a65a6f76eb252d35.pdf",
    "https://dghs.gov.bd/pages/miscellaneous-infos/national-guideline-for-the-management-of-measles-e2acni-6a88aa0c180aff5b5536fd3b",
    "https://dghs.portal.gov.bd/site/page/aeeaf167-50f2-454a-8937-92c5086486eb",
    "https://old.dghs.gov.bd/index.php/en/home/5431-revised-guideline-for-clinical-management-of-dengue",
    "http://nnhp.dghs.gov.bd/?page_id=49843",
    "https://ncvbdc.mohfw.gov.in/Doc/National%20Guidelines%20for%20Clinical%20Management%20of%20Dengue%20Fever%202023.pdf",
    "https://ncvbdc.mohfw.gov.in/index1.php?lang=1&level=1&sublinkid=5899&lid=3686",
    "https://ncdc.mohfw.gov.in/",
    "https://www.wbhealth.gov.in/",
    "https://www.who.int/publications/m/item/integrated-management-of-childhood-illness---chart-booklet-(march-2014)",
    "https://www.who.int/publications/i/item/9789241516365",
    "https://www.who.int/publications/i/item/9789241548045",
    "https://www.who.int/publications/i/item/9789240002869",
    "https://www.who.int/publications/i/item/9789240111110",
    "https://www.cdc.gov/dengue/hcp/clinical-signs/guidelines.html",
    "https://www.nice.org.uk/guidance/ng143/resources/fever-in-under-5s-assessment-and-initial-management-pdf-66141778137541",
]
# Links are followed only when the URL or the link text names our topic; otherwise depth 2 is the whole site.
TOPIC = re.compile(r"dengue|measles|rubella|imci|imnci|integrated.management|young.infant|sick.child|"
                   r"ডেঙ্গু|হাম|আইএমসিআই", re.I)
# Daily statistics and login pages match the topic but are not guidelines.
SKIP = re.compile(r"^https?://(dashboard|dhis2tracker)\.dghs\.gov\.bd/", re.I)
# Files from an earlier session (docs/guideline_sources.md), kept in OUT under these names; this script did not fetch them.
BY_HAND = {
    "imci_chartbook_2014.pdf": ("WHO", "https://cdn.who.int/media/docs/default-source/mca-documents/9789241506823_chartbook_eng.pdf",
                                "cdn.who.int refuses automated clients (robots.txt: HTTP 403)"),
    "iccm_chw_chart_2014.pdf": ("WHO and UNICEF", "https://www.childhealthtaskforce.org/sites/default/files/2019-06/Caring%20for%20Sick%20"
                                "Child%20in%20the%20Community%20CHW%20Chart%20Booklet%28WHO%2CUNICEF%2C2014%29.pdf",
                                "copy on a site that is not an official publisher: read, not cited in quotes.yaml"),
    "ccc_decision_logic.xlsx": ("WHO", "https://smart.who.int/dak-ccc/decision-logic.html", "spreadsheet, not a PDF: read, not cited in quotes.yaml"),
}
# On a seed that is a document's own page, its download links count even when their names say nothing (IRIS ids).
DOWNLOAD = re.compile(r"\.pdf\b|/bitstreams?/", re.I)


def site(url):
    """(publisher, licence note) of an allowed URL, else None."""
    u = urlsplit(url)
    host = (u.hostname or "").lower()
    if u.scheme not in ("http", "https"):
        return None
    if host == DGHS_BUCKET[0]:
        path = unquote(u.path)
        return SITES["dghs.gov.bd"] if path.startswith(DGHS_BUCKET[1]) and ".." not in path else None
    return next((v for s, v in SITES.items() if host == s or host.endswith("." + s)), None)


def clean(url):
    """No fragment; spaces and Bangla letters percent-encoded (existing escapes kept)."""
    u = urlsplit(urldefrag(url.strip())[0])
    return urlunsplit((u.scheme, u.netloc, quote(u.path, safe="/%:@!$&'()*+,;=~-._"),
                       quote(u.query, safe="/%:@!$&'()*+,;=~-._?"), ""))


class Refused(Exception):
    pass


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.found, self.href, self.text = [], None, ""

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href, self.text = dict(attrs).get("href"), dict(attrs).get("title") or ""

    def handle_data(self, data):
        self.text += data

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.found.append((self.href, self.text))
            self.href = None


class Fetcher:
    def __init__(self):
        self.last, self.robots = 0.0, {}
        outer = self

        class Redirects(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                newurl = clean(newurl)
                if not site(newurl):
                    raise Refused(f"redirects to a site that is not allowed: {urlsplit(newurl).hostname}")
                if not req.full_url.endswith("/robots.txt"):
                    outer.check_robots(newurl)
                outer.wait()
                return super().redirect_request(req, fp, code, msg, headers, newurl)
        self.opener = urllib.request.build_opener(Redirects)

    def wait(self):
        time.sleep(max(0.0, self.last + DELAY - time.monotonic()))
        self.last = time.monotonic()

    def open(self, url):
        self.wait()
        return self.opener.open(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60)

    def check_robots(self, url):
        u = urlsplit(url)
        root = f"{u.scheme}://{u.netloc}"
        if root not in self.robots:
            rp, why = urllib.robotparser.RobotFileParser(), "robots.txt does not allow it"
            try:
                with self.open(root + "/robots.txt") as r:
                    rp.parse(r.read(1_000_000).decode("utf-8", "replace").splitlines())
            except urllib.error.HTTPError as e:
                if 400 <= e.code < 500 and e.code not in (401, 403, 429):
                    rp.parse([])  # no robots.txt: everything is allowed
                else:
                    rp.disallow_all, why = True, f"site refuses automated clients (robots.txt: HTTP {e.code})"
            except (OSError, Refused) as e:
                rp.disallow_all, why = True, f"site unreachable, robots.txt not read ({e})"
            # RFC 9309 matches the whole product name; robotparser matches substrings, so a group for the crawler
            # "Fetch" (iris.who.int) would be applied to "guideline-fetcher" in place of the "*" group.
            rp.entries = [e for e in rp.entries if AGENT.split("/")[0] in [a.lower() for a in e.useragents]]
            self.robots[root] = rp, why
        rp, why = self.robots[root]
        if not rp.can_fetch(AGENT, url):
            raise Refused(why)

    def get(self, url):
        """(final URL, content type, body) of an allowed page or PDF."""
        if not site(url):
            raise Refused("site not allowed")
        self.check_robots(url)
        with self.open(url) as r:
            body = r.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise Refused(f"larger than {MAX_BYTES} bytes")
            return r.geturl(), r.headers.get_content_type(), body


def crawl(max_pages):
    OUT.mkdir(parents=True, exist_ok=True)
    f, files, failed = Fetcher(), {}, []
    queue, seen = [(clean(u), 0, None) for u in SEEDS], set()
    by_hand = []
    for name, (publisher, url, why) in BY_HAND.items():
        if (OUT / name).exists():
            body = (OUT / name).read_bytes()
            by_hand.append({"file": name, "publisher": publisher, "url": url, "note": why, "recorded": date.today().isoformat(),
                            "sha256": hashlib.sha256(body).hexdigest(), "size": len(body), "licence": "cite, do not redistribute"})

    def save():  # also between pages, so a stopped crawl keeps its record
        manifest = {"user_agent": AGENT, "files": sorted(files.values(), key=lambda x: (x["publisher"], x["file"])),
                    "by_hand": by_hand, "failed": failed, "not_visited": sorted({u for u, _, _ in queue} - seen)}
        (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    while queue and len(seen) < max_pages:
        url, depth, parent = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        try:
            final, kind, body = f.get(url)
        except (Refused, OSError, ValueError) as e:
            failed.append({"url": url, "found_on": parent, "reason": f"{type(e).__name__}: {e}"})
            print("x", url, e, flush=True)
            continue
        if body[:1024].lstrip().startswith(b"%PDF"):
            sha = hashlib.sha256(body).hexdigest()
            publisher, licence = site(final)
            stem = re.sub(r"[^A-Za-z0-9]+", "-", unquote(urlsplit(final).path).rsplit("/", 1)[-1].removesuffix(".pdf"))
            name = f"{stem.strip('-')[:70] or 'guideline'}-{sha[:8]}.pdf"
            if sha not in files:
                (OUT / name).write_bytes(body)
                files[sha] = {"file": name, "publisher": publisher, "url": url, "final_url": final, "found_on": parent,
                              "fetched": date.today().isoformat(), "sha256": sha, "size": len(body), "licence": licence}
            print("PDF", name, len(body), flush=True)
        elif kind == "text/html" and depth < MAX_DEPTH:
            p = Links()
            p.feed(body.decode("utf-8", "replace"))
            document_page = depth == 0 and urlsplit(url).path not in ("", "/")
            for href, text in p.found:
                try:
                    link = clean(urljoin(final, href))
                except ValueError:
                    continue
                if site(link) and not SKIP.search(link) and (TOPIC.search(unquote(link) + " " + text) or document_page and DOWNLOAD.search(link)):
                    queue.append((link, depth + 1, final))
            print(f"page (depth {depth})", final, flush=True)
        save()
    save()
    print(f"{len(files)} PDFs, {len(failed)} failed, {len(seen)} pages visited")


def check():
    ok = ["https://www.who.int/x", "https://iris.who.int/a.pdf", "http://nnhp.dghs.gov.bd/?page_id=1", _BD + "a.pdf"]
    bad = ["https://who.int.evil.com/x", "https://notwho.int/x", "file:///etc/passwd", "ftp://who.int/a",
           f"https://{DGHS_BUCKET[0]}/n/other/b/x.pdf", _BD + "../other/x.pdf", _BD + "%2e%2e/other/x.pdf",
           "https://who.int@evil.com/x"]
    assert all(site(u) for u in ok) and not any(site(u) for u in bad)
    assert clean("https://who.int/a b%20c.pdf#p=2") == "https://who.int/a%20b%20c.pdf"
    assert all(site(u) for u in SEEDS)
    f = Fetcher()
    f.open = lambda url: io.BytesIO(b"User-agent: *\nAllow: /doc\nDisallow: /\n\nUser-agent: Fetch\nDisallow: /\n")
    f.check_robots("https://iris.who.int/doc/1")
    try:
        f.check_robots("https://iris.who.int/private")
    except Refused:
        pass
    else:
        raise AssertionError("robots.txt not obeyed")
    print("ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--max-pages", type=int, default=150)
    a = ap.parse_args()
    check() if a.check else crawl(a.max_pages)
