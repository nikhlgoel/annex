"""Assemble site/book/src/*.html into site/book/index.html.

Each source file starts with ``<!-- chapter: N | Title -->`` and holds one or more
``<section class="page" data-title="...">`` blocks. This script adds the cover,
colophon, generated contents, chapter openers and back cover, pads to an even page
count, and numbers every page.
"""

from __future__ import annotations

import fnmatch
import hashlib
import html
import subprocess
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "site" / "book"
SRC = ROOT / "src"
TITLE = "ANNEX"
SUBTITLE = "The Book"
TOC_PER_PAGE = 21
PAGE_RE = re.compile(r'<section class="page(?P<attrs>[^>]*)>(?P<body>.*?)</section>', re.S)
TITLE_RE = re.compile(r'data-title="([^"]*)"')
CHAPTER_RE = re.compile(r"<!--\s*chapter:\s*(\d+)\s*\|\s*(.+?)\s*-->")
INCLUDE_RE = re.compile(r"<!--\s*include:\s*(\S+)\s*-->")  # charts drawn by scripts/book_charts.py

MARK = (
    '<svg class="mark" viewBox="0 0 120 120" fill="none" stroke-linecap="round">'
    '<circle cx="60" cy="60" r="54" stroke="#9cc3c0" stroke-opacity=".28" stroke-width=".8"/>'
    '<circle cx="60" cy="60" r="34" stroke="#9cc3c0" stroke-opacity=".2" stroke-width=".8"/>'
    '<g stroke="#9cc3c0" stroke-opacity=".55" stroke-width=".9">'
    '<path d="M60 6 30 24 12 60 30 96 60 114 90 96 108 60 90 24Z" stroke-opacity=".18"/>'
    '<path d="M60 6 60 60M30 24 60 60M12 60 60 60M30 96 60 60M90 96 60 60M108 60 60 60M90 24 60 60"/>'
    '<path d="M60 60 76 38M60 60 44 80" stroke="#d4b483" stroke-opacity=".9"/></g>'
    '<g fill="#0a1f26" stroke="#9cc3c0" stroke-width="1.1">'
    '<circle cx="60" cy="6" r="2.6"/><circle cx="30" cy="24" r="2.6"/><circle cx="12" cy="60" r="2.6"/>'
    '<circle cx="30" cy="96" r="2.6"/><circle cx="60" cy="114" r="2.6"/><circle cx="90" cy="96" r="2.6"/>'
    '<circle cx="108" cy="60" r="2.6"/><circle cx="90" cy="24" r="2.6"/>'
    '<circle cx="76" cy="38" r="3" stroke="#d4b483"/><circle cx="44" cy="80" r="3" stroke="#d4b483"/></g>'
    '<circle cx="60" cy="60" r="5.5" fill="#d4b483"/><circle cx="60" cy="60" r="10" stroke="#d4b483" stroke-opacity=".5" stroke-width=".9"/>'
    "</svg>"
)


REPO = ROOT.parent.parent
PATH_RE = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)*[\w*.-]+\.(?:jsonl|json|txt|md|py))(?![\w])")
REFS_RE = re.compile(r"\s+(R\d+(?:\s*[,–-]\s*R?\d+)*)")
SRC_CAP = 60_000
_files: list[str] | None = None
SOURCES: dict[str, dict] = {}  # id -> {"title", "path", "text"}


def repo_files() -> list[str]:
    global _files
    if _files is None:
        out = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True, check=True).stdout
        _files = [f for f in out.splitlines() if not f.startswith("site/book/")]
    return _files


def resolve(token: str) -> list[str]:
    """Find the repository file(s) a shorthand such as ``proofscan/a4-scale-results.json`` names."""
    files = repo_files()
    if "*" in token:
        return sorted(f for f in files if fnmatch.fnmatch(f, token) or fnmatch.fnmatch(f, "*/" + token))
    hits = [f for f in files if f == token or f.endswith("/" + token)]
    if len(hits) > 1:
        pref = [f for f in hits if f.startswith(("benchmarks/experiments/", "docs/framework/"))]
        hits = pref or hits
    return sorted(hits)[:1]


def results_sections(text: str, refs: str) -> str:
    nums: set[int] = set()
    parts = re.split(r"\s*,\s*", refs)
    for p in parts:
        m = re.fullmatch(r"R?(\d+)\s*[–-]\s*R?(\d+)", p.strip())
        if m:
            nums.update(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            nums.add(int(re.sub(r"\D", "", p)))
    lines = text.splitlines()
    out: list[str] = []
    keep = False
    for ln in lines:
        h = re.match(r"^#{1,2} (R(\d+)\b|\S)", ln)
        if h and ln.startswith("#"):
            keep = bool(h.group(2)) and int(h.group(2)) in nums
        if keep:
            out.append(ln)
    if not out:
        sys.exit(f"RESULTS.md has no section for {refs}")
    return "\n".join(out)


def pretty(path: str, refs: str = "") -> str:
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("*", "").strip("-_")
    if path.endswith("RESULTS.md"):
        return "Results log" + (f", {refs}" if refs else "")
    if path.startswith("tests/"):
        return "Test: " + re.sub(r"^test_", "", stem).replace("_", " ")
    if path.startswith("src/"):
        return "Code: " + stem.replace("_", " ")
    name = re.sub(r"[-_]+", " ", stem)
    return name[:1].upper() + name[1:]


def add_source(paths: list[str], refs: str) -> str:
    ids = []
    for p in paths:
        text = (REPO / p).read_text(encoding="utf-8", errors="replace")
        if refs and p.endswith("RESULTS.md"):
            text = results_sections(text, refs)
        if len(text) > SRC_CAP:
            text = text[:SRC_CAP] + f"\n\n[... cut here: {len(text) - SRC_CAP:,} more characters in the repository file]"
        sid = f"s{len(SOURCES)}"
        SOURCES[sid] = {"path": p + (f" ({refs})" if refs else ""), "text": text}
        ids.append(sid)
    return " ".join(ids)


def link_sources(body: str) -> str:
    def para(m: re.Match) -> str:
        text = m.group(2)
        out, pos = [], 0
        for pm in PATH_RE.finditer(text):
            paths = resolve(pm.group(1))
            if not paths:
                sys.exit(f"source not found in the repository: {pm.group(1)}")
            end = pm.end()
            refs = ""
            if paths[0].endswith("RESULTS.md"):
                rm = REFS_RE.match(text, end)
                if rm:
                    refs, end = rm.group(1), rm.end()
            label = pretty(paths[0] if len(paths) == 1 else pm.group(1), refs)
            out.append(text[pos : pm.start()])
            out.append(f'<a class="src" href="#" data-src="{add_source(paths, refs)}">{html.escape(label)}</a>')
            pos = end
        out.append(text[pos:])
        return m.group(1) + "".join(out) + "</p>"

    return re.sub(r'(<p class="kicker">Sources?: )(.*?)</p>', para, body)


def page(cls: str, inner: str, *, title: str = "", chapter: str = "", foot: bool = True) -> dict:
    return {"cls": cls, "inner": inner, "title": title, "chapter": chapter, "foot": foot}


def load_chapters() -> list[dict]:
    chapters = []
    for path in sorted(SRC.glob("*.html")):
        text = path.read_text(encoding="utf-8")
        text = INCLUDE_RE.sub(lambda im: (SRC / im.group(1)).read_text(encoding="utf-8"), text)
        m = CHAPTER_RE.search(text)
        if not m:
            sys.exit(f"{path.name}: missing '<!-- chapter: N | Title -->' header")
        pages = []
        for pm in PAGE_RE.finditer(text):
            attrs = pm.group("attrs")
            tm = TITLE_RE.search(attrs)
            cls = "opener" if "opener" in attrs else ""
            pages.append(page(cls, link_sources(pm.group("body")), title=tm.group(1) if tm else ""))
        if not pages:
            sys.exit(f"{path.name}: no pages found")
        chapters.append({"num": m.group(1), "title": m.group(2), "pages": pages})
    return chapters


def layout(chapters: list[dict]) -> tuple[list[dict], int, int]:
    n_entries = sum(1 + sum(1 for p in c["pages"] if p["title"] and "opener" not in p["cls"]) for c in chapters)
    toc_pages = max(1, -(-n_entries // TOC_PER_PAGE))
    pages: list[dict] = [
        page("cover", "", foot=False),
        page("colophon", "", foot=False),
    ]
    toc_start = len(pages)
    pages += [page("contents", "", title="Contents") for _ in range(toc_pages)]
    if len(pages) % 2:
        pages.append(page("blank", "", foot=False))
    for ch in chapters:
        ch_label = f"{ch['num']}. {ch['title']}"
        for i, p in enumerate(ch["pages"]):
            if i == 0:
                if len(pages) % 2:  # chapters open on a right-hand page
                    pages.append(page("blank", "", foot=False))
                p["cls"] = "opener"
            p["chapter"] = ch_label
            p["ch"] = ch
            pages.append(p)
    if len(pages) % 2 == 0:  # the back cover must land on a left-hand page
        pages.append(page("blank", "", foot=False))
    pages.append(page("back-cover", "", foot=False))
    if len(pages) % 2:
        sys.exit("internal: odd page count")
    return pages, toc_start, toc_pages


def toc_entries(pages: list[dict], chapters: list[dict]) -> list[tuple[str, str, int]]:
    out = []
    for ch in chapters:
        first = next(i for i, p in enumerate(pages) if p.get("ch") is ch)
        out.append(("ch", f"{ch['num']}. {ch['title']}", first))
        for i, p in enumerate(pages):
            if p.get("ch") is ch and p["title"] and p["cls"] != "opener":
                out.append(("pg", p["title"], i))
    return out


def _in(pages: list[dict], ch: dict, n: int) -> bool:
    return pages[n].get("ch") is ch


def render_page(i: int, p: dict, entries, toc_start: int, toc_pages: int, total_chapters: int) -> str:
    cls = p["cls"]
    foot = ""
    if p["foot"]:
        label = p["chapter"] or TITLE
        foot = f'<div class="foot"><span>{html.escape(label)}</span><span>{i}</span></div>'
    attrs = f'class="page {cls}{"" if p["foot"] else " nofoot"}" data-page="{i}"'
    if cls == "cover":
        inner = (
            f'<div class="top">{MARK}<span class="kicker">Vector search, from first principles</span></div>'
            f'<div class="mid"><h1>{TITLE}</h1><hr><p class="tag">{SUBTITLE}: how it works, how it was built, '
            "what went wrong, and what it measured.</p></div>"
            '<div class="meta"><span>nikhlgoel / annex</span><span>Python · Rust · static site</span></div>'
        )
    elif cls == "colophon":
        inner = (
            "<h3>About this book</h3>"
            "<p>This is the working notebook of the ANNEX project, written alongside the code. "
            "Every number in it comes from a file in <code>benchmarks/</code> or <code>logs/</code>; "
            "every claim about behaviour is backed by a test.</p>"
            "<p>Drag a page to turn it, click its right or left half, use the arrow keys, or jump from the "
            "contents drawer, which also searches every page. A link ending <code>#p12</code> opens page 12.</p>"
            '<p class="note">Chapters are added as the work they describe is done. Where a page describes a '
            "design that is not built yet, it says so on that page.</p>"
        )
    elif cls == "contents":
        idx = i - toc_start
        chunk = entries[idx * TOC_PER_PAGE : (idx + 1) * TOC_PER_PAGE]
        rows = "".join(
            f'<li class="{k}"><a href="#p{n}" data-go="{n}"><span>{html.escape(t)}</span>'
            f'<span class="dots"></span><span class="n">{n}</span></a></li>'
            for k, t, n in chunk
        )
        head = "<h1>Contents</h1>" if idx == 0 else "<h2>Contents (continued)</h2>"
        inner = f'{head}<ul class="toclist">{rows}</ul>'
    elif cls == "back-cover":
        inner = f"<div>{MARK}<p>{TITLE}<br><span>{total_chapters} chapters so far</span></p></div>"
    elif cls == "blank":
        inner = ""
    elif cls == "opener":
        ch = p["ch"]
        inner = f'<div class="num">{ch["num"]}</div><div class="kicker">Chapter {ch["num"]}</div>' + p["inner"]
    else:
        inner = p["inner"]
    return f"<section {attrs}>{inner}{foot}</section>"


def icon(path: str) -> str:
    return f'<svg viewBox="0 0 24 24" aria-hidden="true">{path}</svg>'


I_LIST = icon('<path d="M4 6h16M4 12h10M4 18h16"/>')
I_PREV = icon('<path d="m14 6-6 6 6 6"/>')
I_NEXT = icon('<path d="m10 6 6 6-6 6"/>')
I_FULL = icon('<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>')
I_SUN = '<svg class="sun" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/></svg>'
I_MOON = '<svg class="moon" viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.2A8.2 8.2 0 0 1 9.8 4a8.2 8.2 0 1 0 10.2 10.2z"/></svg>'
I_GLOBE = icon('<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.6 2.6 3.9 5.6 3.9 9s-1.3 6.4-3.9 9c-2.6-2.6-3.9-5.6-3.9-9S9.4 5.6 12 3z"/>')
I_GH = '<svg viewBox="0 0 24 24" aria-hidden="true" class="gh"><path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.1.79-.25.79-.56v-2c-3.2.7-3.87-1.37-3.87-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.03 1.76 2.69 1.25 3.35.96.1-.74.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.28 1.18-3.09-.12-.29-.51-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.18 1.83 1.18 3.09 0 4.42-2.69 5.39-5.25 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z"/></svg>'
I_HELP = icon('<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.4-1 .9-1 1.7M12 17h.01"/>')

# The page is not for search engines or archives: robots meta, no referrer, no external requests (fonts are local).
SHELL = (
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="robots" content="noindex, nofollow, noarchive, nosnippet, noimageindex">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self' 'unsafe-inline'; script-src 'self'; font-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'">
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#e4ddcb">
<title>ANNEX: The Book</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%230b2229'/%3E%3Cpath d='M16 5 6 11v10l10 6 10-6V11Z' fill='none' stroke='%239cc3c0' stroke-width='1.4'/%3E%3Ccircle cx='16' cy='16' r='3.2' fill='%23d4b483'/%3E%3C/svg%3E">
<link rel="stylesheet" href="fonts/fonts.css">
<link rel="stylesheet" href="book.css">
</head>
<body>
<div id="wordmark" aria-hidden="true">ANNEX<i></i>the book</div>
<main id="stage" aria-label="Book"><div id="book"><div id="spread">
  <div class="slot empty" id="slot-l"><div class="shade" id="sh-l"></div></div>
  <div class="slot empty" id="slot-r"><div class="shade" id="sh-r"></div></div>
  <div id="leaf" hidden>
    <div class="face" id="f-front"><div class="shade" id="sh-f"></div></div>
    <div class="face" id="f-back"><div class="shade" id="sh-b"></div></div>
  </div>
</div></div></main>
<nav id="dock" aria-label="Book controls">
  <button id="toc" title="Contents and search (c or /)" aria-label="Contents and search" aria-expanded="false">"""
    + I_LIST
    + """</button>
  <span class="sep opt"></span>
  <button id="prev" title="Previous spread (left arrow)" aria-label="Previous">"""
    + I_PREV
    + """</button>
  <div id="mid">
    <div id="meta"><span id="where"></span><span id="plabel">cover</span></div>
    <div class="track"><div id="ticks"></div><input id="scrub" type="range" min="0" max="{spreads}" value="0" step="1" aria-label="Position in the book"></div>
  </div>
  <button id="next" title="Next spread (right arrow)" aria-label="Next">"""
    + I_NEXT
    + """</button>
  <span class="sep opt"></span>
  <a class="btn opt" href="https://nikhlgoel.github.io/annex/" target="_blank" rel="noopener noreferrer" title="ANNEX project site" aria-label="ANNEX project site">"""
    + I_GLOBE
    + """</a>
  <a class="btn opt" href="https://github.com/nikhlgoel/annex" target="_blank" rel="noopener noreferrer" title="Source on GitHub" aria-label="Source on GitHub">"""
    + I_GH
    + """</a>
  <button id="theme" title="Day or night (t)" aria-label="Switch between day and night" aria-pressed="false">"""
    + I_SUN
    + I_MOON
    + """</button>
  <button id="fs" class="opt" title="Full screen (f)" aria-label="Full screen">"""
    + I_FULL
    + """</button>
  <button id="help" class="opt" title="Keys and gestures (?)" aria-label="Help">"""
    + I_HELP
    + """</button>
</nav>
<div id="scrim"></div>
<aside id="drawer" aria-label="Contents and search">
  <header><h2>Contents</h2><button id="close" aria-label="Close">&times;</button></header>
  <div class="brandrow"><span class="brand">ANNEX</span><span class="links">
    <a href="https://nikhlgoel.github.io/annex/" target="_blank" rel="noopener noreferrer">"""
    + I_GLOBE
    + """Project site</a>
    <a href="https://github.com/nikhlgoel/annex" target="_blank" rel="noopener noreferrer">"""
    + I_GH
    + """Repository</a></span></div>
  <input id="search" type="search" placeholder="Search every page" autocomplete="off" spellcheck="false" aria-label="Search the book">
  <div class="scroll"><ul id="chapters"></ul><div id="results"></div></div>
</aside>
<div id="helpbox"><div>
  <b>drag a page</b> turn it, let go to throw it<br>
  <b>click a page</b> right half forward, left half back<br>
  <b>on a phone</b> swipe sideways; scroll up and down<br>
  <b>t</b> day or night<br>
  <b>&larr; &rarr; space</b> one spread at a time<br>
  <b>Home End</b> first or last page<br>
  <b>c or /</b> contents, or search<br>
  <b>f</b> full screen &nbsp; <b>?</b> this card
</div></div>
<div id="srcbox" aria-hidden="true"><div class="card" role="dialog" aria-modal="true" aria-labelledby="srctitle">
  <header><div><h3 id="srctitle"></h3><span id="srcpath"></span></div><button id="srcclose" aria-label="Close">&times;</button></header>
  <pre id="srctext" tabindex="0"></pre>
</div></div>
<script type="application/json" id="toc-data">{toc}</script>
<script type="application/json" id="src-data">{sources}</script>
<div id="pages" hidden>
{pages}
</div>
<script src="book.js" defer></script>
</body>
</html>
"""
)


def main() -> None:
    chapters = load_chapters()
    pages, toc_start, toc_pages = layout(chapters)
    entries = toc_entries(pages, chapters)
    body = "\n".join(render_page(i, p, entries, toc_start, toc_pages, len(chapters)) for i, p in enumerate(pages))
    toc = []
    for ch in chapters:
        first = next(i for i, p in enumerate(pages) if p.get("ch") is ch)
        subs = [{"title": t, "page": n} for k, t, n in entries if k == "pg" and _in(pages, ch, n)]
        toc.append({"num": int(ch["num"]), "title": ch["title"], "page": first, "pages": subs})
    toc_json = json.dumps(toc, ensure_ascii=False).replace("</", "<\\/")
    out = ROOT / "index.html"
    shell = SHELL
    for name in ("book.css", "book.js"):  # a changed file gets a new URL, so no browser keeps serving the old one
        digest = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()[:8]
        shell = shell.replace(f'"{name}"', f'"{name}?v={digest}"')
    out.write_text(
        shell.replace("{toc}", toc_json).replace("{spreads}", str(len(pages) // 2)).replace("{pages}", body)
        .replace("{sources}", json.dumps(SOURCES, ensure_ascii=False).replace("</", "<\\/")),
        encoding="utf-8",
    )
    print(f"{out.relative_to(ROOT.parent.parent)}: {len(pages)} pages, {len(chapters)} chapters")


if __name__ == "__main__":
    main()
