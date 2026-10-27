"""Assemble site/book/src/*.html into site/book/index.html.

Each source file starts with ``<!-- chapter: N | Title -->`` and holds one or more
``<section class="page" data-title="...">`` blocks. This script adds the cover,
colophon, generated contents, chapter openers and back cover, pads to an even page
count, and numbers every page.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "site" / "book"
SRC = ROOT / "src"
TITLE = "ANNEX"
SUBTITLE = "The Book"
TOC_PER_PAGE = 24
PAGE_RE = re.compile(r'<section class="page(?P<attrs>[^>]*)>(?P<body>.*?)</section>', re.S)
TITLE_RE = re.compile(r'data-title="([^"]*)"')
CHAPTER_RE = re.compile(r"<!--\s*chapter:\s*(\d+)\s*\|\s*(.+?)\s*-->")

COMPASS = (
    '<svg class="rose" viewBox="0 0 100 100" fill="none" stroke="#7fd1c8" stroke-width="2">'
    '<circle cx="50" cy="50" r="44"/><circle cx="50" cy="50" r="30" opacity=".5"/>'
    '<path d="M50 6 58 50 50 94 42 50Z" fill="#7fd1c8" fill-opacity=".25"/>'
    '<path d="M6 50 50 42 94 50 50 58Z" opacity=".6"/></svg>'
)


def page(cls: str, inner: str, *, title: str = "", chapter: str = "", foot: bool = True) -> dict:
    return {"cls": cls, "inner": inner, "title": title, "chapter": chapter, "foot": foot}


def load_chapters() -> list[dict]:
    chapters = []
    for path in sorted(SRC.glob("*.html")):
        text = path.read_text(encoding="utf-8")
        m = CHAPTER_RE.search(text)
        if not m:
            sys.exit(f"{path.name}: missing '<!-- chapter: N | Title -->' header")
        pages = []
        for pm in PAGE_RE.finditer(text):
            attrs = pm.group("attrs")
            tm = TITLE_RE.search(attrs)
            cls = "opener" if "opener" in attrs else ""
            pages.append(page(cls, pm.group("body"), title=tm.group(1) if tm else ""))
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


def render_page(i: int, p: dict, entries, toc_start: int, toc_pages: int, total_chapters: int) -> str:
    cls = p["cls"]
    foot = ""
    if p["foot"]:
        label = p["chapter"] or TITLE
        foot = f'<div class="foot"><span>{html.escape(label)}</span><span>{i}</span></div>'
    attrs = f'class="page {cls}{"" if p["foot"] else " nofoot"}" data-page="{i}"'
    if cls == "cover":
        inner = (
            f'{COMPASS}<div><div class="kicker" style="color:#7fd1c8">A vector database, from first principles</div>'
            f"<h1>{TITLE}</h1><p class=\"tag\">{SUBTITLE}: how it works, how it was built, what went wrong, and what it measured.</p></div>"
            '<div class="meta">nikhlgoel / pythonPJ<br>Python · Rust · static site</div>'
        )
    elif cls == "colophon":
        inner = (
            "<h3>About this book</h3>"
            "<p>This is the working notebook of the ANNEX project, written alongside the code. "
            "Every number in it comes from a file in <code>benchmarks/</code> or <code>logs/</code>; "
            "every claim about behaviour is backed by a test.</p>"
            "<p>Turn pages with the arrow keys, by clicking the page edges, by swiping, or from the "
            "Contents. Links like <code>#p12</code> open a given page.</p>"
            '<p class="note">Chapters are added as the features they describe are built, so the book never '
            "describes code that does not exist.</p>"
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
        inner = f"<div>{COMPASS}<p>{TITLE}<br><span style=\"font-size:.8em\">{total_chapters} chapters so far</span></p></div>"
    elif cls == "blank":
        inner = ""
    elif cls == "opener":
        ch = p["ch"]
        inner = f'<div class="num">{ch["num"]}</div><div class="kicker">Chapter {ch["num"]}</div>' + p["inner"]
    else:
        inner = p["inner"]
    return f"<section {attrs}>{inner}{foot}</section>"


SHELL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ANNEX: The Book</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🧭</text></svg>">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<link rel="stylesheet" href="book.css">
</head>
<body>
<div id="stage"><div id="book" aria-live="polite"></div></div>
<div class="hot" id="hot-l" aria-label="Previous page"></div>
<div class="hot" id="hot-r" aria-label="Next page"></div>
<nav id="bar">
  <a href="../index.html" title="Project site">site</a>
  <a href="setup.html" title="Setup guide">setup</a>
  <button id="toc" title="Contents">contents</button>
  <button id="prev" title="Previous">&larr;</button>
  <span>page <input id="pg" type="number" min="0" max="{last}" value="0" aria-label="Page number"> / {last}</span>
  <button id="next" title="Next">&rarr;</button>
</nav>
<div id="pages" hidden>
{pages}
</div>
<script src="book.js"></script>
</body>
</html>
"""


def main() -> None:
    chapters = load_chapters()
    pages, toc_start, toc_pages = layout(chapters)
    entries = toc_entries(pages, chapters)
    body = "\n".join(render_page(i, p, entries, toc_start, toc_pages, len(chapters)) for i, p in enumerate(pages))
    out = ROOT / "index.html"
    out.write_text(SHELL.replace("{pages}", body).replace("{last}", str(len(pages) - 1)), encoding="utf-8")
    print(f"{out.relative_to(ROOT.parent.parent)}: {len(pages)} pages, {len(chapters)} chapters")


if __name__ == "__main__":
    main()
