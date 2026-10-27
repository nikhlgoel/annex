# Plan 0001: The ANNEX book and the setup guide

## Goal
A page-turning ebook (`site/book/`) that teaches the project end to end, and a
step-by-step setup page (`site/book/setup.html`) for getting a working checkout
and learning the code.

## Constraints
- No framework, no bundler at runtime (ADR-0008). Works from `file://` and Pages.
- Authors write plain HTML; page breaks are explicit, so every page is fixed-size
  and must fit. A check script fails the build if any page overflows.
- Printed page numbers equal the physical page index; the cover is unnumbered.

## Design
- `site/book/src/NN-*.html`: one file per chapter, first line
  `<!-- chapter: N | Title -->`, then `<section class="page" data-title="...">` blocks.
- `scripts/build_book.py` assembles cover, colophon, generated contents, chapters
  (each chapter opener on a right-hand page) and a back cover into `site/book/index.html`.
- `book.js` builds a two-page spread with a 3D leaf flip on wide screens and a
  single-page view on narrow ones. Deep links: `#p12`. Keys: left/right arrows.
- `scripts/check_book.js` (Playwright) asserts no page overflows and every TOC link resolves.

## Risks
- Text overflowing a fixed page: caught by the check script.
- Page numbers drifting when a chapter changes: numbers are computed at build time.

## Out of scope here
Chapters 3-12 (written as each feature lands, so the book never describes code that does not exist).
