"""Download the research papers that are legally free, into docs/research/papers/ (git-ignored).

The PDFs are not committed: most are under publishers' copyright and the repository may be public.
This script fetches them again from the same official routes used in round 14, so a fresh clone
can rebuild the reading set. Papers behind paywalls are listed at the end; add those by hand.

    python docs/research/fetch_papers.py

Routes: the eLife API (CC BY), the Europe PMC REST API (open-access full text) and the
author-hosted copy at stanford.edu. Sites that show bot checks to scripts (Europe PMC and
eLife web pages, NCBI PMC, Learning & Memory) open fine in a normal browser.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "papers"

FREE = [
    (
        "bartol2015_elife10778.json",
        "https://api.elifesciences.org/articles/10778",
        {"Accept": "application/vnd.elife.article-vor+json"},
    ),
    (
        "mattar_daw2018_PMC6203620.xml",
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6203620/fullTextXML",
        {},
    ),
    (
        "mcclelland1995.pdf",
        "https://web.stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf",
        {},
    ),
]

BY_HAND = """\
Free, but blocked for scripts (open in a browser and save into docs/research/papers/):
  Smith & Vela 2001      https://link.springer.com/content/pdf/10.3758/BF03196157.pdf
  Hupbach et al. 2007     https://learnmem.cshlp.org/content/14/1-2/47.full.pdf
  Chalkia et al. 2020     https://pmc.ncbi.nlm.nih.gov/articles/PMC7115861/
  Roediger & McDermott 1995
                          http://psychnet.wustl.edu/memory/wp-content/uploads/2018/04/Roediger-McDermott-1995_JEPLMC.pdf
Paywalled (library access, or Google Scholar > title > "All versions" for an author copy):
  Foster & Wilson 2006    https://www.nature.com/articles/nature04587
  Diekelmann & Born 2010  https://www.nature.com/articles/nrn2762
  Tulving & Thomson 1973  https://doi.org/10.1037/h0020071
  Johnson et al. 1993     https://doi.org/10.1037/0033-2909.114.1.3
  Loftus 2005             https://doi.org/10.1101/lm.94705
  Reyna & Brainerd 1995   https://doi.org/10.1016/1041-6080(95)90031-4
  Kanerva 1988 (book)     Sparse Distributed Memory, MIT Press: chapters 1-3
"""


def main() -> int:
    OUT.mkdir(exist_ok=True)
    failed = 0
    for name, url, headers in FREE:
        target = OUT / name
        if target.exists() and target.stat().st_size > 10_000:
            print(f"have  {name}")
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "annex-research-fetch", **headers})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
        except OSError as exc:
            print(f"FAIL  {name}: {exc}")
            failed += 1
            continue
        if len(data) < 10_000:  # an error or bot-check page, not the paper
            print(f"FAIL  {name}: only {len(data)} bytes")
            failed += 1
            continue
        target.write_bytes(data)
        print(f"got   {name} ({len(data):,} bytes)")
    print()
    print(BY_HAND)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
