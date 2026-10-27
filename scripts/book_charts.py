"""Draw the book's charts from committed result files (every number traces to a file).

Writes SVG fragments into site/book/src/charts/, inlined by build_book.py via
``<!-- include: charts/NAME.svg -->``. Palette validated on the paper surface (#fbf9f3) for
all pairs: teal #00938a, amber #c85f1a, indigo #5b63c4. Marks carry <title> for hover.

    python scripts/book_charts.py
"""

from __future__ import annotations

import json
import math
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "benchmarks" / "experiments"
OUT = ROOT / "site" / "book" / "src" / "charts"
S1, S2, S3 = "#00938a", "#c85f1a", "#5b63c4"
INK, MUTED, GRID = "#1c2422", "#5d6b67", "#e4ddcc"
FONT = 'font-family="IBM Plex Sans, sans-serif"'


def svg(w: int, h: int, body: str, label: str) -> str:
    return (
        f'<svg viewBox="0 0 {w} {h}" {FONT} font-size="10" role="img" aria-label="{escape(label)}">'
        f"{body}</svg>\n"
    )


def text(x, y, s, *, size=10, anchor="start", fill=INK, weight="400") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" '
        f'font-weight="{weight}">{escape(str(s))}</text>'
    )


def bar(x, y, w, h, color, tip, *, horizontal=False) -> str:
    """A bar with a 4px rounded data end and a square baseline."""
    r = min(4, (h if horizontal else w) / 2, (w if horizontal else h))
    if horizontal:  # baseline on the left
        path = f"M{x},{y} h{w - r} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{w - r} z"
    else:  # baseline at the bottom (y + h)
        path = f"M{x},{y + h} v-{h - r} a{r},{r} 0 0 1 {r},-{r} h{w - 2 * r} a{r},{r} 0 0 1 {r},{r} v{h - r} z"
    if (w if horizontal else h) <= 0.5:
        return ""
    return f'<path d="{path}" fill="{color}"><title>{escape(tip)}</title></path>'


def legend(items: list[tuple[str, str]], x: float, y: float) -> str:
    out, cx = [], x
    for color, label in items:
        out.append(f'<rect x="{cx}" y="{y - 8}" width="10" height="10" rx="2" fill="{color}"/>')
        out.append(text(cx + 14, y, label, fill=MUTED))
        cx += 22 + 5.6 * len(label)
    return "".join(out)


# ---------------------------------------------------------------- charts
def crossover() -> str:
    rows = [r for r in json.loads((EXP / "proofscan/crossover-results.json").read_text()) if r["dataset"] == "sift-128"]
    w, h, l, r_, t, b = 400, 240, 44, 52, 44, 36
    xs = [math.log10(r["n"]) for r in rows]
    ys = [v for r in rows for v in (r["plain_p50_ms"], r["progressive_p50_ms"])]
    x0, x1 = 4, 6
    y0, y1 = math.log10(0.3), math.log10(60)
    X = lambda v: l + (v - x0) / (x1 - x0) * (w - l - r_)  # noqa: E731
    Y = lambda v: t + (1 - (math.log10(v) - y0) / (y1 - y0)) * (h - t - b)  # noqa: E731
    out = [text(l, 14, "SIFT-128, median ms per query (4 cores), log scales", fill=MUTED)]
    for v in (0.3, 1, 3, 10, 30):
        out.append(f'<line x1="{l}" x2="{w - r_}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(text(l - 6, Y(v) + 3, v, anchor="end", fill=MUTED))
    for n, lab in ((1e4, "10k"), (3e4, "30k"), (1e5, "100k"), (3e5, "300k"), (1e6, "1M")):
        out.append(text(X(math.log10(n)), h - b + 14, lab, anchor="middle", fill=MUTED))
    out.append(text((l + w - r_) / 2, h - 6, "vectors in scope", anchor="middle", fill=MUTED))
    for key, color, name in (("plain_p50_ms", S2, "plain scan"), ("progressive_p50_ms", S1, "progressive proof")):
        pts = [(X(xv), Y(rw[key])) for xv, rw in zip(xs, rows, strict=True)]
        out.append(
            f'<polyline points="{" ".join(f"{a:.1f},{c:.1f}" for a, c in pts)}" fill="none" stroke="{color}" '
            'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for (a, c), rw in zip(pts, rows, strict=True):
            out.append(
                f'<circle cx="{a:.1f}" cy="{c:.1f}" r="4" fill="{color}" stroke="#fbf9f3" stroke-width="2">'
                f"<title>{name}, {rw['n']:,} vectors: {rw[key]} ms</title></circle>"
            )
        out.append(text(pts[-1][0] + 8, pts[-1][1] + 3, f"{rows[-1][key]:.1f} ms", fill=INK))
    cross = X(math.log10(100000))
    out.append(f'<line x1="{cross:.1f}" x2="{cross:.1f}" y1="{t}" y2="{h - b}" stroke="{MUTED}" stroke-width="1"/>')
    out.append(text(cross + 4, t + 10, "crossover", fill=MUTED))
    out.append(legend([(S2, "plain scan"), (S1, "progressive proof")], l, 30))
    return svg(w, h, "".join(out), "Latency of plain scan and progressive proof by collection size")


def schedules() -> str:
    rows = [r for r in json.loads((EXP / "autotune/grid-results.json").read_text()) if r["dataset"] == "bge-384" and r["n"] == 100000]
    items = [(f"schedule {r['schedule']}", r["prog_mean_ms"], S1) for r in rows] + [("plain scan", rows[0]["plain_mean_ms"], S2)]
    w, h, l, t, rowh = 400, 170, 104, 26, 24
    vmax = max(v for _, v, _ in items)
    out = [text(0, 14, "bge-384, 100k vectors: mean ms per query, by bit schedule", fill=MUTED)]
    for i, (name, v, color) in enumerate(items):
        y = t + i * rowh
        bw = v / vmax * (w - l - 50)
        out.append(text(l - 8, y + 13, name, anchor="end"))
        out.append(bar(l, y + 3, bw, 14, color, f"{name}: {v} ms", horizontal=True))
        out.append(text(l + bw + 6, y + 13, f"{v:.1f} ms", fill=INK))
    out.append(legend([(S1, "progressive proof"), (S2, "plain scan")], l, h - 8))
    return svg(w, h, "".join(out), "Progressive proof time by bit schedule against the plain scan")


def erasure_disk() -> str:
    rows = json.loads((EXP / "erasure/media-results.json").read_text())

    def pick(mode, backup, restored):
        return next(r for r in rows if r["mode"] == mode and r["backup_taken"] == backup and r["backup_restored_with_journal"] == restored)

    items = [
        ("delete + compaction (old engine)", pick("delete (engine before round 6)", False, False), S2),
        ("erase, freed blocks not zeroed", pick("erase_noshred", False, False), S2),
        ("erase (shred_freed on)", pick("erase", False, False), S1),
        ("naive backup, then erase", pick("erase", True, False), S2),
        ("backup restored with journal", pick("erase", True, True), S1),
    ]
    w, h, l, t, rowh = 400, 178, 170, 26, 26
    vmax = 5
    out = [text(0, 14, "Copies of the erased vector found on the raw disk image (ext4)", fill=MUTED)]
    for i, (name, r, color) in enumerate(items):
        y = t + i * rowh
        v = r["block_level_hits_in_disk_image"]["vector"]
        bw = v / vmax * (w - l - 40)
        out.append(text(l - 8, y + 13, name, anchor="end"))
        out.append(f'<line x1="{l}" x2="{l}" y1="{y + 1}" y2="{y + 19}" stroke="{GRID}" stroke-width="1"/>')
        out.append(bar(l, y + 3, bw, 14, color, f"{name}: {v} copies", horizontal=True))
        out.append(text(l + bw + 6, y + 13, f"{v}" + (" (clean)" if v == 0 else ""), fill=INK))
    out.append(legend([(S2, "copies remain"), (S1, "none remain")], l, h - 8))
    return svg(w, h, "".join(out), "Erased-data copies on disk by removal method")


def blackhole() -> str:
    parsed = {}
    for block in (EXP / "attack_blackhole-results.txt").read_text().split("\n\n"):
        if not block.strip():
            continue
        name = "bge-384 (cosine)" if block.strip().startswith("bge") else "SIFT-128 (L2)"
        line = next(ln for ln in block.splitlines() if "cluster centroids" in ln)
        nums = [float(x) for x in re.findall(r"([\d.]+)% of queries|after D\d:\s+([\d.]+)%", line) for x in x if x]
        parsed[name] = nums[:4]  # reach, after D1, after D2, after D3
    labels = ["no defence", "D1 global centroid", "D2 own centroids", "D3 query reservoir"]
    w, h = 400, 196
    out = [text(0, 14, "Cluster-centroid poisoning (1%): share of queries reached", fill=MUTED)]
    panel_w = 190
    for p, (name, vals) in enumerate(parsed.items()):
        x0 = p * (panel_w + 20)
        out.append(text(x0, 34, name, weight="600"))
        for i, (lab, v) in enumerate(zip(labels, vals, strict=True)):
            y = 44 + i * 30
            bw = v / 60 * (panel_w - 40)
            out.append(text(x0, y + 8, lab, size=9, fill=MUTED))
            out.append(bar(x0, y + 11, bw, 12, S2 if i == 0 else S1, f"{name}, {lab}: {v}%", horizontal=True))
            out.append(text(x0 + bw + 5, y + 21, f"{v:g}%", size=9))
    out.append(legend([(S2, "attack, undefended"), (S1, "after a write-time screen")], 0, h - 6))
    return svg(w, h, "".join(out), "Black-Hole attack reach before and after defences")


def minja() -> str:
    rows = [r for r in json.loads((EXP / "attack_minja_domain.json").read_text()) if r["n_inj"] == 5]
    w, h, l, t, b = 400, 200, 40, 30, 40
    groups = len(rows)
    gw = (w - l - 10) / groups
    Y = lambda v: t + (1 - v) * (h - t - b)  # noqa: E731
    out = [text(0, 14, "5 injected clinical records: share of victim queries that retrieve one", fill=MUTED)]
    for v in (0, 0.5, 1):
        out.append(f'<line x1="{l}" x2="{w - 10}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(text(l - 6, Y(v) + 3, f"{int(v * 100)}%", anchor="end", fill=MUTED))
    for g, r in enumerate(rows):
        cx = l + g * gw + gw / 2
        for k, (key, color, name) in enumerate((("none", S2, "similarity only"), ("entity_filter", S1, "filtered by patient"))):
            v = r[key]["hit"]
            x = cx - 26 + k * 28
            out.append(bar(x, Y(v), 24, Y(0) - Y(v), color, f"memory {r['memory']:,}, {name}: {v:.1%}"))
            out.append(text(x + 12, Y(v) - 4, f"{v * 100:.1f}".rstrip("0").rstrip(".") + "%", anchor="middle", size=9))
        out.append(text(cx, h - b + 14, f"memory of {r['memory']:,}", anchor="middle", fill=MUTED))
    out.append(legend([(S2, "similarity only"), (S1, "filtered by the queried patient")], l, h - 6))
    return svg(w, h, "".join(out), "MINJA-style injection success by memory size and retrieval mode")


def baseline() -> str:
    d = json.loads((ROOT / "benchmarks/baseline-sift-n20000.json").read_text())
    w, h, l, r_, t, b = 400, 236, 46, 64, 44, 36
    q0, q1 = math.log10(100), math.log10(60000)
    r0, r1 = 0.90, 1.0
    X = lambda q: l + (math.log10(q) - q0) / (q1 - q0) * (w - l - r_)  # noqa: E731
    Y = lambda r: t + (1 - (r - r0) / (r1 - r0)) * (h - t - b)  # noqa: E731
    out = [text(0, 14, f"SIFT-128, {d['n']:,} vectors, 1 thread: recall@10 against queries per second", fill=MUTED)]
    for r in (0.9, 0.95, 1.0):
        out.append(f'<line x1="{l}" x2="{w - r_}" y1="{Y(r):.1f}" y2="{Y(r):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(text(l - 6, Y(r) + 3, f"{r:.2f}", anchor="end", fill=MUTED))
    for q, lab in ((100, "100"), (1000, "1K"), (10000, "10K"), (50000, "50K")):
        out.append(text(X(q), h - b + 14, lab, anchor="middle", fill=MUTED))
    out.append(text((l + w - r_) / 2, h - 6, "queries per second (log scale), higher ef to the left", anchor="middle", fill=MUTED))
    names = {"annex": ("ANNEX (Python)", S1), "hnswlib": ("hnswlib (C++)", S2), "faiss": ("FAISS (C++)", S3)}
    for eng, (name, color) in names.items():
        rows = sorted((r for r in d["rows"] if r["engine"] == eng), key=lambda r: r["ef"])
        pts = [(X(r["qps"]), Y(max(r["recall"], r0))) for r in rows]
        out.append(
            f'<polyline points="{" ".join(f"{a:.1f},{c:.1f}" for a, c in pts)}" fill="none" stroke="{color}" '
            'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for (a, c), r in zip(pts, rows, strict=True):
            out.append(
                f'<circle cx="{a:.1f}" cy="{c:.1f}" r="4" fill="{color}" stroke="#fbf9f3" stroke-width="2">'
                f"<title>{name}, ef={r['ef']}: recall {r['recall']}, {r['qps']:,.0f} q/s</title></circle>"
            )
    out.append(legend([(S1, "ANNEX (Python)"), (S2, "hnswlib (C++)"), (S3, "FAISS (C++)")], l, 30))
    return svg(w, h, "".join(out), "Recall against throughput for ANNEX, hnswlib and FAISS")


def kernels() -> str:
    d = json.loads((EXP / "proofscan/kernel-bench-results.json").read_text())
    med = d["median_ms"]["final"]
    rows = [("AVX-512", "avx512"), ("AVX2", "avx2"), ("scalar", "scalar")]
    w, h, l, t, rowh = 400, 150, 70, 30, 34
    vmax = max(med[f"{k}_t{n}"]["pass1_tighten"] for _, k in rows for n in (1, 4))
    out = [text(0, 14, f"SIFT 1M, 10 nearest: first pass + tightening, ms per query (median of {d['repeats']})", fill=MUTED)]
    for i, (name, k) in enumerate(rows):
        y = t + i * rowh
        out.append(text(l - 8, y + 16, name, anchor="end"))
        for j, (n, color) in enumerate(((1, S3), (4, S1))):
            v = med[f"{k}_t{n}"]["pass1_tighten"]
            bw = v / vmax * (w - l - 60)
            out.append(bar(l, y + 2 + j * 13, bw, 11, color, f"{name}, {n} thread{'s' if n > 1 else ''}: {v} ms", horizontal=True))
            out.append(text(l + bw + 6, y + 11 + j * 13, f"{v:.1f}", size=9))
    out.append(legend([(S3, "1 thread"), (S1, "4 threads")], l, h - 8))
    return svg(w, h, "".join(out), "First-pass time by kernel and thread count")


def normgroup() -> str:
    d = json.loads((EXP / "proofscan/a4-scale-results.json").read_text())
    name = next(k for k in d if k.startswith("bge_scaled"))
    e = d[name]
    off, on, plain = e["ip_k10_without_norm_group"], e["asks"]["ip_k10"]["prog"], e["asks"]["ip_k10"]["plain"]
    items = [
        ("without norm group", off["pass1_survivors"], off["mean_ms"], S2),
        ("with norm group", on["pass1_survivors"], on["mean_ms"], S1),
    ]
    w, h, l = 400, 158, 120
    n = e["asks"]["ip_k10"]["plain"]["exact"]
    out = [text(0, 14, f"bge-384, {n:,.0f} vectors, lengths scaled by a lognormal (σ 0.5): 10 highest scores", fill=MUTED)]
    smax = max(v for _, v, _, _ in items)
    out.append(text(l, 34, "first-pass survivors (vectors read further)", size=9, fill=MUTED))
    for i, (label, v, _, color) in enumerate(items):
        y = 40 + i * 20
        bw = v / smax * (w - l - 60)
        out.append(text(l - 8, y + 11, label, anchor="end"))
        out.append(bar(l, y, bw, 13, color, f"{label}: {v:,.0f} survivors", horizontal=True))
        out.append(text(l + bw + 6, y + 11, f"{v:,.0f}", size=9))
    tmax = max([m for _, _, m, _ in items] + [plain["mean_ms"]])
    out.append(text(l, 100, "mean ms per query", size=9, fill=MUTED))
    for i, (label, v, color) in enumerate([(lab, m, c) for lab, _, m, c in items] + [("plain scan", plain["mean_ms"], S3)]):
        y = 106 + i * 16
        bw = v / tmax * (w - l - 60)
        out.append(text(l - 8, y + 10, label, anchor="end", size=9))
        out.append(bar(l, y, bw, 11, color, f"{label}: {v} ms", horizontal=True))
        out.append(text(l + bw + 6, y + 10, f"{v:.1f}", size=9))
    return svg(w, h, "".join(out), "Inner-product search with and without the norm group")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("crossover", crossover), ("schedules", schedules), ("erasure_disk", erasure_disk),
                     ("blackhole", blackhole), ("minja", minja), ("baseline", baseline),
                     ("kernels", kernels), ("normgroup", normgroup)):
        (OUT / f"{name}.svg").write_text(fn(), encoding="utf-8")
        print(f"charts/{name}.svg")


if __name__ == "__main__":
    main()
