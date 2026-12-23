"""Summarise the S5 benchmark logs: per ef, the median and min of each arm, and the paired ratio base/skip of each
alternation (A_i / B_i), its median and range. Run: python3 summarise.py *.txt
"""

import ast
import re
import statistics
import sys

for path in sys.argv[1:]:
    raw = {}
    head = []
    with open(path) as fh:
        lines = fh.readlines()
    for line in lines:
        if line.startswith("S5BENCH data"):
            head.append(line.split("|")[0].strip())
        m = re.match(r"S5RAW ef (\d+) (\w+) (\[.*\])", line)
        if m:
            raw.setdefault(int(m.group(1)), {})[m.group(2)] = ast.literal_eval(m.group(3))
    print(f"== {path}")
    for ef in sorted(raw):
        arms = raw[ef]
        a, b = arms["base"], arms["skip"]
        ratios = [x / y for x, y in zip(a, b, strict=True)]
        parts = [
            f"ef {ef:3d}",
            f"base med {statistics.median(a):7.2f} min {min(a):7.2f}",
            f"skip med {statistics.median(b):7.2f} min {min(b):7.2f}",
            f"paired base/skip med {statistics.median(ratios):.3f} [{min(ratios):.3f}, {max(ratios):.3f}] n={len(ratios)}",
            f"min/min {min(a) / min(b):.3f}",
        ]
        for name in ("bound_only", "skip_naive"):
            if name in arms:
                v = arms[name]
                parts.append(
                    f"{name} med {statistics.median(v):7.2f} (base/{name} paired med "
                    f"{statistics.median([x / y for x, y in zip(a, v, strict=True)]):.3f})"
                )
        print(" | ".join(parts))
