# Workbench

The `workbench` branch holds material that is useful for continuing the work but is not product:
raw run outputs, scratch tools and a pinned tool binary. Real work goes on the main development
branch `claude/professional-python-project-ho7f2h`; merge it into this branch when needed.

| Path | What | Where it came from |
|---|---|---|
| `results/regex_*.json` | Per-seed outputs of the regex differential campaign (seeds 3, 11, 12 and a short run). The merged result is committed on the main branch as `benchmarks/experiments/security/regex-campaign-results.json` | T030 |
| `results/activation_eval_logistic_prior.json` | Evaluation of the first R25 prior (logistic of activation), before it was rescaled within the pool. Kept to show why it was replaced | T035 |
| `results/activation_eval_run.txt` | Console output of an activation evaluation run | T035 |
| `results/default-suite.txt`, `native-suite.txt`, `full.txt` | Raw pytest output of full-suite runs with the NumPy and the Rust backend during T028 | T028 |
| `results/kbench.txt` | Console output of the kernel benchmark run (`benchmarks/experiments/perf/kernel_bench.py`) | T028 |
| `tools/linkcheck.js` | Opens each URL in headless Chromium (Playwright) and reports status, title and text size; used to check the research links. `NODE_PATH=$(npm root -g) node tools/linkcheck.js <url> ...` | T042 |
| `tools/hnsw_timing.py` | Small HNSW build/search timing script, `python tools/hnsw_timing.py <n>` | T028 |
| `bin/tla2tools.jar` | TLA+ tools v1.8.0 from the official GitHub release (MIT licence), SHA-256 `71c10e61d3ffe3b55549a9915142f5e2da106449d83119ee5418524ac719aae7`. Run TLC with Java, no Docker needed: see `docs/framework/tla/README.md` | T015 |

Not here, on purpose:

- Research papers: under publishers' copyright. `python docs/research/fetch_papers.py` fetches the
  free ones and lists the rest.
- The Rust kernel wheel: platform-specific; build it with `make kernel`.
- Experiment datasets (SIFT, BEIR embeddings, numeric-attack sets): large; how to recreate them is in
  `docs/HANDOVER.md` section 8.
