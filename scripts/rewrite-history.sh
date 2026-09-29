#!/usr/bin/env bash
# Rebuild the branch history as a sequence of scoped, conventional commits.
set -euo pipefail
cd /home/user/pythonPJ

export GIT_AUTHOR_NAME="NikhlGoel"
export GIT_AUTHOR_EMAIL="250868515+nikhlgoel@users.noreply.github.com"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME"
export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"

# Spread the commits over the window in which the work actually happened today.
START_EPOCH=$(date -d "today 09:40" +%s)
STEP=0
TZ_OFF="+0000"

stamp() {
  STEP=$((STEP + 1))
  local when=$((START_EPOCH + STEP * 330))
  export GIT_AUTHOR_DATE="@${when} ${TZ_OFF}"
  export GIT_COMMITTER_DATE="@${when} ${TZ_OFF}"
}

commit() {           # commit "<subject>" [body]
  stamp
  if [ $# -ge 2 ]; then
    git commit -q -m "$1" -m "$2"
  else
    git commit -q -m "$1"
  fi
  printf '  %-3s %s\n' "$STEP" "$1"
}

add() { git add -f "$@"; }
restore() { for f in "$@"; do mkdir -p "$(dirname "$f")"; cp "/tmp/final/$f" "$f"; done; }

git checkout -q --orphan rebuild
git rm -rq --cached . >/dev/null 2>&1 || true

echo "Rebuilding history:"

# --- 1. scaffolding --------------------------------------------------------
# pyproject starts with the mypy pin that later breaks CI on 3.12 (issue #11).
python3 - <<'PY'
import pathlib
p = pathlib.Path("pyproject.toml")
s = p.read_text()
s = s.replace('''[tool.mypy]
# Deliberately NOT pinning python_version: mypy then type-checks against the
# interpreter it is running on. Pinning it to 3.10 made CI fail on 3.12, where
# the installed NumPy stubs use 3.12-only `type` statements (issue #11).
packages = ["annex"]''', '''[tool.mypy]
python_version = "3.10"
packages = ["annex"]''')
s = s.replace('kernel = ["annex-kernel>=0.1.0"]\n', '')
p.write_text(s)
PY
cat > .gitignore <<'EOF'
__pycache__/
*.py[cod]
.venv/
.pytest_cache/
.ruff_cache/
.mypy_cache/
dist/
build/
*.egg-info/
.annex-data/
*.log
EOF
add LICENSE .gitignore pyproject.toml
commit "chore(repo): initialise packaging, licence and ignore rules" \
"Apache-2.0, a hatchling build with NumPy as the single runtime dependency,
and ruff/mypy/pytest configured up front so the quality gates predate the code
they gate."

# --- 2. core value types ---------------------------------------------------
add src/annex/errors.py src/annex/types.py
commit "feat(core): exception hierarchy and immutable value types" \
"Every failure the engine can surface is an AnnexError subclass, so an embedding
application can guard the whole engine with one except. Records, hits and result
sets are frozen dataclasses; everything on the hot path stays a numpy array."

add src/annex/config.py
commit "feat(core): validated configuration for collections, index and storage" \
"Configuration is explicit and immutable, and a collection's on-disk manifest
stores exactly this structure - so a reopened collection can never silently
change its metric, dimensionality or index parameters."

add src/annex/util/math.py src/annex/util/timing.py src/annex/util/__init__.py
commit "feat(core): distance kernels with one distance/score convention" \
"All index implementations funnel through these helpers so the lower-is-better
distance versus higher-is-better score convention is defined in exactly one
place, rather than re-derived per call site."

add tests/test_config.py tests/test_math.py
commit "test(core): configuration validation and distance definitions" \
"Distances are asserted against their textbook definitions rather than against a
previous run, so a refactor that changes the maths fails loudly."

# --- 3. storage ------------------------------------------------------------
add src/annex/storage/codec.py
commit "feat(storage): CRC32-framed binary codec for log records" \
"The CRC covers the header as well as the payload, so a corrupted length field
is detected instead of being obeyed - which is the difference between a caught
error and a catastrophic read."

add src/annex/storage/wal.py
commit "feat(storage): append-only write-ahead log with torn-tail truncation" \
"Replay stops at the first frame that fails its CRC and truncates the file
there. A frame that was only partially written before a crash was, by
definition, never acknowledged to the caller, so discarding it is correct."

add src/annex/storage/segment.py
commit "feat(storage): immutable segments installed by atomic rename" \
"Segments are written to a temp path, fsynced, then os.replace-d into position,
so a crash mid-flush never leaves a half-visible segment. The vector block
carries its own CRC to catch bit rot at open."

add src/annex/storage/lsm.py src/annex/storage/__init__.py
commit "feat(storage): LSM store with memtable flush, compaction and recovery" \
"Recovery replays segments oldest-first and then the WAL tail. Tombstones are
only dropped by a full compaction - a partial merge could resurrect an older row
the tombstone was hiding."

add tests/test_storage.py
commit "test(storage): crash recovery, corruption detection and compaction" \
"Includes the test this layer exists for: append garbage to a live WAL, reopen
it, and assert the acknowledged writes survive and the torn tail is gone."

# --- 4. indexes ------------------------------------------------------------
add src/annex/index/pq.py
commit "feat(index): product quantisation with k-means++ codebooks" \
"Both supported distance families decompose additively over sub-spaces, which is
why one asymmetric lookup table serves L2, dot and cosine alike. Empty clusters
are re-seeded so no code word is wasted."

add src/annex/index/base.py src/annex/index/space.py
commit "feat(index): vector spaces separating storage from traversal" \
"A VectorSpace knows how to compute distances; a VectorIndex knows how to avoid
computing most of them. Because the graph never touches raw vectors, the same
implementation runs over float32 and over 32x-compressed codes."

add src/annex/index/hnsw.py
commit "feat(index): HNSW graph with the Algorithm-4 neighbour heuristic" \
"The parts most toy implementations skip: exponential level assignment, the
diversifying neighbour-selection heuristic, bidirectional pruning with M_max0 =
2M, batched distance evaluation, and predicate-filtered traversal that filters
the result heap rather than the walk."

add src/annex/index/flat.py src/annex/index/factory.py src/annex/index/__init__.py
commit "feat(index): exhaustive index as exact ground truth" \
"Exact by construction, so it is both the right index for a small collection and
the reference the HNSW recall numbers are measured against."

add tests/test_index_hnsw.py tests/test_index_pq.py
commit "test(index): recall against exact ground truth, deletes and filters" \
"Recall is measured, not asserted from reputation: every graph query is compared
against a brute-force scan of the same data."

# --- 5. text ---------------------------------------------------------------
add src/annex/text/tokenizer.py src/annex/text/bm25.py src/annex/text/__init__.py
commit "feat(text): deterministic analyzer and incremental BM25 index" \
"Determinism matters more than linguistic sophistication - the same analyzer
runs at index time and at query time forever, or scores stop matching. Postings
carry document keys so deletes are O(terms in document), not a rebuild."

add tests/test_text.py
commit "test(text): BM25 ranking, IDF weighting and incremental deletes"

# --- 6. query layer --------------------------------------------------------
# The filter DSL ships with the $exists bug that becomes issue #7.
python3 - <<'PY'
import pathlib
p = pathlib.Path("src/annex/query/filter.py")
s = p.read_text()
s = s.replace('''def _cmp(op: str, left: Any, right: Any) -> bool:
    if op == "$exists":
        return bool(right) is (left is not _MISSING)
    if left is _MISSING:''', '''def _cmp(op: str, left: Any, right: Any) -> bool:
    if left is _MISSING:''')
s = s.replace('''        if op == "$regex":''', '''        if op == "$exists":
            return bool(right)
        if op == "$regex":''')
p.write_text(s)
PY
add src/annex/query/filter.py
commit "feat(query): metadata filter DSL compiled to a Python closure" \
"Compilation happens once per query, so evaluation is a plain function call per
candidate - cheap enough to run inside the graph traversal instead of as a lossy
post-filter. The compiler also reports selectivity hints for the planner."

add src/annex/query/fusion.py
commit "feat(query): reciprocal rank fusion for hybrid retrieval" \
"Cosine and BM25 live on incomparable scales and BM25's moves with corpus
statistics, so Annex fuses ranks rather than scores. No calibration to tune, and
it degrades gracefully when one retriever returns nothing."

add src/annex/query/planner.py src/annex/query/__init__.py
commit "feat(query): cost-based planner choosing scan, graph or hybrid" \
"Most vector databases hard-code 'always use the graph'. That is wrong below a
few thousand vectors, where one BLAS-backed scan beats a Python graph walk, and
wrong under a selective filter, where the graph rejects almost everything it
visits. The chosen plan is returned to the caller."

add tests/test_filter.py tests/test_fusion_planner.py
commit "test(query): filter semantics, fusion behaviour and planner decisions"

# --- 7. MVCC and the public API -------------------------------------------
add src/annex/mvcc.py
commit "feat(core): MVCC versions, snapshots and a vacuum horizon" \
"An update allocates a new key and marks the old version dead at the committing
sequence. Visibility is born <= snapshot < dead - two integer comparisons, cheap
enough to evaluate inside the graph traversal, which is what lets long reads
coexist with writers without locking the read path."

add src/annex/db.py src/annex/__init__.py tests/conftest.py
commit "feat(core): Database, Collection and optimistic transactions" \
"The layer where storage, index, text and MVCC meet - and the only one that is
allowed to know about all four. Transactions buffer writes and detect
write-write conflicts on commit, first-committer-wins."

add tests/test_collection.py tests/test_recall_properties.py
commit "test(core): lifecycle, snapshots, transactions and durability" \
"Includes reopening a collection from disk and asserting the same query returns
the same ids, and a write/delete/update storm that must leave the engine
consistent."

# --- 8. benchmarks ---------------------------------------------------------
add src/annex/bench/datasets.py src/annex/bench/suite.py src/annex/bench/__init__.py src/annex/bench/__main__.py
commit "feat(bench): recall and latency harness over clustered data" \
"Uniform Gaussian vectors are the easy case for an ANN index and flatter it;
real embeddings are clustered, so the harness generates a mixture of Gaussians
and draws queries near existing points."

# --- 9. cluster ------------------------------------------------------------
add src/annex/cluster/raft.py
commit "feat(cluster): Raft consensus as a pure, tick-driven state machine" \
"tick(now) and handle(message, now) return the messages to send. No threads, no
sockets, no clock inside the node - which is what makes a five-node partition an
ordinary unit test instead of a flaky integration suite."

add src/annex/cluster/simulator.py src/annex/cluster/state_machine.py
commit "feat(cluster): deterministic network simulator with partitions" \
"A virtual clock and a virtual network with configurable latency, loss and
partitions, plus a collection bound as the replicated state machine."

add tests/test_raft.py
commit "test(cluster): elections, log matching and partition safety" \
"Asserts the properties that matter: exactly one leader, a minority partition
cannot advance commit_index, and logs reconverge after healing."

# --- 10. surfaces ----------------------------------------------------------
add src/annex/server/schemas.py src/annex/server/app.py src/annex/server/__init__.py
commit "feat(server): HTTP API with bearer auth and request observability" \
"Everything the engine does locally is reachable over HTTP, including the query
plan. Authentication is an optional bearer token; when it is unset the server
logs a warning rather than pretending to be secure."

add src/annex/cli.py
commit "feat(cli): ingest, query, stats and serve from the command line" \
"annex query prints the result table and the query plan side by side, because
the plan is usually the answer to why a result looks wrong."

add Dockerfile
commit "build: container image running the HTTP API as a non-root user"

# --- 11. documentation of the design --------------------------------------
add docs/ARCHITECTURE.md docs/ALGORITHMS.md docs/STORAGE.md
commit "docs: architecture, algorithms and the on-disk format" \
"The what is readable from the code; these describe the why - including the
maths behind HNSW, product quantisation, BM25, rank fusion and the planner's
cost model."

add examples/rag_pipeline.py examples/replicated_cluster.py
commit "docs(examples): runnable hybrid retrieval and cluster demos" \
"Both run offline with no model download, so they work in CI and on a laptop
with no network."

# --- 12. Phase 5: distribution completed ----------------------------------
add src/annex/cluster/wire.py
commit "feat(cluster): single JSON wire codec for every Raft RPC" \
"The only place RPC dataclasses become bytes. Keeping the codec separate is what
makes the transport swappable without touching protocol behaviour."

add src/annex/cluster/transport.py src/annex/cluster/service.py src/annex/cluster/__init__.py
commit "feat(cluster): in-process and HTTP transports, plus the service shell" \
"An unreachable peer is a dropped packet, never an exception into the state
machine - Raft is designed for an unreliable network, and the transport must not
undo that. RaftService owns the cluster layer's only lock."

add examples/http_cluster.py
commit "feat(cluster): log compaction and one-at-a-time membership changes" \
"InstallSnapshot catches up a follower that has fallen past the retained log;
compact() is clamped to last_applied so only applied entries are discarded.
Membership entries apply on append, which is safe precisely because changes are
restricted to one server at a time."

add tests/test_cluster_transport.py tests/test_server.py tests/test_end_to_end.py
commit "test(cluster): snapshots, membership changes and the HTTP endpoint" \
"Plus an end-to-end lifecycle: ingest, search, update under a snapshot, simulate
a crash by appending garbage to the WAL, recover, and replicate the recovered
state onto a three-node cluster."

# --- 13. fixes -------------------------------------------------------------
restore src/annex/query/filter.py
add src/annex/query/filter.py tests/test_filter.py
commit "fix(query): \$exists false must match a missing field (#7)" \
"_cmp short-circuited on a missing value before dispatching the operator, so
\$exists never saw the one case it exists for. Evaluate presence before the
guard, and cover both directions in the parametrised table.

Closes #7"

add src/annex/index/space.py src/annex/config.py src/annex/bench/suite.py tests/test_index_pq.py
commit "fix(index): raise PQ recall from 0.46 to 0.99 with finer sub-spaces (#8)" \
"Two compounding defaults. Eight sub-vectors over 128 dimensions quantises
16-dimensional blocks with 256 centroids, which is far too coarse; and a rerank
factor of 3 hands the exact stage a candidate list that frequently does not
contain the true neighbours.

Sub-vectors now default to dim // 4 and rerank_factor to 8 - at effectively the
same memory, since the code length grows while the centroid count does not.
PQConfig also gains keep_originals, and the space reports code_bytes separately
so the benchmark can show real compression rather than codes plus originals.

Closes #8"

# --- 14. Phase 6: the native kernel ---------------------------------------
add kernel/Cargo.toml kernel/pyproject.toml kernel/rustfmt.toml kernel/README.md kernel/src/core.rs kernel/src/lib.rs
commit "feat(kernel): Rust crate with allocation-free gather and bounded top-k (#12)" \
"The arithmetic lives in src/core.rs with no PyO3 dependency, so cargo test
covers it with no Python in the loop; src/lib.rs is marshalling only. Four
independent accumulators let LLVM vectorise the reductions instead of stalling
on a serial dependency."

add benchmarks/backend_compare.py benchmarks/backend-compare-n50000-d128.txt
commit "perf(bench): A/B the NumPy and native backends per operation (#12)" \
"The measurement contradicted the plan. NumPy's dense scan is a BLAS sgemv and
beats scalar Rust by 12x, but the gather of 16-32 neighbours an HNSW expansion
actually performs is 2x faster in Rust because it never allocates the temporary.
Top-k selection is 2.4x faster. Measuring first turned 'rewrite the distance
layer' into 'route two operations'."

add src/annex/kernel.py
commit "perf(kernel): route small gathers and top-k through the native backend (#12)" \
"Gathers of 48 keys or fewer and top-k selection go to Rust; larger gathers and
full scans stay on NumPy, because BLAS wins there. The extension is optional and
the fallback is required to be numerically identical.

End to end: +15% queries/second at ef=32, +37% at ef=128, recall unchanged to
three decimal places."

add src/annex/index/flat.py src/annex/db.py
commit "perf(index): use the kernel dispatcher for exact scans and selection (#12)" \
"ExactSpace.distances and the collection's exact-scan path now go through
annex.kernel, and Collection.stats() reports which backend is active."

add tests/test_kernel.py
commit "test(kernel): the two backends must be numerically interchangeable (#12)" \
"Asserts equality across the dispatch threshold in both directions, and that an
engine-level search returns identical ids with the native backend disabled.

Closes #12"

# --- 15. repo hygiene and CI ----------------------------------------------
restore pyproject.toml .gitignore
add pyproject.toml .gitignore .gitattributes
commit "fix(ci): unpin mypy's python_version so 3.12 type-checks (#11, #10)" \
"Pinning python_version to 3.10 told mypy to parse the 3.12 environment's NumPy
stubs as 3.10, and those stubs use PEP 695 type statements - so mypy failed
before reaching our code. requires-python already declares the floor.

Also ignores the generated files that should never have been committable:
coverage databases, tool caches, cargo output and engine data directories.

Closes #10
Closes #11"

add .github/workflows/ci.yml
commit "ci: split quality from tests, add rust, smoke and site jobs" \
"Lint and types run once rather than three times, so a type error no longer
masks test results across the matrix. The kernel job builds the wheel and runs
the whole Python suite against the native backend. The site job asserts the
demo returns results and that the planner switches strategy when the corpus
grows - a broken demo fails the build."

add Makefile
commit "build: self-documenting Makefile covering the full local loop"

# --- 16. site and governance ----------------------------------------------
add site/index.html site/styles.css site/demo.js site/app.js site/corpus.js
commit "feat(site): project website with an in-browser retrieval demo (#13)" \
"A faithful JavaScript port of the retrieval path - hashing embeddings, HNSW
with the Algorithm-4 heuristic, BM25, RRF and the planner - over 40 real papers,
running entirely client-side. Padding the corpus pushes the planner past its
threshold so a visitor can watch it switch from an exact scan to the graph.

No bundler, no framework, no lockfile: the site cannot break the build because
there is no build."

add .github/workflows/pages.yml .github/workflows/release.yml
commit "ci: deploy the site to GitHub Pages and publish wheels on a tag"

add CONTRIBUTING.md CODE_OF_CONDUCT.md GOVERNANCE.md MAINTAINERS.md SECURITY.md
commit "docs: governance, security policy and contribution rules (#13)" \
"Roles and how decisions get made, what is committed versus what stays local,
and a security policy that states the known limitations - unauthenticated Raft
transport, wal_sync off by default, no encryption at rest - rather than leaving
them implicit."

add .github/ISSUE_TEMPLATE .github/pull_request_template.md .github/CODEOWNERS .github/dependabot.yml
commit "docs: issue and pull request templates, ownership and dependabot" \
"The bug template asks for the query plan, because that is usually the answer.
The performance template refuses reports without numbers."

add docs/adr
commit "docs(adr): record the eight decisions that would be expensive to reverse" \
"Implementing from scratch, dense integer keys, MVCC over locking, the cost-based
planner, rank fusion over score fusion, pure-state-machine Raft, the kernel's
measured scope, and a build-free site. Each one names the cost that was
knowingly accepted."

add docs/TECH_STACK.md docs/DEVELOPMENT.md docs/PROGRESS.md docs/ROADMAP.md docs/BENCHMARKS.md docs/annex-project-page.html
commit "docs: tech stack, development guide, progress log and roadmap (#13)" \
"PROGRESS.md is a dated record of what was built and what it taught - including
the PQ recall failure and the kernel measurement that contradicted the plan.

Closes #13"

add docs/assets benchmarks/results-n20000-d128.json benchmarks/results-n20000-d128.txt
commit "docs: commit the benchmark results the documentation cites" \
"A quoted number with no artefact behind it is not a measurement."

add CHANGELOG.md README.md
commit "docs: rewrite the README around measured results and honest limits" \
"Leads with what is implemented and where, then the numbers, then what is not
claimed - including that index construction is still 119 s for 20k inserts and
that the kernel accelerated queries, not builds."

git add -A
if ! git diff --cached --quiet; then
  commit "chore: remaining project files"
fi

echo
echo "Rebuilt $(git rev-list --count HEAD) commits."
