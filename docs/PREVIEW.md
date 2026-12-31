# ANNEX closed preview

Thank you for trying ANNEX. This page tells you what it is for, what to expect, how to run it safely, and what we most want
to hear back. Read the first two sections before you install anything.

## What this is, and what it is not

ANNEX is a retrieval and memory engine for AI systems, written as a research project. It is **not a product and not ready for
production data**. This preview exists so that people can try it in a sandbox, see what it is good for and what it lacks, and
tell us.

- **Use test data only.** Do not put personal, confidential or production data in a preview database.
- **No promise of file-format stability.** A database written by a preview may not open in a later one. Export what you need.
- **No encryption at rest, no transport encryption** for the HTTP API or between cluster nodes (see `SECURITY.md`).
- **No support commitment.** We read every issue; we cannot promise an answer time.
- Run it in a **sandbox**: a container, a virtual machine, or a throwaway directory on a machine you do not mind.

## What it is good for (please try these)

These are the things ANNEX does that other retrieval libraries do not, and the reason this project exists.

| Try | What to look at |
|---|---|
| **Checkable answers.** `search(..., certify=True)` then `verify(certificate, query)` | The answer is exact and comes with a proof of what was read and skipped. Change one byte of the certificate and `verify` says no. `tools/verify_certificate.py` checks a bundle with no ANNEX code at all. Hybrid (text + vector) answers are certified too. |
| **The same score on every machine.** | Scores are one canonical float64 definition: identical with and without the Rust kernel, on any CPU. Run the same data on two machines and compare. |
| **Real erasure.** `erase(id)` | Removes the document from memory, the log, every segment and the indexes, shreds the files it replaces, scans the store to verify, and returns a receipt that also lists what the engine *cannot* reach. |
| **History.** `snapshot()` | A pinned point in time: the same question gets the same answer after the data has changed. |
| **Isolation.** Principals, scopes, quotas (`SECURITY.md`) | Several tenants or agents in one database that cannot see each other's rows, versions or statistics. |
| **Easy adoption.** `from annex.compat import hnswlib` or `faiss`; `annex import` | Move an existing index or a JSONL / NumPy file in without rewriting an application (`docs/MIGRATION.md`). |
| **EXPLAIN.** `result.plan` | Why the engine chose an exact scan or the graph. |

The fastest way to see all of this is one command: `python examples/quickstart.py` (needs only NumPy).

With the CLI (`pip install typer rich` first), on a JSONL file of `{"id", "vector", "text", "metadata"}` objects:

```bash
annex import docs notes.jsonl --metric cosine -d scratch-db   # creates the collection
annex query docs --text "topic3" -k 3 -d scratch-db           # prints the hits and the plan
annex erase docs d7 -d scratch-db                             # prints the receipt, including what it cannot reach
```

## What it lacks (please do not be surprised)

- **Speed.** Python plus a small Rust kernel. Building a 20,000 x 128 index takes 3.9 s one vector at a time and 0.56 s in
  bulk on 16 threads, which is about 2.3x hnswlib's time on equal threads.
  Query throughput is below the C++ libraries. We measure it; we do not hide it.
- **One writer per collection, and searches take turns.** The native graph has one lock: more reader threads do not add
  throughput (about 6,000 searches/s on one thread, 3,900 to 4,200 on eight, 20,000 x 128; `perf/read-scaling-2026-12-16.txt`), and
  a search beside a continuous writer takes about 1 to 5 ms against about 0.1 ms alone (`perf/read-path-before-after-2026-12-16.txt`). We
  plan shared read locks (L30).
- **Collections must fit in memory.** Vectors are loaded on open; there is no out-of-core mode yet.
- **Certified search covers the exact dense, text and hybrid paths.** A certified graph (approximate) search does not exist yet.
- **Product-quantised collections** build slowly and are not certified.
- **Native Windows runs the pure-Python engine only, and is newer than the other platforms.** The test suite passes there (1,930 tests on
  Python 3.12, without the Rust kernel), but it has had far less use than Linux and macOS,
  which are the platforms we test most. On Windows the kernel wheel is built by the release workflow and untested; WSL2 or the Docker
  image remain the safest choice.
- **The Rust kernel's ARM (NEON) code has never run on an ARM machine.** Results are still exact and canonical there, but the
  fast pass is untested on that hardware. If you have an ARM machine, a run of the test suite would help us a lot.
- **Clusters** (Raft) have no leadership transfer and unencrypted transport, and a replica keeps its log and its vote in memory only: a restarted one
  starts empty and catches up from the others. Restart one at a time, and try them on a private network only.

## Install

You need Python 3.10 or newer and NumPy. The Rust kernel is optional and recommended: without it ANNEX is correct but slower.

**From the release page** (preview pre-release): download the `annex-*.whl` and the `annex_kernel-*.whl` for your platform
(and `SHA256SUMS` to check them), then, in a fresh virtual environment:

```bash
python -m venv annex-env && . annex-env/bin/activate        # Windows: annex-env\Scripts\activate
pip install annex-*.whl annex_kernel-*.whl "fastapi" "uvicorn[standard]" typer rich   # the last four only if you want the server and CLI
python examples/quickstart.py                                  # from a clone, or copy the file from the repository
python -c "from annex import kernel; print(kernel.info())"     # 'backend': 'rust' when the kernel is active
```

**From source:**

```bash
git clone https://github.com/nikhlgoel/annex && cd annex
make install && make kernel          # needs a Rust toolchain for the kernel
make test                            # about 2,000 tests, 5 minutes
```

**Docker** (the safest sandbox; the image includes the kernel):

```bash
docker build -t annex-preview .
docker run --rm -p 8080:8080 -e ANNEX_API_KEY=choose-a-long-random-key -v annex-data:/data annex-preview
curl -s http://127.0.0.1:8080/health
```

The server refuses non-loopback clients unless `ANNEX_API_KEY` is set; inside Docker that means you must set it.
A new container has a new graph key, so it builds each graph once at its first open. To avoid that, set `ANNEX_GRAPH_KEY` to a
file on a second volume, not under `/data`.

## What we would like to hear

Open an issue with the **Preview feedback** template (or any template). The most useful reports, in order:

1. **A wrong answer, a crash, or a data loss.** Please include the smallest script that shows it.
2. **A moment you got stuck:** an error message that did not tell you what to do, a step in the install that failed.
3. **What you wanted to do and could not** (a feature, a format, an integration).
4. **Where it was surprisingly useful,** and what for. This tells us what to build next.
5. **Numbers from your own data:** recall, latency, build time, memory, next to whatever you use today.

You do not need to read the source to help. If something in the documentation is wrong or unclear, that is a bug too.

## Safety notes for the sandbox

- The HTTP server binds to loopback unless you tell it otherwise. Do not publish its port without `ANNEX_API_KEY` and TLS in
  front of it.
- The CLI and library create the database directory you point them at. Point them at a scratch directory.
- A preview database can be deleted by removing its directory. The only other file is the key for saved graphs,
  `~/.local/state/annex/graph.key` (on Windows `%LOCALAPPDATA%\annex\graph.key`), which can be deleted too; `ANNEX_GRAPH_KEY=0`
  keeps it from being made.
- Report a security problem privately, as `SECURITY.md` describes, not in a public issue.
