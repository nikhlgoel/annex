"""``annex`` command line interface.

Examples
--------
::

    annex create papers --dim 384 --index hnsw
    annex ingest papers documents.jsonl --text-field abstract
    annex query papers --text "graph neural networks" --k 5
    annex stats papers
    annex bench --n 20000 --dim 128
    annex kernel --bench
    annex serve --port 8080
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from typer.core import TyperGroup

from . import __version__
from .authority import SOURCES, Authority, new_credentials
from .db import Database
from .errors import AnnexError, ConfigError, NotFoundError
from .types import IndexKind, Metric


class _CleanErrors(TyperGroup):
    """Report a bad argument as ``error: ...`` and exit 1, never as a Python traceback.

    What the engine refuses for a reason of the caller's own making (an unknown collection, a bad
    name or dimension, a malformed JSON argument, an unreadable file) is an ``AnnexError``,
    ``ValueError`` or ``OSError``; a bug of ours is none of those and still shows its traceback.
    """

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except (AnnexError, ValueError, OSError) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc


app = typer.Typer(add_completion=False, help="Annex vector search engine", cls=_CleanErrors)
principal_app = typer.Typer(add_completion=False, help="Manage principals files (authority mode)")
app.add_typer(principal_app, name="principal")
cluster_app = typer.Typer(add_completion=False, help="Give every node of a cluster its own key")
app.add_typer(cluster_app, name="cluster")
console = Console()


def _db(path: str, *, create: bool = False) -> Database:
    """Open the database at ``path``. Only ``create`` and ``import`` may make a new one: for every other command
    a missing directory is a typo, and opening it would leave an empty database behind."""
    if not create and not Path(path).is_dir():
        raise NotFoundError(f"no database at {path} (`annex create` or `annex import` makes one)")
    return Database(path)


def _choice(option: str, value: str, enum: type[Enum]) -> None:
    """Refuse a value that is not one of the enum's, naming the ones that are."""
    allowed = [member.value for member in enum]
    if value not in allowed:
        raise ConfigError(f"{option} must be one of {', '.join(allowed)}, got {value!r}")


def _json_arg(option: str, text: str | None) -> Any:
    """Parse a JSON command-line argument, saying which one was malformed."""
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError as exc:
        raise ConfigError(f"{option} is not valid JSON: {exc}") from exc


DATA_OPT = typer.Option(".annex-data", "--data", "-d", help="database directory")


@app.command()
def version() -> None:
    """Print the engine version."""
    console.print(f"annex {__version__}")


@app.command("list")
def list_collections(data: str = DATA_OPT) -> None:
    """List collections."""
    names = _db(data).list_collections()
    if not names:
        console.print("[yellow]no collections[/yellow]")
        return
    for name in names:
        console.print(f"- {name}")


@app.command()
def create(
    name: str,
    dim: int = typer.Option(..., "--dim", help="vector dimensionality"),
    metric: str = typer.Option("cosine", help="cosine | l2 | dot"),
    index: str = typer.Option("hnsw", help="flat | hnsw | hnsw_pq"),
    data: str = DATA_OPT,
) -> None:
    """Create a collection."""
    _choice("--metric", metric, Metric)
    _choice("--index", index, IndexKind)
    if dim < 1:
        raise ConfigError(f"--dim must be at least 1, got {dim}")
    db = _db(data, create=True)
    existed = name in db.list_collections()
    coll = db.create_collection(name, dim, metric=metric, index=index)
    cfg = coll.config
    if (cfg.dim, cfg.metric.value, cfg.index.value) != (dim, metric, index):
        # the engine hands back an existing collection as it is; saying "created" with the
        # requested values would describe a collection that does not exist
        coll.close()
        raise ConfigError(
            f"collection {name!r} already exists with dim={cfg.dim} metric={cfg.metric.value} "
            f"index={cfg.index.value}"
        )
    verb = "exists" if existed else "created"
    console.print(f"[green]{verb}[/green] {name} dim={dim} metric={metric} index={index}")
    coll.close()


@app.command()
def ingest(
    name: str,
    path: Path = typer.Argument(..., help="JSONL file with id/vector/metadata/text"),
    data: str = DATA_OPT,
    batch: int = typer.Option(1000, help="records per flush"),
) -> None:
    """Bulk-load a JSONL file into a collection."""
    coll = _db(data).open_collection(name)
    buffer: list[dict[str, Any]] = []
    total = 0
    # UTF-8 whatever the locale is, and a byte order mark is not part of the first line
    with path.open(encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            buffer.append(json.loads(line))
            if len(buffer) >= batch:
                total += coll.upsert_many(buffer)
                buffer.clear()
    if buffer:
        total += coll.upsert_many(buffer)
    coll.flush()
    coll.close()
    console.print(f"[green]ingested[/green] {total} documents into {name}")


@app.command("import")
def import_cmd(
    name: str,
    source: Path = typer.Argument(
        ..., help="a .jsonl, .npy/.npz, FAISS index or hnswlib index file"
    ),
    data: str = DATA_OPT,
    fmt: str = typer.Option("auto", "--format", help="auto, jsonl, npy, faiss or hnswlib"),
    metric: str | None = typer.Option(
        None,
        help="l2, cosine or dot: a property of the source, never guessed "
        "(cosine unless the source says otherwise: a FAISS file names its own)",
    ),
    index: str = typer.Option("hnsw", help="hnsw or flat"),
    dim: int = typer.Option(0, help="vector size (hnswlib files only)"),
    atomic: bool | None = typer.Option(
        None,
        "--atomic/--no-atomic",
        help="all of the source or nothing (the default for a new collection; into an existing one, rows are "
        "written in batches unless --atomic, which holds the source in memory)",
    ),
    on_duplicate: str = typer.Option(
        "last", help="for an id the source gives twice: last, first or error"
    ),
) -> None:
    """Import vectors from another system (see docs/MIGRATION.md)."""
    from . import migrate

    if metric is not None:
        _choice("--metric", metric, Metric)
    _choice("--index", index, IndexKind)
    if on_duplicate not in migrate.ON_DUPLICATE:
        raise ConfigError(
            f"--on-duplicate must be one of {', '.join(migrate.ON_DUPLICATE)}, got {on_duplicate!r}"
        )
    how: dict[str, Any] = {"index": index, "atomic": atomic, "on_duplicate": on_duplicate}
    kind = fmt
    if kind == "auto":
        kind = {".jsonl": "jsonl", ".npy": "npy", ".npz": "npy", ".bin": "hnswlib"}.get(
            source.suffix, "faiss"
        )
    # every refusal that needs no database comes before one is opened: opening makes the directory
    if kind not in ("jsonl", "npy", "faiss", "hnswlib"):
        raise _fail(f"unknown format {kind!r}")
    if kind == "hnswlib" and dim < 1:
        raise _fail("an hnswlib file needs --dim")
    if not source.exists():
        raise _fail(f"no such file: {source}")
    if source.is_dir():
        raise _fail(f"{source} is a directory, not a file")
    # a database this command makes is removed again if nothing came of it
    made = not Path(data).exists()
    db = _db(data, create=True)
    try:
        if kind == "jsonl":
            rep = migrate.import_jsonl(db, name, source, metric=metric or "cosine", **how)
        elif kind == "npy":
            rep = migrate.import_npy(db, name, source, metric=metric or "cosine", **how)
        elif kind == "faiss":
            rep = migrate.import_faiss(db, name, source, metric=metric, **how)
        else:
            space = {"l2": "l2", "dot": "ip", "cosine": "cosine"}[metric or "cosine"]
            rep = migrate.import_hnswlib(db, name, source, dim=dim, space=space, **how)
    except ImportError as exc:
        # faiss or hnswlib is not installed: say so, as for any other refusal
        raise ConfigError(str(exc)) from exc
    finally:
        db.close()
        if made:
            _remove_if_empty(Path(data))
    # the report quotes ids and field names from the file, which may look like markup
    console.print(f"[green]{escape(str(rep))}[/green]")
    for line in rep.skipped[:10] + rep.notes[:10]:
        console.print(f"  {escape(line)}")


def _remove_if_empty(path: Path) -> None:
    """Remove a database directory that holds no collection (only the lock file ``Database`` leaves)."""
    try:
        if path.is_dir() and not any(p.name != "annex.lock" for p in path.iterdir()):
            shutil.rmtree(path)
    except OSError:
        # leaving an empty directory behind is harmless; failing the import for it is not
        pass


@app.command()
def query(
    name: str,
    text: str = typer.Option(None, "--text", "-t", help="lexical / hybrid query"),
    vector: str = typer.Option(None, "--vector", help="JSON array query vector"),
    k: int = typer.Option(10, "-k"),
    filter_: str = typer.Option(None, "--filter", help="JSON metadata filter"),
    ef: int | None = typer.Option(None, "--ef"),
    data: str = DATA_OPT,
) -> None:
    """Search a collection and print the result table plus the query plan."""
    query_vector = _json_arg("--vector", vector)
    query_filter = _json_arg("--filter", filter_)
    coll = _db(data).open_collection(name)
    res = coll.search(query_vector, text=text, k=k, filter=query_filter, ef=ef)
    table = Table(title=f"{name}: top {len(res)} ({res.took_ms:.2f} ms)")
    table.add_column("#", justify="right")
    table.add_column("id")
    table.add_column("score", justify="right")
    table.add_column("text", overflow="ellipsis", max_width=48)
    for i, hit in enumerate(res.hits, 1):
        table.add_row(str(i), hit.id, f"{hit.score:.4f}", hit.text or "")
    console.print(table)
    console.print(f"[dim]plan:[/dim] {json.dumps(res.plan)}")
    coll.close()


_MAX_BATCH = 1000  # queries in one batch, as over HTTP


def _read_queries(path: str) -> np.ndarray:
    """The query vectors in ``path``: a ``.npy`` matrix, or JSON lines / a JSON array holding one vector per row."""
    source = Path(path)
    if source.suffix == ".npy":
        raw: Any = np.load(source, allow_pickle=False)
    else:
        text = source.read_text(encoding="utf-8")
        raw = (
            json.loads(text)
            if text.lstrip().startswith("[[")
            else [json.loads(line) for line in text.splitlines() if line.strip()]
        )
    return np.asarray(raw, dtype=np.float32)


@app.command("query-many")
def query_many(
    name: str,
    vectors: str = typer.Option(
        ..., "--vectors", help="a .npy matrix, or a .jsonl/.json file of vectors"
    ),
    k: int = typer.Option(10, "-k"),
    filter_: str = typer.Option(None, "--filter", help="JSON metadata filter"),
    ef: int | None = typer.Option(None, "--ef"),
    out: str = typer.Option(
        None, "--out", help="write the answers (ids, scores, versions) here as JSON"
    ),
    data: str = DATA_OPT,
) -> None:
    """Search with many query vectors on one snapshot; row i is what `query --vector` returns for vector i."""
    if out is not None and Path(out).exists():
        raise ConfigError(f"{out} already exists; name a file that does not")
    queries = _read_queries(vectors)
    if queries.ndim == 2 and len(queries) > _MAX_BATCH:
        raise ConfigError(f"at most {_MAX_BATCH} queries in one batch, got {len(queries)}")
    coll = _db(data).open_collection(name)
    try:
        res = coll.search_many(queries, k=k, filter=_json_arg("--filter", filter_), ef=ef)
    finally:
        coll.close()
    if out is not None:
        payload = {
            "ids": res.ids,
            "scores": res.scores,
            "versions": res.versions,
            "took_ms": res.took_ms,
            "plan": res.plan,
        }
        Path(out).write_text(json.dumps(payload), encoding="utf-8")
    n = len(res)
    console.print(
        f"{n} queries, k={k}: {res.took_ms:.2f} ms ({res.took_ms / max(n, 1):.3f} ms each)"
        + (f"; answers in {out}" if out is not None else "")
    )


@app.command("recall-report")
def recall_report_cmd(
    name: str,
    vectors: str = typer.Option(
        ...,
        "--vectors",
        help="query vectors drawn like the queries you care about (.npy, .json, .jsonl)",
    ),
    k: int = typer.Option(10, "-k"),
    ef: int | None = typer.Option(None, "--ef"),
    filter_: str = typer.Option(None, "--filter", help="JSON metadata filter"),
    level: float = typer.Option(0.95, "--level", help="confidence level of the interval"),
    resamples: int = typer.Option(2000, "--resamples"),
    seed: int = typer.Option(0, "--seed"),
    signing_key: str = typer.Option(
        None,
        "--signing-key",
        help="an existing signing key file (64 hex digits, mode 0600) to sign the report with",
    ),
    out: str = typer.Option(..., "--out", help="write the report here as JSON (must not exist)"),
    data: str = DATA_OPT,
) -> None:
    """Measure the recall of the graph search on these queries against the certified exact answer, on one snapshot."""
    from .recall import MAX_QUERIES, recall_report
    from .signing import load as load_signing_key

    if Path(out).exists():
        raise ConfigError(f"{out} already exists; name a file that does not")
    key = None
    if signing_key is not None:
        key = load_signing_key(signing_key)
    queries = _read_queries(vectors)
    if queries.ndim == 2 and len(queries) > MAX_QUERIES:
        raise ConfigError(f"at most {MAX_QUERIES} queries, got {len(queries)}")
    coll = _db(data).open_collection(name)
    try:
        if key is not None:
            coll.signing_key = key
        report = recall_report(
            coll, queries, k=k, ef=ef, filter=_json_arg("--filter", filter_), level=level,
            resamples=resamples, seed=seed,
        )  # fmt: skip
    finally:
        coll.close()
    Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    r = report["recall"]
    iv = r["interval"]
    console.print(
        f"recall {r['mean']:.4f}, {iv['level']:.0%} interval [{iv['lo']:.4f}, {iv['hi']:.4f}] over "
        f"{report['queries']['count']} queries (k={k}, ef={report['ef']}, {report['scope']['rows']} rows, "
        f"snapshot {report['snapshot']}){'; signed by ' + report['signature']['key_id'] if 'signature' in report else ''}; "
        f"report in {out}"
    )


@app.command()
def coverage(
    name: str,
    out: str = typer.Option(
        None, "--out", help="write the full result here as JSON (must not exist)"
    ),
    data: str = DATA_OPT,
) -> None:
    """Check that the graph reaches every visible row; name the rows it does not. Exit 1 if it does not."""
    from .coverage import graph_coverage

    if out is not None and Path(out).exists():
        raise ConfigError(f"{out} already exists; name a file that does not")
    coll = _db(data).open_collection(name)
    try:
        cov = graph_coverage(coll)
    finally:
        coll.close()
    if out is not None:
        Path(out).write_text(json.dumps(cov, indent=1), encoding="utf-8")
    console.print(
        f"{cov['rows']} rows visible at snapshot {cov['snapshot']}: {cov['in_graph']} in the graph, "
        f"{cov['reachable']} reachable from its entry point ({cov['graph']})"
    )
    if not cov["ok"]:
        for label in ("missing", "unreachable"):
            if cov[label]:
                console.print(f"{label}: {', '.join(cov[label])}")
        raise typer.Exit(1)
    console.print("covered")


@app.command("recall-check")
def recall_check_cmd(
    report: str = typer.Argument(..., help="a report written by recall-report"),
    vectors: str = typer.Option(None, "--vectors", help="the queries, to check their digest"),
    name: str = typer.Option(
        None,
        "--collection",
        help="repeat the measurement on this collection if it is still at the report's snapshot",
    ),
    trust: list[str] = typer.Option(
        None, "--trust", help="a public key (hex) the signature must come from; repeatable"
    ),
    data: str = DATA_OPT,
) -> None:
    """Check a recall report: its numbers from its own per-query counts, its signature, and optionally the measurement."""
    from .recall import verify_recall_report

    try:
        doc = json.loads(Path(report).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read a report from {report}: {exc}") from exc
    queries = _read_queries(vectors) if vectors is not None else None
    coll = None
    if name is not None:
        if queries is None:
            raise ConfigError("--collection needs --vectors")
        coll = _db(data).open_collection(name)
    try:
        res = verify_recall_report(
            doc, col=coll, vectors=queries, trusted_keys=list(trust) if trust else None
        )
    finally:
        if coll is not None:
            coll.close()
    for check, ok, detail in res["checks"]:
        console.print(f"{'ok  ' if ok else 'FAIL'} {check}: {detail}")
    if not res["ok"]:
        raise typer.Exit(1)


@app.command()
def stats(name: str = typer.Argument(None), data: str = DATA_OPT) -> None:
    """Show engine statistics."""
    db = _db(data)
    payload = db.open_collection(name).stats() if name else db.stats()
    console.print_json(json.dumps(payload, default=str))


@app.command()
def vacuum(name: str, data: str = DATA_OPT) -> None:
    """Reclaim dead MVCC versions."""
    coll = _db(data).open_collection(name)
    console.print(f"reclaimed {coll.vacuum()} versions")
    coll.close()


@app.command()
def erase(
    name: str,
    ids: list[str] = typer.Argument(..., help="document ids to erase"),
    data: str = DATA_OPT,
) -> None:
    """Erase documents and every copy the engine holds of them; prints the receipt."""
    coll = _db(data).open_collection(name)
    receipt = coll.erase_many(ids)
    console.print_json(json.dumps(receipt.as_dict()))
    coll.close()


@app.command()
def restore(
    name: str,
    backup: str = typer.Option(..., help="data directory of the restored backup"),
    live: str = typer.Option(..., help="data directory whose erasure journal must be replayed"),
) -> None:
    """Open a restored backup, first performing every erasure the live copy made since."""
    journal = _db(live).open_collection(name).erasure_journal()
    coll = _db(backup).open_collection(name, erasures=journal)
    console.print(f"replayed {len(journal)} erasures; {len(coll)} documents served")
    coll.close()


@app.command()
def bench(
    n: int = typer.Option(20_000, "--n"),
    dim: int = typer.Option(128, "--dim"),
    queries: int = typer.Option(200, "--queries"),
    k: int = typer.Option(10, "-k"),
) -> None:
    """Run the built-in recall / latency benchmark."""
    from .bench.suite import run_suite

    for res in run_suite(n, dim, queries, k):
        console.print(res.row())


@app.command("kernel")
def kernel_cmd(
    bench_: bool = typer.Option(
        False, "--bench", help="time the native kernel against the pure-Python path on this machine"
    ),
    n: int = typer.Option(20_000, "--n", help="rows of the exact search"),
    graph_n: int = typer.Option(
        500, "--graph-n", help="rows of the graph (building it in Python is slow)"
    ),
    dim: int = typer.Option(128, "--dim"),
    queries: int = typer.Option(50, "--queries"),
    k: int = typer.Option(10, "-k"),
    metric: str = typer.Option("cosine", help="cosine | l2 | dot"),
) -> None:
    """Say which backend is active, and why if it is not the native one. With --bench, time both and check that their
    answers are bit for bit the same (exit 1 if they are not)."""
    from . import kernel
    from .index.factory import python_graph_reason

    _choice("--metric", metric, Metric)
    sizes = (("--n", n), ("--graph-n", graph_n), ("--dim", dim), ("--queries", queries), ("-k", k))
    for option, value in sizes:
        if value < 1:
            raise ConfigError(f"{option} must be at least 1, got {value}")
    state = kernel.info()
    typer.echo(f"annex        {__version__}")
    if kernel.HAS_NATIVE:
        forced = os.environ.get("ANNEX_KERNEL_ISA")
        typer.echo(
            f"backend      rust: annex-kernel {kernel.NATIVE_VERSION}, {state['isa']}"
            + (f" (ANNEX_KERNEL_ISA={forced})" if forced else "")
        )
    else:
        typer.echo("backend      numpy")
        typer.echo(f"reason       {state['native_reason']}")
        if kernel.NATIVE_ERROR is not None:
            typer.echo(f"error        {kernel.NATIVE_ERROR}")
    why = python_graph_reason()
    typer.echo("graph        " + ("native" if why is None else f"python: {why}"))
    if why is None:
        typer.echo(f"bulk build   {'yes' if kernel.HAS_BULK_BUILD else 'no: one point at a time'}")
        typer.echo(
            f"batch search {'yes' if kernel.HAS_BATCH_SEARCH else 'no: one query at a time'}"
        )
    typer.echo("answers      the same on every backend: canonical float64 scores")
    if not kernel.HAS_NATIVE:
        typer.echo("to build     make kernel  (needs Rust; see kernel/README.md)")
    if not bench_:
        return

    from .bench.backends import compare

    typer.echo(f"\nbenchmark: random {dim}-d unit vectors, {queries} queries, k={k}, {metric}")
    typer.echo("(building the graph in Python is the slow part: tens of seconds for 1,000 rows)")
    result = compare(n=n, graph_rows=graph_n, dim=dim, queries=queries, k=k, metric=Metric(metric))
    typer.echo(f"{'operation':<30}{'python':>12}{'rust':>12}{'speedup':>10}")
    for row in result["rows"]:
        native = row["native_ms"]
        typer.echo(
            f"{row['operation']:<30}{row['python_ms']:>10.3f}ms"
            + (
                f"{'-':>12}{'-':>10}"
                if native is None
                else f"{native:>10.3f}ms{row['python_ms'] / native:>9.1f}x"
            )
        )
    if result["differences"] is None:
        typer.echo("no native kernel to compare with")
    elif result["differences"]:
        for line in result["differences"]:
            typer.echo(f"DIFFERENT: {line}", err=True)
        raise typer.Exit(1)
    else:
        typer.echo(
            f"answers identical on both backends, bit for bit ({', '.join(result['checked'])})"
        )


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8080,
    data: str = DATA_OPT,
    allow_unauthenticated: bool = typer.Option(
        False, help="serve non-loopback clients without ANNEX_API_KEY (not recommended)"
    ),
    principals: Path = typer.Option(
        None, "--principals", help="principals JSON file: serve in authority (scoped) mode"
    ),
) -> None:
    """Serve the HTTP API. Without ANNEX_API_KEY only loopback clients are answered."""
    import uvicorn

    from .server.app import create_app

    try:
        authority = Authority.load(principals) if principals else None
        app_ = create_app(
            Database(data), allow_unauthenticated=allow_unauthenticated, authority=authority
        )
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    uvicorn.run(app_, host=host, port=port)


@app.command("mcp")
def mcp_cmd(
    path: Path = typer.Option(None, "--path", help="database directory"),
    principals: Path = typer.Option(None, "--principals", help="principals JSON file"),
    key_env: str = typer.Option(
        "ANNEX_MCP_KEY", "--key-env", help="environment variable holding the principal's API key"
    ),
    read_only: bool = typer.Option(False, "--read-only", help="refuse write, delete and promote"),
    embedder: str = typer.Option(None, "--embedder", help="server-side text embedder: hash"),
    print_descriptors: bool = typer.Option(
        False, "--print-descriptors", help="print the tool descriptors and their digest, then exit"
    ),
) -> None:
    """Serve ANNEX as MCP tools over stdio for one authenticated principal."""
    from .mcp import (
        DESCRIPTOR_DIGEST,
        DESCRIPTOR_VERSION,
        TOOLS,
        DimEmbedder,
        McpServer,
        hash_embedder,
    )

    if print_descriptors:
        doc = {"version": DESCRIPTOR_VERSION, "digest": DESCRIPTOR_DIGEST, "tools": TOOLS}
        typer.echo(json.dumps(doc, indent=2, sort_keys=True))
        return
    if path is None or principals is None:
        typer.echo("error: --path and --principals are required", err=True)
        raise typer.Exit(2)
    if embedder not in (None, "hash"):
        typer.echo("error: --embedder must be 'hash'", err=True)
        raise typer.Exit(2)
    try:
        # the key comes from the environment, never argv, where other users' `ps` would show it
        principal = Authority.load(principals).authenticate(os.environ.get(key_env))
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if principal is None:
        typer.echo(f"error: authentication failed (key from ${key_env})", err=True)
        raise typer.Exit(2)
    if not path.is_dir():  # Database() would create it, and an agent's memory is not a typo
        typer.echo(f"error: no database at {path}", err=True)
        raise typer.Exit(2)
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    server = McpServer(
        Database(path),
        principal,
        read_only=read_only,
        embedder=DimEmbedder(hash_embedder) if embedder == "hash" else None,
    )
    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # a stray print must not corrupt the protocol stream
    server.serve(sys.stdin.buffer, out)


FILE_OPT = typer.Option(..., "--file", help="principals JSON file")


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(1)


@principal_app.command("new")
def principal_new(
    id_: str = typer.Argument(..., metavar="ID", help="principal id"),
    write: list[str] = typer.Option([], "--write", help="scope (or prefix*) it may write"),
    read: list[str] = typer.Option([], "--read", help="scope (or prefix*) it may read"),
    promote: list[str] = typer.Option(
        [], "--promote", help="scope (or prefix*) it may promote into"
    ),
    admin: bool = typer.Option(False, "--admin", help="manage collections; read/remove anywhere"),
    cluster: bool = typer.Option(False, "--cluster", help="may speak Raft"),
    collections: list[str] = typer.Option([], "--collections", help="collections it may use"),
    sources: str | None = typer.Option(
        None,
        "--sources",
        help="comma-separated source classes it may write (observed, told, inferred, summarised); "
        "default observed,inferred",
    ),
    requests_per_minute: int | None = typer.Option(
        None, "--requests-per-minute", help="request budget"
    ),
    write_records_per_minute: int = typer.Option(
        None, "--write-records-per-minute", help="records it may write per minute"
    ),
    max_records: int | None = typer.Option(None, "--max-records", help="live records it may own"),
    max_k: int | None = typer.Option(None, "--max-k", help="largest k it may search with"),
    file: Path = FILE_OPT,
) -> None:
    """Add a principal to a principals file and print its API key (shown once, never stored)."""
    if file.exists():
        try:
            doc = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise _fail(f"cannot read {file}: {exc}") from exc
        if not isinstance(doc, dict) or not isinstance(doc.get("principals"), list):
            raise _fail(f'{file} is not a principals file ({{"principals": [...]}})')
    else:
        doc = {"principals": []}
    if any(isinstance(e, dict) and e.get("id") == id_ for e in doc["principals"]):
        raise _fail(f"principal {id_!r} already exists in {file}")
    granted: list[str] | None = None
    if sources is not None:
        granted = [part.strip() for part in sources.split(",")]
        if any(c not in SOURCES for c in granted) or len(set(granted)) != len(granted):
            raise _fail(
                f"--sources must name some of {', '.join(SOURCES)}, each at most once; "
                f"got {sources!r}"
            )
    key, digest = new_credentials()
    entry: dict[str, Any] = {"id": id_, "key_sha256": digest}
    if granted is not None:
        entry["sources"] = granted  # absent means the default classes; it is not written then
    for name, value in (
        ("write", write),
        ("read", read),
        ("promote", promote),
        ("admin", admin),
        ("cluster", cluster),
        ("collections", collections),
    ):
        if value:
            entry[name] = list(value) if isinstance(value, list) else value
    limits = {
        name: value
        for name, value in (
            ("requests_per_minute", requests_per_minute),
            ("write_records_per_minute", write_records_per_minute),
            ("max_records", max_records),
            ("max_k", max_k),
        )
        if value is not None
    }
    if limits:
        entry["limits"] = limits  # a bad value is refused by Authority.load below
    doc["principals"].append(entry)
    tmp = file.with_name(file.name + ".tmp")
    try:
        # A new file, never one that is there already: a leftover or planted name (a symlink) would otherwise be
        # followed, written through, chmod-ed, and then renamed into place as the principals file itself.
        tmp.unlink(missing_ok=True)
        fd = os.open(
            tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            # the umask can only remove bits; this states the mode exactly
            if hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), 0o600)
            json.dump(doc, fh, indent=2)
            fh.write("\n")
        Authority.load(tmp)  # validate the whole file before it replaces the real one
        os.replace(tmp, file)
    except ConfigError as exc:
        tmp.unlink(missing_ok=True)
        raise _fail(str(exc)) from exc
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise _fail(f"cannot write {file}: {exc}") from exc
    typer.echo(f"principal {id_!r} added to {file}")
    typer.echo(f"API key (shown once, not stored; only its hash is kept): {key}")


@principal_app.command("list")
def principal_list(file: Path = FILE_OPT) -> None:
    """List the principals in a file (never keys or hashes)."""
    try:
        authority = Authority.load(file)
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    table = Table(title=str(file))
    for col in ("id", "write", "read", "promote", "sources", "admin", "cluster", "limits"):
        table.add_column(col)
    for p in authority.principals():
        table.add_row(
            p.id,
            ", ".join(p.write),
            ", ".join(p.read),
            ", ".join(p.promote),
            ", ".join(p.sources),
            "yes" if p.admin else "",
            "yes" if p.cluster else "",
            ", ".join(f"{k}={v}" for k, v in asdict(p.limits).items() if v is not None),
        )
    Console(width=200).print(table)


CLUSTER_FILE_OPT = typer.Option(..., "--file", help="cluster JSON file: node ids and public keys")


@cluster_app.command("key")
def cluster_key(
    key_file: Path = typer.Option(..., "--key-file", help="this node's private key file"),
) -> None:
    """Print this node's public key, first creating its private key if there is none. Run it on the node itself: the
    private key never has to leave it."""
    from .signing import load_or_create

    typer.echo(load_or_create(key_file).public_hex)


@cluster_app.command("trust")
def cluster_trust(
    node_id: str = typer.Argument(..., metavar="ID", help="node id"),
    public_key: str = typer.Argument(..., help="its public key, as `annex cluster key` prints it"),
    replace: bool = typer.Option(
        False, "--replace", help="give a node already in the file a new key"
    ),
    file: Path = CLUSTER_FILE_OPT,
) -> None:
    """Add a node and its public key to a cluster file. Every node needs the same file."""
    from .cluster.identity import load_nodes, save_nodes

    nodes = load_nodes(file) if os.path.lexists(file) else {}
    if node_id in nodes and not replace:
        raise _fail(f"node {node_id!r} is already in {file} (--replace gives it a new key)")
    save_nodes(file, {**nodes, node_id: public_key.strip().lower()})
    typer.echo(f"node {node_id!r} is in {file}")


@cluster_app.command("list")
def cluster_list(file: Path = CLUSTER_FILE_OPT) -> None:
    """List the nodes in a cluster file with their public keys."""
    from .cluster.identity import load_nodes

    for node_id, public in load_nodes(file).items():
        typer.echo(f"{node_id}  {public}")


def main() -> None:  # pragma: no cover - entry point
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
