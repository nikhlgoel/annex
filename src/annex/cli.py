"""``annex`` command line interface.

Examples
--------
::

    annex create papers --dim 384 --index hnsw
    annex ingest papers documents.jsonl --text-field abstract
    annex query papers --text "graph neural networks" --k 5
    annex stats papers
    annex bench --n 20000 --dim 128
    annex serve --port 8080
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click
import typer
from rich.console import Console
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

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except (AnnexError, ValueError, OSError) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc


app = typer.Typer(add_completion=False, help="Annex vector search engine", cls=_CleanErrors)
principal_app = typer.Typer(add_completion=False, help="Manage principals files (authority mode)")
app.add_typer(principal_app, name="principal")
console = Console()


def _db(path: str, *, create: bool = False) -> Database:
    """Open the database at ``path``. Only ``create`` and ``import`` may make a new one: for every other command
    a missing directory is a typo, and opening it would leave an empty database behind."""
    if not create and not Path(path).is_dir():
        raise NotFoundError(f"no database at {path} (`annex create` or `annex import` makes one)")
    return Database(path)


def _choice(option: str, value: str, enum: type) -> None:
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
    with path.open() as fh:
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
    metric: str = typer.Option(
        "cosine", help="l2, cosine or dot: a property of the source, never guessed"
    ),
    index: str = typer.Option("hnsw", help="hnsw or flat"),
    dim: int = typer.Option(0, help="vector size (hnswlib files only)"),
) -> None:
    """Import vectors from another system (see docs/MIGRATION.md)."""
    from . import migrate

    _choice("--metric", metric, Metric)
    _choice("--index", index, IndexKind)
    kind = fmt
    if kind == "auto":
        kind = {".jsonl": "jsonl", ".npy": "npy", ".npz": "npy", ".bin": "hnswlib"}.get(
            source.suffix, "faiss"
        )
    db = _db(data, create=True)
    try:
        if kind == "jsonl":
            rep = migrate.import_jsonl(db, name, source, metric=metric, index=index)
        elif kind == "npy":
            rep = migrate.import_npy(db, name, source, metric=metric, index=index)
        elif kind == "faiss":
            rep = migrate.import_faiss(
                db, name, source, metric=None if metric == "cosine" else metric, index=index
            )
        elif kind == "hnswlib":
            if dim < 1:
                raise _fail("an hnswlib file needs --dim")
            space = {"l2": "l2", "dot": "ip", "cosine": "cosine"}[metric]
            rep = migrate.import_hnswlib(db, name, source, dim=dim, space=space, index=index)
        else:
            raise _fail(f"unknown format {kind!r}")
    finally:
        db.close()
    console.print(f"[green]{rep}[/green]")
    for line in rep.skipped[:10] + rep.notes[:10]:
        console.print(f"  {line}")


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
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2)
            fh.write("\n")
        os.chmod(tmp, 0o600)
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


def main() -> None:  # pragma: no cover - entry point
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
