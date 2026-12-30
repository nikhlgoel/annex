# Storage format and durability

## Directory layout

```
<database>/
├── <collection>/
│   ├── collection.json          # immutable CollectionConfig
│   └── data/
│       ├── MANIFEST.json        # segment list + last sequence number
│       ├── wal.log              # append-only write-ahead log
│       ├── graph.agrf           # saved HNSW graph, a cache (1,000 rows or more)
│       └── seg-000000-*.aseg    # immutable segments
└── .import-staging/             # only while an atomic import builds a new collection
```

A collection built in `.import-staging` has the same layout. When it is complete its directory is renamed to the
collection's name, which is the one step that makes it exist. What a killed process left there is shredded at the next
open of the database (the directory lock shows nobody is building in it).

## WAL frame

```
offset  size  field
0       4     magic  = "AWAL"
4       2     version (u16)
6       1     type    (1=PUT 2=DELETE 3=CHECKPOINT 4=TXN_COMMIT)
7       1     flags
8       8     seq     (u64, the engine's logical clock)
16      4     payload length (u32)
20      4     crc32 over bytes [0,20) ++ payload
24      n     payload
```

`PUT` payload: `len+id | dim | float32[dim] | len+metadata-json | len+text | has_text`.
`DELETE` payload: `len+id`.

Covering the header in the CRC means a bit-flip in `seq` or `length` is caught,
not just a corrupted payload.

## Segment file

```
"ASEG" | u32 header-length | header-json | float32[n,dim] | jsonl entries
```

The header carries `dim`, record and vector counts, `min_seq`, `max_seq` and a
CRC32 of the vector block. Entries are one JSON object per line
(`id, seq, deleted, metadata, text, row`), where `row` indexes the vector block
(`-1` for a tombstone). Segments are written to `*.tmp`, `fsync`-ed, then
`os.replace`-d — atomic on POSIX.

## Saved graph

```
"ANNEXGR1" | u32 header-length | header-json | 32-byte code | columns
```

The columns are little-endian arrays: per row the sequence number (`0` if its record was replaced or deleted), an
8-byte keyed digest of its vector, the row that carries it, its level and its parent; then the length of every
neighbour list and the lists. There are no vectors, ids or text in it. The code covers what
precedes it, with a BLAKE2b keyed with a secret kept outside the database (`SECURITY.md`); the header holds the length
of every column and a BLAKE2b digest of them all.

It is written when a collection is closed, if rows were added since the last save or were taken out at the open, and after
an open or a write once a quarter more rows (at least 1,000) have been added since the last save. It goes to `graph.agrf.tmp`, is `fsync`-ed and then replaces the old file, which is
removed first: a crash in between costs a build, never data. A save that fails removes what it wrote and is tried again
when the collection is closed or has grown by another quarter. Product-quantised collections have no such file.

## Durability guarantees

| Guarantee | Mechanism |
|---|---|
| An acknowledged write survives a process crash | WAL append + `flush()` before returning |
| An acknowledged write survives a machine crash | `StorageConfig(wal_sync=True)` → `fsync` per append |
| A torn write never corrupts the database | CRC32 per frame; replay truncates at the first bad frame |
| A crash during flush never loses data | The WAL is only rotated *after* the segment is `fsync`-ed and renamed |
| Segment bit-rot is detected | Vector-block CRC verified at open |

On macOS `fsync` leaves data in the drive's volatile cache, so every `fsync` here, directory syncs included, is
followed by `fcntl(F_FULLFSYNC)` (`src/annex/storage/durable.py`). On an Apple M2's internal drive that takes a synced
upsert from 0.07 ms to 2.7 ms and a one-write transaction from 0.4 ms to 9.6 ms; unsynced upserts are unchanged. A
filesystem that does not support the call gets `fsync` alone.

Default is `wal_sync=False`: durable against process crash, not against power
loss. That is the correct default for an embedded engine and the wrong one for a
system of record — flip it in `StorageConfig`.

## Compaction

Flush writes one segment per memtable. When the segment count reaches
`compaction_trigger`, a **full** compaction merges every segment: for each id the
highest `seq` wins, and tombstones are dropped entirely. Dropping a tombstone is
only safe in a full compaction — a partial merge could resurrect an older row
hidden by that tombstone.

## Recovery procedure

1. Read `MANIFEST.json` (segment list, last checkpointed `seq`).
2. Replay segments oldest-first into the merged view; higher `seq` wins.
3. Replay the WAL tail; every frame re-applies its mutation and advances `seq`.
4. On a CRC failure: truncate the WAL at that offset and stop — those bytes were
   never acknowledged to a client.
5. A transaction's frames are applied only if its `TXN_COMMIT` follows. A log that ends in frames without one is
   replaced before anything else is written (the committed records are flushed to a segment first), so a later
   commit marker cannot commit them.
6. The collection rebuilds its BM25 index and MVCC tables from the recovered
   records, deterministically. Its HNSW graph is loaded from `graph.agrf` if the
   file is authentic, has the collection's parameters, predates no erasure and
   matches the recovered records: rows whose record is gone are taken out, newer
   records are inserted. Otherwise the graph is built from the records, also
   deterministically. It is built, too, when more rows have left it since the
   last build than half of those that stay.

A loaded graph is the one the process had when it saved, which need not be the
one a build gives. Scores, exact answers and certified answers do not depend on
it; an approximate search may return other near neighbours than a copy of the
database that built its graph.
