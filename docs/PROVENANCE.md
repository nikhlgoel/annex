# Provenance: who made this, and when, in a way you can check

Annex is written and maintained by [NikhlGoel](https://github.com/nikhlgoel). This page lists the records that
show it, which of them the author cannot alter, and how to check each.

## The facts

| | |
|---|---|
| Repository created on GitHub | 2026-09-08T10:17:36Z (GitHub API, `created_at`) |
| First commit in the history | `6e0f72f61cbd39ea2364ff5647619cf26dd755f7`, author date 2026-09-08T11:08:46Z |
| State recorded on 2026-12-03 | `main` = `60ff4c19a4c865a90bd99031acd6c5b6d231ba07`, tree `7a02cc061e545eae43d55a8d10571bb00e45791c`, 141 commits |

## What the dates in a git history are worth

Little, on their own. A commit's author and committer dates are fields its creator sets, and a commit hash
only proves that history was not changed *relative to a hash you already trust*. Anyone can build a repository
whose commits carry earlier dates. What cannot be set by the author is a record **made by someone else at a known
time**. These exist for this repository:

1. **GitHub's own records.** The repository's creation time and its event log belong to GitHub, not to the
   author. (They show that the repository is a single, continuous one and not a re-upload.)
2. **Software Heritage**, the public, permanent archive of source code: a save request was accepted on
   2026-12-03T16:47:53Z (request id 2722185) and the repository was archived at 2026-12-03T16:47:54Z, as snapshot
   `swh:1:snp:232220d7554d7ea07922d686fc784fb06fb65cbc`. The archive keeps it permanently under that identifier
   and visit date: <https://archive.softwareheritage.org/swh:1:snp:232220d7554d7ea07922d686fc784fb06fb65cbc>
   (the history of visits: <https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/nikhlgoel/annex>).
3. **OpenTimestamps**, a proof anchored in the Bitcoin blockchain. [`provenance/main-60ff4c1.txt`](provenance/main-60ff4c1.txt)
   records the commit and tree above; its SHA-256 is
   `004bbd6e1e5256780f271681b408c09757f64513e7a9ba87531bc69e0b4b530f`, and
   [`provenance/main-60ff4c1.txt.ots`](provenance/main-60ff4c1.txt.ots) is the proof. It starts as *pending*
   (calendar servers have the hash) and becomes a Bitcoin attestation within hours once `ots upgrade` is run.
   Check it with `pip install opentimestamps-client` and `ots verify docs/provenance/main-60ff4c1.txt.ots`.
   The file lists only hashes and dates.

## One disclosed rewrite

On 2026-12-02, **before the repository was made public**, the history was rewritten once: every commit's author
and committer was set to `NikhlGoel <250868515+nikhlgoel@users.noreply.github.com>`, and `Co-Authored-By` and
session-link trailers that development tooling had added to 7 commit messages were removed. Contents, dates and
the order of commits are unchanged: every commit's tree, author date and committer date were compared with the
original, one by one, and all 129 matched. (Commit ids changed as a consequence, and the ids cited in the docs were
updated.) A full backup of the earlier state was kept by the author.

## What is not yet in place

Commits are not cryptographically signed, so GitHub does not show them as "Verified". Release tags will be signed
when the first release is cut. Until then the timestamps above are the strongest evidence of priority, and they are
independent of the author.
