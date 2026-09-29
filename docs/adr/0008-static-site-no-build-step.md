# ADR 0008: Ship the project site as static files with no build step

- **Status**: Accepted
- **Date**: 2026-09-08
- **Deciders**: @nikhlgoel

## Context

The project needs a page that explains it in sixty seconds and lets someone try
it without installing anything. The default answer is React plus Vite plus
Tailwind, deployed from a build job.

For a page that is mostly prose, one diagram, two tables and one interactive
widget, that toolchain adds a `node_modules` tree, a lockfile, a build step in
CI, and a second dependency surface for Dependabot to patrol — for a repository
whose headline claim is *one runtime dependency*.

## Decision

`site/` is three files plus data: `index.html`, `styles.css`, and ES modules
loaded directly by the browser. No bundler, no framework, no lockfile. GitHub
Pages publishes the directory as-is.

The interactive demo is a ~300-line JavaScript port of the retrieval path —
hashing embeddings, HNSW with the Algorithm-4 heuristic, BM25, RRF and the
planner — running entirely client-side over a 40-document corpus.

## Alternatives considered

| Option | Why not |
|---|---|
| React + Vite | Build step and dependency tree out of proportion to one page |
| A static-site generator | Same objection, plus a templating language to learn for four sections |
| Call a hosted Annex API from the page | Needs a server, a budget, an abuse story, and it breaks the moment the server is down |
| Compile the Rust kernel to WASM and run the real engine | Genuinely attractive and technically honest. Deferred: it needs the graph and storage layers to cross to WASM, which is a project, not a page. Recorded as a roadmap item |

## Consequences

- The site cannot break the build, because there is no build.
- The demo works offline, on a phone, with no backend, forever.
- **Accepted cost:** the JavaScript port is a second implementation that can
  drift from the Python engine. It is labelled as a port on the page itself,
  and the constants (`K = 60`, `M`, the planner's thresholds) are copied from
  the Python source with a comment saying so.
- **Accepted cost:** the demo's embeddings are a hashing vectoriser, not a
  trained encoder, so its semantic quality is worse than the real engine's. The
  page says this in plain language rather than letting a visitor conclude the
  engine retrieves badly.
