/* A browser port of the Annex retrieval path.
 *
 * This is a faithful re-implementation of the same algorithms the Python engine
 * runs - hashing embeddings, HNSW, BM25, reciprocal rank fusion, and the
 * cost-based planner - in about 300 lines of dependency-free JavaScript, so the
 * demo works with no server and no build step. It is a port, not the engine:
 * the real implementation lives in src/annex/ and is what the benchmarks
 * measure. Where the two could drift, the port follows the Python constants.
 */

import { CORPUS } from "./corpus.js";

const DIM = 96;

/* ------------------------------------------------------------------ text */
const STOPWORDS = new Set(
  ("a an and are as at be but by for from has have he her his i if in into is it its of on or " +
   "she that the their them there these they this to was were will with you your").split(" ")
);
const SUFFIXES = ["ational", "iveness", "ization", "ation", "ingly", "edly", "ing", "ies", "ied",
                  "ess", "ers", "er", "ly", "es", "s"];

export function stem(token) {
  if (token.length <= 3) return token;
  for (const suffix of SUFFIXES) {
    if (token.endsWith(suffix) && token.length - suffix.length >= 3) {
      const base = token.slice(0, -suffix.length);
      return suffix === "ies" || suffix === "ied" ? base + "y" : base;
    }
  }
  return token;
}

export function tokenize(text) {
  return (text.toLowerCase().match(/[\w']+/g) || [])
    .filter((t) => !STOPWORDS.has(t))
    .map(stem);
}

/* ------------------------------------------------------- embeddings */
function hash32(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/** Deterministic signed hashing embedding - a stand-in for a real encoder. */
export function embed(text) {
  const vec = new Float32Array(DIM);
  for (const token of tokenize(text)) {
    const h = hash32(token);
    vec[h % DIM] += 1;
    vec[hash32(token + "#") % DIM] += (h & 1) === 0 ? 0.5 : -0.5;
  }
  let norm = 0;
  for (const v of vec) norm += v * v;
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < DIM; i++) vec[i] /= norm;
  return vec;
}

/** Cosine distance: smaller is nearer, matching the engine's convention. */
export function cosineDistance(a, b) {
  let inner = 0;
  for (let i = 0; i < a.length; i++) inner += a[i] * b[i];
  return 1 - inner;
}

/* -------------------------------------------------------------- HNSW */
export class HNSW {
  constructor({ m = 12, efConstruction = 80, seed = 42 } = {}) {
    this.m = m;
    this.m0 = m * 2;
    this.efConstruction = efConstruction;
    this.levels = new Map();
    this.links = [];
    this.vectors = [];
    this.entry = null;
    this.maxLevel = -1;
    this.mL = 1 / Math.log(m);
    this._seed = seed >>> 0;
    this.distanceCalls = 0;
  }

  _random() {
    // xorshift32: seeded so a reload gives the identical graph
    let x = this._seed;
    x ^= x << 13; x >>>= 0;
    x ^= x >> 17;
    x ^= x << 5; x >>>= 0;
    this._seed = x;
    return x / 4294967296;
  }

  _randomLevel() {
    return Math.floor(-Math.log(Math.max(this._random(), 1e-12)) * this.mL);
  }

  _dist(key, query) {
    this.distanceCalls++;
    return cosineDistance(this.vectors[key], query);
  }

  add(key, vector) {
    this.vectors[key] = vector;
    const level = this._randomLevel();
    this.levels.set(key, level);
    while (this.links.length <= level) this.links.push(new Map());
    for (let l = 0; l <= level; l++) if (!this.links[l].has(key)) this.links[l].set(key, []);

    if (this.entry === null) {
      this.entry = key;
      this.maxLevel = level;
      return;
    }
    let ep = this.entry;
    let epDist = this._dist(ep, vector);
    for (let l = this.maxLevel; l > level; l--) [ep, epDist] = this._descend(vector, ep, epDist, l);

    for (let l = Math.min(level, this.maxLevel); l >= 0; l--) {
      const found = this._searchLayer(vector, [[epDist, ep]], this.efConstruction, l);
      const chosen = this._selectNeighbors(key, found, this.m);
      this.links[l].set(key, chosen.slice());
      const budget = l === 0 ? this.m0 : this.m;
      for (const nb of chosen) {
        const list = this.links[l].get(nb) || [];
        if (!list.includes(key)) list.push(key);
        if (list.length > budget) {
          const pairs = list.map((o) => [cosineDistance(this.vectors[nb], this.vectors[o]), o]);
          this.links[l].set(nb, this._selectNeighbors(nb, pairs, budget));
        } else {
          this.links[l].set(nb, list);
        }
      }
      if (found.length) { found.sort((a, b) => a[0] - b[0]); [epDist, ep] = found[0]; }
    }
    if (level > this.maxLevel) { this.maxLevel = level; this.entry = key; }
  }

  _descend(query, ep, epDist, level) {
    let improved = true;
    while (improved) {
      improved = false;
      for (const nb of this.links[level].get(ep) || []) {
        const d = this._dist(nb, query);
        if (d < epDist) { epDist = d; ep = nb; improved = true; }
      }
    }
    return [ep, epDist];
  }

  /** Beam search on one layer; `allow` filters the result set, not the walk. */
  _searchLayer(query, entryPoints, ef, level, allow = null) {
    const visited = new Set(entryPoints.map(([, k]) => k));
    const candidates = entryPoints.slice();
    const results = entryPoints.filter(([, k]) => !allow || allow(k)).slice();
    const worst = () => (results.length ? results[results.length - 1][0] : Infinity);
    results.sort((a, b) => a[0] - b[0]);

    while (candidates.length) {
      candidates.sort((a, b) => a[0] - b[0]);
      const [dist, node] = candidates.shift();
      if (results.length >= ef && dist > worst()) break;
      for (const nb of this.links[level].get(node) || []) {
        if (visited.has(nb)) continue;
        visited.add(nb);
        const d = this._dist(nb, query);
        if (results.length >= ef && d >= worst()) continue;
        candidates.push([d, nb]);
        if (!allow || allow(nb)) {
          results.push([d, nb]);
          results.sort((a, b) => a[0] - b[0]);
          if (results.length > ef) results.pop();
        }
      }
    }
    return results;
  }

  /** Algorithm 4: keep a candidate only if it is closer to the base node than
      to anything already selected, which keeps the neighbourhood diverse. */
  _selectNeighbors(base, candidates, m) {
    const pool = candidates.filter(([, k]) => k !== base).sort((a, b) => a[0] - b[0]);
    const selected = [];
    const rejected = [];
    for (const [dist, cand] of pool) {
      if (selected.length >= m) break;
      const keep = selected.every((s) => cosineDistance(this.vectors[cand], this.vectors[s]) >= dist);
      (keep ? selected : rejected).push(cand);
    }
    for (const cand of rejected) { if (selected.length >= m) break; selected.push(cand); }
    return selected;
  }

  search(query, k, ef, allow = null) {
    if (this.entry === null) return [];
    this.distanceCalls = 0;
    let ep = this.entry;
    let epDist = this._dist(ep, query);
    for (let l = this.maxLevel; l > 0; l--) [ep, epDist] = this._descend(query, ep, epDist, l);
    const found = this._searchLayer(query, [[epDist, ep]], Math.max(ef, k), 0, allow);
    return found.sort((a, b) => a[0] - b[0]).slice(0, k).map(([d, key]) => [key, d]);
  }
}

/* -------------------------------------------------------------- BM25 */
export class BM25 {
  constructor({ k1 = 1.2, b = 0.75 } = {}) {
    this.k1 = k1; this.b = b;
    this.postings = new Map();
    this.docLen = new Map();
    this.totalLen = 0;
  }
  add(key, text) {
    const tokens = tokenize(text);
    const tf = new Map();
    for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
    for (const [term, count] of tf) {
      if (!this.postings.has(term)) this.postings.set(term, new Map());
      this.postings.get(term).set(key, count);
    }
    this.docLen.set(key, tokens.length);
    this.totalLen += tokens.length;
  }
  get numDocs() { return this.docLen.size; }
  get avgLen() { return this.numDocs ? this.totalLen / this.numDocs : 0; }
  idf(term) {
    const df = this.postings.get(term)?.size || 0;
    return df === 0 ? 0 : Math.log(1 + (this.numDocs - df + 0.5) / (df + 0.5));
  }
  search(query, k, allow = null) {
    const scores = new Map();
    const avgdl = this.avgLen || 1;
    for (const term of tokenize(query)) {
      const postings = this.postings.get(term);
      if (!postings) continue;
      const idf = this.idf(term);
      for (const [key, tf] of postings) {
        if (allow && !allow(key)) continue;
        const dl = this.docLen.get(key) || 0;
        const denom = tf + this.k1 * (1 - this.b + (this.b * dl) / avgdl);
        scores.set(key, (scores.get(key) || 0) + (idf * tf * (this.k1 + 1)) / denom);
      }
    }
    return [...scores.entries()].sort((a, b) => b[1] - a[1]).slice(0, k);
  }
}

/* ------------------------------------------------------------ fusion */
export function reciprocalRankFusion(rankings, { kConstant = 60, topK = 10 } = {}) {
  const fused = new Map();
  for (const ranking of rankings) {
    ranking.forEach(([key], rank) => {
      fused.set(key, (fused.get(key) || 0) + 1 / (kConstant + rank + 1));
    });
  }
  return [...fused.entries()].sort((a, b) => b[1] - a[1]).slice(0, topK);
}

/* ----------------------------------------------------------- planner */
export const PLANNER = {
  smallCollectionThreshold: 2000,
  graphFactor: 1.4,
  scanSpeedup: 12,
};

export function estimateSelectivity(filter) {
  if (!filter || Object.keys(filter).length === 0) return { selectivity: 1, clauses: 0 };
  let equality = 0;
  let other = 0;
  for (const value of Object.values(filter)) {
    if (value && typeof value === "object") other++;
    else equality++;
  }
  const selectivity = Math.max(0.001, Math.min(1, 0.1 ** equality * 0.33 ** other));
  return { selectivity, clauses: equality + other };
}

export function plan({ k, live, filter, hasVector, hasText, ef }) {
  const { selectivity, clauses } = estimateSelectivity(filter);
  const survivors = Math.max(1, live * selectivity);
  let scanCost = survivors / PLANNER.scanSpeedup;
  let graphCost = PLANNER.graphFactor * ef * Math.log2(Math.max(live, 2));
  if (clauses > 0) graphCost /= Math.max(selectivity, 0.02);

  const base = {
    k, ef, live, selectivity: +selectivity.toFixed(4),
    estimated_survivors: Math.round(survivors),
    scan_cost: +scanCost.toFixed(1), graph_cost: +graphCost.toFixed(1),
    use_filter: clauses > 0,
  };
  if (!hasVector && hasText) {
    return { ...base, strategy: "lexical_only", reason: "no query vector supplied" };
  }
  const exact = live <= PLANNER.smallCollectionThreshold || scanCost <= graphCost;
  if (hasText) {
    return {
      ...base, strategy: "hybrid",
      vector_stage: exact ? "exact_scan" : "ann_graph",
      reason: "vector + text query -> reciprocal rank fusion",
    };
  }
  if (exact) {
    return {
      ...base, strategy: "exact_scan",
      reason: live <= PLANNER.smallCollectionThreshold
        ? "collection below small-collection threshold"
        : "selective filter makes a pre-filtered scan cheaper",
    };
  }
  return { ...base, strategy: "ann_graph", reason: "graph traversal cheaper than a scan" };
}

/* ---------------------------------------------------------- the index */
export class MiniAnnex {
  constructor() {
    this.records = [];
    this.byKey = new Map();
    this.graph = new HNSW();
    this.bm25 = new BM25();
  }

  upsert(record) {
    const key = this.records.length;
    const vector = embed(`${record.title} ${record.text}`);
    this.records.push({ ...record, key, vector });
    this.byKey.set(key, this.records[key]);
    this.graph.add(key, vector);
    this.bm25.add(key, `${record.title} ${record.text}`);
    return key;
  }

  get size() { return this.records.length; }

  compileFilter(filter) {
    if (!filter || !Object.keys(filter).length) return null;
    return (key) => {
      const rec = this.byKey.get(key);
      return Object.entries(filter).every(([field, cond]) => {
        const value = rec[field];
        if (cond && typeof cond === "object") {
          return Object.entries(cond).every(([op, rhs]) => {
            if (op === "$gte") return value >= rhs;
            if (op === "$lte") return value <= rhs;
            if (op === "$in") return rhs.includes(value);
            return false;
          });
        }
        return value === cond;
      });
    };
  }

  search({ text = "", k = 8, ef = 64, filter = null, useVector = true, useText = true }) {
    const started = performance.now();
    const allow = this.compileFilter(filter);
    const hasVector = useVector && text.trim().length > 0;
    const hasText = useText && text.trim().length > 0;
    const chosen = plan({ k, live: this.size, filter, hasVector, hasText, ef });

    let dense = [];
    let scanned = 0;
    if (hasVector) {
      const query = embed(text);
      const stage = chosen.strategy === "hybrid" ? chosen.vector_stage : chosen.strategy;
      if (stage === "exact_scan") {
        const rows = this.records.filter((r) => !allow || allow(r.key));
        scanned = rows.length;
        dense = rows
          .map((r) => [r.key, cosineDistance(r.vector, query)])
          .sort((a, b) => a[1] - b[1])
          .slice(0, k);
      } else {
        dense = this.graph.search(query, k, ef, allow);
        scanned = this.graph.distanceCalls;
      }
    }
    const lexical = hasText ? this.bm25.search(text, k, allow) : [];

    let ranked;
    if (chosen.strategy === "lexical_only") ranked = lexical.slice(0, k);
    else if (!lexical.length) ranked = dense.map(([key, d]) => [key, 1 - d]);
    else if (!dense.length) ranked = lexical.slice(0, k);
    else ranked = reciprocalRankFusion([dense, lexical], { topK: k });

    return {
      hits: ranked.map(([key, score]) => ({ ...this.byKey.get(key), score })),
      took_ms: +(performance.now() - started).toFixed(2),
      candidates_scanned: scanned,
      plan: chosen,
    };
  }
}

/** Pad the index with synthetic records so the planner crosses into the graph. */
export function synthetic(count, offset = 0) {
  const topics = ["ann", "storage", "consensus", "lexical", "kernels", "planner"];
  const out = [];
  for (let i = 0; i < count; i++) {
    const topic = topics[(i + offset) % topics.length];
    out.push({
      id: `syn-${offset + i}`,
      year: 1990 + ((i * 7) % 36),
      topic,
      title: `Synthetic ${topic} note ${offset + i}`,
      text: `Generated padding document about ${topic} systems, index structures, ` +
            `query execution and distributed state number ${offset + i}.`,
      synthetic: true,
    });
  }
  return out;
}

export { CORPUS };
