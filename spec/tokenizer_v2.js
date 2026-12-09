#!/usr/bin/env node
// annex-tok-v2 in JavaScript: a second, independent implementation of spec/TOKENIZER.md. No dependencies.
//
//   node spec/tokenizer_v2.js [vectors.json]      checks the vectors (default: spec/tokenizer-v2-vectors.json)
//   const { tokenize } = require("./tokenizer_v2.js");
"use strict";
const fs = require("fs");
const path = require("path");

const T = JSON.parse(fs.readFileSync(path.join(__dirname, "tokenizer-v2.json"), "utf8"));
if (T.definition !== "annex-tok-v2") throw new Error("unexpected tables: " + T.definition);

const LOWER = new Map(Object.entries(T.lower).map(([cp, s]) => [Number(cp), s]));
const esc = (cp) => "\\u{" + cp.toString(16) + "}";
const WORD = new RegExp(
  "[" + T.word_ranges.map(([lo, hi]) => (lo === hi ? esc(lo) : esc(lo) + "-" + esc(hi))).join("") + "_']+",
  "gu"
);
const STOP = new Set(
  ("a an and are as at be but by for from has have he her his i if in into is it its of on or she that the " +
    "their them there these they this to was were will with you your").split(" ")
);
const SUFFIXES = "ational iveness fulness ousness ization ation ingly edly ing ies ied ess ers er ly es s".split(" ");

function lower(text) {
  let out = "";
  for (const ch of text) {
    const mapped = LOWER.get(ch.codePointAt(0));
    out += mapped === undefined ? ch : mapped;
  }
  return out;
}

function stem(token) {
  const cps = Array.from(token); // length in code points, not UTF-16 units
  if (cps.length <= 3) return token;
  for (const suffix of SUFFIXES) {
    if (token.endsWith(suffix) && cps.length - suffix.length >= 3) {
      const base = cps.slice(0, cps.length - suffix.length).join("");
      return suffix === "ies" || suffix === "ied" ? base + "y" : base;
    }
  }
  return token;
}

function tokenize(text) {
  const out = [];
  for (const m of lower(text).matchAll(WORD)) {
    if (!STOP.has(m[0])) out.push(stem(m[0]));
  }
  return out;
}

module.exports = { tokenize };

if (require.main === module) {
  const file = process.argv[2] || path.join(__dirname, "tokenizer-v2-vectors.json");
  const cases = JSON.parse(fs.readFileSync(file, "utf8"));
  let bad = 0;
  for (const c of cases) {
    const got = tokenize(c.text);
    if (JSON.stringify(got) !== JSON.stringify(c.tokens)) {
      if (++bad <= 5) console.log("MISMATCH", JSON.stringify(c.text), "expected", JSON.stringify(c.tokens), "got", JSON.stringify(got));
    }
  }
  console.log(`${cases.length - bad} of ${cases.length} vectors agree`);
  process.exit(bad === 0 ? 0 : 1);
}
