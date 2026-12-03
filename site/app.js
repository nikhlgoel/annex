/* Wiring for the interactive demo on the Annex site. */

import { CORPUS, MiniAnnex, synthetic } from "./demo.js";

const $ = (sel) => document.querySelector(sel);

const state = {
  index: null,
  padded: false,
};

const FILTERS = {
  none: null,
  ann: { topic: "ann" },
  storage: { topic: "storage" },
  modern: { year: { $gte: 2014 } },
  consensus: { topic: "consensus" },
};

function build(padded) {
  const index = new MiniAnnex();
  CORPUS.forEach((doc) => index.upsert(doc));
  if (padded) synthetic(2400).forEach((doc) => index.upsert(doc));
  state.index = index;
  state.padded = padded;
  $("#corpus-size").textContent = `${index.size.toLocaleString()} documents`;
}

function escapeHtml(text) {
  return text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

function renderResults(result) {
  const box = $("#results");
  if (!result.hits.length) {
    box.innerHTML = `<p class="empty">No documents matched. Try a broader filter.</p>`;
    return;
  }
  box.innerHTML = result.hits
    .map(
      (hit, i) => `
      <article class="result">
        <span class="rank">${String(i + 1).padStart(2, "0")}</span>
        <div>
          <div class="title">${escapeHtml(hit.title)}</div>
          <div class="snippet">${escapeHtml(hit.text.slice(0, 132))}${hit.text.length > 132 ? "…" : ""}</div>
          <div class="meta">id=${escapeHtml(hit.id)} · topic=${escapeHtml(hit.topic)} · year=${hit.year}</div>
        </div>
        <span class="score">${hit.score.toFixed(4)}</span>
      </article>`
    )
    .join("");
}

function renderPlan(result) {
  const p = result.plan;
  const rows = [
    ["strategy", p.strategy],
    ["live documents", p.live.toLocaleString()],
    ["k", p.k],
    ["ef", p.ef],
    ["filter applied", p.use_filter ? "yes" : "no"],
    ["selectivity", p.selectivity],
    ["est. survivors", p.estimated_survivors.toLocaleString()],
    ["scan cost", p.scan_cost],
    ["graph cost", p.graph_cost],
    ["candidates scanned", result.candidates_scanned.toLocaleString()],
    ["took", `${result.took_ms} ms`],
  ];
  if (p.vector_stage) rows.splice(1, 0, ["vector stage", p.vector_stage]);
  $("#plan").innerHTML =
    `<h4>Query plan</h4>` +
    rows.map(([k, v]) => `<div class="row"><span>${k}</span><span>${v}</span></div>`).join("") +
    `<p class="why">${escapeHtml(p.reason)}</p>`;
}

function run() {
  const text = $("#q").value.trim();
  if (!text) return;
  const result = state.index.search({
    text,
    k: 8,
    ef: Number($("#ef").value),
    filter: FILTERS[$("#filter").value],
    useVector: $("#mode").value !== "lexical",
    useText: $("#mode").value !== "dense",
  });
  renderResults(result);
  renderPlan(result);
}

function init() {
  build(false);

  $("#search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    run();
  });
  ["#ef", "#filter", "#mode"].forEach((sel) => $(sel).addEventListener("change", run));
  $("#pad").addEventListener("change", (event) => {
    build(event.target.checked);
    run();
  });
  document.querySelectorAll("[data-query]").forEach((btn) =>
    btn.addEventListener("click", () => {
      $("#q").value = btn.dataset.query;
      run();
    })
  );

  // open in a working state rather than an empty shell
  $("#q").value = "log structured storage and compaction";
  run();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}

/* ------------------------------------------------------------ theme toggle */
(() => {
  const button = document.getElementById("theme");
  if (!button) return;
  button.addEventListener("click", () => {
    const root = document.documentElement;
    const current = root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch { /* storage may be blocked: the choice lasts for this visit */ }
  });
})();
