/* ANNEX book reader: leaf-flip spreads on wide screens, single page on narrow ones. */
(() => {
  const src = [...document.querySelectorAll("#pages > .page")];
  const N = src.length; // always even (build pads)
  const L = N / 2;
  const book = document.getElementById("book");
  const stage = document.getElementById("stage");
  const input = document.getElementById("pg");
  const prev = document.getElementById("prev");
  const next = document.getElementById("next");
  let single = false;
  let page = 0; // current page index (single mode) / right page of the spread (wide)
  let leaves = [];

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const spreadOf = (p) => Math.ceil(p / 2); // number of flipped leaves showing page p

  function size() {
    const vw = innerWidth, vh = innerHeight - 56;
    single = vw < 900 || vw / vh < 1.05;
    const byH = vh / 1.36 * 0.96;
    const w = single ? Math.min(vw * 0.96, byH) : Math.min(vw / 2 * 0.96, byH);
    book.style.setProperty("--w", w + "px");
    book.classList.toggle("single", single);
  }

  function face(p, cls) {
    const f = document.createElement("div");
    f.className = "face " + cls;
    const pg = src[p].cloneNode(true);
    pg.classList.add(p % 2 ? "left" : "right");
    f.appendChild(pg);
    return f;
  }

  function build() {
    book.innerHTML = "";
    leaves = [];
    for (let i = 0; i < L; i++) {
      const leaf = document.createElement("div");
      leaf.className = "leaf";
      leaf.appendChild(face(2 * i, "front"));
      leaf.appendChild(face(2 * i + 1, "back"));
      book.appendChild(leaf);
      leaves.push(leaf);
    }
    book.querySelectorAll("a[data-go]").forEach((a) =>
      a.addEventListener("click", (e) => { e.preventDefault(); go(+a.dataset.go); })
    );
  }

  function layout(k) {
    leaves.forEach((leaf, i) => {
      const flipped = i < k;
      leaf.classList.toggle("flipped", flipped);
      leaf.style.zIndex = flipped ? i + 1 : L - i;
    });
    // centre the cover / back cover when only one side shows
    const shift = k === 0 ? -25 : k === L ? 25 : 0;
    book.style.transform = single ? "none" : `translateX(${shift}%)`;
  }

  function show() {
    if (single) {
      leaves.forEach((leaf, i) => {
        const on = i === Math.floor(page / 2);
        leaf.classList.toggle("on", on);
        leaf.querySelectorAll(".face").forEach((f, j) => f.classList.toggle("show", on && j === page % 2));
        leaf.style.zIndex = on ? 2 : 1;
      });
    } else {
      layout(spreadOf(page));
    }
    input.value = page;
    prev.disabled = page <= 0;
    next.disabled = page >= N - 1;
    history.replaceState(null, "", "#p" + page);
  }

  function go(p, dir) {
    p = clamp(p, 0, N - 1);
    book.style.setProperty("--dir", (dir ?? (p > page ? 1 : -1)) * 30 + "px");
    page = p;
    show();
  }
  const forward = () => go(single ? page + 1 : (page % 2 ? page + 1 : page + 2), 1);
  const back = () => go(single ? page - 1 : (page % 2 ? page - 2 : page - 1), -1);

  prev.onclick = back;
  next.onclick = forward;
  document.getElementById("toc").onclick = () => go(2);
  document.getElementById("hot-l").onclick = back;
  document.getElementById("hot-r").onclick = forward;
  input.addEventListener("change", () => go(+input.value || 0));
  addEventListener("keydown", (e) => {
    if (e.target === input) return;
    if (e.key === "ArrowRight" || e.key === "PageDown") forward();
    if (e.key === "ArrowLeft" || e.key === "PageUp") back();
    if (e.key === "Home") go(0);
    if (e.key === "End") go(N - 1);
  });

  let x0 = null;
  stage.addEventListener("pointerdown", (e) => { x0 = e.clientX; });
  addEventListener("pointerup", (e) => {
    if (x0 === null) return;
    const dx = e.clientX - x0; x0 = null;
    if (Math.abs(dx) > 50) (dx < 0 ? forward : back)();
  });

  function boot() {
    size(); build();
    const m = /^#p(\d+)$/.exec(location.hash);
    page = m ? clamp(+m[1], 0, N - 1) : 0;
    // render the first state without animating
    book.style.transition = "none";
    leaves.forEach((l) => (l.style.transition = "none"));
    show();
    requestAnimationFrame(() => requestAnimationFrame(() => {
      book.style.transition = ""; leaves.forEach((l) => (l.style.transition = ""));
    }));
  }
  addEventListener("resize", () => { const s = single; size(); if (s !== single) boot(); });
  addEventListener("hashchange", () => { const m = /^#p(\d+)$/.exec(location.hash); if (m && +m[1] !== page) go(+m[1]); });
  boot();
  window.__book = { go, N, get page() { return page; } };
})();
