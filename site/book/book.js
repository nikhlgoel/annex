/* ANNEX book reader.
 *
 * Only the pages on screen are in the layout: a left slot, a right slot and, while a page turns, one leaf with a front and a back.
 * Every other page waits in a hidden container, so a turn costs the browser a handful of elements, not 118 pages of 3D.
 * Navigation goes by spread (two pages at a time); a page can be turned by dragging it, by a click on its half, by the arrow keys,
 * the scrubber or the contents. On a narrow screen one page shows at a time and turns by sliding.
 */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const src = [...document.querySelectorAll("#pages > .page")];
  const N = src.length; // even: the build pads
  const L = N / 2; // spreads are 0..L: 0 shows the front cover alone, L the back cover alone
  const book = $("#book"), spreadEl = $("#spread"), slotL = $("#slot-l"), slotR = $("#slot-r");
  const leaf = $("#leaf"), fFront = $("#f-front"), fBack = $("#f-back");
  const shL = $("#sh-l"), shR = $("#sh-r"), shF = $("#sh-f"), shB = $("#sh-b");
  const stage = $("#stage"), scrub = $("#scrub"), label = $("#plabel");
  const prevBtn = $("#prev"), nextBtn = $("#next");
  const drawer = $("#drawer"), searchBox = $("#search"), results = $("#results");
  const toc = (() => { try { return JSON.parse($("#toc-data").textContent); } catch { return []; } })();

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const leftOf = (s) => (s >= 1 && s <= L ? 2 * s - 1 : -1);
  const rightOf = (s) => (s >= 0 && s <= L - 1 ? 2 * s : -1);
  const spreadOf = (p) => (p <= 0 ? 0 : Math.ceil(p / 2));

  let single = false;
  let pos = 0; // wide: the spread; single: the page
  let W = 400; // width of one page in px
  let busy = false; // an animation or a drag is running
  let flip = null; // {dir, to, phi}

  const max = () => (single ? N - 1 : L);

  // ---------------------------------------------------------------- sizing
  /* Three layouts. Wide: two pages, the whole page fits. Single: one page, the whole page fits (a tablet held upright).
   * Scroll: a phone. A page that fits would need text under 15px, so the page is as tall as the screen, set at a readable size,
   * and scrolls; the page number and the turn stay the same. */
  let scrollMode = false;
  function size() {
    const vw = innerWidth, vh = stage.clientHeight || innerHeight - 78;
    single = vw < 1100 || vw / vh < 1.12;
    const byH = (vh / 1.36) * 0.97;
    scrollMode = false;
    if (!single) {
      W = Math.min((vw / 2) * 0.92, byH);
    } else {
      const fit = Math.min(vw * 0.96, byH);
      if (fit < 500) { scrollMode = true; W = Math.min(vw, 640); } else W = fit;
    }
    book.style.setProperty("--w", W + "px");
    if (scrollMode) book.style.setProperty("--h", Math.round(vh - (vw < 700 ? 4 : 10)) + "px"); else book.style.removeProperty("--h");
    book.classList.toggle("single", single && !scrollMode);
    book.classList.toggle("scroll", scrollMode);
    stage.classList.toggle("scrolly", scrollMode);
  }

  // ---------------------------------------------------------------- placing pages
  const shelf = $("#pages"); // pages not on screen wait here
  const park = (n) => shelf.appendChild(n);
  function put(slot, p, side) {
    if (p < 0 || p >= N) { slot.querySelectorAll(":scope > .page").forEach(park); return; }
    const node = src[p];
    node.classList.toggle("left", side === "l");
    node.classList.toggle("right", side === "r");
    if (node.parentNode !== slot) { slot.prepend(node); node.scrollTop = 0; }
    slot.querySelectorAll(":scope > .page").forEach((n) => { if (n !== node) park(n); });
  }
  addEventListener("beforeprint", () => src.forEach(park)); // print every page, in order

  function staticShift(s) {
    if (single) return 0;
    return s === 0 ? -W / 2 : s === L ? W / 2 : 0;
  }

  function render() {
    resetLayers();
    if (single) {
      put(slotR, pos, "r");
      put(slotL, -1);
    } else {
      put(slotL, leftOf(pos), "l");
      put(slotR, rightOf(pos), "r");
    }
    spreadEl.style.transform = `translate3d(${staticShift(pos)}px,0,0)`;
    book.style.setProperty("--p", single ? pos / (N - 1) : pos / L);
    slotL.classList.toggle("empty", !slotL.querySelector(".page"));
    slotR.classList.toggle("empty", !slotR.querySelector(".page"));
    updateUi();
  }

  function resetLayers() {
    leaf.hidden = true;
    leaf.style.transform = "";
    [shL, shR, shF, shB].forEach((e) => (e.style.opacity = 0));
    slotL.style.transform = slotR.style.transform = "";
    slotL.classList.remove("incoming");
    fFront.querySelectorAll(":scope > .page").forEach(park);
    fBack.querySelectorAll(":scope > .page").forEach(park);
  }

  // ---------------------------------------------------------------- UI state
  function pageLabel() {
    if (single) return `${pos} / ${N - 1}`;
    if (pos === 0) return `cover / ${N - 1}`;
    if (pos === L) return `back cover / ${N - 1}`;
    return `${2 * pos - 1}–${2 * pos} / ${N - 1}`;
  }
  function updateUi() {
    label.textContent = pageLabel();
    scrub.max = max();
    scrub.value = pos;
    scrub.style.setProperty("--fill", (pos / max()) * 100 + "%");
    prevBtn.disabled = pos <= 0;
    nextBtn.disabled = pos >= max();
    const page = single ? pos : Math.max(rightOf(pos), leftOf(pos), 0);
    try { history.replaceState(null, "", "#p" + page); } catch { /* file:// in some browsers */ }
    try { localStorage.setItem("annex-book-page", String(page)); } catch { /* private mode */ }
    markChapter(page);
  }
  function chapterOf(page) {
    let cur = null;
    for (const c of toc) if (c.page <= page) cur = c;
    return cur;
  }
  function markChapter(page) {
    const c = chapterOf(page);
    const w = $("#where"), txt = c ? `${c.num}. ${c.title}` : "";
    if (w.textContent !== txt) { w.textContent = txt; w.classList.remove("in"); void w.offsetWidth; w.classList.add("in"); }
    drawer.querySelectorAll("[data-ch]").forEach((el) => el.classList.toggle("here", c && el.dataset.ch === String(c.num)));
  }

  // ---------------------------------------------------------------- the turn
  /* phi runs 0..180: the leaf lies on the right at 0 and on the left at 180. A forward turn goes 0 -> 180, a backward turn 180 -> 0. */
  function beginTurn(dir) {
    const to = pos + dir;
    if (to < 0 || to > max()) return false;
    flip = { dir, to, phi: dir > 0 ? 0 : 180 };
    if (single) {
      put(slotL, to, "r"); // the incoming page, held beside the current one
      slotL.classList.add("incoming");
      slotL.style.transform = `translate3d(${dir * W}px,0,0)`;
    } else {
      const frontPage = dir > 0 ? rightOf(pos) : rightOf(to);
      const backPage = dir > 0 ? leftOf(to) : leftOf(pos);
      put(fFront, frontPage, "r");
      put(fBack, backPage, "l");
      if (dir > 0) put(slotR, rightOf(to), "r"); else put(slotL, leftOf(to), "l");
      leaf.hidden = false;
      leaf.style.willChange = "transform";
    }
    busy = true;
    applyPhi(flip.phi);
    return true;
  }

  function applyPhi(phi) {
    flip.phi = phi;
    if (single) {
      const t = flip.dir > 0 ? phi / 180 : 1 - phi / 180; // 0 = current page in place, 1 = fully turned
      slotR.style.transform = `translate3d(${-flip.dir * t * W}px,0,0)`;
      slotL.style.transform = `translate3d(${flip.dir * (1 - t) * W}px,0,0)`;
      return;
    }
    leaf.style.transform = `rotateY(${-phi}deg)`;
    const k = Math.sin((phi * Math.PI) / 180);
    shF.style.opacity = phi < 90 ? (phi / 90) * 0.32 : 0;
    shB.style.opacity = phi > 90 ? (1 - (phi - 90) / 90) * 0.32 : 0;
    shR.style.opacity = flip.dir > 0 ? k * 0.4 : 0; // the page being uncovered on the right, shaded by the leaf above it
    shL.style.opacity = flip.dir < 0 ? k * 0.4 : 0;
    // a cover turns around the spine: keep the visible block centred
    const from = flip.dir > 0 ? pos : flip.to, to = flip.dir > 0 ? flip.to : pos; // from < to
    const lo = Math.min(from, to);
    let shift = 0;
    if (lo === 0) shift = -(W / 2) * (1 - phi / 180);
    else if (lo + 1 === L) shift = (W / 2) * (phi / 180);
    spreadEl.style.transform = `translate3d(${shift}px,0,0)`;
  }

  function finishTurn(commit) {
    const f = flip;
    flip = null;
    leaf.style.willChange = "";
    if (commit) pos = f.to;
    render();
    busy = false;
  }

  let raf = 0;
  function settle(commit, velocity) {
    cancelAnimationFrame(raf);
    const f = flip;
    const target = commit ? (f.dir > 0 ? 180 : 0) : f.dir > 0 ? 0 : 180;
    if (reduce) { applyPhi(target); finishTurn(commit); return; }
    const from = f.phi, dist = target - from;
    const dur = clamp(Math.abs(dist) / 180, 0.12, 1) * 520 / (1 + Math.min(Math.abs(velocity || 0), 2));
    const t0 = performance.now();
    const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
    const step = (now) => {
      const t = clamp((now - t0) / dur, 0, 1);
      applyPhi(from + dist * ease(t));
      if (t < 1) raf = requestAnimationFrame(step); else finishTurn(commit);
    };
    raf = requestAnimationFrame(step);
  }

  function turn(dir) {
    if (busy) {
      // a second press while a page is turning: finish that turn at once, then start the next
      if (flip) { cancelAnimationFrame(raf); applyPhi(flip.dir > 0 ? 180 : 0); finishTurn(true); }
    }
    if (beginTurn(dir)) settle(true, 0);
  }

  function go(page) {
    cancelAnimationFrame(raf);
    if (flip) { flip = null; busy = false; }
    pos = single ? clamp(page, 0, N - 1) : spreadOf(clamp(page, 0, N - 1));
    render();
  }

  // ---------------------------------------------------------------- pointer: drag, click
  let st = null;
  stage.addEventListener("pointerdown", (e) => {
    if (drawer.classList.contains("open")) { toggleDrawer(false); return; } // a press on the book closes the drawer
    if (e.button !== 0 || e.target.closest("pre")) return;
    // a link (the contents page) can still be dragged; a plain press on it follows the link and turns nothing
    st = { id: e.pointerId, x: e.clientX, y: e.clientY, dir: 0, samples: [[e.clientX, performance.now()]], dragging: false, onLink: !!e.target.closest("a[data-go], a[data-src]") };
  });
  stage.addEventListener("pointermove", (e) => {
    if (!st || e.pointerId !== st.id) return;
    const dx = e.clientX - st.x, dy = e.clientY - st.y;
    if (!st.dragging) {
      if (Math.abs(dx) < 7 || Math.abs(dx) < Math.abs(dy)) return;
      if (busy) { st = null; return; }
      const dir = dx < 0 ? 1 : -1;
      if (!beginTurn(dir)) { st = null; return; }
      st.dir = dir;
      st.dragging = true;
      stage.setPointerCapture(e.pointerId);
      stage.classList.add("dragging");
    }
    const span = single ? W : W * 1.15;
    const progress = clamp((st.dir > 0 ? -dx : dx) / span, 0, 1);
    applyPhi(st.dir > 0 ? progress * 180 : (1 - progress) * 180);
    st.samples.push([e.clientX, performance.now()]);
    if (st.samples.length > 6) st.samples.shift();
  });
  const endPointer = (e) => {
    if (!st || e.pointerId !== st.id) return;
    const s0 = st; st = null;
    stage.classList.remove("dragging");
    if (s0.dragging) {
      const a = s0.samples[0], b = s0.samples[s0.samples.length - 1];
      const v = (b[0] - a[0]) / Math.max(1, b[1] - a[1]); // px per ms, negative = leftwards
      const towards = s0.dir > 0 ? -v : v;
      const progress = flip.dir > 0 ? flip.phi / 180 : 1 - flip.phi / 180;
      settle(progress > 0.4 || towards > 0.35, towards);
    } else if (e.type === "pointerup" && !s0.onLink) {
      const r = book.getBoundingClientRect();
      const f = (e.clientX - r.left) / r.width;
      if (scrollMode) { if (f > 0.7) turn(1); else if (f < 0.3) turn(-1); } // reading: only the outer thirds turn, the middle is for scrolling
      else turn(f > 0.5 ? 1 : -1);
    }
  };
  stage.addEventListener("pointerup", endPointer);
  stage.addEventListener("pointercancel", endPointer);
  // no text selection while turning pages (code blocks keep it so they can be copied), and no native image/svg drag
  book.addEventListener("selectstart", (e) => { if (!e.target.closest?.("pre, code")) e.preventDefault(); });
  book.addEventListener("dragstart", (e) => e.preventDefault());
  book.addEventListener("click", (e) => {
    const a = e.target.closest("a[data-go]");
    if (a) { e.preventDefault(); go(+a.dataset.go); return; }
    const s = e.target.closest("a[data-src]");
    if (s) { e.preventDefault(); openSource(s); }
  });

  // ---------------------------------------------------------------- sources: the file itself, in a card over the book
  const srcData = (() => { try { return JSON.parse($("#src-data").textContent); } catch { return {}; } })();
  const srcBox = $("#srcbox");
  let srcFrom = null;
  function openSource(a) {
    const items = a.dataset.src.split(" ").map((k) => srcData[k]).filter(Boolean);
    if (!items.length) return;
    $("#srctitle").textContent = a.textContent;
    $("#srcpath").textContent = items.map((i) => i.path).join("  ·  ");
    $("#srctext").textContent = items.map((i) => (items.length > 1 ? `===== ${i.path} =====\n\n` : "") + i.text).join("\n\n");
    srcFrom = a;
    srcBox.classList.add("open");
    srcBox.setAttribute("aria-hidden", "false");
    const t = $("#srctext"); t.scrollTop = 0; t.focus({ preventScroll: true });
  }
  function closeSource() {
    if (!srcBox.classList.contains("open")) return false;
    srcBox.classList.remove("open");
    srcBox.setAttribute("aria-hidden", "true");
    srcFrom?.focus?.({ preventScroll: true });
    return true;
  }
  srcBox.addEventListener("click", (e) => { if (e.target === srcBox) closeSource(); }); // a click in the empty space
  $("#srcclose").onclick = closeSource;

  // ---------------------------------------------------------------- controls
  prevBtn.onclick = () => turn(-1);
  nextBtn.onclick = () => turn(1);
  scrub.addEventListener("input", () => {
    const v = +scrub.value;
    label.textContent = single ? `${v} / ${N - 1}` : v === 0 ? "cover" : v === L ? "back cover" : `${2 * v - 1}–${2 * v} / ${N - 1}`;
    scrub.style.setProperty("--fill", (v / max()) * 100 + "%");
  });
  scrub.addEventListener("change", () => { pos = clamp(+scrub.value, 0, max()); go(single ? pos : Math.max(rightOf(pos), leftOf(pos), 0)); });
  $("#toc").onclick = () => toggleDrawer();
  $("#fs").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.());
  $("#help").onclick = () => $("#helpbox").classList.toggle("open");
  $("#helpbox").onclick = () => $("#helpbox").classList.remove("open");
  $("#close").onclick = () => toggleDrawer(false);

  const scrim = $("#scrim");
  scrim.onclick = () => toggleDrawer(false);
  drawer.inert = true;
  function toggleDrawer(force) {
    const open = force ?? !drawer.classList.contains("open");
    drawer.classList.toggle("open", open);
    scrim.classList.toggle("open", open);
    drawer.inert = !open; // closed, it is out of the tab order and invisible to screen readers
    $("#toc").setAttribute("aria-expanded", open);
    // the search box takes focus on a computer; on a phone that would raise the keyboard over the list, so it waits to be tapped
    if (open && !matchMedia("(pointer: coarse)").matches) searchBox.focus({ preventScroll: true });
    if (!open && drawer.contains(document.activeElement)) $("#toc").focus({ preventScroll: true });
  }

  // ---------------------------------------------------------------- day and night
  const root = document.documentElement;
  const themeBtn = $("#theme"), themeMeta = document.querySelector('meta[name="theme-color"]');
  let saved = null;
  try { saved = localStorage.getItem("annex-book-theme"); } catch { /* private mode */ }
  function applyTheme(t) {
    root.dataset.theme = t;
    themeBtn.setAttribute("aria-pressed", t === "dark");
    themeBtn.title = t === "dark" ? "Switch to day (t)" : "Switch to night (t)";
    if (themeMeta) themeMeta.content = t === "dark" ? "#0b1413" : "#e4ddcb";
  }
  function toggleTheme() {
    const t = root.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(t);
    try { localStorage.setItem("annex-book-theme", t); saved = t; } catch { /* private mode */ }
  }
  applyTheme(saved === "dark" || saved === "light" ? saved : "light");
  themeBtn.onclick = toggleTheme;

  addEventListener("keydown", (e) => {
    if (e.target === searchBox) { if (e.key === "Escape") { searchBox.value = ""; searchBox.blur(); runSearch(""); } return; }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (srcBox.classList.contains("open")) { if (e.key === "Escape") closeSource(); return; } // the card keeps its own keys (scrolling)
    switch (e.key) {
      case "ArrowRight": case "PageDown": case " ": e.preventDefault(); turn(1); break;
      case "ArrowLeft": case "PageUp": e.preventDefault(); turn(-1); break;
      case "Home": go(0); break;
      case "End": go(N - 1); break;
      case "c": toggleDrawer(); break;
      case "t": toggleTheme(); break;
      case "/": e.preventDefault(); toggleDrawer(true); break;
      case "f": $("#fs").click(); break;
      case "?": $("#help").click(); break;
      case "Escape": toggleDrawer(false); $("#helpbox").classList.remove("open"); break;
    }
  });

  // ---------------------------------------------------------------- contents and search
  function buildDrawer() {
    const list = $("#chapters");
    list.innerHTML = "";
    for (const c of toc) {
      const li = document.createElement("li");
      li.dataset.ch = c.num;
      const head = document.createElement("a");
      head.href = "#p" + c.page; head.className = "chap";
      head.innerHTML = `<span class="cn">${c.num}</span><span class="ct"></span><span class="cp">${c.page}</span>`;
      head.querySelector(".ct").textContent = c.title;
      head.onclick = (e) => { e.preventDefault(); go(c.page); if (single) toggleDrawer(false); };
      li.appendChild(head);
      if (c.pages?.length) {
        const sub = document.createElement("ul");
        for (const p of c.pages) {
          const a = document.createElement("a");
          a.href = "#p" + p.page; a.className = "sub";
          a.innerHTML = `<span class="ct"></span><span class="cp">${p.page}</span>`;
          a.querySelector(".ct").textContent = p.title;
          a.onclick = (e) => { e.preventDefault(); go(p.page); if (single) toggleDrawer(false); };
          const s = document.createElement("li"); s.appendChild(a); sub.appendChild(s);
        }
        li.appendChild(sub);
      }
      list.appendChild(li);
    }
    // chapter ticks on the scrubber
    const ticks = $("#ticks");
    ticks.innerHTML = "";
    for (const c of toc) {
      const t = document.createElement("i");
      t.style.left = (c.page / (N - 1)) * 100 + "%";
      t.title = `${c.num}. ${c.title}`;
      ticks.appendChild(t);
    }
  }

  const texts = src.map((p) => (p.textContent || "").replace(/\s+/g, " ").trim());
  function runSearch(q) {
    results.innerHTML = "";
    $("#chapters").hidden = !!q;
    q = q.trim().toLowerCase();
    if (q.length < 2) return;
    let n = 0;
    for (let i = 0; i < N && n < 40; i++) {
      const k = texts[i].toLowerCase().indexOf(q);
      if (k < 0) continue;
      n++;
      const a = document.createElement("a");
      a.href = "#p" + i; a.className = "hit";
      const from = Math.max(0, k - 40);
      const frag = texts[i].slice(from, k + q.length + 70);
      const ch = chapterOf(i);
      a.style.setProperty("--i", n);
      a.innerHTML = `<b>p. ${i}${ch ? " · " + ch.num + ". " + ch.title : ""}</b><span></span>`;
      const sp = a.querySelector("span"), at = k - from; // the match is marked, so the eye finds it
      sp.append((from > 0 ? "…" : "") + frag.slice(0, at));
      const mk = document.createElement("mark");
      mk.textContent = frag.slice(at, at + q.length);
      sp.append(mk, frag.slice(at + q.length));
      a.onclick = (e) => { e.preventDefault(); go(i); if (single) toggleDrawer(false); };
      results.appendChild(a);
    }
    if (!n) results.innerHTML = '<p class="none">Nothing on any page matches.</p>';
  }
  searchBox.addEventListener("input", () => runSearch(searchBox.value));

  // ---------------------------------------------------------------- boot
  function boot() {
    size();
    const m = /^#p(\d+)$/.exec(location.hash);
    let start = m ? +m[1] : 0;
    if (!m) { try { start = +localStorage.getItem("annex-book-page") || 0; } catch { start = 0; } }
    go(clamp(start, 0, N - 1));
    stage.classList.add("ready");
    root.classList.add("ready");
  }
  let resizing = 0;
  addEventListener("resize", () => {
    clearTimeout(resizing);
    resizing = setTimeout(() => {
      const keep = single ? pos : Math.max(rightOf(pos), leftOf(pos), 0);
      size();
      go(keep);
    }, 80);
  });
  addEventListener("hashchange", () => {
    const m = /^#p(\d+)$/.exec(location.hash);
    if (m) { const p = clamp(+m[1], 0, N - 1); const cur = single ? pos : Math.max(rightOf(pos), leftOf(pos), 0); if (p !== cur && !busy) go(p); }
  });
  buildDrawer();
  const ready = document.fonts?.ready ?? Promise.resolve();
  ready.then(boot, boot);
  window.__book = { go, N, turn, get page() { return single ? pos : Math.max(rightOf(pos), leftOf(pos), 0); }, get spread() { return pos; }, get single() { return single; } };
})();
