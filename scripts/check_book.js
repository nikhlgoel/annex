// Checks the book reader and its pages.
//  - narrow viewport (one page at a time): every page fits its sheet, nothing is cut off, every contents link lands
//  - wide viewport (two pages): Next and Previous move by whole spreads, a drag turns a page, dragging selects no text
//  - the page makes no request that leaves the folder, and carries the no-index marks
// Usage: node scripts/check_book.js   (needs `playwright`; opens site/book/index.html via file://)
const { chromium } = require("playwright");
const path = require("path");

const URL = "file://" + path.resolve(__dirname, "../site/book/index.html");
const bad = [];
const note = (m) => bad.push(m);

async function ready(page) {
  await page.waitForSelector("#stage.ready");
  await page.evaluate(() => document.fonts.ready);
}

async function narrow(browser) {
  const page = await browser.newPage({ viewport: { width: 760, height: 1000 } }); // one page at a time
  const errors = [];
  const outside = [];
  page.on("pageerror", (e) => errors.push("js: " + e.message));
  page.on("console", (m) => m.type() === "error" && errors.push("console: " + m.text()));
  page.on("request", (r) => { if (!/^(file|data|blob):/.test(r.url())) outside.push(r.url()); });
  await page.goto(URL + "#p0");
  await ready(page);
  const n = await page.evaluate(() => window.__book.N);
  for (let i = 0; i < n; i++) {
    await page.evaluate((k) => window.__book.go(k), i);
    const r = await page.evaluate(() => {
      const el = document.querySelector("#slot-r .page");
      if (!el) return { missing: true };
      const foot = el.querySelector(".foot");
      const limit = foot ? foot.getBoundingClientRect().top : el.getBoundingClientRect().bottom;
      let bottom = 0;
      for (const c of el.children) if (!c.classList.contains("foot") && !c.classList.contains("num")) bottom = Math.max(bottom, c.getBoundingClientRect().bottom);
      const box = el.getBoundingClientRect();
      const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
      const seen = !!hit && (el.contains(hit) || hit === el);
      const clipped = [];
      el.querySelectorAll("pre").forEach((pre) => { if (pre.scrollWidth > pre.clientWidth + 1) clipped.push("code block"); });
      el.querySelectorAll("svg").forEach((svg) => {
        const vb = svg.viewBox.baseVal;
        if (!vb || !vb.width) return;
        svg.querySelectorAll("text").forEach((t) => {
          const b = t.getBBox();
          if (b.x < vb.x - 1 || b.x + b.width > vb.x + vb.width + 1 || b.y < vb.y - 1 || b.y + b.height > vb.y + vb.height + 1)
            clipped.push(`svg text "${t.textContent.slice(0, 30)}"`);
        });
      });
      return { over: bottom - limit, sh: el.scrollHeight - el.clientHeight, seen, clipped, transform: getComputedStyle(el.closest(".slot")).transform };
    });
    if (r.missing) { note(`page ${i}: not shown`); continue; }
    r.clipped.forEach((c) => note(`page ${i}: ${c} is cut off`));
    if (r.over > 0 || r.sh > 0) note(`page ${i}: overflows by ${Math.round(Math.max(r.over, r.sh))}px`);
    if (!r.seen || r.transform !== "none") note(`page ${i}: not visible to the reader (transform ${r.transform})`);
  }
  const links = await page.evaluate(() => [...document.querySelectorAll("a[data-go]")].map((a) => +a.dataset.go));
  links.forEach((l) => { if (!(l >= 0 && l < n)) note("dead contents link " + l); });
  const meta = await page.evaluate(() => ({
    robots: document.querySelector('meta[name="robots"]')?.content || "",
    csp: !!document.querySelector('meta[http-equiv="Content-Security-Policy"]'),
  }));
  if (!/noindex/.test(meta.robots) || !/nofollow/.test(meta.robots)) note("index.html lacks the noindex/nofollow robots meta");
  if (!meta.csp) note("index.html lacks a Content-Security-Policy");
  outside.forEach((u) => note("request leaves the folder: " + u));
  errors.forEach(note);
  await page.close();
  return { n, links: links.length };
}

async function wide(browser) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push("js: " + e.message));
  await page.goto(URL + "#p0");
  await ready(page);
  const st = () => page.evaluate(() => ({ spread: window.__book.spread, single: window.__book.single, l: document.querySelector("#slot-l .page")?.dataset.page ?? null, r: document.querySelector("#slot-r .page")?.dataset.page ?? null }));
  const settle = () => page.waitForFunction(() => !document.querySelector("#leaf") || document.querySelector("#leaf").hidden, null, { timeout: 3000 });
  let s = await st();
  if (s.single) note("wide viewport fell into single-page mode");
  if (s.l !== null || s.r !== "0") note(`cover spread should show only page 0 on the right, got ${JSON.stringify(s)}`);
  // Next moves by a whole spread: 0 -> (1,2) -> (3,4), and Previous undoes it
  await page.click("#next"); await settle(); s = await st();
  if (s.l !== "1" || s.r !== "2") note(`after one Next expected pages 1,2, got ${s.l},${s.r}`);
  await page.click("#next"); await settle(); s = await st();
  if (s.l !== "3" || s.r !== "4") note(`after two Next expected pages 3,4, got ${s.l},${s.r}`);
  await page.click("#prev"); await settle(); s = await st();
  if (s.l !== "1" || s.r !== "2") note(`Previous should return to pages 1,2, got ${s.l},${s.r}`);
  // keys
  await page.keyboard.press("ArrowRight"); await settle(); s = await st();
  if (s.l !== "3" || s.r !== "4") note(`ArrowRight expected pages 3,4, got ${s.l},${s.r}`);
  // a drag turns a page and selects nothing
  const box = await page.locator("#slot-r").boundingBox();
  await page.mouse.move(box.x + box.width * 0.85, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.52, { steps: 8 });
  await page.mouse.move(box.x - box.width * 0.5, box.y + box.height * 0.5, { steps: 8 });
  await page.mouse.up();
  await settle(); s = await st();
  if (s.l !== "5" || s.r !== "6") note(`a leftward drag should turn to pages 5,6, got ${s.l},${s.r}`);
  const selected = await page.evaluate(() => String(getSelection()).trim());
  if (selected) note(`dragging selected text: "${selected.slice(0, 40)}"`);
  // a short drag that stops early springs back
  await page.mouse.move(box.x + box.width * 0.85, box.y + box.height * 0.5);
  await page.mouse.down();
  for (const f of [0.83, 0.8, 0.78]) { // slowly: a fast stroke is a flick, which does turn the page
    await page.mouse.move(box.x + box.width * f, box.y + box.height * 0.5);
    await page.waitForTimeout(120);
  }
  await page.mouse.up();
  await settle(); s = await st();
  if (s.l !== "5" || s.r !== "6") note(`a tiny drag should not turn the page, got ${s.l},${s.r}`);
  // the drawer: search finds a page and jumps to it
  await page.keyboard.press("/");
  await page.fill("#search", "tombstone");
  const hits = await page.locator("#results a.hit").count();
  if (!hits) note("search for 'tombstone' found nothing");
  else { await page.locator("#results a.hit").first().click(); await settle(); }
  // sources: every link names a real file with content, shows no extension, and opens and closes as a card
  const srcs = await page.evaluate(() => {
    const data = JSON.parse(document.querySelector("#src-data").textContent);
    return [...document.querySelectorAll("a.src")].map((a) => ({ label: a.textContent, ok: a.dataset.src.split(" ").every((k) => data[k] && data[k].text.trim().length > 20) }));
  });
  if (!srcs.length) note("no source links found");
  srcs.forEach((s) => { if (!s.ok) note(`source "${s.label}" has no content`); if (/\.(json|txt|md|py|jsonl)\b/.test(s.label)) note(`source label shows an extension: ${s.label}`); });
  await page.keyboard.press("Escape"); await page.waitForTimeout(400); // the search drawer from above
  const srcPage = await page.evaluate(() => +document.querySelector("a.src").closest(".page").dataset.page);
  await page.evaluate((p) => window.__book.go(p), srcPage);
  const link = page.locator("#slot-l a.src, #slot-r a.src").first();
  if (await link.count()) {
    await link.click();
    const open1 = await page.evaluate(() => ({ o: document.querySelector("#srcbox").classList.contains("open"), n: document.querySelector("#srctext").textContent.length }));
    if (!open1.o || open1.n < 20) note("clicking a source did not open its file");
    await page.mouse.click(8, 8); // empty space
    await page.waitForTimeout(350);
    if (await page.evaluate(() => document.querySelector("#srcbox").classList.contains("open"))) note("a click outside the card did not close it");
    await link.click(); await page.click("#srcclose"); await page.waitForTimeout(350);
    if (await page.evaluate(() => document.querySelector("#srcbox").classList.contains("open"))) note("the cross did not close the card");
    const turned = await page.evaluate(() => window.__book.spread);
    if (turned !== Math.ceil(srcPage / 2)) note(`opening a source turned the page (spread ${turned})`);
  } else note("page 96 has no source link to test");
  // the switch itself: one click flips the theme and the choice is remembered; the key `t` does the same
  const before = await page.evaluate(() => document.documentElement.dataset.theme);
  await page.click("#theme");
  const afterClick = await page.evaluate(() => ({ t: document.documentElement.dataset.theme, saved: localStorage.getItem("annex-book-theme"), pressed: document.querySelector("#theme").getAttribute("aria-pressed") }));
  if (afterClick.t === before || afterClick.saved !== afterClick.t) note(`theme switch: ${before} -> ${afterClick.t}, saved ${afterClick.saved}`);
  if ((afterClick.pressed === "true") !== (afterClick.t === "dark")) note("theme switch: aria-pressed does not follow the theme");
  await page.keyboard.press("t");
  if ((await page.evaluate(() => document.documentElement.dataset.theme)) !== before) note("the t key did not switch the theme back");
  await themes(page, "desktop");
  errors.forEach(note);
  await page.close();
}

// luminance and contrast of computed colours, so "readable in both themes" is measured, not assumed
const COLOR_JS = `
  const lum = (c) => { const m = c.match(/[\\d.]+/g).map(Number); const f = (v) => { v /= 255; return v <= .03928 ? v / 12.92 : Math.pow((v + .055) / 1.055, 2.4); }; return .2126 * f(m[0]) + .7152 * f(m[1]) + .0722 * f(m[2]); };
  const contrast = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + .05) / (Math.min(x, y) + .05); };
`;

async function themes(page, label) {
  for (const t of ["light", "dark"]) {
    await page.evaluate((v) => { document.documentElement.dataset.theme = v; }, t);
    await page.waitForTimeout(500); // the colours ease over 350 ms
    const r = await page.evaluate(new Function(`${COLOR_JS}
      const pg = document.querySelector("#slot-r .page") || document.querySelector("#slot-l .page");
      const cs = getComputedStyle(pg);
      const dock = getComputedStyle(document.querySelector("#dock"));
      const meta = getComputedStyle(document.querySelector("#plabel"));
      const dockBg = dock.backgroundColor.replace(/rgba\\(([^,]+),([^,]+),([^,]+),[^)]+\\)/, "rgb($1,$2,$3)");
      return { bg: lum(cs.backgroundColor), text: contrast(cs.color, cs.backgroundColor), dock: contrast(meta.color, dockBg), paper: cs.backgroundColor };
    `));
    if (r.text < 7) note(`${label} ${t}: body text contrast ${r.text.toFixed(1)} is below 7`);
    if (r.dock < 4.5) note(`${label} ${t}: dock label contrast ${r.dock.toFixed(1)} is below 4.5`);
    if (t === "light" && r.bg < 0.7) note(`${label} light: page is not light (${r.paper})`);
    if (t === "dark" && r.bg > 0.1) note(`${label} dark: page is not dark (${r.paper})`);
  }
}

async function phone(browser) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push("js: " + e.message));
  await page.goto(URL + "#p0");
  await ready(page);
  await page.waitForTimeout(900); // the dock rises into place
  const info = await page.evaluate(() => {
    const r = (el) => el.getBoundingClientRect();
    const btns = [...document.querySelectorAll("#dock button")].filter((b) => getComputedStyle(b).display !== "none");
    const d = r(document.querySelector("#dock"));
    return {
      scroll: document.querySelector("#book").classList.contains("scroll"),
      dockInside: d.left >= 0 && d.right <= innerWidth && d.bottom <= innerHeight,
      small: btns.filter((b) => r(b).width < 40 || r(b).height < 40).map((b) => b.id),
      outside: btns.filter((b) => r(b).left < 0 || r(b).right > innerWidth).map((b) => b.id),
      hscroll: document.documentElement.scrollWidth > innerWidth,
    };
  });
  if (!info.scroll) note("phone: the book did not switch to the scrolling page layout");
  if (!info.dockInside) note("phone: the dock does not fit on screen");
  if (info.small.length) note("phone: touch targets under 40px: " + info.small.join(", "));
  if (info.outside.length) note("phone: dock buttons off screen: " + info.outside.join(", "));
  if (info.hscroll) note("phone: the page scrolls sideways");
  const n = await page.evaluate(() => window.__book.N);
  for (let i = 0; i < n; i++) {
    await page.evaluate((k) => window.__book.go(k), i);
    const r = await page.evaluate(() => {
      const el = document.querySelector("#slot-r .page");
      const pre = [...el.querySelectorAll("pre")].some((p) => p.scrollWidth > p.clientWidth + 1);
      return { font: parseFloat(getComputedStyle(el).fontSize), side: el.scrollWidth - el.clientWidth, pre, covered: !el.classList.contains("cover") && !el.classList.contains("back-cover") && el.scrollHeight > el.clientHeight * 6 };
    });
    if (r.font < 15) note(`phone page ${i}: text is ${r.font}px, under 15`);
    if (r.side > 1) note(`phone page ${i}: content wider than the page by ${r.side}px`);
    if (r.covered) note(`phone page ${i}: more than 6 screens long`);
  }
  // a sideways swipe and a tap on the outer third turn the page; the middle does not
  await page.evaluate(() => window.__book.go(20));
  const box = await page.locator("#book").boundingBox();
  const at = () => page.evaluate(() => window.__book.page);
  await page.mouse.move(box.x + box.width * 0.8, box.y + box.height * 0.5);
  await page.mouse.down();
  for (const f of [0.7, 0.55, 0.4, 0.25, 0.1]) { await page.mouse.move(box.x + box.width * f, box.y + box.height * 0.5); await page.waitForTimeout(16); }
  await page.mouse.up();
  await page.waitForTimeout(800);
  if ((await at()) !== 21) note(`phone: a swipe should turn to page 21, got ${await at()}`);
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await page.waitForTimeout(700);
  if ((await at()) !== 21) note("phone: a tap in the middle should not turn the page");
  await page.mouse.click(box.x + box.width * 0.9, box.y + box.height * 0.5);
  await page.waitForTimeout(800);
  if ((await at()) !== 22) note(`phone: a tap on the right edge should turn to 22, got ${await at()}`);
  // the drawer opens over the book, the search box is not focused (no keyboard) and closing returns the focus
  await page.tap("#toc");
  await page.waitForTimeout(450);
  const drawer = await page.evaluate(() => ({ open: document.querySelector("#drawer").classList.contains("open"), inert: document.querySelector("#drawer").inert, kbd: document.activeElement?.id === "search" }));
  if (!drawer.open || drawer.inert) note("phone: the contents drawer did not open");
  if (drawer.kbd) note("phone: opening the drawer raised the keyboard");
  await page.tap("#scrim", { position: { x: 380, y: 400 } });
  await page.waitForTimeout(450);
  if (await page.evaluate(() => document.querySelector("#drawer").classList.contains("open"))) note("phone: tapping outside did not close the drawer");
  await themes(page, "phone");
  errors.forEach(note);
  await ctx.close();
}

(async () => {
  const browser = await chromium.launch();
  const { n, links } = await narrow(browser);
  await wide(browser);
  await phone(browser);
  await browser.close();
  bad.forEach((m) => console.error(m));
  console.log(`${n} pages checked, ${links} contents links, ${bad.length} problems`);
  process.exit(bad.length ? 1 : 0);
})();
