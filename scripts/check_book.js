// Fails if any book page overflows its sheet or a contents link points nowhere.
// Usage: node scripts/check_book.js   (needs `playwright`; serves site/book/index.html via file://)
const { chromium } = require("playwright");
const path = require("path");

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 760, height: 1000 } }); // single-page mode
  const errors = [];
  page.on("pageerror", (e) => errors.push("js: " + e.message));
  await page.goto("file://" + path.resolve(__dirname, "../site/book/index.html") + "#p0");
  const n = await page.evaluate(() => window.__book.N);
  const bad = [];
  for (let i = 0; i < n; i++) {
    await page.evaluate((k) => window.__book.go(k), i);
    const r = await page.evaluate(() => {
      const el = document.querySelector(".face.show .page");
      const foot = el.querySelector(".foot");
      const limit = foot ? foot.getBoundingClientRect().top : el.getBoundingClientRect().bottom;
      let bottom = 0;
      for (const c of el.children) if (!c.classList.contains("foot") && !c.classList.contains("num")) bottom = Math.max(bottom, c.getBoundingClientRect().bottom);
      return { over: bottom - limit, sh: el.scrollHeight - el.clientHeight };
    });
    if (r.over > 0 || r.sh > 0) bad.push(`page ${i}: overflows by ${Math.round(Math.max(r.over, r.sh))}px`);
  }
  const links = await page.evaluate(() => [...document.querySelectorAll("#pages a[data-go]")].map((a) => +a.dataset.go));
  const N = n;
  links.forEach((l) => { if (!(l >= 0 && l < N)) bad.push("dead TOC link " + l); });
  await browser.close();
  [...errors, ...bad].forEach((m) => console.error(m));
  console.log(`${n} pages checked, ${links.length} contents links, ${bad.length + errors.length} problems`);
  process.exit(bad.length + errors.length ? 1 : 0);
})();
