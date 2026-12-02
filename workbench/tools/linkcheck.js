const { chromium } = require('playwright');
const urls = process.argv.slice(2);
(async () => {
  const b = await chromium.launch();
  const ctx = await b.newContext({ userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36' });
  for (const u of urls) {
    const p = await ctx.newPage();
    let status = '-', title = '', text = '', final = '';
    try {
      const r = await p.goto(u, { waitUntil: 'domcontentloaded', timeout: 45000 });
      status = r ? r.status() : '-';
      await p.waitForTimeout(6000);
      final = p.url(); title = (await p.title()).slice(0, 90);
      text = (await p.evaluate(() => document.body ? document.body.innerText : '')).replace(/\s+/g, ' ');
    } catch (e) { title = 'ERROR ' + e.message.slice(0, 80); }
    const pdf = /pdf/i.test(final);
    console.log(JSON.stringify({ u, status, final: final.slice(0, 110), title, chars: text.length, abstract: /abstract/i.test(text), snippet: text.slice(0, 160) }));
    await p.close();
  }
  await b.close();
})();
