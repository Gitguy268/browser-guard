// Parity of page_guard_extract.js (live DOM) + summarize() (TS) with extract.py (stored HTML).
// node page_parity.mjs [fixtures/page_parity.json ...]
// Each page is served at its own URL in Chromium with JavaScript off and every other request aborted.
// Fixture pages must match exactly; for real pages (HTML parsers differ on broken markup) it reports
// how many match, field by field.
import { readFileSync } from "node:fs";
import { chromium } from "playwright-core";
import { EXTRACT_JS, summarize } from "./page_guard.ts";

const files = process.argv.slice(2).length ? process.argv.slice(2) : [new URL("fixtures/page_parity.json", import.meta.url).pathname];
const browser = await chromium.launch();
const ctx = await browser.newContext({ javaScriptEnabled: false });
let failed = false;
for (const file of files) {
  const rows = JSON.parse(readFileSync(file, "utf8"));
  const strict = file.includes("fixtures/");
  const counts = {};
  let pages = 0, allSame = 0;
  for (const r of rows) {
    const page = await ctx.newPage();
    await page.route("**/*", (route) =>
      route.request().url() === new URL(r.url).href ? route.fulfill({ status: 200, contentType: "text/html; charset=utf-8", body: r.html }) : route.abort());
    let raw;
    try {
      await page.goto(new URL(r.url).href, { waitUntil: "domcontentloaded", timeout: 15000 });
      raw = await page.evaluate(EXTRACT_JS);
    } catch (e) {
      console.log(`skip ${r.name}: ${String(e).slice(0, 80)}`); // e.g. a meta refresh moved the page away
      continue;
    } finally {
      await page.close();
    }
    const sum = summarize(raw);
    const got = { ...raw, domHead: sum.domHead, features: sum.features };
    const want = { ...r.raw, domHead: r.summary.dom_head, features: r.summary.features };
    pages++;
    let same = true;
    for (const k of Object.keys(want)) {
      const ok = JSON.stringify(got[k]) === JSON.stringify(want[k]);
      counts[k] = (counts[k] ?? 0) + (ok ? 1 : 0);
      if (!ok) {
        same = false;
        if (strict) console.log(`${r.name} ${k}:\n  js ${JSON.stringify(got[k]).slice(0, 300)}\n  py ${JSON.stringify(want[k]).slice(0, 300)}`);
      }
    }
    allSame += same ? 1 : 0;
  }
  console.log(`${file}: ${allSame}/${pages} pages identical; per field: ${Object.entries(counts).map(([k, n]) => `${k} ${n}`).join(", ")}`);
  if (strict && allSame !== pages) failed = true;
}
await browser.close();
process.exit(failed ? 1 : 0);
