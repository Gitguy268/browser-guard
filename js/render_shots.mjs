// Screenshots of stored pages for the screenshot ablation (page_guard/shots.py), rendered inert:
// headless, a throwaway profile, JavaScript off, service workers blocked, downloads refused, every
// request aborted except the stored HTML itself, no clicks, no typing, no forms. Nothing reaches
// any network, so stored phishing pages can't phone home or reach the LAN.
//   node render_shots.mjs <in.jsonl: {id, url, html}> <out dir> [concurrency] [max pages]
// The input is streamed (it can be many GB): at most <concurrency> pages are held at once.
import { createReadStream, existsSync } from "node:fs";
import { createInterface } from "node:readline";
import { join } from "node:path";
import { chromium } from "playwright-core";

const [input, out, conc = "6", max = "Infinity"] = process.argv.slice(2);
const browser = await chromium.launch({ headless: true });
const ctx = await browser.newContext({ javaScriptEnabled: false, serviceWorkers: "block", acceptDownloads: false, viewport: { width: 1280, height: 800 } });

let done = 0, failed = 0, n = 0;
async function render(r) {
  const file = join(out, `${r.id}.jpg`);
  if (existsSync(file)) return;
  const page = await ctx.newPage();
  try {
    const target = new URL(r.url).href;
    await page.route("**/*", (route) =>
      route.request().url() === target ? route.fulfill({ status: 200, contentType: "text/html; charset=utf-8", body: r.html }) : route.abort());
    await page.goto(target, { waitUntil: "domcontentloaded", timeout: 15000 });
    await page.screenshot({ path: file, type: "jpeg", quality: 70, timeout: 15000 });
    done++;
  } catch {
    failed++;
  } finally {
    await page.close();
  }
  if ((done + failed) % 500 === 0) console.log(`${done} rendered, ${failed} failed`);
}

const running = new Set();
for await (const line of createInterface({ input: createReadStream(input) })) {
  if (!line.trim()) continue;
  if (n++ >= Number(max)) break;
  const p = render(JSON.parse(line)).finally(() => running.delete(p));
  running.add(p);
  if (running.size >= Number(conc)) await Promise.race(running);
}
await Promise.all(running);
console.log(`${done} rendered, ${failed} failed`);
await browser.close();
