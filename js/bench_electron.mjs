// Page Guard latency inside Electron (onnxruntime-node), the way a browser runs it: for each page,
// from did-finish-load to the verdict, including the in-page extraction (page_guard_extract.js).
//   electron bench_electron.mjs <models dir> <pages.json> <n>
// pages.json: [{ url, html }], safe crawled pages (page_guard/parity_fixture.py --bench writes them). Each page is
// served from 127.0.0.1 under its own path; every other request is cancelled, so nothing leaves the machine.
import { app, BrowserWindow, session } from "electron";
import { createServer } from "node:http";
import { readFileSync, writeFileSync } from "node:fs";
import { createPageGuard, EXTRACT_JS } from "./page_guard.ts";

const [dir, file, n] = process.argv.slice(-3);
const pages = JSON.parse(readFileSync(file, "utf8")).slice(0, Number(n));
app.commandLine.appendSwitch("disable-gpu");

app.whenReady().then(async () => {
  const guard = await createPageGuard({ dir });
  const server = createServer((req, res) => {
    const p = pages[Number(req.url.slice(1))];
    res.writeHead(p ? 200 : 404, { "content-type": "text/html; charset=utf-8" });
    res.end(p?.html ?? "");
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${server.address().port}/`;
  const ses = session.fromPartition("bench");
  ses.webRequest.onBeforeRequest((d, cb) => cb({ cancel: !d.url.startsWith(base) }));
  const win = new BrowserWindow({ show: false, webPreferences: { session: ses, sandbox: true, contextIsolation: true } });
  const wc = win.webContents;
  const times = { total: [], extract: [], model: [] };
  // warm-up: the first runs pay for session setup
  for (let i = 0; i < 5; i++) await guard.check({ url: "https://a.example/", title: "t", text: "x", text_len: 1, fields: [], actions: [], hosts: {}, null_links: 0 });
  for (let i = 0; i < pages.length; i++) {
    const done = new Promise((resolve) => wc.once("did-finish-load", async () => {
      const t0 = performance.now();
      try {
        const raw = await wc.executeJavaScriptInIsolatedWorld(1003, [{ code: EXTRACT_JS }]);
        const t1 = performance.now();
        raw.url = pages[i].url; // score as the page's real address, not 127.0.0.1
        await guard.check(raw);
        const t2 = performance.now();
        times.total.push(t2 - t0), times.extract.push(t1 - t0), times.model.push(t2 - t1);
      } catch {}
      resolve();
    }));
    wc.loadURL(base + i).catch(() => {});
    await Promise.race([done, new Promise((r) => setTimeout(r, 15000))]);
  }
  const q = (a, p) => [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(p * a.length))];
  const out = Object.fromEntries(Object.entries(times).map(([k, a]) => [k, { p50_ms: +q(a, 0.5).toFixed(1), p95_ms: +q(a, 0.95).toFixed(1), max_ms: +q(a, 1).toFixed(1) }]));
  const report = { electron: process.versions.electron, node: process.versions.node, pages: times.total.length, ...out };
  console.log(JSON.stringify(report, null, 1));
  writeFileSync(`${dir}/page_guard/latency_electron.json`, JSON.stringify(report, null, 1));
  app.exit(0);
});
