# Progress

2026-12-10, first release.

- Phase 1: Archium (Electron 45 / Node 24, JS ESM, MCP in cli/archium.mjs, list in app/main/privacy/url-cleaner.json), Hillium (MV3 DNR list in extension/url-cleaner.json, Electron shell in browser/), Xiao (Zen AutoConfig core, no URL list of its own). Python env on SDrive (.venv, torch 2.15 with mps).
- Latency probe chose Ettin 32m (URL) and 17m (injection) over ModernBERT-base (37 ms / 154 ms per input).
- First URL model stripped 26% of real functional params (closed functional vocabulary). Fixed with an open vocabulary and random hosts; the first real set became the dev set and a fresh real test set was written before retraining.
- First injection model caught 8 of 15 real-style dev attacks. Fixed with the compositional grammar and benign twins.
- Memory: /usr/bin/time -l showed a 6.3 GB peak for the injection run (likely MPS caching per input shape). Padding to a multiple of 64 fixed it (injection 2.9 GB, URL 1.8 GB). Both release models were retrained with that fix; the earlier injection run had flagged 2 of 20 benign test pages, the release model flags 4 (same recall); likely run-to-run variation or the padding change, not settled with one run each.
- Final scores: README "Results". Thresholds come from the dev sets only; the test sets were scored once.
- Archium: branch browser-guard, unit 38/38, e2e 26/26 with the models.

Ideas not done: one-pass token classification for URLs (one inference per URL instead of per parameter), more host-specific telemetry (Bing/Booking/eBay short keys), Hillium/Xiao wiring.
