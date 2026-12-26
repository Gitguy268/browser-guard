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

## Page Guard (v2)

Started 2026-12-16. Plan OK'd by the user 2026-12-17, with three answers:
- train on PhreshPhish (real phishing);
- Tranco rows publish URL, label and features only (no page text);
- start training.

Deviations from HOUSE-RULES.md:
- ONNX FP32 + INT8, as the Page Guard prompt asks, not fp16 + int8.
- Venv in ~/.venvs/browser-guard: SDrive is exFAT and venv symlinks break there.
- Modal is over its spend limit, so everything trains on the M4 (MPS).

### Data, 2026-12-17

Sources:
- PhreshPhish: CC BY 4.0, "anti-phishing research only".
- Tranco top 20k (list XNGGN), crawled with scrapefire: 20,000 sites, homepage plus one hop to the sign-in page. Parts of pages-001..003 were cut short when the crawler was killed.
- PhishTank and OpenPhish are not used (licence), so there was no live phishing crawl.
- PhiUSIIL is left out. In a URL-model ablation (Ettin-32m, 1 epoch, 160k rows), dev recall at 1% FPR was 0.853 without it and 0.829 with it.

Split by time: train before 2025-08-01, dev up to the end of the PhreshPhish train split, test = the PhreshPhish test split (2025-09-08 to 2025-12-16).

| split | PhreshPhish safe | PhreshPhish phishing | Tranco safe |
|---|---|---|---|
| train | 226,405 | 204,348 | 11,348 |
| dev | 47,651 | 13,966 | 832 |
| test | 89,590 | 71,273 | 4,307 |

Exact duplicates dropped from later splits: 7,279 (test) and 5,895 (dev).

Safe test pages on sites with no train or dev page: 32,540 (PhreshPhish 28,233, Tranco 4,307). This is the "10k never trained on" set.

Training files: 160k train and 8k val (every Tranco row, the rest sampled), 72,138 phishing.

### Baseline gate, 2026-12-17

`evaluate.py --baseline`: hand-made features only, logistic regression on dev.

| | result |
|---|---|
| recall | 0.178 |
| FPR, all safe test pages | 0.0024 |
| FPR, never-trained sites | 0.0028 |
| FPR, login pages | 0.0078 |
| FPR, Tranco held-out sign-in pages | 0.012 |
| gate | FAIL |

### Training (running)

`page_guard/run.sh train`:
- DOM model: Ettin-17m, 512 tokens, 1 epoch, about 1.4 it/s, about 60 min.
- URL model: Ettin-32m, 128 tokens, 2 epochs, about 105 min.

The first URL run's best checkpoint was its last step, so it gets 2 epochs.

### Next

1. export
2. eval (FP32 + INT8)
3. shots: rendering started, 8,000 pages
4. bench in Electron 45.7 (Archium's)
5. Archium and Hillium e2e and PRs
6. publish

Stages are in page_guard/run.sh.

### Checkpoint, 2026-12-17 (stopped on request)

- DOM training was stopped right after runs/page_dom/checkpoint-3000 was saved (val recall at 1% FPR 0.783; 0.608 at 1000, 0.728 at 2000). `page_guard/run.sh train` resumes it, then trains the URL model.
- The URL model has not been trained on the final data yet. runs/page_url_nophi was trained on the partial crawl, and its Tranco rows overlap today's held-out sites, so it can't be used for the gate.
- Exports: `page_guard/export_formats.py`, via `run.sh export`. Formats: ONNX FP32 + INT8, OpenVINO IR (FP16 weights), GGUF f16 (llama.cpp) and MLX (mlx-embeddings). Each is checked against PyTorch on 20 dev pages.

checkpoint-3000 (models/page_guard_checkpoint3000), largest difference in P(phishing):

| format | difference |
|---|---|
| ONNX FP32 | 0.0 |
| INT8 | 0.080 |
| OpenVINO | 0.003 |
| GGUF | 0.0007 |
| MLX | 0.145 |

Every format gives the same verdict on all 20 pages. The MLX gap is the same in FP32, so it comes from the mlx-embeddings ModernBERT code, not precision.

FP16 ONNX was dropped: onnxconverter-common leaves Cast nodes mistyped and ORT refuses the file.

Nothing is published automatically. `run.sh publish` is the only stage that uploads.

### 2026-12-17 evening: trained, exported, scored (nothing uploaded)

- DOM model: resumed from checkpoint-3000, 5,000 steps done, best val recall at 1% FPR 0.798. URL model: 10,000 steps, 0.847.
- Both exported to models/page_guard in every format. Largest P(phishing) difference from PyTorch on 20 dev pages, URL model: INT8 0.043, OpenVINO 0.003, GGUF 0.015, MLX 0.280. Same verdict on all 20 in every format, but the MLX files are not faithful enough to use with this threshold.
- `page_guard/margins_mps.py` (new) fills the FP32 score cache on the GPU, about 20 min instead of about 2 h. Checked against the ONNX files on 400 random rows: largest difference 2e-6.

Gate, FP32, test scored once (recall >= 0.95 and every safe set <= 0.01): **FAIL**.

| inputs | recall | FPR all | never-trained | Tranco held-out | login pages | Tranco sign-in |
|---|---|---|---|---|---|---|
| fused | 0.881 | 0.0037 | 0.0070 | 0.0132 | 0.0100 | 0.0203 |
| url_only | 0.915 | 0.0061 | 0.0116 | 0.0207 | 0.0126 | 0.0278 |
| dom_only | 0.467 | 0.0039 | 0.0066 | 0.0100 | 0.0077 | 0.0135 |
| features_only | 0.178 | 0.0024 | 0.0028 | 0.0044 | 0.0078 | 0.0120 |
| url+dom | 0.908 | 0.0049 | 0.0089 | 0.0167 | 0.0103 | 0.0226 |

Gate, INT8 (the files the browser would use), same test set: **FAIL**, nearly the same as FP32.

| inputs | recall | FPR all | never-trained | Tranco held-out | login pages | Tranco sign-in |
|---|---|---|---|---|---|---|
| fused | 0.881 | 0.0040 | 0.0075 | 0.0144 | 0.0099 | 0.0211 |

Other INT8 inputs (recall / worst safe set): url_only 0.916 / 0.0248, dom_only 0.496 / 0.0150, features_only 0.178 / 0.0120, url+dom 0.894 / 0.0211. Full report: models/page_guard/eval_report_int8.json.

About a third of the missed pages (32%) are one brand (betwinner, 2,702 of about 8,470). Do not tune on this test set.

Not run: shots, bench, the Archium and Hillium PRs, publish.

## Injection guard v2

2026-12-25, for injection-firewall. Trained on a Kaggle T4 (`injection_v2/kaggle/build.py`, 52 min for 5 epochs) on BrowseSafe-Bench plus the v1 rows.

- Gate, set before training: BrowseSafe test recall >= 0.85 (got 0.797, FAIL), false alarms <= 5% (1.3%, pass), hand-written test >= 16 of 20 caught (17, pass) and <= 4 flagged (3, pass). Scored once; don't tune on that test set.
- Dev recall was still rising slowly in epoch 5 (0.850), dev to test drop 0.05.
- v1 on the same pages: 58.6% caught, 23.7% flagged.
- The firewall's `src/guard.js` gives the same test recall (1,454 of 1,824) and one more false alarm (25 against 24) than Python; it cuts very long lines by characters instead of tokens.
