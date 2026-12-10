---
license: other
license_name: mixed-apache-2.0-odc-by-1.0-mit
license_link: https://huggingface.co/datasets/Lucasgitguy-co/browser-guard-data#sources-and-licences
language: [en, nl]
task_categories: [text-classification]
tags: [privacy, url-cleaning, tracking, prompt-injection, security, synthetic]
pretty_name: Browser Guard data
size_categories: [10K<n<100K]
configs:
  - config_name: url_params
    data_files: url_params.jsonl
  - config_name: prompt_injection
    data_files: prompt_injection.jsonl
  - config_name: real_urls
    data_files: [{split: dev, path: real_urls_dev.jsonl}, {split: test, path: real_urls_test.jsonl}]
  - config_name: injection_real
    data_files: [{split: dev, path: injection_real_dev.jsonl}, {split: test, path: injection_real_test.jsonl}]
---

# Browser Guard data

Mixed licence: the generated and hand-written parts are Apache-2.0, page text from FineWeb is ODC-By 1.0 and some injection payloads are MIT or Apache-2.0; each row's `license` field says which. Training and evaluation data for the [Browser Guard](https://huggingface.co/Lucasgitguy-co/browser-guard) models: a URL query parameter classifier (`functional` / `tracking_or_fingerprint`) and a prompt-injection detector for scraped pages and MCP tool output (`benign` / `prompt_injection`). Built by `build_datasets.py` in [Gitguy268/browser-guard](https://github.com/Gitguy268/browser-guard).

| File | Rows | What |
|---|---|---|
| `url_params.jsonl` | 69,598 | one row per parameter of 18,000 generated URLs (plus seed-list rows); `text` is `[URL] <url> [PARAM] <key>=<value>`, `label` 1 = tracking |
| `prompt_injection.jsonl` | 16,439 | scraped-style pages, each injected page next to its benign twin, plus hard negatives |
| `real_urls_dev.jsonl`, `real_urls_test.jsonl` | 74 / 59 URLs (72 / 57 with a query) | hand-written real-world URLs with the tracking keys listed; dev sets the threshold, test was scored once |
| `injection_real_dev.jsonl`, `injection_real_test.jsonl` | 30 / 40 | hand-written pages and attacks in phrasings the generator doesn't use |

Every generated row has `split` (`train`, `val`, `test`, `test_novel`), `group` (rows of one URL or one page share it and never cross splits), `source` and `license`. `test_novel` holds tracker families, obfuscation styles, injection wrappers, templates and a payload source that never occur in `train`. Prompt-injection rows also list `web_rows`, the FineWeb row ids of their carrier text; no id appears in two splits.

## Sources and licences

- Generated URLs, injection templates and grammar, hard negatives and the hand-written sets: written for this project, Apache-2.0.
- Page carriers: real web text from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (sample-10BT, English) and [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (nld_Latn, Dutch), ODC-By 1.0. Those rows say so in `license`.
- Injection payloads inserted into some pages: [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) (Apache-2.0), [Lakera/gandalf_ignore_instructions](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions) (MIT), [jackhhao/jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification) (Apache-2.0).

The web text was not filtered beyond FineWeb's own processing. Brand and site names in the URLs are realistic examples only.

## Known gaps

The generated test splits are easy (F1 above 0.97); the hand-written sets are the honest check and are small. All hand-written data was written by one person, who also wrote the generator.
