"""Stage and upload Page Guard: the models under page_guard/ in the model repo, the rows in the dataset repo.

  python page_guard/publish.py stage     copy models/page_guard → hf/model/page_guard, write hf/dataset/page_guard/*.parquet
  python page_guard/publish.py upload    upload both folders and tag the revision page-guard-v2

The dataset holds URLs, labels, extracted features and text only: no HTML, no screenshots, no phishing kits.
PhreshPhish rows keep their page text (CC BY 4.0; anti-phishing research only). Tranco rows keep URL, label and
features, not the page text (it is the site's own). Emails were scrubbed in build.py; this checks again.
"""
import gzip, json, re, shutil, subprocess, sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "page_guard"))
from extract import FEATURES  # noqa: E402

MODEL_REPO, DATA_REPO, TAG = "Lucasgitguy-co/browser-guard", "Lucasgitguy-co/browser-guard-data", "page-guard-v2"
SHIP = ["page_url.onnx", "page_url_int8.onnx", "page_dom.onnx", "page_dom_int8.onnx", "tokenizer.json", "tokenizer_config.json",
        "fusion.json", "eval_report.json", "eval_report_int8.json", "eval_report_baseline.json", "export_report_page_url.json",
        "export_report_page_dom.json", "latency_electron.json", "shots_ablation.json"]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]{1,64}@(?!example\.com)[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}")


def stage():
    src, dst = ROOT / "models/page_guard", ROOT / "hf/model/page_guard"
    dst.mkdir(parents=True, exist_ok=True)
    for f in SHIP:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
        else:
            print("missing (not shipped):", f)
    shutil.copy2(ROOT / "js/page_guard_brands.json", dst / "brands.json")

    out = ROOT / "hf/dataset/page_guard"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "source", "licence", "split", "label", "date", "target", "lang", "kind", "url", "domain", "has_password",
            "head", "text", *FEATURES]
    buf = {s: {c: [] for c in cols} for s in ("train", "dev", "test")}
    leaks = 0
    for r in map(json.loads, gzip.open(ROOT / "data/page_rows.jsonl.gz", "rt")):
        own_text = r["source"] == "phreshphish"
        row = {**r, "head": r["head"] if own_text else None, "text": r["text"] if own_text else None,
               **dict(zip(FEATURES, r["features"]))}
        leaks += any(EMAIL.search(row[k] or "") for k in ("url", "head", "text"))
        for c in cols:
            buf[r["split"]][c].append(row.get(c))
    assert leaks == 0, f"{leaks} rows still carry an email address"
    for s, b in buf.items():
        pq.write_table(pa.table(b), out / f"{s}.parquet", compression="zstd")
        print(s, len(b["id"]), "rows")


def upload():
    def run(*a):
        print("+", " ".join(a))
        subprocess.run(a, check=True)
    run("hf", "upload", MODEL_REPO, str(ROOT / "hf/model/page_guard"), "page_guard", "--commit-message", "Page Guard (v2): phishing page model")
    run("hf", "upload", MODEL_REPO, str(ROOT / "hf/model/README.md"), "README.md", "--commit-message", "Card: Page Guard section")
    run("hf", "upload", DATA_REPO, str(ROOT / "hf/dataset/page_guard"), "page_guard", "--repo-type", "dataset",
        "--commit-message", "Page Guard rows: URLs, labels, features, text")
    run("hf", "upload", DATA_REPO, str(ROOT / "hf/dataset/README.md"), "README.md", "--repo-type", "dataset", "--commit-message", "Card: Page Guard rows")
    run("hf", "repos", "tag", "create", MODEL_REPO, TAG, "-m", "Page Guard (v2)")
    run("hf", "repos", "tag", "create", DATA_REPO, TAG, "--repo-type", "dataset", "-m", "Page Guard (v2) rows")


if __name__ == "__main__":
    assert not EMAIL.search("https://x.example/?e=user@example.com") and EMAIL.search("bob@corp.com")
    {"stage": stage, "upload": upload}[sys.argv[1]]()
