"""PhreshPhish (CC BY 4.0, anti-phishing research only) → extracted rows, one shard at a time.

Each parquet shard is downloaded, read in row batches, reduced to what extract.raw() returns plus
the label, date, target and language, and deleted. Raw HTML never leaves data/raw and is never published.
Re-run to resume: finished shards are skipped.

python page_guard/prep_phreshphish.py [--workers 6]
"""
import argparse, gzip, json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "page_guard"))
RAW = ROOT / "data/raw/phreshphish"
OUT = ROOT / "data/raw/pp_extract"
REPO = "phreshphish/phreshphish"


def shard(name: str) -> str:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    import extract
    out = OUT / f"{Path(name).stem}.jsonl.gz"
    if out.exists():
        return f"{name}: done before"
    path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=RAW)
    n = 0
    tmp = out.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=200):
            for r in batch.to_pylist():
                x = extract.raw(r["html"] or "", r["url"])
                x.update(sha256=r["sha256"], label=r["label"], target=r["target"], date=str(r["date"]), lang=r["lang"],
                         split=Path(name).stem.split("-")[0], html_len=len(r["html"] or ""))
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
                n += 1
    tmp.rename(out)
    os.remove(path)
    return f"{name}: {n} rows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    from huggingface_hub import HfApi
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    with ProcessPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(shard, n) for n in names]):
            print(fut.result(), flush=True)


if __name__ == "__main__":
    main()
