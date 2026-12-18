"""Smaller training files for the fanless M4: every crawled safe (Tranco) row, the rest a random sample.

  python page_guard/sample.py --train 160000 --val 8000
writes data/page_dom_s.jsonl and data/page_url_s.jsonl (the same rows; build.py writes both files row for row).
"""
import argparse, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=160000)
    ap.add_argument("--val", type=int, default=8000)
    a = ap.parse_args()
    rnd = random.Random(0)
    urls = [json.loads(l) for l in open(ROOT / "data/page_url.jsonl")]
    doms = [json.loads(l) for l in open(ROOT / "data/page_dom.jsonl")]
    assert len(urls) == len(doms) and all(u["label"] == d["label"] and u["split"] == d["split"] for u, d in zip(urls, doms))
    pick = []
    for split, n in (("train", a.train), ("val", a.val)):
        idx = [i for i, u in enumerate(urls) if u["split"] == split]
        must = [i for i in idx if urls[i]["source"] == "tranco"]
        rest = [i for i in idx if urls[i]["source"] != "tranco"]
        pick += must + rnd.sample(rest, max(0, min(len(rest), n - len(must))))
    rnd.shuffle(pick)
    w = lambda name, rows: open(ROOT / f"data/{name}", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    w("page_dom_s.jsonl", [doms[i] for i in pick])
    w("page_url_s.jsonl", [urls[i] for i in pick])
    print(len(pick), "rows;", sum(urls[i]["split"] == "train" for i in pick), "train;", sum(urls[i]["label"] for i in pick), "phishing")


if __name__ == "__main__":
    main()
