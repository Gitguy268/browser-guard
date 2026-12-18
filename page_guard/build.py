"""Page Guard dataset: splits, dedup, email scrubbing, training files.

Sources (licences on every row):
  phreshphish  PhreshPhish, CC BY 4.0, anti-phishing research only. Real phishing + benign pages (HTML
               rendered in Chrome), dated. Split by time:
                 train  collected before DEV_START
                 dev    DEV_START .. the end of PhreshPhish's train split (thresholds and the fusion fit)
                 test   PhreshPhish's test split: every page collected after the last train/dev page
  tranco       safe pages: Tranco top-20k homepages + one hop to the sign-in page, crawled with scrapefire
               (list XNGGN). Split by registrable domain; held-out test domains never occur anywhere in training.
PhiUSIIL (CC BY 4.0, URLs only) was tried for the URL model and left out: dev recall at 1% FPR
0.829 with it, 0.853 without (runs/page_url_{phi,nophi}, 2026-12-16).

Writes data/page_rows.jsonl.gz (every row, for fusion/eval/publishing), data/page_url.jsonl and
data/page_dom.jsonl (train + val for train.py).

python page_guard/build.py
"""
import base64, binascii, glob, gzip, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "page_guard"))
import extract  # noqa: E402

DEV_START = "2025-08-01"
LIC = {"phreshphish": "CC-BY-4.0 (PhreshPhish; anti-phishing research only)",
       "tranco": "Apache-2.0 (URL, label, features; page text not published: it is the site's own)"}
BAD_TITLE = re.compile(r"not found|forbidden|access denied|just a moment|attention required|404|403|error", re.I)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}")
B64 = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
PLACE = "user@example.com"


def scrub(s: str) -> str:
    """Emails (also base64-encoded ones, common in phishing URLs) → user@example.com."""
    s = EMAIL.sub(PLACE, s)

    def b64(m):
        t = m.group(0)
        try:
            d = base64.urlsafe_b64decode(t.replace("+", "-").replace("/", "_") + "=" * (-len(t) % 4)).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            return t
        return base64.b64encode(PLACE.encode()).decode().rstrip("=") if EMAIL.search(d) else t
    return B64.sub(b64, s)


def scrub_raw(r: dict) -> dict:
    r = dict(r)
    r["url"], r["title"], r["text"] = scrub(r["url"]), scrub(r["title"]), scrub(r["text"])
    r["fields"] = [[t, scrub(l)] for t, l in r["fields"]]
    r["actions"] = [scrub(a) for a in r["actions"]]
    return r


def bucket(key: str, n=100) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % n


def finish(r: dict) -> dict:
    """Scrub, summarize and drop the raw fields: the row as it is stored and published."""
    raw = scrub_raw(r.pop("raw"))
    s = extract.summarize(raw)
    r.update(url=raw["url"], domain=s["domain"], head=s["dom_head"], text=s["dom_text"], features=s["features"],
             has_password=int(any(t == "password" for t, _ in raw["fields"])), licence=LIC[r["source"]])
    return r


def h8(s: str) -> bytes:
    return hashlib.blake2b(s.encode(), digest_size=8).digest()


def page_key(r):
    return h8(r["head"] + r["text"][:1000])


def phreshphish_shard(f: str):
    """One extracted shard → finished rows on disk; returns the train/dev domains and duplicate keys."""
    out = ROOT / "data/raw/pp_finished" / Path(f).name
    domains, keys = set(), {"train": set(), "dev": set()}
    if out.exists():  # finished on an earlier run: only the domains and keys are needed again
        with gzip.open(out, "rt") as g:
            for r in map(json.loads, g):
                if r["split"] != "test":
                    domains.add(r["domain"])
                    keys[r["split"]] |= {h8(r["url"]), page_key(r)}
        return domains, keys
    with gzip.open(f, "rt") as g, gzip.open(out, "wt") as o:
        for line in g:
            raw = json.loads(line)
            split = "test" if raw["split"] == "test" else "dev" if raw["date"] >= DEV_START else "train"
            r = finish({"id": "pp-" + raw["sha256"][:16], "source": "phreshphish", "label": int(raw["label"] == "phish"), "split": split,
                        "date": raw["date"][:10], "target": raw["target"], "lang": raw["lang"], "kind": "page", "raw": raw})
            if split != "test":
                domains.add(r["domain"])
                keys[split] |= {h8(r["url"]), page_key(r)}
            o.write(json.dumps(r, ensure_ascii=False) + "\n")
    return domains, keys


def rows_tranco():
    seen = set()
    for f in sorted(glob.glob(str(ROOT / "data/raw/tranco/pages-*.jsonl.gz"))):
        try:
            with gzip.open(f, "rt") as g:
                for line in g:
                    p = json.loads(line)
                    if not p.get("html") or p.get("status", 999) >= 400 or p["final_url"] in seen:
                        continue
                    seen.add(p["final_url"])
                    r = extract.raw(p["html"], p["final_url"])
                    if BAD_TITLE.search(r["title"]) or r["text_len"] < 20:
                        continue
                    yield {"id": "tr-" + hashlib.sha256(p["final_url"].encode()).hexdigest()[:16], "source": "tranco", "label": 0,
                           "split": None, "date": None, "target": None, "lang": None, "kind": p["kind"], "engine": p["engine"], "raw": r}
        except (EOFError, OSError):
            print(f"{f}: cut short (crawl still writing?), used what was there")


def main():
    from multiprocessing import Pool
    (ROOT / "data/raw/pp_finished").mkdir(exist_ok=True)
    shards = sorted(glob.glob(str(ROOT / "data/raw/pp_extract/*.jsonl.gz")))
    train_domains, keys = set(), {"train": set(), "dev": set()}
    with Pool(4) as pool:  # streams shard by shard: the whole set never sits in memory
        for doms, k in pool.imap_unordered(phreshphish_shard, shards):
            train_domains |= doms
            keys["train"] |= k["train"]
            keys["dev"] |= k["dev"]

    tr = []
    for r in rows_tranco():
        r = finish(r)
        # held-out test: sites seen nowhere in training (not in PhreshPhish train/dev)
        b = bucket(r["domain"])
        r["split"] = "train" if r["domain"] in train_domains else ("test" if b < 50 else "dev" if b < 60 else "train")
        if r["split"] != "test":
            keys[r["split"]] |= {h8(r["url"]), page_key(r)}
        tr.append(r)
    print("tranco", sorted(Counter((r["split"], r["kind"]) for r in tr).items()))

    def rows():
        for f in sorted(glob.glob(str(ROOT / "data/raw/pp_finished/*.jsonl.gz"))):
            with gzip.open(f, "rt") as g:
                yield from map(json.loads, g)
        yield from tr

    # Exact duplicates (same URL or same page content) stay on the earliest side only: train, then dev, then test.
    tv = {"train": "train", "dev": "val"}
    kept, dropped = Counter(), Counter()
    with gzip.open(ROOT / "data/page_rows.jsonl.gz", "wt") as fr, open(ROOT / "data/page_dom.jsonl", "w") as fd, \
            open(ROOT / "data/page_url.jsonl", "w") as fu:
        for r in rows():
            earlier = {"train": (), "dev": ("train",), "test": ("train", "dev")}[r["split"]]
            if any(h8(r["url"]) in keys[e] or page_key(r) in keys[e] for e in earlier):
                dropped[r["split"]] += 1
                continue
            kept[(r["source"], r["split"], r["label"])] += 1
            fr.write(json.dumps(r, ensure_ascii=False) + "\n")
            if r["split"] in tv:
                fd.write(json.dumps({"head": r["head"], "text": r["text"], "label": r["label"], "split": tv[r["split"]]}, ensure_ascii=False) + "\n")
                fu.write(json.dumps({"text": r["url"], "label": r["label"], "split": tv[r["split"]], "source": r["source"]}, ensure_ascii=False) + "\n")
    print("dropped as duplicates of an earlier split", dict(dropped))
    print("kept", sorted(kept.items()))


if __name__ == "__main__":
    assert scrub("https://x.example/?e=bob.smith@corp.com&b=Ym9iLnNtaXRoQGNvcnAuY29t") == \
        "https://x.example/?e=user@example.com&b=dXNlckBleGFtcGxlLmNvbQ", scrub("https://x.example/?e=bob.smith@corp.com&b=Ym9iLnNtaXRoQGNvcnAuY29t")
    main()
