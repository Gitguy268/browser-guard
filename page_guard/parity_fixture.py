"""Python side of the extract/summarize parity check.

  python page_guard/parity_fixture.py                 js/fixtures/pages/*.html → js/fixtures/page_parity.json (in git)
  python page_guard/parity_fixture.py --real 300      also 300 crawled safe pages → data/raw/page_parity_real.json (local only)

Then: cd js && npm run parity   (renders each page in Chromium with JS off and the network blocked)
"""
import argparse, glob, gzip, json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "page_guard"))
import extract  # noqa: E402


def row(html, url):
    r = extract.raw(html, url)
    return {"url": url, "html": html, "raw": r, "summary": extract.summarize(r)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0, help="also N safe crawled pages → data/raw/bench_pages.json for js/bench_electron.mjs")
    a = ap.parse_args()
    rows = []
    for p in sorted((ROOT / "js/fixtures/pages").glob("*.html")):
        html = p.read_text()
        url = re.search(r"<!-- url: (\S+) -->", html).group(1)
        rows.append({"name": p.stem, **row(html, url)})
    (ROOT / "js/fixtures/page_parity.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(f"{len(rows)} fixture pages")
    if a.real or a.bench:
        pages = []
        for f in sorted(glob.glob(str(ROOT / "data/raw/tranco/pages-*.jsonl.gz"))):
            try:
                with gzip.open(f, "rt") as g:
                    pages += [r for r in map(json.loads, g) if r.get("html") and r.get("status", 999) < 400]
            except (EOFError, OSError):
                pass
        random.Random(0).shuffle(pages)
        if a.real:
            real = [{"name": p["domain"] + "/" + p["kind"], **row(p["html"], p["final_url"])} for p in pages[: a.real]]
            (ROOT / "data/raw/page_parity_real.json").write_text(json.dumps(real, ensure_ascii=False))
            print(f"{len(real)} real pages")
        if a.bench:
            bench = [{"url": p["final_url"], "html": p["html"]} for p in pages[-a.bench:]]
            (ROOT / "data/raw/bench_pages.json").write_text(json.dumps(bench, ensure_ascii=False))
            print(f"{len(bench)} bench pages")


if __name__ == "__main__":
    main()
