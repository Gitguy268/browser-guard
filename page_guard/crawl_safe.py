"""Safe pages: Tranco top-N homepages plus one hop to each site's sign-in page, fetched with scrapefire.

Runs in scrapefire's venv (~/.venvs/scrapefire). Writes data/raw/tranco/pages-*.jsonl.gz with the
rendered HTML (a real browser for JS-built pages, like PhreshPhish's Selenium crawl). Never submits a form, keeps no cookies between sites, and fetches
two pages per site at most. Re-run to resume: domains already written are skipped.

~/.venvs/scrapefire/bin/python page_guard/crawl_safe.py --top 30000 --concurrency 32 --max-sites 1500   (repeat until "0 to go")
"""
import argparse, asyncio, gzip, json, re, sys
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import lxml.html
from scrapefire.fetch import BROWSER, fetch, verdict

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "data/raw/tranco"
LOGIN_TEXT = re.compile(r"\b(sign[ -]?in|log[ -]?in|login|signin|my account|inloggen|anmelden|connexion|se connecter|iniciar sesi[oó]n|entrar|accedi|ログイン|登录|登入|로그인|войти)\b", re.I)
LOGIN_HREF = re.compile(r"(sign[-_]?in|log[-_]?in|/auth|/account|/sso|/myaccount)", re.I)


def login_link(html: str, url: str) -> str | None:
    try:
        doc = lxml.html.document_fromstring(html[:3_000_000])
    except (ValueError, lxml.etree.ParserError):
        return None
    best = None
    for a in doc.iter("a"):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        text = " ".join(a.text_content().split())[:60]
        if LOGIN_TEXT.search(text) or LOGIN_TEXT.search(a.get("aria-label") or ""):
            return urljoin(url, href)
        if best is None and LOGIN_HREF.search(href):
            best = urljoin(url, href)
    return best


async def get(url: str):
    """Plain HTTP first; a real browser only for pages built by JS (scrapefire's verdict). Bot walls
    and dead hosts are skipped, not fought: no stealth engine, no challenge solving."""
    try:
        p = await fetch(url, engine="http", timeout_ms=15000)
        v = verdict(p)
        if v == "stealth":
            return {"error": f"blocked ({p.status})", "status": p.status}
        if v == "browser":
            p = await fetch(p.url, engine="browser", timeout_ms=20000)
    except Exception as e:  # noqa: BLE001 - a dead site is just skipped
        return {"error": str(e)[:200]}
    return {"final_url": p.url, "status": p.status, "engine": p.engine, "html": p.html}


async def site(rank: int, dom: str, sem, out):
    async with sem:
        home = await get(f"https://{dom}/")
        rows = [{"rank": rank, "domain": dom, "kind": "home", "url": f"https://{dom}/", **home}]
        if home.get("html") and home.get("status", 999) < 400:
            nxt = login_link(home["html"], home["final_url"])
            if nxt and urlsplit(nxt).scheme in ("http", "https"):
                rows.append({"rank": rank, "domain": dom, "kind": "login", "url": nxt, **(await get(nxt))})
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=30000)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-sites", type=int, default=0, help="stop after this many sites (the browser leaks; a loop restarts us)")
    a = ap.parse_args()
    done = set()
    for f in DIR.glob("pages-*.jsonl.gz"):
        try:
            with gzip.open(f, "rt") as g:
                done.update(json.loads(l)["domain"] for l in g)
        except (EOFError, OSError, json.JSONDecodeError):
            pass  # a part cut short by a stop; its finished lines still count
    todo = []
    for line in open(DIR / "top-1m.csv"):
        rank, dom = line.strip().split(",")
        if int(rank) > a.top:
            break
        if dom not in done:
            todo.append((int(rank), dom))
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    if a.max_sites:
        todo = todo[: a.max_sites]
    part = len(list(DIR.glob("pages-*.jsonl.gz")))
    queue = asyncio.Queue()
    for item in todo:
        queue.put_nowait(item)
    sem = asyncio.Semaphore(a.concurrency)
    with gzip.open(DIR / f"pages-{part:03d}.jsonl.gz", "wt") as out:
        async def worker():  # a pool, not batches: one slow site never holds up the rest
            while not queue.empty():
                r, d = queue.get_nowait()
                await site(r, d, sem, out)
                left = queue.qsize()
                if left % 500 == 0:
                    out.flush()
                    print(f"{len(todo) - left} / {len(todo)}", flush=True)
        await asyncio.gather(*(worker() for _ in range(a.concurrency)))
    await BROWSER.close()


if __name__ == "__main__":
    asyncio.run(main())
