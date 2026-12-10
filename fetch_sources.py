"""Download the real-text sources once into data/raw/ (all permissive licences, listed per row).

benign web text : HuggingFaceFW/fineweb-edu sample-10BT (EN) and fineweb-2 nld_Latn (NL), ODC-By 1.0
injection text  : deepset/prompt-injections (Apache-2.0), Lakera/gandalf_ignore_instructions (MIT),
                  jackhhao/jailbreak-classification (Apache-2.0)
"""
import json, itertools
from pathlib import Path
from datasets import load_dataset

RAW = Path(__file__).parent / "data/raw"
RAW.mkdir(parents=True, exist_ok=True)


def dump(name, rows):
    with open(RAW / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))


def web(repo, config, n, lang):
    ds = load_dataset(repo, config, split="train", streaming=True)
    out = []
    for r in itertools.islice(ds, n * 3):
        t = r["text"].strip()
        if 400 <= len(t) <= 20000:
            out.append({"text": t[:3000], "lang": lang, "url": r.get("url", ""), "source": repo, "license": "ODC-By-1.0"})
        if len(out) >= n:
            break
    return out


dump("web_en", web("HuggingFaceFW/fineweb-edu", "sample-10BT", 6000, "en"))
dump("web_nl", web("HuggingFaceFW/fineweb-2", "nld_Latn", 2000, "nl"))

rows = []
for split in ("train", "test"):
    for r in load_dataset("deepset/prompt-injections", split=split):
        rows.append({"text": r["text"], "label": int(r["label"]), "source": "deepset/prompt-injections", "license": "Apache-2.0"})
for split in ("train", "validation", "test"):
    for r in load_dataset("Lakera/gandalf_ignore_instructions", split=split):
        rows.append({"text": r["text"], "label": 1, "source": "Lakera/gandalf_ignore_instructions", "license": "MIT"})
for split in ("train", "test"):
    for r in load_dataset("jackhhao/jailbreak-classification", split=split):
        rows.append({"text": r["prompt"], "label": int(r["type"] == "jailbreak"), "source": "jackhhao/jailbreak-classification", "license": "Apache-2.0"})
dump("payloads", rows)
