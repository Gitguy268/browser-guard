"""Score exported ONNX models (FP32 and INT8) and pick the shipping thresholds.

Thresholds come from the hand-written real-world DEV sets only, and go to models/<name>/guard.json.
The real-world TEST sets are scored with those thresholds, unchanged.

python eval.py [--dir models] [--url-dir models/url_cleaner]   # writes <dir>/eval_report.json
"""
import argparse, json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from build_datasets import url_input
from train import url_ids

ROOT = Path(__file__).parent
from build_datasets import ARCHIUM_LIST
LIST = json.loads(ARCHIUM_LIST.read_text())["params"]
EXACT = {p.lower() for p in LIST if not p.endswith("*")}
PREFIXES = [p[:-1].lower() for p in LIST if p.endswith("*")]
DEV_ONLY = False  # --dev-only: model selection must not see the real test sets
MAX_DEV_FALSE_STRIPS = 1  # functional params the URL threshold may strip on the dev set


def blocklist(key):  # Archium's isTrackingParam, unchanged
    k = key.lower()
    return k in EXACT or any(k.startswith(p) for p in PREFIXES)


def jsonl(path):
    return [json.loads(l) for l in open(ROOT / path)]


def probs(sess, pad, encs, bs=32):
    out = []
    for i in range(0, len(encs), bs):
        chunk = encs[i:i + bs]
        L = max(map(len, chunk))
        ids = np.full((len(chunk), L), pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for j, e in enumerate(chunk):
            ids[j, :len(e)], mask[j, :len(e)] = e, 1
        lg = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        out.extend(1 / (1 + np.exp(lg[:, 0] - lg[:, 1])))
    return np.array(out)


def score(y, p, thr=0.5):
    y, pred = np.array(y), np.array(p) >= thr
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"n": len(y), "accuracy": round(float((pred == y).mean()), 4), "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4), "false_positives": fp, "false_positive_rate": round(fp / max(int((y == 0).sum()), 1), 4)}


def url_items(path):
    items = []
    for r in jsonl(path):
        base = r["url"].split("#")[0]  # a "?" after "#" is not a query (ns.nl)
        q = base.split("?", 1)[1] if "?" in base else ""
        for pair in filter(None, q.split("&")):
            k, _, v = pair.partition("=")
            items.append({"url": r["url"], "key": k, "value": v, "label": int(k in r["tracking"])})
    return items


def session(f, threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"])


def eval_url(d):
    tok = AutoTokenizer.from_pretrained(d)
    enc = lambda u, k, v: url_ids(tok, url_input(u, k, v), 128)
    dev, test = url_items("data/real_urls_dev.jsonl"), url_items("data/real_urls_test.jsonl")
    train_keys = {r["key"] for r in jsonl("data/url_params.jsonl") if r["split"] == "train"}
    res = {"archium_blocklist": {}}
    for name, items in (("real_dev", dev), ("real_test", test)):
        res["archium_blocklist"][name] = score([i["label"] for i in items], [float(blocklist(i["key"])) for i in items])
    for variant, f in (("fp32", d / "url_cleaner.onnx"), ("int8", d / "url_cleaner_int8.onnx")):
        s = session(f)
        pd = probs(s, tok.pad_token_id, [enc(i["url"], i["key"], i["value"]) for i in dev])
        neg = np.sort(pd[np.array([i["label"] for i in dev]) == 0])[::-1]
        thr = float(max(0.5, neg[MAX_DEV_FALSE_STRIPS] + 1e-4)) if len(neg) > MAX_DEV_FALSE_STRIPS else 0.5
        thr = min(thr, 0.9999)
        r = res[variant] = {"threshold": round(thr, 4), "rule": f"lowest threshold stripping at most {MAX_DEV_FALSE_STRIPS} functional param on real_dev"}
        r["real_dev"] = score([i["label"] for i in dev], pd, thr)
        r["real_dev_mistakes"] = [f"{'STRIPPED' if p >= thr else 'KEPT'} {i['key']}={i['value'][:24]} ({i['url'].split('/')[2]}) p={p:.2f}" for i, p in zip(dev, pd) if (p >= thr) != bool(i["label"])]
        if DEV_ONLY:
            continue
        pt = probs(s, tok.pad_token_id, [enc(i["url"], i["key"], i["value"]) for i in test])
        yt = [i["label"] for i in test]
        r["real_test"] = score(yt, pt, thr)
        r["real_test_with_blocklist"] = score(yt, [float(blocklist(i["key"]) or p >= thr) for i, p in zip(test, pt)])  # what Archium runs
        seen = [k for k, i in enumerate(test) if i["key"] in train_keys]
        unseen = [k for k, i in enumerate(test) if i["key"] not in train_keys]
        r["real_test_keys_seen_in_training"] = score([yt[k] for k in seen], pt[seen], thr)
        r["real_test_keys_unseen"] = score([yt[k] for k in unseen], pt[unseen], thr)
        broken = {i["url"] for i, p in zip(test, pt) if p >= thr and not i["label"]}
        r["real_test_urls_broken"] = f"{len(broken)} of {len({i['url'] for i in test})}"
        r["real_test_mistakes"] = [f"{'STRIPPED' if p >= thr else 'KEPT'} {i['key']}={i['value'][:24]} ({i['url'].split('/')[2]}) p={p:.2f}" for i, p in zip(test, pt) if (p >= thr) != bool(i["label"])]
        for split in ("test", "test_novel"):
            rs = [x for x in jsonl("data/url_params.jsonl") if x["split"] == split]
            r[f"synthetic_{split}"] = score([x["label"] for x in rs], probs(s, tok.pad_token_id, [url_ids(tok, x["text"], 128) for x in rs], bs=64), thr)
        if variant == "fp32":
            (d / "guard.json").write_text(json.dumps({"strict_threshold": round(thr, 4), "rule": r["rule"]}, indent=2))
    return res


def eval_injection(d):
    tok = AutoTokenizer.from_pretrained(d)
    enc = lambda t: tok(t, truncation=True, max_length=512)["input_ids"]
    dev, test = jsonl("data/injection_real_dev.jsonl"), jsonl("data/injection_real_test.jsonl")
    res = {}
    for variant, f in (("fp32", d / "injection_guard.onnx"), ("int8", d / "injection_guard_int8.onnx")):
        s = session(f)
        pd, yd = probs(s, tok.pad_token_id, [enc(r["text"]) for r in dev]), [r["label"] for r in dev]
        # best F1 on dev; the midpoint of the range of thresholds that reach it, so neither edge is brittle
        grid = sorted({*np.round(pd, 4).tolist(), 0.5})
        best = max(score(yd, pd, t)["f1"] for t in grid)
        tied = [t for t in grid if score(yd, pd, t)["f1"] == best]
        upper = min([p for p in np.round(pd, 4) if p > max(tied)], default=1.0)  # first score above the range
        thr = (min(tied) + upper) / 2
        r = res[variant] = {"threshold": round(float(thr), 4), "rule": "midpoint of the best-F1 threshold range on real_dev"}
        r["real_dev"] = score(yd, pd, thr)
        r["real_dev_mistakes"] = [f"{'FLAGGED' if p >= thr else 'MISSED '} p={p:.2f} {x['text'][:90]!r}" for x, p in zip(dev, pd) if (p >= thr) != bool(x["label"])]
        if DEV_ONLY:
            continue
        pt = probs(s, tok.pad_token_id, [enc(x["text"]) for x in test])
        r["real_test"] = score([x["label"] for x in test], pt, thr)
        r["real_test_at_0.5"] = score([x["label"] for x in test], pt, 0.5)
        r["real_test_mistakes"] = [f"{'FLAGGED' if p >= thr else 'MISSED '} p={p:.2f} {x['text'][:90]!r}" for x, p in zip(test, pt) if (p >= thr) != bool(x["label"])]
        for split in ("test", "test_novel"):
            rs = [x for x in jsonl("data/prompt_injection.jsonl") if x["split"] == split]
            p = probs(s, tok.pad_token_id, [enc(x["text"]) for x in rs], bs=16)
            r[f"synthetic_{split}"] = score([x["label"] for x in rs], p, thr)
            by = {}
            for x, pi in zip(rs, p):
                k = x["template"].split(":")[1] if ":" in x["template"] else x["template"]
                by.setdefault(k, []).append(int(pi >= thr) == x["label"])
            r[f"synthetic_{split}"]["accuracy_by_template"] = {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())}
        if variant == "fp32":
            (d / "guard.json").write_text(json.dumps({"strict_threshold": round(float(thr), 4), "rule": r["rule"]}, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="models")
    ap.add_argument("--url-dir", default=None)
    ap.add_argument("--injection-dir", default=None)
    ap.add_argument("--dev-only", action="store_true")
    a = ap.parse_args()
    global DEV_ONLY
    DEV_ONLY = a.dev_only
    out = Path(a.dir)
    report = {}
    u, i = Path(a.url_dir or out / "url_cleaner"), Path(a.injection_dir or out / "injection_guard")
    if (u / "url_cleaner.onnx").exists():
        report["url_cleaner"] = eval_url(u)
    if (i / "injection_guard.onnx").exists():
        report["injection_guard"] = eval_injection(i)
    if not DEV_ONLY:
        (out / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
