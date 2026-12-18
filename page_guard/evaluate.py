"""Fuse the three parts on dev, pick the threshold on dev, score the gate on test once.

  python page_guard/evaluate.py --models models/page_guard [--int8]

Reads data/page_rows.jsonl.gz, scores dev + test with the exported ONNX files (the ones that ship),
fits a logistic regression on dev only over [url margin, dom margin, hand-made features], and writes
<models>/fusion.json (used by page_guard.ts) and <models>/eval_report.json.

Threshold rule (dev only): the lowest threshold whose false-positive rate is at most DEV_FPR on all safe dev
pages AND on safe dev pages with a password field. Test pages are scored with it, unchanged.
"""
import argparse, gzip, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "page_guard"))
from extract import FEATURES  # noqa: E402
from train import dom_ids, page_url_ids  # noqa: E402

DEV_FPR = 0.008  # margin under the 1% gate
GATE_RECALL, GATE_FPR = 0.95, 0.01
CLIP = 30.0


def margins(sess, pad, encs, bs=32):
    out = np.zeros(len(encs), dtype=np.float64)
    order = np.argsort([len(e) for e in encs])  # similar lengths per batch: less padding
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        L = max(len(encs[j]) for j in idx)
        ids = np.full((len(idx), L), pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for k, j in enumerate(idx):
            ids[k, :len(encs[j])], mask[k, :len(encs[j])] = encs[j], 1
        lg = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        out[idx] = lg[:, 1] - lg[:, 0]
        if i % (bs * 200) == 0:
            print(f"  {i}/{len(order)}", flush=True)
    return np.clip(out, -CLIP, CLIP)


def fpr_recall(y, s, thr):
    y = np.asarray(y)
    neg, pos = y == 0, y == 1
    return (float((s[neg] >= thr).mean()) if neg.any() else None, float((s[pos] >= thr).mean()) if pos.any() else None)


def pick_threshold(scores, y, pw):
    """Lowest threshold with FPR ≤ DEV_FPR on all safe dev rows and on safe dev rows with a password field."""
    neg = scores[y == 0]
    negpw = scores[(y == 0) & (pw == 1)]
    t = max(np.quantile(neg, 1 - DEV_FPR), np.quantile(negpw, 1 - DEV_FPR) if len(negpw) else -np.inf)
    return float(np.nextafter(t, np.inf))


def model_margins(a, d, rows):
    """URL and DOM margins from the exported ONNX files (the ones that ship), cached in <models>/margins{_int8}.npz."""
    tok = AutoTokenizer.from_pretrained(d)
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    suffix = "_int8" if a.int8 else ""
    sess = {k: ort.InferenceSession(str(d / f"page_{k}{suffix}.onnx"), so, providers=["CPUExecutionProvider"]) for k in ("url", "dom")}
    cache = d / f"margins{suffix}.npz"
    ids = [r["id"] for r in rows]
    if cache.exists() and list(np.load(cache, allow_pickle=True)["ids"]) == ids:
        m = np.load(cache, allow_pickle=True)
        return m["url"], m["dom"]
    print("url margins")
    mu = margins(sess["url"], tok.pad_token_id, [page_url_ids(tok, r["url"], 128) for r in rows], bs=64)
    print("dom margins")
    md = margins(sess["dom"], tok.pad_token_id, [dom_ids(tok, r["head"], r["text"], 512) for r in rows], bs=16)
    np.savez(cache, ids=np.array(ids, dtype=object), url=mu, dom=md)
    return mu, md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(ROOT / "models/page_guard"))
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--baseline", action="store_true", help="hand-made features only, no models: writes eval_report_baseline.json")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: rows per split")
    a = ap.parse_args()
    d = Path(a.models)
    d.mkdir(parents=True, exist_ok=True)
    rows, trained = [], set()  # trained: every site with a train or dev page
    for r in map(json.loads, gzip.open(ROOT / "data/page_rows.jsonl.gz", "rt")):
        if r["split"] != "test":
            trained.add(r["domain"])
        if r["split"] in ("dev", "test"):
            rows.append(r)
    if a.limit:
        by = defaultdict(list)
        for r in rows:
            by[r["split"]].append(r)
        rng = np.random.default_rng(0)
        rows = [r for v in by.values() for r in (rng.permutation(np.array(v, dtype=object))[: a.limit].tolist())]
    print(len(rows), "rows")
    mu, md = (np.zeros(len(rows)), np.zeros(len(rows))) if a.baseline else model_margins(a, d, rows)
    suffix = "_baseline" if a.baseline else "_int8" if a.int8 else ""
    X = np.column_stack([mu, md, np.array([r["features"] for r in rows])])
    y = np.array([r["label"] for r in rows])
    pw = np.array([r["has_password"] for r in rows])
    split = np.array([r["split"] for r in rows])
    src = np.array([r["source"] for r in rows])
    kind = np.array([r.get("kind") or "page" for r in rows])
    unseen = np.array([r["domain"] not in trained for r in rows])
    dev, test = split == "dev", split == "test"

    inputs = ["url", "dom", *FEATURES]
    parts = {"fused": list(range(len(inputs))), "url_only": [0], "dom_only": [1], "features_only": list(range(2, len(inputs))),
             "url+dom": [0, 1]}
    if a.baseline:
        parts = {"features_only": parts["features_only"]}
    report = {"rows": {s: {"safe": int(((split == s) & (y == 0)).sum()), "phishing": int(((split == s) & (y == 1)).sum())} for s in ("dev", "test")},
              "dev_fpr_target": DEV_FPR, "onnx": "none (baseline)" if a.baseline else "int8" if a.int8 else "fp32", "parts": {}}
    fusion = None
    for name, cols in parts.items():
        mean, scale = X[dev][:, cols].mean(0), X[dev][:, cols].std(0) + 1e-6
        lr = LogisticRegression(C=1.0, max_iter=2000).fit((X[dev][:, cols] - mean) / scale, y[dev])
        s = lr.decision_function((X[:, cols] - mean) / scale)
        thr = pick_threshold(s[dev], y[dev], pw[dev])
        sets = {
            "test phishing (PhreshPhish, after the cutoff)": test & (y == 1),
            "test safe, all": test & (y == 0),
            "test safe, PhreshPhish benign": test & (y == 0) & (src == "phreshphish"),
            "test safe, never-trained sites (no train or dev page on the site)": test & (y == 0) & unseen,
            "test safe, never-trained sites, Tranco held-out": test & (src == "tranco"),
            "test safe, login pages (password field, any source)": test & (y == 0) & (pw == 1),
            "test safe, Tranco held-out sign-in pages": test & (src == "tranco") & ((kind == "login") | (pw == 1)),
            "dev safe, all": dev & (y == 0),
            "dev phishing": dev & (y == 1),
        }
        res = {}
        for k, m in sets.items():
            f, r = fpr_recall(y[m], s[m], thr)
            res[k] = {"n": int(m.sum()), **({"false_positive_rate": round(f, 4)} if f is not None else {}), **({"recall": round(r, 4)} if r is not None else {})}
        rec = res["test phishing (PhreshPhish, after the cutoff)"]["recall"]
        fprs = [res[k]["false_positive_rate"] for k in sets if k.startswith("test safe")]
        res["gate"] = {"recall": rec, "worst_test_fpr": max(fprs), "pass": rec >= GATE_RECALL and max(fprs) <= GATE_FPR}
        report["parts"][name] = res
        print(name, json.dumps(res["gate"]))
        if name == "fused":
            p = 1 / (1 + np.exp(-thr))
            fusion = {"inputs": inputs, "mean": mean.tolist(), "scale": scale.tolist(), "weights": lr.coef_[0].tolist(),
                      "bias": float(lr.intercept_[0]), "threshold": float(p), "logit_threshold": thr,
                      "rule": f"lowest threshold with dev FPR <= {DEV_FPR} on all safe dev pages and on safe dev pages with a password field"}
            # recall per month of first sighting, fused
            months = np.array([(r["date"] or "")[:7] for r in rows])
            report["fused_recall_by_month"] = {mo: round(float((s[test & (y == 1) & (months == mo)] >= thr).mean()), 4)
                                               for mo in sorted(set(months[test & (y == 1)]))}
            miss = np.where(test & (y == 1) & (s < thr))[0]
            report["fused_missed_targets"] = dict(sorted(((t, int(n)) for t, n in zip(*np.unique([rows[i]["target"] or "none" for i in miss], return_counts=True))), key=lambda kv: -kv[1])[:15]) if len(miss) else {}
            fp = np.where(test & (y == 0) & (s >= thr))[0]
            report["fused_false_positive_examples"] = [{"url": rows[i]["url"][:120], "source": rows[i]["source"], "score": round(float(1 / (1 + np.exp(-s[i]))), 3)} for i in fp[:25]]
    if fusion and not a.int8:
        (d / "fusion.json").write_text(json.dumps(fusion, indent=1))
    (d / f"eval_report{suffix}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["parts"][list(parts)[0]], indent=1))


if __name__ == "__main__":
    main()
