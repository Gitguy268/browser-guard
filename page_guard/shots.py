"""Screenshot ablation: does a picture of the page add ≥ 2 points of recall at the same false-positive rate?

  python page_guard/shots.py prep      4 PhreshPhish shards (data/raw/shots_src) → data/raw/shots_in.jsonl (dev + test rows only)
  node js/render_shots.mjs data/raw/shots_in.jsonl data/raw/shots   (inert, offline rendering; see that file)
  python page_guard/shots.py eval      CLIP image embeddings + 5-fold CV on the rendered test rows

Both classes are rendered the same way (stored HTML, no network), so neither gets its CSS or images:
the test is fair between classes but weaker than live screenshots. The comparison:
  base   logistic regression on the shipped fusion inputs (url margin, dom margin, hand-made features)
  shot   the same plus a 32-d PCA of the CLIP ViT-B/32 image embedding
Recall is read at the threshold giving 1% FPR on each held-out fold's safe pages.
"""
import gzip, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "page_guard"))
SRC = ROOT / "data/raw/shots_src/data"
SHOTS = ROOT / "data/raw/shots"


def rows_by_id():
    return {r["id"]: r for r in map(json.loads, gzip.open(ROOT / "data/page_rows.jsonl.gz", "rt")) if r["split"] in ("dev", "test")}


def prep():
    import pyarrow.parquet as pq
    keep = rows_by_id()
    n = 0
    with open(ROOT / "data/raw/shots_in.jsonl", "w") as f:
        for p in sorted(SRC.glob("*.parquet")):
            for b in pq.ParquetFile(p).iter_batches(batch_size=200, columns=["sha256", "url", "html"]):
                for r in b.to_pylist():
                    i = "pp-" + r["sha256"][:16]
                    if i in keep and r["html"]:
                        f.write(json.dumps({"id": i, "url": r["url"], "html": r["html"]}) + "\n")
                        n += 1
    print(n, "pages to render")


def recall_at_fpr(y, s, fpr=0.01):
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float((s[y == 1] > thr).mean())


def evaluate():
    import torch
    from PIL import Image
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from transformers import CLIPModel, CLIPProcessor

    rows = rows_by_id()
    m = np.load(ROOT / "models/page_guard/margins.npz", allow_pickle=True)
    at = {i: k for k, i in enumerate(m["ids"])}
    ids = [p.stem for p in sorted(SHOTS.glob("*.jpg")) if p.stem in at and p.stem in rows]
    print(len(ids), "rendered rows with margins")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    emb = []
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            ims = [Image.open(SHOTS / f"{x}.jpg").convert("RGB") for x in ids[i:i + 64]]
            e = model.get_image_features(**proc(images=ims, return_tensors="pt").to(dev))
            emb.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    E = np.concatenate(emb)
    base = np.array([[m["url"][at[x]], m["dom"][at[x]], *rows[x]["features"]] for x in ids])
    y = np.array([rows[x]["label"] for x in ids])
    split = np.array([rows[x]["split"] for x in ids])
    report = {"rows": int(len(ids)), "phishing": int(y.sum()), "by_split": {s: int((split == s).sum()) for s in ("dev", "test")}, "folds": []}
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(base, y)):
        pca = PCA(32, random_state=0).fit(E[tr])
        Xs = {"base": base, "shot": np.hstack([base, pca.transform(E)])}
        fold = {}
        for name, X in Xs.items():
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            lr = LogisticRegression(max_iter=3000).fit((X[tr] - mu) / sd, y[tr])
            fold[name] = recall_at_fpr(y[te], lr.decision_function((X[te] - mu) / sd))
        report["folds"].append(fold)
        print(k, fold)
    for name in ("base", "shot"):
        report[f"{name}_recall_at_1pct_fpr"] = round(float(np.mean([f[name] for f in report["folds"]])), 4)
    report["gain_points"] = round(100 * (report["shot_recall_at_1pct_fpr"] - report["base_recall_at_1pct_fpr"]), 2)
    report["decision"] = "add the screenshot part" if report["gain_points"] >= 2 else "leave the screenshot part out (< 2 points)"
    (ROOT / "models/page_guard/shots_ablation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "folds"}, indent=1))


if __name__ == "__main__":
    {"prep": prep, "eval": evaluate}[sys.argv[1]]()
