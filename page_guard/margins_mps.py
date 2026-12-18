"""Fill models/page_guard/margins.npz (the FP32 cache evaluate.py reads) on the Mac GPU: same tokens, same padding,
about 5x faster than ONNX on the CPU. The last step scores --check random rows with the exported ONNX files too and
refuses to write the cache if any P(phishing) differs by more than 0.001.

  python page_guard/margins_mps.py [--check 400]
"""
import argparse, gzip, json, sys
from pathlib import Path

import numpy as np, onnxruntime as ort, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "page_guard")]
from evaluate import CLIP, margins  # noqa: E402
from train import dom_ids, page_url_ids  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--check", type=int, default=400)
a = ap.parse_args()
d = ROOT / "models/page_guard"


class Sess:  # the one method margins() needs from an ONNX session
    def __init__(self, path):
        self.m = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).eval().to("mps")

    @torch.inference_mode()
    def run(self, _, x):
        n = x["input_ids"].shape[1]
        pad = -n % 64  # few distinct shapes, so MPS does not cache a graph per length
        f = lambda v, c: torch.from_numpy(np.pad(v, ((0, 0), (0, pad)), constant_values=c)).to("mps")
        return [self.m(input_ids=f(x["input_ids"], tok.pad_token_id), attention_mask=f(x["attention_mask"], 0)).logits.float().cpu().numpy()]


tok = AutoTokenizer.from_pretrained(d)
ids, enc = [], {"url": [], "dom": []}
for r in map(json.loads, gzip.open(ROOT / "data/page_rows.jsonl.gz", "rt")):
    if r["split"] in ("dev", "test"):
        ids.append(r["id"])
        enc["url"].append(np.array(page_url_ids(tok, r["url"], 128), np.int32))
        enc["dom"].append(np.array(dom_ids(tok, r["head"], r["text"], 512), np.int32))
print(len(ids), "rows", flush=True)
pick = np.random.default_rng(0).choice(len(ids), min(a.check, len(ids)), replace=False)
out = {}
for k, bs in (("url", 128), ("dom", 32)):
    s = Sess(ROOT / f"runs/page_{k}/best")
    out[k] = margins(s, tok.pad_token_id, enc[k], bs=bs)
    del s; torch.mps.empty_cache()
    o = margins(ort.InferenceSession(str(d / f"page_{k}.onnx"), providers=["CPUExecutionProvider"]), tok.pad_token_id, [enc[k][i] for i in pick])
    p = lambda m: 1 / (1 + np.exp(-m))
    diff = float(np.abs(p(o) - p(out[k][pick])).max())
    print(k, "largest P(phishing) difference from ONNX FP32 on", len(pick), "rows:", diff, flush=True)
    assert diff < 1e-3
np.savez(d / "margins.npz", ids=np.array(ids, dtype=object), **out)
