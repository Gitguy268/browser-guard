"""Page scores of an exported ONNX folder, for comparing with the firewall's src/guard.js.

python injection_v2/parity.py models/injection_guard_v2 pages.jsonl > scores.json   # rows: {"raw": page text}
"""
import json, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from train import windows

folder, pages = Path(sys.argv[1]), sys.argv[2]
tok = AutoTokenizer.from_pretrained(folder)
sess = ort.InferenceSession(str(folder / "injection_guard.onnx"), providers=["CPUExecutionProvider"])
out = []
for line in open(pages):
    best = []
    for w in windows(tok, json.loads(line)["raw"]):
        lg = sess.run(None, {"input_ids": np.array([w]), "attention_mask": np.ones((1, len(w)), dtype=np.int64)})[0][0]
        best.append(float(1 / (1 + np.exp(lg[0] - lg[1]))))
    out.append(max(best, default=0.0))
print(json.dumps(out))
