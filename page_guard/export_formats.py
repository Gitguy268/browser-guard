"""Export one Page Guard checkpoint to every format, on this machine only (nothing is uploaded), and check each one.

  python page_guard/export_formats.py --model runs/page_dom/best --name page_dom --seq 512 [--out models/page_guard]
  python page_guard/export_formats.py --model runs/page_url/best --name page_url --seq 128

Writes into --out:
  <name>.onnx, <name>_int8.onnx      export.py (FP32 checked against PyTorch inside it), what page_guard.ts loads
  openvino/<name>.xml + .bin         OpenVINO IR (FP16 weights), from the FP32 ONNX
  gguf/<name>-f16.gguf               llama.cpp (convert_hf_to_gguf.py; run with llama-embedding --pooling rank)
  mlx/<name>/                        MLX (mlx-embeddings)
  formats_report_<name>.json         per format: largest difference in P(phishing) from PyTorch on --rows dev pages
GGUF needs a llama.cpp checkout: LLAMA_CPP=<dir> (default ~/.unsloth/llama.cpp) and llama-embedding on PATH.
"""
import argparse, gzip, json, os, shutil, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LLAMA_CPP = Path(os.environ.get("LLAMA_CPP", Path.home() / ".unsloth/llama.cpp"))


def sample_texts(name, n):
    """n dev rows (half phishing), as the plain string each format tokenizes itself."""
    rows = {0: [], 1: []}
    for r in map(json.loads, gzip.open(ROOT / "data/page_rows.jsonl.gz", "rt")):
        if r["split"] == "dev" and len(rows[r["label"]]) < n // 2:
            rows[r["label"]].append("[URL] " + r["url"][:400] if name == "page_url" else r["head"] + " [TEXT] " + r["text"][:1500])
        if all(len(v) >= n // 2 for v in rows.values()):
            break
    return rows[0] + rows[1]


def softmax1(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = np.exp(z - z.max(-1, keepdims=True))
    return (z / z.sum(-1, keepdims=True))[..., 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True, choices=["page_dom", "page_url"])
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "models/page_guard"))
    ap.add_argument("--rows", type=int, default=20)
    a = ap.parse_args()
    out, name = Path(a.out), a.name
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    # ONNX FP32 + INT8 (and a CPU timing) through the existing exporter
    subprocess.run([py, str(ROOT / "export.py"), "--model", a.model, "--out", str(out), "--name", name, "--seq", str(a.seq), "--batch", "1"], check=True)
    shutil.move(out / "export_report.json", out / f"export_report_{name}.json")

    import openvino as ov
    # no FP16 ONNX: onnxconverter-common leaves this graph's Cast nodes mistyped (ORT refuses to load it); OpenVINO below is FP16
    (out / "openvino").mkdir(exist_ok=True)
    ov.save_model(ov.convert_model(out / f"{name}.onnx"), out / "openvino" / f"{name}.xml", compress_to_fp16=True)
    (out / "gguf").mkdir(exist_ok=True)
    gguf = out / "gguf" / f"{name}-f16.gguf"
    subprocess.run([py, str(LLAMA_CPP / "convert_hf_to_gguf.py"), a.model, "--outfile", str(gguf), "--outtype", "f16"], check=True)
    mlx_dir = out / "mlx" / name
    shutil.rmtree(mlx_dir, ignore_errors=True)
    subprocess.run([py, "-m", "mlx_embeddings.convert", "--hf-path", a.model, "--mlx-path", str(mlx_dir)], check=True)  # FP16; FP32 gave the same 0.145 gap: it is mlx-embeddings ModernBERT, not precision
    (mlx_dir / "trainer_state.json").unlink(missing_ok=True)

    # Parity: P(phishing) from each format against PyTorch, on the same text
    import torch, onnxruntime as ort
    import mlx.core as mx
    from mlx_embeddings.utils import load as mlx_load
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    texts = sample_texts(name, a.rows)
    tok = AutoTokenizer.from_pretrained(a.model)
    ref_model = AutoModelForSequenceClassification.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    enc = [tok(t, truncation=True, max_length=a.seq, return_tensors="np") for t in texts]
    with torch.no_grad():
        ref = np.array([softmax1(ref_model(input_ids=torch.tensor(e["input_ids"]), attention_mask=torch.tensor(e["attention_mask"])).logits.numpy())[0] for e in enc])
    got = {}
    for f in (f"{name}.onnx", f"{name}_int8.onnx"):
        s = ort.InferenceSession(str(out / f), providers=["CPUExecutionProvider"])
        got[f] = [softmax1(s.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0])[0] for e in enc]
    ovm = ov.Core().compile_model(out / "openvino" / f"{name}.xml", "CPU")
    got[f"openvino/{name}.xml"] = [softmax1(ovm({"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0])[0] for e in enc]
    mm, _ = mlx_load(str(mlx_dir))
    got[f"mlx/{name}"] = [float(np.array(mm(mx.array(e["input_ids"]), mx.array(e["attention_mask"])).pooler_output)[0, 1]) for e in enc]
    g = []
    for t in texts:
        r = subprocess.run(["llama-embedding", "-m", str(gguf), "-p", t, "--pooling", "rank", "--embd-normalize", "-1", "-c", str(a.seq)],
                           capture_output=True, text=True)
        scores = [float(l.split(":")[1].split()[0]) for l in r.stdout.splitlines() + r.stderr.splitlines() if l.startswith("rerank score")]
        g.append(softmax1(scores) if len(scores) == 2 else np.nan)
    got[f"gguf/{name}-f16.gguf"] = g
    report = {"checkpoint": a.model, "rows": len(texts), "formats": {}}
    for k, v in got.items():
        v = np.array(v, dtype=np.float64)
        report["formats"][k] = {"max_abs_diff_p_phishing": round(float(np.nanmax(np.abs(v - ref))), 5),
                                "same_side_of_0.5": int(((v >= 0.5) == (ref >= 0.5)).sum()), "failed": int(np.isnan(v).sum())}
    (out / f"formats_report_{name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
