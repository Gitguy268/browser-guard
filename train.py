"""Fine-tune a ModernBERT-family encoder on one task, on the M4's GPU (mps).

python train.py --task url --model jhu-clsp/ettin-encoder-32m --max-length 128
python train.py --task injection --model jhu-clsp/ettin-encoder-17m --max-length 512 --resume
"""
import argparse, json, resource, time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainerCallback, TrainingArguments)

ROOT = Path(__file__).parent
FILES = {"url": "data/url_params.jsonl", "injection": "data/prompt_injection.jsonl",
         "page_url": "data/page_url.jsonl", "page_dom": "data/page_dom.jsonl"}
LABELS = {"url": ["functional", "tracking_or_fingerprint"], "injection": ["benign", "prompt_injection"],
          "page_url": ["safe", "phishing"], "page_dom": ["safe", "phishing"]}
URL_CHARS = 400  # page_url: page_guard.ts cuts the URL the same way


def url_ids(tok, text, max_len):
    """[CLS] url-part [PARAM] k=v [SEP]: only the URL part is cut, so the target pair always survives.
    guard.ts does exactly this."""
    url_part, param = text.split(" [PARAM] ", 1)
    b = tok(" [PARAM] " + param, add_special_tokens=False)["input_ids"][: max_len // 2]
    a = tok(url_part, add_special_tokens=False)["input_ids"][: max_len - 2 - len(b)]
    return [tok.cls_token_id] + a + b + [tok.sep_token_id]


def page_url_ids(tok, url, max_len):
    """[CLS] "[URL] <url>" [SEP], cut at the end so the host always survives. page_guard.ts encode.url."""
    return [tok.cls_token_id] + tok("[URL] " + url[:URL_CHARS], add_special_tokens=False)["input_ids"][: max_len - 2] + [tok.sep_token_id]


def dom_ids(tok, head, text, max_len):
    """[CLS] head text [SEP]: head (title, forms, actions, links) gets at most half, only the text is cut.
    page_guard.ts encode.dom."""
    h = tok(head, add_special_tokens=False)["input_ids"][: max_len // 2]
    t = tok(text, add_special_tokens=False)["input_ids"][: max_len - 2 - len(h)]
    return [tok.cls_token_id] + h + t + [tok.sep_token_id]


def metrics(pred):
    p = pred.predictions.argmax(-1)
    y = pred.label_ids
    tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    z = pred.predictions[:, 1] - pred.predictions[:, 0]
    thr = np.quantile(z[y == 0], 0.99) if (y == 0).any() else 0.0  # the score only 1% of safe val rows exceed
    return {"accuracy": float((p == y).mean()), "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "false_positive_rate": fp / max(int((y == 0).sum()), 1), "recall_at_1fpr": float((z[y == 1] > thr).mean())}


class Memory(TrainerCallback):
    """Log peak process RSS and MPS driver memory, so the <5 GB budget is checked, not assumed."""
    peak = {"rss_gb": 0.0, "mps_gb": 0.0}

    def on_log(self, args, state, control, logs=None, **kw):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
        mps = torch.mps.driver_allocated_memory() / 2**30 if torch.backends.mps.is_available() else 0
        self.peak = {"rss_gb": max(self.peak["rss_gb"], rss), "mps_gb": max(self.peak["mps_gb"], mps)}
        if logs is not None:
            logs.update({k: round(v, 2) for k, v in self.peak.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=FILES, required=True)
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--save-steps", type=int, default=250)
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in --out")
    ap.add_argument("--data", default=None, help="jsonl to train on instead of the task's default file")
    ap.add_argument("--num-proc", type=int, default=None, help="tokenizer processes for the page tasks")
    ap.add_argument("--workers", type=int, default=0, help="dataloader workers")
    a = ap.parse_args()
    out = Path(a.out or ROOT / "runs" / a.task)
    labels = LABELS[a.task]

    tok = AutoTokenizer.from_pretrained(a.model)
    ds = load_dataset("json", data_files=a.data or str(ROOT / FILES[a.task]), split="train")
    if a.task == "url":
        ds = ds.map(lambda r: {"input_ids": url_ids(tok, r["text"], a.max_length)}).map(lambda r: {"attention_mask": [1] * len(r["input_ids"])})
    elif a.task == "page_url":
        ds = ds.map(lambda r: {"input_ids": page_url_ids(tok, r["text"], a.max_length)}, num_proc=a.num_proc)
        ds = ds.map(lambda r: {"attention_mask": [1] * len(r["input_ids"])}, num_proc=a.num_proc)
    elif a.task == "page_dom":
        ds = ds.map(lambda r: {"input_ids": dom_ids(tok, r["head"], r["text"], a.max_length)}, num_proc=a.num_proc)
        ds = ds.map(lambda r: {"attention_mask": [1] * len(r["input_ids"])}, num_proc=a.num_proc)
    else:
        ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=a.max_length), batched=True)
    long = sum(len(x) >= a.max_length for x in ds["input_ids"])
    print(f"rows {len(ds)}, truncated at {a.max_length}: {long}")
    keep = ["input_ids", "attention_mask", "label"]
    train = ds.filter(lambda r: r["split"] == "train").select_columns(keep).shuffle(seed=0)
    val = ds.filter(lambda r: r["split"] == "val").select_columns(keep)

    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2, id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)},
        attn_implementation="sdpa")

    args = TrainingArguments(
        output_dir=str(out), num_train_epochs=a.epochs, learning_rate=a.lr, warmup_steps=0.06, weight_decay=0.01,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch * 2, gradient_accumulation_steps=a.grad_accum,
        bf16=a.precision == "bf16", fp16=a.precision == "fp16", use_cpu=a.device == "cpu",
        eval_strategy="steps", eval_steps=a.save_steps, save_strategy="steps", save_steps=a.save_steps, save_total_limit=3,
        load_best_model_at_end=True, metric_for_best_model="recall_at_1fpr" if a.task.startswith("page_") else "f1", logging_steps=50, report_to="none",
        dataloader_num_workers=a.workers, seed=0)
    if a.device != "mps":
        Memory.on_log = TrainerCallback.on_log  # the MPS memory probe means nothing elsewhere
    mem = Memory()
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, processing_class=tok,
                      data_collator=DataCollatorWithPadding(tok, pad_to_multiple_of=64), compute_metrics=metrics, callbacks=[mem])
    has_ckpt = a.resume and any(out.glob("checkpoint-*"))
    t = time.time()
    trainer.train(resume_from_checkpoint=True if has_ckpt else None)
    best = out / "best"
    trainer.save_model(str(best))
    tok.save_pretrained(best)
    final = trainer.evaluate()
    report = {"task": a.task, "base_model": a.model, "max_length": a.max_length, "precision": a.precision, "device": a.device,
              "epochs": a.epochs, "effective_batch": a.batch * a.grad_accum, "train_rows": len(train), "val_rows": len(val),
              "minutes": round((time.time() - t) / 60, 1), "best_checkpoint": trainer.state.best_model_checkpoint,
              "val": final, "peak_memory_gb": mem.peak}
    (best / "train_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
