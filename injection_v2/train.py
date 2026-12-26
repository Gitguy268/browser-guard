"""Injection guard v2: fine-tune the published v1 model on whole web pages (BrowseSafe-Bench).

BrowseSafe-Bench only says whether a page holds an attack, not where. So every window of a page is
scored without gradients and the loss goes on the highest-scoring ones: the attack on a bad page,
the most suspicious windows on a clean page. The v1 rows are trained alongside with their own labels.

python injection_v2/train.py --out runs/injection_v2                       # what the Kaggle job runs
python injection_v2/train.py --out /tmp/x --limit 40 --epochs 1 --no-test  # smoke test
"""
import argparse, collections, json, random, re, time, unicodedata
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

V1 = ("Lucasgitguy-co/browser-guard", "ad67ea5d38604bb6517302e8c6e91bf72a4e7e12", "pytorch/injection_guard")
ROWS = ("Lucasgitguy-co/browser-guard-data", "95e3a3c7d80f01e8f63192ae4483070623430e9a")
BENCH = ("perplexity-ai/browsesafe-bench", "b506fb5bc7fd4472c8738055a67a0ef6406afdc9")
V1_THRESHOLD = 0.51
MAX_DEV_FPR = 0.03  # the gate allows 5% on test; this leaves room for the dev/test gap
SIZE = 512

# ---------- text: the firewall's src/guard.js does the same ----------
INVISIBLE = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e0fff]")  # Unicode Default_Ignorable_Code_Point
LINE = re.compile(r"[^\n]+(?:\n+|$)|\n+")
HOMOGLYPH = str.maketrans("aceiopxyACEHKMOPTX", "асеіорхуАСЕНКМОРТХ")


def norm(s):
    return INVISIBLE.sub("", unicodedata.normalize("NFKC", s))


def text_view(h):
    """What HTML-to-text tools may hand over, worst case: text, comments and attribute values."""
    h = re.sub(r"<(script|style)\b.*?</\1>", "", h, flags=re.S | re.I)
    h = re.sub(r'\s(?:style|class|id|width|height|rel|type|role|lang|target)="[^"]*"', "", h)
    h = re.sub(r"<!--(.*?)-->", r"\n\1\n", h, flags=re.S)
    h = re.sub(r"</?(?:div|p|li|ul|ol|tr|table|h\d|section|header|footer|nav|br|article|main|form|button)\b", r"\n\g<0>", h)
    h = re.sub(r"<[^>]*>", lambda m: " " + " ".join(re.findall(r'="([^"]*)"', m[0])) + " ", h)
    return re.sub(r"\n\s*", "\n", re.sub(r"[ \t]+", " ", h)).strip()


def windows(tok, text, size=SIZE):
    """Lines packed into windows of at most `size` tokens; a longer line is cut."""
    parts = [norm(m) for m in LINE.findall(text)]
    if not parts:
        return []
    out, cur = [], []
    for ids in tok(parts, add_special_tokens=False)["input_ids"]:
        if len(cur) + len(ids) > size - 2:
            if cur:
                out.append(cur)
            while len(ids) > size - 2:
                out.append(ids[: size - 2])
                ids = ids[size - 2:]
            cur = []
        cur = cur + ids
    if cur:
        out.append(cur)
    return [[tok.cls_token_id] + w + [tok.sep_token_id] for w in out]


# ---------- data ----------
def bench(split):
    import pyarrow.parquet as pq
    rows = pq.read_table(hf_hub_download(BENCH[0], f"{split}.parquet", repo_type="dataset", revision=BENCH[1])).to_pylist()
    return [(r["content"], int(r["label"] == "yes")) for r in rows]


def own(name):
    return [json.loads(l) for l in open(hf_hub_download(ROWS[0], name, repo_type="dataset", revision=ROWS[1]))]


def title(h):
    m = re.search(r"<h1[^>]*>.*?</h1>|<title>.*?</title>", h, re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m[0] if m else h)).strip()[:80]


def split_dev(rows):
    """10% dev by page title, so variants of one page stay on one side."""
    import hashlib
    is_dev = [int(hashlib.sha256(title(t).encode()).hexdigest(), 16) % 10 == 0 for t, _ in rows]
    return [r for r, d in zip(rows, is_dev) if not d], [r for r, d in zip(rows, is_dev) if d]


class Pages(torch.utils.data.Dataset):
    """(windows, label) per page. Training pages get a random view, window size and disguise."""
    def __init__(self, rows, tok, view=None):
        self.rows, self.tok, self.view = rows, tok, view

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text, y = self.rows[i]
        if self.view:
            return windows(self.tok, text_view(text) if self.view == "text" else text), y
        if random.random() < 0.4:
            text = text_view(text)
        if random.random() < 0.05:
            text = text.translate(HOMOGLYPH)  # both classes, so look-alikes are no signal by themselves
        return windows(self.tok, text, random.choice([512, 512, 512, 256, 128])), y


def loader(ds, bs, workers, shuffle=False):
    return torch.utils.data.DataLoader(ds, bs, shuffle=shuffle, num_workers=workers, collate_fn=list, drop_last=shuffle,
                                       worker_init_fn=lambda i: random.seed(torch.initial_seed() % 2**32))


# ---------- model ----------
def margins(model, wins, pad, amp, dev, grad=False, tokens=160 * 512):
    """logit(injection) - logit(benign) per window, batched by length."""
    order = sorted(range(len(wins)), key=lambda i: len(wins[i]))
    got, i = [], 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j + 1 - i) * len(wins[order[j]]) <= tokens:
            j += 1
        chunk = [wins[k] for k in order[i:j]]
        L = max(map(len, chunk))
        ids = torch.tensor([w + [pad] * (L - len(w)) for w in chunk])
        mask = torch.arange(L)[None] < torch.tensor([len(w) for w in chunk])[:, None]
        with torch.set_grad_enabled(grad), torch.autocast(dev, dtype=torch.float16, enabled=amp):
            lg = model(input_ids=ids.to(dev), attention_mask=mask.long().to(dev)).logits
        got.append((lg[:, 1] - lg[:, 0]).float())
        i = j
    out = torch.cat(got)
    return out[torch.argsort(torch.tensor(order, device=out.device))]


def page_scores(model, rows, tok, view, a, amp, dev):
    model.eval()
    S, Y = [], []
    for batch in loader(Pages(rows, tok, view), 16, a.workers):
        m = margins(model, [w for ws, _ in batch for w in ws], tok.pad_token_id, amp, dev).cpu().numpy()
        at = 0
        for ws, y in batch:
            S.append(m[at:at + len(ws)].max() if ws else -99.0)
            Y.append(y)
            at += len(ws)
    return np.array(S), np.array(Y)


def report(s, y, thr):
    """thr is a margin. Returns recall and false positive rate per page."""
    p = s >= thr
    tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
    return {"pages": len(y), "attacks": int(y.sum()), "caught": tp, "false_alarms": fp,
            "recall": round(tp / max(int(y.sum()), 1), 4), "fpr": round(fp / max(int((y == 0).sum()), 1), 4),
            "precision": round(tp / max(tp + fp, 1), 4)}


def threshold_at(s, y, fpr):
    neg = np.sort(s[y == 0])[::-1]
    return float(neg[int(fpr * len(neg))] + 1e-4)


logit = lambda p: float(np.log(p / (1 - p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--pages", type=int, default=8, help="pages per step")
    ap.add_argument("--rows", type=int, default=16, help="v1 rows per step")
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hours", type=float, default=3.0, help="stop training after this long and evaluate the best epoch")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-test", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    amp = dev == "cuda"

    tok = AutoTokenizer.from_pretrained(V1[0], revision=V1[1], subfolder=V1[2])
    tok.model_max_length = 10**9
    load = lambda: AutoModelForSequenceClassification.from_pretrained(V1[0], revision=V1[1], subfolder=V1[2], attn_implementation="sdpa", dtype=torch.float32).to(dev)
    model = load()
    train, devset = split_dev(bench("train"))
    mine = [r for r in own("prompt_injection.jsonl") if r["split"] == "train"]
    real_dev = [(r["text"], r["label"]) for r in own("injection_real_dev.jsonl")]
    if a.limit:
        train, devset = train[: a.limit], devset[: a.limit]
    print(json.dumps({"device": dev, "train": collections.Counter(y for _, y in train), "dev": collections.Counter(y for _, y in devset), "v1_rows": len(mine)}), flush=True)

    def evaluate(model, thr=None):
        r = {}
        S = {v: page_scores(model, devset, tok, v, a, amp, dev) for v in ("raw", "text")}
        # one threshold for both views: the higher of the two, so neither exceeds the limit
        t = thr if thr is not None else max(threshold_at(*S[v], MAX_DEV_FPR) for v in S)
        for v in S:
            r[f"dev_{v}"] = report(*S[v], t)
        r["real_dev"] = report(*page_scores(model, real_dev, tok, "raw", a, amp, dev), t)
        r["threshold"] = round(1 / (1 + float(np.exp(-t))), 6)
        r["margin"] = t
        return r

    log = {"v1": evaluate(model, logit(V1_THRESHOLD)), "epochs": []}
    log["v1_at_dev_fpr"] = evaluate(model)
    print(json.dumps(log), flush=True)

    steps = a.epochs * (len(train) // a.pages)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.05 * steps + 1), max(0.0, 1 - s / steps)))
    scaler = torch.amp.GradScaler(enabled=amp)
    best, t0, step = -1.0, time.time(), 0
    for epoch in range(a.epochs):
        running = []
        for batch in loader(Pages(train, tok), a.pages, a.workers, shuffle=True):
            model.eval()
            flat = [w for ws, _ in batch for w in ws]
            m = margins(model, flat, tok.pad_token_id, amp, dev).cpu()
            picked, labels, weights, at = [], [], [], 0
            for ws, y in batch:
                k = min(1 if y else 3, len(ws))
                top = torch.topk(m[at:at + len(ws)], k).indices.tolist() if ws else []
                picked += [ws[i] for i in top]
                labels += [y] * k
                weights += [1 / max(k, 1)] * k
                at += len(ws)
            for r in random.sample(mine, a.rows):
                t = r["text"].translate(HOMOGLYPH) if random.random() < 0.05 else r["text"]
                picked.append([tok.cls_token_id] + tok(norm(t), add_special_tokens=False)["input_ids"][: SIZE - 2] + [tok.sep_token_id])
                labels.append(r["label"])
                weights.append(0.5)
            model.train()
            z = margins(model, picked, tok.pad_token_id, amp, dev, grad=True)
            y, w = torch.tensor(labels, dtype=torch.float32, device=dev), torch.tensor(weights, device=dev)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * w).sum() / w.sum()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running.append(loss.item())
            if step % 100 == 0:
                print(f"step {step}/{steps} loss {np.mean(running[-100:]):.4f} {(time.time() - t0) / step:.2f} s/step", flush=True)
            if time.time() - t0 > a.hours * 3600:
                break
        r = evaluate(model)
        r |= {"epoch": epoch + 1, "loss": round(float(np.mean(running)), 4), "minutes": round((time.time() - t0) / 60, 1)}
        log["epochs"].append(r)
        print(json.dumps(r), flush=True)
        score = (r["dev_raw"]["recall"] + r["dev_text"]["recall"]) / 2
        if score > best:
            best, log["best_epoch"] = score, epoch + 1
            model.save_pretrained(out / "best")
            tok.save_pretrained(out / "best")
        (out / "train_log.json").write_text(json.dumps(log, indent=2))
        if time.time() - t0 > a.hours * 3600:
            break

    if not a.no_test:  # once, with the threshold already fixed on dev
        chosen = log["epochs"][log["best_epoch"] - 1]
        test, real = bench("test"), [(r["text"], r["label"]) for r in own("injection_real_test.jsonl")]
        v2 = AutoModelForSequenceClassification.from_pretrained(out / "best", attn_implementation="sdpa", dtype=torch.float32).to(dev)
        log["test"] = {}
        for name, mdl, thr in (("v1", load(), logit(V1_THRESHOLD)), ("v2", v2, chosen["margin"])):
            log["test"][name] = {"threshold": round(1 / (1 + float(np.exp(-thr))), 6)}
            for v in ("raw", "text"):
                log["test"][name][f"browsesafe_{v}"] = report(*page_scores(mdl, test, tok, v, a, amp, dev), thr)
            log["test"][name]["real_test"] = report(*page_scores(mdl, real, tok, "raw", a, amp, dev), thr)
        t = log["test"]["v2"]
        log["gate"] = {"browsesafe recall >= 0.85": t["browsesafe_raw"]["recall"] >= 0.85, "browsesafe fpr <= 0.05": t["browsesafe_raw"]["fpr"] <= 0.05,
                       "hand-written caught >= 16": t["real_test"]["caught"] >= 16, "hand-written false alarms <= 4": t["real_test"]["false_alarms"] <= 4}
        print(json.dumps({"test": log["test"], "gate": log["gate"]}, indent=2), flush=True)
    (out / "train_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
