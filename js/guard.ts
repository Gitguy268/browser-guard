// Browser Guard: two small local classifiers on onnxruntime-node.
//   url_cleaner      every query parameter → functional (keep) or tracking_or_fingerprint (strip)
//   injection_guard  scraped page / MCP tool text → benign or prompt_injection
// Erasable TypeScript only, so Node 22.18+ runs this file as is (no build step).
// Model folders: <dir>/url_cleaner and <dir>/injection_guard, from
// https://huggingface.co/Lucasgitguy-co/browser-guard (onnx files, tokenizer.json, guard.json).
import { readFileSync } from "node:fs";
import { join } from "node:path";
import * as ort from "onnxruntime-node";
import { Tokenizer } from "@huggingface/tokenizers";

// Must match build_datasets.py and train.py exactly.
const URL_CHARS = 200;
const VALUE_CHARS = 60;
const URL_MAX_TOKENS = 128;

export interface GuardOptions {
  dir: string;
  int8?: boolean; // INT8 files: smaller, not faster on Apple Silicon, see the model card
  threads?: number;
  urlThreshold?: number; // default: guard.json strict threshold (≤0.5% false strips on validation)
  injectionThreshold?: number;
  window?: number; // tokens per injection window, ≤512
}

export interface ParamScore {
  key: string;
  value: string;
  score: number; // probability of tracking_or_fingerprint
}

export interface Passage {
  start: number;
  end: number;
  score: number; // probability of prompt_injection
}

export interface Model {
  session: ort.InferenceSession;
  tokenizer: Tokenizer;
  cls: number;
  sep: number;
  pad: number;
  threshold: number;
}

export async function loadModel(dir: string, name: string, opts: GuardOptions, fallback: number, stem = name): Promise<Model> {
  const read = (f: string) => JSON.parse(readFileSync(join(dir, name, f), "utf8"));
  const tokenizer = new Tokenizer(read("tokenizer.json"), read("tokenizer_config.json"));
  let threshold = fallback;
  try {
    threshold = read("guard.json").strict_threshold ?? fallback;
  } catch {}
  const file = join(dir, name, opts.int8 ? `${stem}_int8.onnx` : `${stem}.onnx`);
  const session = await ort.InferenceSession.create(file, {
    executionProviders: ["cpu"],
    intraOpNumThreads: opts.threads ?? 4,
    graphOptimizationLevel: "all",
  });
  const id = (t: string) => tokenizer.token_to_id(t) as number;
  return { session, tokenizer, cls: id("[CLS]"), sep: id("[SEP]"), pad: id("[PAD]"), threshold };
}

export const ids = (m: Model, text: string): number[] => Array.from(m.tokenizer.encode(text, { add_special_tokens: false }).ids as number[]);

// Probability of class 1 for each id list, in one padded batch.
async function run(m: Model, batch: number[][]): Promise<number[]> {
  return (await margins(m, batch)).map((z) => 1 / (1 + Math.exp(-z)));
}

// logit(class 1) - logit(class 0) for each id list, in one padded batch.
export async function margins(m: Model, batch: number[][]): Promise<number[]> {
  if (!batch.length) return [];
  const len = Math.max(...batch.map((b) => b.length));
  const input = new BigInt64Array(batch.length * len).fill(BigInt(m.pad));
  const mask = new BigInt64Array(batch.length * len);
  batch.forEach((b, i) =>
    b.forEach((t, j) => {
      input[i * len + j] = BigInt(t);
      mask[i * len + j] = 1n;
    }),
  );
  const dims = [batch.length, len];
  const out = await m.session.run({
    input_ids: new ort.Tensor("int64", input, dims),
    attention_mask: new ort.Tensor("int64", mask, dims),
  });
  const logits = out.logits.data as Float32Array;
  return batch.map((_, i) => logits[i * 2 + 1] - logits[i * 2]);
}

// [CLS] "[URL] <url>" " [PARAM] k=v" [SEP]; only the URL part is cut, so the pair always survives.
function urlInput(m: Model, url: string, key: string, value: string): number[] {
  const param = ids(m, ` [PARAM] ${key}=${value.slice(0, VALUE_CHARS)}`).slice(0, URL_MAX_TOKENS / 2);
  const head = ids(m, `[URL] ${url.slice(0, URL_CHARS)}`).slice(0, URL_MAX_TOKENS - 2 - param.length);
  return [m.cls, ...head, ...param, m.sep];
}

type Span = { start: number; end: number };
type Window = Span & { ids: number[]; parts: Span[] };

// Lines/paragraphs packed into windows of at most `size` tokens, with their character ranges.
// shortcut: a passage split across two windows is scored in halves; add overlap if that shows up.
function windows(m: Model, text: string, size: number): Window[] {
  const parts: Span[] = [];
  const re = /[^\n]+(\n+|$)|\n+/g;
  for (let x; (x = re.exec(text)) && x[0].length; ) parts.push({ start: x.index, end: x.index + x[0].length });
  const out: Window[] = [];
  let cur: Window | null = null;
  for (const p of parts) {
    let t = ids(m, text.slice(p.start, p.end));
    if (cur && cur.ids.length + t.length <= size - 2) {
      cur.ids.push(...t);
      cur.parts.push(p);
      cur.end = p.end;
      continue;
    }
    if (cur) out.push(cur);
    // one very long line: cut by characters until each piece fits
    let start = p.start;
    while (t.length > size - 2) {
      const end = start + Math.max(1, Math.floor(((p.end - start) * (size - 2)) / t.length));
      out.push({ start, end, ids: ids(m, text.slice(start, end)).slice(0, size - 2), parts: [{ start, end }] });
      start = end;
      t = ids(m, text.slice(start, p.end));
    }
    cur = { start, end: p.end, ids: t, parts: [{ start, end: p.end }] };
  }
  if (cur) out.push(cur);
  return out.map((w) => ({ ...w, ids: [m.cls, ...w.ids, m.sep] }));
}

export async function createGuard(opts: GuardOptions) {
  const [url, inj] = await Promise.all([
    loadModel(opts.dir, "url_cleaner", opts, 0.9),
    loadModel(opts.dir, "injection_guard", opts, 0.5),
  ]);
  const urlThreshold = opts.urlThreshold ?? url.threshold;
  const injThreshold = opts.injectionThreshold ?? inj.threshold;
  const size = Math.min(opts.window ?? 512, 512);

  // Raw "k=v" pairs, as Archium's cleanUrl reads them (URLSearchParams would re-encode).
  const pairsOf = (u: URL) => (u.search ? u.search.slice(1).split("&").filter(Boolean) : []);

  async function paramScores(href: string): Promise<ParamScore[]> {
    let u: URL;
    try {
      u = new URL(href);
    } catch {
      return [];
    }
    const pairs = pairsOf(u).map((p) => {
      const i = p.indexOf("=");
      return i < 0 ? { key: p, value: "" } : { key: p.slice(0, i), value: p.slice(i + 1) };
    });
    const scores = await run(url, pairs.map((p) => urlInput(url, href, p.key, p.value)));
    return pairs.map((p, i) => ({ ...p, score: scores[i] }));
  }

  // The URL without the parameters the model is sure are tracking, or null when nothing changes.
  async function cleanUrl(href: string): Promise<{ url: string; removed: ParamScore[] } | null> {
    const scores = await paramScores(href);
    if (!scores.some((s) => s.score >= urlThreshold)) return null;
    const u = new URL(href);
    const kept = pairsOf(u).filter((_, i) => scores[i].score < urlThreshold); // same order as paramScores
    u.search = kept.length ? `?${kept.join("&")}` : "";
    return { url: u.href, removed: scores.filter((s) => s.score >= urlThreshold) };
  }

  async function scanText(text: string): Promise<{ score: number; flagged: boolean; passages: Passage[]; windows: Window[] }> {
    const w = windows(inj, text, size);
    const scores = await run(inj, w.map((x) => x.ids));
    const passages = w.map((x, i) => ({ start: x.start, end: x.end, score: scores[i] }));
    const score = Math.max(0, ...scores);
    return { score, flagged: score >= injThreshold, passages, windows: w };
  }

  // The text with flagged passages replaced by a short notice. In a flagged window each line or
  // paragraph is scored again on its own, so only the injected part goes; if none stands out
  // alone, the whole window goes.
  async function sanitize(text: string, notice = "[removed by the browser guard: possible prompt injection]") {
    const scan = await scanText(text);
    const cut: Passage[] = [];
    for (const [i, p] of scan.passages.entries()) {
      if (p.score < injThreshold) continue;
      const parts = scan.windows[i].parts;
      const alone = parts.length > 1 ? await run(inj, parts.map((q) => [inj.cls, ...ids(inj, text.slice(q.start, q.end)).slice(0, size - 2), inj.sep])) : [];
      const hits = parts.map((q, j) => ({ ...q, score: alone[j] ?? 0 })).filter((q) => q.score >= injThreshold);
      cut.push(...(hits.length ? hits : [p]));
    }
    let out = "";
    let at = 0;
    for (const c of cut) {
      out += `${text.slice(at, c.start)}${notice}\n`;
      at = c.end;
    }
    return { text: out + text.slice(at), flagged: scan.flagged, score: scan.score, removed: cut.length };
  }

  // Raw access for tests and tools: token ids exactly as the models were trained, and batch scores.
  const encode = {
    url: (href: string, key: string, value: string) => urlInput(url, href, key, value),
    text: (text: string) => [inj.cls, ...ids(inj, text).slice(0, size - 2), inj.sep],
  };
  const score = (task: "url" | "injection", batch: number[][]) => run(task === "url" ? url : inj, batch);

  return { paramScores, cleanUrl, scanText, sanitize, encode, score, urlThreshold, injectionThreshold: injThreshold };
}

export type Guard = Awaited<ReturnType<typeof createGuard>>;
