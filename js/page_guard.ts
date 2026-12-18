// Page Guard: does this loaded page look like phishing? Three parts fused at the end:
//   page_url  Ettin-32m over the URL
//   page_dom  Ettin-17m over title + form fields + form action domains + link domain mix + visible text
//   features  hand-made: password field on a site with no history, form posting to another domain,
//             a brand named on a domain that isn't the brand's, link mix, text size, IP host
// Input is what extract.js returns in the page; nothing leaves the machine.
// summarize() mirrors summarize() in page_guard/extract.py; keep them in step (parity.mjs).
import { readFileSync } from "node:fs";
import { isIP } from "node:net";
import { join } from "node:path";
import { getDomain } from "tldts";
import { type GuardOptions, ids, loadModel, margins } from "./guard.ts";

export interface RawPage {
  url: string;
  title: string;
  text: string;
  text_len: number;
  fields: [string, string][];
  actions: string[];
  hosts: Record<string, number>;
  null_links: number;
}

export const FEATURES = ["pw_no_history", "offsite_post", "brand_mismatch", "ext_link_ratio", "null_link_ratio",
  "log_links", "log_text", "ip_host", "log_fields"] as const;
const URL_CHARS = 400;
const URL_MAX_TOKENS = 128;
const DOM_MAX_TOKENS = 512;

const here = new URL(".", import.meta.url).pathname;
// The in-page script and the brand list ship next to this file; extract.py reads the same brand list.
export const EXTRACT_JS = readFileSync(join(here, "page_guard_extract.js"), "utf8");
const BRANDS: [string, Set<string>, RegExp][] = Object.entries(JSON.parse(readFileSync(join(here, "page_guard_brands.json"), "utf8")) as Record<string, string[]>)
  .filter(([k]) => !k.startsWith("_"))
  .map(([k, v]) => [k, new Set(v), new RegExp(`(?<![0-9a-z])${k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![0-9a-z])`)]);

const cp = (s: string, n: number) => Array.from(s).slice(0, n).join(""); // Python s[:n]
const hostOf = (u: string) => {
  try {
    return new URL(u).hostname;
  } catch {
    return "";
  }
};
export const domainOf = (host: string) => (!host ? "" : isIP(host.replace(/^\[|\]$/g, "")) ? host : (getDomain(host) ?? host));

function actionDomain(action: string, url: string, pageDom: string): string {
  const low = action.toLowerCase();
  if (!action || action.startsWith("#")) return "same";
  if (low.startsWith("javascript:")) return "js";
  if (low.startsWith("mailto:")) return "mailto";
  let d = "";
  try {
    d = domainOf(new URL(action, url).hostname);
  } catch {}
  return !d || d === pageDom ? "same" : d;
}

export function brandMismatch(title: string, text: string, pageDom: string): number {
  const hay = `${title} ${cp(text, 300)}`.toLowerCase();
  const label = pageDom.split(".")[0];
  return BRANDS.some(([k, own, re]) => re.test(hay) && !own.has(pageDom) && label !== k.replaceAll(" ", "")) ? 1 : 0;
}

// history: the user has been on this site before. Training always had false, so it only lowers risk.
export function summarize(r: RawPage, history = false) {
  const pageDom = domainOf(hostOf(r.url));
  const ext = new Map<string, number>();
  let same = 0;
  for (const [h, n] of Object.entries(r.hosts)) {
    const d = domainOf(h);
    if (d === pageDom) same += n;
    else ext.set(d, (ext.get(d) ?? 0) + n);
  }
  const nExt = [...ext.values()].reduce((a, b) => a + b, 0);
  const nNull = r.null_links;
  const total = same + nExt + nNull;
  const top = [...ext].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)).slice(0, 3).map(([d]) => d);
  const actions = [...new Set(r.actions.map((a) => actionDomain(a, r.url, pageDom)))];
  const fields = r.fields.map(([t, l]) => (l ? `${t}:${l}` : t));
  const hasPw = r.fields.some(([t]) => t === "password");
  const head = `[TITLE] ${cp(r.title, 120)} [FORMS] ${fields.slice(0, 12).join(" ") || "none"} [ACTIONS] ${actions.slice(0, 5).join(" ") || "none"}` +
    ` [LINKS] same ${same} ext ${nExt} null ${nNull}${top.map((d) => ` ${d}`).join("")}`;
  const f: Record<(typeof FEATURES)[number], number> = {
    pw_no_history: hasPw && !history ? 1 : 0,
    offsite_post: actions.some((a) => a !== "same" && a !== "js") ? 1 : 0,
    brand_mismatch: brandMismatch(r.title, r.text, pageDom),
    ext_link_ratio: total ? nExt / total : 0,
    null_link_ratio: total ? nNull / total : 0,
    log_links: Math.log1p(total) / 6,
    log_text: Math.log1p(r.text_len) / 9,
    ip_host: isIP(hostOf(r.url).replace(/^\[|\]$/g, "")) ? 1 : 0,
    log_fields: Math.log1p(fields.length) / 3,
  };
  return { domain: pageDom, domHead: head, domText: ` [TEXT] ${r.text}`, features: FEATURES.map((k) => Math.round(f[k] * 1e5) / 1e5) };
}

export interface Fusion {
  inputs: string[]; // "url", "dom", then FEATURES
  mean: number[];
  scale: number[];
  weights: number[];
  bias: number;
  threshold: number; // on the fused probability, from the dev set
}

export async function createPageGuard(opts: GuardOptions & { pageThreshold?: number }) {
  const [url, dom] = await Promise.all([
    loadModel(opts.dir, "page_guard", opts, 0.5, "page_url"),
    loadModel(opts.dir, "page_guard", opts, 0.5, "page_dom"),
  ]);
  const fusion: Fusion = JSON.parse(readFileSync(join(opts.dir, "page_guard", "fusion.json"), "utf8"));
  const threshold = opts.pageThreshold ?? fusion.threshold;

  const encode = {
    url: (href: string) => [url.cls, ...ids(url, `[URL] ${cp(href, URL_CHARS)}`).slice(0, URL_MAX_TOKENS - 2), url.sep],
    dom: (head: string, text: string) => {
      const h = ids(dom, head).slice(0, DOM_MAX_TOKENS / 2);
      return [dom.cls, ...h, ...ids(dom, text).slice(0, DOM_MAX_TOKENS - 2 - h.length), dom.sep];
    },
  };
  const clip = (z: number) => Math.max(-30, Math.min(30, z));

  // raw: extract.js's result for the main frame. history: the site was visited before.
  async function check(raw: RawPage, history = false) {
    const s = summarize(raw, history);
    const [[u], [d]] = await Promise.all([margins(url, [encode.url(raw.url)]), margins(dom, [encode.dom(s.domHead, s.domText)])]);
    const x = [clip(u), clip(d), ...s.features];
    const z = x.reduce((acc, v, i) => acc + fusion.weights[i] * ((v - fusion.mean[i]) / fusion.scale[i]), fusion.bias);
    const score = 1 / (1 + Math.exp(-z));
    return { score, flagged: score >= threshold, url: u, dom: d, features: Object.fromEntries(FEATURES.map((k, i) => [k, s.features[i]])), domain: s.domain };
  }

  return { check, summarize, encode, threshold, margins: (task: "url" | "dom", batch: number[][]) => margins(task === "url" ? url : dom, batch) };
}

export type PageGuard = Awaited<ReturnType<typeof createPageGuard>>;
