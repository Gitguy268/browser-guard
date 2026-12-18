// Page Guard: what the page shows, read in the page after load. Mirrors raw() in page_guard/extract.py
// rule for rule; keep them in step (parity test: page_guard/parity.mjs). Returns plain data only,
// sends nothing anywhere. Run as an expression, e.g. webContents.executeJavaScriptInIsolatedWorld.
(() => {
  const TEXT_CHARS = 2500, MAX_HOSTS = 200;
  const SKIP = new Set(["script", "style", "noscript", "template", "svg", "math", "head", "iframe", "object", "embed", "canvas", "video", "audio"]);
  const FIELD_TAGS = new Set(["input", "textarea", "select"]);
  const NO_FIELD = new Set(["hidden", "submit", "button", "image", "reset", "checkbox", "radio"]);
  const HIDDEN_STYLE = /display\s*:\s*none|visibility\s*:\s*hidden/i;
  const url = location.href;
  const out = { url, title: "", text: "", text_len: 0, fields: [], actions: [], hosts: {}, null_links: 0 };
  const attr = (el, k) => el.getAttribute(k) ?? "";
  const hidden = (el, tag) =>
    el.hasAttribute("hidden") || attr(el, "aria-hidden").trim().toLowerCase() === "true" ||
    HIDDEN_STYLE.test(attr(el, "style")) || (tag === "input" && attr(el, "type").trim().toLowerCase() === "hidden");
  const label = (el) => {
    for (const k of ["placeholder", "aria-label", "name", "id", "autocomplete"]) {
      const v = attr(el, k).toLowerCase().replace(/[^0-9a-z]+/g, " ").trim();
      if (v) return Array.from(v).slice(0, 24).join("").trim();
    }
    return "";
  };
  const link = (href) => {
    const low = href.toLowerCase();
    if (!href || href.startsWith("#") || low.startsWith("javascript:")) return void out.null_links++;
    if (/^(mailto|tel|data|sms):/.test(low)) return;
    let host = "";
    try { host = new URL(href, url).hostname; } catch { return; }
    if (host && (host in out.hosts || Object.keys(out.hosts).length < MAX_HOSTS)) out.hosts[host] = (out.hosts[host] ?? 0) + 1;
  };
  const parts = [];
  const walk = (el) => {
    const tag = el.localName;
    if (hidden(el, tag)) return;
    if (FIELD_TAGS.has(tag)) {
      const typ = tag === "input" ? attr(el, "type").trim().toLowerCase() || "text" : tag;
      if (!NO_FIELD.has(typ)) out.fields.push([typ, label(el)]);
      return;
    }
    if (SKIP.has(tag)) return;
    if (tag === "form") out.actions.push(attr(el, "action").trim());
    else if (tag === "a" && el.hasAttribute("href")) link(attr(el, "href").trim());
    for (const c of el.childNodes) {
      if (c.nodeType === 3) parts.push(c.nodeValue);
      else if (c.nodeType === 1) walk(c);
    }
  };
  const t = document.querySelector("title");
  if (t) out.title = Array.from(t.textContent.replace(/\s+/g, " ").trim()).slice(0, 200).join("");
  if (document.documentElement) walk(document.documentElement);
  const text = Array.from(parts.join(" ").replace(/\s+/g, " ").trim());
  out.text = text.slice(0, TEXT_CHARS).join("");
  out.text_len = text.length;
  return out;
})();
