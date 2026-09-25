"use strict";
// Renders with textContent / createElement only. Nothing is stored: no localStorage, no cookies, no history.
const $ = (id) => document.getElementById(id);
const meta = (name) => document.querySelector('meta[name="' + name + '"]').content;
const confluenceHost = meta("confluence-host");
const texts = JSON.parse(meta("texts"));

function safeHref(u) {
  // A link only for http(s) URLs on the Confluence host; anything else is shown as plain text.
  if (!confluenceHost) return null;
  try {
    const url = new URL(u);
    if ((url.protocol === "http:" || url.protocol === "https:") && url.host.toLowerCase() === confluenceHost) return url.href;
  } catch (e) { /* not a URL */ }
  return null;
}

function friendlyError(status) {
  if (status === 400) return "That question could not be sent. Check it is not empty or too long (2000 characters max).";
  if (status === 413) return "That question is too large.";
  if (status === 503) return "The answer service is not available right now. Try again in a moment.";
  if (status >= 500) return "Something went wrong on the server. Try again.";
  return "The request was not accepted (HTTP " + status + ").";
}

function groupSources(citations) {
  // One entry per page (page_id, else url), first-appearance order, carrying every [n] marker for that page.
  // Mirrors chat.__main__.render, which groups the terminal output the same way.
  const pages = new Map();
  citations.forEach((c) => {
    const key = c.page_id || c.url;
    if (!pages.has(key)) pages.set(key, { markers: [], urls: [], title: c.title, url: c.url });
    pages.get(key).markers.push(c.n);
    pages.get(key).urls.push(c.url); // one url per marker: citations of one page can deep-link to different headings

  });
  return Array.from(pages.values());
}

const CITE = /\[(\d{1,3})\]/g; // [1] to [999] only; [1,2], [a], [ 1 ], [1000] stay literal

function pushLit(out, s) {
  // Plain text, with each [n] split out as {t:"cite", n}. One regex pass, linear.
  let last = 0;
  CITE.lastIndex = 0;
  let m;
  while ((m = CITE.exec(s)) !== null) {
    if (m.index > last) out.push({ text: s.slice(last, m.index), bold: false });
    out.push({ t: "cite", n: parseInt(m[1], 10), raw: m[0] }); // raw keeps the model's exact text, e.g. [01]
    last = m.index + m[0].length;
  }
  if (last < s.length) out.push({ text: s.slice(last), bold: false });
}

function parseInline(line) {
  // **bold** within one line; an unmatched or empty ** stays literal. Linear: each indexOf resumes where the last stopped.
  // [n] markers outside bold become {t:"cite", n} nodes; renderAnswer decides whether they link.
  const out = [];
  let i = 0;
  let lit = "";
  while (i < line.length) {
    const open = line.indexOf("**", i);
    if (open < 0) break;
    const close = line.indexOf("**", open + 2);
    if (close < 0) break;
    if (!line.slice(open + 2, close).trim()) { lit += line.slice(i, close + 2); i = close + 2; continue; }
    lit += line.slice(i, open);
    if (lit) pushLit(out, lit);
    lit = "";
    out.push({ text: line.slice(open + 2, close), bold: true });
    i = close + 2;
  }
  lit += line.slice(i);
  if (lit) pushLit(out, lit);
  return out;
}

// At most 3 digits: a longer number would be clipped by the list indent on a narrow screen, so it stays plain text.
const OL_LINE = /^ {0,3}(\d{1,3})\. (.*)$/;
const UL_LINE = /^ {0,3}[-*] (.*)$/;

function parseAnswer(text) {
  // Returns blocks: {type:"p", lines:[inline]} | {type:"ol", start, items:[inline]} | {type:"ul", items:[inline]}.
  // Blank lines end paragraphs; a list carries on across blank lines when the next item is the same kind.
  const blocks = [];
  let cur = null;
  let blank = false;
  text.split(/\r\n|\r|\n/).forEach((line) => {
    if (!line.trim()) { blank = true; return; }
    let ol = OL_LINE.exec(line);
    if (ol && !ol[2].trim()) ol = null; // an empty item is just text
    let ul = ol ? null : UL_LINE.exec(line);
    if (ul && !ul[1].trim()) ul = null;
    if (ol || ul) {
      const type = ol ? "ol" : "ul";
      if (!cur || cur.type !== type) {
        cur = type === "ol" ? { type, start: parseInt(ol[1], 10), items: [] } : { type, items: [] };
        blocks.push(cur);
      }
      cur.items.push(parseInline((ol || ul)[ol ? 2 : 1]));
    } else if (cur && cur.type === "p" && !blank) {
      cur.lines.push(parseInline(line));
    } else {
      cur = { type: "p", lines: [parseInline(line)] };
      blocks.push(cur);
    }
    blank = false;
  });
  return blocks;
}

function citeMap(citations) {
  // n -> {url, title} (first one wins). A Map, so hostile keys such as "__proto__" are ordinary keys.
  const m = new Map();
  citations.forEach((c) => { if (!m.has(c.n)) m.set(c.n, { url: c.url, title: c.title }); });
  return m;
}

function linkNode(href, text, label) {
  const a = document.createElement("a");
  a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer"; a.textContent = text;
  if (label) a.setAttribute("aria-label", label);
  return a;
}

function markerNode(text, url, label) {
  // A marker as a new-tab link when the url passes safeHref, else plain text. label = accessible name.
  const href = url === undefined ? null : safeHref(url);
  return href ? linkNode(href, text, label) : document.createTextNode(text);
}

function appendInline(parent, parts, cites) {
  parts.forEach((p) => {
    if (p.t === "cite") {
      const c = cites.get(p.n);
      parent.appendChild(markerNode(p.raw, c && c.url, c && "Source " + p.n + ": " + c.title));
    } else if (p.bold) {
      const b = document.createElement("strong");
      b.textContent = p.text;
      parent.appendChild(b);
    } else {
      parent.appendChild(document.createTextNode(p.text));
    }
  });
}

function renderAnswer(container, text, cites = new Map()) {
  container.replaceChildren();
  parseAnswer(text).forEach((blk) => {
    if (blk.type === "p") {
      const p = document.createElement("p");
      blk.lines.forEach((parts, i) => {
        if (i) p.appendChild(document.createElement("br"));
        appendInline(p, parts, cites);
      });
      container.appendChild(p);
      return;
    }
    const list = document.createElement(blk.type);
    if (blk.type === "ol" && blk.start !== 1) list.start = blk.start;
    blk.items.forEach((parts) => {
      const li = document.createElement("li");
      appendInline(li, parts, cites);
      list.appendChild(li);
    });
    container.appendChild(list);
  });
}

function sourceItem(g) {
  // Each marker links to its own citation url (deep link); the title links to the first SAFE url of the page.
  // Markers sharing one url become a single link (one tab stop). No url is ever printed as text.
  const li = document.createElement("li");
  const name = (ns) => (ns.length > 1 ? "Sources " : "Source ") + ns.join(", ") + ": " + g.title;
  if (g.urls.every((u) => u === g.urls[0])) {
    li.appendChild(markerNode(g.markers.map((n) => "[" + n + "]").join(""), g.urls[0], name(g.markers)));
  } else {
    g.markers.forEach((n, i) => {
      if (i) li.appendChild(document.createTextNode(" "));
      li.appendChild(markerNode("[" + n + "]", g.urls[i], name([n])));
    });
  }
  li.appendChild(document.createTextNode(" "));
  const href = g.urls.map(safeHref).find(Boolean) || null;
  li.appendChild(href ? linkNode(href, g.title) : document.createTextNode(g.title));
  return li;
}

function reasonText(resp) {
  return texts.reasons[resp.refusal_reason] || resp.refusal_reason;
}

function show(resp) {
  $("result").hidden = false;
  const refused = resp.refused;
  $("refusal").hidden = !refused;
  if (refused) $("refusal").textContent = texts.refusal + " " + reasonText(resp);
  if (refused) $("answer").replaceChildren(); else renderAnswer($("answer"), resp.answer, citeMap(resp.citations || []));
  const list = $("source-list");
  list.replaceChildren();
  if (!refused) groupSources(resp.citations).forEach((g) => list.appendChild(sourceItem(g)));
  $("sources").hidden = refused;
  $("status").textContent = refused ? "No answer." : "Answer ready.";
  $("meta").textContent = "request " + resp.request_id + (resp.model_id ? " · model " + resp.model_id : "");
}

function fail(message) {
  $("result").hidden = true;
  $("error").hidden = false;
  $("error").textContent = message;
}

async function ask() {
  const question = $("q").value.trim();
  if (!question) { fail("Type a question first."); return; }
  $("error").hidden = true;
  $("ask").disabled = true;
  $("status").textContent = "Thinking...";
  try {
    const r = await fetch("/api/ask", {
      method: "POST", credentials: "omit", cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ schema_version: 1, user_ref: "web", question: question }),
    });
    if (!r.ok) { fail(friendlyError(r.status)); return; }
    show(await r.json());
  } catch (e) {
    fail("Could not reach the chat server. Is it still running?");
  } finally {
    $("ask").disabled = false;
    if (!$("result").hidden) $("result").focus(); else $("status").textContent = "";
  }
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); if (!$("ask").disabled) ask(); });
$("q").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); $("form").requestSubmit(); }
});
if (typeof module !== "undefined") module.exports = { safeHref, groupSources, parseAnswer, renderAnswer, sourceItem, citeMap };
