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

function parseBold(line) {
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

function parseInline(line) {
  // `code` spans first (text inside is never parsed further), then bold and [n] in the text between them.
  // A span is one backtick, non-empty text, one backtick. Any run of 2+ backticks, an empty pair, or an unmatched
  // backtick stays literal. Linear: every indexOf resumes after the position the previous one reached.
  if (line.indexOf("`") < 0) return parseBold(line);
  const out = [];
  let i = 0;
  let from = 0; // start of text not yet emitted
  const add = (t) => { parseBold(t).forEach((x) => out.push(x)); }; // not push(...x): a huge line would overflow the stack
  const runEnd = (k) => { while (line[k] === "`") k++; return k; };
  while (i < line.length) {
    const open = line.indexOf("`", i);
    if (open < 0) break;
    if (line[open + 1] === "`") { i = runEnd(open); continue; }
    const close = line.indexOf("`", open + 1);
    if (close < 0) break;
    if (line[close + 1] === "`") { i = runEnd(close); continue; }
    if (open > from) add(line.slice(from, open));
    out.push({ text: line.slice(open + 1, close), code: true });
    i = from = close + 1;
  }
  if (from < line.length) add(line.slice(from));
  return out;
}

// At most 3 digits: a longer number would be clipped by the list indent on a narrow screen, so it stays plain text.
const OL_LINE = /^ {0,3}(\d{1,3})\. (.*)$/;
const UL_LINE = /^ {0,3}[-*] (.*)$/;
const HEAD_LINE = /^(#{1,6}) (.*)$/; // column 0; 7+ hashes fail because the 7th # is not a space
const FENCE_LINE = /^```[A-Za-z0-9+#-]{0,20}$/; // the language word is accepted and dropped, never rendered

function parseAnswer(text) {
  // Returns blocks: {type:"p", lines:[inline]} | {type:"ol", start, items:[inline]} | {type:"ul", items:[inline]}
  //   | {type:"h", level, parts:[inline]} | {type:"code", text}.
  // Blank lines end paragraphs; a list carries on across blank lines when the next item is the same kind.
  // A fence line opens a code block, the next exact ``` line closes it. An unclosed fence makes the rest of the
  // answer code: code is never interpreted, so that is the inert choice (and what CommonMark does).
  const blocks = [];
  let cur = null;
  let blank = false;
  let code = null; // lines of the open code block
  text.split(/\r\n|\r|\n/).forEach((line) => {
    if (code) {
      if (line === "```") { blocks.push({ type: "code", text: code.join("\n") }); code = null; } else code.push(line);
      return;
    }
    if (FENCE_LINE.test(line)) { code = []; cur = null; blank = false; return; }
    const hd = HEAD_LINE.exec(line);
    if (hd && hd[2].trim()) {
      blocks.push({ type: "h", level: hd[1].length, parts: parseInline(hd[2].trim()) });
      cur = null; blank = false;
      return;
    }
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
  if (code) blocks.push({ type: "code", text: code.join("\n") });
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

function inlineMarker(text, url, label) {
  // Inline [n]: a link only when it leads somewhere more specific than the page top (safe url WITH a #fragment).
  // Otherwise a muted plain span, so an answer citing one page 14 times is not 14 links to the same place.
  // The Sources list is how a user opens the page.
  const href = url === undefined ? null : safeHref(url);
  if (href && new URL(href).hash.length > 1) return linkNode(href, text, label);
  const s = document.createElement("span");
  s.className = "cite";
  s.textContent = text;
  return s;
}

function appendInline(parent, parts, cites) {
  parts.forEach((p) => {
    if (p.code) {
      const c = document.createElement("code");
      c.textContent = p.text;
      parent.appendChild(c);
    } else if (p.t === "cite") {
      const c = cites.get(p.n);
      parent.appendChild(c ? inlineMarker(p.raw, c.url, "Source " + p.n + ": " + c.title) : document.createTextNode(p.raw));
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
    if (blk.type === "h") {
      // A div with role=heading, not h1..h6: the page owns the h1/h2 outline and model text must not reshuffle it.
      // Levels 1..6 map to aria-level 3..6 (deeper ones share 6), below the page's "Answer" h2.
      const h = document.createElement("div");
      h.setAttribute("role", "heading");
      h.setAttribute("aria-level", String(Math.min(blk.level + 2, 6)));
      h.className = "ans-h";
      appendInline(h, blk.parts, cites);
      container.appendChild(h);
      return;
    }
    if (blk.type === "code") {
      const pre = document.createElement("pre");
      pre.tabIndex = 0; // a sideways-scrolling region must be keyboard reachable (Safari); the label names it for screen readers
      pre.setAttribute("aria-label", "Code");
      const c = document.createElement("code");
      c.textContent = blk.text;
      pre.appendChild(c);
      container.appendChild(pre);
      return;
    }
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

function makeBrandMark(className) {
  const mark = document.createElement("span");
  mark.className = className || "brand-mark";
  for (let i = 0; i < 4; i++) mark.appendChild(document.createElement("span"));
  return mark;
}

function scrollConversation() {
  const conversation = $("result");
  if (conversation && typeof conversation.scrollTo === "function") {
    conversation.scrollTo({ top: conversation.scrollHeight, behavior: "smooth" });
  }
}

function addTurn(question) {
  $("empty-state").hidden = true;
  $("suggestions").hidden = true;
  const turn = document.createElement("article");
  turn.className = "conversation-turn";

  const userRow = document.createElement("div");
  userRow.className = "user-row";
  const userBubble = document.createElement("p");
  userBubble.className = "user-bubble";
  userBubble.textContent = question;
  userRow.appendChild(userBubble);
  turn.appendChild(userRow);

  const assistantRow = document.createElement("div");
  assistantRow.className = "assistant-row";
  const avatar = document.createElement("div");
  avatar.className = "assistant-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.appendChild(makeBrandMark("brand-mark"));
  assistantRow.appendChild(avatar);

  const response = document.createElement("div");
  response.className = "assistant-response";
  const label = document.createElement("p");
  label.className = "assistant-label";
  label.textContent = "Knowledge assistant";
  const body = document.createElement("div");
  body.className = "assistant-body";
  const thinking = document.createElement("div");
  thinking.className = "thinking";
  thinking.setAttribute("aria-label", "Thinking");
  for (let i = 0; i < 3; i++) thinking.appendChild(document.createElement("span"));
  response.append(label, body, thinking);
  assistantRow.appendChild(response);
  turn.appendChild(assistantRow);
  $("messages").appendChild(turn);
  scrollConversation();
  return { turn, body, thinking };
}

function show(resp, target) {
  target.replaceChildren();
  const refused = resp.refused;
  if (refused) {
    const refusal = document.createElement("div");
    refusal.className = "refusal";
    refusal.textContent = texts.refusal + " " + reasonText(resp);
    target.appendChild(refusal);
  } else {
    const answer = document.createElement("div");
    answer.className = "answer";
    renderAnswer(answer, resp.answer, citeMap(resp.citations || []));
    target.appendChild(answer);

    const citations = groupSources(resp.citations || []);
    if (citations.length) {
      const sources = document.createElement("section");
      sources.className = "sources-block";
      const heading = document.createElement("div");
      heading.className = "sources-heading";
      const title = document.createElement("h3");
      title.textContent = "Sources";
      const caption = document.createElement("span");
      caption.className = "sources-caption";
      caption.textContent = "From your Confluence workspace";
      heading.append(title, caption);
      sources.appendChild(heading);
      const list = document.createElement("ol");
      list.className = "source-list";
      citations.forEach((g) => list.appendChild(sourceItem(g)));
      sources.appendChild(list);
      target.appendChild(sources);
    }
  }
  const metaLine = document.createElement("p");
  metaLine.className = "muted small";
  metaLine.textContent = "request " + resp.request_id + (resp.model_id ? " · model " + resp.model_id : "");
  target.appendChild(metaLine);
  $("status").textContent = refused ? "No answer." : "Answer ready.";
}

function fail(message, target) {
  if (!target) {
    $("status").textContent = message;
    return;
  }
  target.replaceChildren();
  const error = document.createElement("p");
  error.className = "turn-error";
  error.setAttribute("role", "alert");
  error.textContent = message;
  target.appendChild(error);
  $("status").textContent = "Could not get an answer.";
}

async function ask() {
  const question = $("q").value.trim();
  if (!question) { fail("Type a question first."); return; }
  $("ask").disabled = true;
  if (newChat) newChat.disabled = true;
  $("status").textContent = "Thinking...";
  const turn = addTurn(question);
  try {
    const r = await fetch("/api/ask", {
      method: "POST", credentials: "omit", cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ schema_version: 1, user_ref: "web", question: question }),
    });
    if (!r.ok) { fail(friendlyError(r.status), turn.body); return; }
    show(await r.json(), turn.body);
    turn.thinking.remove();
    $("q").value = "";
    if (charCount) charCount.textContent = "0 / 2000";
  } catch (e) {
    fail("Could not reach the chat server. Is it still running?", turn.body);
  } finally {
    $("ask").disabled = false;
    if (newChat) newChat.disabled = false;
    turn.thinking.remove();
    $("result").focus();
    scrollConversation();
  }
}

const questionInput = $("q");
const charCount = $("char-count");
if (questionInput && charCount) {
  const updateCount = () => { charCount.textContent = String(questionInput.value || "").length + " / 2000"; };
  updateCount();
  questionInput.addEventListener("input", () => {
    updateCount();
    if ($("error")) $("error").hidden = true;
  });
}
const themeToggle = $("theme-toggle");
const themeRoot = document.documentElement;
if (themeToggle && themeRoot && themeRoot.dataset) {
  const themeColor = document.querySelector('meta[name="theme-color"]');
  const systemPrefersDark = typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const setTheme = (theme) => {
    themeRoot.dataset.theme = theme;
    const dark = theme === "dark";
    themeToggle.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
    themeToggle.setAttribute("title", dark ? "Switch to light mode" : "Switch to dark mode");
    themeToggle.setAttribute("aria-pressed", String(dark));
    if (themeColor) themeColor.content = dark ? "#151a17" : "#f7f9f7";
  };
  setTheme(systemPrefersDark ? "dark" : "light");
  themeToggle.addEventListener("click", () => setTheme(themeRoot.dataset.theme === "dark" ? "light" : "dark"));
}
if (typeof document.querySelectorAll === "function") {
  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      questionInput.value = button.getAttribute("data-prompt");
      if (charCount) charCount.textContent = questionInput.value.length + " / 2000";
      questionInput.focus();
    });
  });
}
const newChat = $("new-chat");
if (newChat) {
  newChat.addEventListener("click", () => {
    $("messages").replaceChildren();
    $("empty-state").hidden = false;
    $("suggestions").hidden = false;
    $("status").textContent = "";
    questionInput.value = "";
    if (charCount) charCount.textContent = "0 / 2000";
    questionInput.focus();
  });
}
$("form").addEventListener("submit", (e) => { e.preventDefault(); if (!$("ask").disabled) ask(); });
$("q").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); $("form").requestSubmit(); }
});
if (typeof module !== "undefined") module.exports = { safeHref, groupSources, parseAnswer, renderAnswer, sourceItem, citeMap };
