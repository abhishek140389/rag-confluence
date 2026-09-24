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

function sourceItem(c) {
  const li = document.createElement("li");
  const label = "[" + c.n + "] " + c.title;
  const href = safeHref(c.url);
  if (href) {
    const a = document.createElement("a");
    a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer"; a.textContent = label;
    li.appendChild(a);
  } else {
    li.appendChild(document.createTextNode(label + " (" + c.url + ")"));
  }
  return li;
}

function show(resp) {
  $("result").hidden = false;
  const refused = resp.refused;
  $("refusal").hidden = !refused;
  if (refused) {
    $("refusal").textContent = texts.refusal + " Reason: " + (texts.reasons[resp.refusal_reason] || resp.refusal_reason) + ".";
  }
  $("answer").textContent = refused ? "" : resp.answer;
  const list = $("source-list");
  list.replaceChildren();
  if (!refused) resp.citations.forEach((c) => list.appendChild(sourceItem(c)));
  $("sources").hidden = refused;
  $("status").textContent = refused ? "No answer: " + (texts.reasons[resp.refusal_reason] || resp.refusal_reason) + "." : "Answer ready.";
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
if (typeof module !== "undefined") module.exports = { safeHref };
