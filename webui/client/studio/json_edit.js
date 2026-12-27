// The score file (JSON), editable: a transparent textarea over the highlighted text,
// so typing keeps the colours and line numbers. Typed text is checked as you go (problems with
// their line, the reader's did-you-mean messages); text that stays valid for 0.8 s becomes the next
// version and the controls follow. Text with problems is a draft: it is never a version, the
// last good version keeps playing, and the controls wait until it is fixed or reverted. Without
// contact the text waits and is checked again.

import { api } from "./api.js";
import { html } from "./dom.js";
import { changedLines, showJson } from "./json_view.js";

const CHECK_MS = 300;    // after the last key: check the text
const KEEP_MS = 500;     // then, valid: keep it (0.8 s in all)
const RETRY_MS = 5000;   // without contact: check again
const CONTACT_MS = 1000; // contact is back: check again (a pause, as only this request may be failing)
const NO_CONTACT = "Not saved, no contact";
const LINE_PX = 18;      // .code line height (12px × 1.5)

let ctx = null;
const ed = { base: "", draft: false, seq: 0, checkTimer: 0, keepTimer: 0, saving: null, sends: 0, waiting: false };
const unanswered = new Set(); // texts sent without a reply yet: one of them may be the current version
const mayBeSaved = () => ed.sends > 0 || unanswered.size > 0; // the server may hold newer text than ed.base
const $ = (id) => document.getElementById(id);

export function initYamlEditor(context) {
  ctx = context;
  const input = $("yaml-input");
  input.addEventListener("input", onInput);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Tab" && !e.shiftKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      input.setRangeText("  ", input.selectionStart, input.selectionEnd, "end");
      onInput();
    } else if (e.key === "Escape") {
      input.blur();
    }
  });
  for (const type of ["keyup", "click"]) input.addEventListener(type, caretIntoView);
  $("yaml-problems").addEventListener("click", (e) => {
    const go = e.target.closest("[data-line]");
    if (go) return goToLine(Number(go.dataset.line));
    if (e.target.closest("#yaml-revert")) revert();
  });
}

// Show version text `text` (`before`: the text before an edit, its changed lines flash). A
// newer edit survives an older reply even when Save or Back has taken focus.
export function showScoreText(text, problems = [], before = null) {
  const input = $("yaml-input");
  const typing = ctx.state.typing && input.value !== text;
  ed.base = text;
  if (typing || ed.draft) return;
  unanswered.clear();
  stopTimers();
  input.value = text;
  draw(text, badLines(problems), changedLines(before, text));
  showProblems(problems, false);
  setDraft(false);
  setState("");
}

function stopTimers() {
  clearTimeout(ed.checkTimer);
  clearTimeout(ed.keepTimer);
  ed.waiting = false;
}

function badLines(problems) {
  const bad = new Map();
  for (const p of problems) if (p.line && !bad.has(p.line)) bad.set(p.line, `${p.where ? p.where + ": " : ""}${p.message}`);
  return bad;
}

function draw(text, bad = new Map(), changed = new Set()) {
  showJson($("yaml"), text, bad, changed);
}

function onInput() {
  const text = $("yaml-input").value;
  ed.saving = null;
  draw(text);
  stopTimers();
  ed.seq++;
  if (text === ed.base && !mayBeSaved()) {
    showProblems([], false);
    setDraft(false);
    setState("");
    return;
  }
  setState("typing…");
  ed.checkTimer = setTimeout(() => check(text), CHECK_MS);
}

async function check(text) {
  stopTimers();
  const seq = ++ed.seq;
  let r;
  try {
    r = await api.validate(text);
  } catch (err) {
    r = { ok: false, status: err.status, problems: [{ where: "", message: err.message, line: null }] };
  }
  if (seq !== ed.seq || $("yaml-input").value !== text) return;
  if (r.status === 0) return waitForContact(text);
  draw(text, badLines(r.problems));
  showProblems(r.problems, true);
  setDraft(!r.ok);
  if (r.ok) {
    setState("valid · keeping…");
    ed.keepTimer = setTimeout(() => keep(text, seq), KEEP_MS);
  } else {
    setState("draft · not kept");
  }
}

// Whether the text is valid or already saved is unknown: keep it and check it again.
function waitForContact(text) {
  ed.saving = null;
  draw(text);
  showProblems([], false);
  setDraft(false);
  setState(NO_CONTACT);
  ed.waiting = true;
  ed.checkTimer = setTimeout(() => check(text), RETRY_MS);
}

export function retryScoreText() {
  if (!ed.waiting) return;
  clearTimeout(ed.checkTimer);
  ed.checkTimer = setTimeout(() => check($("yaml-input").value), CONTACT_MS);
}

// An edit or a request for the draft can arrive before either timer. POST text validates too.
// Resolves to the save's answer.
export function flushScoreText() {
  if (!ctx.state.typing || ed.draft) return;
  if (ed.saving) return ed.saving;
  stopTimers();
  return keep($("yaml-input").value, ++ed.seq);
}

function keep(text, seq) {
  if (seq !== ed.seq || $("yaml-input").value !== text) return;
  ed.sends++;
  ed.saving = ctx.commitText(text, unanswered).then((r) => {
    ed.sends--;
    if (seq !== ed.seq || r.stale) return r;
    if (r.status === 0) {
      waitForContact(text);
    } else if (!r.ok) {
      draw(text, badLines(r.problems || []));
      showProblems(r.problems || [], true);
      setDraft(true);
      setState("Text not saved");
    } else {
      setState("");
      if (r.unchanged) ctx.status(""); // queueCommit clears it only for a new version
    }
    return r;
  });
  return ed.saving;
}

function revert() {
  const input = $("yaml-input");
  input.value = ed.base;
  ed.seq++;
  stopTimers();
  const problems = ctx.state.score?.problems || [];
  draw(ed.base, badLines(problems));
  showProblems(problems, false);
  setDraft(false);
  setState("");
  if (mayBeSaved()) return onInput();
  ctx.status("Back to the autosaved draft");
}

function setState(text) {
  if ($("yaml-state").textContent !== text) $("yaml-state").textContent = text;
  ctx.state.typing = !!text;
  ctx.showDraftState();
}

// The draft mark: the controls wait while the typed text has problems.
function setDraft(on) {
  ed.draft = on;
  if (on) document.body.dataset.draft = "1";
  else delete document.body.dataset.draft;
}

function showProblems(problems, typed) {
  const box = $("yaml-problems");
  if (!problems.length) {
    box.hidden = true;
    box.replaceChildren();
    return;
  }
  const items = problems.map((p) => {
    const where = p.where && !p.where.startsWith("line ") ? html`<code>${p.where}</code> ` : "";
    const line = p.line ? html`<button type="button" class="line-link" data-line="${p.line}">line ${p.line}</button>` : html`<span class="line-link none">—</span>`;
    return html`<li>${line}<span>${where}${p.message}</span></li>`;
  });
  const count = `${problems.length} problem${problems.length > 1 ? "s" : ""}`;
  const head = typed
    ? html`<b>${count}</b> in the typed text <button type="button" class="btn small" id="yaml-revert">Revert to draft</button>`
    : html`<b>${count}</b> in this version`;
  box.replaceChildren(html`<div class="head">${head}</div><ul>${items}</ul>`);
  box.hidden = false;
}

function goToLine(line) {
  const input = $("yaml-input");
  const lines = input.value.split("\n");
  let at = 0;
  for (let i = 0; i < line - 1 && i < lines.length; i++) at += lines[i].length + 1;
  input.focus();
  input.setSelectionRange(at, at + (lines[line - 1] || "").length);
  caretIntoView();
}

// Keep the caret's line in view: the panel scrolls, not the textarea (it is as tall as the text).
function caretIntoView() {
  const input = $("yaml-input");
  const panel = $("yaml-panel");
  const line = input.value.slice(0, input.selectionStart).split("\n").length;
  const top = input.getBoundingClientRect().top - panel.getBoundingClientRect().top + panel.scrollTop + 8 + (line - 1) * LINE_PX;
  const head = panel.querySelector(".yaml-head")?.offsetHeight || 30;
  if (top < panel.scrollTop + head + 10) panel.scrollTop = Math.max(0, top - head - 20);
  else if (top > panel.scrollTop + panel.clientHeight - 40) panel.scrollTop = top - panel.clientHeight + 60;
}
