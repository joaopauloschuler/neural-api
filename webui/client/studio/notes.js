// Listening notes. While listening (playing or paused), a click on the notes lane under the
// timeline, the "+ note" button or the N key pins a short note at that moment: the server records
// its bar, beat, section and the version heard, and places it again in every version (the same bar
// of its section). Notes show as pins on the lane and in the Notes tab (edit, resolve, delete;
// click to play from a little before). A note's words are the user's: they go in as text only
// (dom.js html). "Ask an agent" writes a hand-off into the session folder; the user copies its
// prompt into any assistant and pastes the reply here, or an assistant that runs commands answers
// with `Synth propose` (the page polls the session and the proposal appears). The page never calls
// a model. A proposal is a new version to A/B against the current one, then keep or discard; one
// with problems can only be dismissed. Replies, prompts and lines are shown as text only.

import { api } from "./api.js";
import { html } from "./dom.js";
import { abWith, showVersions, versionName } from "./versions.js";

const $ = (id) => document.getElementById(id);
const LEAD_SECONDS = 1.5;   // a note plays from this long before its moment
const MAX_CHARS = 500;      // notes.py MAX_NOTE_CHARS (the server refuses more)
const TAB_KEY = "webui.synth.studio.tab";
const POLL_MS = 1500;       // how often the page asks whether Synth propose added a proposal

let ctx = null;
let editor = null;          // the note being written or edited: {id: null | "n3", seconds, version, saving}
let handoff = null;         // the last "Ask an agent" answer: {request, prompt, file, folder}
let handoffFor = undefined; // the session whose hand-off was looked for

// ----- where a moment is (as the server's notes.locate) ------------------------------------------

function whereAt(seconds) {
  const o = ctx.outline();
  if (!o?.sections?.length) return null;
  let found = o.sections[0];
  for (const s of o.sections) if (s.start <= seconds + 1e-6) found = s;
  const into = (seconds - found.start) / o.bar_seconds;
  const index = Math.min(Math.floor(into + 1e-9), found.bars - 1);
  const frac = Math.min(Math.max(into - index, 0), 0.999);
  const beats = Math.max(1, parseInt(String(o.time).split("/")[0], 10) || 4);
  return { bar: found.first_bar + index, beat: Math.min(beats, 1 + Math.floor(frac * beats)), section: found.name };
}

function sectionColour(name) {
  const i = (ctx.outline()?.sections || []).findIndex((s) => s.name === name);
  return i < 0 ? "var(--dim)" : ctx.colour(i);
}

const notes = () => ctx.state.notes || [];
const openCount = () => notes().filter((n) => n.status === "open").length;
const placeText = (at) => `bar ${at.bar} · beat ${at.beat} · ${at.section}`;

// ----- state from the server ---------------------------------------------------------------------

// Take the notes, proposals and revision of a server answer (every session state carries them).
export function setNotes(doc) {
  if (!doc) return;
  if (Array.isArray(doc.notes)) {
    ctx.state.notes = doc.notes;
    ctx.state.notesProblem = doc.notes_problem || ""; // notes.json could not be read: why, as text
  }
  if (Array.isArray(doc.proposals)) ctx.state.proposals = doc.proposals;
  if (typeof doc.revision === "number") ctx.state.revision = doc.revision;
}

export function showNotes() {
  drawPins();
  drawList();
  drawProposals();
  const count = openCount();
  const problem = $("notes-problem");
  problem.textContent = ctx.state.notesProblem || "";
  problem.hidden = !ctx.state.notesProblem;
  $("notes-count").textContent = count ? String(count) : "";
  $("pane-notes-count").textContent = count ? String(count) : "";
  const add = $("add-note");
  const why = ctx.state.score?.outline ? "" : "Load a score that reads first: a note is pinned to its bars";
  add.disabled = Boolean(why);
  add.title = why || "Pin a listening note at this moment (N)";
  const ask = $("ask");
  const askWhy = !ctx.state.session ? "Open a score first" : ctx.state.score?.outline ? "" : "The version shown has problems: fix them first";
  ask.disabled = Boolean(askWhy);
  ask.title = askWhy || "Make the hand-off of the version shown: its score, the open notes, the check and the last change";
  ask.textContent = count ? `Ask an agent about ${count} note${count > 1 ? "s" : ""}` : "Ask an agent";
  const sessionId = ctx.state.session?.id ?? null;
  if (handoffFor !== sessionId) {
    handoffFor = sessionId; // another piece (or the page just loaded): its last hand-off, if any
    handoff = null;
    drawHandoff();
    if (sessionId) loadHandoff(sessionId);
  } else if (handoff) askAgainLabel(); // the version shown changed: "Ask again about vN"
  const waiting = $("handoff").querySelector(".waiting");
  if (handoff && waiting && (ctx.state.proposals || []).some((x) => x.request === handoff.request.id)) {
    waiting.classList.add("done");
    waiting.textContent = "answered";
  }
}

// ----- pins on the lane --------------------------------------------------------------------------

function share(seconds) {
  const whole = ctx.outline()?.seconds || 0;
  return whole ? Math.min(1, Math.max(0, seconds / whole)) : 0;
}

function drawPins() {
  const lane = $("note-lane");
  for (const el of lane.querySelectorAll(".pin")) el.remove();
  const add = (cls, seconds, label, id) => {
    const pin = document.createElement("button");
    pin.type = "button";
    pin.className = `pin ${cls}`;
    pin.style.left = `${(share(seconds) * 100).toFixed(3)}%`;
    pin.title = label;
    pin.setAttribute("aria-label", label);
    if (id) pin.dataset.id = id;
    lane.appendChild(pin);
    return pin;
  };
  for (const n of notes()) {
    const answered = n.answers?.some((a) => a.status === "pending");
    const pin = add(`${n.status}${answered ? " answered" : ""}${editor?.id === n.id ? " editing" : ""}`, n.at.seconds,
      `${n.id} · ${placeText(n.at)}: ${n.text}${n.status === "resolved" ? " (resolved)" : ""}`, n.id);
    pin.style.setProperty("--pin", sectionColour(n.at.section));
  }
  if (editor && !editor.id) add("draft", editor.seconds, "the new note");
  lane.classList.toggle("empty", notes().length === 0 && !editor);
}

// The pins near the playhead light up as it passes them.
export function tickNotes(seconds) {
  for (const pin of $("note-lane").querySelectorAll(".pin[data-id]")) {
    const note = notes().find((n) => n.id === pin.dataset.id);
    pin.classList.toggle("now", Boolean(note) && ctx.player.playing && Math.abs(note.at.seconds - seconds) < 0.35);
  }
}

// ----- the note editor ---------------------------------------------------------------------------

// Whether the open editor holds words that differ from its note's (a new note: any words).
function hasUnsavedWords() {
  if (!editor) return false;
  const saved = editor.id ? notes().find((n) => n.id === editor.id)?.text || "" : "";
  return $("note-text").value.trim() !== saved;
}

function openEditor(id, seconds) {
  if (hasUnsavedWords()) {
    // words being written are never thrown away by a click elsewhere: back to them
    $("note-text").focus();
    ctx.status("keep or close the note being written first (Enter keeps it, Esc closes)");
    return;
  }
  const note = id ? notes().find((n) => n.id === id) : null;
  const playing = ctx.playingVersion();
  // the server places a new note in the version playing; this page's outline is the shown one's
  const where = note ? note.at : playing === ctx.state.score?.version ? whereAt(seconds) : null;
  if (!note && !ctx.outline()?.sections?.length) return;
  editor = { id, seconds, version: note ? note.version : playing, saving: false };
  const box = $("note-editor");
  box.hidden = false;
  const made = note ? ` · made on ${versionName(note.version)}` : "";
  box.replaceChildren(html`
    <div class="ne-head"><b>${note ? note.id : "New note"}</b>
      <span class="dim">${where ? `${placeText(where)} · ` : ""}${ctx.clock(seconds)}${made}</span>
      <button type="button" class="btn icon-only small" data-act="close" aria-label="Close">×</button></div>
    ${note?.at.moved ? html`<p class="ne-moved">${note.at.moved}</p>` : ""}
    <textarea id="note-text" class="field" rows="2" maxlength="${MAX_CHARS}" spellcheck="true"
      placeholder="What do you hear? e.g. this part drags · love this bell · goosebumps here"
      aria-label="The note"></textarea>
    <div class="ne-actions">
      <button type="button" class="btn small primary" data-act="save">${note ? "Save" : "Pin note"}</button>
      <span class="dim small">Enter keeps it · Esc closes</span>
      <span class="spacer"></span>
      ${note ? html`<button type="button" class="btn small" data-act="play">▶ from here</button>
        <button type="button" class="btn small" data-act="resolve">${note.status === "open" ? "✓ Resolve" : "Reopen"}</button>
        <button type="button" class="btn small danger" data-act="delete">Delete</button>` : ""}
    </div>`);
  const left = share(seconds);
  box.style.left = `clamp(8px, calc(${(left * 100).toFixed(3)}% - 170px), calc(100% - 348px))`;
  drawPins();
  const text = $("note-text");
  text.value = note?.text || ""; // the user's words as the field's value, never as markup
  text.focus();
  text.setSelectionRange(text.value.length, text.value.length);
}

export function finishNote() {
  if (!editor) return;
  if (editor.saving || hasUnsavedWords()) throw new Error("Save or close the listening note first.");
  closeEditor();
}

function closeEditor() {
  editor = null;
  // focus leaves the editor for the page, so Space plays / pauses again at once
  if ($("note-editor").contains(document.activeElement)) document.activeElement.blur();
  $("note-editor").hidden = true;
  drawPins();
}

async function saveEditor() {
  if (!editor || editor.saving) return; // Enter twice is one note

  const text = $("note-text").value.trim();
  if (!text) {
    if (!editor.id) closeEditor();
    else ctx.status("a note needs a few words (or delete it)", "error");
    return;
  }
  const mine = editor;
  const { id, seconds, version } = editor;
  mine.saving = true;
  try {
    const doc = id ? await api.updateNote(id, { text }) : await api.addNote(version, seconds, text);
    if (doc.stale) return;
    if (editor === mine) closeEditor(); // the next note may already be being written
    applyState(doc);
    if (!id) ctx.status(`note ${doc.note} pinned at ${placeText(doc.notes.find((n) => n.id === doc.note).at)}`);
  } catch (err) {
    ctx.status(err.message, "error");
  } finally {
    mine.saving = false;
  }
}

// Pin a new note at moment `seconds` (default: the moment playing): the N key, the button, the lane.
export function pinNote(seconds = ctx.player.url ? ctx.player.time : ctx.state.time) {
  if (!ctx.state.score?.outline) return;
  openEditor(null, seconds);
}

async function noteAction(id, act) {
  const note = notes().find((n) => n.id === id);
  if (!note) return;
  try {
    if (act === "play") {
      ctx.seekTo(Math.max(0, note.at.seconds - LEAD_SECONDS));
      if (!ctx.player.playing) await ctx.play();
      highlight(id);
    } else if (act === "edit") {
      openEditor(id, note.at.seconds);
    } else if (act === "resolve") {
      applyState(await api.updateNote(id, { status: note.status === "open" ? "resolved" : "open" }));
      if (editor?.id === id) closeEditor();
    } else if (act === "delete") {
      if (editor?.id === id) closeEditor();
      applyState(await api.updateNote(id, { delete: true }));
      ctx.status(`note ${id} deleted`);
    }
  } catch (err) {
    ctx.status(err.message, "error");
  }
}

function highlight(id) {
  for (const li of $("note-list").querySelectorAll(".note")) li.classList.toggle("lit", li.dataset.id === id);
}

// ----- the Notes tab -----------------------------------------------------------------------------

function answerLine(a) {
  const words = { pending: "proposed", kept: "kept", discarded: "discarded" }[a.status] || a.status;
  return html`<li class="ans ${a.status}"><span class="badge">${words}</span>
    <span class="by">${a.by || "agent"}:</span> ${a.text}</li>`;
}

function drawList() {
  const list = $("note-list");
  const all = [...notes()].sort((a, b) => a.at.seconds - b.at.seconds); // in the piece's order
  $("notes-empty").hidden = all.length > 0;
  list.replaceChildren(...all.map((n) => {
    const open = n.status === "open";
    const item = html`
    <li class="note ${n.status}" data-id="${n.id}">
      <button type="button" class="n-time" data-act="play" title="Play from ${LEAD_SECONDS} s before">▶ ${ctx.clock(n.at.seconds)}</button>
      <div class="n-body">
        <div class="n-where"><i class="dot"></i>${n.id} · ${placeText(n.at)} <span class="dim">· made on ${versionName(n.version)}</span></div>
        <div class="n-text" data-act="edit" title="Edit the note">${n.text}</div>
        ${n.at.moved ? html`<div class="n-moved">${n.at.moved}</div>` : ""}
        ${n.answers?.length ? html`<ul class="answers">${n.answers.map(answerLine)}</ul>` : ""}
      </div>
      <div class="n-acts">
        <button type="button" class="v-act" data-act="resolve" aria-label="${open ? "Resolve" : "Reopen"} ${n.id}" title="${open ? "Resolve (done)" : "Reopen"}">${open ? "✓" : "↺"}</button>
        <button type="button" class="v-act" data-act="edit" aria-label="Edit ${n.id}" title="Edit">✎</button>
        <button type="button" class="v-act del" data-act="delete" aria-label="Delete ${n.id}" title="Delete">×</button>
      </div>
    </li>`;
    item.querySelector(".dot").style.background = sectionColour(n.at.section);
    return item;
  }));
}

// ----- tabs: score file / notes ------------------------------------------------------------------

export function showTab(name) {
  const notesTab = name === "notes";
  $("tab-yaml").setAttribute("aria-selected", String(!notesTab));
  $("tab-notes").setAttribute("aria-selected", String(notesTab));
  $("yaml-panel").classList.toggle("on-notes", notesTab);
  $("notes-panel").hidden = !notesTab;
  ctx.showPane?.(notesTab ? "notes" : "yaml"); // narrow windows: the tab below the tracks
  if (notesTab) {
    $("work").classList.remove("no-yaml");
    $("yaml-toggle").setAttribute("aria-pressed", "true");
  }
  ctx.storage(TAB_KEY, name);
}

// ----- Ask an agent ------------------------------------------------------------------------------

async function ask() {
  try {
    const answer = await api.ask(ctx.state.score?.version);
    if (answer.stale) return;
    handoff = answer;
    drawHandoff();
    const n = handoff.request.notes.length;
    ctx.status(`Hand-off ready with ${n} note${n === 1 ? "" : "s"}: copy the prompt into an assistant, then paste its reply`);
  } catch (err) {
    ctx.status(err.message, "error");
  }
}

// The session's last hand-off (kept in its folder), shown again after a reload.
async function loadHandoff(sessionId) {
  try {
    const found = await api.lastHandoff();
    if (found && handoffFor === sessionId && !handoff && found.request?.session === sessionId) {
      handoff = found;
      drawHandoff();
    }
  } catch {
    // the card is a nicety: Ask an agent makes it again
  }
}

function drawHandoff() {
  const box = $("handoff");
  if (!handoff) {
    box.hidden = true;
    box.replaceChildren();
    return;
  }
  const r = handoff.request;
  const answered = (ctx.state.proposals || []).some((x) => x.request === r.id);
  const kb = (new TextEncoder().encode(handoff.prompt).length / 1024).toFixed(1);
  const made = typeof r.created === "string" ? r.created.slice(11, 16) : "";
  const notes = `${r.notes.length} open note${r.notes.length === 1 ? "" : "s"}`;
  const command = `Synth propose ${handoff.folder} --reply reply.txt`;
  box.hidden = false;
  box.replaceChildren(html`
    <p class="ho-line">Hand-off for <b>${versionName(r.base)}</b>${made ? html` <span class="dim">made at ${made}</span>` : ""}: ${notes},
      ${r.check ? "the check" : "no check yet"}${r.diff ? ", the last change" : ""}.
      <button type="button" class="btn small" id="ask-again"></button>
      Answer it with:</p>
    <ol class="ways">
      <li><b>Any chat assistant</b>: <button type="button" class="btn small" id="copy-prompt">Copy prompt</button> (${kb} KB), paste it there,
        then <button type="button" class="btn small" id="paste-open">Paste reply</button></li>
      <li><b>An assistant that runs commands</b>: it saves its reply in a file and runs <code>${command}</code>, which must run on the server; the proposal appears above the tracks.
        <span class="waiting${answered ? " done" : ""}">${answered ? "answered" : "waiting for a proposal…"}</span></li>
    </ol>
    <textarea class="field prompt-copy" id="prompt-copy" rows="4" readonly aria-label="The prompt to copy" hidden></textarea>
    <div class="paste-box" id="paste-box" hidden>
      <textarea class="field" id="paste-text" rows="6" spellcheck="false" placeholder="Paste the whole reply: the score in a json block (or a list of edits) and the n1: … lines"
        aria-label="The assistant's reply"></textarea>
      <div class="ne-actions"><button type="button" class="btn small primary" id="paste-make">Make the proposal</button><button type="button" class="btn small" id="paste-cancel">Cancel</button></div>
    </div>`);
  askAgainLabel();
}

function askAgainLabel() {
  const button = $("ask-again");
  if (!button || !handoff) return;
  const now = ctx.state.score?.version ?? "–";
  button.textContent = handoff.request.base !== now ? "Ask about the draft" : "Ask again";
  button.title = "Include the current draft and open notes";
}

// The prompt to the clipboard; where the browser refuses, the prompt is shown selected for Ctrl+C.
async function copyPrompt() {
  const text = handoff?.prompt || "";
  try {
    await navigator.clipboard.writeText(text);
    $("prompt-copy").hidden = true;
    ctx.status("prompt copied: paste it into a chat assistant, then Paste reply its answer");
  } catch {
    const area = $("prompt-copy");
    area.value = text;
    area.hidden = false;
    area.focus();
    area.select();
    ctx.status("the browser did not let the page copy: the prompt is selected below, press Ctrl+C");
  }
  document.body.dataset.copied = String(text.length);
}

async function makeFrom(call, words) {
  ctx.status(words, "busy");
  try {
    const doc = await call();
    if (doc.stale) return false;
    applyState(doc);
    const made = (doc.proposals || []).find((x) => x.id === doc.proposal);
    if (made) ctx.status("Compare the proposal with A/B, then keep or discard it");
    return true;
  } catch (err) {
    const first = err.problems?.[0];
    ctx.status(first ? `${err.message} ${first.where ? `${first.where}: ` : ""}${first.message}` : err.message, "error");
    return false;
  }
}

async function onHandoffClick(e) {
  const id = e.target.closest("button")?.id;
  if (id === "ask-again") ask();
  else if (id === "copy-prompt") copyPrompt();
  else if (id === "paste-open") {
    $("paste-box").hidden = false;
    $("paste-text").focus();
  } else if (id === "paste-cancel") $("paste-box").hidden = true;
  else if (id === "paste-make") {
    const reply = $("paste-text").value;
    if (!reply.trim()) {
      ctx.status("paste the assistant's reply in the box first", "error");
      return;
    }
    if (await makeFrom(() => api.pasteReply(reply), "reading the reply…")) $("paste-box").hidden = true;
  }
}

// ----- proposals ---------------------------------------------------------------------------------

function sourceWords(p) {
  const via = { propose: "through Synth propose", paste: "pasted" }[p.source] || p.source;
  return p.agent ? `${via} (${p.agent})` : via;
}

function drawProposals() {
  const bar = $("proposal-bar");
  const shown = (ctx.state.proposals || []).filter((p) => p.status === "pending" || p.status === "invalid").slice(-3).reverse();
  bar.hidden = shown.length === 0;
  const ab = ctx.state.ab || {};
  bar.replaceChildren(...shown.map((p) => {
    if (p.status === "invalid") {
      return html`<div class="proposal invalid" data-id="${p.id}">
        <div class="p-head"><span class="p-icon" aria-hidden="true">!</span><b>A proposal ${sourceWords(p)} has problems and cannot be kept</b>
          <span class="spacer"></span><button type="button" class="btn small" data-act="discard">Dismiss</button></div>
        <ul class="p-problems">${(p.problems || []).slice(0, 6).map((x) => html`<li>${x.place ? html`<code>${x.place}</code> ` : ""}${x.sentence}</li>`)}</ul>
      </div>`;
    }
    const playing = Boolean(ab.on && ab.version === p.version);
    const lines = Object.entries(p.explanations || {}).map(([id, text]) => {
      const note = notes().find((n) => n.id === id);
      const about = note ? html`<span class="dim">${placeText(note.at)} · “${note.text}”</span>` : html`<span class="dim">(no such note)</span>`;
      return html`<li><b>${id}</b> ${about}<br>${text}</li>`;
    });
    const missing = notes().filter((n) => n.status === "open" && !(n.id in (p.explanations || {})) && n.created <= p.created).map((n) => n.id);
    return html`<div class="proposal pending" data-id="${p.id}" data-version="${p.version}">
      <div class="p-head"><span class="p-icon" aria-hidden="true">✦</span>
        <b>Agent proposal</b><span class="dim">from ${versionName(p.base)} · ${sourceWords(p)}${p.summary ? ` · “${p.summary}”` : ""}</span>
        <span class="spacer"></span>
        <button type="button" class="btn small${playing ? " on" : ""}" data-act="ab" aria-pressed="${playing}" title="Compare the proposal (A) with the draft (B) at the same moment">${playing ? "Back to draft" : "▶ A/B with draft"}</button>
        <button type="button" class="btn small primary" data-act="keep">Keep proposal</button>
        <button type="button" class="btn small danger" data-act="discard">Discard</button></div>
      ${lines.length ? html`<ul class="p-lines">${lines}</ul>` : html`<p class="dim p-none">No line per note came with it.</p>`}
      ${missing.length ? html`<p class="dim p-none">No line for ${missing.join(", ")}.</p>` : ""}
    </div>`;
  }));
}

async function onProposalClick(e) {
  const button = e.target.closest("button[data-act]");
  if (!button) return;
  const box = button.closest(".proposal");
  const proposal = (ctx.state.proposals || []).find((p) => p.id === box.dataset.id);
  if (!proposal) return;
  const act = button.dataset.act;
  if (act === "ab") {
    const on = !(ctx.state.ab.on && ctx.state.ab.version === proposal.version);
    abWith(proposal.version, on);
    if (on && !ctx.player.playing) await ctx.play();
    return;
  }
  try {
    const wasA = ctx.state.ab.version === proposal.version;
    const doc = await api.decideProposal(proposal.id, act === "keep");
    if (doc.stale) return;
    if (wasA) {
      ctx.state.ab.on = false;
      ctx.state.ab.version = null;
    }
    if (act === "keep") {
      ctx.state.ab.on = false;
      ctx.show(doc);
      ctx.status("Kept the proposal and resolved its notes");
    } else {
      applyState(doc);
      ctx.status(proposal.status === "invalid" ? "dismissed" : "Discarded proposal");
      if (wasA) ctx.refreshAudio();
    }
  } catch (err) {
    ctx.status(err.message, "error");
  }
}

// ----- polling: what Synth propose added ---------------------------------------------------------

// The poll asks every POLL_MS while the studio is on screen and the tab visible (the revision only:
// {unchanged: true} when nothing changed); a hidden tab stops it, showing the tab again polls at once.
let pollTimer = 0;
let polling = false;

function schedulePoll() {
  clearTimeout(pollTimer);
  if (!document.hidden) pollTimer = setTimeout(pollAndNext, POLL_MS);
}

async function pollAndNext() {
  await poll();
  schedulePoll();
}

function pollNow() {
  clearTimeout(pollTimer);
  pollAndNext();
}

async function poll() {
  if (polling || document.hidden || !ctx.isShown() || !ctx.state.session) return;
  polling = true;
  try {
    const doc = await api.poll(ctx.state.revision);
    if (!ctx.isShown() || ctx.state.typing || doc.unchanged || doc.stale || doc.session?.id !== ctx.state.session?.id || (doc.revision ?? 0) <= (ctx.state.revision ?? -1)) return;
    applyState(doc);
    const made = (doc.proposals || []).filter((p) => (doc.made || []).includes(p.id));
    const fresh = made.find((p) => p.status === "pending");
    if (fresh) ctx.status("An agent proposed a change. Compare it with A/B, then keep or discard it.");
    else if (made.length) ctx.status("an agent's proposal has problems: see above the tracks", "error");
  } catch {
    // the next poll tries again
  } finally {
    polling = false;
  }
}

// Both a local cleanup and a poll after cleanup in another tab can remove the version playing as A.
export function applyState(doc) {
  if (!doc?.session || doc.stale || doc.revision < ctx.state.revision) return;
  const { ab } = ctx.state;
  const before = ctx.playingVersion();
  if (ab.version !== null && !doc.session.versions.some((v) => v.number === ab.version)) {
    ab.on = false;
    ab.version = null;
  }
  if (doc.score && doc.score.version !== ctx.state.score?.version) {
    ctx.show(doc);
    return;
  }
  ctx.state.session = doc.session;
  $("studio-project").textContent = doc.session.title;
  setNotes(doc);
  showVersions();
  showNotes();
  if (before !== ctx.playingVersion()) ctx.refreshAudio();
}

// ----- wiring ------------------------------------------------------------------------------------

export function initNotes(context) {
  ctx = context;
  ctx.state.notes = [];
  ctx.state.proposals = [];
  ctx.state.revision = 0;
  ctx.onAB = drawProposals;
  $("note-lane").addEventListener("click", (e) => {
    const pinEl = e.target.closest(".pin");
    if (pinEl?.dataset.id) {
      const note = notes().find((n) => n.id === pinEl.dataset.id);
      if (note) {
        showTab("notes");
        highlight(note.id);
        openEditor(note.id, note.at.seconds);
      }
      return;
    }
    if (pinEl) return;
    const box = $("note-lane").getBoundingClientRect();
    pinNote(((e.clientX - box.left) / box.width) * (ctx.outline()?.seconds || 0));
  });
  $("add-note").addEventListener("click", () => pinNote());
  $("note-editor").addEventListener("click", (e) => {
    const act = e.target.closest("button[data-act]")?.dataset.act;
    if (act === "close") closeEditor();
    else if (act === "save") saveEditor();
    else if (act && editor?.id) noteAction(editor.id, act);
  });
  $("note-editor").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      saveEditor();
    } else if (e.key === "Escape") {
      e.preventDefault();
      closeEditor();
    }
    e.stopPropagation();
  });
  $("note-list").addEventListener("click", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    const id = e.target.closest(".note")?.dataset.id;
    if (act && id) noteAction(id, act);
  });
  $("tab-yaml").addEventListener("click", () => showTab("yaml"));
  $("tab-notes").addEventListener("click", () => showTab("notes"));
  $("ask").addEventListener("click", ask);
  $("handoff").addEventListener("click", onHandoffClick);
  $("proposal-bar").addEventListener("click", onProposalClick);
  showTab(ctx.storage(TAB_KEY) === "notes" ? "notes" : "yaml");
  document.addEventListener("visibilitychange", () => (document.hidden ? clearTimeout(pollTimer) : pollNow()));
  schedulePoll();
}
