// Listening notes. While listening (playing or paused), a click on the notes lane under the
// timeline, the "+ note" button or the N key pins a short note at that moment: the server records
// its bar, beat, section and the version heard, and places it again in every version (the same bar
// of its section). Notes show as pins on the lane and in the Notes tab (edit, resolve, delete;
// click to play from a little before). A note's words are the user's: they go in as text only
// (dom.js html). "Prepare prompt" writes a hand-off into the session folder. Users can copy the
// prompt or ask a local Chat model. Both replies wait for "Review proposal". Studio also polls for
// `Synth propose` replies. A proposal is a new version to A/B against the current one, then keep or
// discard. Replies, prompts and lines are shown as text only.

import { api } from "./api.js";
import { html } from "./dom.js";
import { abWith, showVersions, versionName } from "./versions.js";

const $ = (id) => document.getElementById(id);
const LEAD_SECONDS = 1.5;   // a note plays from this long before its moment
const MAX_CHARS = 500;      // notes.py MAX_NOTE_CHARS (the server refuses more)
const MAX_SAVED_REPLY = 250000; // the server's 200,000-character score plus text for the notes
const TAB_KEY = "webui.synth.studio.tab";
const POLL_MS = 1500;       // how often the page asks whether Synth propose added a proposal

let ctx = null;
let editor = null;          // the note being written or edited: {id: null | "n3", seconds, version, saving}
let agent = null;           // the open project's prompt, exchange and pending operation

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
  if (agent?.session !== ctx.state.session.id) resetAgent(ctx.state.session.id);
  $("ask-notes").textContent = noteCount(count);
  updateAgent();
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
  updateLocal();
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
  const returnToAgent = editor?.fromAgent && !$("studio-agent-panel").hidden;
  editor = null;
  updateLocal();
  // focus leaves the editor for the page, so Space plays / pauses again at once
  if ($("note-editor").contains(document.activeElement)) document.activeElement.blur();
  $("note-editor").hidden = true;
  drawPins();
  if (returnToAgent) $("ask-note").focus();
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
  $("tab-yaml").tabIndex = notesTab ? -1 : 0;
  $("tab-notes").tabIndex = notesTab ? 0 : -1;
  $("yaml-panel").classList.toggle("on-notes", notesTab);
  $("notes-panel").hidden = !notesTab;
  ctx.showPane?.(name);
  ctx.storage(TAB_KEY, name);
}

// ----- Ask an AI agent ---------------------------------------------------------------------------

const noteCount = (n) => `${n} open note${n === 1 ? "" : "s"}`;

function agentStatus(text, error = false) {
  $("ask-status").textContent = text;
  $("ask-status").classList.toggle("text-danger", error);
}

function setPanel(open) {
  $("studio-agent-panel").hidden = !open;
  for (const id of ["studio-agent", "notes-agent"]) $(id).setAttribute("aria-expanded", String(open));
}

// Autosave may have a pending edit even when the displayed version still matches the prompt.
function currentKey() {
  const { session, score } = ctx.state;
  const { request } = agent;
  if (!request || agent.busy || editor || ctx.hasPendingEdits() || $("studio-agent-panel").hidden || !ctx.isShown() ||
      request.session !== session.id || session.id !== agent.session || agent.requestRevision !== session.revision ||
      request.base !== score?.version || request.base !== session.current) return null;
  return `${session.id}/${request.id}/${request.base}/${session.revision}`;
}

function updateLocal() {
  if (agent?.request) agent.exchange.setLocalEnabled(Boolean(currentKey()));
}

// A new project gets new fields, so a late clipboard callback cannot select the next project's prompt.
function resetAgent(session) {
  setPanel(false);
  agent?.exchange.dispose();
  agentStatus("");
  $("handoff").querySelector("details").open = false;
  $("reply-storage").textContent = "";
  const exchange = window.webui.createAgentExchange(rememberReply, currentKey);
  exchange.reply.placeholder = "Paste the whole reply, including the JSON score or edits and any lines for your notes.";
  exchange.reply.setAttribute("aria-describedby", "reply-hint ask-status");
  $("studio-agent-fields").replaceChildren(exchange.element);
  agent = { session, key: `webui.synth.studio.reply.${session}`, exchange, request: null, replyTo: null, busy: false };
  try {
    const saved = JSON.parse(sessionStorage.getItem(agent.key));
    if (typeof saved?.text === "string" && saved.text.trim() && typeof saved.request === "string") {
      exchange.reply.value = saved.text;
      agent.replyTo = saved.request;
    }
  } catch {
    // Storage can be unavailable. Editing still works in the open project.
  }
}

function rememberReply(text) {
  agentStatus("");
  if (!text.trim()) text = "";
  agent.replyTo = text ? agent.replyTo || agent.request?.id : null;
  try {
    if (!text || text.length > MAX_SAVED_REPLY) sessionStorage.removeItem(agent.key);
    else sessionStorage.setItem(agent.key, JSON.stringify({ request: agent.replyTo, text }));
    $("reply-storage").textContent = text.length > MAX_SAVED_REPLY ? "Copy this long reply before leaving the project." : "";
  } catch {
    $("reply-storage").textContent = text ? "Browser storage unavailable. Copy your reply before leaving this project." : "";
  }
  updateAgent();
}

function updateAgent() {
  const { request, replyTo, busy, exchange } = agent;
  const hasReply = Boolean(exchange.reply.value.trim());
  const stale = request && request.base !== ctx.state.score?.version;
  // A note save or a history action can advance the revision before polling sees a replacement prompt.
  if (!busy && request && !stale && agent.requestRevision !== ctx.state.session.revision && !$("studio-agent-panel").hidden) {
    refreshHandoff();
    return;
  }
  const wrongPrompt = replyTo && replyTo !== request?.id;
  $("ask").disabled = busy || hasReply || !ctx.outline();
  $("ask").textContent = request ? "Prepare new prompt" : "Prepare prompt";
  $("ask-note").disabled = busy || $("add-note").disabled;
  $("handoff").hidden = !request;
  $("studio-exchange").hidden = !request && (!replyTo || busy);
  updateLocal();
  $("paste-make").disabled = busy || !hasReply || !request || wrongPrompt || stale;
  const hint = wrongPrompt && !busy ? "This reply belongs to another prompt. Copy it, then clear the field to continue."
    : stale ? `The draft changed. Return to “${versionName(request.base)}” in History or ${hasReply ? "clear the reply and " : ""}prepare a new prompt.`
    : hasReply ? "Review or clear this reply before preparing another prompt." : "";
  window.webui.setTextIfChanged($("reply-hint"), hint);
  if (!request) return;
  const answered = ctx.state.proposals.some((p) => p.request === request.id);
  const summary = [`Prompt for v${request.base} (${versionName(request.base)})`, noteCount(request.notes.length),
    request.check ? "audio check" : "no audio check", request.diff ? "last change" : "", answered ? "answered" : ""];
  window.webui.setTextIfChanged($("handoff-summary"), summary.filter(Boolean).join(" · "));
}

function showHandoff(answer, revision = answer?.revision) {
  agent.requestRevision = revision;
  agent.request = answer?.request ?? null;
  agent.exchange.setPrompt(answer?.prompt || "");
  const preview = window.webui.field(agent.exchange.element, "prompt");
  preview.setSelectionRange(0, 0);
  preview.scrollTop = 0;
  $("handoff-command").textContent = answer ? `Synth propose "${answer.folder}" --reply reply.txt` : "";
}

async function loadHandoff(owner) {
  const revision = ctx.state.session.revision;
  const found = await api.lastHandoff();
  if (owner === agent) showHandoff(found?.request.session === owner.session ? found : null, revision);
}

// Reading the latest saved prompt never replaces request.json or the text the user is editing.
function openAgent(opener = $("studio-agent")) {
  agent.opener = opener;
  setPanel(true);
  $("ask-title").focus({ preventScroll: true });
  ctx.scrollBelowTransport($("studio-agent-panel"));
  return refreshHandoff();
}

async function refreshHandoff() {
  if (agent.busy) return;
  const owner = agent;
  const previous = owner.request?.id;
  owner.busy = true;
  agentStatus("Checking for a saved prompt…");
  updateAgent();
  try {
    await loadHandoff(owner);
    if (owner === agent) {
      const replaced = previous && owner.request && previous !== owner.request.id;
      agentStatus(replaced ? "Another prompt replaced this one. Check the preview before asking." : "");
    }
  } catch (err) {
    if (owner === agent) {
      showHandoff(null);
      agentStatus(err.message, true);
    }
  } finally {
    owner.busy = false;
    if (owner === agent) updateAgent();
  }
}

function closeAgent() {
  setPanel(false);
  agent.exchange.stopLocal();
  (agent.opener.offsetWidth ? agent.opener : $("studio-agent")).focus();
}

// Flush autosave before joining the edit queue. A later edit must wait for Keep to select its version.
async function agentAction(progress, perform) {
  const owner = agent;
  if (owner.busy || !ctx.isShown()) return;
  owner.busy = true;
  owner.exchange.reply.readOnly = true;
  updateAgent();
  const status = (text, error = false) => {
    if ($("studio-agent-panel").hidden) ctx.status(text, error ? "error" : "");
    else agentStatus(text, error);
  };
  status(progress);
  try {
    const version = await ctx.finishDraft();
    if (owner !== agent || !ctx.isShown()) return;
    const failure = await ctx.serial(() => {
      if (owner !== agent || !ctx.isShown()) return;
      const { session, score, revision, typing } = ctx.state;
      // Starring or renaming a version can update the session before polling brings in the new score.
      const newerSession = session.revision > revision;
      if (typing || version !== score.version || (newerSession && version !== session.current)) {
        return new Error("The draft changed. Review it and try again.");
      }
      // Return the error so the next edit or navigation can still wait on the queue.
      return perform(version, newerSession ? session.revision : revision).catch((err) => err);
    });
    if (failure) throw failure;
  } catch (err) {
    if (owner !== agent || !ctx.isShown()) return;
    const first = err.problems?.[0];
    const message = err.code === "project_changed" ? "The project changed. Review the current draft and try again." : err.message;
    status(first ? [message, first.where, first.message].filter(Boolean).join(" ") : message, true);
    if (err.code === "project_changed") pollNow();
    if (err.code === "request_changed" || err.code === "project_changed") {
      await loadHandoff(owner).catch(() => {
        if (owner === agent) showHandoff(null);
      });
    }
  } finally {
    owner.busy = false;
    owner.exchange.reply.readOnly = false;
    if (owner === agent) updateAgent();
  }
}

function ask() {
  return agentAction("Preparing prompt…", async (version, revision) => {
    const answer = await api.ask(version, revision);
    if (answer.request.session !== agent.session) return;
    if (answer.revision > (ctx.state.session.revision ?? 0)) ctx.state.session.revision = answer.revision;
    showHandoff(answer);
    updateAgent();
    agentStatus("");
    if (ctx.isShown() && !$("studio-agent-panel").hidden) {
      window.webui.field(agent.exchange.element, "prompt").focus();
    }
  });
}

function pasteReply() {
  const { exchange, request } = agent;
  const reply = exchange.reply.value;
  return agentAction("Reading reply…", async (version, revision) => {
    if (request.base !== version) throw new Error("The draft changed. Prepare a new prompt.");
    const doc = await api.pasteReply(reply, request.id, revision);
    if (doc.stale) return;
    agent.requestRevision = doc.revision;
    applyState(doc);
    if (exchange.reply.value === reply) {
      exchange.reply.value = "";
      rememberReply("");
    }
    ctx.status("Compare the proposal with A/B, then keep or discard it.");
    if (!ctx.isShown() || $("studio-agent-panel").hidden) return;
    const proposal = Array.from($("proposal-bar").children).find((row) => row.dataset.id === doc.proposal);
    if (proposal) {
      proposal.querySelector("button").focus({ preventScroll: true });
      ctx.scrollBelowTransport(proposal);
    }
  });
}

// ----- proposals ---------------------------------------------------------------------------------

function sourceWords(p) {
  const via = { propose: "through Synth propose", paste: "from the reply field" }[p.source] || p.source;
  return p.agent ? `${via} (${p.agent})` : via;
}

function changedBase(proposal, version) {
  return proposal.base !== version && proposal.version !== version;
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
    const outdated = changedBase(p, ctx.state.score.version);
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
        <button type="button" class="btn small primary" data-act="keep" disabled="${outdated}">Keep proposal</button>
        <button type="button" class="btn small danger" data-act="discard">Discard</button></div>
      ${outdated && html`<p class="p-none">The draft changed. Return to “${versionName(p.base)}” in History before keeping this proposal, or ask again about the current draft.</p>`}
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
  return agentAction(act === "keep" ? "Keeping proposal…" : "Discarding proposal…", async (version, revision) => {
    if (act === "keep" && changedBase(proposal, version)) throw new Error("The draft changed. Review it before keeping a proposal.");
    const doc = await api.decideProposal(proposal.id, act === "keep", revision);
    if (doc.stale || doc.revision < ctx.state.revision) return;
    const wasA = ctx.state.ab.version === proposal.version;
    agentStatus("");
    if (wasA) {
      ctx.state.ab.on = false;
      ctx.state.ab.version = null;
    }
    if (act === "keep") {
      ctx.state.ab.on = false;
      ctx.state.variation = null;
      ctx.show(doc);
      ctx.status("Kept the proposal and resolved its notes");
    } else {
      applyState(doc);
      ctx.status(proposal.status === "invalid" ? "dismissed" : "Discarded proposal");
      if (wasA) ctx.refreshAudio();
    }
  });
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
  ctx.onDraftState = updateLocal;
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
  ctx.openAgent = openAgent;
  document.addEventListener("webui:route", () => setPanel(false));
  $("library-dialog").addEventListener("close", updateLocal);
  for (const id of ["studio-agent", "notes-agent"]) {
    $(id).addEventListener("click", () => openAgent($(id)));
  }
  $("ask-close").addEventListener("click", closeAgent);
  $("studio-agent-panel").addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeAgent();
    }
  });
  $("ask-note").addEventListener("click", () => {
    pinNote();
    if (editor) editor.fromAgent = true;
  });
  $("ask").addEventListener("click", ask);
  $("paste-make").addEventListener("click", pasteReply);
  $("proposal-bar").addEventListener("click", onProposalClick);
  showTab(ctx.storage(TAB_KEY) === "notes" ? "notes" : "yaml");
  document.addEventListener("visibilitychange", () => (document.hidden ? clearTimeout(pollTimer) : pollNow()));
  schedulePoll();
}
