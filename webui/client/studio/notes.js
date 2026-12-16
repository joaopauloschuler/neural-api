// Listening notes. While listening (playing or paused), a click on the notes lane under the
// timeline, the "+ note" button or the N key pins a short note at that moment: the server records
// its bar, beat, section and the version heard, and places it again in every version (the same bar
// of its section). Notes show as pins on the lane and in the Notes tab (edit, resolve, delete;
// click to play from a little before). A note's words are the user's: they go in as text only
// (dom.js html). "Ask an agent", its proposals and the poll for them come with task S16.

import { api } from "./api.js";
import { html } from "./dom.js";
import { showVersions } from "./versions.js";

const $ = (id) => document.getElementById(id);
const LEAD_SECONDS = 1.5;   // a note plays from this long before its moment
const MAX_CHARS = 500;      // notes.py MAX_NOTE_CHARS (the server refuses more)
const TAB_KEY = "webui.synth.studio.tab";

let ctx = null;
let editor = null;          // the note being written or edited: {id: null | "n3", seconds, version, saving}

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

// Take the notes and revision of a server answer (every session state carries them).
export function setNotes(doc) {
  if (!doc) return;
  if (Array.isArray(doc.notes)) {
    ctx.state.notes = doc.notes;
    ctx.state.notesProblem = doc.notes_problem || ""; // notes.json could not be read: why, as text
  }
  if (typeof doc.revision === "number") ctx.state.revision = doc.revision;
}

export function showNotes() {
  drawPins();
  drawList();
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
  const made = note ? ` · made on v${note.version}` : ` · v${playing ?? "–"}`;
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
  const words = { pending: `proposed in v${a.version}`, kept: `kept in v${a.version}`, discarded: "discarded" }[a.status] || a.status;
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
        <div class="n-where"><i class="dot"></i>${n.id} · ${placeText(n.at)} <span class="dim">· made on v${n.version}</span></div>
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

// A session state from the server: the same version stays shown (only the version list and
// notes change); another current version is shown and rendered.
function applyState(doc) {
  if (!doc?.session || doc.stale) return;
  if (doc.score && doc.score.version !== ctx.state.score?.version) {
    ctx.show(doc);
    ctx.refreshAudio();
    return;
  }
  ctx.state.session = doc.session;
  setNotes(doc);
  showVersions();
  showNotes();
}

// ----- wiring ------------------------------------------------------------------------------------

export function initNotes(context) {
  ctx = context;
  ctx.state.notes = [];
  ctx.state.revision = 0;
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
  showTab(ctx.storage(TAB_KEY) === "notes" ? "notes" : "yaml");
}
