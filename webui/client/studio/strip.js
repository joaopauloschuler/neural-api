// The song strip: key, tempo and seed edited in place, the chord progression
// as Roman numerals with each chord's name (the chord playing lit), for the selected section
// or the one playing: its own progression when it has one, else the score's. Clicking the
// chords edits them as text, with the names shown live while typing. Chords that were not saved
// wait in `keptChords`, with their problem and Revert beside the saved ones.

import { api } from "./api.js";
import { html } from "./dom.js";
import { editText, isTextTyped, problemText } from "./text-edit.js";
import { firstPlaced, followSection, missingNotice, placeKept, refuse } from "./timeline.js";

const TONICS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const MODES = ["major", "minor", "dorian", "phrygian", "lydian", "mixolydian"];

let ctx = null;
let shownSection = null; // the section whose chords the strip shows
let editor = null;       // the open chords field, as editText returns it
const keptChords = new Map(); // chordsKey → typed chords not saved, as placeKept has them; readSection null: the shared ones

export function initStrip(context) {
  ctx = context;
  const song = document.getElementById("song-toggle");
  song.addEventListener("click", () => song.setAttribute("aria-expanded", String(song.getAttribute("aria-expanded") !== "true")));
  const tonic = document.getElementById("f-tonic");
  const mode = document.getElementById("f-mode");
  tonic.replaceChildren(...TONICS.map((t) => new Option(t)));
  mode.replaceChildren(...MODES.map((m) => new Option(m)));
  const setKey = () => commitField(`key ${tonic.value} ${mode.value}`, "key", `${tonic.value} ${mode.value}`);
  tonic.addEventListener("change", setKey);
  mode.addEventListener("change", setKey);
  for (const [id, path, low, high] of [["f-tempo", "tempo", 40, 240], ["f-seed", "seed", 0, 2 ** 31 - 1]]) {
    const input = document.getElementById(id);
    input.addEventListener("change", () => {
      const value = Number(input.value);
      if (input.value.trim() === "" || !Number.isFinite(value) || value < low || value > high || (path === "seed" && !Number.isInteger(value))) {
        ctx.problem(`${path}: ${path === "seed" ? "a whole number" : "a number"} from ${low} to ${high}`);
        showFacts();
        return;
      }
      commitField(`${path} ${value}`, path, value);
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") input.blur();
    });
  }
  const chords = document.getElementById("chords");
  chords.addEventListener("click", editChords);
  chords.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      editChords();
    }
  });
  const revert = document.getElementById("chords-revert");
  revert.addEventListener("mousedown", (e) => e.preventDefault()); // leaving the field would save its text first
  revert.addEventListener("click", revertChords);
}

function commitField(label, path, value) {
  ctx.commit([{ op: "set", path, value }], label).then((r) => {
    if (!r.ok) ctx.whenReleased("facts", showFacts);
  });
}

export function showFacts() {
  const outline = ctx.outline();
  const tonic = document.getElementById("f-tonic");
  const mode = document.getElementById("f-mode");
  for (const el of [tonic, mode, document.getElementById("f-tempo"), document.getElementById("f-seed")]) el.disabled = !outline;
  document.getElementById("f-time").textContent = outline ? outline.time : "–";
  document.getElementById("f-bars").textContent = outline ? `${outline.bars} · ${ctx.clock(outline.seconds)}` : "–";
  document.getElementById("song-summary").textContent = outline ? `${outline.key} · ${outline.tempo} BPM · ${outline.bars} bars` : "";
  showChords(ctx.chordSection(), true);
  if (!outline) return;
  const [t, m] = outline.key.split(" ");
  if (![...tonic.options].some((o) => o.value === t)) tonic.append(new Option(t));
  tonic.value = t;
  mode.value = m;
  const tempo = document.getElementById("f-tempo");
  if (document.activeElement !== tempo) tempo.value = String(outline.tempo);
  const seed = document.getElementById("f-seed");
  if (document.activeElement !== seed) seed.value = String(outline.seed);
}

// ----- the chords ------------------------------------------------------------------------------

const chordsKey = (sectionName) => `${ctx.state.session.id}:${sectionName ?? ""}`;

// The section whose own chords the strip shows, or null: the shared ones. Typed chords that were not
// saved stay reachable when the section, or every section, has changed to the other kind.
function ownSection(section) {
  if (!section) return null;
  if (keptChords.has(chordsKey(section.name))) return section;
  const isSharedStranded = keptChords.has(chordsKey(null)) && ctx.outline().sections.every((s) => s.own_progression);
  return section.own_progression && !isSharedStranded ? section : null;
}

// The progression that plays in `section`, or the shared one while the strip shows that.
function progressionOf(section) {
  return (section?.own_progression && !ownSection(section) ? null : section?.progression) || ctx.outline()?.progression || null;
}

// The text of the shared chords (`name` null) or of a section's own ones; null once their place is gone.
function savedChords(name) {
  const outline = ctx.outline();
  if (!outline) return null;
  if (name === null) return outline.progression?.text || "";
  const section = outline.sections.find((s) => s.name === name);
  return section ? (section.own_progression && section.progression?.text) || "" : null;
}

// Whether any typed chords are not in the score: not saved, or still in the open field.
export function hasTypedChords() {
  return keptChords.size > 0 || Boolean(editor && isTextTyped(document.getElementById("chords-input")));
}

// Why the draft lacks typed chords, as a sentence; "" when it lacks none.
export function keptChordsMessage() {
  placeKeptChords();
  const kept = firstPlaced(keptChords);
  if (!kept) return "";
  return `The ${kept.section ? `chords of ${kept.section}` : "shared chords"} have a problem: fix or revert them first.`;
}

// Says once that typed chords wait for their section to return; "" when there is nothing new to say.
export function missingChordsNotice() {
  placeKeptChords();
  return missingNotice(keptChords, ({ section }) => `The chords typed for ${section} are kept. They show again when ${section} is back.`);
}

// Move typed chords to the place their section has now, and forget those the score has: their save's reply was lost.
function placeKeptChords() {
  placeKept(keptChords, ({ section }) => chordsKey(section));
  if (editor) return; // the open field settles its own text
  for (const [key, { text, section, isMissing }] of keptChords) {
    if (!isMissing && text === savedChords(section)?.trim()) keptChords.delete(key);
  }
}

function chips(progression) {
  if (!progression) return html`<span class="dim">no chords (drums only) — click to add a progression</span>`;
  return progression.chords
    .map((c, i) => html`<span class="chord" data-i="${i}" title="${c.symbol}"><b>${c.numeral}</b><small>${c.name}</small></span>`);
}

function showHint(text, isError = false) {
  const hint = document.getElementById("chords-hint");
  hint.textContent = text;
  hint.classList.toggle("error", isError);
}

// Show the chords of `section` (when it changed, or `force`).
function showChords(section, force = false) {
  if (editor || (!force && section?.name === shownSection)) return;
  shownSection = section?.name ?? null;
  placeKeptChords();
  const outline = ctx.outline();
  const label = document.getElementById("chords-label");
  const box = document.getElementById("chords");
  const own = ownSection(section);
  const kept = outline && keptChords.get(chordsKey(own?.name));
  const revert = document.getElementById("chords-revert");
  if (!kept && document.activeElement === revert) box.focus();
  revert.hidden = !kept;
  if (!outline) {
    box.replaceChildren();
    label.textContent = "Chords";
    showHint("");
    return;
  }
  const scope = own ? `${own.name} only` : "shared score";
  label.replaceChildren(html`Chords <span class="sec-tag">${scope}</span>`);
  document.getElementById("chords-input").setAttribute("aria-label", `Chords for ${scope}`);
  box.replaceChildren(...[chips(progressionOf(section))].flat());
  box.classList.toggle("own", Boolean(own));
  if (kept) showHint(`Not saved: ${problemText(kept.problem)}`, true);
  else showHint(own ? "Click a chord to edit this section" : "Edits affect all sections that use the score’s chords");
}

// Light the chord playing at moment `seconds` of `section`.
export function tickChords(section, seconds) {
  showChords(section);
  if (editor || !section) return;
  const progression = progressionOf(section);
  if (!progression) return;
  let into = seconds - section.start;
  let slot = 0;
  for (const length of section.chord_seconds) {
    if (into < length) break;
    into -= length;
    slot += 1;
  }
  const playingHere = seconds >= section.start && seconds < section.start + section.bars * ctx.outline().bar_seconds;
  const now = playingHere ? slot % progression.chords.length : -1;
  for (const chip of document.getElementById("chords").children) chip.classList.toggle("now", Number(chip.dataset.i) === now);
}

function revertChords() {
  if (editor) editor.discard();
  else {
    keptChords.delete(chordsKey(ownSection(ctx.chordSection())?.name));
    showChords(ctx.chordSection(), true);
  }
  document.getElementById("chords").focus();
}

function editChords() {
  const outline = ctx.outline();
  if (!outline || editor) return;
  const section = ctx.chordSection();
  const own = ownSection(section);
  const readSection = own ? followSection(own.name) : null;
  const box = document.getElementById("chords");
  const input = document.getElementById("chords-input");
  const revert = document.getElementById("chords-revert");
  const baseHint = progressionOf(section)?.written === "voicings"
    ? "typing replaces the written voicings (notes, bass) with plain chords"
    : "Roman numerals of the key (i VI III VII) or chord names (Am F C G)";
  const sectionName = () => readSection?.().name ?? null;
  const key = () => (readSection && !sectionName() ? null : chordsKey(sectionName())); // null once the section is gone
  // Send the chords to the place they have in the score now.
  const send = (text, request) => {
    const { data, name, refused } = readSection?.() ?? {};
    if (refused) return refused;
    const path = readSection ? `sections[${data.sections.findIndex((s) => s.name === name)}].progression` : "progression";
    return request(text ? [{ op: "set", path, value: text }] : [{ op: "delete", path }], name);
  };
  box.hidden = true;
  input.hidden = false;
  input.removeAttribute("aria-invalid");
  showHint(baseHint);
  editor = editText(ctx, input, {
    saved: () => (key() ? savedChords(sectionName()) : null),
    kept: () => keptChords.get(key()) ?? null,
    keep: (text, problem) => {
      keptChords.set(key(), { text, problem, session: ctx.state.session.id, section: sectionName(), readSection });
      revert.hidden = false;
      ctx.status("The chords were not saved. Fix them or choose Revert.", "error");
    },
    forget: () => {
      revert.hidden = true;
      return keptChords.delete(key());
    },
    check: async (text) => send(text, (ops) => ctx.check(ops)),
    save: (text, beforeShow) => ctx.commitWith((version) =>
      send(text, (ops, name) => api.edit(version, ops, `${name ? `${name}: ` : ""}chords ${text}`)), beforeShow),
    showProblem: (r) => {
      input.setAttribute("aria-invalid", String(!r.ok));
      if (!r.ok) return showHint(problemText(r), true);
      const s = r.outline.sections.find((other) => other.name === sectionName()) ?? r.outline.sections[0];
      const p = (readSection ? null : r.outline.progression) || s?.progression;
      showHint(p ? `→ ${p.chords.map((c) => c.name).join("  ")}` : baseHint);
    },
    close: () => {
      const hadFocus = document.activeElement === input;
      editor = null;
      input.hidden = true;
      box.hidden = false;
      showChords(ctx.chordSection(), true);
      if (hadFocus) box.focus();
    },
  });
}
