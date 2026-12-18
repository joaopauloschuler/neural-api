// The song strip: key, tempo and seed edited in place, the chord progression
// as Roman numerals with each chord's name (the chord playing lit), for the selected section
// or the one playing: its own progression when it has one, else the score's. Clicking the
// chords edits them as text, with the names shown live while typing.

import { html } from "./dom.js";

const TONICS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const MODES = ["major", "minor", "dorian", "phrygian", "lydian", "mixolydian"];

let ctx = null;
let shownSection = null; // the section whose chords the strip shows
let editing = false;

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
}

function commitField(label, path, value) {
  ctx.commit([{ op: "set", path, value }], label).then((r) => {
    if (!r.ok) showFacts();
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

function progressionOf(section) {
  const outline = ctx.outline();
  if (section?.progression) return section.progression;
  return outline?.progression || null;
}

function chips(progression) {
  if (!progression) return html`<span class="dim">no chords (drums only) — click to add a progression</span>`;
  return progression.chords
    .map((c, i) => html`<span class="chord" data-i="${i}" title="${c.symbol}"><b>${c.numeral}</b><small>${c.name}</small></span>`);
}

// Show the chords of `section` (when it changed, or `force`).
function showChords(section, force = false) {
  if (editing || (!force && section?.name === shownSection)) return;
  shownSection = section?.name ?? null;
  const outline = ctx.outline();
  const label = document.getElementById("chords-label");
  const hint = document.getElementById("chords-hint");
  const box = document.getElementById("chords");
  if (!outline) {
    box.replaceChildren();
    label.textContent = "Chords";
    hint.textContent = "";
    return;
  }
  const own = Boolean(section?.own_progression);
  const scope = own ? `${section.name} only` : "shared score";
  label.replaceChildren(html`Chords <span class="sec-tag">${scope}</span>`);
  document.getElementById("chords-input").setAttribute("aria-label", `Chords for ${scope}`);
  box.replaceChildren(...[chips(progressionOf(section))].flat());
  box.classList.toggle("own", own);
  hint.textContent = own ? "Click a chord to edit this section" : "Edits affect all sections that use the score’s chords";
  hint.classList.remove("error");
}

// Light the chord playing at moment `seconds` of `section`.
export function tickChords(section, seconds) {
  showChords(section);
  if (editing || !section) return;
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

function editChords() {
  const outline = ctx.outline();
  if (!outline || editing) return;
  const section = ctx.chordSection();
  const own = Boolean(section?.own_progression);
  const index = outline.sections.indexOf(section);
  const path = own && outline.sections_written ? `sections[${index}].progression` : "progression";
  const progression = progressionOf(section);
  const box = document.getElementById("chords");
  const input = document.getElementById("chords-input");
  const hint = document.getElementById("chords-hint");
  editing = true;
  box.hidden = true;
  input.hidden = false;
  input.removeAttribute("aria-invalid");
  input.value = progression?.text || "";
  input.focus();
  const voicings = progression?.written === "voicings";
  const baseHint = voicings ? "typing replaces the written voicings (notes, bass) with plain chords" : "Roman numerals of the key (i VI III VII) or chord names (Am F C G)";
  hint.textContent = baseHint;
  let done = false;
  let valid = true;
  let timer = 0;
  let check = Promise.resolve();
  const ops = () => (input.value.trim() ? [{ op: "set", path, value: input.value.trim() }] : [{ op: "delete", path }]);
  const preview = (r) => {
    if (done) return;
    valid = r.ok;
    input.setAttribute("aria-invalid", String(!r.ok));
    hint.classList.toggle("error", !r.ok);
    if (!r.ok) {
      const p = r.problems[0];
      hint.textContent = `${p.where ? p.where + ": " : ""}${p.message}`;
      return;
    }
    const s = r.outline.sections[index] ?? r.outline.sections[0];
    const p = (own ? s?.progression : r.outline.progression) || s?.progression;
    hint.textContent = p ? `→ ${p.chords.map((c) => c.name).join("  ")}` : baseHint;
  };
  const onInput = () => {
    valid = true;
    clearTimeout(timer);
    const text = input.value;
    timer = setTimeout(() => {
      check = ctx.check(ops()).then((r) => { if (text === input.value) preview(r); });
    }, 200);
  };
  const finish = async (keep) => {
    if (done) return;
    done = true;
    clearTimeout(timer);
    if (keep && input.value.trim() !== (progression?.text || "")) {
      const r = await ctx.commit(ops(), own ? `${section.name}: chords ${input.value.trim()}` : `chords ${input.value.trim()}`);
      if (!r.ok && document.activeElement === input) {
        done = false;
        preview(r);
        return;
      }
    }
    input.removeEventListener("input", onInput);
    input.removeEventListener("keydown", onKey);
    input.removeEventListener("blur", onBlur);
    const returnFocus = document.activeElement === input;
    input.hidden = true;
    box.hidden = false;
    editing = false;
    showChords(ctx.chordSection(), true);
    if (returnFocus) box.focus();
  };
  const onKey = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      check.then(() => finish(true));
    } else if (e.key === "Escape") {
      e.preventDefault();
      finish(false);
    }
  };
  const onBlur = () => {
    if (done) return;
    if (!valid) ctx.status("the chords were not kept (they have a problem); the last good ones play", "error");
    finish(valid);
  };
  input.addEventListener("input", onInput);
  input.addEventListener("keydown", onKey);
  input.addEventListener("blur", onBlur);
}
