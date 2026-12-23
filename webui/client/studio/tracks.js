// The track list: per track a level meter, mute / solo (what plays, not the score), a volume bar
// and a pan knob (they edit the score), the steps text edited in place with its problems shown
// under it, duplicate, delete; [+ track] with an instrument picker.

import { api } from "./api.js";
import { html } from "./dom.js";
import { forgetRowSteps, isSavingSteps, keepRowSteps, keptRowSteps, showInspector } from "./inspector.js";
import { readSteps } from "./stepgrid.js";
import { copyName, refuse } from "./timeline.js";

const VOLUME_LOW = -30;  // dB at the bar's left end
const VOLUME_HIGH = 6;   // dB at its right end
const PAN_STEP = 0.05;

let ctx = null;
const meters = new Map(); // track name → shown level (0..1), smoothed

export function initTracks(context) {
  ctx = context;
  const list = document.getElementById("tracks");
  list.addEventListener("click", onClick);
  list.addEventListener("keydown", onKey);
  list.addEventListener("pointerdown", onPointerDown);
  list.addEventListener("dblclick", (e) => {
    const pan = e.target.closest(".pan");
    if (pan) commitPan(pan.closest(".track").dataset.name, 0);
  });
  wireInstrumentMenu();
}

const track = (name) => ctx.outline()?.tracks.find((t) => t.name === name);

// The tracks left out of what plays: the muted ones, and with any solo every track not soloed.
export function mutedTracks() {
  const names = (ctx.outline()?.tracks || []).map((t) => t.name);
  const { mute, solo } = ctx.state;
  return names.filter((n) => mute.has(n) || (solo.size > 0 && !solo.has(n)));
}

// ----- drawing -------------------------------------------------------------------------------

function volumeShare(volume) {
  return Math.max(0, Math.min(1, (volume - VOLUME_LOW) / (VOLUME_HIGH - VOLUME_LOW)));
}

const dB = (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(Number.isInteger(v) ? 0 : 1)} dB`;
const panText = (p) => (Math.abs(p) < 1e-9 ? "centre" : `${Math.round(Math.abs(p) * 100)} % ${p < 0 ? "left" : "right"}`);

// A section's pattern, in bar order. Holds extend a hit. Chord parts have no step levels.
function patternPreview(levels) {
  if (!levels?.length) return html`<span class="held-chords">Chords</span>`;
  const hits = [];
  levels.forEach((bar, index) => {
    const width = 100 / bar.length;
    bar.forEach((gain, step) => {
      if (!gain) return;
      const left = index * 100 + step * width;
      const height = gain < 0 ? 2 : Math.min(12, Math.round(8 * gain));
      hits.push(`M${left.toFixed(2)},12v-${height}h${(width * (gain < 0 ? 1 : .72)).toFixed(2)}v${height}Z`);
    });
  });
  return html`<svg viewBox="0 0 ${100 * levels.length} 12" preserveAspectRatio="none" aria-hidden="true"><path d="${hits.join("")}"/></svg>`;
}

function sectionCell(track, section) {
  const name = section.name;
  const plays = track.sections.includes(name);
  const changes = Object.keys(track.spec?.sections?.[name] || {});
  const label = `${track.name} · ${name} only · ${plays ? "Plays" : "Rests"}${changes.length ? " · Own settings: " + changes.join(", ") : ""}`;
  return html`<button type="button" class="track-section${plays ? "" : " rests"}" data-section="${name}"
    aria-controls="inspector-panel" aria-label="${label}" title="Edit ${label}">
    <span>${plays ? "Plays" : "Rests"}${changes.length ? html`<b aria-hidden="true">◆</b>` : ""}</span>
    ${plays ? patternPreview(track.levels?.[name]) : ""}
  </button>`;
}

export function showTrackSelection() {
  const { selected, selectedSection } = ctx.state;
  for (const row of document.querySelectorAll("#tracks .track")) {
    const active = row.dataset.name === selected;
    row.setAttribute("aria-current", String(active));
    for (const cell of row.querySelectorAll(".track-section")) {
      cell.setAttribute("aria-pressed", String(active && cell.dataset.section === selectedSection));
    }
  }
}

export function showTracks() {
  const outline = ctx.outline();
  const list = document.getElementById("tracks");
  if (list.querySelector(".pattern-input")) return; // never under a person typing; shown after
  if (!outline) {
    list.replaceChildren(html`<p class="empty-text">No score open.</p>`);
    return;
  }
  const names = new Set(outline.tracks.map((t) => t.name));
  for (const set of [ctx.state.mute, ctx.state.solo]) for (const n of [...set]) if (!names.has(n)) set.delete(n);
  const focused = document.activeElement;
  const focusedTrack = focused?.closest("#tracks .track")?.dataset.name;
  list.replaceChildren();
  outline.tracks.forEach((t, i) => {
    const row = document.createElement("div");
    row.className = "track";
    row.setAttribute("role", "listitem");
    row.tabIndex = 0;
    row.dataset.name = t.name;
    row.style.setProperty("--tc", ctx.colour(i));
    const curve = typeof t.volume !== "number";
    const volume = curve ? 0 : t.volume;
    const pan = typeof t.pan === "number" ? t.pan : 0;
    const chords = t.plays === "chords";
    row.replaceChildren(html`
      <div class="track-controls">
        <span class="meter" aria-hidden="true"><i></i></span>
        <button type="button" class="name" aria-controls="inspector-panel" aria-label="Edit ${t.name} · Whole track" title="${t.name} · ${t.instrument} · Edit whole track">
          ${t.name}<small>${t.instrument}</small><span class="edit">Edit</span>
        </button>
        <span class="ms">
          <button class="mute" aria-pressed="${ctx.state.mute.has(t.name)}" aria-label="Mute ${t.name}" title="Mute: leave ${t.name} out of what plays (the score keeps it)">M</button>
          <button class="solo" aria-pressed="${ctx.state.solo.has(t.name)}" aria-label="Solo ${t.name}" title="Solo: play only the soloed tracks (the score keeps them all)">S</button>
        </span>
        <button class="dup" aria-label="Duplicate track ${t.name}" title="Add a copy of ${t.name} with all its settings (Undo removes it)">⧉</button>
        <button class="del" aria-label="Delete track ${t.name}" disabled="${outline.tracks.length < 2}" title="${outline.tracks.length < 2 ? "The only track cannot be deleted" : "Delete the track (Undo restores it)"}">×</button>
        <div class="mix">
          <span class="vol${curve ? " curve" : ""}" role="slider" tabindex="${curve ? -1 : 0}" aria-label="Volume of ${t.name}"
            aria-valuemin="${VOLUME_LOW}" aria-valuemax="${VOLUME_HIGH}" aria-valuenow="${volume}" aria-valuetext="${curve ? "a volume curve" : dB(volume)}"
            aria-disabled="${curve ? "true" : null}" title="${curve ? "The volume changes over time (a curve): edit it in the score file" : `Volume ${dB(volume)}: drag, or arrow keys`}"><i></i><b>${curve ? "curve" : dB(volume)}</b></span>
          <span class="pan" role="slider" tabindex="0" aria-label="Pan of ${t.name}" aria-valuemin="-1" aria-valuemax="1" aria-valuenow="${pan}"
            aria-valuetext="${panText(pan)}" title="Pan ${panText(pan)}: drag up or down, arrow keys; double-click for the centre"><i></i></span>
          <span class="pattern${chords ? " chords" : ""}" role="${chords ? null : "button"}" tabindex="${chords ? null : 0}" title="${chords ? "Holds the chords (play: chords)" : `${t.steps} — click to edit the steps`}">${chords ? "holds the chords" : t.steps}</span>
        </div>
        <span class="problem" role="alert" hidden></span>
      </div>
      <div class="section-cells">${outline.sections.map((section) => sectionCell(t, section))}</div>`);
    row.querySelector(".vol i").style.width = `${(volumeShare(volume) * 100).toFixed(1)}%`;
    row.querySelector(".pan i").style.transform = `rotate(${Math.round(pan * 135)}deg)`;
    list.appendChild(row);
    if (t.name === focusedTrack) {
      const control = [".name", ".mute", ".solo", ".dup", ".del", ".vol", ".pan", ".pattern"].find((selector) => focused.matches(selector));
      const target = control ? row.querySelector(control) :
        [...row.querySelectorAll(".track-section")].find((cell) => cell.dataset.section === focused.dataset.section);
      (target || row).focus({ preventScroll: true });
    }
  });
  showTrackSelection();
  showMuted();
}

export function showMuted() {
  const muted = new Set(mutedTracks());
  for (const row of document.getElementById("tracks").querySelectorAll(".track")) {
    const name = row.dataset.name;
    row.classList.toggle("muted", muted.has(name));
    row.querySelector(".mute")?.setAttribute("aria-pressed", String(ctx.state.mute.has(name)));
    row.querySelector(".solo")?.setAttribute("aria-pressed", String(ctx.state.solo.has(name)));
  }
  document.getElementById("mute-note").textContent = muted.size ? `· listening without ${[...muted].join(", ")} (the score keeps ${muted.size > 1 ? "them" : "it"})` : "";
}

// ----- clicks and keys -----------------------------------------------------------------------

function onClick(e) {
  const row = e.target.closest(".track");
  if (!row || e.target.closest(".pattern-input")) return;
  const name = row.dataset.name;
  if (e.target.closest(".mute") || e.target.closest(".solo")) {
    const set = e.target.closest(".mute") ? ctx.state.mute : ctx.state.solo;
    if (set.has(name)) set.delete(name);
    else set.add(name);
    showMuted();
    ctx.refreshAudio();
    return;
  }
  if (e.target.closest(".dup")) {
    duplicateTrack(name);
    return;
  }
  if (e.target.closest(".del")) {
    ctx.commit([{ op: "delete_track", name }]);
    return;
  }
  if (e.target.closest(".vol, .pan")) return;
  const cell = e.target.closest(".track-section");
  ctx.selectTrack(name, cell?.dataset.section, Boolean(cell || e.target.closest(".name")));
  const pattern = e.target.closest(".pattern");
  if (pattern && !pattern.classList.contains("chords")) editPattern(row);
}

function onKey(e) {
  if (e.target.closest(".pattern-input")) return;
  const row = e.target.closest(".track");
  if (!row) return;
  const name = row.dataset.name;
  if (e.target.closest(".vol") && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) {
    const t = track(name);
    if (typeof t?.volume !== "number") return;
    e.preventDefault();
    e.stopPropagation();
    nudge(row, "vol", ["ArrowRight", "ArrowUp"].includes(e.key) ? 1 : -1);
    return;
  }
  if (e.target.closest(".pan") && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) {
    e.preventDefault();
    e.stopPropagation();
    nudge(row, "pan", ["ArrowRight", "ArrowUp"].includes(e.key) ? 0.1 : -0.1);
    return;
  }
  if (e.target.closest(".pattern") && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    ctx.selectTrack(name);
    if (!e.target.closest(".pattern").classList.contains("chords")) editPattern(row);
    return;
  }
  const cell = e.target.closest(".track-section");
  if (cell && e.key.startsWith("Arrow")) {
    const index = [...cell.parentElement.children].indexOf(cell);
    const next = {
      ArrowLeft: cell.previousElementSibling, ArrowRight: cell.nextElementSibling,
      ArrowUp: row.previousElementSibling?.querySelectorAll(".track-section")[index],
      ArrowDown: row.nextElementSibling?.querySelectorAll(".track-section")[index],
    }[e.key];
    if (next) {
      next.focus({ preventScroll: true });
      next.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
    e.preventDefault();
    return;
  }
  if (e.target !== row) return;
  // Space on a row clicked with the mouse plays / pauses (the page's shortcut); reached with Tab it selects
  if (e.key === " " && ctx.focusByPointer()) return;
  if (e.key === "Enter" || e.key === " ") ctx.selectTrack(name);
  else if (e.key === "ArrowDown") row.nextElementSibling?.focus();
  else if (e.key === "ArrowUp") row.previousElementSibling?.focus();
  else if (e.key === "Delete") ctx.commit([{ op: "delete_track", name }]);
  else return;
  e.preventDefault();
}

// Add a copy of track `name`, all its settings included, after the last track and select it.
async function duplicateTrack(name) {
  await ctx.flushEdits(); // the copy includes waiting edits; score text the server refuses blocks it
  let copy = null;
  const r = await ctx.commitWith((version) => {
    let data;
    try {
      data = JSON.parse(ctx.state.score.text);
    } catch {
      return refuse("Fix the score text first.");
    }
    if (!Object.hasOwn(data.tracks || {}, name)) return refuse(`there is no track ${name} any more`);
    copy = copyName(name, Object.keys(data.tracks));
    return api.edit(version, [{ op: "set", path: `tracks.${copy}`, value: data.tracks[name] }], `+ track ${copy} (copy of ${name})`);
  });
  if (!r.ok) return;
  ctx.selectTrack(copy);
  const row = [...document.querySelectorAll("#tracks .track")].find((el) => el.dataset.name === copy);
  row?.scrollIntoView({ block: "nearest" });
}

// Keyboard steps: shown at once, written 0.6 s after the last key.
function nudge(row, what, step) {
  const name = row.dataset.name;
  const control = row.querySelector(`.${what}`);
  let value = Number(control.getAttribute("aria-valuenow")) + step;
  if (what === "vol") value = Math.max(VOLUME_LOW, Math.min(VOLUME_HIGH, Math.round(value)));
  else value = roundPan(value);
  drawControl(row, what, value);
  ctx.delayEdit(control, 600, () => (what === "vol" ? commitVolume : commitPan)(name, value));
}

const roundPan = (p) => Number(Math.max(-1, Math.min(1, Math.round(p / PAN_STEP) * PAN_STEP)).toFixed(2)) || 0;

function drawControl(row, what, value) {
  if (what === "vol") {
    const vol = row.querySelector(".vol");
    vol.querySelector("i").style.width = `${(volumeShare(value) * 100).toFixed(1)}%`;
    vol.querySelector("b").textContent = dB(value);
    vol.setAttribute("aria-valuenow", String(value));
    vol.setAttribute("aria-valuetext", dB(value));
  } else {
    const pan = row.querySelector(".pan");
    pan.querySelector("i").style.transform = `rotate(${Math.round(value * 135)}deg)`;
    pan.setAttribute("aria-valuenow", String(value));
    pan.setAttribute("aria-valuetext", panText(value));
    pan.dataset.value = panText(value);
  }
}

// A refused edit: the controls go back to the score's values.
function showRefused(r) {
  if (!r.ok) showTracks();
}

function commitVolume(name, value) {
  const t = track(name);
  if (!t || t.volume === value) return;
  ctx.commit([{ op: "set", path: `tracks.${name}.volume`, value }], `${name}: volume ${dB(value)}`).then(showRefused);
}

function commitPan(name, value) {
  const t = track(name);
  if (!t || Number(t.pan || 0) === value) return;
  ctx.commit([{ op: "set", path: `tracks.${name}.pan`, value }], `${name}: pan ${panText(value)}`).then(showRefused);
}

// ----- dragging the volume bar and the pan knob ----------------------------------------------

function onPointerDown(e) {
  const control = e.target.closest(".vol:not(.curve), .pan");
  if (!control || e.button !== 0) return;
  e.preventDefault();
  const row = control.closest(".track");
  const name = row.dataset.name;
  const isVol = control.classList.contains("vol");
  const t = track(name);
  const start = { x: e.clientY, value: isVol ? t.volume : Number(t.pan) || 0 };
  let value = start.value;
  const box = control.getBoundingClientRect();
  const at = (ev) => {
    if (isVol) return Math.round(2 * (VOLUME_LOW + ((ev.clientX - box.left) / box.width) * (VOLUME_HIGH - VOLUME_LOW))) / 2;
    return roundPan(start.value - (ev.clientY - start.x) / 80);
  };
  const move = (ev) => {
    value = isVol ? Math.max(VOLUME_LOW, Math.min(VOLUME_HIGH, at(ev))) : at(ev);
    drawControl(row, isVol ? "vol" : "pan", value);
  };
  if (isVol) move(e);
  control.setPointerCapture(e.pointerId);
  control.classList.add("active");
  control.addEventListener("pointermove", move);
  const end = () => {
    control.removeEventListener("pointermove", move);
    control.classList.remove("active");
    if (value !== start.value) (isVol ? commitVolume : commitPan)(name, value);
  };
  control.addEventListener("pointerup", end, { once: true });
  control.addEventListener("pointercancel", end, { once: true });
}

// ----- the steps text, edited in place ---------------------------------------------------------

// Whether an open row holds steps not saved yet. `defaultValue` is the text as opened, last saved or kept.
export function hasTypedRowSteps() {
  return [...document.querySelectorAll("#tracks .pattern-input")].some((input) => input.value.trim() !== input.defaultValue.trim());
}

// Enter or leaving the field saves the steps. Steps not saved are kept for the inspector and the next edit here.
function editPattern(row) {
  const name = row.dataset.name;
  const t = track(name);
  const cell = row.querySelector(".pattern");
  if (!t || row.querySelector(".pattern-input")) return;
  const opened = keptRowSteps(name);
  const input = document.createElement("input");
  input.className = "field pattern-input";
  input.defaultValue = input.value = opened?.text ?? t.steps;
  input.spellcheck = false;
  input.autocomplete = "off";
  input.setAttribute("aria-label", `Steps of ${name}`);
  cell.replaceWith(input);
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
  const problem = row.querySelector(".problem");
  const ops = (text) => [{ op: "set", path: `tracks.${name}.steps`, value: text }];
  const showProblem = (r) => {
    const p = r.problems?.[0];
    problem.hidden = r.ok;
    problem.textContent = r.ok ? "" : `${p.where ? p.where + ": " : ""}${p.message}`;
    input.setAttribute("aria-invalid", String(!r.ok));
  };
  if (opened) showProblem(opened.problem);

  let timer = 0;
  let checkCount = 0; // a check's answer shows only while it is the latest
  const dropCheck = () => {
    clearTimeout(timer);
    return ++checkCount;
  };
  input.addEventListener("input", () => {
    const id = dropCheck();
    timer = setTimeout(async () => {
      const r = await ctx.check(ops(input.value.trim()));
      if (id === checkCount) showProblem(r);
    }, 250);
  });

  let isClosed = false;
  const close = () => {
    isClosed = true;
    dropCheck();
    problem.hidden = true;
    input.replaceWith(cell);
    showTracks();
  };
  const discard = () => {
    if (forgetRowSteps(name)) showInspector();
    close();
  };
  let isKept = Boolean(opened); // whether this row's text was kept and not saved since
  const keep = (text, r) => {
    isKept = true;
    keepRowSteps(name, text, r);
    input.defaultValue = text;
    showProblem(r);
    ctx.status(`${name}: the steps were not saved. Fix them here or in the Inspector.`, "error");
    if (document.activeElement !== input) close();
  };

  let saving = null; // {text}: the last save under way
  const save = async (isEnter) => {
    const text = input.value.trim();
    if (saving?.text === text) return; // its end closes the field
    if (!saving) {
      const now = track(name);
      if (!now) return close();
      if (text === now.steps.trim()) return discard();
      const isUntouched = text === input.defaultValue.trim();
      if (isUntouched && !(isEnter && keptRowSteps(name))) return close();
    }
    dropCheck();
    const { error } = readSteps(text);
    if (error) return keep(text, refuse(error));
    const kept = keptRowSteps(name);
    const isLatest = () => keptRowSteps(name) === kept; // false: the inspector kept newer steps
    const forget = () => {
      if (!isLatest()) return false;
      isKept = false;
      return forgetRowSteps(name);
    };
    const mine = saving = { text };
    const r = await ctx.commit(ops(text), `${name}: steps`, forget);
    if (saving !== mine) return;
    saving = null;
    if (isClosed) return;
    if (r.ok) {
      if (forget()) showInspector();
      input.defaultValue = text;
    }
    if (input.value.trim() !== text) return; // typed during the save: Enter or leaving saves it
    if (r.ok || r.stale || !track(name) || !isLatest() || isSavingSteps(name)) return close();
    keep(text, r);
  };
  input.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if (e.key === "Enter") {
      e.preventDefault();
      save(true);
    } else if (e.key === "Escape") {
      e.preventDefault();
      discard();
    }
  });
  // Switching windows also blurs the field, but it stays the active element.
  input.addEventListener("blur", () => ctx.delayEdit(input, 120, () => {
    if (isClosed || document.activeElement === input) return;
    if (isKept && !keptRowSteps(name)) close(); // Revert in the inspector discards this text too
    else save(false);
  }));
}

// ----- meters ----------------------------------------------------------------------------------

// The meters show each track's own sound as it plays (Step 196): the render's `meters`, its
// stem's level per 50 ms in dBFS as heard (before the master filter), from METER_LOW (empty)
// to METER_HIGH (full).
const METER_LOW = -48;
const METER_HIGH = -6;

function levelAt(name, seconds) {
  const r = ctx.state.render;
  const levels = r?.meters?.[name];
  if (!levels?.length) return null;
  const frame = Math.max(0, Math.floor(seconds / (r.meter_seconds || 0.05)));
  return levels[Math.min(frame, levels.length - 1)];
}

export function tickMeters(seconds, section, playing) {
  if (!ctx.outline()) return;
  const muted = new Set(mutedTracks());
  for (const row of document.getElementById("tracks").querySelectorAll(".track")) {
    const name = row.dataset.name;
    const db = playing && !muted.has(name) ? levelAt(name, seconds) : null;
    const target = db === null ? 0 : Math.max(0, Math.min(1, (db - METER_LOW) / (METER_HIGH - METER_LOW)));
    const shown = meters.get(name) || 0;
    const level = target > shown ? target : shown * 0.8 + target * 0.2;
    meters.set(name, level < 0.01 ? 0 : level);
    const meter = row.querySelector(".meter");
    if (!meter) continue;
    meter.querySelector("i").style.height = `${(level * 100).toFixed(1)}%`;
    meter.dataset.db = db === null ? "" : String(db);
  }
}

// ----- [+ track] -------------------------------------------------------------------------------

const KIND_WORDS = { drum: "drums and hits", note: "notes", pad: "pads (hold the chords)" };

function wireInstrumentMenu() {
  const button = document.getElementById("add-track");
  const list = document.getElementById("instrument-list");
  const open = () => {
    fillInstruments();
    // fixed, above the button: the track list's panel scrolls and would clip it
    const box = button.getBoundingClientRect();
    list.style.left = `${Math.max(8, Math.min(box.left, window.innerWidth - Math.min(620, window.innerWidth * 0.94) - 8))}px`;
    const above = box.top > window.innerHeight / 2;
    list.style.top = above ? "auto" : `${box.bottom + 4}px`;
    list.style.bottom = above ? `${window.innerHeight - box.top + 4}px` : "auto";
    list.style.maxHeight = `${Math.max(200, (above ? box.top : window.innerHeight - box.bottom) - 16)}px`;
    list.hidden = false;
    button.setAttribute("aria-expanded", "true");
    activate(list.querySelector("li"));
    list.focus();
  };
  const close = (focus = true) => {
    list.hidden = true;
    button.setAttribute("aria-expanded", "false");
    if (focus) button.focus();
  };
  const choose = (li) => {
    close();
    const instrument = li.dataset.name;
    ctx.commit([{ op: "add_track", instrument }]).then((r) => {
      if (r.ok) ctx.selectTrack(r.score.outline.tracks.at(-1).name);
    });
  };
  const activate = (li) => {
    if (!li) return;
    for (const item of list.querySelectorAll("li[role=option]")) item.classList.toggle("active", item === li);
    list.setAttribute("aria-activedescendant", li.id);
    li.scrollIntoView({ block: "nearest" });
  };
  button.addEventListener("click", () => (list.hidden ? open() : close()));
  list.addEventListener("click", (e) => {
    const li = e.target.closest("li[role=option]");
    if (li) choose(li);
  });
  list.addEventListener("mousemove", (e) => activate(e.target.closest("li[role=option]")));
  list.addEventListener("keydown", (e) => {
    const items = [...list.querySelectorAll("li[role=option]")];
    const k = items.indexOf(list.querySelector("li.active"));
    if (e.key === "ArrowDown") activate(items[(k + 1) % items.length]);
    else if (e.key === "ArrowUp") activate(items[(k - 1 + items.length) % items.length]);
    else if (e.key === "Enter" && k >= 0) choose(items[k]);
    else if (e.key === "Escape") close();
    else return;
    e.preventDefault();
  });
  document.addEventListener("click", (e) => {
    if (!list.hidden && !e.target.closest(".add-wrap")) close(false);
  });
}

function fillInstruments() {
  const list = document.getElementById("instrument-list");
  if (list.children.length) return;
  const instruments = ctx.state.patches?.instruments || [];
  const items = [];
  for (const kind of ["drum", "note", "pad"]) {
    items.push(html`<li class="group" role="presentation">${KIND_WORDS[kind]}</li>`);
    for (const p of instruments.filter((i) => i.kind === kind)) {
      items.push(html`<li role="option" id="instrument-${p.name}" data-name="${p.name}" aria-selected="false">
        <span class="name">${p.name}</span><span class="line">${p.words}</span></li>`);
    }
  }
  list.replaceChildren(...items);
}
