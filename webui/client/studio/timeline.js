// The timeline: the sections coloured and sized by their bars, the playhead,
// the energy curve (the render's loudness bar by bar), a section's right edge dragged to change
// its bars, a section's name clicked to select it, and the section bar below it (rename, bars,
// its own chords, move, add, duplicate, remove).

import { api } from "./api.js";
import { html } from "./dom.js";

const MAX_BARS = 64; // the most bars a drag or the bars field gives one section
const barLabel = (bars) => `${bars} bar${bars > 1 ? "s" : ""}`;

let ctx = null;
let drag = null; // {section, index, sections, startX, startBars, pxPerBar, bars, el}; sections: as drawn at the press

export function initTimeline(context) {
  ctx = context;
  const timeline = document.getElementById("timeline");
  const arrangement = document.getElementById("arrangement");
  const grid = document.getElementById("arrangement-grid");
  const nav = document.getElementById("section-nav");
  const resize = new ResizeObserver(() => {
    // Showing the buttons changes the arrangement's height. Wait for the next frame.
    requestAnimationFrame(() => { nav.hidden = grid.offsetWidth <= arrangement.clientWidth; });
  });
  resize.observe(arrangement);
  resize.observe(grid);
  nav.addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (button) revealSection(button.value);
  });
  timeline.addEventListener("click", (e) => {
    if (drag || e.target.closest(".edge")) return;
    const name = e.target.closest(".sec-name");
    if (name) {
      const section = name.closest(".section").dataset.name;
      ctx.selectSection(ctx.state.selectedSection === section ? null : section);
      return;
    }
    const box = timeline.getBoundingClientRect();
    ctx.seekTo(((e.clientX - box.left) / box.width) * (ctx.outline()?.seconds || 0));
  });
  timeline.addEventListener("pointerdown", startDrag);
  timeline.addEventListener("keydown", (e) => {
    const edge = e.target.closest(".edge");
    if (!edge || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    const s = sectionOf(edge);
    if (s) setBars(s.section, { by: e.key === "ArrowRight" ? 1 : -1 });
  });
  document.getElementById("section-bar").addEventListener("change", onSectionBarChange);
  document.getElementById("section-bar").addEventListener("click", onSectionBarClick);
}

// Pan only the arrangement, leaving the page, the selected track and playback in place.
export function revealSection(name) {
  const section = [...document.querySelectorAll("#timeline .section")].find((el) => el.dataset.name === name);
  if (!section) return;
  const arrangement = document.getElementById("arrangement");
  const width = arrangement.clientWidth - arrangement.querySelector(".track-heading").offsetWidth;
  const left = section.offsetLeft;
  const right = left + Math.min(width, section.offsetWidth);
  if (left < arrangement.scrollLeft) arrangement.scrollLeft = left;
  else if (right > arrangement.scrollLeft + width) arrangement.scrollLeft = right - width;
}

function sectionOf(el) {
  const name = el.closest(".section")?.dataset.name;
  const sections = ctx.outline()?.sections || [];
  const index = sections.findIndex((s) => s.name === name);
  return index < 0 ? null : { section: sections[index], index };
}

// Give the section `to` bars, or `by` more than it has once the edits before this one are saved,
// so that quick arrow keys add up.
function setBars(section, { to, by }) {
  const build = (name, path, saved) => {
    const bars = to ?? Math.max(1, Math.min(MAX_BARS, saved + by));
    if (bars === saved) return UNCHANGED;
    return { ops: [{ op: "set", path, value: bars }], label: `section ${name}: ${saved} → ${bars} bars` };
  };
  const saving = ctx.outline().sections_written
    ? commitSection(section.name, ({ name, index }) => build(name, `sections[${index}].bars`, ctx.outline().sections[index].bars))
    : ctx.commitWith((version) => sendEdit(version, build(section.name, "bars", ctx.outline().bars)));
  saving.then((r) => {
    if (r.ok) return;
    // refused: the timeline and the field go back to the score's length; a newer typed value stays
    ctx.whenReleased("timeline", () => {
      showTimeline();
      const field = document.getElementById("sec-bars");
      const shown = ctx.outline()?.sections.find((s) => s.name === ctx.state.selectedSection);
      if (field && shown && Number(field.value) === to) field.value = shown.bars;
    });
  });
}

// ----- dragging an edge ----------------------------------------------------------------------

function startDrag(e) {
  const edge = e.target.closest(".edge");
  if (!edge || e.button !== 0) return;
  const s = sectionOf(edge);
  if (!s) return;
  e.preventDefault();
  const timeline = document.getElementById("timeline");
  const pxPerBar = timeline.getBoundingClientRect().width / ctx.outline().bars;
  drag = { ...s, sections: ctx.outline().sections, startX: e.clientX, startBars: s.section.bars, pxPerBar, bars: s.section.bars, el: edge.closest(".section") };
  edge.setPointerCapture(e.pointerId);
  timeline.classList.add("dragging");
  edge.addEventListener("pointermove", moveDrag);
  edge.addEventListener("pointerup", endDrag, { once: true });
  edge.addEventListener("pointercancel", endDrag, { once: true });
}

function moveDrag(e) {
  if (!drag) return;
  const bars = Math.max(1, Math.min(MAX_BARS, Math.round(drag.startBars + (e.clientX - drag.startX) / drag.pxPerBar)));
  if (bars === drag.bars) return;
  drag.bars = bars;
  sizeSections(drag.sections, drag);
  drag.el.querySelector(".bars").textContent = barLabel(bars);
  drag.el.dataset.drag = barLabel(bars);
}

function endDrag(e) {
  const edge = e.target.closest(".edge");
  edge?.removeEventListener("pointermove", moveDrag);
  document.getElementById("timeline").classList.remove("dragging");
  const done = drag;
  setTimeout(() => { drag = null; }, 0); // the click that ends a drag is not a seek
  if (!done) return;
  delete done.el.dataset.drag;
  if (done.bars === done.startBars) return;
  sizeSections(done.sections);
  const sections = ctx.outline()?.sections || [];
  const isSame = sections.length === done.sections.length && sections.every((s, i) => s.name === done.sections[i].name);
  if (isSame && sections[done.index].bars === done.startBars) setBars(sections[done.index], { to: done.bars });
  else ctx.problem("The sections changed. Try again.");
}

// ----- drawing -------------------------------------------------------------------------------

// The timeline, listening notes and track cells share one scale even while dragging an edge.
function sizeSections(sections, preview = null) {
  const grid = document.getElementById("arrangement-grid");
  const bars = sections.map((section, index) => index === preview?.index ? preview.bars : section.bars);
  grid.style.setProperty("--section-columns", bars.map((count) => `minmax(0, ${count}fr)`).join(" "));
  if (preview) return;
  const total = bars.reduce((sum, count) => sum + count, 0);
  grid.style.setProperty("--song-width", `calc(var(--min-section-width) * ${total / Math.min(...bars)})`);
}

export function showTimeline() {
  const outline = ctx.outline();
  const timeline = document.getElementById("timeline");
  const edge = document.activeElement?.closest("#timeline .edge")?.closest(".section").dataset.name;
  drag = null; // its edge goes with the sections
  timeline.classList.remove("dragging");
  for (const el of timeline.querySelectorAll(".section, .empty")) el.remove();
  const loop = document.getElementById("loop");
  loop.replaceChildren(new Option("whole", ""));
  const nav = document.getElementById("section-nav");
  nav.replaceChildren();
  if (!outline) {
    document.getElementById("arrangement-grid").style.removeProperty("--song-width");
    timeline.prepend(html`<span class="empty">pick a preset</span>`);
    showSectionBar();
    return;
  }
  const names = outline.sections.map((s) => s.name);
  sizeSections(outline.sections);
  nav.append(html`<span class="dim">Show section</span>`);
  if (ctx.state.selectedSection && !names.includes(ctx.state.selectedSection)) ctx.state.selectedSection = null;
  outline.sections.forEach((s, i) => {
    const el = document.createElement("div");
    el.className = i === outline.sections.length - 1 ? "section last" : "section";
    el.dataset.name = s.name;
    el.style.setProperty("--sec", ctx.colour(i));
    const own = s.own_progression && s.progression ? html`<span class="own" title="This section's own chords">${s.progression.chords.map((c) => c.numeral).join(" ")}</span>` : "";
    el.replaceChildren(html`
      <div class="sec-head"><button class="sec-name" aria-controls="section-bar" title="Edit ${s.name} (bars ${s.first_bar}–${s.first_bar + s.bars - 1}). Click again to follow playback.">${s.name}</button>
      <span class="bars">${barLabel(s.bars)}${s.key !== outline.key ? ` · ${s.key}` : ""}</span></div>${own}
      <span class="edge" tabindex="0" role="slider" aria-label="Length of ${s.name} in bars: drag, or arrow keys"
        aria-valuemin="1" aria-valuemax="${MAX_BARS}" aria-valuenow="${s.bars}" title="Drag to change the length of ${s.name} (bars)"></span>`);
    timeline.insertBefore(el, document.getElementById("energy"));
    if (edge === s.name) el.querySelector(".edge").focus({ preventScroll: true });
    loop.append(new Option(s.name, s.name));
    nav.append(html`<button type="button" class="btn" value="${s.name}" aria-controls="arrangement">${s.name}</button>`);
  });
  showEnergy();
  showSectionBar();
  showLoop();
}

export function showLoop() {
  const timeline = document.getElementById("timeline");
  timeline.classList.toggle("looping", Boolean(ctx.state.loop));
  for (const el of timeline.querySelectorAll(".section")) {
    el.classList.toggle("looped", el.dataset.name === ctx.state.loop);
  }
  document.getElementById("loop").value = ctx.state.loop || "";
  document.querySelector('#section-bar [data-act="loop"]')?.setAttribute("aria-pressed", String(ctx.state.loop === ctx.state.selectedSection));
}

// The energy curve: the render's loudness bar by bar (LUFS), the loudest bar at the top and
// 30 LU below it at the bottom of the curve's band.
export function showEnergy() {
  const svg = document.getElementById("energy");
  const energy = ctx.state.render ? ctx.state.render.energy : ctx.state.score?.energy;
  const outline = ctx.outline();
  const pending = Boolean(ctx.state.render?.facts_pending);
  svg.classList.toggle("stale", pending && !energy?.length);
  if (!energy?.length || !outline) {
    if (!pending) {
      svg.replaceChildren();
      delete svg.dataset.bars;
      document.getElementById("timeline").removeAttribute("title");
    }
    return;
  }
  const bars = Math.min(energy.length, outline.bars);
  const shown = energy.slice(0, bars);
  const hi = Math.max(...shown);
  const lo = Math.min(hi - 6, Math.max(Math.min(...shown) - 2, hi - 24)); // at least 6 LU, at most 24 LU tall
  const y = (v) => (100 - 6 - (86 * Math.max(0, v - lo)) / (hi - lo)).toFixed(2);
  const points = [];
  for (let i = 0; i < bars; i++) points.push(`${(i + 0.5).toFixed(2)},${y(energy[i])}`);
  const line = `M0,${y(energy[0])} L${points.join(" L")} L${bars},${y(energy[bars - 1])}`;
  svg.setAttribute("viewBox", `0 0 ${bars} 100`);
  svg.replaceChildren(...html`<svg><path class="area" d="${line} L${bars},100 L0,100 Z"/><path class="line" d="${line}" vector-effect="non-scaling-stroke"/></svg>`.firstElementChild.children);
  svg.dataset.bars = String(bars);
  document.getElementById("timeline").title = `Energy: loudness per bar, ${lo.toFixed(0)} to ${hi.toFixed(0)} LUFS (in a video's mix)`;
}

export function tickTimeline(seconds, section) {
  const outline = ctx.outline();
  const piece = outline?.seconds || 0;
  const share = piece ? Math.min(1, Math.max(0, seconds) / piece) : 0;
  document.getElementById("playhead").style.left = `calc(${(share * 100).toFixed(3)}% - 1px)`;
  for (const el of document.getElementById("timeline").querySelectorAll(".section")) el.classList.toggle("current", el.dataset.name === section?.name);
}

export function setRendering(on) {
  document.getElementById("timeline").classList.toggle("rendering", on);
}

// ----- the section bar -----------------------------------------------------------------------

export function showSectionBar() {
  const bar = document.getElementById("section-bar");
  const outline = ctx.outline();
  for (const el of document.querySelectorAll("#timeline .section")) {
    const selected = el.dataset.name === ctx.state.selectedSection;
    el.classList.toggle("selected", selected);
    el.querySelector(".sec-name").setAttribute("aria-pressed", String(selected));
  }
  const index = outline ? outline.sections.findIndex((s) => s.name === ctx.state.selectedSection) : -1;
  if (!outline) {
    bar.replaceChildren();
    return;
  }
  const written = outline.sections_written;
  const noList = written ? null : "This score gives its length as bars, not a list of sections";
  if (index < 0) {
    bar.replaceChildren(html`<span class="hint">Choose a cell to edit. Click the timeline to seek or drag a section edge to resize.</span>
      <span class="spacer"></span><button class="btn small" data-act="add" disabled="${!written}" title="${noList}">+ section</button>`);
    return;
  }
  const s = outline.sections[index];
  const hasTop = Boolean(outline.progression);
  let chords;
  if (s.own_progression) {
    chords = html`<span class="dim">own chords</span> <b class="mono">${s.progression?.text || ""}</b>
      <button class="btn small" data-act="shared" disabled="${!hasTop}" title="${hasTop ? "Play the score's chords here again" : "The score has no progression of its own to use"}">use the score's</button>`;
  } else {
    const ownReason = !written ? noList : !s.progression ? "The score has no chords to copy (drums only)" : `Give ${s.name} chords of its own (a copy to change)`;
    chords = html`<span class="dim">the score's chords</span>
      <button class="btn small" data-act="own" disabled="${!(written && s.progression)}" title="${ownReason}">own chords</button>`;
  }
  const removable = written && outline.sections.length > 1;
  const noEarlier = noList || (index === 0 ? `${s.name} is already the first section` : null);
  const noLater = noList || (index === outline.sections.length - 1 ? `${s.name} is already the last section` : null);
  const name = bar.querySelector("#sec-name");
  const bars = bar.querySelector("#sec-bars");
  const focused = document.activeElement;
  const pressed = focused?.closest("#section-bar button")?.dataset.act;
  // A commit can return after Tab has moved to the next field. Keep that input and its pending change.
  if (name && (focused === name || focused === bars) && name.disabled === !written &&
      (name.defaultValue === s.name || name.value.trim() === s.name)) {
    if (focused !== name) name.value = name.defaultValue = s.name;
    if (focused !== bars) bars.value = String(s.bars);
  } else {
    bar.replaceChildren(html`
      <span class="sec-dot" aria-hidden="true"></span>
      <label class="sec-field">name <input class="field" id="sec-name" value="${s.name}" spellcheck="false" autocomplete="off" disabled="${!written}" title="${written ? null : noList}"></label>
      <label class="sec-field">bars <input class="field num" id="sec-bars" type="number" min="1" max="${MAX_BARS}" step="1" value="${s.bars}"></label>
      <span class="sec-details"></span>`);
  }
  bar.querySelector(".sec-details").replaceChildren(html`
    <span class="sec-facts dim">bars ${s.first_bar}–${s.first_bar + s.bars - 1} · ${ctx.clock(s.start)}–${ctx.clock(s.start + s.bars * outline.bar_seconds)}</span>
    <span class="sec-chords">${chords}</span>
    <span class="spacer"></span>
    <button class="btn small" data-act="loop" aria-pressed="${ctx.state.loop === s.name}">⟳ loop</button>
    <span class="sec-move">
      <button class="btn small" data-act="earlier" disabled="${Boolean(noEarlier)}" title="${noEarlier}" aria-label="Move ${s.name} earlier">← <span class="move-word">earlier</span></button>
      <button class="btn small" data-act="later" disabled="${Boolean(noLater)}" title="${noLater}" aria-label="Move ${s.name} later"><span class="move-word">later</span> →</button>
    </span>
    <button class="btn small" data-act="add" disabled="${!written}" title="${noList}">+ section after</button>
    <button class="btn small" data-act="duplicate" disabled="${!written}" title="${noList || `Add a copy of ${s.name} after it, with every track's settings`}">duplicate</button>
    <button class="btn small danger" data-act="remove" disabled="${!removable}" title="${removable ? null : written ? "The only section cannot be removed" : noList}">remove</button>`);
  bar.querySelector(".sec-dot").style.background = ctx.colour(index);
  // The buttons are new: the one that had the focus keeps it. A move button now disabled gives it to the other.
  const button = pressed && bar.querySelector(`button[data-act="${pressed}"]`);
  const target = button?.disabled ? button.closest(".sec-move")?.querySelector("button:enabled") : button;
  target?.focus({ preventScroll: true });
}

function onSectionBarChange(e) {
  const outline = ctx.outline();
  const index = outline.sections.findIndex((s) => s.name === ctx.state.selectedSection);
  if (index < 0) return;
  const s = outline.sections[index];
  if (e.target.id === "sec-bars") {
    const bars = Number(e.target.value);
    if (!Number.isInteger(bars) || bars < 1 || bars > MAX_BARS) {
      ctx.problem(`bars: a whole number from 1 to ${MAX_BARS}`);
      e.target.value = s.bars;
      return;
    }
    setBars(s, { to: bars });
  } else if (e.target.id === "sec-name") {
    const to = e.target.value.trim();
    if (to === s.name) return;
    ctx.commit([{ op: "rename_section", name: s.name, to }], `section ${s.name} → ${to}`, () => {
      renames.push({ from: s.name, to });
      // the timeline drawn before the rename can stay on screen while other edits wait
      for (const el of document.querySelectorAll("#timeline .section")) if (el.dataset.name === s.name) el.dataset.name = to;
      if (ctx.state.selectedSection === s.name) ctx.state.selectedSection = to;
      if (ctx.state.loop === s.name) ctx.state.loop = to;
    }).then((r) => {
      if (!r.ok) e.target.value = s.name;
    });
  }
}

// The name for a copy of `name`: chorus_2, chorus_3... with the first number not in `taken`.
export function copyName(name, taken) {
  const base = name.replace(/_\d+$/, "");
  let number = 2;
  while (taken.includes(`${base}_${number}`)) number++;
  return `${base}_${number}`;
}

// The edits that put a copy of section `name` right after it, played by the same tracks with the
// same settings. The first edit inserts the copy, named by copyName.
export function duplicateSectionOps(data, name) {
  const index = data.sections.findIndex((section) => section.name === name);
  const copy = copyName(name, data.sections.map((section) => section.name));
  const ops = [{ op: "insert", path: "sections", index: index + 1, value: { ...data.sections[index], name: copy } }];
  for (const [track, spec] of Object.entries(data.tracks || {})) {
    for (const field of ["only", "rest"]) {
      const listed = [spec[field] ?? []].flat();
      if (listed.includes(name)) ops.push({ op: "set", path: `tracks.${track}.${field}`, value: [...listed, copy] });
    }
    if (Object.hasOwn(spec.sections || {}, name)) {
      ops.push({ op: "set", path: `tracks.${track}.sections.${copy}`, value: spec.sections[name] });
    }
  }
  return ops;
}

export const refuse = (message) => ({ ok: false, problems: [{ where: "", message }] });

// Every section rename saved from the section bar, in order, as {from, to}.
const renames = [];

// Follow the section named `name` at the click through later renames, also when Undo takes one back.
// Returns a reader of the current score: {data, name}, or {refused}, the answer that says why not.
export function followSection(name) {
  const known = renames.length;
  return () => {
    let data;
    try {
      data = JSON.parse(ctx.state.score.text);
    } catch {
      return { refused: refuse("Fix the score text first.") };
    }
    const names = [name];
    for (const { from, to } of renames.slice(known)) if (from === names.at(-1)) names.push(to);
    const current = Array.isArray(data.sections) && names.findLast((past) => data.sections.some((section) => section.name === past));
    if (current) return { data, name: current };
    return { refused: refuse(`there is no section ${names.at(-1)} any more`) };
  };
}

// ----- typed text that was not saved ----------------------------------------------------------------
// The steps and chords the server refused: a Map of {text, problem, session, section, readSection, isMissing, isTold}
// by the key of their place. readSection, from followSection, is null for text of no section.

// Key each text of `kept` by the place it has in the score now and forget those of another project. Text without
// a place, or whose place has other text, waits as `isMissing` under a key that no place has: itself.
export function placeKept(kept, keyOf, hasTrack = () => true) {
  for (const [key, typed] of kept) if (typed.session !== ctx.state.session?.id) kept.delete(key);
  const outline = ctx.outline();
  if (!outline) return;
  const placedFirst = [...kept.values()].sort((a, b) => Boolean(a.isMissing) - Boolean(b.isMissing));
  kept.clear();
  for (const typed of placedFirst) {
    // a score without a list of sections has one that followSection does not find
    const { name = typed.section } = typed.readSection?.() ?? {};
    const hasPlace = (name === null || outline.sections.some((s) => s.name === name)) && hasTrack(typed);
    if (hasPlace) typed.section = name;
    const key = keyOf(typed);
    typed.isMissing = !hasPlace || kept.has(key);
    if (!typed.isMissing) typed.isTold = false;
    kept.set(typed.isMissing ? typed : key, typed);
  }
}

// The first text of `kept` that has a place; while the score text is invalid every one counts.
export const firstPlaced = (kept) => [...kept.values()].find((typed) => !typed.isMissing || !ctx.outline());

// `words(typed)` for each text of `kept` that went missing since the last call, as one text; "" for none.
export function missingNotice(kept, words) {
  const untold = [...kept.values()].filter((typed) => typed.isMissing && !typed.isTold);
  for (const typed of untold) typed.isTold = true;
  return untold.map(words).join(" ");
}

// ----- edits of a section ---------------------------------------------------------------------------

// Edit the section named `clicked` where the score has it once the edits before this one are saved.
// `build` gets {data, name, index} and returns {ops, label}, or the answer when nothing is to be sent.
function commitSection(clicked, build, beforeShow) {
  const readSection = followSection(clicked);
  return ctx.commitWith((version) => {
    const { data, name, refused } = readSection();
    if (refused) return refused;
    return sendEdit(version, build({ data, name, index: data.sections.findIndex((section) => section.name === name) }));
  }, beforeShow);
}

const UNCHANGED = { ok: true, unchanged: true };
const sendEdit = (version, edit) => (edit.ops ? api.edit(version, edit.ops, edit.label) : edit);

async function duplicateSection(clicked) {
  let source = null;
  let copy = null;
  const r = await commitSection(clicked, ({ data, name }) => {
    source = name;
    const ops = duplicateSectionOps(data, source);
    copy = ops[0].value.name;
    return { ops, label: `+ section ${copy} (copy of ${source})` };
  }, () => {
    if (ctx.state.selectedSection === source) ctx.state.selectedSection = copy;
  });
  if (r.ok && ctx.state.selectedSection === copy) ctx.whenReleased("reveal", () => revealSection(copy));
}

// Swap the section with the one before it (step -1) or after it (step 1). Tracks name their
// sections, so their settings follow.
async function moveSection(clicked, step) {
  let moved = null;
  const r = await commitSection(clicked, ({ data, name, index }) => {
    moved = name;
    const to = index + step;
    if (to < 0 || to >= data.sections.length) return UNCHANGED;
    return {
      ops: [
        { op: "delete", path: `sections[${index}]` },
        { op: "insert", path: "sections", index: to, value: data.sections[index] },
      ],
      label: `section ${name} moved ${step < 0 ? "earlier" : "later"}`,
    };
  });
  if (r.ok && ctx.state.selectedSection === moved) ctx.whenReleased("reveal", () => revealSection(moved));
}

// Add a section after the one named `clicked`, or after the last one when it is null, and select it
// unless the selection has changed since.
function addSection(clicked) {
  let source = null;
  let after = 0;
  const build = ({ name, index }) => {
    source = name;
    after = index;
    return { ops: [{ op: "add_section", after, bars: 4 }], label: null };
  };
  const select = (next) => {
    if (ctx.state.selectedSection === source) ctx.state.selectedSection = next.sections[after + 1]?.name ?? null;
  };
  if (clicked !== null) return commitSection(clicked, build, select);
  return ctx.commitWith((version) => sendEdit(version, build({ name: null, index: ctx.outline().sections.length - 1 })), select);
}

// Copy the chords the section plays by then into the section itself.
function giveOwnChords(clicked) {
  return commitSection(clicked, ({ name, index }) => {
    const { own_progression: hasOwnChords, progression } = ctx.outline().sections[index];
    if (hasOwnChords) return UNCHANGED;
    if (!progression) return refuse("The score has no chords to copy (drums only)");
    return { ops: [{ op: "set", path: `sections[${index}].progression`, value: progression.text }], label: `${name} gets its own chords` };
  });
}

function useSharedChords(clicked) {
  return commitSection(clicked, ({ data, name, index }) => {
    if (!Object.hasOwn(data.sections[index], "progression")) return UNCHANGED;
    return { ops: [{ op: "delete", path: `sections[${index}].progression` }], label: `${name} plays the score's chords` };
  });
}

function onSectionBarClick(e) {
  const button = e.target.closest("button[data-act]");
  if (!button || button.disabled) return;
  const name = ctx.outline().sections.find((s) => s.name === ctx.state.selectedSection)?.name ?? null;
  const act = button.dataset.act;
  if (act === "add") addSection(name);
  else if (name === null) return;
  else if (act === "loop") ctx.setLoop(ctx.state.loop === name ? null : name);
  else if (act === "duplicate") duplicateSection(name);
  else if (act === "earlier" || act === "later") moveSection(name, act === "earlier" ? -1 : 1);
  else if (act === "remove") commitSection(name, (now) => ({ ops: [{ op: "remove_section", name: now.name }], label: null }));
  else if (act === "own") giveOwnChords(name);
  else if (act === "shared") useSharedChords(name);
}
