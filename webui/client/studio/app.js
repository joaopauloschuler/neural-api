// The Synth studio, the page (the "Music from a score" mode of the Synth screen): the top bar's
// preset picker, the song strip (strip.js), transport, the timeline (timeline.js), the track list
// (tracks.js), the inspector (inspector.js), the score file editable both ways (json_edit.js),
// the check (check.js), Save (save.js), the listening notes (notes.js), the variations
// (variations.js) and the status line. State lives on the server (the session); every committed
// edit is a new version, then rendered and played on from the same moment.

import { api, onConnection } from "./api.js";
import { fetchEnergy, forgetCheck, initCheck, requestCheck, showCheckVersion, tickCheck } from "./check.js";
import { html } from "./dom.js";
import { initInspector, showInspector, tickInspector } from "./inspector.js";
import { initYamlEditor, showScoreText } from "./json_edit.js";
import { initNotes, pinNote, setNotes, showNotes, showTab, tickNotes } from "./notes.js";
import { Player } from "./player.js";
import { initSave, showSave } from "./save.js";
import { initStrip, showChords, showFacts, tickChords } from "./strip.js";
import { initTimeline, setRendering, showEnergy, showLoop, showTimeline, tickTimeline } from "./timeline.js";
import { initTracks, mutedTracks, showMuted, showTracks, tickMeters } from "./tracks.js";
import { initVariations, restoreVariations, showVariationsButton } from "./variations.js";
import { initVersions, playingVersion, showAB, showVersions } from "./versions.js";

const $ = (id) => document.getElementById(id);
const PALETTE = ["--c1", "--c2", "--c3", "--c4"];

const state = {
  presets: [],
  patches: null,
  info: null,
  session: null,
  score: null,          // {version, text, outline, problems, render_key}
  render: null,         // the render playing (its facts)
  selected: null,       // the selected track's name
  selectedSection: null,
  loop: null,           // the section looped, or null: the whole piece
  mute: new Set(),      // listening aid only: never written to the score
  solo: new Set(),
  narration: false,     // play under the narration sample (a listening aid too)
  rendering: false,
  wantAudio: false,
  seekAfter: null,      // a moment to play from once the next source is in
  time: 0,              // the moment of the piece shown
};

// ----- small helpers ----------------------------------------------------------------------

function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function status(text, kind = "") {
  const el = $("status");
  el.textContent = text;
  el.className = `status ${kind}`;
}

let problemTimer = 0;
function problem(text) {
  const el = $("strip-problem");
  el.textContent = text;
  el.hidden = false;
  clearTimeout(problemTimer);
  problemTimer = setTimeout(() => { el.hidden = true; }, 6000);
}

function colour(i) {
  return `var(${PALETTE[i % PALETTE.length]})`;
}

function storage(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch {
    return null;
  }
  return value;
}

const outline = () => state.score?.outline ?? null;

function sectionAt(seconds) {
  const sections = outline()?.sections || [];
  let found = sections[0];
  for (const s of sections) if (s.start <= seconds + 1e-6) found = s;
  return found;
}

// The section the strip's chords follow: the one looped, else the one under the playhead.
function activeSection() {
  const sections = outline()?.sections || [];
  return sections.find((s) => s.name === state.loop) || sectionAt(state.time);
}

// ----- the preset picker ------------------------------------------------------------------

const picker = {
  open() {
    const list = $("preset-list");
    list.hidden = false;
    $("preset-button").setAttribute("aria-expanded", "true");
    const current = list.querySelector('[aria-selected="true"]') || list.firstElementChild;
    this.activate(current);
    list.focus();
  },
  close(focusButton = true) {
    $("preset-list").hidden = true;
    $("preset-button").setAttribute("aria-expanded", "false");
    if (focusButton) $("preset-button").focus();
  },
  activate(item) {
    if (!item) return;
    for (const li of $("preset-list").children) li.classList.toggle("active", li === item);
    $("preset-list").setAttribute("aria-activedescendant", item.id);
    item.scrollIntoView({ block: "nearest" });
  },
  fill(presets) {
    $("preset-list").replaceChildren(...presets
      .map((p) => html`<li role="option" id="preset-${p.name}" data-name="${p.name}" aria-selected="false">
          <span class="name">${p.name}</span>
          <span class="facts">${p.key} · ${p.tempo} BPM · ${p.seconds.toFixed(0)} s</span>
          <span class="line">${p.one_line}</span></li>`));
  },
  mark(name) {
    for (const li of $("preset-list").children) li.setAttribute("aria-selected", String(li.dataset.name === name));
    $("preset-name").textContent = name || "—";
    const preset = state.presets.find((p) => p.name === name);
    $("preset-button").title = preset ? preset.one_line : "Pick a preset to start from: the session goes on from it as a new one";
  },
};

function wirePicker() {
  const list = $("preset-list");
  $("preset-button").addEventListener("click", () => (list.hidden ? picker.open() : picker.close()));
  list.addEventListener("click", (e) => {
    const li = e.target.closest("li");
    if (li) choosePreset(li.dataset.name);
  });
  list.addEventListener("mousemove", (e) => {
    const li = e.target.closest("li");
    if (li) picker.activate(li);
  });
  list.addEventListener("keydown", (e) => {
    const active = list.querySelector("li.active");
    if (e.key === "ArrowDown") picker.activate(active?.nextElementSibling || list.firstElementChild);
    else if (e.key === "ArrowUp") picker.activate(active?.previousElementSibling || list.lastElementChild);
    else if (e.key === "Enter" && active) choosePreset(active.dataset.name);
    else if (e.key === "Escape") picker.close();
    else return;
    e.preventDefault();
  });
  document.addEventListener("click", (e) => {
    if (!list.hidden && !e.target.closest(".picker")) picker.close(false);
  });
}

async function choosePreset(name) {
  picker.close();
  if (state.session && state.session.preset === name) return;
  player.stop();
  status(`loading ${name}…`, "busy");
  const opened = await serial(async () => {
    try {
      const doc = await api.load(name);
      resetListening();
      show(doc);
      return true;
    } catch (err) {
      status(err.message, "error");
      return false;
    }
  });
  if (opened) await refreshAudio();
}

// ----- showing the score ------------------------------------------------------------------

function show(doc, before = null) {
  state.session = doc.session;
  state.score = doc.score;
  const o = outline();
  picker.mark(state.session?.preset);
  showVersions();
  showSave();
  showCheckVersion();
  showVariationsButton();
  setNotes(doc);
  $("yaml-name").textContent = state.session ? `· ${state.session.title} · v${state.score?.version ?? "–"}` : "";
  if (o && !o.tracks.some((t) => t.name === state.selected)) state.selected = o.tracks[0]?.name ?? null;
  showFacts();
  showTimeline();
  showTracks();
  showInspector();
  showScoreText(state.score?.text || "", state.score?.problems || [], before);
  showNotes();
}

function selectTrack(name) {
  state.selected = name;
  for (const row of $("tracks").querySelectorAll(".track")) row.setAttribute("aria-selected", String(row.dataset.name === name));
  showInspector();
}

// ----- edits ------------------------------------------------------------------------------

let editChain = Promise.resolve();
let busyCount = 0;

// One queue for every call that changes what the page shows: edits, undo / redo / current, a
// preset, a session opened, a score loaded. Each runs after the one before has answered, so the
// answers come in order (an answer of a session no longer the page's is dropped: api.js `stale`).
function serial(fn) {
  editChain = editChain.then(fn, fn);
  return editChain;
}

// `data-busy` on <body> while an edit or a render is under way (tests and screenshots wait on it).
function busy(delta) {
  busyCount += delta;
  if (busyCount > 0) document.body.dataset.busy = "1";
  else delete document.body.dataset.busy;
}

// Commit `ops` as the next version (one at a time, each on the version before), show it and
// render it. Resolves to the server's answer: {ok, problems} when the edit has problems.
function commit(ops, label) {
  return commitWith((version) => api.edit(version, ops, label));
}

// Typed score text (the score file) as the next version, as an edit.
function commitText(text) {
  return commitWith((version) => api.text(version, text));
}

function commitWith(send) {
  const run = async () => {
    if (!state.score) return { ok: false, problems: [{ where: "", message: "no score open" }] };
    // typed text with problems in the score file waits: a control reached by keyboard does not
    // replace it (the score file's own text is committed once it is valid, the mark gone)
    if (document.body.dataset.draft) {
      const message = "the score file has typed text with problems: fix or revert it first";
      status(message, "error");
      return { ok: false, problems: [{ where: "", message }] };
    }
    const before = state.score.text;
    try {
      const r = await send(state.score.version);
      if (r.stale) return { ok: false, problems: [{ where: "", message: "another session was opened" }] };
      if (!r.ok) {
        const p = r.problems[0];
        status(`not changed: ${p.where ? p.where + ": " : ""}${p.message}`, "error");
        return r;
      }
      if (r.unchanged) return r;
      state.ab.on = false; // a new version: B (it) plays
      state.variation = null;
      show(r, before);
      const version = r.session.versions.find((v) => v.number === r.score.version);
      status(`v${r.score.version} · ${version?.label || "edited"} · rendering…`, "busy");
      refreshAudio();
      return r;
    } catch (err) {
      status(err.message, "error");
      problem(err.message);
      return { ok: false, problems: [{ where: "", message: err.message }] };
    } finally {
      busy(-1);
    }
  };
  busy(1);
  return serial(run);
}

// Check `ops` on the current version without keeping them: {ok, problems, outline}.
async function check(ops) {
  try {
    return await api.edit(state.score.version, ops, null, true);
  } catch (err) {
    return { ok: false, problems: [{ where: "", message: err.message }] };
  }
}

// ----- rendering and playback -------------------------------------------------------------

// Render what should play (the current version, the section looped, without the muted tracks)
// and switch to it at the same moment. Renders run one at a time; a newer wish replaces an
// older one that has not started.
async function refreshAudio() {
  state.wantAudio = true;
  if (state.rendering) return;
  state.rendering = true;
  showSave();
  busy(1);
  const badge = setTimeout(() => {
    $("render-badge").hidden = false;
    setRendering(true);
  }, 120);
  // the render task's progress beside "rendering…"
  const progress = (job) => { $("render-badge").textContent = `rendering… ${window.webui.jobProgressText(job)}`.trim(); };
  try {
    while (state.wantAudio) {
      state.wantAudio = false;
      if (!state.score || state.score.problems.length) break;
      $("render-badge").textContent = "rendering…";
      forgetCheck(playingVersion());
      const r = await api.render(playingVersion(), state.loop, mutedTracks(), state.narration, state.variation, () => state.wantAudio, progress);
      if (state.wantAudio || r.stale) continue;
      applyRender(r);
    }
  } catch (err) {
    // the player is left alone: the last good render keeps playing
    const keeps = player.url ? " · the last good render keeps playing" : "";
    status(`could not render: ${err.message}${keeps}`, "error");
  } finally {
    clearTimeout(badge);
    state.rendering = false;
    showSave();
    busy(-1);
    $("render-badge").hidden = true;
    setRendering(false);
  }
  // a wish that came while an older render failed or was stopped is rendered now
  if (state.wantAudio) refreshAudio();
}

// What a render took, in words: the tracks rendered again (the others' stems were kept), a
// volume applied to a kept stem, the mix, a listening mix, the narration.
function howMade(r) {
  // A render that was followed: what it rendered and scaled is in its output's info.
  const info = (r.rendered && r.output?.info) || {};
  const t = r.timing || {};
  const parts = [];
  const tracks = r.rendered ? info.stems_rendered || [] : Object.keys(t.tracks || {});
  if (tracks.length) parts.push(tracks.length > 3 ? `${tracks.length} tracks rendered` : `${tracks.join(", ")} rendered`);
  const scaled = r.rendered ? info.stems_scaled || [] : Object.keys(t.scaled || {});
  if (scaled.length) parts.push(`${scaled.join(", ")} at the new volume`);
  if (r.rendered) {
    if (!parts.length) parts.push("mixed");
    return `${parts.join(" + ")} in ${(r.render_seconds || 0).toFixed(1)} s`;
  }
  if (!r.cached) parts.push(tracks.length || scaled.length ? "remixed" : "mixed");
  if (t.listening_mix) parts.push("listening mix");
  if (t.narration) parts.push("under narration");
  return parts.length ? `${parts.join(" + ")} in ${(t.total || 0).toFixed(1)} s` : "from the cache";
}

function renderStatus(r) {
  const where = r.section ? ` · looping ${r.section.name}` : "";
  const muted = r.muted?.length ? ` · without ${r.muted.join(", ")}` : "";
  const voice = r.narration ? " · under narration" : "";
  const level = typeof r.loudness === "number"
    ? ` · ${r.loudness.toFixed(1)} LUFS in a video, ${r.narration ? "here as in a video under the voice" : `plays at ${(r.loudness + r.audition_gain_db).toFixed(0)} here`}`
    : "";
  const what = r.variation ? `variation ${r.variation.split("/")[1]}` : `v${r.version}`;
  status(`${what} ${howMade(r)} · ${clock(r.seconds)}${where}${muted}${voice}${level}`);
}

function applyRender(r) {
  state.render = r;
  const at = state.seekAfter;
  state.seekAfter = null;
  player.setSource(r.url, { loop: r.section ? true : r.loop, offset: r.section ? r.section.start : 0, at });
  showEnergy();
  renderStatus(r);
  showAB();
  if (r.variation) {
    // a variation's card plays: its check is the card's; no energy curve
    r.facts_pending = false;
    showEnergy();
  } else if (r.version === state.score?.version) requestCheck(r.version);
  else fetchEnergy(r);
  showSave();
}

function setLoop(name) {
  state.loop = name || null;
  if (name) state.selectedSection = name;
  showLoop();
  showChords(activeSection());
  refreshAudio();
}

// Go to moment `seconds` of the piece; outside the section looped, the whole piece plays.
function seekTo(seconds) {
  const o = outline();
  if (!o) return;
  seconds = Math.max(0, Math.min(seconds, o.seconds));
  const looped = o.sections.find((s) => s.name === state.loop);
  if (looped && (seconds < looped.start || seconds >= looped.start + looped.bars * o.bar_seconds)) {
    state.seekAfter = seconds;
    setLoop(null);
    return;
  }
  player.seek(seconds);
}

function onTick(seconds) {
  state.time = seconds;
  const whole = state.render?.seconds || outline()?.seconds || 0;
  $("time").textContent = `${clock(seconds)} / ${clock(whole)}`;
  if (!seeking) $("seek").value = whole ? String(Math.round((seconds / whole) * 1000)) : "0";
  const section = sectionAt(seconds);
  tickTimeline(seconds, section);
  tickChords(activeSection(), seconds);
  tickMeters(seconds, section, player.playing);
  tickInspector(seconds, section, player.playing);
  tickCheck(seconds);
  tickNotes(seconds);
}

function onPlayState(playing) {
  $("play").setAttribute("aria-pressed", String(playing));
  $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
  if (!playing) setTimeout(() => onTick(player.time), 0);
  if (!playing) fadeMeters();
}

function fadeMeters() {
  let frames = 30;
  const step = () => {
    tickMeters(state.time, sectionAt(state.time), false);
    if (--frames > 0 && !player.playing) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

const player = new Player($("audio"), onTick, onPlayState);
let seeking = false;

// Play renders first when what should play has no render (none yet, a render stopped in
// Activity or failed, a newer wish waiting).
async function togglePlay() {
  if (player.playing) return player.pause();
  const heard = state.variation ? state.render?.variation === state.variation : state.render?.version === playingVersion() && !state.render?.variation;
  if (!player.url || state.wantAudio || !heard) await refreshAudio();
  return player.play();
}

function wireTransport() {
  $("play").addEventListener("click", togglePlay);
  $("stop").addEventListener("click", () => player.stop());
  $("loop").addEventListener("change", (e) => setLoop(e.target.value));
  const seek = $("seek");
  seek.addEventListener("input", () => {
    seeking = true;
    const whole = state.render?.seconds || 0;
    $("time").textContent = `${clock((seek.value / 1000) * whole)} / ${clock(whole)}`;
  });
  seek.addEventListener("change", () => {
    seeking = false;
    seekTo((seek.value / 1000) * (state.render?.seconds || 0));
  });
}

// ----- start --------------------------------------------------------------------------------

// Reopen an earlier session (from the version list).
async function openSession(id) {
  player.stop();
  status("opening the session…", "busy");
  const opened = await serial(async () => {
    try {
      const doc = await api.openSession(id);
      resetListening();
      show(doc);
      return true;
    } catch (err) {
      status(err.message, "error");
      return false;
    }
  });
  if (opened) await refreshAudio();
}

// A new piece: what was being listened to (loop, mutes, A/B) starts afresh.
function resetListening() {
  Object.assign(state, { render: null, loop: null, selectedSection: null, time: 0 });
  state.mute.clear();
  state.solo.clear();
  state.ab.on = false;
  state.ab.version = null;
  state.variation = null;
}

// Whether the studio is on screen (the Synth screen in score mode): its keys act only then.
const isShown = () => $("synth-studio").offsetParent !== null;

const ctx = {
  state, outline, commit, commitText, commitWith, check, status, problem, colour, clock, setLoop, seekTo, refreshAudio, selectTrack, activeSection, showEnergy,
  show, storage, openSession, player, playingVersion, play: () => player.play(), focusByPointer: () => focusByPointer(), isShown,
  serial,
};

// ----- narrow windows: the inspector, score file and notes as tabs below the tracks ----------

function showPane(name) {
  $("work").dataset.pane = name;
  for (const b of document.querySelectorAll(".pane-tab")) b.setAttribute("aria-selected", String(b.dataset.pane === name));
  storage("webui.synth.studio.pane", name);
}

function wirePanes() {
  $("pane-tabs").addEventListener("click", (e) => {
    const name = e.target.closest(".pane-tab")?.dataset.pane;
    if (name === "inspector") showPane(name);
    else if (name) showTab(name); // the score file / notes tabs, which show their pane
  });
  $("pane-tabs").addEventListener("keydown", (e) => {
    const tabs = [...document.querySelectorAll(".pane-tab")];
    const at = tabs.indexOf(document.activeElement);
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (at < 0 || !step) return;
    e.preventDefault();
    const next = tabs[(at + step + tabs.length) % tabs.length];
    next.focus();
    next.click();
  });
  const saved = storage("webui.synth.studio.pane");
  showPane(saved === "yaml" || saved === "notes" ? saved : "inspector");
  ctx.showPane = showPane;
}

// ----- keyboard shortcuts, the help and the first-run hint ----------------------------------

const TYPING = "input, textarea, select, [contenteditable]";

function setHelp(open) {
  $("shortcuts").hidden = !open;
  $("help-btn").setAttribute("aria-expanded", String(open));
  if (open) $("shortcuts-close").focus();
}

// L: loop the section playing (again: the whole piece); M / S: mute / solo the selected track;
// N: pin a listening note; V: variations of the version shown. True when the key was one of them.
function letterKey(key) {
  if (key === "v") {
    if (!$("variations-btn").disabled) $("variations-btn").click();
    else status($("variations-btn").title, "error");
    return true;
  }
  if (key === "n") {
    pinNote();
    return true;
  }
  if (key === "l") {
    const section = state.loop ? null : sectionAt(state.time)?.name;
    setLoop(section);
    status(section ? `looping ${section} (L again: the whole piece)` : "playing the whole piece");
    return true;
  }
  if (key === "m" || key === "s") {
    const name = state.selected;
    if (!name || !outline()?.tracks.some((t) => t.name === name)) return true;
    const set = key === "m" ? state.mute : state.solo;
    if (set.has(name)) set.delete(name);
    else set.add(name);
    showMuted();
    refreshAudio();
    return true;
  }
  return false;
}

function wireKeys() {
  $("help-btn").addEventListener("click", () => setHelp($("shortcuts").hidden));
  $("shortcuts-close").addEventListener("click", () => {
    setHelp(false);
    $("help-btn").focus();
  });
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || !isShown()) return;
    const el = e.target;
    if (e.key === "Escape" && !$("shortcuts").hidden) {
      setHelp(false);
      $("help-btn").focus();
      return;
    }
    if (el.closest?.(TYPING)) return;
    if (e.key === "?") {
      e.preventDefault();
      setHelp($("shortcuts").hidden);
    } else if (e.key === " " || e.code === "Space") {
      // A control reached with the keyboard keeps Space (it presses it); after a mouse click
      // Space plays and pauses, as in any player.
      const control = el.closest?.("button, [role=button], [role=tab], [role=option], [role=menuitem], [role=menuitemradio], .cell, [tabindex]");
      if (control && control !== document.body && !focusByPointer()) return;
      e.preventDefault();
      if (!e.repeat) togglePlay();
    } else if (!e.repeat && letterKey(e.key.toLowerCase())) e.preventDefault();
  });
  // a mouse-focused button would also be pressed by the Space's keyup
  document.addEventListener("keyup", (e) => {
    if ((e.key === " " || e.code === "Space") && isShown() && !e.target.closest?.(TYPING) && focusByPointer()) e.preventDefault();
  });
  // how focus last moved: a pointer press, or the keyboard (Tab, arrows)
  document.addEventListener("pointerdown", () => (lastFocusBy = "pointer"), true);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Tab" || e.key.startsWith("Arrow")) lastFocusBy = "keyboard";
  }, true);
}

let lastFocusBy = "pointer";

// Whether the focused control was reached with the mouse (Space then plays / pauses) rather than
// the keyboard (Space presses it). Chrome's :focus-visible turns on at any key, so it cannot tell.
function focusByPointer() {
  return lastFocusBy === "pointer";
}

const HINT_KEY = "webui.synth.studio.hint-seen";

function wireHint() {
  const close = () => {
    $("hint").hidden = true;
    storage(HINT_KEY, "1");
  };
  $("hint-close").addEventListener("click", close);
  $("hint").addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
  });
  if (storage(HINT_KEY) !== "1") $("hint").hidden = false;
}

// ----- the server stopped: the web UI's banner; back to normal when it answers --------------

function wireConnection() {
  onConnection((up) => {
    if (up) delete document.body.dataset.offline;
    else document.body.dataset.offline = "1";
    if (up) reconnect();
  });
}

// The server answers again (it may have been started again): the page's session is reopened, so
// the piece carries on where it was.
async function reconnect() {
  if (!state.info || !state.session) {
    start(); // it never started, or opened no session: start now
    return;
  }
  try {
    const doc = await serial(() => api.openSession(state.session.id));
    show(doc);
    await refreshAudio();
    status(`reconnected: ${state.session.title} · v${state.score?.version}`);
  } catch (err) {
    status(err.message, "error");
  }
}

let starting = false; // start() under way; it is done once the page has a session

function wire() {
  wireKeys();
  wireHint();
  wireConnection();
  $("yaml-toggle").addEventListener("click", () => {
    const hidden = $("work").classList.toggle("no-yaml");
    $("yaml-toggle").setAttribute("aria-pressed", String(!hidden));
  });
  wirePicker();
  wireTransport();
  initStrip(ctx);
  initTimeline(ctx);
  initTracks(ctx);
  initInspector(ctx);
  initYamlEditor(ctx);
  initVersions(ctx);
  initCheck(ctx);
  initSave(ctx);
  initNotes(ctx);
  initVariations(ctx);
  wirePanes();
  $("synth-studio").addEventListener("studio-load-text", (e) => loadText(e.detail));
}

// A score's text as a new session (a render of POST /api/synth opened here: "Edit this score").
async function loadText(text) {
  player.stop();
  status("opening the score…", "busy");
  try {
    const doc = await serial(() => api.loadText(text));
    resetListening();
    show(doc);
    await refreshAudio();
  } catch (err) {
    status(err.problems?.length ? `${err.message} ${err.problems.map((p) => `${p.where}: ${p.message}`).join("; ")}` : err.message, "error");
  }
}

// Started once, the first time the studio is on screen (no request before the Synth screen opens).
async function start() {
  if (starting || state.session || !isShown()) return;
  starting = true;
  status("starting…", "busy");
  busy(1);
  try {
    if (!state.info) {
      const [info, presets, patches] = await Promise.all([api.info(), api.presets(), api.patches()]);
      [state.presets, state.patches] = [presets, patches];
      picker.fill(state.presets);
      state.info = info;
    }
    const doc = await api.session();
    if (doc.session) show(doc);
    else show(await api.load(state.info.default_preset));
    showMuted();
    restoreVariations();
    await refreshAudio();
  } catch (err) {
    // started again when the studio shows again or the server answers again (reconnect)
    status(err.message, "error");
  } finally {
    starting = false;
    busy(-1);
  }
}

wire();
start();
// The studio shows when the Synth screen opens in score mode (webui-shell.js, synth.js).
new MutationObserver(() => start()).observe($("screen-synth"), { attributes: true, subtree: true, attributeFilter: ["hidden"] });
