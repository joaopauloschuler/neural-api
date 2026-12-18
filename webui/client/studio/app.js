// The Synth studio, the page (the Synth Music screen): the top bar's
// preset picker, the song strip (strip.js), transport, the timeline (timeline.js), the track list
// (tracks.js), the inspector (inspector.js), the score file editable both ways (json_edit.js),
// the check (check.js), Save (save.js), the listening notes (notes.js), the variations
// (variations.js) and the status line. The server autosaves the draft. Only a listening
// request starts playback or updates the preview already playing.

import { api, onConnection } from "./api.js";
import { fetchEnergy, initCheck, requestCheck, showCheckVersion, tickCheck } from "./check.js";
import { html } from "./dom.js";
import { initInspector, showInspector, tickInspector } from "./inspector.js";
import { flushScoreText, initYamlEditor, showScoreText } from "./json_edit.js";
import { initNotes, pinNote, setNotes, showNotes, showTab, tickNotes } from "./notes.js";
import { Player } from "./player.js";
import { initSave, showSave } from "./save.js";
import { initStrip, showFacts, tickChords } from "./strip.js";
import { initTimeline, setRendering, showEnergy, showLoop, showSectionBar, showTimeline, tickTimeline } from "./timeline.js";
import { initTracks, mutedTracks, showMuted, showTracks, tickMeters } from "./tracks.js";
import { initVariations, restoreVariations, showVariationsButton } from "./variations.js";
import { initVersions, playingVersion, showAB, showVersions, versionName } from "./versions.js";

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
  typing: false,        // score text awaiting validation or autosave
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

// An explicit edit selection pins the chords even when playback moves elsewhere.
function chordSection() {
  const sections = outline()?.sections || [];
  const name = state.selectedSection ?? state.loop;
  return sections.find((s) => s.name === name) || sectionAt(state.time);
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

function choosePreset(name) {
  picker.close();
  if (state.session && state.session.preset === name) return;
  return openScore(() => api.load(name), `Loading ${name}…`);
}

// ----- showing the score ------------------------------------------------------------------

function show(doc, before = null) {
  state.session = doc.session;
  state.score = doc.score;
  const o = outline();
  picker.mark(state.session?.preset);
  showVersions();
  showCheckVersion();
  showVariationsButton();
  setNotes(doc);
  $("yaml-name").textContent = `· ${state.session.title}`;
  if (o && !o.tracks.some((t) => t.name === state.selected)) state.selected = o.tracks[0]?.name ?? null;
  showTimeline();
  showFacts();
  showTracks();
  showInspector();
  showScoreText(state.score?.text || "", state.score?.problems || [], before);
  showNotes();
  refreshAudio({ delay: 400 });
}

function selectTrack(name) {
  state.selected = name;
  for (const row of $("tracks").querySelectorAll(".track")) row.setAttribute("aria-selected", String(row.dataset.name === name));
  showInspector();
}

function selectSection(name) {
  state.selectedSection = name;
  showSectionBar();
  tickChords(chordSection(), state.time);
}

// ----- edits ------------------------------------------------------------------------------

let editChain = Promise.resolve();
let busyCount = 0;
let editsPending = 0;

function showDraftState() {
  const stateText = document.body.dataset.draft ? "Fix score text" : state.typing ? "Unsaved text" : editsPending ? "Saving…" : "Autosaved";
  $("draft-state").textContent = state.score ? `Draft · ${stateText}` : "";
  $("draft-state").classList.toggle("pending", stateText !== "Autosaved");
}

// One queue for every call that changes what the page shows: edits, undo / redo / current, a
// preset, a session opened, a score loaded. Each runs after the one before has answered, so the
// answers come in order (an answer of a session no longer the page's is dropped: api.js `stale`).
function serial(fn) {
  editChain = editChain.then(fn, fn);
  return editChain;
}

// Check and download the draft including any edits still waiting for autosave.
async function draftVersion() {
  const session = state.session?.id;
  const savingText = flushScoreText();
  const pending = editsPending;
  const edit = await editChain;
  if (savingText) await savingText;
  if (session !== state.session?.id) throw new Error("Another session opened. Try again.");
  if (state.typing || (pending && edit?.ok === false)) throw new Error("The edit was not saved. Fix or revert it first.");
  return state.score?.version;
}

// `data-busy` on <body> while an edit or a render is under way (tests and screenshots wait on it).
function busy(delta) {
  busyCount += delta;
  if (busyCount > 0) document.body.dataset.busy = "1";
  else delete document.body.dataset.busy;
}

// Autosave edits in order. A refused edit resolves to {ok: false, problems}.
function commit(ops, label, beforeShow) {
  return commitWith((version) => api.edit(version, ops, label), beforeShow);
}

// Typed score text (the score file) as the next version, as an edit.
function commitText(text) {
  return commitWith((version) => api.text(version, text));
}

function commitWith(send, beforeShow) {
  const session = state.session?.id;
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
      const r = session === state.session?.id ? await send(state.score.version) : { stale: true };
      if (r.stale) return { ok: false, stale: true, problems: [{ where: "", message: "another session was opened" }] };
      if (!r.ok) {
        const p = r.problems[0];
        status(`not changed: ${p.where ? p.where + ": " : ""}${p.message}`, "error");
        return r;
      }
      if (r.unchanged) return r;
      state.ab.on = false; // a new version: B (it) plays
      state.variation = null;
      beforeShow?.(r.score.outline);
      show(r, before);
      status("");
      return r;
    } catch (err) {
      status(err.message, "error");
      problem(err.message);
      return { ok: false, problems: [{ where: "", message: err.message }] };
    }
  };
  busy(1);
  editsPending++;
  showDraftState();
  return serial(run).finally(() => {
    busy(-1);
    editsPending--;
    showDraftState();
  });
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

let playbackRequest = null;
let playRequested = false;
let renderError = "";
let retriedMedia = false;

function showPlayback() {
  const previous = player.playing && (!state.render || player.switching);
  const label = previous ? "Playing previous audio" : player.playing ? "Playing" : "";
  const progress = playbackRequest?.progress;
  const failure = state.render ? "Playback blocked" : previous ? "render failed" : "Render failed";
  const message = renderError ? failure : progress || (player.switching ? "Switching…" : "");
  const badge = $("render-badge");
  badge.textContent = [label, message].filter(Boolean).join(" · ") || (state.time ? "Paused" : "Ready");
  badge.classList.toggle("busy", !!progress);
  badge.classList.toggle("error", !!renderError);
  badge.title = renderError;
  $("retry-render").hidden = !renderError;
  $("retry-render").title = renderError;
  $("play").disabled = !outline();
  const active = player.playing || playRequested;
  $("play").setAttribute("aria-pressed", String(active));
  $("play").setAttribute("aria-label", active ? "Pause" : "Play");
}

function cancelRequest() {
  if (!playbackRequest) return;
  clearTimeout(playbackRequest.timer);
  playbackRequest = null;
  busy(-1);
  setRendering(false);
}

// A changed draft or listening choice invalidates the old preview immediately. Leave the
// current source playing until the replacement arrives. When stopped, only update the outline.
function refreshAudio({ delay = 0, play = false, recovering = false } = {}) {
  cancelRequest();
  player.cancelSwap();
  if (play) playRequested = true;
  if (!recovering) retriedMedia = false;
  renderError = "";
  state.render = null;
  $("render-details").textContent = "";
  showAB();
  showEnergy();
  if (!player.playing) {
    player.clear();
    onTick(Math.min(state.time, outline()?.seconds || 0));
  }
  if ((player.playing || playRequested) && outline()) {
    const request = { progress: recovering ? "Refreshing preview…" : delay ? "Updating…" : "Rendering…" };
    playbackRequest = request;
    busy(1);
    request.timer = setTimeout(() => renderPreview(request), delay);
  }
  showSave();
  showPlayback();
}

async function renderPreview(request) {
  const stale = () => playbackRequest !== request;
  const progress = (job) => {
    if (stale()) return;
    request.progress = `Rendering… ${window.webui.jobProgressText(job)}`.trim();
    showPlayback();
  };
  try {
    await editChain;
    if (stale()) return;
    setRendering(true);
    const r = await api.render(playingVersion(), state.loop, mutedTracks(), state.narration, state.variation, stale, progress);
    if (stale()) return;
    if (r.stale) throw new Error("Another request replaced this preview.");
    applyRender(r);
    if (!player.playing && playRequested) player.play();
  } catch (err) {
    if (!stale()) {
      playRequested = false;
      renderError = err.message;
    }
  } finally {
    if (!stale()) {
      cancelRequest();
      showSave();
      showPlayback();
    }
  }
}

// A preview may have left the server's cache between the render response and a media request.
function mediaFailed(url, error) {
  if (url !== state.render?.url) return;
  if (!retriedMedia && playRequested && error.name !== "NotAllowedError") {
    retriedMedia = true;
    if (url === player.url) player.pause();
    refreshAudio({ recovering: true });
    return;
  }
  playRequested = false;
  if (error.name !== "NotAllowedError") state.render = null;
  renderError = error.message || "The browser could not play this preview.";
  showPlayback();
}

// Downloads use the full score independently of the player's section, mutes and position.
async function ensureRender(version) {
  const session = state.session.id;
  const stale = () => state.session?.id !== session || state.score?.version !== version;
  const r = await api.render(version, null, [], false, null, stale);
  if (stale() || r.stale) throw new Error("The score changed. Download again.");
  return r;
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
  $("render-details").textContent = `${howMade(r)} · ${clock(r.seconds)}${where}${muted}${voice}${level}`;
}

function applyRender(r) {
  state.render = r;
  const at = state.seekAfter ?? (player.playing ? null : state.time);
  state.seekAfter = null;
  player.setSource(r.url, { loop: r.section ? true : r.loop, offset: r.section?.start || 0, at });
  renderStatus(r);
  if (r.variation) r.facts_pending = false;
  else if (r.version === state.score?.version) requestCheck(r.version);
  else fetchEnergy(r);
  showEnergy();
}

function setLoop(name) {
  state.loop = name || null;
  showLoop();
  tickChords(chordSection(), state.time);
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
    if (!player.playing) onTick(seconds);
    setLoop(null);
    return;
  }
  if (!state.render) {
    state.seekAfter = seconds;
    if (!player.playing) onTick(seconds);
  } else player.seek(seconds);
}

function onTick(seconds) {
  state.time = seconds;
  const whole = state.render?.seconds || outline()?.seconds || 0;
  $("time").textContent = `${clock(seconds)} / ${clock(whole)}`;
  if (!seeking) $("seek").value = whole ? String(Math.round((seconds / whole) * 1000)) : "0";
  const section = sectionAt(seconds);
  tickTimeline(seconds, section);
  tickChords(chordSection(), seconds);
  tickMeters(seconds, section, player.playing);
  tickInspector(seconds, section, player.playing);
  tickCheck(seconds);
  tickNotes(seconds);
}

function onPlayState(playing) {
  if (!playing) {
    if (player.url && !player.audio.error) playRequested = false;
    if (state.render) onTick(player.time);
    fadeMeters();
  }
  showPlayback();
}

function fadeMeters() {
  let frames = 30;
  const step = () => {
    tickMeters(state.time, sectionAt(state.time), false);
    if (--frames > 0 && !player.playing) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

const player = new Player($("audio"), onTick, onPlayState, mediaFailed);
let seeking = false;

function play() {
  if (!outline()) return;
  flushScoreText();
  playRequested = true;
  renderError = "";
  retriedMedia = false;
  if (editsPending || !state.render || player.url !== state.render.url || player.audio.error) refreshAudio();
  else {
    showPlayback();
    player.play();
  }
}

function stopPlayback(pause = false) {
  playRequested = false;
  cancelRequest();
  if (player.switching) state.render = null;
  if (pause) player.pause();
  else {
    state.seekAfter = null;
    player.stop();
    if (!state.render) onTick(0);
  }
  if (!state.render) player.clear();
  showSave();
  showPlayback();
}

function togglePlay() {
  if (player.playing || playRequested) stopPlayback(true);
  else play();
}

function wireTransport() {
  $("play").addEventListener("click", togglePlay);
  $("stop").addEventListener("click", () => stopPlayback());
  $("retry-render").addEventListener("click", play);
  $("loop").addEventListener("change", (e) => setLoop(e.target.value));
  const seek = $("seek");
  seek.addEventListener("input", () => {
    seeking = true;
    const whole = state.render?.seconds || outline()?.seconds || 0;
    $("time").textContent = `${clock((seek.value / 1000) * whole)} / ${clock(whole)}`;
  });
  seek.addEventListener("change", () => {
    seeking = false;
    seekTo((seek.value / 1000) * (state.render?.seconds || outline()?.seconds || 0));
  });
}

// ----- start --------------------------------------------------------------------------------

function openSession(id) {
  return openScore(() => api.openSession(id), "Opening the session…");
}

function openScore(load, message) {
  stopPlayback();
  flushScoreText();
  status(message, "busy");
  return serial(async () => {
    try {
      const doc = await load();
      resetListening();
      show(doc);
      status("");
    } catch (err) {
      status(err.message, "error");
    }
  });
}

// A new piece: what was being listened to (loop, mutes, A/B) starts afresh.
function resetListening() {
  Object.assign(state, { render: null, loop: null, selectedSection: null, time: 0, seekAfter: null });
  state.mute.clear();
  state.solo.clear();
  state.ab.on = false;
  state.ab.version = null;
  state.variation = null;
}

// Whether the studio is on screen (the Synth Music screen): its keys act only then.
const isShown = () => $("synth-music-studio").offsetParent !== null;

const ctx = {
  state, outline, commit, commitText, commitWith, check, status, problem, colour, clock, setLoop, seekTo, refreshAudio, selectTrack, selectSection, chordSection, showEnergy,
  show, storage, openSession, openScore, player, playingVersion, versionName, play, ensureRender, showDraftState, focusByPointer: () => focusByPointer(), isShown,
  serial, draftVersion,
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
    status(`Reconnected · ${state.session.title}`);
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
}

// Started once, the first time the studio is on screen (no request before the Synth Music screen opens).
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
    status("");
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
// The studio shows when the Synth Music screen opens (webui-shell.js).
new MutationObserver(() => start()).observe($("screen-synth-music"), { attributes: true, subtree: true, attributeFilter: ["hidden"] });
