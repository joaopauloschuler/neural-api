// The Synth Music screen opens the Library. Studio shows one project's autosaved draft.
// Only a listening request starts playback or updates the preview already playing.

import { api, onConnection } from "./api.js";
import { fetchEnergy, initCheck, requestCheck, showCheckVersion, tickCheck } from "./check.js";
import { initLibrary } from "./library.js";
import { hasTypedSteps, initInspector, refusedStepsMessage, showInspector, tickInspector } from "./inspector.js";
import { flushScoreText, initYamlEditor, retryScoreText, showScoreText } from "./json_edit.js";
import { finishNote, hasUnsavedWords, initNotes, pinNote, setNotes, showNotes, showTab, tickNotes } from "./notes.js";
import { Player } from "./player.js";
import { hasTypedChords, initStrip, keptChordsMessage, showFacts, tickChords } from "./strip.js";
import { initTimeline, refuse, setRendering, showEnergy, showLoop, showSectionBar, showTimeline, tickTimeline } from "./timeline.js";
import { hasTypedRowSteps, initTracks, mutedTracks, showMuted, showTrackSelection, showTracks, tickMeters } from "./tracks.js";
import { initVariations, restoreVariations, showVariationsButton } from "./variations.js";
import { initVersions, playingVersion, showAB, showVersions, versionName } from "./versions.js";

const $ = (id) => document.getElementById(id);
const PALETTE = ["--c1", "--c2", "--c3", "--c4"];

const state = {
  presets: [],
  patches: null,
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

// ----- showing the score ------------------------------------------------------------------

// The new score counts at once. The controls are redrawn when no press or edit is under way.
function show(doc, before = null) {
  state.session = doc.session;
  state.score = doc.score;
  const o = outline();
  if (o && !o.sections.some((s) => s.name === state.loop)) state.loop = null;
  $("studio-project").textContent = state.session.title;
  $("yaml-name").textContent = `· ${state.session.title}`;
  showVariationsButton();
  setNotes(doc);
  showScoreText(state.score?.text || "", state.score?.problems || [], before);
  whenReleased("score", drawScore);
  refreshAudio({ delay: 400 });
}

function drawScore() {
  const o = outline();
  if (o && !o.tracks.some((t) => t.name === state.selected)) state.selected = o.tracks[0]?.name ?? null;
  showVersions();
  showCheckVersion();
  showTimeline();
  showFacts();
  showTracks();
  showInspector();
  showNotes();
}

// ----- redraws that wait ------------------------------------------------------------------
// A redraw replaces the controls: under a pressed pointer or Space it would lose the click or the
// drag, and during an edit it would show the value before it.

const waitingDraws = new Map(); // key → draw: the latest of each kind
let isPressed = false;
let releaseTimer = 0;

// Run `draw` now, or once the press and the edits under way have ended.
function whenReleased(key, draw) {
  waitingDraws.set(key, draw);
  drawWaiting();
}

function drawWaiting() {
  if (isPressed || editsPending || delayedEdits.size) return;
  const draws = new Map(waitingDraws);
  waitingDraws.clear();
  draws.get("score")?.(); // first: the others show problems on top of it
  draws.delete("score");
  for (const draw of draws.values()) draw();
}

function press() {
  clearTimeout(releaseTimer);
  isPressed = true;
}

// The click comes after the release, on touch a moment later: `delay` leaves it time.
function release(delay) {
  if (!isPressed) return;
  clearTimeout(releaseTimer);
  releaseTimer = setTimeout(() => {
    isPressed = false;
    drawWaiting();
  }, delay);
}

// Another project opens: nothing of the last one is drawn or held any more.
function dropPress() {
  clearTimeout(releaseTimer);
  isPressed = false;
  waitingDraws.clear();
}

function wirePress() {
  const on = (type, listener) => document.addEventListener(type, listener, true);
  const isSpace = (e) => e.key === " " || e.code === "Space";
  on("pointerdown", (e) => { if (e.isPrimary && e.button === 0) press(); });
  on("pointerup", (e) => { if (e.isPrimary) release(100); });
  on("pointercancel", (e) => { if (e.isPrimary) release(100); });
  on("keydown", (e) => { if (isSpace(e)) press(); });
  on("keyup", (e) => { if (isSpace(e)) release(100); });
  on("click", () => release(0));
  // The list of a select can swallow the pointerup.
  on("change", (e) => { if (e.target.matches("select")) release(0); });
  on("pointermove", (e) => { if (e.pointerType === "mouse" && !e.buttons) release(0); });
  window.addEventListener("blur", () => release(0));
}

function selectTrack(name, section = null, openEditor = false) {
  state.selected = name;
  selectSection(section);
  showPane("inspector");
  if (openEditor && $("back-tracks").offsetWidth) {
    $("pane-inspector").focus({ preventScroll: true });
    scrollBelowTransport($("back-tracks").parentElement);
  }
}

function selectSection(name) {
  state.selectedSection = name;
  showSectionBar();
  tickChords(chordSection(), state.time);
  showTrackSelection();
  showInspector();
}

// ----- edits ------------------------------------------------------------------------------

let editChain = Promise.resolve();
let busyCount = 0;
let editsPending = 0;
const delayedEdits = new Map();
let failedEdits = 0;
let isContactLost = false; // the last failed edit got no answer
const hasPendingEdits = () => Boolean(state.typing || editsPending || delayedEdits.size);

function showDraftState() {
  const stateText = document.body.dataset.draft ? "Fix score text" : state.typing ? "Unsaved text" : editsPending || delayedEdits.size ? "Saving…" : "Autosaved";
  $("draft-state").textContent = state.score ? `Draft · ${stateText}` : "";
  $("draft-state").classList.toggle("pending", stateText !== "Autosaved");
  ctx.onDraftState?.();
}

// Process edits and history selections in order. Navigation waits for this queue too.
function serial(fn) {
  editChain = editChain.then(fn, fn);
  return editChain;
}

// Group rapid changes to one control. A save or navigation must queue them before it reads the draft.
function delayEdit(control, delay, apply) {
  clearTimeout(delayedEdits.get(control)?.timer);
  const run = () => {
    delayedEdits.delete(control);
    const result = apply();
    showDraftState();
    drawWaiting();
    return result;
  };
  if (!delay) return run();
  delayedEdits.set(control, { run, timer: setTimeout(run, delay) });
  showDraftState();
}

function flushEdits() {
  for (const { run, timer } of delayedEdits.values()) {
    clearTimeout(timer);
    run();
  }
  return flushScoreText();
}

// Wait for any edits still waiting for autosave before checking, saving or downloading.
async function draftVersion() {
  const session = state.session?.id;
  const failures = failedEdits;
  const savingText = flushEdits();
  await editChain;
  if (savingText) await savingText;
  if (session !== state.session?.id) throw new Error("Another session opened. Try again.");
  if (failures !== failedEdits && isContactLost) throw new Error("The edit was not saved: no contact with the program. Try again.");
  const unsaved = refusedStepsMessage() || keptChordsMessage();
  if (unsaved) throw new Error(unsaved);
  if (hasPendingEdits() || failures !== failedEdits) throw new Error("The edit was not saved. Fix or revert it first.");
  return state.score?.version;
}

// `data-busy` on <body> while an edit or a render is under way (tests and screenshots wait on it).
function busy(delta) {
  busyCount += delta;
  if (busyCount > 0) document.body.dataset.busy = "1";
  else delete document.body.dataset.busy;
}

const TEXT_PROBLEMS = "the score file has typed text with problems: fix or revert it first";
const sectionNames = () => JSON.stringify(outline()?.sections.map((s) => s.name) ?? []);

// Autosave edits in order. A refused edit resolves to {ok: false, problems}. An edit that names a
// section by its index is refused when the score text saved before it changed the sections.
function commit(ops, label, beforeShow) {
  const byIndex = ops.some((o) => o.op === "add_section" || o.path?.startsWith("sections["));
  const sections = state.typing && byIndex ? sectionNames() : null;
  return commitWith((version) => {
    if (sections !== null && sections !== sectionNames()) return refuse("The sections changed. Try again.");
    return api.edit(version, ops, label);
  }, beforeShow);
}

// Save waiting score text first, then what `send` asks on top of it. While that text is not saved
// the edit is refused, as the text would replace it later.
function commitWith(send, beforeShow) {
  const savingText = flushScoreText();
  return queueCommit(async () => {
    const saved = await savingText;
    if (state.typing) {
      const message = document.body.dataset.draft ? TEXT_PROBLEMS : "the typed score text is not saved yet. Try again.";
      return { ...refuse(message), status: saved?.status };
    }
    return send(state.score.version);
  }, beforeShow);
}

// Typed score text (the score file) as the next version, as an edit. The server may have saved one
// of `unanswered`, the texts sent whose reply has not arrived.
function commitText(text, unanswered) {
  return queueCommit(async (version) => {
    if (unanswered.size) {
      const doc = await api.openSession(state.session.id);
      if (doc.score?.text === text && doc.score.version !== version) return { ...doc, ok: true };
      if (unanswered.has(doc.score?.text)) version = doc.score.version;
    }
    unanswered.add(text);
    try {
      const r = await api.text(version, text);
      unanswered.clear();
      return r;
    } catch (err) {
      if (err.status !== 0) unanswered.delete(text);
      throw err;
    }
  });
}

function queueCommit(send, beforeShow) {
  const session = state.session?.id;
  const run = async () => {
    if (!state.score) return { ok: false, problems: [{ where: "", message: "no score open" }] };
    // typed text with problems in the score file waits: a control reached by keyboard does not
    // replace it (the score file's own text is committed once it is valid, the mark gone)
    if (document.body.dataset.draft) {
      status(TEXT_PROBLEMS, "error");
      return refuse(TEXT_PROBLEMS);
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
      return { ok: false, status: err.status, problems: [{ where: "", message: err.message }] };
    }
  };
  busy(1);
  editsPending++;
  showDraftState();
  return serial(async () => {
    const result = await run();
    if (!result.ok) {
      failedEdits++;
      isContactLost = result.status === 0;
    }
    return result;
  }).finally(() => {
    busy(-1);
    editsPending--;
    showDraftState();
    drawWaiting();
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

// Library takes always keep the full score independently of the player's section, mutes and position.
async function ensureRender(version, onJob, cancelled) {
  const session = state.session.id;
  const stale = () => state.session?.id !== session || state.score?.version !== version || cancelled?.();
  const r = await api.render(version, null, [], false, null, stale, onJob);
  if (stale() || r.stale) throw new Error("The score or render changed. Try again.");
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
  flushEdits();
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

// A new piece: what was being listened to (loop, mutes, A/B) starts afresh.
function resetListening() {
  Object.assign(state, { render: null, loop: null, selected: null, selectedSection: null, time: 0, seekAfter: null });
  showPane("inspector");
  $("arrangement").scrollTo(0, 0);
  $("strip-problem").hidden = true;
  setHelp(false);
  state.mute.clear();
  state.solo.clear();
  state.ab.on = false;
  state.ab.version = null;
  state.variation = null;
}

// Whether the studio is on screen (the Synth Music screen): its keys act only then.
const isShown = () => $("synth-music-studio").offsetParent !== null && !$("library-dialog").open;
// Bootstrap marks <body> from the moment a dialog such as #confirm-dialog starts to open.
const hasShortcuts = () => isShown() && !document.body.classList.contains("modal-open");

const ctx = {
  state, outline, commit, commitText, commitWith, check, status, problem, colour, clock, setLoop, seekTo, refreshAudio, selectTrack, selectSection, chordSection, showEnergy,
  show, whenReleased, storage, openProject, player, playingVersion, versionName, play, ensureRender, showDraftState, focusByPointer: () => focusByPointer(), isShown, hasShortcuts,
  serial, draftVersion, finishDraft, hasPendingEdits, delayEdit, flushEdits, scrollBelowTransport,
};

// ----- inspector, score file and notes ------------------------------------------------------

function scrollBelowTransport(element) {
  const main = $("app-main");
  main.scrollTop += element.getBoundingClientRect().top - main.getBoundingClientRect().top - document.querySelector(".studio .transport").offsetHeight;
}

function showPane(name) {
  $("work").dataset.pane = name;
  for (const b of $("pane-tabs").querySelectorAll(".pane-tab")) {
    b.setAttribute("aria-selected", String(b.dataset.pane === name));
    b.tabIndex = b.dataset.pane === name ? 0 : -1;
  }
}

function wirePanes() {
  $("back-tracks").addEventListener("click", () => {
    const active = $("tracks").querySelector('.track[aria-current="true"]');
    const target = active?.querySelector('.track-section[aria-pressed="true"]') || active?.querySelector(".name") || $("add-track");
    target.focus({ preventScroll: true });
    target.scrollIntoView({ block: "center", inline: "nearest" });
    scrollBelowTransport($("work"));
  });
  $("yaml-toggle").addEventListener("click", () => {
    const split = $("work").classList.toggle("split");
    $("yaml-toggle").setAttribute("aria-pressed", String(split));
    if (!split) showPane("inspector");
  });
  $("pane-tabs").addEventListener("click", (e) => {
    const name = e.target.closest(".pane-tab")?.dataset.pane;
    if (name === "inspector") showPane(name);
    else if (name) showTab(name); // the score file / notes tabs, which show their pane
  });
  $("work").addEventListener("keydown", (e) => {
    const list = e.target.closest('[role="tablist"]');
    if (!list) return;
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    const at = tabs.indexOf(e.target);
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (at < 0 || (!step && e.key !== "Home" && e.key !== "End")) return;
    e.preventDefault();
    const next = e.key === "Home" ? tabs[0] : e.key === "End" ? tabs.at(-1) : tabs[(at + step + tabs.length) % tabs.length];
    next.focus();
    next.click();
  });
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
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || !hasShortcuts()) return;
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
      const control = el.closest?.("button, summary, [role=button], [role=tab], [role=option], [role=menuitem], [role=menuitemradio], .cell, [tabindex]");
      if (control && control !== document.body && !focusByPointer()) return;
      e.preventDefault();
      if (!e.repeat) togglePlay();
    } else if (!e.repeat && letterKey(e.key.toLowerCase())) e.preventDefault();
  });
  // a mouse-focused button would also be pressed by the Space's keyup
  document.addEventListener("keyup", (e) => {
    if ((e.key === " " || e.code === "Space") && hasShortcuts() && !e.target.closest?.(TYPING) && focusByPointer()) e.preventDefault();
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
    if (up) {
      retryScoreText();
      reconnect();
    }
  });
}

async function reconnect() {
  if ($("screen-synth-music").hidden) return;
  if (!$("synth-music-library").hidden) return library.refresh();
  if (!isShown() || !state.session || state.typing) return;
  const session = state.session.id;
  try {
    const doc = await api.openSession(session);
    if (isShown() && session === state.session?.id && !state.typing && doc.revision >= state.revision) show(doc);
  } catch (err) {
    status(err.message, "error");
  }
}

function wire() {
  wirePress();
  wireKeys();
  wireHint();
  wireConnection();
  $("back-library").addEventListener("click", async () => {
    try {
      await finishDraft();
      if (isShown()) location.hash = "synth-music";
    } catch (err) {
      status(err.message, "error");
    }
  });
  wireTransport();
  initStrip(ctx);
  initTimeline(ctx);
  initTracks(ctx);
  initInspector(ctx);
  initYamlEditor(ctx);
  initVersions(ctx);
  initCheck(ctx);
  initNotes(ctx);
  initVariations(ctx);
  wirePanes();
  window.webui.askBeforeUnload(() => hasPendingEdits() || hasUnsavedWords() || hasTypedSteps() || hasTypedRowSteps() || hasTypedChords());
}

// A Library action already returned the score. A reload or a history visit opens the
// existing project by id. Neither path creates a project from a URL.
const studioHash = (id) => `#synth-music/studio/${id}`;
let navigation = 0;
let prepared = null;
let openError = "";

async function finishDraft() {
  const version = await draftVersion();
  finishNote();
  return version;
}

async function openProject(load, onShow) {
  const request = navigation;
  const doc = await load();
  if (request !== navigation) return;
  prepared = { doc, onShow };
  location.hash = studioHash(doc.session.id);
}

async function route() {
  const request = ++navigation;
  const screen = $("screen-synth-music");
  const studio = $("synth-music-studio");
  const id = /^studio\/([^/]+)$/.exec(screen.dataset.route || "")?.[1];
  const ready = prepared;
  prepared = null;
  library.hide();
  if (!studio.hidden) {
    if (studio.contains(document.activeElement)) document.activeElement.blur();
    stopPlayback();
    player.clear();
    studio.hidden = true;
    if (screen.hidden) flushEdits();
  }
  if (screen.hidden) return;
  $("app-main").scrollTop = 0;
  try {
    if (state.session) await finishDraft();
  } catch (err) {
    if (request !== navigation) return;
    if (id !== state.session.id) location.replace(studioHash(state.session.id));
    else {
      studio.hidden = false;
      status(err.message, "error");
    }
    return;
  }
  if (request !== navigation) return;
  if (!id) {
    library.show(openError);
    openError = "";
    return;
  }
  busy(1);
  try {
    if (!state.patches) state.patches = await api.patches();
    if (request !== navigation) return;
    const opening = ready?.doc.session.id === id ? ready : null;
    const doc = opening ? opening.doc : await api.openSession(id);
    if (request !== navigation) return;
    api.useSession(id);
    studio.hidden = false;
    resetListening();
    dropPress();
    show(doc);
    showMuted();
    restoreVariations();
    status("");
    if (opening?.onShow) opening.onShow();
    else $("back-library").focus({ preventScroll: true });
  } catch (err) {
    if (request !== navigation) return;
    studio.hidden = true;
    openError = err.message;
    location.replace("#synth-music");
  } finally {
    busy(-1);
  }
}

wire();
const library = initLibrary(ctx);
document.addEventListener("webui:route", route);
route();
