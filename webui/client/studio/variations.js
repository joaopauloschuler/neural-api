// Variations: one click makes four siblings of the current version, each a different kind of
// change (harmony, pattern, mix, energy), rendered and then checked by the server as tasks in the
// compute lane (one after another, shown in Activity) and shown side by side. ▶ plays one at the
// same moment as what was playing (again: back to the current version); Keep makes it the next
// version; More like this makes four variations of it; Shuffle four others of the same version (a
// counter: reproducible). Labels, errors and the check's words go in as text only (dom.js html).

import { api } from "./api.js";
import { fetchLevels, levelPicture, onThemeChange } from "./check.js";
import { html } from "./dom.js";

const $ = (id) => document.getElementById(id);
const MARK = { ok: "✓", note: "•", fix: "!" };
const KINDS = ["harmony", "pattern", "mix", "energy"];
const POLL_MS = 600;
const POLL_HIDDEN_MS = 5000; // a hidden tab, the studio not shown, or after a failed request
const STORE = "webui.synth.studio.variations"; // the batch shown, so a reload shows it again
const MAX_SHUFFLE = 999; // variations.py MAX_SHUFFLE (the server refuses more)
const READY_TITLE = "Four variations of the current version (another voicing, an altered figure, a darker or brighter mix, another arrangement), rendered and checked side by side (V)";

let ctx = null;
let batch = null;        // the batch shown (the server's document)
let batchSession = null; // the session it belongs to
let polling = 0;
let starting = false;    // a request for a batch is on its way
let refused = null;      // {session, version, message}: the server found nothing to vary in that version
const levelsByKey = new Map(); // spectrogram levels of the cards' checks, by render key: the request's promise

function setBusy(on) {
  if (on) document.body.dataset.variations = "running";
  else if (batch) document.body.dataset.variations = batch.state;
  else delete document.body.dataset.variations;
}

// The candidate playing, as "b0002/c", or null.
export function auditionId() {
  return ctx?.state.variation ?? null;
}

// Back to the current version (a new version, undo, A/B...): no candidate plays any more.
export function stopAudition(refresh = false) {
  if (!ctx.state.variation) return;
  ctx.state.variation = null;
  ctx.state.variationLabel = null;
  if (batch) draw();
  if (refresh) ctx.refreshAudio();
}

function baseWords(doc) {
  if (doc.base?.batch) return `more like ${doc.base.letter} of ${doc.base.batch}`;
  return `of ${ctx.versionName(doc.root)}`;
}

function stateNode(item) {
  const check = item.check;
  if (item.status === "failed") return html`<span class="v-fail">failed: ${item.error || ""}</span>`;
  if (check) return html`<span class="v-verdict ${check.level}"><i aria-hidden="true">${MARK[check.level]}</i> ${check.verdict}</span>`;
  const words = { checking: "checking…", rendered: "rendered · check waiting", rendering: "rendering…" }[item.status] || "waiting";
  return html`<span class="dim">${words}</span>`;
}

function madeWords(render) {
  if (!render) return "";
  if (render.cached) return "from the cache";
  const scaled = render.scaled?.length ? ` · ${render.scaled.join(", ")} at the new volume` : "";
  const secs = `${Number(render.render_seconds || 0).toFixed(1)} s`;
  return render.tracks?.length ? `${render.tracks.join(", ")} rendered${scaled}, mixed: ${secs}` : `stems kept${scaled}, mixed in ${secs}`;
}

function keepLabel(item) {
  return item.kept == null ? "Keep" : "Open";
}

function cardNode(item) {
  const id = `${batch.id}/${item.letter}`;
  const playing = ctx.state.variation === id;
  const check = item.check;
  const nums = check ? check.headline.filter((h) => h.name !== "loudness").map((h) =>
    html`<span class="num ${h.level}" title="${h.title}"><span class="dim">${h.name}</span> ${h.value}</span>`) : [];
  // a stopped batch's candidate not rendered yet plays all the same (rendered when asked for)
  const ready = item.status !== "failed" && (Boolean(item.render) || batch.state !== "running");
  const why = item.status === "failed" ? "This candidate failed: it cannot be played or kept" : "Rendering first: it plays once rendered";
  const kept = item.kept != null;
  // the kind's colour comes from a class (the page's CSP allows no inline styles)
  const kind = KINDS.includes(item.kind) ? item.kind : "pattern";
  const card = html`<article class="v-card kind-${kind}${playing ? " playing" : ""}${kept ? " kept" : ""}" data-letter="${item.letter}" data-status="${item.status}">
    <header><span class="v-letter">${item.letter}</span><span class="v-kind">${item.kind}</span>${kept ? html`<span class="v-kept">Kept</span>` : ""}</header>
    <p class="var-label" title="${item.label}">${item.label}</p>
    <div class="v-state">${stateNode(item)}</div>
    <div class="v-nums">${nums}</div>
    ${check?.image ? html`<canvas class="v-spectro" data-key="${check.key}" role="img" aria-label="Spectrogram of variation ${item.letter}"></canvas>` : html`<div class="v-spectro pending" aria-hidden="true"></div>`}
    <div class="v-made dim">${madeWords(item.render)}</div>
    <div class="v-acts">
      <button type="button" class="btn small v-play" data-act="play" aria-pressed="${playing}" disabled="${!ready}"
        title="${!ready ? why : playing ? "Back to the current version, at the same moment" : "Play this variation at the same moment (click again: back to the current version)"}">${playing ? "■ back" : "▶ Play"}</button>
      <button type="button" class="btn small primary v-keep" data-act="keep" disabled="${!ready}" title="${!ready ? why : kept ? "Open this saved variation" : "Save this variation and open it"}">${keepLabel(item)}</button>
      <button type="button" class="btn small v-more" data-act="more" title="Four new variations of this one">More like this</button>
    </div>
  </article>`;
  return card;
}

// The cards' spectrograms: each check's levels asked for once, drawn in the theme's colours.
async function paintSpectrograms() {
  for (const canvas of $("variations-cards").querySelectorAll("canvas[data-key]")) {
    const key = canvas.dataset.key;
    // the promise is kept at once, so a redraw before the answer asks no second time
    if (!levelsByKey.has(key)) levelsByKey.set(key, fetchLevels(key));
    let lv;
    try {
      lv = await levelsByKey.get(key);
    } catch {
      levelsByKey.delete(key); // asked again at the next drawing
      continue; // the card keeps its verdict and numbers without the picture
    }
    if (!canvas.isConnected) continue;
    canvas.width = lv.columns;
    canvas.height = lv.rows;
    const g = canvas.getContext("2d");
    g.putImageData(levelPicture(g, lv), 0, 0);
  }
}

function remember() {
  ctx.storage(STORE, batch ? JSON.stringify({ session: batchSession, batch: batch.id }) : "");
}

function draw() {
  const panel = $("variations-panel");
  if (!batch) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const running = batch.state === "running";
  const t = batch.timing || {};
  const timing = running ? "" : ` · rendered in ${t.render ?? "–"} s, checked in ${t.check ?? "–"} s`;
  $("variations-title").replaceChildren(html`Variations <span class="dim">${baseWords(batch)}${batch.shuffle ? ` · shuffle ${batch.shuffle}` : ""}</span>`);
  $("variations-chain").textContent = batch.chain?.length ? `after: ${batch.chain.join(" → ")}` : "";
  $("variations-progress").textContent = running ? batch.progress : `${batch.progress}${timing}`;
  $("variations-progress").classList.toggle("busy", running);
  const last = (batch.shuffle || 0) >= MAX_SHUFFLE;
  $("variations-shuffle").disabled = last;
  $("variations-shuffle").title = last ? `Shuffle is a counter from 0 to ${MAX_SHUFFLE}: this is the last one`
    : "Four other variations of the same version (the same shuffle always gives the same four)";
  $("variations-cards").replaceChildren(...batch.items.map(cardNode));
  paintSpectrograms();
  setBusy(running);
}

async function poll(id) {
  clearTimeout(polling);
  try {
    const doc = await api.variationBatch(id);
    if (!batch || batch.id !== id) return;
    const finished = batch.state === "running" && doc.state !== "running";
    batch = doc;
    draw();
    // a hidden tab or another screen asks less often (the batch goes on on the server either way)
    if (doc.state === "running") polling = setTimeout(() => poll(id), document.hidden || !ctx.isShown() ? POLL_HIDDEN_MS : POLL_MS);
    else if (finished) {
      const t = doc.timing || {};
      ctx.status(`variations ${baseWords(doc)}: ${doc.items.length} rendered in ${t.render ?? "–"} s and checked in ${t.check ?? "–"} s`);
    }
  } catch (err) {
    ctx.status(err.message, "error");
    // a lost answer does not freeze the cards: asked again, less often
    if (batch?.id === id && batch.state === "running") polling = setTimeout(() => poll(id), POLL_HIDDEN_MS);
  }
}

async function start(request, words) {
  if (document.body.dataset.draft) {
    ctx.status("the score file has typed text with problems: fix or revert it first", "error");
    return;
  }
  const version = ctx.state.score?.version;
  setBusy(true);
  starting = true;
  showVariationsButton();
  ctx.status(`${words}…`, "busy");
  try {
    stopAudition(true);
    const doc = await api.variations(request);
    batch = doc;
    batchSession = ctx.state.session?.id ?? null;
    remember();
    draw();
    ctx.status(`${words}: ${batch.items.length} made, rendering and checking them`, "busy");
    poll(batch.id);
  } catch (err) {
    // nothing to vary in this version: the button says so until the version changes
    if (err.code === "nothing_to_vary" && !request.batch) refused = { session: ctx.state.session?.id, version, message: err.message };
    ctx.status(err.message, "error");
    setBusy(false);
  } finally {
    starting = false;
    showVariationsButton();
  }
}

function play(item) {
  const id = `${batch.id}/${item.letter}`;
  if (ctx.state.variation === id) {
    stopAudition(true);
    ctx.status("Back to the draft");
    return;
  }
  ctx.state.ab.on = false;
  ctx.state.variation = id;
  ctx.state.variationKeepLabel = keepLabel(item);
  ctx.state.variationLabel = `${item.letter} · ${item.label}`;
  draw();
  ctx.refreshAudio({ play: true });
}

// Save the edits still waiting, then keep the candidate in the page's one queue (app.js `serial`).
async function keep(item) {
  const id = batch.id;
  const session = batchSession;
  if (document.body.dataset.draft) {
    ctx.status("the score file has typed text with problems: fix or revert it first", "error");
    return;
  }
  try {
    await ctx.draftVersion();
  } catch (err) {
    if (session === ctx.state.session?.id) ctx.status(err.message, "error");
    return;
  }
  const kept = await ctx.serial(() => keepNow(session, id, item));
  if (kept && batch?.id === id && batchSession === session) await poll(id);
}

async function keepNow(session, id, item) {
  if (session !== ctx.state.session?.id) return false;
  try {
    const doc = await api.keepVariation(id, item.letter);
    if (doc.stale) return false;
    const before = ctx.state.score?.text ?? null;
    ctx.state.variation = null;
    ctx.state.variationLabel = null;
    ctx.state.ab.on = false;
    ctx.show(doc, before);
    ctx.status(`Kept variation ${item.letter}`);
    return true;
  } catch (err) {
    ctx.status(err.message, "error");
    return false;
  }
}

function onCardClick(e) {
  const button = e.target.closest("button[data-act]");
  if (!button || !batch) return;
  const letter = button.closest(".v-card")?.dataset.letter;
  const item = batch.items.find((i) => i.letter === letter);
  if (!item) return;
  if (button.dataset.act === "play") play(item);
  else if (button.dataset.act === "keep") keep(item);
  else if (button.dataset.act === "more") start({ batch: batch.id, letter }, `four more like ${letter}`);
}

// Why the Variations button cannot be pressed now, or "".
function blockedWhy() {
  const s = ctx.state;
  if (!s.session || !s.score) return "Load a score first";
  if (starting) return "Making the variations…";
  if (document.body.dataset.draft) return "The score file has typed text with problems: fix or revert it first";
  if (s.score.problems?.length) return "Fix the score first";
  if (refused && refused.session === s.session.id && refused.version === s.score.version) return refused.message;
  return "";
}

// A version is shown (an edit, undo, a kept candidate...) or the score file's draft changed: the
// button and the cards' Play state; another session's batch is put away.
export function showVariationsButton() {
  const why = blockedWhy();
  $("variations-btn").disabled = Boolean(why);
  $("variations-btn").title = why || READY_TITLE;
  if (batch && batchSession !== (ctx.state.session?.id ?? null)) {
    clearTimeout(polling);
    batch = null;
    setBusy(false);
  }
  draw();
}

// Show batch `id` of the open session (an earlier one from the list, or the one shown before a
// reload); a batch still running is followed.
export async function openBatch(id) {
  try {
    const doc = await api.variationBatch(id);
    clearTimeout(polling);
    if (batch?.id !== doc.id) stopAudition(true);
    batch = doc;
    batchSession = ctx.state.session?.id ?? null;
    remember();
    draw();
    if (doc.state === "running") poll(id);
  } catch (err) {
    ctx.status(err.message, "error");
  }
}

// After the page (re)loads: the batch that was open in this session, if any.
export function restoreVariations() {
  let saved = null;
  try {
    saved = JSON.parse(ctx.storage(STORE) || "null");
  } catch {
    saved = null;
  }
  if (saved?.batch && saved.session === ctx.state.session?.id) openBatch(saved.batch);
}

// One line per batch: what it varied, its candidates, which was kept.
export function batchLine(b) {
  const what = b.base?.batch ? `more like ${b.base.letter} of ${b.base.batch}` : `of ${ctx.versionName(b.root)}`;
  const kept = b.items.filter((i) => i.kept != null).map((i) => i.letter);
  const kinds = b.items.map((i) => i.kind).join(", ");
  return { what: `${what}${b.shuffle ? ` · shuffle ${b.shuffle}` : ""}`, more: `${kinds}${kept.length ? ` · kept ${kept.join(", ")}` : " · none kept"}` };
}

async function toggleBatches() {
  const list = $("variations-list");
  if (!list.hidden) return closeBatches();
  list.hidden = false;
  $("variations-earlier").setAttribute("aria-expanded", "true");
  list.replaceChildren(html`<li class="menu-head" role="none">loading…</li>`);
  try {
    const all = await api.variationBatches();
    list.replaceChildren(...(all.length ? all.map((b) => {
      const line = batchLine(b);
      return html`<li role="none"><button type="button" class="v-main batch-row${batch?.id === b.id ? " on" : ""}" role="menuitem" data-batch="${b.id}">
        <span class="v-num">${b.id}</span><span class="v-label">${line.what}<br><span class="dim">${line.more}</span></span>
        <span class="v-meta">${String(b.created || "").slice(11, 16)}</span></button></li>`;
    }) : [html`<li class="menu-head" role="none">no batches yet</li>`]));
    list.querySelector("button")?.focus();
  } catch (err) {
    list.replaceChildren(html`<li class="menu-head" role="none">${err.message}</li>`);
  }
}

function closeBatches() {
  $("variations-list").hidden = true;
  $("variations-earlier").setAttribute("aria-expanded", "false");
}

export function initVariations(c) {
  ctx = c;
  ctx.state.variation = null;
  ctx.openBatch = openBatch;
  // A/B (versions.js) ends a candidate's playing: its card's ■ back goes. The hook notes.js set is kept.
  const before = ctx.onAB;
  ctx.onAB = () => {
    before?.();
    if (batch) draw();
  };
  // the cards' spectrograms are in the theme's colours
  onThemeChange(() => {
    if (batch) paintSpectrograms();
  });
  $("variations-earlier").addEventListener("click", toggleBatches);
  $("variations-list").addEventListener("click", (e) => {
    const row = e.target.closest("button[data-batch]");
    if (!row) return;
    closeBatches();
    openBatch(row.dataset.batch);
  });
  $("variations-list").addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeBatches();
      $("variations-earlier").focus();
    }
  });
  document.addEventListener("click", (e) => {
    if (!$("variations-list").hidden && !e.composedPath().some((el) => el.classList?.contains("batches-wrap"))) closeBatches();
  });
  $("variations-btn").addEventListener("click", () => {
    const version = ctx.state.score?.version;
    if (version != null) start({ version }, "Variations of the draft");
  });
  $("variations-shuffle").addEventListener("click", () => {
    if (!batch) return;
    const base = batch.base?.batch ? { batch: batch.base.batch, letter: batch.base.letter } : { version: batch.root };
    start({ ...base, shuffle: (batch.shuffle || 0) + 1 }, "four others");
  });
  $("variations-close").addEventListener("click", () => {
    clearTimeout(polling);
    stopAudition(true);
    batch = null;
    remember();
    draw();
    setBusy(false);
  });
  $("variations-cards").addEventListener("click", onCardClick);
  // typed text with problems in the score file (json_edit.js) disables the button with its reason
  new MutationObserver(() => showVariationsButton()).observe(document.body, { attributes: true, attributeFilter: ["data-draft"] });
}
