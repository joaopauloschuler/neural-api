// The check panel: the check of the current version, asked for after each render plays (the
// server makes it as a task from the stems it keeps, or answers the one it kept; a newer
// version's check replaces an older one still waiting), shown as a verdict and headline numbers
// worked out from its facts and sections (the original's checks.headline), the spectrogram with
// the section marks and the playhead, plain-language advice with [Apply] where the fix is
// mechanical (a new version labelled with the advice), and the full report.

import { api } from "./api.js";
import { html } from "./dom.js";
import { refuse } from "./timeline.js";

const $ = (id) => document.getElementById(id);
const MARK = { ok: "✓", note: "•", fix: "!" };
const CHECK_DELAY_MS = 500; // after a render plays: a burst of edits checks only the last one
// The picture's layout (check.py _LEFT, _LANE): the frequency labels' column, the voice lane.
const LEFT = 34;
const LANE = 46;
const HZ_LINES = [100, 300, 1000, 3000, 10000];

let ctx = null;
let shown = null;     // the check on screen
let wanted = null;    // the version whose check is asked for
let timer = 0;
let levels = null;    // {key, rows, columns, bytes} of the spectrogram drawn

function setState(text, waiting = true) {
  $("check-state").textContent = text;
  $("check-state").classList.toggle("final", !waiting); // no pulsing dot: nothing is being made
  if (text && waiting) document.body.dataset.checking = "1";
  else delete document.body.dataset.checking;
}

// A manual check runs immediately, including when playback has never started.
export function requestCheck(version, delay = CHECK_DELAY_MS) {
  if (version == null) return;
  if (delay && shown) return useEnergy(shown);
  if (wanted && delay) return;
  wanted = { session: ctx.state.session.id, version };
  clearTimeout(timer);
  setState("Checking…");
  timer = setTimeout(run, delay, wanted);
}

function useEnergy(doc) {
  const { score, render } = ctx.state;
  score.energy = doc.facts?.bar_lufs ?? null;
  if (render?.version === doc.version && !render.variation) {
    render.energy = score.energy;
    render.facts_pending = false;
  }
  ctx.showEnergy();
}

// The energy curve of a render that is not the current version's (A/B playing A): from its
// check, asked for quietly; the panel stays as it is.
export function fetchEnergy(r) {
  const done = (energy) => {
    if (ctx.state.render !== r) return;
    r.energy = energy;
    r.facts_pending = false;
    ctx.showEnergy();
  };
  api.check(r.version, () => ctx.state.render !== r)
    .then((doc) => { if (!doc.stale) done(doc.facts?.bar_lufs ?? null); })
    .catch(() => done(null));
}

async function run(request) {
  const stale = () => wanted !== request;
  try {
    let r = await api.check(request.version, stale);
    if (r.stale && !stale()) r = await api.check(request.version, stale);
    if (stale()) return;
    if (r.stale) setState("Another request replaced this check. Try again.", false);
    else show(r);
  } catch (err) {
    if (!stale()) setState(err.message, false);
  } finally {
    if (!stale()) wanted = null;
  }
}

// The numbers shown first, each {name, value, level, title}: the voice range, the bass, the highs,
// the lift (or the build) of a section, the loudness (checks.headline of the original).
function headline(check) {
  const f = check.facts || {};
  const findings = check.findings || [];
  const level = {};
  for (const x of findings) if (x.topic !== "sections") level[x.topic] = x.level;
  const out = [];
  if (typeof f.voice_share === "number") out.push({ name: "voice", value: `${(100 * f.voice_share).toFixed(0)} %`, level: level["voice range"] || "ok", title: "share of the sound in the voice's range (300 Hz-3 kHz); the loudest bar there must stay under the limit" });
  if (typeof f.bass_share === "number") out.push({ name: "bass", value: `${(100 * f.bass_share).toFixed(0)} %`, level: level.bass || "ok", title: "share of the power under 150 Hz" });
  if (typeof f.highs_db === "number") out.push({ name: "highs", value: `${f.highs_db.toFixed(0)} dB`, level: level.highs || "ok", title: "level above 5 kHz against the whole" });
  for (const row of check.sections || []) {
    for (const [fact, name] of [["lift_db", "lift"], ["build_db", "build"]]) {
      if (typeof row[fact] !== "number") continue;
      const words = findings.filter((x) => x.topic === "sections" && x.text.startsWith(`the ${row.name} `));
      const worst = words.some((x) => x.level === "fix") ? "fix" : words.some((x) => x.level === "note") ? "note" : "ok";
      out.push({ name, value: `${row[fact] >= 0 ? "+" : ""}${row[fact].toFixed(1)} dB`, level: worst, title: `the ${row.name}: ${words.map((x) => x.text).join("; ")}` });
    }
  }
  if (typeof f.lufs === "number") out.push({ name: "loudness", value: `${f.lufs.toFixed(1)} LUFS`, level: "ok", title: `integrated, as a video plays it at volume 0; true peak ${(f.true_peak ?? 0).toFixed(1)} dBTP` });
  return out;
}

function headlineHtml(doc) {
  return doc.headline.map((h) => html`<span class="num ${h.level}" title="${h.title}"><span class="dim">${h.name}</span> ${h.value}${h.level === "ok" ? "" : html` <i aria-label="${h.level}">${MARK[h.level]}</i>`}</span>`);
}

// Advice: each finding that is not ok, its words, its lines and the [Apply] buttons.
function adviceHtml(doc) {
  const items = doc.findings.map((f, i) => ({ ...f, i })).filter((f) => f.level !== "ok");
  if (!items.length) {
    return html`<p class="all-good">${MARK.ok} Nothing to change: it leaves room for the voice, its loudness is steady and its sections do what they are for.</p>`;
  }
  const current = ctx.state.score?.version === doc.version && !document.body.dataset.draft;
  const reason = document.body.dataset.draft
    ? "The score file has typed text with problems: fix or revert it first"
    : "This check is of another version: play the current one to check it";
  return html`${items.map((f) => {
    const lines = (f.fixes || []).map((text, k) => {
      const edits = (f.edits || []).filter((e) => e.fix === k);
      const buttons = edits.map((e) => html`<button type="button" class="btn small apply" data-edit="${e.id}" disabled="${!current}"
          title="${current ? `Update the draft with ${e.ops.map((o) => `${o.path} = ${JSON.stringify(o.value)}`).join("; ")}` : reason}">Apply: ${e.label}</button>`);
      return html`<li><span class="fix-text">${codeWords(text)}</span>${buttons.length ? html`<span class="applies">${buttons}</span>` : ""}</li>`;
    });
    return html`<div class="finding ${f.level}"><div class="f-head"><span class="badge ${f.level}">${f.level === "fix" ? "fix" : "note"}</span> <b>${f.topic}</b></div>
      <p>${codeWords(f.text)}</p>${lines.length ? html`<ul>${lines}</ul>` : ""}</div>`;
  })}`;
}

// The advice's `score keys` in backticks as code.
function codeWords(text) {
  return String(text).split("`").map((part, i) => (i % 2 ? html`<code>${part}</code>` : part));
}

function show(doc) {
  ctx.onCheck?.();
  shown = { ...doc, session: ctx.state.session.id, headline: headline(doc), image: null };
  setState("");
  const panel = $("check-panel");
  $("check-toggle").disabled = false;
  setOpen(ctx.storage("webui.synth.studio.check-open") === "1");
  panel.dataset.level = doc.level;
  $("check-verdict").replaceChildren(html`<i aria-hidden="true">${MARK[doc.level]}</i> ${doc.verdict}`);
  $("check-verdict").title = `Checked in ${doc.timings?.check ?? "?"} s`;
  $("check-headline").replaceChildren(...headlineHtml(shown));
  const advice = doc.findings.filter((f) => f.level !== "ok").length;
  $("check-toggle-count").textContent = advice ? ` · ${advice} advice` : "";
  $("check-advice").replaceChildren(adviceHtml(shown));
  $("check-report").textContent = doc.text || "";
  useEnergy(doc);
  showSpectrogram(shown);
}

// The spectrogram of `doc`: its levels asked for once per check, then drawn.
async function showSpectrogram(doc) {
  const figure = $("check-spectro");
  if (!doc.spectrogram) {
    figure.hidden = true;
    return;
  }
  try {
    const next = levels?.key === doc.key ? levels : await fetchLevels(doc.key);
    if (shown !== doc) return;
    levels = next;
  } catch (err) {
    if (shown !== doc) return;
    figure.hidden = true;
    setState(`spectrogram: ${err.message}`, false);
    return;
  }
  figure.hidden = false;
  draw(doc);
  tickCheck(ctx.state.time);
}

// The kept spectrogram of render `key` (GET spectrogram): {key, rows, columns, bytes}, a level 0-255 per value.
export async function fetchLevels(key) {
  const r = await api.spectrogram(key);
  const text = atob(r.levels);
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  return { key, rows: r.rows, columns: r.columns, bytes };
}

// Levels `lv` (fetchLevels) as an image of context `g` in the theme's colours: the check panel's
// spectrogram and a variation card's.
export function levelPicture(g, lv) {
  const lut = palette();
  const picture = g.createImageData(lv.columns, lv.rows);
  for (let i = 0; i < lv.bytes.length; i++) {
    const v = lv.bytes[i] * 3;
    picture.data[i * 4] = lut[v];
    picture.data[i * 4 + 1] = lut[v + 1];
    picture.data[i * 4 + 2] = lut[v + 2];
    picture.data[i * 4 + 3] = 255;
  }
  return picture;
}

// A CSS colour (a custom property such as "--accent") as [r, g, b].
function rgbOf(name) {
  const probe = document.createElement("span");
  probe.style.color = `var(${name})`;
  $("check-spectro").append(probe);
  const found = getComputedStyle(probe).color.match(/[\d.]+/g) || ["0", "0", "0"];
  probe.remove();
  return found.slice(0, 3).map(Number);
}

// The colour of each level 0-255: from the panel's background through the theme's colours.
function palette() {
  const stops = ["--surface", "--c3", "--accent", "--secondary", "--text"].map(rgbOf);
  const out = new Uint8ClampedArray(256 * 3);
  for (let v = 0; v < 256; v++) {
    const pos = (v / 255) * (stops.length - 1);
    const i = Math.min(Math.floor(pos), stops.length - 2);
    const t = pos - i;
    for (let c = 0; c < 3; c++) out[v * 3 + c] = stops[i][c] * (1 - t) + stops[i + 1][c] * t;
  }
  return out;
}

// The picture (check.py _row_image): the spectrogram with the voice band's edges, the seconds and
// the section marks, and under it the lane of each bar's level in the voice's range against the limit.
function draw(doc) {
  const s = doc.spectrogram;
  const canvas = $("check-canvas");
  const width = LEFT + levels.columns + 4;
  const height = levels.rows + LANE;
  canvas.width = width;
  canvas.height = height;
  canvas.setAttribute("aria-label", `Spectrogram of the current draft with section marks and voice levels`);
  doc.image = { left: LEFT, width, px_per_second: s.px_per_second };
  const g = canvas.getContext("2d");
  const colour = (name) => `rgb(${rgbOf(name).join(",")})`;
  g.fillStyle = colour("--surface");
  g.fillRect(0, 0, width, height);
  g.putImageData(levelPicture(g, levels), LEFT, 0);
  g.font = "10px sans-serif";
  g.textBaseline = "middle";
  // the rows' frequencies: np.geomspace(top, bottom, rows)
  const rowOf = (hz) => Math.round((Math.log(hz / s.top_hz) / Math.log(s.bottom_hz / s.top_hz)) * (levels.rows - 1));
  for (const hz of HZ_LINES) {
    const y = rowOf(hz) + 0.5;
    const voice = hz === 300 || hz === 3000;
    g.strokeStyle = colour(voice ? "--c1" : "--dim");
    g.setLineDash(voice ? [1, 5] : [1, 3]);
    g.beginPath();
    g.moveTo(LEFT, y);
    g.lineTo(LEFT + levels.columns, y);
    g.stroke();
    g.fillStyle = colour("--dim");
    g.fillText(hz < 1000 ? String(hz) : `${hz / 1000}k`, 2, y);
  }
  g.setLineDash([]);
  g.strokeStyle = g.fillStyle = colour("--text");
  g.textBaseline = "alphabetic";
  for (let t = 0; t <= doc.seconds; t += 10) {
    const x = LEFT + Math.floor(t * s.px_per_second) + 0.5;
    g.beginPath();
    g.moveTo(x, levels.rows - 5);
    g.lineTo(x, levels.rows);
    g.stroke();
    g.fillText(`${t}s`, x + 2, levels.rows - 3);
  }
  g.textBaseline = "top";
  for (const section of doc.sections || []) {
    const x = LEFT + Math.floor(section.start * s.px_per_second) + 0.5;
    g.beginPath();
    g.moveTo(x, 0);
    g.lineTo(x, height);
    g.stroke();
    g.fillText(section.name, x + 3, 2);
  }
  // the lane: each bar's voice-range level, in the warning colour above the limit
  const bars = doc.facts?.bar_voice_db || [];
  const [beats, unit] = String(doc.facts?.time || "4/4").split("/").map(Number);
  const barSeconds = (beats * 60 * 4) / (unit * (doc.facts?.tempo || 120));
  const low = s.voice_limit_db - 20;
  const high = s.voice_limit_db + 4;
  const yOf = (db) => levels.rows + LANE - 4 - Math.round(((Math.min(Math.max(db, low), high) - low) / (high - low)) * (LANE - 8));
  const over = colour("--accent");
  const under = colour("--c1");
  bars.forEach((db, k) => {
    if (typeof db !== "number") return;
    const x0 = LEFT + Math.floor(k * barSeconds * s.px_per_second);
    const x1 = LEFT + Math.floor((k + 1) * barSeconds * s.px_per_second) - 1;
    g.fillStyle = db > s.voice_limit_db ? over : under;
    g.fillRect(x0, yOf(db), Math.max(1, x1 - x0 + 1), levels.rows + LANE - 4 - yOf(db));
  });
  const limitY = yOf(s.voice_limit_db);
  g.strokeStyle = g.fillStyle = colour("--secondary");
  g.lineWidth = 2;
  g.beginPath();
  g.moveTo(LEFT, limitY);
  g.lineTo(LEFT + levels.columns, limitY);
  g.stroke();
  g.lineWidth = 1;
  g.textBaseline = "bottom";
  g.fillText("limit", LEFT + levels.columns - 30, limitY - 2);
  g.fillStyle = colour("--dim");
  g.textBaseline = "top";
  g.fillText("voice", 2, levels.rows + 4);
  g.fillText("range", 2, levels.rows + 16);
}

// The playhead on the spectrogram.
export function tickCheck(seconds) {
  if (!shown?.image) return;
  const img = shown.image;
  const x = (img.left + seconds * img.px_per_second) / img.width;
  const head = $("check-playhead");
  head.hidden = !(x >= 0 && x <= 1);
  head.style.left = `${(100 * x).toFixed(3)}%`;
}

// A new version is shown: the advice buttons apply only to the version checked.
export function showCheckVersion() {
  const { session, score } = ctx.state;
  const current = (doc) => doc?.version === score?.version && doc?.session === session?.id;
  $("run-check").disabled = !score?.outline;
  if (current(shown)) {
    $("check-advice").replaceChildren(adviceHtml(shown));
    useEnergy(shown);
  } else {
    shown = null;
    $("check-toggle").disabled = true;
    $("check-toggle").setAttribute("aria-expanded", "false");
    $("check-body").hidden = true;
    $("check-spectro").hidden = true;
    $("check-verdict").replaceChildren();
    $("check-toggle-count").textContent = "";
  }
  if (!current(wanted)) {
    clearTimeout(timer);
    wanted = null;
    setState("");
  }
}

function setOpen(open) {
  $("check-body").hidden = !open;
  $("check-toggle").setAttribute("aria-expanded", String(open));
  ctx.storage("webui.synth.studio.check-open", open ? "1" : "0");
}

async function apply(id, button) {
  const doc = shown;
  button.disabled = true;
  button.title = "Updating the draft";
  const r = await ctx.commitWith((version) => (version === doc.version
    ? api.applyCheck(version, doc.key, id)
    : refuse("The draft changed. Check it again.")));
  if (!r.ok && shown === doc) $("check-advice").replaceChildren(adviceHtml(shown));
}

export function initCheck(c) {
  ctx = c;
  $("check-toggle").addEventListener("click", () => setOpen($("check-body").hidden));
  $("run-check").addEventListener("click", async () => {
    try {
      requestCheck(await ctx.draftVersion(), 0);
    } catch (err) {
      setState(err.message, false);
    }
  });
  $("check-advice").addEventListener("click", (e) => {
    const button = e.target.closest("button.apply");
    if (button && !button.disabled && shown) apply(button.dataset.edit, button);
  });
  $("check-spectro").addEventListener("click", (e) => {
    if (!shown?.image) return;
    const rect = $("check-canvas").getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * shown.image.width;
    const seconds = (px - shown.image.left) / shown.image.px_per_second;
    if (seconds >= 0) ctx.seekTo(seconds);
  });
  // The theme switch changes the colours: drawn again.
  onThemeChange(() => {
    if (shown?.image && levels?.key === shown.key) draw(shown);
  });
}

// Calls `fn` after every theme switch (the pictures drawn in the theme's colours: the check's
// spectrogram, the variation cards').
export function onThemeChange(fn) {
  new MutationObserver(fn).observe(document.documentElement, { attributes: true, attributeFilter: ["data-bs-theme"] });
}
