// The check panel: the check of the current version, which here comes with
// each render (the render answer's `check`), shown as a verdict and headline numbers worked out
// from its facts and sections (the original's checks.headline), and plain-language advice. The
// spectrogram, the full report and [Apply] (the original's mechanical fixes) come with task S13.

import { api } from "./api.js";
import { html } from "./dom.js";

const $ = (id) => document.getElementById(id);
const MARK = { ok: "✓", note: "•", fix: "!" };

let ctx = null;
let shown = null;     // the check on screen

function setState(text) {
  $("check-state").textContent = text;
  if (text) document.body.dataset.checking = "1";
  else delete document.body.dataset.checking;
}

// The check of version `number`, from its render answer `r` (null: none came with it).
export function requestCheck(number, r = null) {
  if (number == null) return;
  if (!r?.check) {
    if (shown && shown.version !== number) $("check-panel").classList.add("stale");
    return;
  }
  show(checkDoc(number, r.check));
}

// What the panel shows of a check (the original's checks.report_doc, without the picture and the
// full report): the level, the headline numbers, the findings.
function checkDoc(version, check) {
  const findings = check.findings || [];
  const level = findings.some((f) => f.level === "fix") ? "fix" : findings.some((f) => f.level === "note") ? "note" : "ok";
  return { version, verdict: check.verdict, level, headline: headline(check), findings, timings: check.timings };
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

// Advice: each finding that is not ok, its words, its lines and the [Apply] buttons (S13).
function adviceHtml(doc) {
  const items = doc.findings.map((f, i) => ({ ...f, i })).filter((f) => f.level !== "ok");
  if (!items.length) {
    return html`<p class="all-good">${MARK.ok} Nothing to change: it leaves room for the voice, its loudness is steady and its sections do what they are for.</p>`;
  }
  const current = ctx.state.score?.version === doc.version && !document.body.dataset.draft;
  return items.map((f) => {
    const lines = (f.fixes || []).map((text, k) => {
      const edits = (f.edits || []).filter((e) => e.fix === k);
      const buttons = edits.map((e) => html`<button class="btn small apply" data-edit="${e.id}" disabled="${!current}"
          title="${current ? `Make a new version with: ${e.ops.map((o) => `${o.path} = ${JSON.stringify(o.value)}`).join("; ")}` : "This check is of another version: check the current one first"}">Apply: ${e.label}</button>`);
      return html`<li><span class="fix-text">${codeWords(text)}</span>${buttons.length ? html`<span class="applies">${buttons}</span>` : ""}</li>`;
    });
    return html`<div class="finding ${f.level}"><div class="f-head"><span class="badge ${f.level}">${f.level === "fix" ? "fix" : "note"}</span> <b>${f.topic}</b></div>
      <p>${codeWords(f.text)}</p>${lines.length ? html`<ul>${lines}</ul>` : ""}</div>`;
  });
}

// The advice's `score keys` in backticks as code.
function codeWords(text) {
  return String(text).split("`").map((part, i) => (i % 2 ? html`<code>${part}</code>` : part));
}

function show(doc) {
  shown = doc;
  setState("");
  const panel = $("check-panel");
  panel.classList.remove("stale");
  panel.dataset.level = doc.level;
  $("check-verdict").replaceChildren(html`<i aria-hidden="true">${MARK[doc.level]}</i> ${doc.verdict}`);
  $("check-verdict").title = `the check of v${doc.version}, made in ${doc.timings?.total ?? "?"} s with its render`;
  $("check-headline").replaceChildren(...headlineHtml(doc));
  const advice = doc.findings.filter((f) => f.level !== "ok").length;
  $("check-toggle-count").textContent = advice ? ` · ${advice} advice` : "";
  $("check-for").textContent = `v${doc.version}`;
  $("check-advice").replaceChildren(adviceHtml(doc));
  tickCheck(ctx.state.time);
}

// The playhead on the spectrogram (S13: no spectrogram yet).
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
  if (shown) $("check-advice").replaceChildren(adviceHtml(shown));
  if (shown && ctx.state.score?.version !== shown.version) $("check-panel").classList.add("stale");
  else if (shown) $("check-panel").classList.remove("stale");
}

function setOpen(open) {
  $("check-body").hidden = !open;
  $("check-toggle").setAttribute("aria-expanded", String(open));
  ctx.storage("webui.synth.studio.check-open", open ? "1" : "0");
}

async function apply(id, button) {
  const doc = shown;
  button.disabled = true;
  const r = await ctx.commitWith(() => api.applyCheck(doc.version, doc.key, id));
  if (!r.ok) button.disabled = false;
}

export function initCheck(c) {
  ctx = c;
  $("check-toggle").addEventListener("click", () => setOpen($("check-body").hidden));
  setOpen(ctx.storage("webui.synth.studio.check-open") === "1");
  $("check-advice").addEventListener("click", (e) => {
    const button = e.target.closest("button.apply");
    if (button && shown) apply(button.dataset.edit, button);
  });
}
