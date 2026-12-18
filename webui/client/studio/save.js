// Save: the current version as audio or as its score, with the original's export choices
// (exports.js of the original, folded in here; the buttons say Save). Audio is WAV ("Save") or
// MP3 ("Save as MP3"): the piece once, N loops (a loop only) or N seconds faded out at the end,
// at the video level (-28 LUFS, the render's) or the listening level (-16 LUFS, true peak at
// most -1 dBTP). The server makes the file from the version's render (POST export) into the
// session's exports; the browser saves it under the original's name.

import { api } from "./api.js";

const $ = (id) => document.getElementById(id);
let ctx = null;
let saving = false;

const MAX_LOOPS = 64; // exports.MAX_LOOPS
const MAX_SECONDS = 600; // a score's longest length (the renderer's limit)

// The render of the current version, once it is made (a section's render is cut from it).
function savedRender() {
  const r = ctx.state.render;
  const current = ctx.state.score?.version;
  if (!r || !r.output || r.variation || r.version !== current) return null;
  return r;
}

// Why the choices of the score do not hold, or "".
function countProblem() {
  const length = $("save-length").value;
  if (length === "once") return "";
  const n = Number($("save-count").value);
  if (length === "loops") {
    if (!Number.isInteger(n) || n < 1 || n > MAX_LOOPS) return `Loops is a whole number from 1 to ${MAX_LOOPS}`;
    const pass = ctx.outline()?.seconds || 0;
    if (n * pass > MAX_SECONDS) return `${n} loops of ${Math.round(pass)} s is longer than ${MAX_SECONDS / 60} minutes; choose fewer loops`;
    return "";
  }
  if (!Number.isFinite(n) || n < 1 || n > MAX_SECONDS) return `Seconds is a number from 1 to ${MAX_SECONDS}`;
  return "";
}

// Why the audio Save buttons are disabled, or "" when they are not.
function reason() {
  if (!ctx.state.score) return "Load a preset or paste a score first";
  if (saving) return "Wait for the file being made";
  if (ctx.state.variation) return `Choose ${ctx.state.variationKeepLabel} to save this variation’s audio, or Back to save the draft.`;
  if (ctx.playingVersion() !== ctx.state.score.version) return "Save gives the current version: switch A/B back to B";
  if (!ctx.outline()) return "Fix the score first";
  return countProblem();
}

function setReason(button, text) {
  button.disabled = !!text;
  button.title = text || button.dataset.title;
}

function note(text, kind = "") {
  const el = $("save-note");
  el.textContent = text;
  el.dataset.kind = kind;
}

// The length choices from the piece: one loop or the whole piece with its length; N loops only for a loop.
function fillLengths() {
  const o = ctx.outline();
  const loop = Boolean(o?.loop);
  const seconds = savedRender()?.seconds ?? o?.seconds;
  const select = $("save-length");
  const once = select.querySelector('option[value="once"]');
  once.textContent = o ? `${loop ? "one loop" : "the whole piece"} (${ctx.clock(seconds)})` : "once";
  const loops = select.querySelector('option[value="loops"]');
  loops.disabled = Boolean(o) && !loop;
  loops.textContent = loops.disabled ? "N loops (this piece plays once)" : "N loops";
  if (loops.disabled && select.value === "loops") select.value = "once";
  showCount();
}

function showCount() {
  const length = $("save-length").value;
  const count = $("save-count");
  count.hidden = length === "once";
  $("save-count-unit").hidden = length === "once";
  $("save-count-unit").textContent = length === "loops" ? "loops" : "seconds";
  if (length !== count.dataset.length) {
    // the original's starting values
    if (length === "loops") count.value = "4";
    if (length === "seconds") count.value = "60";
    count.dataset.length = length;
  }
  count.max = length === "loops" ? String(MAX_LOOPS) : String(MAX_SECONDS);
  count.step = length === "loops" ? "1" : "any";
}

export function showSave() {
  if (!ctx) return;
  fillLengths();
  const why = reason();
  const mp3Why = why || webui.taskScreen.mp3UnavailableText();
  setReason($("save-wav"), why);
  setReason($("save-mp3"), mp3Why);
  const scoreWhy = !ctx.state.score ? "Load a preset or paste a score first" : saving ? "Wait for the file being made" : "";
  setReason($("save-score"), scoreWhy);
  $("save-reason").textContent = why || mp3Why;
}

async function save(format) {
  const session = ctx.state.session?.id;
  if (!session || saving) return;
  const length = $("save-length").value;
  const options = format === "json" ? { format } : {
    format,
    length,
    count: length === "once" ? null : Number($("save-count").value),
    level: $("save-level").value,
  };
  saving = true;
  showSave();
  note(format === "json" ? "" : `Making the ${format === "mp3" ? "MP3" : "WAV"}…`);
  try {
    const version = await ctx.serial(() => ctx.state.score?.version);
    if (session !== ctx.state.session?.id) throw new Error("Another session opened. Download again.");
    if (format !== "json" && !savedRender()) await ctx.ensureRender(version);
    let r;
    try {
      r = await api.exportFile(version, options);
    } catch (err) {
      if (err.code !== "render_missing" || session !== ctx.state.session?.id) throw err;
      await ctx.ensureRender(version);
      r = await api.exportFile(version, options);
    }
    webui.taskScreen.saveUrl(r.url, r.name);
    if (format === "json") note(`Saved ${r.name}.`, "ok");
    else {
      const level = r.loudness == null || r.true_peak == null ? "silent" : `${r.loudness.toFixed(1)} LUFS, true peak ${r.true_peak.toFixed(1)} dBTP`;
      note(`Saved ${r.name}: ${ctx.clock(r.seconds)}, ${level}.`, "ok");
    }
  } catch (err) {
    note(err.message, "error");
  } finally {
    saving = false;
    showSave();
  }
}

export function initSave(context) {
  ctx = context;
  for (const id of ["save-wav", "save-mp3", "save-score"]) $(id).dataset.title = $(id).title;
  $("save-wav").addEventListener("click", () => save("wav"));
  $("save-mp3").addEventListener("click", () => save("mp3"));
  $("save-score").addEventListener("click", () => save("json"));
  $("save-length").addEventListener("change", showSave);
  $("save-count").addEventListener("input", showSave);
  showSave();
}
