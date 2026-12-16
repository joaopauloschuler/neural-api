// Save: the current version's render as WAV ("Save"), as MP3 ("Save as MP3") and its score
// ("Save score"). Ours, not a copy: the web UI's Save controls in place of the original's
// export popover (exports.js, kept for later tasks and not loaded).
//
// The files are those of the render output of kind synth_render (GET /api/outputs): `url`, the
// WAV at the score's level (not the louder listening WAV the page plays), `score_url`, the
// version's text, and the MP3 the server makes once from the WAV (POST .../mp3, the same
// helper as every other screen's "Save as MP3").

const $ = (id) => document.getElementById(id);
let ctx = null;

// A file name from the score's title and the version: "Night drive v3".
function fileBase(r) {
  const title = (ctx.outline()?.title || "score").replace(/[\\/:*?"<>|]+/g, " ").trim() || "score";
  return `${title} v${r.version}`;
}

// The render whose files Save gives: the current version's whole render, once it is made.
function savedRender() {
  const r = ctx.state.render;
  const current = ctx.state.score?.version;
  if (!r || !r.output || r.section || r.variation || r.version !== current) return null;
  return r;
}

// Why the Save buttons are disabled, or "" when they are not.
function reason() {
  if (!ctx.state.score) return "Load a preset or paste a score first";
  if (ctx.playingVersion() !== ctx.state.score.version) return "Save gives the current version: switch A/B back to B";
  if (ctx.state.rendering || ctx.state.wantAudio) return "Wait for the render of this version to finish";
  const r = ctx.state.render;
  if (r && r.section && r.version === ctx.state.score.version) return "Save gives the whole piece: switch the loop to Whole to render it";
  if (savedRender()) return "";
  return "This version has no render yet: press Play to render it";
}

function setReason(button, text) {
  button.disabled = !!text;
  button.title = text || button.dataset.title;
}

export function showSave() {
  if (!ctx) return;
  const why = reason();
  const mp3Why = why || webui.taskScreen.mp3UnavailableText();
  setReason($("save-wav"), why);
  setReason($("save-mp3"), mp3Why);
  setReason($("save-score"), why || (savedRender()?.output.score_url ? "" : "This render has no score file"));
  $("save-reason").textContent = why || mp3Why;
}

export function initSave(context) {
  ctx = context;
  for (const id of ["save-wav", "save-mp3", "save-score"]) $(id).dataset.title = $(id).title;
  $("save-wav").addEventListener("click", () => {
    const r = savedRender();
    if (r) webui.taskScreen.saveUrl(r.output.url, `${fileBase(r)}.wav`);
  });
  $("save-score").addEventListener("click", () => {
    const r = savedRender();
    if (r?.output.score_url) webui.taskScreen.saveUrl(r.output.score_url, `${fileBase(r)}.json`);
  });
  $("save-mp3").addEventListener("click", async () => {
    const r = savedRender();
    if (!r) return;
    const button = $("save-mp3");
    button.disabled = true;
    try {
      await webui.taskScreen.saveMp3File("synth_render", r.output.id, `${fileBase(r)}.mp3`);
    } catch (err) {
      ctx.status(`could not make the MP3: ${err.message}`, "error");
    } finally {
      showSave();
    }
  });
  showSave();
}
