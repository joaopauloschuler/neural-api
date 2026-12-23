// Download a Studio draft or a Library take without changing playback or the current score.
import { api } from "./api.js";
import { html } from "./dom.js";
import { dialogMessage, openDialog } from "./library-dialog.js";
import { mutedTracks } from "./tracks.js";

const $ = (id) => document.getElementById(id);
const MAX_LOOPS = 64;
const MAX_SECONDS = 600;
const SAMPLE_RATE = 48000;
const LEVELS = { video: "Video −28 LUFS", listening: "Listening −16 LUFS" };
const FORMATS = { master: "saved WAV", wav: "WAV", mp3: "MP3", mid: "MIDI", json: "score JSON" };
const isAudio = (format) => format === "wav" || format === "mp3";

function choice(group, value, label, checked, reason = "") {
  return html`<label title="${reason}">
    <input type="radio" class="form-check-input" name="${group}" value="${value}" checked="${checked}" disabled="${!!reason}">
    ${label}
  </label>`;
}

function controls(take, selection, mp3Reason, midiReason) {
  const mixReason = selection ? "" : "Mute or solo tracks or loop a section in Studio to choose Listening mix.";
  return html`<div id="download-options">
    <div id="download-summary" aria-live="polite" aria-atomic="true"></div>
    <fieldset>
      <legend>Format</legend>
      <div class="download-choices">
        ${take?.available && choice("format", "master", "Saved WAV", true)}
        ${choice("format", "wav", take ? "New WAV" : "WAV", !take?.available)}
        ${choice("format", "mp3", "MP3", false, mp3Reason)}
        ${choice("format", "mid", "MIDI", false, midiReason)}
        ${choice("format", "json", "Score JSON", false)}
      </div>
      ${mp3Reason && html`<div class="form-text" id="download-mp3-reason"></div>`}
      ${midiReason && html`<div class="form-text">${midiReason}</div>`}
      <div class="form-text" id="download-midi-note" hidden>Notes, tempo and General MIDI instruments for one pass of the full piece. Sounds, effects, fades and a pad’s sub bass are not included. More than 15 pitched tracks share channels.</div>
    </fieldset>
    <div id="download-audio">
      ${!take && html`<fieldset>
        <legend>Mix</legend>
        <div class="download-choices">
          ${choice("mix", "full", "Full piece", true)}
          ${choice("mix", "listening", "Listening mix", false, mixReason)}
        </div>
        <div class="form-text">${mixReason || "Listening mix uses mute, solo and loop settings. It starts at the beginning of the piece or section."}</div>
      </fieldset>`}
      <div class="download-length">
        <label for="download-length">Length</label>
        <select class="form-select" id="download-length">
          <option value="once">Once</option>
          <option value="loops">Number of loops</option>
          <option value="seconds">Seconds</option>
        </select>
        <input class="form-control" id="download-count" type="number" min="1" aria-describedby="download-reason" hidden>
      </div>
      <fieldset>
        <legend>Level</legend>
        <div class="download-choices">
          ${choice("level", "video", LEVELS.video, true)}
          ${choice("level", "listening", LEVELS.listening, false)}
        </div>
        <div class="form-text" id="download-level-note"></div>
      </fieldset>
    </div>
    <div id="download-reason" role="status" class="text-danger"></div>
    <button class="btn btn-primary" id="download-file" aria-describedby="download-summary download-reason" formnovalidate>
      <svg class="icon" aria-hidden="true"><use href="#icon-download"/></svg> <span></span>
    </button>
  </div>`;
}

function audioProblem(ctx, { take, outline, scoreError }) {
  if (scoreError) return scoreError;
  if (!take) {
    const { state } = ctx;
    if (state.variation) return `Choose ${state.variationKeepLabel} on the variation to download it, or Back for draft audio. MIDI and Score JSON always use the draft.`;
    if (ctx.playingVersion() !== state.score.version) return "You’re comparing A. Switch A/B back to B for draft audio. MIDI and Score JSON always use draft B.";
  }
  return outline ? "" : "Fix the score before downloading audio. You can still download the score as JSON.";
}

function midiProblem({ outline, scoreError }) {
  return scoreError || (outline ? "" : "Fix the score before downloading MIDI.");
}

function countProblem({ length, count }, seconds) {
  if (length === "loops") {
    if (!Number.isInteger(count) || count < 1 || count > MAX_LOOPS) return `Enter a whole number from 1 to ${MAX_LOOPS} loops.`;
    if (seconds > MAX_SECONDS) return "Choose fewer loops to stay within 10 minutes.";
  }
  if (length === "seconds" && (!Number.isFinite(count) || count < 1 || count > MAX_SECONDS)) {
    return `Enter a duration from 1 to ${MAX_SECONDS} seconds.`;
  }
  return "";
}

function setLength(loop) {
  const length = $("download-length");
  const loops = length.querySelector('[value="loops"]');
  loops.disabled = !loop;
  loops.textContent = loop ? "Number of loops" : "Loops (piece plays once)";
  if (!loop && length.value === "loops") length.value = "once";
  const count = $("download-count");
  count.hidden = length.value === "once";
  if (count.dataset.length !== length.value) {
    const repeat = length.value === "loops";
    count.dataset.length = length.value;
    count.value = repeat ? "4" : "60";
    count.max = repeat ? MAX_LOOPS : MAX_SECONDS;
    count.step = repeat ? "1" : "any";
    count.setAttribute("aria-label", repeat ? "Number of loops" : "Number of seconds");
  }
  return { length: length.value, count: count.hidden ? undefined : count.valueAsNumber };
}

// A one-pass score can sound beyond its final bar. The render measures that tail.
function duration(outline, render, options) {
  if (options.length === "seconds") return { seconds: options.count };
  const section = outline.sections.find((s) => s.name === options.section);
  const last = !section || section === outline.sections.at(-1);
  const bar = render?.bar_samples ?? Math.round(outline.bar_seconds * SAMPLE_RATE);
  const start = section ? (section.first_bar - 1) * bar : 0;
  const samples = last && render ? render.samples - start : (section || outline).bars * bar;
  return { seconds: samples * (options.count || 1) / SAMPLE_RATE, tail: last && !outline.loop && !render };
}

function durationText(seconds) {
  return `${Number(seconds.toFixed(3))} s`;
}

function summary({ project, take, version, outline }, options, time, invalidCount) {
  const { format, mute = [], section, level } = options;
  const tracks = outline?.tracks || [];
  const included = tracks.filter((track) => !mute.includes(track.name)).map((track) => track.name);
  const silent = mute.length > 0 && !included.length;
  const where = section ? `Section “${section}”` : "All sections";
  const all = tracks.length === 1 ? "1 track" : tracks.length ? `All ${tracks.length} tracks` : "All tracks";
  const what = mute.length ? `${included.length} of ${tracks.length} tracks` : all;
  let detail;
  if (format === "master") detail = `Saved listening WAV · ${durationText(take.seconds)} · Original level`;
  else if (format === "json") detail = "Score JSON · Full editable score";
  else if (format === "mid") detail = "MIDI · One pass";
  else {
    let length = "Unknown duration";
    if (invalidCount) length = "Check length";
    else if (time) length = `${durationText(time.seconds)}${time.tail ? " + tail" : ""}`;
    detail = `${format === "wav" ? "WAV 16-bit, 48 kHz" : "MP3"} · ${length} · ${LEVELS[level]}`;
  }
  return html`<strong>${project.title} · ${take ? take.title : "Draft"} · v${version}</strong>
    <div class="download-detail">${detail}</div>
    <div>${where} · ${what}${mute.length && !silent ? ` · ${included.join(", ")}` : ""}</div>
    ${!!mute.length && html`<div>Muted · ${mute.join(", ")}</div>`}
    ${silent && html`<strong class="text-warning-emphasis">All tracks are muted. This file will be silent.</strong>`}
    ${take && level && html`<div>Studio renders this file from the take’s score. The saved WAV stays unchanged.</div>`}`;
}

function matchesMix(result, request) {
  const muted = result.muted || [];
  const expected = request.mute || [];
  return result.version === request.version && result.section?.name === request.section &&
    muted.length === expected.length && expected.every((name) => muted.includes(name));
}

// Render without installing a new source in the player. Retry once if the server evicted the preview.
async function exportFile(source, request, stale) {
  const { session, version, section, mute, format } = request;
  async function render() {
    dialogMessage("Rendering audio…");
    const result = await api.render(version, section, mute, false, null, stale, (job) => {
      if (!stale()) dialogMessage(`Rendering audio… ${webui.jobProgressText(job)}`);
    }, session);
    if (stale()) return;
    if (result.stale || !matchesMix(result, request)) throw new Error("The preview changed. Try downloading again.");
    source.render = result;
  }
  const make = () => {
    dialogMessage(`Preparing ${FORMATS[format]}…`);
    return api.exportFile(request);
  };
  if (isAudio(format) && !matchesMix(source.render || {}, request)) await render();
  if (stale()) return;
  let result;
  try {
    result = await make();
  } catch (err) {
    if (stale() || err.code !== "render_missing" || !isAudio(format)) throw err;
    await render();
    if (stale()) return;
    result = await make();
  }
  if (result.format !== format || (result.mix ?? "full") !== (request.mix ?? "full") || !matchesMix(result, request)) {
    const expected = request.mix === "listening" ? "listening mix" : FORMATS[format];
    throw new Error(`The server did not return the selected ${expected}. No file downloaded.`);
  }
  return result;
}

function showOptions(ctx, source) {
  const { project, take, version, outline, selection } = source;
  const mp3Reason = webui.taskScreen.mp3UnavailableText();
  openDialog("Download", controls(take, selection, mp3Reason, midiProblem(source)), submit, { closeOnSuccess: false });
  if (mp3Reason) webui.setErrorText($("download-mp3-reason"), mp3Reason, "ffmpeg_missing");
  const panel = $("download-options");
  const button = $("download-file");
  const value = (name) => panel.querySelector(`input[name="${name}"]:checked`)?.value;

  function update() {
    const format = value("format");
    const audio = isAudio(format);
    const options = { format };
    let time, invalidCount = "", reason = "";
    $("download-audio").hidden = !audio;
    $("download-midi-note").hidden = format !== "mid";
    if (audio) {
      const mix = value("mix") || "full";
      if (mix === "listening") Object.assign(options, selection);
      const loop = !!(options.section || outline?.loop);
      const level = value("level");
      Object.assign(options, { mix, level }, setLength(loop));
      reason = audioProblem(ctx, source);
      if (format === "mp3") reason ||= webui.taskScreen.mp3UnavailableText();
      if (outline) {
        time = duration(outline, source.render, options);
        invalidCount = countProblem(options, time.seconds);
        reason ||= invalidCount;
      }
      const note = level === "video" ? "Video is 12 dB quieter than Studio playback." : "Listening limits true peaks to −1 dBTP.";
      const lengthNote = options.length !== "seconds" ? "" : loop ? " The music repeats and fades out." : "Studio fades a shorter cut or adds silence after the end.";
      const mixNote = mix === "listening" ? " Levels refer to the full piece. Your mix can sound quieter." : "";
      $("download-level-note").textContent = note + mixNote + lengthNote;
    }
    $("download-summary").replaceChildren(summary(source, options, time, invalidCount));
    webui.setErrorText($("download-reason"), reason);
    button.disabled = !!reason;
    button.querySelector("span").textContent = `Download ${FORMATS[format]}`;
    return options;
  }

  async function submit(action, stale, allowClose) {
    const options = update();
    if (button.disabled) throw new Error($("download-reason").textContent);
    if (!take && (ctx.state.session.id !== project.id || await ctx.draftVersion() !== version)) {
      throw new Error("The draft changed. Close this window and try again.");
    }
    if (stale()) return;
    if (options.format === "master") {
      webui.taskScreen.saveUrl(take.url, `${take.title}.wav`);
      dialogMessage(`Downloading ${take.title}.wav`);
      return;
    }
    allowClose(true);
    const result = await exportFile(source, { session: project.id, version, ...options }, stale);
    if (stale()) return;
    webui.taskScreen.saveUrl(result.url, result.name);
    // Clips shorter than 400 ms can have a true peak even when LUFS is unavailable.
    const loudness = result.loudness == null ? "" : `${result.loudness.toFixed(1)} LUFS, `;
    const level = result.true_peak == null ? "silent" : `${loudness}true peak ${result.true_peak.toFixed(1)} dBTP`;
    dialogMessage(`Downloading ${result.name}${isAudio(result.format) ? ` · ${durationText(result.seconds)} · ${level}` : ""}`);
    update();
  }

  panel.addEventListener("input", () => {
    dialogMessage("");
    update();
  });
  update();
  panel.querySelector("input:checked").focus();
}

// Capture the source after pending draft changes settle. A take always uses its own project and version.
export async function download(ctx, project = ctx.state.session, take = null) {
  const stale = openDialog("Download", html``, () => {});
  dialogMessage(take ? "Reading the saved score…" : "Checking the draft…");
  try {
    if (take) {
      const source = { project, take, version: take.version };
      try {
        source.outline = (await api.score(take.version, project.id)).outline;
      } catch (err) {
        if (!take.available) throw err;
        source.scoreError = err.message;
      }
      if (!stale()) showOptions(ctx, source);
      return;
    }
    const version = await ctx.draftVersion();
    if (stale()) return;
    if (!version) throw new Error("Open a score first.");
    const { state } = ctx;
    const mute = mutedTracks();
    const section = state.loop || undefined;
    const selection = section || mute.length ? { mute, section } : null;
    const render = state.render?.version === version ? state.render : null;
    showOptions(ctx, { project: state.session, version, outline: ctx.outline(), render, selection });
  } catch (err) {
    if (!stale()) dialogMessage(err.message, true);
  }
}
