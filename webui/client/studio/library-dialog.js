import { api } from "./api.js";
import { html } from "./dom.js";
import { showVersions } from "./versions.js";

const $ = (id) => document.getElementById(id);
const dialog = $("library-dialog");
const form = $("library-form");

export { open as openDialog, message as dialogMessage };

function message(text, error = false, code) {
  if (error) webui.setErrorText($("library-message"), text, code);
  else $("library-message").textContent = text;
  $("library-message").classList.toggle("text-danger", error);
}

// Each opening owns its replies. Closing or navigating away invalidates them.
function open(title, fields, submit, { closeOnSuccess = true } = {}) {
  const stale = () => !dialog.open || form.onsubmit !== onSubmit;
  function allowClose(value) {
    $("library-close").disabled = !value;
    dialog.oncancel = value ? null : (event) => event.preventDefault();
  }
  function busy(value) {
    form.inert = value;
    allowClose(!value);
  }
  async function onSubmit(event) {
    event.preventDefault();
    if (form.inert) return;
    busy(true);
    message("Working…");
    try {
      await submit(event.submitter?.value, stale, allowClose);
      if (closeOnSuccess && !stale()) dialog.close();
    } catch (err) {
      if (!stale()) message(err.message, true, err.code);
    } finally {
      if (!stale()) {
        busy(false);
        if (!closeOnSuccess) {
          event.submitter?.focus({ preventScroll: true });
          $("library-message").scrollIntoView({ block: "nearest" });
        }
      }
    }
  }
  form.onsubmit = onSubmit;
  form.replaceChildren(fields);
  $("library-dialog-title").textContent = title;
  $("library-close").onclick = () => dialog.close();
  busy(false);
  message("");
  if (!dialog.open) dialog.showModal();
  else $("library-close").focus();
  dialog.scrollTop = 0;
  return stale;
}

function nameField(label, title, required = true) {
  return html`<label class="form-label" for="library-name">${label}</label>
    <input class="form-control" id="library-name" autofocus="${required}" required="${required}"
      maxlength="120" value="${title}">`;
}

function titleText() {
  const title = $("library-name").value.trim();
  if (!title) throw new Error("Enter a name.");
  return title;
}

export function createMusic(ctx, findDraft = null, name = "") {
  const ai = html`<button class="library-choice" value="ai">
    <strong><svg class="icon" aria-hidden="true"><use href="#icon-chat"/></svg> Create with AI</strong>
    Describe your music in a blank project. Review the agent’s proposal before you keep it.
  </button>`;
  open(findDraft ? "Ask an AI agent" : "Create music", html`
    ${nameField("New project name (optional)", name, false)}
    <div class="d-grid gap-2 mt-3">
      ${findDraft ? ai : html`<button class="library-choice" value="scratch">
        <strong><svg class="icon" aria-hidden="true"><use href="#icon-synth-music"/></svg> Start from scratch</strong>
        Write your first notes on a blank piano track.
        <span class="mb-0">4 bars · C major · 120 BPM</span>
      </button>`}
      <button type="button" class="library-choice" id="library-templates">
        <strong><svg class="icon" aria-hidden="true"><use href="#icon-music"/></svg> Start from a template</strong>
        ${findDraft ? "Choose a score and ask the agent to change it." : "Choose a score and make it your own."}
      </button>
      ${findDraft ? html`<button type="button" class="library-choice" id="library-agent-draft">
        <strong><svg class="icon" aria-hidden="true"><use href="#icon-folder"/></svg> Find a draft</strong>
        Choose Continue on a draft, then Ask an AI agent in Studio.
      </button>` : ai}
    </div>`, (action) => {
    const title = $("library-name").value.trim() || "Untitled music";
    return ctx.openProject(() => api.load({ blank: true, title }), action === "ai" ? ctx.openAgent : ctx.focusSteps);
  });
  // Enter in the name field moves to the choices without creating a project.
  $("library-name").onkeydown = (event) => {
    if (event.key !== "Enter" || event.isComposing) return;
    event.preventDefault();
    form.querySelector("button").focus();
  };
  $("library-templates").onclick = () => chooseTemplate(ctx, findDraft, $("library-name").value);
  if (findDraft) $("library-agent-draft").onclick = () => {
    dialog.close();
    findDraft();
  };
}

async function chooseTemplate(ctx, findDraft, name) {
  const title = name.trim() || undefined;
  const stale = open("Start from a template", html`
    <p><button type="button" class="btn btn-sm btn-outline-secondary me-2" id="library-create-back">‹ Back</button>
      ${title ? html`Choose a template for <strong>${title}</strong>.` : "Your project will use the template title."}</p>
    <div id="library-presets"></div>`,
    (preset) => ctx.openProject(() => api.load({ preset, title }), findDraft && ctx.openAgent));
  $("library-create-back").onclick = () => {
    createMusic(ctx, findDraft, name);
    $("library-templates").focus();
  };
  $("library-create-back").focus();
  message("Loading templates…");
  try {
    const presets = ctx.state.presets.length ? ctx.state.presets : await api.presets();
    if (stale()) return;
    ctx.state.presets = presets;
    message(presets.length ? "" : "No templates available. Go back to choose another way to start.");
    $("library-presets").replaceChildren(...presets.map((preset) => html`
      <button class="library-choice library-preset" value="${preset.name}">
        <strong>${preset.name}</strong>
        <span>${preset.key} · ${preset.tempo} BPM · ${ctx.clock(preset.seconds)}</span>
        ${preset.one_line}
      </button>`));
  } catch (err) {
    if (!stale()) message(err.message, true);
  }
}

export function editDetails(project, take, collections, update, duplicate, trash) {
  const kind = take ? "Take" : "Project";
  const choices = take ? null : html`
    <fieldset class="mt-3">
      <legend class="fs-6">Collections</legend>
      <div class="library-choices">${collections.map((name) => html`
        <label><input class="form-check-input" type="checkbox" value="${name}" checked="${project.collections.includes(name)}"> ${name}</label>`)}
      </div>
      <input class="form-control" id="library-new-collection" aria-label="New collection" placeholder="New collection" maxlength="120">
    </fieldset>`;
  open(`${kind} details`, html`
    ${nameField(`${kind} name`, (take || project).title)}
    ${choices}
    <div class="library-actions">
      <button class="btn btn-primary" value="update">Apply changes</button>
      <button class="btn btn-outline-secondary" value="duplicate" formnovalidate title="Start a new project with this score">Duplicate score</button>
      <button class="btn btn-outline-danger" value="trash" formnovalidate>Move to Trash</button>
    </div>`, async (action) => {
    if (action === "duplicate") return duplicate();
    if (action === "trash") return trash();
    const changes = { title: titleText() };
    if (!take) {
      const names = [...form.querySelectorAll("input:checked")].map((input) => input.value);
      const added = $("library-new-collection").value.trim();
      if (added && !names.includes(added)) names.push(added);
      changes.collections = names;
    }
    await update(changes);
  });
}

export function editTake(project, take, edit, duplicate) {
  open("Edit take", html`
    <p>Use <strong>${take.title}</strong> as the current score in <strong>${project.title}</strong>?</p>
    <p>To return to this draft, open <b>History</b> and choose <b>Previous draft</b>. Studio keeps up to 50 undo steps.</p>
    <p>Choose <b>Duplicate score</b> to edit in a new project and leave this draft in place.</p>
    <div class="library-actions">
      <button class="btn btn-primary" value="edit">Use this score</button>
      <button class="btn btn-outline-secondary" value="duplicate">Duplicate score</button>
    </div>`, (action) => action === "duplicate" ? duplicate() : edit());
}

export async function saveToLibrary(ctx) {
  const { state } = ctx;
  const number = (state.session.takes?.at(-1)?.id || 0) + 1;
  let request;
  const stale = open("Save to Library", html`
    ${nameField("Take name", `Take ${number}`)}
    <p class="mt-3">Keep the editable score and one full listening WAV in <strong>${state.session.title}</strong>. Future edits leave this take unchanged.</p>
    <p>The full mix includes every track. To get a file with your section loop, mute or solo settings, choose Download in Studio.</p>
    <button class="btn btn-primary" id="library-keep" disabled>Save to Library</button>`, async (action, stale, allowClose) => {
    if (!request || state.session.id !== request.session || state.score.version !== request.version || state.typing) {
      throw new Error("The score changed. Close this window and try again.");
    }
    request.title = titleText();
    const save = () => api.saveTake(request);
    let result;
    try {
      result = await save();
    } catch (err) {
      if (stale() || err.code !== "render_missing") throw err;
      allowClose(true);
      message("Rendering the full mix…");
      await ctx.ensureRender(request.version, (job) => {
        if (!stale()) message(`Rendering the full mix… ${window.webui.jobProgressText(job)}`);
      }, stale);
      if (stale()) return;
      allowClose(false);
      message("Saving take…");
      result = await save();
    }
    if (stale()) return;
    const { project, take } = result;
    if (state.session.revision <= project.revision) {
      state.session.revision = project.revision;
      state.session.takes = [...project.takes].reverse();
      const version = state.session.versions.find((v) => v.number === take.version);
      if (version) Object.assign(version, { kept: true, draft: false });
      showVersions();
    }
    ctx.status(`Saved “${take.title}” to Library`);
  });
  $("library-name").select();
  try {
    const version = await ctx.draftVersion();
    if (stale()) return;
    if (state.variation) throw new Error(`Choose ${state.variationKeepLabel} to save this variation or Back to save the draft.`);
    if (ctx.playingVersion() !== version) throw new Error("Switch A/B back to B to save the draft.");
    if (!ctx.outline()) throw new Error("Fix the score before saving a take.");
    request = { session: state.session.id, revision: state.session.revision, version, key: state.score.render_key };
    $("library-keep").disabled = false;
  } catch (err) {
    if (!stale()) message(err.message, true);
  }
}
