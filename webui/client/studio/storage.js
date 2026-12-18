// Storage in Library and Studio. A project here can differ from the last open Studio session.
import { api } from "./api.js";
import { html } from "./dom.js";
import { dialogMessage, openDialog } from "./library-dialog.js";
import { applyState, finishNote } from "./notes.js";

const $ = (id) => document.getElementById(id);
const MiB = 1024 * 1024;

export function sizeText(bytes) {
  if (bytes >= 1024 * MiB) return `${(bytes / (1024 * MiB)).toFixed(2)} GiB`;
  if (bytes >= MiB) return `${(bytes / MiB).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return count(bytes, "byte");
}

export function count(n, noun) {
  return `${n} ${noun}${n === 1 ? "" : "s"}`;
}

function sizes(rows) {
  return html`<dl class="storage-sizes">${rows.map(([name, bytes]) =>
    html`<dt>${name}</dt><dd title="${count(bytes, "byte")}">${sizeText(bytes)}</dd>`)}
  </dl>`;
}

function loading(title) {
  const stale = openDialog(title, html``, () => {});
  dialogMessage("Reading files…");
  return stale;
}

// The confirmation owns exactly one plan. A changed selection or file list needs a new review.
export async function reviewRemoval({ title, request, describe, accept, back, finish }) {
  const stale = loading(title);
  try {
    const preview = await request({ dry_run: true });
    if (stale()) return;
    const available = preview.remove?.length ?? preview.files;
    openDialog(title, html`
      ${describe(preview)}
      ${available > 0 && html`<strong>This permanently deletes the listed items. You cannot undo it.</strong>`}
      <div class="library-actions">
        <button class="btn btn-outline-secondary" value="cancel">${back ? "Back" : "Cancel"}</button>
        ${available > 0 && html`<button class="btn btn-danger" value="remove">${accept}</button>`}
      </div>`, async (action, stale) => {
        if (action !== "remove") return back?.();
        let result;
        try {
          result = await request({ plan: preview.plan });
        } catch (err) {
          if (!stale()) return finish(null, err);
          return;
        }
        if (!stale()) return finish(result);
      });
  } catch (err) {
    if (stale()) return;
    await finish(null, err);
    if (!stale()) $("library-dialog").close();
  }
}

const KIND_WORDS = { versions: "Scores and session", renders: "Renders", mixes: "Listening mixes and section cuts",
  checks: "Checks", exports: "Server exports", variations: "Variations", notes: "Notes and proposals", other: "Saved audio and other files" };

function projectStorage(project, disk) {
  const rows = Object.entries(disk.kinds).filter(([, bytes]) => bytes > 0)
    .map(([kind, bytes]) => [KIND_WORDS[kind] || kind, bytes]);
  return html`<section class="storage-project">
    <h3 class="fs-6">${project.title} · ${sizeText(disk.total)}</h3>
    <div class="library-head">
      <button type="button" class="btn btn-sm btn-outline-primary" value="cleanup" id="storage-cleanup">Clean up older files</button>
      <button type="button" class="btn btn-sm btn-outline-primary" value="history" id="storage-history">Manage history</button>
    </div>
    <details><summary>Project files including renders</summary>${sizes(rows)}</details>
  </section>`;
}

function globalStorage(usage, disk) {
  const total = usage.total_bytes + disk.bytes + disk.legacy_bytes;
  return html`<h3 class="fs-6">All projects · ${sizeText(total)}</h3>
    ${sizes([
      ["Saved audio", usage.saved_bytes], ["Scores, drafts and project data", usage.session_bytes],
      ["Checks", usage.check_bytes], ["Server exports", usage.export_bytes], ["Trash", usage.trash_bytes],
      [`Temporary previews (${disk.previews})`, disk.bytes], [`Legacy renders (${disk.legacy_previews})`, disk.legacy_bytes],
    ])}
    <hr>
    <h3 class="fs-6">Temporary audio across all projects</h3>
    <label class="form-label" for="preview-limit">Preview limit (MiB)</label>
    <div class="input-group">
      <input id="preview-limit" class="form-control" type="number" min="${1 / MiB}" step="any"
        max="${Number.MAX_SAFE_INTEGER / MiB}" value="${disk.limit_bytes / MiB}" required>
      <button class="btn btn-outline-primary" value="limit">Apply limit</button>
    </div>
    <p class="small text-body-secondary mt-2">Studio removes the oldest idle previews immediately to meet the limit.
      It keeps saved audio and legacy renders. New or busy previews can put usage over the limit.</p>
    ${disk.busy > 0 && html`<p class="small">Studio will skip ${count(disk.busy, "busy preview")} (${sizeText(disk.busy_bytes)}).</p>`}
    <div class="library-head">
      <button class="btn btn-sm btn-outline-danger" value="clear" formnovalidate>Clear temporary audio…</button>
      <button class="btn btn-sm btn-outline-secondary" value="refresh" formnovalidate>Refresh</button>
    </div>`;
}

const REMOVE_WORDS = { render: "Old renders", mix: "Listening mixes and section cuts",
  check: "Unused checks", export: "Server exports over an hour old", inbox: "Processed inbox files" };

function olderFiles(project, preview) {
  const groups = {};
  for (const row of preview.remove) {
    const group = (groups[row.kind] ||= { files: 0, bytes: 0 });
    group.files += row.files;
    group.bytes += row.bytes;
  }
  return html`<p><strong>${project.title}</strong> · ${preview.files ? `${count(preview.files, "file")} · free up to ${sizeText(preview.bytes)}` : "Nothing to clean up."}</p>
    ${sizes(Object.entries(groups).map(([kind, group]) => [`${REMOVE_WORDS[kind] || kind} (${group.files})`, group.bytes]))}
    ${preview.files > 0 && html`<details class="mb-3"><summary>Files to remove</summary>
      <div class="storage-list">${sizes(preview.remove.map((row) => [row.name, row.bytes]))}</div></details>`}
    ${preview.busy > 0 && html`<p>Studio will skip ${preview.busy} in use.</p>`}
    <p>Studio keeps saved takes, score history, notes and proposals. It can render audio again when you play it.</p>`;
}

function previewFiles(preview) {
  return html`<p>All projects · ${count(preview.previews, "idle preview")} · ${count(preview.files, "file")} · free up to ${sizeText(preview.bytes)}</p>
    ${preview.busy > 0 && html`<p>Studio will skip ${count(preview.busy, "busy preview")}.</p>`}
    <p>Studio keeps saved audio, scores, history, exports and legacy renders. It can render temporary audio again when you play it.</p>`;
}

const REASONS = {
  current: "Current score", original: "Original score", kept: "Kept score", starred: "Starred", renamed: "Renamed",
  note: "Listening note", request: "Last hand-off", proposal: "Proposal", inbox: "Inbox proposal",
  batch: "Variation batch", unreadable: "Cannot read this score",
};

function versionText(row) {
  return `v${row.number} · ${row.draft ? "Draft" : "Score"} · ${row.label}`;
}

function protectedVersions(rows) {
  if (!rows.length) return null;
  return html`<details class="my-3" open><summary>Protected versions (${rows.length})</summary>
    <ul class="storage-list small mb-0">${rows.map((row) =>
      html`<li>v${row.number} · ${REASONS[row.reason] || row.reason}</li>`)}</ul></details>`;
}

function historyList(project, preview) {
  return html`<p><strong>${project.title}</strong> · ${count(preview.remove.length, "eligible version")} · ${sizeText(preview.bytes)} of score text</p>
    ${preview.remove.length > 0 && html`
      <label class="mb-2"><input class="form-check-input" type="checkbox" id="history-all"> Select all eligible versions</label>
      <div class="storage-list" id="history-versions">
        ${preview.remove.map((row) => html`<label class="history-choice">
          <input class="form-check-input" type="checkbox" value="${row.number}">
          <span>${versionText(row)}</span><span>${sizeText(row.bytes)}</span>
        </label>`)}
      </div>
      <div class="mt-2 fw-semibold" role="status" id="history-selection"></div>`}
    <div class="library-head mt-3">
      <button class="btn btn-outline-secondary" value="back">Storage</button>
      ${preview.remove.length > 0 && html`<button class="btn btn-outline-danger" id="history-review" value="review" disabled>Review selection…</button>`}
    </div>
    ${protectedVersions(preview.protected)}`;
}

function historySelection(rows, previous) {
  const all = $("history-all");
  const list = $("history-versions");
  const boxes = [...list.querySelectorAll("input")];
  for (const box of boxes) box.checked = previous.has(Number(box.value));
  const selection = () => rows.filter((row, i) => boxes[i].checked);
  function update() {
    const selected = selection();
    const bytes = selected.reduce((sum, row) => sum + row.bytes, 0);
    all.checked = selected.length === boxes.length;
    all.indeterminate = !!selected.length && !all.checked;
    $("history-review").disabled = !selected.length;
    $("history-selection").textContent = `${selected.length} selected · ${sizeText(bytes)} of score text`;
  }
  all.addEventListener("change", () => {
    for (const box of boxes) box.checked = all.checked;
    update();
  });
  list.addEventListener("change", update);
  update();
  return selection;
}

function historyReview(project, preview) {
  return html`<p><strong>${project.title}</strong> · ${count(preview.remove.length, "version")} · free up to ${sizeText(preview.bytes)} of score text</p>
    ${preview.remove.length > 0 && html`<div class="storage-list">${sizes(preview.remove.map((row) => [versionText(row), row.bytes]))}</div>`}
    ${protectedVersions(preview.protected)}
    <p>Deleting a version removes it from History, Undo and Redo. Studio keeps saved takes, renders and exports.</p>`;
}

function updateHistory(ctx, result) {
  const { state } = ctx;
  if (state.typing || result.state.stale || result.state.revision < state.revision) return;
  const before = ctx.playingVersion();
  if (result.remove.some((row) => row.number === state.ab.version)) {
    state.ab.on = false;
    state.ab.version = null;
  }
  applyState(result.state);
  if (before !== ctx.playingVersion()) ctx.refreshAudio();
}

export function showStorage({ project, ctx, refresh } = {}, section) {
  const session = project?.id;

  async function overview(notice = "", error = false) {
    const stale = loading("Storage");
    try {
      const [usage, previews, disk] = await Promise.all([api.storage(), api.previews(), session && api.disk(session)]);
      if (stale()) return;
      openDialog("Storage", html`<div class="storage-overview">
        ${notice && html`<p role="status" class="${error ? "text-danger" : "text-success"}">${notice}</p>`}
        ${project ? projectStorage(project, disk) : html`<p class="small text-body-secondary">Choose Storage beside a project to clean up older files or manage history.</p>`}
        ${globalStorage(usage, previews)}
      </div>`, async (action, stale) => {
        if (action === "clear") return reviewRemoval({
          title: "Clear temporary audio?", request: api.clearPreviews, describe: previewFiles,
          accept: "Clear temporary audio", back: overview, finish: finishFiles,
        });
        if (action === "limit") {
          const bytes = Math.round($("preview-limit").valueAsNumber * MiB);
          if (!Number.isSafeInteger(bytes) || bytes < 1) throw new Error("Enter a positive preview limit in MiB.");
          const updated = await api.previewLimit(bytes);
          if (!stale()) return overview(`Studio saved a preview limit of ${updated.limit_bytes / MiB} MiB.`);
          return;
        }
        return overview();
      });
      if (project) {
        $("storage-history").onclick = () => history();
        $("storage-cleanup").onclick = older;
      }
    } catch (err) {
      if (!stale()) dialogMessage([notice, err.message].filter(Boolean).join(" "), true);
    }
  }

  function finishFiles(result, error) {
    if (error) return overview(error.message, true);
    const busy = result.busy ? ` Studio skipped ${result.busy} in use.` : "";
    return overview(`Studio removed ${count(result.files, "file")} (${sizeText(result.bytes)}).${busy}`);
  }

  function older() {
    return reviewRemoval({
      title: "Clean up older files", request: (body) => api.cleanUp({ session, ...body }),
      describe: (preview) => olderFiles(project, preview), accept: "Delete older files", back: overview, finish: finishFiles,
    });
  }

  function finishHistory(result, error) {
    refresh?.();
    if (error) return overview(error.message, true);
    if (ctx) updateHistory(ctx, result);
    const left = result.files_left ? ` The server could not delete ${count(result.files_left, "score file")}.` : "";
    return overview(`Studio removed ${count(result.remove.length, "version")} from History.${left}`, !!left);
  }

  async function history(previous = new Set()) {
    const title = "Manage history";
    const stale = loading(title);
    try {
      if (ctx) {
        await ctx.draftVersion();
        if (stale()) return;
        finishNote();
      }
      const preview = await api.cleanHistory({ session, dry_run: true });
      if (stale()) return;
      openDialog(title, historyList(project, preview), (action) => {
        if (action !== "review") return overview();
        const versions = selected().map((row) => row.number);
        if (!versions.length) throw new Error("Select at least one version.");
        return reviewRemoval({
          title: "Delete history?", request: (body) => api.cleanHistory({ session, versions, ...body }),
          describe: (preview) => historyReview(project, preview), accept: "Delete versions",
          back: () => history(new Set(versions)), finish: finishHistory,
        });
      });
      const selected = preview.remove.length && historySelection(preview.remove, previous);
    } catch (err) {
      if (!stale()) return finishHistory(null, err);
    }
  }

  if (section === "history") return history();
  if (section === "cleanup") return older();
  return overview();
}
