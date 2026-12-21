// The Library lists server projects, including drafts created before takes existed.
import { api } from "./api.js";
import { html } from "./dom.js";
import { download } from "./download.js";
import { createMusic, editDetails, editTake, saveToLibrary } from "./library-dialog.js";
import { libraryPlayer, playButton } from "./library-player.js";
import { count, reviewRemoval, showStorage, sizeText } from "./storage.js";
import { rememberDraft } from "./versions.js";

const $ = (id) => document.getElementById(id);
const PAGE_SIZE = 12;
const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

function dateText(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : dateFormat.format(date);
}

function detailsButton(item) {
  const label = `Rename or manage ${item.title}`;
  return html`<button type="button" class="btn btn-sm library-more" data-action="details" aria-haspopup="dialog"
    aria-label="${label}" title="${label}">•••</button>`;
}

function trashActions(item) {
  return html`<div class="library-head trash-actions">
    <button type="button" class="btn btn-sm btn-outline-primary" data-action="restore"
      aria-label="Restore ${item.title}">Restore</button>
    <button type="button" class="btn btn-sm btn-outline-danger" data-action="purge" aria-haspopup="dialog"
      aria-label="Delete ${item.title} permanently">Delete permanently…</button>
  </div>`;
}

function purgeReview(preview, all) {
  if (!preview.remove.length) return html`<p>Trash is empty.</p>`;
  return html`
    ${all && html`<p><strong>All Trash across all pages, including items outside your filters.</strong></p>`}
    <p>${count(preview.projects, "project")} · ${count(preview.takes, "take")} · ${count(preview.files, "file")} · free up to ${sizeText(preview.bytes)}</p>
    <ul class="storage-list">${preview.remove.map((item) => html`
      <li>${item.take ? "Take" : "Project"} · ${item.title} · ${sizeText(item.bytes)}</li>`)}</ul>
    ${preview.projects > 0 && html`<p>Deleting a project also deletes its drafts, history, notes, takes, variations, checks and server exports.</p>`}
    ${preview.takes > 0 && html`<p>Deleting a take on its own keeps its score, history and any audio another take uses.</p>`}`;
}

function takeRow(project, take, inTrash, clock) {
  const label = `Download ${take.title}`;
  return html`<div class="library-take" data-take="${take.id}">
    ${take.available ? playButton(project, take) : html`<svg class="icon text-warning" aria-hidden="true"><use href="#icon-alert"/></svg>`}
    <div class="library-name">
      <strong>${take.title}</strong>${!inTrash && take.version === project.current && html`<span class="library-kind">Current score</span>`}
      <small>${take.available ? "" : "Audio unavailable · "}${clock(take.seconds)} · ${dateText(take.created)}</small>
      ${inTrash && project.trashed && take.trashed && html`<small>This take will stay in Trash after project restore.</small>`}
    </div>
    ${!inTrash && html`<button type="button" class="btn btn-sm library-download" data-action="download" aria-haspopup="dialog"
      title="${label}" aria-label="${label}"><svg class="icon" aria-hidden="true"><use href="#icon-download"/></svg></button>`}
    ${inTrash && take.available && html`<a href="${take.url}" download="${take.title}.wav" class="btn btn-sm library-download"
      title="${label} as WAV" aria-label="${label} as WAV"><svg class="icon" aria-hidden="true"><use href="#icon-download"/></svg></a>`}
    ${!inTrash && html`<button type="button" class="btn btn-sm btn-outline-secondary" data-action="edit">Edit take</button>
      ${detailsButton(take)}`}
    ${inTrash && !project.trashed && trashActions(take)}
  </div>`;
}

function projectRow(project, inTrash, clock) {
  const favorite = `${project.favorite ? "Remove from" : "Add to"} favorites · ${project.title}`;
  const kind = inTrash ? (project.trashed ? "Project in Trash" : "Takes in Trash") : project.draft ? "Draft" : "Saved";
  const length = project.seconds == null || inTrash ? "" : `${clock(project.seconds)} · `;
  return html`<article class="library-project" data-project="${project.id}">
    <div class="library-summary">
      ${!inTrash && html`<button type="button" class="btn library-star" data-action="favorite" aria-label="${favorite}"
        title="${favorite}" aria-pressed="${project.favorite}">${project.favorite ? "★" : "☆"}</button>`}
      <div class="library-name">
        <h3>${project.title}<span class="library-kind">${kind}</span></h3>
        <small>${length}${project.preset ? project.preset + " · " : ""}${dateText(project.updated)}</small>
        ${project.collections.length > 0 && html`<small class="library-labels">${project.collections.join(" · ")}</small>`}
      </div>
      ${!inTrash && html`
        ${project.draft && project.seconds && playButton(project)}
        <button type="button" class="btn btn-sm btn-outline-secondary" data-action="storage" aria-haspopup="dialog"
          aria-label="Storage for ${project.title}">Storage</button>
        <button type="button" class="btn btn-sm btn-outline-primary" data-action="edit">Continue</button>
        ${detailsButton(project)}`}
      ${inTrash && project.trashed && trashActions(project)}
    </div>
    ${project.takes.map((take) => takeRow(project, take, inTrash, clock))}
  </article>`;
}

export function initLibrary(ctx) {
  const root = $("synth-music-library");
  const list = $("library-list");
  const search = $("library-search");
  const collection = $("library-collection");
  const player = libraryPlayer(ctx.clock);
  let page = null;
  let offset = 0;
  let view = "all";
  let request = 0;
  let timer;
  let opening = false;

  function status(text, error = false) {
    $("library-status").textContent = text;
    $("library-status").classList.toggle("text-danger", error);
  }

  function showPage() {
    const { projects, total, collections } = page;
    const selected = collection.value;
    collection.replaceChildren(new Option("All collections", ""), ...collections.map((name) => new Option(name, name)));
    if (collections.includes(selected)) collection.value = selected;
    $("library-pages").hidden = total <= PAGE_SIZE;
    $("library-previous").disabled = offset === 0;
    $("library-next").disabled = offset + projects.length >= total;
    $("library-count").textContent = `${offset + 1}–${offset + projects.length} of ${total}`;
    list.replaceChildren(...projects.map((p) => projectRow(p, view === "trash", ctx.clock)));
    if (!total) {
      const filtered = search.value.trim() || collection.value;
      const hint = filtered ? "No matches. Try another search or collection." : {
        all: "Create music from scratch, from a template or with AI. You can also open a JSON score.",
        saved: "Choose Save to Library in Studio to keep a named take and its audio here.",
        drafts: "No drafts here. Current scores with a saved take appear under Saved.",
        favorite: "Select the star beside a project to add it to Favorites.",
        trash: "Trash is empty.",
      }[view];
      list.append(html`<div class="library-empty"><svg class="icon" aria-hidden="true"><use href="#icon-synth-music"/></svg>${hint}</div>`);
    }
    player.sync(projects);
  }

  async function refresh() {
    clearTimeout(timer);
    if (root.hidden) return;
    const token = ++request;
    $("library-trash").hidden = view !== "trash";
    $("empty-trash").disabled = true;
    $("trash-size").textContent = "";
    list.setAttribute("aria-busy", "true");
    list.inert = true;
    $("library-previous").disabled = true;
    $("library-next").disabled = true;
    try {
      const result = await api.library({
        offset, limit: PAGE_SIZE, q: search.value.trim(), collection: collection.value, sort: $("library-sort").value,
        view: view === "favorite" ? "all" : view, favorite: view === "favorite" || undefined,
      });
      if (token !== request) return;
      page = result;
      if (collection.value && !page.collections.includes(collection.value)) {
        collection.value = "";
        return goToPage(0);
      }
      if (offset > 0 && !page.projects.length) return goToPage(Math.max(0, Math.ceil(page.total / PAGE_SIZE) - 1) * PAGE_SIZE);
      showPage();
      if (view === "trash") {
        $("empty-trash").disabled = !page.total && !search.value.trim() && !collection.value;
        try {
          const storage = await api.storage();
          if (token === request) $("trash-size").textContent = `${sizeText(storage.trash_bytes)} across all pages.`;
        } catch (err) {
          if (token === request) $("trash-size").textContent = err.message;
        }
      }
    } catch (err) {
      if (token !== request) return;
      list.replaceChildren();
      $("library-pages").hidden = true;
      status(err.message, true);
    } finally {
      if (token === request) {
        list.removeAttribute("aria-busy");
        list.inert = false;
      }
    }
  }

  function filter(delay = 0) {
    status("");
    offset = 0;
    ++request;
    clearTimeout(timer);
    if (!delay) return refresh();
    list.inert = true;
    $("library-pages").hidden = true;
    timer = setTimeout(refresh, delay);
  }

  function goToPage(next) {
    offset = next;
    $("library-title").scrollIntoView();
    return refresh();
  }

  // Wait for one write at a time. A stale revision can change the list even on failure.
  async function changeProject(write, success = "") {
    list.inert = true;
    try {
      const result = await write();
      player.sync([result.project], true);
      status(success);
    } finally {
      await refresh();
    }
  }

  async function open(load) {
    if (opening || root.hidden) return;
    opening = true;
    root.inert = true;
    status("Opening project…");
    player.stop();
    try {
      await ctx.openProject(load);
    } catch (err) {
      if (root.hidden) return;
      const problem = err.problems?.[0];
      if (err.code === "project_changed") status("The project changed. Review it in the Library and choose again.", true);
      else status(problem ? `${problem.where} ${problem.message}` : err.message, true);
      await refresh();
    } finally {
      opening = false;
      root.inert = false;
    }
  }

  function purge(target) {
    return reviewRemoval({
      title: target.all ? "Empty Trash?" : target.take ? "Delete take permanently?" : "Delete project permanently?",
      request: (body) => api.purge({ ...target, ...body, confirm: body.plan ? true : undefined }),
      describe: (preview) => purgeReview(preview, target.all),
      accept: target.all ? "Empty Trash permanently" : "Delete permanently",
      finish: async (result, error) => {
        if (error) status(error.message, true);
        else {
          player.removed(result.remove);
          if (result.files_left) {
            status(`The server left ${count(result.files_left, "file")} in place. Review the remaining Trash and try again.`, true);
          } else {
            status(`Permanently deleted ${count(result.projects, "project")} and ${count(result.takes, "take")} (${sizeText(result.bytes)}).`);
          }
        }
        await refresh();
      },
    });
  }

  async function onAction(event) {
    const button = event.target.closest("[data-action]");
    if (!button || list.inert || root.hidden) return;
    const project = page.projects.find((p) => p.id === button.closest("[data-project]").dataset.project);
    const id = Number(button.closest("[data-take]")?.dataset.take);
    const take = project.takes.find((t) => t.id === id);
    const target = { session: project.id, revision: project.revision, take: take?.id };
    const update = (changes) => changeProject(() => api.updateProject({ ...target, ...changes }));
    const duplicate = () => ctx.openProject(() => api.duplicate({ session: project.id, revision: project.revision, version: take?.version }));
    const trash = () => changeProject(() => api.trash(target), `Moved “${(take || project).title}” to Trash.`);
    switch (button.dataset.action) {
      case "play": return player.toggle(project, take);
      case "download": return download(ctx, project, take);
      case "storage": return showStorage({ project, refresh });
      case "purge": return purge(target);
      case "restore":
        try {
          await changeProject(() => api.restore(target), `Restored “${(take || project).title}”.`);
        } catch (err) {
          status(err.message, true);
        }
        return;
      case "edit": {
        if (!take) return open(() => api.openSession(project.id));
        const edit = () => open(async () => {
          const doc = await api.openSession(project.id, take.version, project.revision);
          if (project.draft) rememberDraft(project);
          return doc;
        });
        return project.draft ? editTake(project, take, edit, duplicate) : edit();
      }
      case "details": return editDetails(project, take, page.collections, update, duplicate, trash);
      case "favorite":
        try {
          await update({ favorite: !project.favorite });
        } catch (err) {
          status(err.message, true);
        }
    }
  }

  list.addEventListener("click", onAction);
  $("library-views").addEventListener("click", (event) => {
    const selected = event.target.closest("[data-view]");
    if (!selected) return;
    view = selected.dataset.view;
    for (const button of selected.parentNode.children) button.setAttribute("aria-pressed", String(button === selected));
    filter();
  });
  search.addEventListener("input", () => filter(200));
  for (const element of [collection, $("library-sort")]) element.addEventListener("change", () => filter());
  $("library-refresh").addEventListener("click", () => {
    status("");
    refresh();
  });
  $("library-previous").addEventListener("click", () => goToPage(offset - PAGE_SIZE));
  $("library-next").addEventListener("click", () => goToPage(offset + PAGE_SIZE));
  $("library-create").addEventListener("click", () => createMusic(ctx));
  $("library-agent").addEventListener("click", () => createMusic(ctx, () => {
    search.value = "";
    collection.value = "";
    const drafts = $("library-views").querySelector('[data-view="drafts"]');
    drafts.click();
    drafts.focus();
    status("Choose Continue on a draft, then Ask an AI agent in Studio.");
  }));
  $("empty-trash").addEventListener("click", () => purge({ all: true }));
  $("library-storage").addEventListener("click", () => showStorage());
  ctx.openStorage = (section) => showStorage({ project: ctx.state.session, ctx }, section);
  $("studio-storage").addEventListener("click", () => ctx.openStorage());
  $("library-import").addEventListener("click", () => $("library-file").click());
  $("library-file").addEventListener("change", (event) => {
    const file = event.target.files[0];
    event.target.value = "";
    if (!file) return;
    if (file.size > 1048576) return status("Open a JSON score under 1 MiB.", true);
    open(async () => api.loadText(await file.text()));
  });
  $("library-save").addEventListener("click", () => saveToLibrary(ctx));
  $("studio-download").addEventListener("click", () => download(ctx));

  return {
    refresh,
    show(error) {
      root.hidden = false;
      $("library-title").focus({ preventScroll: true });
      status(error || "", !!error);
      refresh();
    },
    hide() {
      root.hidden = true;
      ++request;
      clearTimeout(timer);
      player.stop();
      $("library-dialog").close();
    },
  };
}
