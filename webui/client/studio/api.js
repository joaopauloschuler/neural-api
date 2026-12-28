// The studio's JSON API: every call returns `result` or throws an Error whose
// message is the server's (a score's problems, a bad request...). The calls go through the web UI's
// webui.api (its envelope {now_ms, result}, its lost-contact banner) to /api/synth/studio/ and name
// the open Studio project. Library requests name the project explicitly. Problems
// arrive as {place, sentence}; they leave here as the page reads them: {where, message, line}, the
// line found from the place over the score's JSON text. A render or a check is a task: it is
// followed, then asked again for its answer from the cache or the session's kept checks.

import { lineOf } from "./json_view.js";

const webui = window.webui;
const PREFIX = "/api/synth/studio/";
const RENDER_RETRIES = 4; // asks again after a render or check task ended, before it gives up

let session = null;

// Call `fn(online)` whenever the server stops or starts answering again.
export function onConnection(fn) {
  webui.connection.subscribe((isLost) => fn(!isLost));
}

// The page's problems from the server's {place, sentence}, each with its line in `text`.
function problemsOf(list, text) {
  return (list || []).map((p) => ({ where: p.place, message: p.sentence, line: lineOf(text, p.place) }));
}

// Opening a project does not select it until the page shows it. Drop late edits to an old project.
function adapt(doc, text, switching = false) {
  if (!doc || typeof doc !== "object") return doc;
  if (doc.score?.problems) doc.score.problems = problemsOf(doc.score.problems, doc.score.text);
  if (Array.isArray(doc.problems)) doc.problems = problemsOf(doc.problems, doc.text ?? text);
  if (!switching && doc.session?.id && doc.session.id !== session) doc.stale = true;
  return doc;
}

function failure(err, text) {
  const out = new Error(err.message);
  out.code = err.code;
  out.status = err.status;
  if (err.details?.problems) out.problems = problemsOf(err.details.problems, text);
  return out;
}

async function call(method, tail, body, text, switching = false, options = undefined) {
  try {
    const reply = method === "GET" ? await webui.api.get(PREFIX + tail) : await webui.api.post(PREFIX + tail, body, options);
    return adapt(reply.result, text, switching);
  } catch (err) {
    throw failure(err, text);
  }
}

const withSession = (body = {}) => ({ session, ...body });
const promptBody = ({ version, revision, change, forNarration }) =>
  withSession({ version, revision, change, for_narration: forNarration });
const query = (fields) => Object.entries(fields).filter(([, v]) => v !== null && v !== undefined)
  .map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");

// A storage change can wait for an export or a large file scan. A client timeout cannot cancel it.
function postStorage(path, body) {
  const useDefaultTimeout = body.dry_run && path !== "library/purge";
  return call("POST", path, body, undefined, false, useDefaultTimeout ? undefined : { timeoutMs: 0 });
}

// Follow render or check task `job` to its end: "done" (ask again), else an Error. `stale()` true: this
// page has a newer wish, stop following ("stale"). A task superseded by a newer request of the
// session asks again only when this page has a newer wish; otherwise the newer request came from
// another page of the session (two tabs would cancel each other in turns), so it is "stale" too.
// The watcher is stopped on every way out (its page-visibility listener goes with it).
function follow(job, stale, onJob, what = "render") {
  return new Promise((resolve, reject) => {
    let watcher = null;
    let ended = false;
    const end = (fn) => {
      if (ended) return;
      ended = true;
      watcher?.stop();
      fn();
    };
    watcher = webui.watchJob(job.id, {
      onUpdate: (j) => {
        if (stale?.()) end(() => resolve("stale"));
        else onJob?.(j);
      },
      onFinish: (j) => end(() => {
        if (j.state === "done") resolve("again");
        else if (j.state === "cancelled" && j.result?.superseded) resolve("stale");
        else if (j.state === "cancelled") reject(new Error(`The ${what} was stopped (Stop in Activity). Play or edit to ${what} again.`));
        else reject(new Error(j.error || `The ${what} failed.`));
      }),
      onError: (err) => end(() => reject(failure(err))),
    });
    if (ended) watcher.stop();
  });
}

async function render(version, section, mute, narration = false, variation = null, stale = null, onJob = null, project = session) {
  const body = { session: project, version };
  if (section) body.section = section;
  if (mute?.length) body.mute = mute;
  if (narration) body.narration = true;
  if (variation) body.variation = variation;
  let followed = false;
  for (let tries = 0; ; tries++) {
    const r = await call("POST", "render", body);
    if (stale?.()) return { stale: true };
    if (r.cached) {
      // the energy curve is the check's bar_lufs, which comes a moment later (check.js)
      r.energy = null;
      r.facts_pending = true;
      r.rendered = followed;
      return r;
    }
    if (tries >= RENDER_RETRIES) throw new Error("The render finished but its file was not found. Play again to render it anew.");
    onJob?.(r.job);
    const how = await follow(r.job, stale, onJob);
    if (how === "stale" || stale?.()) return { stale: true };
    followed = true;
  }
}

// The check of `version` (app.check): {status: "done", ...the check} once it is made; a task
// is followed first. {stale: true} when this page has a newer wish or another request replaced it.
async function check(version, stale = null, onJob = null) {
  const body = withSession({ version });
  for (let tries = 0; ; tries++) {
    const r = await call("POST", "check", body);
    if (stale?.()) return { stale: true };
    if (r.status === "done") return r;
    if (tries >= RENDER_RETRIES) throw new Error("The check finished but it was not found. Play again to check anew.");
    onJob?.(r.job);
    if (await follow(r.job, stale, onJob, "check") === "stale" || stale?.()) return { stale: true };
  }
}

export const api = {
  presets: () => call("GET", "presets"),
  patches: () => call("GET", "patches"),
  useSession: (id) => { session = id; },
  library: (filters) => call("GET", `library?${query(filters)}`),
  updateProject: (body) => call("POST", "library/update", body),
  duplicate: (body) => call("POST", "library/duplicate", body, undefined, true),
  trash: (body) => postStorage("library/trash", body),
  restore: (body) => postStorage("library/restore", body),
  purge: (body) => postStorage("library/purge", body),
  saveTake: (body) => postStorage("library/save", body),
  loadText: (text) => call("POST", "load", { text }, text, true),
  openSession: (id, version, revision) => call("POST", version ? "current" : "open", { session: id, version, revision }, undefined, true),
  score: (version, project = session) => call("GET", `score?${query({ session: project, version })}`),
  load: (source) => call("POST", "load", source, undefined, true),
  validate: (text) => call("POST", "validate", { text }, text),
  render,
  check,
  applyCheck: (version, key, edit) => call("POST", "check/apply", withSession({ version, key, edit })),
  // An MP3 of 10 minutes takes a while. The caller names the project even outside Studio.
  exportFile: (body) => call("POST", "export", body, undefined, false, { timeoutMs: 0 }),
  spectrogram: (key) => call("GET", `spectrogram?${query({ session, key })}`),
  edit: (version, ops, label, dryRun = false) => call("POST", "edit", withSession({ version, ops, ...(label ? { label } : {}), dry_run: dryRun })),
  text: (version, text) => call("POST", "text", withSession({ version, text }), text),
  undo: () => call("POST", "undo", withSession()),
  redo: () => call("POST", "redo", withSession()),
  setCurrent: (version) => call("POST", "current", withSession({ version })),
  updateVersion: (version, changes) => call("POST", "version", withSession({ version, ...changes })),
  // listening notes (app.add_note, app.update_note): each answers the state, add also `note`
  // The same requestId again changes the note's words instead of pinning a second note.
  addNote: (version, seconds, text, requestId) => call("POST", "notes", withSession({ version, seconds, text, request_id: requestId })),
  updateNote: (id, changes) => call("POST", "notes/update", withSession({ id, ...changes })),
  // what the page polls (app.poll): {revision, unchanged: true}, or the state with `made` (proposals just picked up)
  poll: (since) => call("GET", `session?${query({ session, since: since ?? 0 })}`),
  // Only review and the CLI save a request. The key checks that the preview still matches.
  previewPrompt: (preview, signal) =>
    call("POST", "ask", { ...promptBody(preview), dry_run: true }, undefined, false, { signal }),
  saveHandoff: (preview) => call("POST", "ask", { ...promptBody(preview), prompt_key: preview.key }),
  lastHandoff: () => call("GET", `ask?${query({ session })}`),
  pasteReply: (reply, request, revision) => call("POST", "proposal/paste", withSession({ reply, request, revision })),
  decideProposal: (id, keep, revision) => call("POST", "proposal/decide", withSession({ id, keep, revision })),
  // Variations (app.make_variations, variation_batch, keep_variation, variation_batches): a batch's
  // document, polled while its "state" is "running"; keep answers the state.
  variations: (request) => call("POST", "variations", withSession(request)),
  variationBatch: (batch) => call("GET", `variations?${query({ session, batch })}`),
  keepVariation: (batch, letter) => call("POST", "variations/keep", withSession({ batch, letter })),
  variationBatches: () => call("GET", `variations?${query({ session })}`),
  storage: () => call("GET", "storage"),
  previews: () => call("GET", "previews"),
  previewLimit: (bytes) => postStorage("previews/limit", { limit_bytes: bytes }),
  clearPreviews: (body) => postStorage("previews/clear", body),
  disk: (session) => call("GET", `disk?${query({ session })}`),
  cleanUp: (body) => postStorage("cleanup", body),
  cleanHistory: async (body) => {
    const result = await postStorage("history/cleanup", body);
    if (result.state) adapt(result.state);
    return result;
  },
};
