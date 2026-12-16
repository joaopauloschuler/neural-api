// The studio's JSON API: every call returns `result` or throws an Error whose
// message is the server's (a score's problems, a bad request...). The calls go through the web UI's
// webui.api (its envelope {now_ms, result}, its lost-contact banner) to /api/synth/studio/ and name
// the page's session, which this module remembers (localStorage), so a reload reopens it. Problems
// arrive as {place, sentence}; they leave here as the page reads them: {where, message, line}, the
// line found from the place over the score's JSON text. A render is a task: it is followed, then
// asked again for its answer from the cache.

import { lineOf } from "./json_view.js";

const webui = window.webui;
const PREFIX = "/api/synth/studio/";
const SESSION_KEY = "webui.synth.studio.session";
const RENDER_RETRIES = 4; // asks again after a render task ended, before it gives up

let session = webui.storage.get(SESSION_KEY);

// Call `fn(online)` whenever the server stops or starts answering again.
export function onConnection(fn) {
  webui.connection.subscribe((isLost) => fn(!isLost));
}

// The page's problems from the server's {place, sentence}, each with its line in `text`.
function problemsOf(list, text) {
  return (list || []).map((p) => ({ where: p.place, message: p.sentence, line: lineOf(text, p.place) }));
}

// A state, score or edit answer with its problems as the page reads them. `switching`: the call
// opens a session (load, open, the state at start), whose id becomes the page's. Any other answer
// naming a session that is no longer the page's is marked `stale` (it came after a preset or a
// session was opened): the page drops it, and its id is not kept.
function adapt(doc, text, switching = false) {
  if (!doc || typeof doc !== "object") return doc;
  if (doc.score?.problems) doc.score.problems = problemsOf(doc.score.problems, doc.score.text);
  if (Array.isArray(doc.problems)) doc.problems = problemsOf(doc.problems, doc.text ?? text);
  if (doc.session?.id) {
    if (switching || !session) {
      session = doc.session.id;
      webui.storage.set(SESSION_KEY, session);
    } else if (doc.session.id !== session) {
      doc.stale = true;
    }
  }
  return doc;
}

function failure(err, text) {
  const out = new Error(err.message);
  out.code = err.code;
  out.status = err.status;
  if (err.details?.problems) out.problems = problemsOf(err.details.problems, text);
  return out;
}

async function call(method, tail, body, text, switching = false) {
  try {
    const reply = method === "GET" ? await webui.api.get(PREFIX + tail) : await webui.api.post(PREFIX + tail, body);
    return adapt(reply.result, text, switching);
  } catch (err) {
    throw failure(err, text);
  }
}

const withSession = (body = {}) => ({ session, ...body });
const query = (fields) => Object.entries(fields).filter(([, v]) => v !== null && v !== undefined)
  .map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");

// The state of the page's session; without one (or one the server no longer has or cannot read:
// any refusal or failure of the stored id), the newest session; without any, the empty state (the
// page then loads the default preset). A lost connection is not a refusal: it is thrown.
async function openState() {
  if (session) {
    try {
      return await call("GET", `session?${query({ session })}`, undefined, undefined, true);
    } catch (err) {
      if (err.code !== "session_unknown" && !(err.status >= 400)) throw err;
      session = null;
      webui.storage.set(SESSION_KEY, "");
    }
  }
  const sessions = await call("GET", "sessions");
  if (sessions.length) return call("POST", "open", { session: sessions[0].id }, undefined, true);
  return call("GET", "session", undefined, undefined, true);
}

// Follow render task `job` to its end: "done" (ask again), else an Error. `stale()` true: this
// page has a newer wish, stop following ("stale"). A task superseded by a newer request of the
// session asks again only when this page has a newer wish; otherwise the newer request came from
// another page of the session (two tabs would cancel each other in turns), so it is "stale" too.
// The watcher is stopped on every way out (its page-visibility listener goes with it).
function follow(job, stale, onJob) {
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
        else if (j.state === "cancelled") reject(new Error("The render was stopped (Stop in Activity). Play or edit to render again."));
        else reject(new Error(j.error || "The render failed."));
      }),
      onError: (err) => end(() => reject(failure(err))),
    });
    if (ended) watcher.stop();
  });
}

async function render(version, section, mute, narration = false, variation = null, stale = null, onJob = null) {
  const body = withSession({ version });
  if (section) body.section = section;
  if (mute?.length) body.mute = mute;
  if (narration) body.narration = true;
  if (variation) body.variation = variation;
  let followed = false;
  for (let tries = 0; ; tries++) {
    const r = await call("POST", "render", body);
    if (r.cached) {
      r.energy = r.check?.facts?.bar_lufs ?? null;
      r.rendered = followed;
      return r;
    }
    if (tries >= RENDER_RETRIES) throw new Error("The render finished but its file was not found. Play again to render it anew.");
    onJob?.(r.job);
    const how = await follow(r.job, stale, onJob);
    if (how === "stale") return { stale: true };
    followed = true;
  }
}

export const api = {
  info: () => call("GET", "info"),
  presets: () => call("GET", "presets"),
  patches: () => call("GET", "patches"),
  session: () => openState(),
  score: (version) => call("GET", `score?${query({ session, version })}`),
  load: (preset) => call("POST", "load", { preset }, undefined, true),
  loadText: (text) => call("POST", "load", { text }, text, true),
  validate: (text) => call("POST", "validate", { text }, text),
  render,
  edit: (version, ops, label, dryRun = false) => call("POST", "edit", withSession({ version, ops, ...(label ? { label } : {}), dry_run: dryRun })),
  text: (version, text) => call("POST", "text", withSession({ version, text }), text),
  undo: () => call("POST", "undo", withSession()),
  redo: () => call("POST", "redo", withSession()),
  setCurrent: (version) => call("POST", "current", withSession({ version })),
  updateVersion: (version, changes) => call("POST", "version", withSession({ version, ...changes })),
  // `open`: the session this page shows (the original's server marks it)
  sessions: async () => (await call("GET", "sessions")).map((x) => ({ ...x, open: x.id === session })),
  openSession: (id) => call("POST", "open", { session: id }, undefined, true),
  // whether the page has a session (reconnect starts again without one)
  hasSession: () => Boolean(session),
};
