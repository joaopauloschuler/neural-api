// One player stays in place while the project list changes. Only drafts need a render.
import { api } from "./api.js";
import { html } from "./dom.js";
import { Player } from "./player.js";

const $ = (id) => document.getElementById(id);
const playId = (project, take) => `${project.id}/${take ? take.id : "draft"}`;

export function playButton(project, take) {
  const title = take ? take.title : `${project.title} draft`;
  return html`<button class="btn library-play" data-action="play" data-track="${playId(project, take)}"
    data-title="${title}" aria-label="Play ${title}" title="Play ${title}" aria-pressed="false"></button>`;
}

export function libraryPlayer(clock) {
  const bar = $("library-player");
  const seek = $("library-seek");
  const player = new Player($("library-audio"), tick, paint, failed);
  let current = null;
  let seeking = false;

  function tick(seconds) {
    if (!current || seeking) return;
    const length = player.duration || current.seconds;
    $("library-time").textContent = `${clock(seconds)} / ${clock(length)}`;
    seek.value = length ? String(Math.round(seconds * 1000 / length)) : "0";
  }

  function paint() {
    bar.hidden = !current;
    const playing = !!current && (player.playing || current.pending);
    for (const button of document.querySelectorAll("#library-play, .library-play")) {
      const active = playing && (button.id === "library-play" || button.dataset.track === current.id);
      if (!button.firstChild || button.getAttribute("aria-pressed") !== String(active)) {
        const label = `${active ? "Pause" : "Play"} ${button.dataset.title || ""}`.trim();
        button.title = label;
        button.setAttribute("aria-label", label);
        button.setAttribute("aria-pressed", String(active));
        button.replaceChildren(active
          ? html`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>`
          : html`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3l15 9-15 9z"/></svg>`);
      }
    }
    if (!current) return;
    const { project, take, error, progress } = current;
    $("library-track").textContent = take ? `${project.title} · ${take.title}` : `${project.title} · Draft`;
    $("library-playback").textContent = error || progress || (player.playing ? "Playing" : player.audio.ended ? "Finished" : "Paused");
    $("library-playback").classList.toggle("text-danger", !!error);
    seek.disabled = !player.url || !!error;
    tick(player.time);
  }

  function stop() {
    current = null;
    seeking = false;
    player.pause();
    player.clear();
    paint();
  }

  function failed(url, err) {
    if (!current || player.url !== url) return;
    if (!current.take && !current.retried && err.name !== "NotAllowedError") {
      const { project } = current;
      start(project, null, true);
      return;
    }
    current.error = err.name === "NotAllowedError" ? "Press Play to start audio." : err.message || "Playback failed. Press Play to retry.";
    paint();
  }

  async function start(project, take, retried = false) {
    stop();
    const item = { project, take, retried, id: playId(project, take), seconds: (take || project).seconds, pending: true };
    current = item;
    const stale = () => current !== item;
    try {
      let url = take?.url;
      if (!take) {
        item.progress = "Rendering draft…";
        paint();
        const result = await api.render(project.current, null, [], false, null, stale, (job) => {
          item.progress = `Rendering draft… ${window.webui.jobProgressText(job)}`;
          paint();
        }, project.id);
        if (stale()) return;
        if (result.stale) throw new Error("Another render started. Press Play to retry.");
        url = result.url;
      }
      item.progress = "";
      player.setSource(url);
      await player.play();
    } catch (err) {
      item.error = err.message;
    } finally {
      if (!stale()) {
        item.pending = false;
        paint();
      }
    }
  }

  function toggle(project, take) {
    if (current?.id !== playId(project, take)) return start(project, take);
    if (current.pending) return stop();
    if (!player.url || player.audio.error) return start(project, take);
    current.error = "";
    if (player.playing) player.pause();
    else player.play();
  }

  function sync(projects, changed = false) {
    const project = projects.find((p) => p.id === current?.project.id);
    if (project) {
      if (changed && project.trashed) return stop();
      const take = project.takes.find((t) => t.id === current.take?.id);
      if (current.take ? !take?.available : project.current !== current.project.current) return stop();
      Object.assign(current, { project, take });
    }
    paint();
  }

  function removed(items) {
    if (current && items.some((item) => item.session === current.project.id &&
        (!item.take || item.take === current.take?.id))) stop();
  }

  $("library-play").addEventListener("click", () => {
    if (current) toggle(current.project, current.take);
  });
  $("library-stop").addEventListener("click", stop);
  seek.addEventListener("input", () => {
    seeking = true;
    const length = player.duration || current.seconds;
    $("library-time").textContent = `${clock(length * seek.value / 1000)} / ${clock(length)}`;
  });
  seek.addEventListener("change", () => {
    seeking = false;
    if (current) player.seek((player.duration || current.seconds) * seek.value / 1000);
  });
  return { toggle, stop, sync, removed };
}
