/*
 * classify-explanation.js -- "Why this answer?" below the classes of the Classify view: a
 * classify_explanation job per class, followed in webui.jobs, whose map a canvas shows over the picture.
 * classifiers-classify.js calls show and drop. See docs/CLIENT.md "Classifiers".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var classifiers = webui.classifiers;
  var store = webui.checkpoints;
  var byId = webui.byId;
  var KIND = 'classify_explanation';
  var MAP_COLOR = [255, 90, 0];   // the orange that the note below the map names
  var STOPPED_TEXT = 'Stopped. No map was made.';
  var LOST_TEXT = 'The program restarted before the map was ready. Try again.';
  var figure = byId('classify-result-figure');
  var section = byId('classify-explanation');
  var pictureBox = byId('classify-result-picture');
  var canvas = byId('classify-map');
  var start = byId('classify-explain');
  var choice = byId('classify-explain-choice');
  var select = byId('classify-explain-class');
  var running = byId('classify-explain-running');
  var stop = byId('classify-explain-stop');
  var errorAlert = byId('classify-explain-error');
  var opacity = byId('classify-map-opacity');
  var maps = {};      // finished job results by mapKey
  var shown = null;   // the explanation of the shown result, see newState

  // category: the class asked for, null before the button and after "Hide the map".
  // request: the POST on its way, or null.
  function newState(output) {
    return { output: output, category: null, job: null, request: null, isStopped: false, problem: '',
      errorText: '', drawnKey: '' };
  }

  function mapKey(outputId, category) {
    return JSON.stringify([outputId, category]);
  }

  function keepFinishedMaps() {
    webui.jobs.jobs.forEach(function (job) {
      if (job.kind === KIND && job.state === 'done') {
        maps[mapKey(job.result.output_id, job.result.category)] = job.result;
      }
    });
  }

  // A job that already makes the map asked for: of an earlier choice, another tab or a lost reply.
  function findActiveJob() {
    return webui.jobs.jobs.filter(function (job) {
      return job.kind === KIND && webui.isActiveJob(job) && !job.cancel_requested &&
        job.result.output_id === shown.output.id && job.result.category === shown.category;
    })[0] || null;
  }

  function noteText(map) {
    return map.has_evidence ? 'The stronger the orange, the more an area raised the score for ' +
      classifiers.quoted(map.category) + '. The map is coarse and approximate. It does not prove why the model' +
      ' gave this answer, or that the answer is right.' : 'No area raised the score for this class.';
  }

  function drawMap(map) {
    canvas.width = map.map_width;
    canvas.height = map.map_height;
    var context = canvas.getContext('2d');
    var image = context.createImageData(map.map_width, map.map_height);
    map.map.forEach(function (value, position) {
      image.data.set(MAP_COLOR.concat(Math.round(value * 255)), position * 4);
    });
    context.putImageData(image, 0, 0);
  }

  function renderModelReason() {
    var modelId = (shown.output.checkpoint || {}).id;
    var entry = modelId ? store.find(modelId) : null;
    webui.setDisabledReason(start, 'model', !store.reply ? 'Reading the list of models…'
      : !entry ? 'The model that gave this answer was deleted.'
        : entry.disk_state === 'on_disk' ? '' : store.unusableText(entry));
  }

  function renderError(job) {
    var stopError = job && webui.jobs.stopErrors[job.id];
    var text = shown.problem || (stopError ? webui.jobStopErrorText(job, stopError)
      : job && job.state === 'failed' ? job.error || webui.api.INTERNAL_ERROR_TEXT : '');
    if (shown.errorText !== text) {
      shown.errorText = text;
      classifiers.showListAlert(errorAlert, text);
    }
  }

  function renderMap(map, isActive) {
    var info = shown.output.info;
    var key = map ? mapKey(shown.output.id, shown.category) : '';
    var hasEvidence = Boolean(map) && map.has_evidence;
    // The picture keeps its large size while the map of another class is made.
    var isLarge = Boolean(map) || (isActive && shown.drawnKey !== '');
    pictureBox.classList.toggle('is-mapped', isLarge);
    pictureBox.style.setProperty('--picture-ratio', info.width / info.height);
    canvas.hidden = !hasEvidence;
    byId('classify-map-parts').hidden = !map;
    byId('classify-map-opacity-box').hidden = !hasEvidence;
    if (map && shown.drawnKey !== key) {
      drawMap(map);
      byId('classify-map-note').textContent = noteText(map);
      webui.announce(noteText(map));
    }
    shown.drawnKey = isLarge ? key || shown.drawnKey : '';
  }

  function render() {
    if (!shown) {
      return;
    }
    if (figure.hidden) {
      // The result was deleted.
      leaveJob();
      shown = null;
      return;
    }
    var map = shown.category === null ? null : maps[mapKey(shown.output.id, shown.category)] || null;
    if (!shown.job && (shown.problem || shown.request)) {
      shown.job = findActiveJob();
    }
    if (map || shown.job) {
      shown.problem = '';
    }
    var job = shown.job = shown.job && (webui.jobs.find(shown.job.id) || shown.job);
    var isActive = !map && Boolean(job ? webui.isActiveJob(job) : shown.request);
    var isStopped = !map && (shown.isStopped || Boolean(job) && job.state === 'cancelled');
    var wasActive = !running.hidden;
    var focused = document.activeElement;
    renderModelReason();
    renderError(map ? null : job);
    renderMap(map, isActive);
    start.hidden = isActive || Boolean(map);
    byId('classify-explain-reason').hidden = start.hidden;
    choice.hidden = shown.category === null;
    select.value = shown.category === null ? '' : shown.category;
    running.hidden = !isActive;
    byId('classify-explain-stopped').hidden = !isStopped;
    if (isActive) {
      if (job) {
        webui.jobs.follow(job.id);
      }
      webui.setTextIfChanged(byId('classify-explain-progress-text'), !job ? 'Starting…'
        : job.cancel_requested ? 'Stopping…' : webui.jobProgressText(job));
      webui.setProgress(byId('classify-explain-progress'), null);
    }
    // A focused part that went away hands the focus to what takes its place.
    if (section.contains(focused) && !focused.getClientRects().length) {
      (isActive ? stop : map ? select : start.disabled ? byId('classify-again') : start).focus();
    }
    if (wasActive && isStopped) {
      webui.announce(STOPPED_TEXT);
    }
  }

  function sendRequest() {
    var current = shown;
    var request = current.request = { isStopped: false };
    webui.api.post('/api/classify-explanation', { output: current.output.id, category: current.category })
      .then(function (reply) {
        if (request.isStopped) {
          webui.jobs.follow(reply.job.id);
          webui.jobs.cancel(reply.job.id).catch(function () {});
        } else if (current.request === request) {
          current.job = reply.job;
        } else if (current === shown) {
          // Its map is kept for when the user chooses that class again.
          webui.jobs.follow(reply.job.id);
        }
      }, function (error) {
        if (current.request === request) {
          current.problem = classifiers.failureText(error);
        }
      }).then(function () {
        if (current.request === request) {
          current.request = null;
        }
        webui.jobs.refresh().catch(function () {});
        render();
      });
  }

  // The job of the class shown before goes on: its map is kept.
  function explain(category) {
    shown.category = category;
    shown.request = null;
    shown.isStopped = false;
    shown.problem = '';
    shown.job = findActiveJob();
    if (!shown.job && !maps[mapKey(shown.output.id, category)]) {
      sendRequest();
    }
    render();
  }

  // Activity announces the end of the job again.
  function leaveJob() {
    if (shown.job) {
      webui.jobs.unfollow(shown.job.id);
    }
  }

  function reset(output) {
    if (shown) {
      leaveJob();
    }
    shown = newState(output);
    classifiers.showListAlert(errorAlert, '');
    render();
  }

  // Back to the button, without the map.
  function drop() {
    if (shown) {
      reset(shown.output);
    }
  }

  // The classes of output, the shown result; the same result again changes nothing.
  function show(output) {
    if (shown && shown.output.id === output.id) {
      return;
    }
    select.replaceChildren.apply(select, output.info.categories.map(function (category) {
      return new Option(category.name, category.name);
    }));
    reset(output);
  }

  start.onclick = function () {
    explain(shown.category === null ? shown.output.info.categories[0].name : shown.category);
  };

  select.onchange = function () {
    explain(select.value);
  };

  stop.onclick = function () {
    if (!shown.job) {
      shown.request.isStopped = true;
      shown.request = null;
      shown.isStopped = true;
      render();
    } else if (!shown.job.cancel_requested) {
      // The jobs store keeps the reason of a failed Stop; render shows it.
      webui.jobs.cancel(shown.job.id).catch(function () {});
    }
  };

  byId('classify-map-hide').onclick = drop;

  opacity.oninput = function () {
    canvas.style.opacity = opacity.value / 100;
    byId('classify-map-opacity-value').textContent = opacity.value + '%';
  };

  webui.jobs.subscribe(function () {
    keepFinishedMaps();
    render();
  });
  store.subscribe(render);
  // The restarted program does not know the job of the map.
  document.addEventListener('webui:server-restart', function () {
    if (shown && shown.job) {
      shown.problem = webui.isActiveJob(shown.job) ? LOST_TEXT : '';
      shown.job = null;
      render();
    }
  });

  webui.classifyExplanation = { show: show, drop: drop };
})();
