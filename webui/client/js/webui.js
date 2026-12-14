// Shared layer of the screen scripts: JSON API helpers, the jobs store, the job
// indicator, the jobs panel, the status line, the connection banner and helpers.
(function () {
  'use strict';

  var webui = {};
  window.webui = webui;

  var JOB_POLL_ACTIVE_MS = 1000;
  var JOB_POLL_IDLE_MS = 4000;
  var JOB_POLL_OFFLINE_MS = 3000;
  var SYSTEM_POLL_MS = 5000;
  var REQUEST_TIMEOUT_MS = 10000;
  var MB = 1024 * 1024;
  var GB = 1024 * MB;

  // ---------------------------------------------------------------- formatting

  // "<Subject> has 1,001 characters; the limit is 1,000. <Advice>" for a text
  // box over its limit; Advice defaults to "Shorten it."
  function tooLongReason(subject, charCount, limit, advice) {
    return subject + ' has ' + charCount.toLocaleString('en-US') + ' characters; the limit is ' +
      limit.toLocaleString('en-US') + '. ' + (advice || 'Shorten it.');
  }

  // Sizes as DESIGN.md asks: MB below 1 GB, GB with one decimal below 10 GB.
  function formatBytes(bytes) {
    if (bytes === null || bytes === undefined || bytes < 0) {
      return '';
    }
    if (bytes < GB) {
      return Math.round(bytes / MB) + ' MB';
    }
    if (bytes < 10 * GB) {
      return (bytes / GB).toFixed(1) + ' GB';
    }
    return Math.round(bytes / GB) + ' GB';
  }

  // "1.4 of 16 GB" when both are in GB, else "350 MB of 16 GB".
  function formatBytesOf(doneBytes, totalBytes) {
    if (doneBytes >= 0.1 * GB && totalBytes >= GB) {
      return (doneBytes / GB).toFixed(1) + ' of ' + formatBytes(totalBytes);
    }
    return formatBytes(doneBytes) + ' of ' + formatBytes(totalBytes);
  }

  // "0:06", "1:12", "1:02:03".
  function formatClock(milliseconds) {
    var totalSeconds = Math.max(0, Math.floor(milliseconds / 1000));
    var hours = Math.floor(totalSeconds / 3600);
    var minutes = Math.floor((totalSeconds % 3600) / 60);
    var seconds = totalSeconds % 60;
    var secondsText = (seconds < 10 ? '0' : '') + seconds;
    if (hours > 0) {
      return hours + ':' + (minutes < 10 ? '0' : '') + minutes + ':' + secondsText;
    }
    return minutes + ':' + secondsText;
  }

  // "12 s", "1 min 12 s", "1 h 5 min".
  function formatDuration(milliseconds) {
    var totalSeconds = Math.max(0, Math.round(milliseconds / 1000));
    if (totalSeconds < 60) {
      return totalSeconds + ' s';
    }
    var totalMinutes = Math.floor(totalSeconds / 60);
    if (totalMinutes < 60) {
      return totalMinutes + ' min ' + (totalSeconds % 60) + ' s';
    }
    return Math.floor(totalMinutes / 60) + ' h ' + (totalMinutes % 60) + ' min';
  }

  // "about 40 s left", "about 2 min left", "about 3 h left"; '' when unknown.
  function formatEta(seconds) {
    if (seconds === null || seconds === undefined || !isFinite(seconds) || seconds < 0) {
      return '';
    }
    if (seconds < 60) {
      return 'about ' + Math.max(5, Math.round(seconds / 5) * 5) + ' s left';
    }
    if (seconds < 90 * 60) {
      return 'about ' + Math.round(seconds / 60) + ' min left';
    }
    return 'about ' + Math.round(seconds / 3600) + ' h left';
  }

  function formatPercent(fraction) {
    return Math.floor(Math.max(0, Math.min(1, fraction)) * 100) + '%';
  }

  // Seconds left from the elapsed time and the fraction done; null while too early to tell.
  function estimateSecondsLeft(elapsedMs, fraction) {
    if (fraction === null || fraction === undefined || fraction < 0.02 || fraction >= 1 || elapsedMs < 3000) {
      return null;
    }
    return (elapsedMs / 1000) * (1 - fraction) / fraction;
  }

  // A setting as a placeholder shows it: "0.7", "250", "0 (off)" when it equals offValue.
  function formatSettingValue(value, offValue) {
    if (value === null || value === undefined) {
      return '';
    }
    var text = Number.isInteger(value) ? String(value) : String(Math.round(value * 1000) / 1000);
    return offValue === value ? text + ' (off)' : text;
  }

  // Optional sign and digits; a decimal number may hold one "." or one ","
  // as its decimal mark ("1,5" is 1.5).
  var WHOLE_NUMBER_TEXT = /^[+-]?\d+$/;
  var DECIMAL_NUMBER_TEXT = /^[+-]?(\d+([.,]\d*)?|[.,]\d+)$/;

  // An "empty means the model's default" text box (data-min, data-max):
  // {value, isValid}. value is null when the box is empty or invalid; an
  // invalid box is marked is-invalid.
  function readNumberBox(box, isInteger) {
    var text = box.value.trim();
    var value = Number(text.replace(',', '.'));
    var min = box.getAttribute('data-min');
    var max = box.getAttribute('data-max');
    var isEmpty = text === '';
    var isValid = isEmpty || ((isInteger ? WHOLE_NUMBER_TEXT : DECIMAL_NUMBER_TEXT).test(text) &&
      isFinite(value) && (min === null || value >= Number(min)) && (max === null || value <= Number(max)));
    box.classList.toggle('is-invalid', !isValid);
    return { value: isEmpty || !isValid ? null : value, isValid: isValid };
  }

  // The plain reason of an invalid number box, from its label and range:
  // "Top-k under Advanced must be a whole number from 0 to 2048, or empty for
  // the model's default."
  function numberBoxReason(box, isInteger, where) {
    var label = document.querySelector('label[for="' + box.id + '"]');
    var min = box.getAttribute('data-min');
    var max = box.getAttribute('data-max');
    var range = min !== null && max !== null ? ' from ' + min + ' to ' + max : '';
    return (label ? label.textContent.trim() : 'A box') + ' ' + where + ' must be a ' +
      (isInteger ? 'whole ' : '') + 'number' + range + ', or empty for the model\'s default.';
  }

  // A slider whose default comes from the server: setDefault moves it only
  // until the user moved it or setChosen wrote a remembered value.
  function defaultedSlider(slider, onInput) {
    var isChosen = false;
    slider.addEventListener('input', function () {
      isChosen = true;
      onInput();
    });
    return {
      setDefault: function (value) {
        if (!isChosen) {
          slider.value = String(value);
        }
      },
      setChosen: function (value) {
        slider.value = String(value);
        isChosen = true;
      }
    };
  }

  webui.formatSettingValue = formatSettingValue;
  webui.readNumberBox = readNumberBox;
  webui.numberBoxReason = numberBoxReason;
  webui.defaultedSlider = defaultedSlider;
  webui.formatBytes = formatBytes;
  webui.tooLongReason = tooLongReason;
  webui.formatBytesOf = formatBytesOf;
  webui.formatClock = formatClock;
  webui.formatDuration = formatDuration;
  webui.formatEta = formatEta;
  webui.formatPercent = formatPercent;
  webui.estimateSecondsLeft = estimateSecondsLeft;

  // ---------------------------------------------------------------- DOM helpers

  function byId(id) {
    return document.getElementById(id);
  }

  // Sets data-screen-state on #screen-<name> (or on the element given).
  function setScreenState(screen, state) {
    var element = typeof screen === 'string' ? byId('screen-' + screen) : screen;
    element.setAttribute('data-screen-state', state);
  }

  // A fresh copy of the template's first element.
  function cloneTemplate(templateId) {
    return byId(templateId).content.firstElementChild.cloneNode(true);
  }

  // Fresh copies of all top-level elements of the template (tpl-image-size-option has two).
  function cloneTemplateElements(templateId) {
    return Array.prototype.map.call(byId(templateId).content.children, function (element) {
      return element.cloneNode(true);
    });
  }

  function field(root, name) {
    return root.querySelector('[data-field="' + name + '"]');
  }

  // Sets text only when it changed, so a role="alert" element is not read out again.
  function setTextIfChanged(element, text) {
    if (element.textContent !== text) {
      element.textContent = text;
    }
  }

  // Sets the text of every [data-field] named by a key of values; undefined keys are skipped.
  function fillFields(root, values) {
    Object.keys(values).forEach(function (name) {
      if (values[name] === undefined) {
        return;
      }
      root.querySelectorAll('[data-field="' + name + '"]').forEach(function (element) {
        setTextIfChanged(element, values[name] === null ? '' : String(values[name]));
      });
    });
  }

  var disabledReasons = new WeakMap();

  // The one way to disable a button for a reason: key names the caller, text the reason
  // (null or '' clears it; true = a cause the page already shows, no sentence). Disabled while
  // any reason is set; the first sentence shows in its aria-describedby element.
  function setDisabledReason(button, key, text) {
    var reasons = disabledReasons.get(button);
    if (!reasons) {
      reasons = new Map();
      disabledReasons.set(button, reasons);
    }
    if (text) {
      reasons.set(key, text === true ? '' : String(text));
    } else {
      reasons.delete(key);
    }
    button.disabled = reasons.size > 0;
    var reasonId = button.getAttribute('aria-describedby');
    var reasonElement = reasonId ? byId(reasonId) : null;
    if (reasonElement) {
      var shownText = '';
      reasons.forEach(function (reasonText) {
        shownText = shownText || reasonText;
      });
      setTextIfChanged(reasonElement, shownText);
    }
  }

  // Sets a .progress element: fraction 0..1, or null/undefined for indeterminate.
  function setProgress(progressElement, fraction) {
    var bar = progressElement.querySelector('.progress-bar') || progressElement;
    var isKnown = fraction !== null && fraction !== undefined && fraction >= 0;
    var percent = isKnown ? Math.round(Math.min(1, fraction) * 100) : 0;
    if (progressElement.getAttribute('role') === 'progressbar') {
      if (isKnown) {
        progressElement.setAttribute('aria-valuenow', String(percent));
      } else {
        progressElement.removeAttribute('aria-valuenow');
      }
    }
    bar.classList.toggle('is-indeterminate', !isKnown);
    bar.style.width = (isKnown ? percent : 100) + '%';
  }

  // One sentence for screen readers through #job-announcer.
  function announce(text) {
    var announcer = byId('job-announcer');
    announcer.textContent = '';
    window.setTimeout(function () {
      announcer.textContent = text;
    }, 50);
  }

  // The shared confirm dialog. Resolves true when the user presses the accept button.
  function confirmAction(options) {
    var dialogElement = byId('confirm-dialog');
    var acceptButton = byId('confirm-dialog-accept');
    var dialog = window.bootstrap.Modal.getOrCreateInstance(dialogElement);
    byId('confirm-dialog-title').textContent = options.title || '';
    byId('confirm-dialog-text').textContent = options.text || '';
    acceptButton.textContent = options.acceptLabel || 'Delete';
    byId('confirm-dialog-cancel').textContent = options.cancelLabel || 'Keep';
    return new Promise(function (resolve) {
      var isAccepted = false;
      var isShown = false;
      // Bootstrap ignores hide() while the dialog still fades in.
      function onShown() {
        isShown = true;
        if (isAccepted) {
          dialog.hide();
        }
      }
      function onAccept() {
        isAccepted = true;
        if (isShown) {
          dialog.hide();
        }
      }
      function onHidden() {
        acceptButton.removeEventListener('click', onAccept);
        dialogElement.removeEventListener('shown.bs.modal', onShown);
        dialogElement.removeEventListener('hidden.bs.modal', onHidden);
        resolve(isAccepted);
      }
      acceptButton.addEventListener('click', onAccept);
      dialogElement.addEventListener('shown.bs.modal', onShown);
      dialogElement.addEventListener('hidden.bs.modal', onHidden);
      dialog.show();
    });
  }

  // ---------------------------------------------------------------- phase lines

  // Phase lines every load job writes (uwebuijobs, uwebuioutputs, uwebuichat);
  // a screen puts its own rules before these.
  var DEFAULT_PHASE_LINES = 4;
  var COMMON_PHASE_RULES = [
    // The servers' own plain lines ("Reading the text encoder") show as they are.
    { pattern: /^((Reading|Preparing) the .+)$/, text: '$1' },
    { pattern: /^Unloaded (.+)$/, text: 'Taking $1 out of memory' },
    { pattern: /^Loaded (.+)$/, text: '$1 is ready' },
    { pattern: /^Loading (.+)$/, text: 'Starting' }
  ];

  // The plain lines of a job's phases, one per step, without repeats; lines no
  // rule matches are left out (they show only under Details).
  function plainPhaseLines(phases, screenRules) {
    var rules = (screenRules || []).concat(COMMON_PHASE_RULES);
    var lines = [];
    phases.forEach(function (phase) {
      var plain = rules.filter(function (rule) {
        return rule.pattern.test(phase);
      })[0];
      var text = plain ? phase.replace(plain.pattern, plain.text) : null;
      if (plain && plain.text.indexOf('$1') < 0) {
        text = plain.text;
      }
      if (text && lines[lines.length - 1] !== text) {
        lines.push(text);
      }
    });
    return lines;
  }

  // The last maxLines (default 4) plain lines in phaseLog (done, then running
  // or failed), and every raw line in detailsElement.
  function renderPhaseLog(phaseLog, detailsElement, job, screenRules, maxLines) {
    var phases = job.phases || [];
    var lines = plainPhaseLines(phases, screenRules);
    var lineCount = maxLines || DEFAULT_PHASE_LINES;
    var shownLines = lines.slice(Math.max(0, lines.length - lineCount));
    // The line naming the checkpoint taken out of memory stays first (DESIGN.md).
    if (lines.length > lineCount && /^Unloaded /.test(phases[0] || '')) {
      shownLines = [lines[0]].concat(lines.slice(lines.length - lineCount + 1));
    }
    var isFinished = FINISHED_STATES[job.state] === true;
    while (phaseLog.children.length > shownLines.length) {
      phaseLog.lastElementChild.remove();
    }
    shownLines.forEach(function (line, linePos) {
      var item = phaseLog.children[linePos];
      if (!item) {
        item = document.createElement('li');
        phaseLog.appendChild(item);
      }
      setTextIfChanged(item, line);
      var isLast = linePos === shownLines.length - 1;
      var state = !isLast ? 'done' : (job.state === 'failed' ? 'failed' : (isFinished ? 'done' : 'running'));
      item.setAttribute('data-state', state);
    });
    if (detailsElement) {
      setTextIfChanged(detailsElement, phases.join('\n'));
    }
  }

  webui.renderPhaseLog = renderPhaseLog;

  webui.byId = byId;
  webui.setScreenState = setScreenState;
  webui.cloneTemplate = cloneTemplate;
  webui.cloneTemplateElements = cloneTemplateElements;
  webui.field = field;
  webui.fillFields = fillFields;
  webui.setTextIfChanged = setTextIfChanged;
  webui.setDisabledReason = setDisabledReason;
  webui.setProgress = setProgress;
  webui.announce = announce;
  webui.confirm = confirmAction;

  // ---------------------------------------------------------------- connection

  // One failing listener must not stop the others or the polling.
  function callListener(what, listener, args) {
    try {
      listener.apply(null, args);
    } catch (error) {
      window.console.error('webui: a ' + what + ' listener failed', error);
    }
  }

  var connection = {
    isLost: false,
    listeners: []
  };

  function setConnectionLost(isLost) {
    if (connection.isLost === isLost) {
      return;
    }
    connection.isLost = isLost;
    byId('connection-lost').hidden = !isLost;
    connection.listeners.forEach(function (listener) {
      callListener('connection', listener, [isLost]);
    });
    if (!isLost) {
      jobsStore.refresh();
      refreshSystem();
    }
  }

  webui.connection = {
    isLost: function () {
      return connection.isLost;
    },
    // listener(isLost) runs when the server stops or starts answering again.
    subscribe: function (listener) {
      connection.listeners.push(listener);
    }
  };

  // ---------------------------------------------------------------- API

  // Every failed request rejects with this: status 0 = no answer from the server.
  function ApiError(status, message) {
    this.name = 'ApiError';
    this.status = status;
    this.message = message;
    this.isConnectionError = status === 0;
  }
  ApiError.prototype = Object.create(Error.prototype);
  ApiError.prototype.constructor = ApiError;

  var LOST_CONTACT_MESSAGE = 'This page lost contact with the program. Start the program again, then reload this page.';

  // options.timeoutMs: abort after it (default 10 s; 0 = never, for requests
  // that wait on a job). Every POST and DELETE is sent as application/json.
  function request(method, path, body, options) {
    var timeoutMs = options && options.timeoutMs !== undefined ? options.timeoutMs : REQUEST_TIMEOUT_MS;
    var init = { method: method, headers: { Accept: 'application/json' }, cache: 'no-store' };
    var controller = window.AbortController ? new window.AbortController() : null;
    var timeoutTimer = null;
    if (method !== 'GET' && method !== 'HEAD') {
      init.headers['Content-Type'] = 'application/json';
    }
    if (body !== undefined) {
      init.body = JSON.stringify(body);
    }
    if (controller && timeoutMs > 0) {
      init.signal = controller.signal;
      timeoutTimer = window.setTimeout(function () {
        controller.abort();
      }, timeoutMs);
    }
    return window.fetch(path, init).then(function (response) {
      setConnectionLost(false);
      return response.text().then(function (text) {
        var data = null;
        if (text) {
          try {
            data = JSON.parse(text);
          } catch (parseError) {
            data = null;
          }
        }
        if (!response.ok) {
          var message = data && data.error && data.error.message
            ? data.error.message
            : 'The program answered ' + response.status + ' ' + response.statusText + '.';
          throw new ApiError(response.status, message);
        }
        return data;
      }, function () {
        throw new ApiError(0, 'The answer of the program was cut off. Try again.');
      });
    }, function () {
      setConnectionLost(true);
      if (controller && controller.signal.aborted) {
        throw new ApiError(0, 'The program did not answer within ' + Math.round(timeoutMs / 1000) +
          ' seconds. It may be busy; wait a moment, then try again.');
      }
      throw new ApiError(0, LOST_CONTACT_MESSAGE);
    }).finally(function () {
      window.clearTimeout(timeoutTimer);
    });
  }

  webui.ApiError = ApiError;
  webui.api = {
    get: function (path, options) {
      return request('GET', path, undefined, options);
    },
    post: function (path, body, options) {
      return request('POST', path, body === undefined ? {} : body, options);
    },
    del: function (path, options) {
      return request('DELETE', path, undefined, options);
    }
  };

  // ---------------------------------------------------------------- jobs store

  var FINISHED_STATES = { done: true, failed: true, cancelled: true };

  function isActiveJob(job) {
    return !FINISHED_STATES[job.state];
  }

  // The design's three row kinds: download, load, generation.
  function jobDisplayKind(job) {
    if (job.kind === 'download' || job.kind === 'load') {
      return job.kind;
    }
    return 'generation';
  }

  var jobsStore = {
    jobs: [],                 // newest first, as GET /api/jobs sends them
    clockOffsetMs: 0,         // server time minus browser time
    hasLoaded: false,
    clearedIds: {},
    followedIds: {},          // jobs a screen follows and announces itself
    listeners: [],
    pollTimer: null,
    isFetching: false,

    serverNow: function () {
      return Date.now() + this.clockOffsetMs;
    },

    find: function (jobId) {
      for (var jobPos = 0; jobPos < this.jobs.length; jobPos++) {
        if (this.jobs[jobPos].id === jobId) {
          return this.jobs[jobPos];
        }
      }
      return null;
    },

    // Running jobs (compute lane first), then queued jobs in the order they will start.
    active: function () {
      var activeJobs = this.jobs.filter(isActiveJob);
      return activeJobs.filter(function (job) {
        return job.state === 'running';
      }).sort(function (jobA, jobB) {
        return (jobA.lane === 'compute' ? 0 : 1) - (jobB.lane === 'compute' ? 0 : 1);
      }).concat(activeJobs.filter(function (job) {
        return job.state === 'queued';
      }).reverse());
    },

    // Finished jobs the user has not cleared from the panel, last finished first.
    recent: function () {
      var store = this;
      return this.jobs.filter(function (job) {
        return !isActiveJob(job) && !store.clearedIds[job.id];
      }).sort(function (jobA, jobB) {
        return (jobB.finished_ms || 0) - (jobA.finished_ms || 0);
      });
    },

    clearRecent: function () {
      var store = this;
      this.jobs.forEach(function (job) {
        if (!isActiveJob(job)) {
          store.clearedIds[job.id] = true;
        }
      });
      this.notify([]);
    },

    // listener(store, changes) after every update; changes lists {job, from} state changes.
    subscribe: function (listener) {
      var store = this;
      this.listeners.push(listener);
      if (this.hasLoaded) {
        callListener('jobs', listener, [this, []]);
      }
      return function () {
        store.listeners = store.listeners.filter(function (other) {
          return other !== listener;
        });
      };
    },

    notify: function (changes) {
      var store = this;
      this.listeners.forEach(function (listener) {
        callListener('jobs', listener, [store, changes]);
      });
    },

    update: function (reply) {
      var store = this;
      var previous = {};
      var changes = [];
      this.jobs.forEach(function (job) {
        previous[job.id] = job.state;
      });
      this.clockOffsetMs = reply.now_ms - Date.now();
      this.jobs = reply.jobs;
      if (this.hasLoaded) {
        this.jobs.forEach(function (job) {
          if (previous[job.id] !== job.state) {
            changes.push({ job: job, from: previous[job.id] || null });
          }
        });
      }
      this.hasLoaded = true;
      store.notify(changes);
    },

    refresh: function () {
      var store = this;
      if (this.isFetching) {
        return Promise.resolve(this);
      }
      this.isFetching = true;
      return webui.api.get('/api/jobs').then(function (reply) {
        store.update(reply);
        return store;
      }).finally(function () {
        store.isFetching = false;
        store.schedulePoll();
      });
    },

    // About once a second while a job is queued or running, every few seconds
    // otherwise; none while the page is hidden (visibilitychange restarts it).
    schedulePoll: function () {
      var store = this;
      var delay = connection.isLost ? JOB_POLL_OFFLINE_MS
        : (this.active().length > 0 ? JOB_POLL_ACTIVE_MS : JOB_POLL_IDLE_MS);
      window.clearTimeout(this.pollTimer);
      if (document.hidden) {
        return;
      }
      this.pollTimer = window.setTimeout(function () {
        store.refresh().catch(function () {});
      }, delay);
    },

    // A screen that shows this job and announces its end: the jobs panel's
    // announcement leaves it out.
    follow: function (jobId) {
      this.followedIds[jobId] = true;
    },

    cancel: function (jobId) {
      var store = this;
      return webui.api.post('/api/jobs/' + jobId + '/cancel').catch(function (error) {
        if (error.status !== 409) {
          throw error;
        }
      }).then(function () {
        return store.refresh();
      });
    }
  };

  webui.jobs = jobsStore;
  webui.jobDisplayKind = jobDisplayKind;
  webui.isActiveJob = isActiveJob;

  // "42%", "Step 12 of 28", the job's detail ("96 tokens"), or for a queued job what it waits for.
  function jobProgressText(job) {
    if (job.state === 'queued') {
      var runningJob = jobsStore.jobs.filter(function (other) {
        return other.state === 'running' && other.lane === job.lane;
      })[0];
      return runningJob ? 'starts after ' + runningJob.title : 'starts soon';
    }
    if (job.state === 'running' || job.state === 'failed') {
      if (job.step_count > 0) {
        return 'Step ' + job.step + ' of ' + job.step_count;
      }
      if (job.fraction !== null) {
        return formatPercent(job.fraction);
      }
      return job.detail || '';
    }
    return '';
  }

  function jobElapsedMs(job) {
    if (!job.started_ms) {
      return 0;
    }
    return (job.finished_ms || jobsStore.serverNow()) - job.started_ms;
  }

  function jobElapsedText(job) {
    if (!job.started_ms) {
      return '';
    }
    if (job.state === 'running') {
      return formatClock(jobElapsedMs(job));
    }
    if (job.state === 'done') {
      return 'took ' + formatClock(jobElapsedMs(job));
    }
    return 'after ' + formatClock(jobElapsedMs(job));
  }

  // The server's estimate when it sends one (downloads), else from the elapsed time.
  function jobEtaText(job) {
    if (job.state !== 'running') {
      return '';
    }
    if (job.eta_seconds !== null && job.eta_seconds !== undefined) {
      return formatEta(job.eta_seconds);
    }
    // A generation job counts from its generating stage, not from its load.
    var generatingStartMs = job.result && job.result.generating_started_ms;
    var elapsedMs = generatingStartMs
      ? jobsStore.serverNow() - generatingStartMs
      : jobElapsedMs(job);
    return formatEta(estimateSecondsLeft(elapsedMs, job.fraction));
  }

  webui.jobProgressText = jobProgressText;
  webui.jobElapsedText = jobElapsedText;
  webui.jobEtaText = jobEtaText;

  // ---------------------------------------------------------------- job indicator

  // The running generation or load job, otherwise a running download, otherwise the next queued job.
  function indicatorJob(activeJobs) {
    var computeJob = activeJobs.filter(function (job) {
      return job.state === 'running' && job.lane === 'compute';
    })[0];
    return computeJob || activeJobs[0] || null;
  }

  var shownIndicatorJobId = null;

  function renderJobIndicator(store) {
    var activeJobs = store.active();
    var shownJob = indicatorJob(activeJobs);
    var indicator = byId('job-indicator');
    var countElement = byId('job-indicator-count');
    var cancelButton = byId('job-indicator-cancel');
    indicator.setAttribute('data-state', shownJob ? 'running' : 'idle');
    shownIndicatorJobId = shownJob ? shownJob.id : null;
    countElement.textContent = '';
    if (activeJobs.length >= 2) {
      countElement.textContent = String(activeJobs.length);
      var countLabel = document.createElement('span');
      countLabel.className = 'visually-hidden';
      countLabel.textContent = ' jobs running or queued';
      countElement.appendChild(countLabel);
    }
    if (!shownJob) {
      byId('job-indicator-title').textContent = '';
      byId('job-indicator-progress').textContent = '';
      cancelButton.setAttribute('aria-label', 'Cancel the running job');
      cancelButton.title = 'Cancel the running job';
      return;
    }
    byId('job-indicator-title').textContent = shownJob.title;
    byId('job-indicator-progress').textContent = shownJob.state === 'queued' ? 'Waiting' : jobProgressText(shownJob);
    setProgress(byId('job-indicator-bar'), shownJob.state === 'queued' ? null : shownJob.fraction);
    cancelButton.setAttribute('aria-label', 'Cancel ' + shownJob.title);
    cancelButton.title = 'Cancel ' + shownJob.title;
  }

  // ---------------------------------------------------------------- jobs panel

  var jobRows = {};

  function createJobRow(job) {
    var row = cloneTemplate('tpl-job-row');
    row.setAttribute('data-job-id', String(job.id));
    row.setAttribute('data-kind', jobDisplayKind(job));
    var cancelButton = row.querySelector('[data-action="cancel"]');
    cancelButton.setAttribute('aria-label', 'Cancel ' + job.title);
    cancelButton.addEventListener('click', function () {
      cancelButton.disabled = true;
      jobsStore.cancel(job.id).catch(function () {}).then(function () {
        cancelButton.disabled = false;
      });
    });
    return row;
  }

  function updateJobRow(row, job) {
    row.setAttribute('data-state', job.state);
    fillFields(row, {
      title: job.title,
      'progress-text': jobProgressText(job),
      elapsed: jobElapsedText(job),
      eta: jobEtaText(job),
      error: job.state === 'failed' ? job.error : ''
    });
    setProgress(field(row, 'progress'), job.fraction);
  }

  // Puts the rows of jobs into list in the given order, creating and updating them.
  function placeJobRows(list, jobs, keptIds) {
    jobs.forEach(function (job) {
      var row = jobRows[job.id];
      if (!row) {
        row = createJobRow(job);
        jobRows[job.id] = row;
      }
      updateJobRow(row, job);
      keptIds[job.id] = true;
      list.appendChild(row);
    });
  }

  function renderJobsPanel(store) {
    var keptIds = {};
    var activeJobs = store.active();
    placeJobRows(byId('jobs-active-list'), activeJobs, keptIds);
    placeJobRows(byId('jobs-recent-list'), store.recent(), keptIds);
    Object.keys(jobRows).forEach(function (jobId) {
      if (!keptIds[jobId]) {
        jobRows[jobId].remove();
        delete jobRows[jobId];
      }
    });
    byId('jobs-active-empty').hidden = activeJobs.length > 0;
    byId('jobs-clear-recent').hidden = store.recent().length === 0;
  }

  // One announcement for all state changes of one poll.
  function announceJobChanges(store, changes) {
    var sentences = [];
    changes.forEach(function (change) {
      var job = change.job;
      if (store.followedIds[job.id]) {
        return;
      }
      if (job.state === 'running') {
        sentences.push(job.title + ' started.');
      } else if (job.state === 'done') {
        sentences.push(job.title + ' finished.');
      } else if (job.state === 'failed') {
        sentences.push(job.title + ' failed. ' + job.error);
      } else if (job.state === 'cancelled') {
        sentences.push(job.title + ' was cancelled.');
      }
    });
    if (sentences.length > 0) {
      announce(sentences.join(' '));
    }
  }

  // ---------------------------------------------------------------- status line

  var systemListeners = [];
  var systemTimer = null;
  var systemRequest = null;   // the GET /api/system in flight, or null
  var serverStartedMs = null;

  function renderStatusLine(system) {
    var slot = system.loaded_checkpoint || { state: 'empty' };
    var loadedText = 'nothing';
    if (slot.state === 'loaded') {
      loadedText = slot.name || slot.id;
    } else if (slot.state === 'loading') {
      loadedText = 'loading ' + (slot.name || slot.id);
    }
    byId('status-loaded-checkpoint').textContent = loadedText;
    if (system.process_rss_bytes === null || system.total_ram_bytes === null) {
      byId('status-ram').textContent = system.process_rss_bytes === null ? 'unknown' : formatBytes(system.process_rss_bytes);
    } else {
      byId('status-ram').textContent = formatBytesOf(system.process_rss_bytes, system.total_ram_bytes);
    }
  }

  // A restarted program numbers its jobs from 1 again: forget the cleared ids.
  function noteServerStart(startedMs) {
    if (serverStartedMs !== null && startedMs !== serverStartedMs) {
      jobsStore.clearedIds = {};
      jobsStore.followedIds = {};
      jobsStore.refresh().catch(function () {});
    }
    serverStartedMs = startedMs;
  }

  function scheduleSystemRefresh() {
    window.clearTimeout(systemTimer);
    if (document.hidden) {
      return;
    }
    systemTimer = window.setTimeout(function () {
      refreshSystem().catch(function () {});
    }, SYSTEM_POLL_MS);
  }

  // At most one GET /api/system at a time; a second call shares the first.
  function refreshSystem() {
    if (systemRequest) {
      return systemRequest;
    }
    window.clearTimeout(systemTimer);
    systemRequest = webui.api.get('/api/system').then(function (system) {
      webui.system = system;
      noteServerStart(system.started_ms);
      renderStatusLine(system);
      systemListeners.forEach(function (listener) {
        callListener('system', listener, [system]);
      });
      return system;
    }).finally(function () {
      systemRequest = null;
      scheduleSystemRefresh();
    });
    return systemRequest;
  }

  webui.system = null;
  webui.refreshSystem = refreshSystem;
  // listener(system) after every GET /api/system.
  webui.onSystem = function (listener) {
    systemListeners.push(listener);
    if (webui.system) {
      callListener('system', listener, [webui.system]);
    }
  };

  // ---------------------------------------------------------------- start

  function start() {
    jobsStore.subscribe(function (store, changes) {
      renderJobIndicator(store);
      renderJobsPanel(store);
      announceJobChanges(store, changes);
      // A finished load or generation changes what is in memory.
      if (changes.some(function (change) {
        return !isActiveJob(change.job);
      })) {
        refreshSystem().catch(function () {});
      }
    });
    byId('job-indicator-cancel').addEventListener('click', function () {
      if (shownIndicatorJobId !== null) {
        jobsStore.cancel(shownIndicatorJobId).catch(function () {});
      }
    });
    byId('jobs-clear-recent').addEventListener('click', function () {
      jobsStore.clearRecent();
    });
    byId('connection-retry').addEventListener('click', function () {
      window.location.reload();
    });
    // No polling while the tab is hidden; catch up at once when it shows.
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) {
        window.clearTimeout(jobsStore.pollTimer);
        window.clearTimeout(systemTimer);
      } else {
        jobsStore.refresh().catch(function () {});
        refreshSystem().catch(function () {});
      }
    });
    jobsStore.refresh().catch(function () {});
    refreshSystem().catch(function () {});
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
