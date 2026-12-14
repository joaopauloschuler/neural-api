// The checkpoint store (webui.checkpoints) on top of webui.api and webui.jobs,
// the Models screen, the Home tiles, and per task screen the in-place
// checkpoint panel, the model choice and the line about the model in memory.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var TASKS = ['chat', 'speech', 'music', 'image'];
  var SCREEN_OF_TASK = { chat: 'chat', speech: 'speak', music: 'music', image: 'image' };
  var SCREEN_TITLE_OF_TASK = { chat: 'Chat', speech: 'Speak', music: 'Music', image: 'Image' };
  var MISSING_TITLE = {
    chat: 'Chat needs a model',
    speech: 'Speak needs a voice model',
    music: 'Music needs a model',
    image: 'Image needs a model'
  };
  // The submit button and the label the reason names (its reason element is its aria-describedby).
  var SUBMIT = {
    chat: { button: 'chat-send', label: 'Send' },
    speech: { button: 'speak-submit', label: 'Speak' },
    music: { button: 'music-submit', label: 'Generate' },
    image: { button: 'image-submit', label: 'Generate' }
  };
  var STORAGE_PREFIX = 'webui.checkpoint.';
  var UNLOAD_WAIT_MS = 10 * 60 * 1000;

  // ---------------------------------------------------------------- store

  var STATE_FIELDS = ['state', 'disk_state', 'bytes_on_disk', 'job_id', 'download_error'];
  // An entry absent from GET /api/checkpoint-states.
  var MISSING_STATE = { state: 'missing', disk_state: 'missing', bytes_on_disk: 0, job_id: null, download_error: '' };
  // The fields only GET /api/checkpoints/<id> gives.
  var DETAIL_FIELDS = ['family', 'folders', 'voices', 'default_voice', 'sizes', 'limits', 'defaults'];

  // What the details of an entry read on disk; they are dropped when it changes.
  function diskKey(entry) {
    return entry.disk_state + ':' + entry.bytes_on_disk;
  }

  var store = {
    catalogueVersion: null,       // catalogue_version of the entries
    wantedCatalogueVersion: null, // catalogue_version of the last GET /api/system
    reply: null,          // the last GET /api/checkpoint-states
    entries: [],          // catalogue order: catalogue fields, state fields, details when read
    entryById: {},
    entriesByTask: {},
    recommendedByTask: {},
    stateIds: {},         // id -> true for each entry whose state is not MISSING_STATE
    detailRequests: {},   // id -> GET /api/checkpoints/<id> in flight
    requestErrors: {},    // id -> sentence of a failed download or delete request
    listeners: [],
    fetchPromise: null,
    isFetchWanted: false,
    isRescanWanted: false,
    lastSlotKey: null,

    // GET /api/catalogue when GET /api/system names another version, then GET
    // /api/checkpoint-states (options.rescan: ?rescan=1); a call during a fetch runs one more after it.
    fetch: function (options) {
      var checkpointStore = this;
      this.isRescanWanted = this.isRescanWanted || Boolean(options && options.rescan);
      if (this.fetchPromise) {
        this.isFetchWanted = true;
        return this.fetchPromise;
      }
      var statesPath = '/api/checkpoint-states' + (this.isRescanWanted ? '?rescan=1' : '');
      this.isFetchWanted = false;
      this.isRescanWanted = false;
      this.fetchPromise = this.fetchCatalogue().then(function () {
        return webui.api.get(statesPath);
      }).then(function (reply) {
        checkpointStore.applyStates(reply);
        checkpointStore.notify();
        return checkpointStore;
      }).finally(function () {
        checkpointStore.fetchPromise = null;
        if (checkpointStore.isFetchWanted) {
          checkpointStore.fetch().catch(function () {});
        }
      });
      return this.fetchPromise;
    },

    // The browser asks with the ETag, so an unchanged catalogue costs a 304.
    fetchCatalogue: function () {
      var checkpointStore = this;
      if (this.catalogueVersion !== null && (this.wantedCatalogueVersion === null ||
        this.wantedCatalogueVersion === this.catalogueVersion)) {
        return Promise.resolve();
      }
      return webui.api.get('/api/catalogue', { cache: 'no-cache' }).then(function (catalogue) {
        checkpointStore.setCatalogue(catalogue);
      });
    },

    // New entries, all missing and without details, and their indexes.
    setCatalogue: function (catalogue) {
      var checkpointStore = this;
      this.catalogueVersion = catalogue.catalogue_version;
      this.entries = catalogue.checkpoints.map(function (catalogueEntry) {
        return Object.assign({}, catalogueEntry, MISSING_STATE);
      });
      this.entryById = {};
      this.entriesByTask = {};
      this.recommendedByTask = {};
      this.stateIds = {};
      this.detailRequests = {};
      TASKS.forEach(function (task) {
        checkpointStore.entriesByTask[task] = [];
      });
      this.entries.forEach(function (entry) {
        checkpointStore.entryById[entry.id] = entry;
        if (checkpointStore.entriesByTask[entry.task]) {
          checkpointStore.entriesByTask[entry.task].push(entry);
        }
        if (entry.recommended) {
          checkpointStore.recommendedByTask[entry.task] = entry;
        }
      });
    },

    // An entry the reply leaves out goes back to missing.
    applyStates: function (reply) {
      var checkpointStore = this;
      var formerStateIds = this.stateIds;
      this.stateIds = {};
      this.reply = reply;
      reply.checkpoints.forEach(function (stateFields) {
        var entry = checkpointStore.entryById[stateFields.id];
        if (entry) {
          checkpointStore.applyState(entry, stateFields);
          delete formerStateIds[stateFields.id];
        }
      });
      Object.keys(formerStateIds).forEach(function (id) {
        checkpointStore.applyState(checkpointStore.entryById[id], MISSING_STATE);
      });
    },

    // Copies the state fields; drops details read from other files on disk.
    applyState: function (entry, stateFields) {
      STATE_FIELDS.forEach(function (name) {
        entry[name] = stateFields[name] === undefined ? MISSING_STATE[name] : stateFields[name];
      });
      if (entry.state === 'missing' && !entry.download_error) {
        delete this.stateIds[entry.id];
      } else {
        this.stateIds[entry.id] = true;
      }
      if (entry.detailKey !== undefined && entry.detailKey !== diskKey(entry)) {
        DETAIL_FIELDS.forEach(function (name) {
          delete entry[name];
        });
        delete entry.detailKey;
      }
    },

    // A whole entry (GET /api/checkpoints/<id>, the download and delete replies).
    applyDetails: function (checkpoint) {
      var entry = this.entryById[checkpoint.id];
      if (!entry) {
        return;
      }
      this.applyState(entry, checkpoint);
      DETAIL_FIELDS.forEach(function (name) {
        if (checkpoint[name] === undefined) {
          delete entry[name];
        } else {
          entry[name] = checkpoint[name];
        }
      });
      entry.detailKey = diskKey(entry);
    },

    // True when the entry carries the DETAIL_FIELDS its task has.
    hasDetails: function (entry) {
      return entry.detailKey !== undefined;
    },

    // GET /api/checkpoints/<id> unless the details are here or on their way; resolves the entry.
    fetchDetails: function (id) {
      var checkpointStore = this;
      var entry = this.entryById[id];
      if (!entry || this.hasDetails(entry)) {
        return Promise.resolve(entry || null);
      }
      if (!this.detailRequests[id]) {
        var request = webui.api.get('/api/checkpoints/' + encodeURIComponent(id)).then(function (reply) {
          checkpointStore.applyDetails(reply.checkpoint);
          checkpointStore.notify();
          return checkpointStore.entryById[id] || null;
        }).finally(function () {
          if (checkpointStore.detailRequests[id] === request) {
            delete checkpointStore.detailRequests[id];
          }
        });
        this.detailRequests[id] = request;
      }
      return this.detailRequests[id];
    },

    find: function (id) {
      return this.entryById[id] || null;
    },

    // The task's entries in catalogue order (the store's own array: do not change it).
    byTask: function (task) {
      return this.entriesByTask[task] || [];
    },

    recommended: function (task) {
      return this.recommendedByTask[task] || null;
    },

    // Entries of the task with every file on disk (loaded ones included).
    onDisk: function (task) {
      return this.byTask(task).filter(function (entry) {
        return entry.disk_state === 'on_disk';
      });
    },

    // True while a download of any entry is queued or running.
    hasDownloads: function () {
      var checkpointStore = this;
      return Object.keys(this.stateIds).some(function (id) {
        return checkpointStore.entryById[id].state === 'downloading';
      });
    },

    // The download job of the entry from webui.jobs, or null.
    downloadJob: function (entry) {
      if (entry.job_id === null || entry.job_id === undefined) {
        return null;
      }
      return webui.jobs.find(entry.job_id);
    },

    // {fraction, bytesDone, bytesTotal, etaSeconds, file} of a downloading entry.
    progress: function (entry) {
      var job = this.downloadJob(entry);
      if (!job) {
        return { fraction: 0, bytesDone: entry.bytes_on_disk, bytesTotal: entry.size_bytes, etaSeconds: null, file: '' };
      }
      return {
        fraction: job.fraction,
        bytesDone: job.bytes_done === null ? entry.bytes_on_disk : job.bytes_done,
        bytesTotal: job.bytes_total === null ? entry.size_bytes : job.bytes_total,
        etaSeconds: job.eta_seconds,
        file: job.state === 'running' ? job.detail : 'Waiting for another download to finish'
      };
    },

    // Notes about a running delete, such as the wait for a busy compute lane.
    notes: {},

    // The failure sentence to show for the entry, or ''.
    errorText: function (entry) {
      return this.requestErrors[entry.id] || entry.download_error || '';
    },

    // The model the task uses: the remembered choice, else the recommended one,
    // else the first; only among models on disk. null when none is on disk.
    selected: function (task) {
      var onDisk = this.onDisk(task);
      var rememberedId = null;
      try {
        rememberedId = window.localStorage.getItem(STORAGE_PREFIX + task);
      } catch (storageError) {
        rememberedId = null;
      }
      var pick = onDisk.filter(function (entry) {
        return entry.id === rememberedId;
      })[0] || onDisk.filter(function (entry) {
        return entry.recommended;
      })[0] || onDisk[0];
      return pick || null;
    },

    select: function (task, id) {
      try {
        window.localStorage.setItem(STORAGE_PREFIX + task, id);
      } catch (storageError) {
        // Private windows may refuse; the choice then lasts until reload.
      }
      this.notify();
    },

    // {state: 'ready' | 'downloading' | 'missing', entry} for a task screen.
    availability: function (task) {
      var readyEntry = this.selected(task);
      if (readyEntry) {
        return { state: 'ready', entry: readyEntry };
      }
      var downloadingEntry = this.byTask(task).filter(function (entry) {
        return entry.state === 'downloading';
      })[0];
      if (downloadingEntry) {
        return { state: 'downloading', entry: downloadingEntry };
      }
      return { state: 'missing', entry: this.recommended(task) };
    },

    // Resolves null when the user cancelled at the memory question.
    download: function (id) {
      var checkpointStore = this;
      return confirmMemory(this.find(id)).then(function (isAccepted) {
        return isAccepted ? checkpointStore.startDownload(id) : null;
      });
    },

    startDownload: function (id) {
      var checkpointStore = this;
      delete this.requestErrors[id];
      return webui.api.post('/api/checkpoints/' + encodeURIComponent(id) + '/download').then(function (reply) {
        checkpointStore.applyDetails(reply.checkpoint);
        return webui.jobs.refresh().then(function () {
          checkpointStore.notify();
          return reply.job;
        });
      }, function (error) {
        checkpointStore.requestErrors[id] = error.message;
        checkpointStore.notify();
        throw error;
      });
    },

    cancelDownload: function (id) {
      var entry = this.find(id);
      if (!entry || entry.job_id === null) {
        return Promise.resolve();
      }
      return webui.jobs.cancel(entry.job_id);
    },

    // Unloads the model first when it is in memory, then deletes its files.
    remove: function (id) {
      var checkpointStore = this;
      var entry = this.find(id);
      delete this.requestErrors[id];
      var unloaded = entry && entry.state === 'loaded'
        ? webui.api.post('/api/unload').then(function (reply) {
          return waitForJob(reply.job.id, function (job, jobsStore) {
            checkpointStore.setNote(id, job.state === 'queued' ? waitingText(jobsStore, job) : '');
          });
        })
        : Promise.resolve();
      return unloaded.then(function () {
        checkpointStore.setNote(id, '');
        return webui.api.del('/api/checkpoints/' + encodeURIComponent(id));
      }).then(function (reply) {
        checkpointStore.applyDetails(reply.checkpoint);
        webui.announce(reply.freed_bytes > 0
          ? 'Deleted ' + reply.checkpoint.name + '. ' + webui.formatBytes(reply.freed_bytes) + ' freed.'
          : 'Deleted ' + reply.checkpoint.name + '.');
        webui.refreshSystem().catch(function () {});
        return checkpointStore.fetch();
      }, function (error) {
        checkpointStore.notes[id] = '';
        checkpointStore.requestErrors[id] = error.message;
        checkpointStore.notify();
        throw error;
      });
    },

    setNote: function (id, text) {
      if ((this.notes[id] || '') !== text) {
        this.notes[id] = text;
        this.notify();
      }
    },

    // listener(store) after every change, including download progress.
    subscribe: function (listener) {
      var checkpointStore = this;
      this.listeners.push(listener);
      if (this.reply) {
        webui.callListener('checkpoints', listener, [this]);
      }
      return function () {
        checkpointStore.listeners = checkpointStore.listeners.filter(function (other) {
          return other !== listener;
        });
      };
    },

    notify: function () {
      var checkpointStore = this;
      this.listeners.forEach(function (listener) {
        webui.callListener('checkpoints', listener, [checkpointStore]);
      });
    }
  };

  var GB = 1024 * 1024 * 1024;
  // Ids of the models the user chose "Try anyway" for, this page load.
  var memoryConfirmedIds = {};

  // Bytes in GB as shown: one decimal below 10 GB, else whole.
  function shownGB(bytes) {
    var gb = bytes / GB;
    return gb < 10 ? Math.round(gb * 10) / 10 : Math.round(gb);
  }

  // "Qwen-Image 2.1 needs about 13 GB of memory ..." when the entry's
  // ram_bytes is above this computer's memory as both are shown; else ''.
  function memoryWarning(entry) {
    var system = webui.system;
    if (!entry || !entry.ram_bytes || !system || !system.total_ram_bytes) {
      return '';
    }
    var need = shownGB(entry.ram_bytes);
    var have = shownGB(system.total_ram_bytes);
    if (need <= have) {
      return '';
    }
    return entry.name + (entry.ram_bytes_is_lower_bound
      ? ' needs at least about ' + need + ' GB of memory while it works.'
      : ' needs about ' + need + ' GB of memory while it works (an estimate).') +
      ' This computer has ' + have + ' GB. The program may become very slow or stop.' +
      ' Choose a smaller model, or use a computer with more memory.';
  }

  // Resolves true at once when the entry fits or the user already chose "Try
  // anyway" for it; else asks through the confirm dialog.
  function confirmMemory(entry) {
    var text = memoryWarning(entry);
    if (!text || memoryConfirmedIds[entry.id]) {
      return Promise.resolve(true);
    }
    return webui.confirm({
      title: entry.name + ' may not fit in this computer\'s memory',
      text: text,
      acceptLabel: 'Try anyway',
      cancelLabel: 'Cancel'
    }).then(function (isAccepted) {
      if (isAccepted) {
        memoryConfirmedIds[entry.id] = true;
      }
      return isAccepted;
    });
  }

  function showMemoryWarning(element, entry) {
    if (element) {
      var text = memoryWarning(entry);
      webui.setTextIfChanged(element, text);
      element.hidden = text === '';
    }
  }

  // "Waiting for <title> to finish before freeing memory." for a queued unload.
  function waitingText(jobsStore, job) {
    var runningJob = jobsStore.jobs.filter(function (other) {
      return other.state === 'running' && other.lane === job.lane;
    })[0];
    return runningJob ? 'Waiting for ' + runningJob.title + ' to finish before freeing memory.' : '';
  }

  // Resolves when the job has finished (any final state); onChange(job, jobsStore) meanwhile.
  function waitForJob(jobId, onChange) {
    return new Promise(function (resolve, reject) {
      var startMs = Date.now();
      webui.jobs.follow(jobId);
      var unsubscribe = webui.jobs.subscribe(function (jobsStore) {
        var job = jobsStore.find(jobId);
        if (job && !webui.isActiveJob(job)) {
          unsubscribe();
          resolve(job);
        } else if (Date.now() - startMs > UNLOAD_WAIT_MS) {
          unsubscribe();
          reject(new webui.ApiError(0, 'Freeing the memory took too long. Wait until the running task ends, then press Delete again.'));
        } else if (job && onChange) {
          onChange(job, jobsStore);
        }
      });
      webui.jobs.refresh().catch(function () {});
    });
  }

  webui.checkpoints = store;
  store.confirmMemory = confirmMemory;

  // ---------------------------------------------------------------- shared rendering

  // Fills the progress parts (progress, percent, bytes, eta, file) inside root;
  // the server's "File 3 of 7: name" shows as "Part 3 of 7", the name as its title.
  // "Continue download (1.2 of 4.3 GB already here)"; below half a megabyte on
  // disk (only small files) that count would read "0 MB", so the size alone.
  function downloadLabel(entry) {
    if (entry.disk_state !== 'partial') {
      return 'Download ' + entry.name + ' (' + webui.formatBytes(entry.size_bytes) + ')';
    }
    if (entry.bytes_on_disk < 512 * 1024) {
      return 'Continue download (' + webui.formatBytes(entry.size_bytes) + ')';
    }
    return 'Continue download (' + webui.formatBytesOf(entry.bytes_on_disk, entry.size_bytes) + ' already here)';
  }

  function fillDownloadProgress(root, entry) {
    var progress = store.progress(entry);
    var fileMatch = /^File (\d+) of (\d+): (.*)$/.exec(progress.file || '');
    var fileElement = webui.field(root, 'file');
    webui.setProgress(webui.field(root, 'progress'), progress.fraction);
    webui.fillFields(root, {
      percent: webui.formatPercent(progress.fraction || 0),
      bytes: webui.formatBytesOf(progress.bytesDone, progress.bytesTotal),
      eta: webui.formatEta(progress.etaSeconds),
      file: fileMatch ? 'Part ' + fileMatch[1] + ' of ' + fileMatch[2] : progress.file
    });
    if (fileMatch) {
      fileElement.title = fileMatch[3];
    } else {
      fileElement.removeAttribute('title');
    }
  }

  // The licence sentence of the entry, shown only when the catalogue has one.
  function showLicence(element, entry) {
    webui.setTextIfChanged(element, entry.licence || '');
    element.hidden = !entry.licence;
  }

  function runAction(button, action) {
    button.disabled = true;
    action().catch(function () {}).then(function () {
      button.disabled = false;
    });
  }

  function confirmDelete(entry) {
    var freedText = entry.bytes_on_disk > 0
      ? 'This frees up to ' + webui.formatBytes(entry.bytes_on_disk) + ' of disk space.'
      : 'Its downloaded files are removed.';
    return webui.confirm({
      title: 'Delete ' + entry.name + '?',
      text: freedText + ' You can download it again later.',
      acceptLabel: 'Delete',
      cancelLabel: 'Keep'
    });
  }

  // ---------------------------------------------------------------- Models screen

  var DESIGN_ENTRY_STATE = {
    missing: 'not-downloaded',
    partial: 'partial',
    downloading: 'downloading',
    on_disk: 'on-disk',
    loading: 'loading',
    loaded: 'loaded'
  };

  // Rows a group shows at first and adds per "Show more".
  var ROWS_PER_STEP = 50;
  var entryRows = {};
  var shownRowCounts = { chat: ROWS_PER_STEP, speech: ROWS_PER_STEP, music: ROWS_PER_STEP, image: ROWS_PER_STEP };
  // The task group #checkpoints/<task> asks for, until it is shown.
  var routedTask = null;
  // Download job id -> entry id of downloads started on the Models screen.
  var modelsScreenDownloads = {};

  function createEntryRow(id) {
    var row = webui.cloneTemplate('tpl-checkpoint-entry');
    row.setAttribute('data-checkpoint-id', id);
    row.querySelectorAll('[data-action="download"]').forEach(function (downloadButton) {
      downloadButton.addEventListener('click', function (event) {
        runAction(event.currentTarget, function () {
          return store.download(id).then(function (job) {
            if (job) {
              modelsScreenDownloads[job.id] = id;
              webui.jobs.follow(job.id);
              webui.announce(job.title + ' started.');
            }
          });
        });
      });
    });
    row.querySelector('[data-action="cancel-download"]').addEventListener('click', function (event) {
      runAction(event.currentTarget, function () {
        return store.cancelDownload(id);
      });
    });
    row.querySelectorAll('[data-action="delete"]').forEach(function (deleteButton) {
      deleteButton.addEventListener('click', function (event) {
        var button = event.currentTarget;
        var entry = store.find(id);
        if (!entry) {
          return;
        }
        confirmDelete(entry).then(function (isAccepted) {
          if (isAccepted) {
            runAction(button, function () {
              return store.remove(id);
            });
          }
        });
      });
    });
    return row;
  }

  // Only while the screen shows; each group lists its first shownRowCounts[task] entries.
  function renderModelsScreen() {
    var reply = store.reply;
    if (!reply || byId('screen-checkpoints').hidden) {
      return;
    }
    byId('checkpoints-folder-path').textContent = reply.folder;
    byId('checkpoints-disk-use').textContent = webui.formatBytes(reply.folder_bytes) + ' used';
    byId('checkpoints-disk-free').textContent = reply.free_bytes === null ? 'free space unknown' : webui.formatBytes(reply.free_bytes) + ' free';
    var keptIds = {};
    TASKS.forEach(function (task) {
      var list = byId('checkpoints-list-' + task);
      var entries = store.byTask(task);
      var shownEntries = entries.slice(0, shownRowCounts[task]);
      byId('checkpoints-group-' + task).hidden = entries.length === 0;
      byId('checkpoints-more-' + task).hidden = shownEntries.length === entries.length;
      shownEntries.forEach(function (entry, rowPos) {
        var row = entryRows[entry.id];
        if (!row) {
          row = createEntryRow(entry.id);
          entryRows[entry.id] = row;
        }
        keptIds[entry.id] = true;
        row.setAttribute('data-task', entry.task);
        row.setAttribute('data-state', DESIGN_ENTRY_STATE[entry.state] || 'not-downloaded');
        webui.fillFields(row, {
          name: entry.name,
          description: entry.description,
          size: webui.formatBytes(entry.size_bytes),
          'partial-bytes': entry.bytes_on_disk < 512 * 1024 ? 'under 1 MB' : webui.formatBytes(entry.bytes_on_disk),
          error: entry.state === 'downloading' ? '' : store.errorText(entry),
          note: store.notes[entry.id] || ''
        });
        webui.field(row, 'recommended').hidden = !entry.recommended;
        showLicence(webui.field(row, 'licence'), entry);
        showMemoryWarning(webui.field(row, 'memory-warning'), entry);
        if (entry.state === 'downloading') {
          fillDownloadProgress(row, entry);
        }
        if (list.children[rowPos] !== row) {
          list.insertBefore(row, list.children[rowPos] || null);
        }
      });
    });
    Object.keys(entryRows).forEach(function (id) {
      if (!keptIds[id]) {
        entryRows[id].remove();
        delete entryRows[id];
      }
    });
    showRoutedTask();
  }

  // Scrolls to the group of #checkpoints/<task> and focuses its heading, once.
  function showRoutedTask() {
    if (routedTask === null || byId('checkpoints-group-' + routedTask).hidden) {
      return;
    }
    var heading = byId('checkpoints-group-' + routedTask + '-heading');
    routedTask = null;
    heading.scrollIntoView({ block: 'start' });
    heading.focus({ preventScroll: true });
  }

  // #checkpoints/<task> shows that task's group; another sub-path the plain screen.
  function onModelsRoute(subPath) {
    routedTask = subPath.length === 1 && TASKS.indexOf(subPath[0]) >= 0 ? subPath[0] : null;
    renderModelsScreen();
  }

  function attachShowMore(task) {
    byId('checkpoints-more-' + task).addEventListener('click', function (event) {
      shownRowCounts[task] += ROWS_PER_STEP;
      renderModelsScreen();
      if (event.currentTarget.hidden) {
        byId('checkpoints-group-' + task + '-heading').focus();
      }
    });
  }

  // ---------------------------------------------------------------- Home tiles

  function renderHomeTiles() {
    document.querySelectorAll('.home-tile[data-task]').forEach(function (tile) {
      var availability = store.availability(tile.getAttribute('data-task'));
      tile.setAttribute('data-state', availability.state);
      var entry = availability.entry;
      webui.fillFields(tile, {
        percent: availability.state === 'downloading' ? webui.formatPercent(store.progress(entry).fraction || 0) : ''
      });
    });
  }

  // ---------------------------------------------------------------- checkpoint panel

  // The in-place panel of a task screen: the download of the recommended model while
  // none is on disk, its progress, and the screen state missing / downloading / ready.
  function attachPanel(task) {
    var screen = byId('screen-' + SCREEN_OF_TASK[task]);
    var slot = byId(SCREEN_OF_TASK[task] + '-checkpoint-panel');
    var submit = SUBMIT[task];
    var panel = null;
    var shownId = null;

    function createPanel() {
      panel = webui.cloneTemplate('tpl-checkpoint-panel');
      webui.field(panel, 'other-checkpoints').href = '#checkpoints/' + task;
      panel.querySelector('[data-action="download"]').addEventListener('click', function (event) {
        runAction(event.currentTarget, function () {
          return store.download(shownId);
        });
      });
      panel.querySelector('[data-action="cancel-download"]').addEventListener('click', function (event) {
        runAction(event.currentTarget, function () {
          return store.cancelDownload(shownId);
        });
      });
      slot.textContent = '';
      slot.appendChild(panel);
    }

    // The screen scripts add their own reasons under other keys.
    function setSubmitBlocked(reasonText) {
      webui.setDisabledReason(byId(submit.button), 'checkpoint', reasonText || null);
    }

    // webui:checkpoint goes out only once the entry's details are here, so the
    // screen scripts never fill voices, sizes or defaults without them.
    function render() {
      var availability = store.availability(task);
      var entry = availability.entry;
      var hasDetails = !entry || store.hasDetails(entry);
      var screenState = screen.getAttribute('data-screen-state');
      if (!hasDetails) {
        store.fetchDetails(entry.id).catch(function () {});
      }
      // Before generating: the screen's line; before downloading: the panel's.
      showMemoryWarning(byId(SCREEN_OF_TASK[task] + '-memory-warning'),
        availability.state === 'ready' ? entry : null);
      if (availability.state === 'ready') {
        // Without the details the screen keeps what it shows and its button waits.
        setSubmitBlocked(hasDetails ? '' : true);
        if (!hasDetails) {
          return;
        }
        if (screenState === 'missing' || screenState === 'downloading') {
          webui.setScreenState(screen, 'ready');
        }
        screen.dispatchEvent(new CustomEvent('webui:checkpoint', { detail: availability }));
        return;
      }
      if (!entry) {
        return;
      }
      if (!panel) {
        createPanel();
      }
      shownId = entry.id;
      panel.setAttribute('data-checkpoint-id', entry.id);
      webui.fillFields(panel, {
        'missing-title': MISSING_TITLE[task],
        description: entry.description + ' It downloads once and stays on this computer.',
        name: entry.name,
        'download-label': downloadLabel(entry),
        error: store.errorText(entry)
      });
      showLicence(webui.field(panel, 'licence'), entry);
      webui.field(panel, 'other-checkpoints').hidden = store.byTask(task).length < 2;
      showMemoryWarning(webui.field(panel, 'memory-warning'), entry);
      if (availability.state === 'downloading') {
        fillDownloadProgress(panel, entry);
        setSubmitBlocked(submit.label + ' turns on when the download finishes.');
      } else {
        setSubmitBlocked(task === 'speech' ? 'Download the voice model first.' : 'Download the model first.');
      }
      if (!webui.JOB_OWNED_SCREEN_STATES[screenState] && screenState !== availability.state) {
        webui.setScreenState(screen, availability.state);
      }
      if (hasDetails) {
        screen.dispatchEvent(new CustomEvent('webui:checkpoint', { detail: availability }));
      }
    }

    store.subscribe(render);
  }

  // ---------------------------------------------------------------- model choice

  // The select #<screen>-checkpoint-select in #<screen>-checkpoint-choice,
  // hidden while fewer than two models of the task are on disk.
  function attachChoice(task) {
    var select = byId(SCREEN_OF_TASK[task] + '-checkpoint-select');
    var box = byId(SCREEN_OF_TASK[task] + '-checkpoint-choice');
    select.addEventListener('change', function () {
      store.select(task, select.value);
    });
    store.subscribe(function () {
      var onDisk = store.onDisk(task);
      var selectedEntry = store.selected(task);
      var wantedIds = onDisk.map(function (entry) {
        return entry.id;
      }).join('\n');
      var shownIds = Array.prototype.map.call(select.options, function (option) {
        return option.value;
      }).join('\n');
      if (wantedIds !== shownIds) {
        select.textContent = '';
        onDisk.forEach(function (entry) {
          var option = document.createElement('option');
          option.value = entry.id;
          option.textContent = entry.name;
          select.appendChild(option);
        });
      }
      if (selectedEntry) {
        select.value = selectedEntry.id;
      }
      box.hidden = onDisk.length < 2;
    });
  }

  // ---------------------------------------------------------------- model in memory

  // #<screen>-swap-note: when another model is in memory, the first result
  // also takes it out and reads this screen's model.
  function attachSwapNote(task) {
    var screen = byId('screen-' + SCREEN_OF_TASK[task]);
    var note = byId(SCREEN_OF_TASK[task] + '-swap-note');

    function render() {
      var slot = webui.system && webui.system.loaded_checkpoint;
      var entry = store.reply ? store.selected(task) : null;
      var isOther = slot && slot.state === 'loaded' && entry && slot.id !== entry.id;
      var isShown = !!isOther && screen.getAttribute('data-screen-state') === 'ready';
      webui.setTextIfChanged(note, isShown ? (slot.name || slot.id) + ' is in memory now. ' + SUBMIT[task].label +
        ' first replaces it with ' + entry.name + ', so the first result takes longer.' : '');
      note.hidden = !isShown;
    }

    store.subscribe(render);
    webui.onSystem(render);
    new MutationObserver(render).observe(screen, { attributes: true, attributeFilter: ['data-screen-state'] });
  }

  // A download started on the Models screen that ends done: its model is now
  // the one its task uses.
  function useDownloadedModels(changes) {
    changes.forEach(function (change) {
      var id = modelsScreenDownloads[change.job.id];
      if (id === undefined || webui.isActiveJob(change.job)) {
        return;
      }
      delete modelsScreenDownloads[change.job.id];
      var entry = store.find(id);
      if (change.job.state === 'done' && entry) {
        store.select(entry.task, id);
        webui.announce(entry.name + ' is now used for ' + SCREEN_TITLE_OF_TASK[entry.task] + '.');
      } else if (entry) {
        webui.announce(change.job.title + (change.job.state === 'failed' ? ' failed. ' + change.job.error : ' was cancelled.'));
      }
    });
  }

  // ---------------------------------------------------------------- start

  function slotKey(system) {
    var slot = system.loaded_checkpoint || {};
    return (slot.state || '') + ':' + (slot.id || '');
  }

  function start() {
    store.subscribe(function () {
      renderModelsScreen();
      renderHomeTiles();
    });
    TASKS.forEach(attachPanel);
    TASKS.forEach(attachChoice);
    TASKS.forEach(attachSwapNote);
    TASKS.forEach(attachShowMore);
    // Opening the Models screen reads every entry's files again (?rescan=1).
    document.addEventListener('webui:route', function (event) {
      if (event.detail.screenName === 'checkpoints') {
        store.fetch({ rescan: true }).catch(function () {});
        onModelsRoute(event.detail.subPath);
      }
    });
    document.addEventListener('webui:server-restart', function () {
      modelsScreenDownloads = {};
    });
    webui.jobs.subscribe(function (jobsStore, changes) {
      useDownloadedModels(changes);
      // A download or load that started or ended changes the list; a running
      // download only moves its progress.
      var isListChanged = changes.some(function (change) {
        var displayKind = webui.jobDisplayKind(change.job);
        return displayKind === 'download' || displayKind === 'load' || !webui.isActiveJob(change.job);
      });
      if (isListChanged) {
        store.fetch().catch(function () {});
      } else if (store.reply && store.hasDownloads()) {
        store.notify();
      }
    });
    var totalRamBytes = null;
    webui.onSystem(function (system) {
      // The memory warnings compare with this number.
      if (system.total_ram_bytes !== totalRamBytes) {
        totalRamBytes = system.total_ram_bytes;
        if (store.reply) {
          store.notify();
        }
      }
      store.wantedCatalogueVersion = system.catalogue_version;
      var key = slotKey(system);
      var isCatalogueChanged = store.catalogueVersion !== null && system.catalogue_version !== store.catalogueVersion;
      if (isCatalogueChanged || (store.lastSlotKey !== null && key !== store.lastSlotKey)) {
        store.fetch().catch(function () {});
      }
      store.lastSlotKey = key;
    });
    webui.connection.subscribe(function (isLost) {
      if (!isLost) {
        store.fetch().catch(function () {});
      }
    });
    var modelsScreen = byId('screen-checkpoints');
    if (!modelsScreen.hidden) {
      onModelsRoute(modelsScreen.dataset.route ? modelsScreen.dataset.route.split('/') : []);
    }
    store.fetch({ rescan: true }).catch(function () {});
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
