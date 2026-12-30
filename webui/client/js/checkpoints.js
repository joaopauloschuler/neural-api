// The checkpoint store (webui.checkpoints) on top of webui.api and webui.jobs, the
// Home tiles, and per task screen the in-place checkpoint panel, the model choice
// and the line about the model in memory. checkpoints-screen.js draws the Models screen.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var TASKS = ['chat', 'speech', 'music', 'image', 'upscale', 'transcribe', 'cutout', 'colorize', 'blur', 'detect', 'erase', 'translate', 'search', 'photo-search', 'describe', 'classify'];
  // Classify is a view of the Classifiers screen; its parts carry the ids classify-*.
  var SCREEN_OF_TASK = { chat: 'chat', speech: 'speak', music: 'music', image: 'image', upscale: 'enlarge',
    transcribe: 'transcribe', translate: 'translate', cutout: 'cutout', colorize: 'colorize', blur: 'blur',
    detect: 'detect', erase: 'erase', search: 'search-texts', 'photo-search': 'find-photos', describe: 'describe', classify: 'classify' };
  var SCREEN_TITLE_OF_TASK = { chat: 'Chat', speech: 'Speak', music: 'Music', image: 'Image', upscale: 'Image Enlarge',
    transcribe: 'Transcribe', translate: 'Translate', cutout: 'Cut Out', colorize: 'Colorize', blur: 'Blur Background',
    detect: 'Find Objects', erase: 'Erase', search: 'Search by Meaning', 'photo-search': 'Find Photos by Words', describe: 'Describe Pictures',
    classify: 'Classifiers' };
  var MISSING_TITLE = {
    chat: 'Chat needs a model',
    speech: 'Speak needs a voice model',
    music: 'Music needs a model',
    image: 'Image needs a model',
    transcribe: 'Transcribe needs a model',
    translate: 'Translate needs a model',
    cutout: 'Cut Out needs a model',
    colorize: 'Colorize needs a model',
    blur: 'Blur Background needs a model',
    detect: 'Find Objects needs a model',
    erase: 'Erase needs a model',
    search: 'Search by Meaning needs a model',
    'photo-search': 'Find Photos by Words needs a model',
    describe: 'Describe Pictures needs a model'
  };
  // The tasks whose screen has a model choice and the line about the model in
  // memory; Image Enlarge, Colorize, Blur Background, Moving 3D Photo, Erase, Search by Meaning, Find Photos by Words and Describe Pictures have none.
  var CHOICE_TASKS = ['chat', 'speech', 'music', 'image', 'transcribe', 'translate', 'cutout', 'detect', 'classify'];
  // The submit button and the label the reason names (its reason element is its aria-describedby).
  var SUBMIT = {
    chat: { button: 'chat-send', label: 'Send' },
    speech: { button: 'speak-submit', label: 'Speak' },
    music: { button: 'music-submit', label: 'Generate' },
    image: { button: 'image-submit', label: 'Generate' },
    upscale: { button: 'enlarge-submit', label: 'Enlarge' },
    transcribe: { button: 'transcribe-submit', label: 'Transcribe' },
    translate: { button: 'translate-submit', label: 'Translate' },
    cutout: { button: 'cutout-submit', label: 'Cut out' },
    colorize: { button: 'colorize-submit', label: 'Colorize' },
    blur: { button: 'blur-submit', label: 'Blur background' },
    detect: { button: 'detect-submit', label: 'Find objects' },
    erase: { button: 'erase-submit', label: 'Erase' },
    search: { button: 'search-texts-submit', label: 'Search' },
    'photo-search': { button: 'find-photos-submit', label: 'Find photos' },
    describe: { button: 'describe-submit', label: 'Describe' },
    classify: { button: 'classify-submit', label: 'Classify' }
  };
  var STORAGE_PREFIX = 'webui.checkpoint.';
  var RECENT_PREFIX = 'webui.checkpoint.recent.';
  var RECENT_COUNT = 5;
  // The word for the task's models in "Choose another chat model".
  var TASK_WORD = { chat: 'chat', speech: 'voice', music: 'music', image: 'image', upscale: 'image enlarge',
    transcribe: 'transcription', translate: 'translation', cutout: 'cut out', colorize: 'colorize', blur: 'blur background',
    detect: 'object', erase: 'erase', search: 'search', 'photo-search': 'photo search', describe: 'description', classify: 'trained' };
  var UNLOAD_WAIT_MS = 10 * 60 * 1000;
  // The wait before the details of a model are asked for again; it doubles after each failure.
  var DETAIL_RETRY_FIRST_MS = 5000;
  var DETAIL_RETRY_MAX_MS = 60000;
  // Below this many bytes on disk a count would read "0 MB".
  var HALF_MB = 512 * 1024;

  // A map keyed by catalogue text (ids, groups): ids such as "constructor" are its own keys.
  function newMap() {
    return Object.create(null);
  }

  function paneHash(task, id) {
    return '#checkpoints/' + task + '/' + encodeURIComponent(id);
  }

  // Bytes on disk as formatBytes shows them, "under 1 MB" where that would read "0 MB".
  function diskBytesText(bytes) {
    return bytes < HALF_MB ? 'under 1 MB' : webui.formatBytes(bytes);
  }

  // True for a repository id of the form owner/name, neither part "." or "..".
  function isRepoId(repo) {
    return typeof repo === 'string' && /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(repo) &&
      repo.split('/').every(function (segment) {
        return segment !== '.' && segment !== '..';
      });
  }

  // The name of a model the user added, trimmed as the server trims it.
  function trimAddedName(name) {
    return name.replace(/^[\u0000-\u0020]+|[\u0000-\u0020]+$/g, '');
  }

  // True when text has half of a UTF-16 pair without the other half (a loop: a
  // regular expression would need a lookbehind, which older Safari cannot parse).
  function hasLoneSurrogate(text) {
    for (var i = 0; i < text.length; i += 1) {
      var unit = text.charCodeAt(i);
      if (unit >= 0xd800 && unit <= 0xdbff) {
        var next = i + 1 < text.length ? text.charCodeAt(i + 1) : 0;
        if (next < 0xdc00 || next > 0xdfff) {
          return true;
        }
        i += 1;
      } else if (unit >= 0xdc00 && unit <= 0xdfff) {
        return true;
      }
    }
    return false;
  }

  // The server's rule for that name (CheckAddedModelName): '' when it has 1 to 80
  // characters without control characters, text-direction marks or lone surrogates.
  function addedNameProblem(name) {
    var trimmed = trimAddedName(name);
    var isValid = trimmed !== '' && Array.from(trimmed).length <= 80 && !hasLoneSurrogate(trimmed) &&
      !/[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/.test(trimmed);
    return isValid ? '' : 'The name must have 1 to 80 characters, with no line breaks, control characters or text-direction marks. Type another name.';
  }

  // ---------------------------------------------------------------- store

  var STATE_FIELDS = ['state', 'disk_state', 'bytes_on_disk', 'job_id', 'download_error', 'unusable_message',
    'missing_files', 'missing_bytes', 'file_list_outdated'];
  // An entry absent from GET /api/checkpoint-states.
  var MISSING_STATE = { state: 'missing', disk_state: 'missing', bytes_on_disk: 0, job_id: null, download_error: '',
    unusable_message: '', missing_files: [], missing_bytes: null, file_list_outdated: false };
  // The fields only GET /api/checkpoints/<id> gives.
  var DETAIL_FIELDS = ['folders', 'voices', 'default_voice', 'sizes', 'limits', 'defaults', 'classifier'];

  // What the details of an entry read on disk; they are dropped when it changes.
  function diskKey(entry) {
    return entry.disk_state + ':' + entry.bytes_on_disk;
  }

  // " · 1 file missing" for a model on disk that lacks optional files; else ''.
  function missingSuffix(entry) {
    var count = entry.missing_files.length;
    return count === 0 ? '' : ' · ' + count + (count === 1 ? ' file missing' : ' files missing');
  }

  var store = {
    catalogueVersion: null,       // catalogue_version of the entries
    wantedCatalogueVersion: null, // catalogue_version of the last GET /api/system
    reply: null,          // the last GET /api/checkpoint-states
    entries: [],          // catalogue order: catalogue fields, state fields, details when read
    entryById: newMap(),
    entriesByTask: newMap(),
    recommendedByTask: newMap(),
    stateIds: newMap(),         // id -> true for each entry whose state is not MISSING_STATE
    entriesByGroup: newMap(),   // group (id for a version 1 entry) -> its entries in catalogue order
    downloadEntryIds: newMap(), // download job id -> entry id, as the states named them
    detailRequests: newMap(),   // id -> GET /api/checkpoints/<id> in flight
    detailFailures: newMap(),   // id -> {delayMs, timer} once that request failed; timer null: ask again
    requestErrors: newMap(),    // id -> sentence of a failed download or delete request
    pins: newMap(),             // task -> {id, onChoose} while a view of this page fixes the task's model
    unsavedSelections: newMap(), // task -> model id when the browser refuses to save the choice
    notes: newMap(),            // id -> note about a running delete, such as the wait for a busy compute lane
    statesCount: 0,             // GET /api/checkpoint-states replies applied so far
    listeners: [],
    fetchPromise: null,
    isFetchWanted: false,
    isRescanWanted: false,
    lastSlotKey: null,

    // A training or folder import can finish before the next system poll. Wait for
    // the catalogue it requests, including a fetch queued behind an older one.
    refreshList: async function () {
      await webui.refreshSystem({ afterPending: true });
      await this.fetchPromise;
      if (!this.reply || this.wantedCatalogueVersion !== this.catalogueVersion) {
        await (this.fetchPromise || this.fetch());
      }
      if (this.wantedCatalogueVersion !== this.catalogueVersion) {
        throw new Error('The model list changed. Please try again.');
      }
    },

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
        checkpointStore.clearDetailFailures();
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

    // New entries, all missing and without details, and their indexes; the version
    // is set last, so a reply that fails halfway is asked for again. Once a list
    // is here, a reply of another version than the one wanted is dropped: it was
    // sent before a change (the next GET /api/system asks again if it was newer).
    setCatalogue: function (catalogue) {
      if (this.catalogueVersion !== null && this.wantedCatalogueVersion !== null &&
          catalogue.catalogue_version !== this.wantedCatalogueVersion) {
        return;
      }
      var entries = catalogue.checkpoints.map(function (catalogueEntry) {
        return Object.assign({}, catalogueEntry, MISSING_STATE);
      });
      var entryById = newMap();
      var entriesByTask = newMap();
      var entriesByGroup = newMap();
      var recommendedByTask = newMap();
      TASKS.forEach(function (task) {
        entriesByTask[task] = [];
      });
      entries.forEach(function (entry) {
        var groupKey = entry.group || entry.id;
        entryById[entry.id] = entry;
        entriesByGroup[groupKey] = (entriesByGroup[groupKey] || []).concat(entry);
        if (entriesByTask[entry.task]) {
          entriesByTask[entry.task].push(entry);
        }
        if (entry.recommended) {
          recommendedByTask[entry.task] = entry;
        }
      });
      this.entries = entries;
      this.entryById = entryById;
      this.entriesByTask = entriesByTask;
      this.entriesByGroup = entriesByGroup;
      this.recommendedByTask = recommendedByTask;
      this.stateIds = newMap();
      this.detailRequests = newMap();
      this.clearDetailFailures();
      this.catalogueVersion = catalogue.catalogue_version;
    },

    // An entry the reply leaves out goes back to missing.
    applyStates: function (reply) {
      var checkpointStore = this;
      var formerStateIds = this.stateIds;
      this.stateIds = newMap();
      this.reply = reply;
      this.statesCount += 1;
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
      if (entry.job_id !== null && entry.job_id !== undefined) {
        this.downloadEntryIds[entry.job_id] = entry.id;
      }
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
    // statesCount: this.statesCount when a GET was sent; when a states reply came
    // meanwhile and names other files, the reply is older and is dropped.
    applyDetails: function (checkpoint, statesCount) {
      var entry = this.entryById[checkpoint.id];
      if (!entry || (statesCount !== undefined && statesCount !== this.statesCount &&
          diskKey(checkpoint) !== diskKey(entry))) {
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
      this.clearDetailFailure(entry.id);
    },

    // True when the entry carries the DETAIL_FIELDS its task has.
    hasDetails: function (entry) {
      return entry.detailKey !== undefined;
    },

    // True from a failed request for the details until they are here or the states are read again.
    hasDetailFailure: function (entry) {
      return this.detailFailures[entry.id] !== undefined;
    },

    // Waits longer after each failure, then lets the views that still show the entry ask again.
    noteDetailFailure: function (id) {
      var checkpointStore = this;
      var former = this.detailFailures[id];
      var failure = { delayMs: former ? Math.min(former.delayMs * 2, DETAIL_RETRY_MAX_MS) : DETAIL_RETRY_FIRST_MS };
      failure.timer = window.setTimeout(function () {
        failure.timer = null;
        checkpointStore.notify();
      }, failure.delayMs);
      this.detailFailures[id] = failure;
      this.notify();
    },

    clearDetailFailure: function (id) {
      if (this.detailFailures[id]) {
        window.clearTimeout(this.detailFailures[id].timer);
        delete this.detailFailures[id];
      }
    },

    clearDetailFailures: function () {
      Object.keys(this.detailFailures).forEach(this.clearDetailFailure, this);
    },

    // GET /api/checkpoints/<id> unless the details are here, on their way, or wait for
    // their retry; resolves the entry. A reply for another catalogue is dropped.
    fetchDetails: function (id) {
      var checkpointStore = this;
      var entry = this.entryById[id];
      var failure = this.detailFailures[id];
      if (!entry || this.hasDetails(entry) || (failure && failure.timer !== null)) {
        return Promise.resolve(entry || null);
      }
      if (!this.detailRequests[id]) {
        var catalogueVersion = this.catalogueVersion;
        var statesCount = this.statesCount;
        // No longer in flight before notify(), so a view can ask again after a dropped reply.
        var request = webui.api.get('/api/checkpoints/' + encodeURIComponent(id)).finally(function () {
          if (checkpointStore.detailRequests[id] === request) {
            delete checkpointStore.detailRequests[id];
          }
        }).then(function (reply) {
          if (checkpointStore.catalogueVersion === catalogueVersion) {
            checkpointStore.applyDetails(reply.checkpoint, statesCount);
            checkpointStore.notify();
          }
          return checkpointStore.entryById[id] || null;
        }, function (error) {
          if (checkpointStore.catalogueVersion === catalogueVersion) {
            checkpointStore.noteDetailFailure(id);
          }
          throw error;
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

    // The entries of the entry's group in catalogue order (the store's own array).
    groupOf: function (entry) {
      return this.entriesByGroup[entry.group || entry.id] || [entry];
    },

    recommended: function (task) {
      return this.recommendedByTask[task] || null;
    },

    // The entry the task's panel offers: the recommended one, or when it needs more
    // memory than the server has, the largest of its group known to fit.
    offered: function (task) {
      var recommendedEntry = this.recommended(task);
      if (!recommendedEntry || !needsMoreMemory(recommendedEntry)) {
        return recommendedEntry;
      }
      var fitting = this.groupOf(recommendedEntry).filter(function (entry) {
        var need = memoryNeed(entry);
        return need && !need.isLowerBound && !needsMoreMemory(entry);
      }).sort(function (entryA, entryB) {
        return entryB.size_bytes - entryA.size_bytes;
      });
      return fitting[0] || recommendedEntry;
    },

    // "Not downloaded", "Partly downloaded · 1.2 GB here", "Downloading · 42%", "Downloaded", "Loading into memory",
    // "Downloaded · in memory now"; part of the program or trained here: "Ready", "Ready · in memory now", the unusable words.
    stateText: function (entry) {
      if (entry.bundled || entry.trained_by_user || entry.model_folder) {
        return entry.state === 'unusable' ? (entry.bundled ? 'Model file missing' : 'Damaged: cannot be used')
          : entry.state === 'loading' ? 'Loading into memory' : entry.state === 'loaded' ? 'Ready · in memory now' : 'Ready';
      }
      switch (entry.state) {
        case 'downloading':
          return 'Downloading · ' + webui.formatPercent(this.progress(entry).fraction || 0);
        case 'partial':
          return 'Partly downloaded · ' + diskBytesText(entry.bytes_on_disk) + ' here';
        case 'on_disk':
          return 'Downloaded' + missingSuffix(entry);
        case 'loading':
          return 'Loading into memory';
        case 'loaded':
          return 'Downloaded · in memory now' + missingSuffix(entry);
        default:
          return 'Not downloaded';
      }
    },

    // The ids of the task's last used models on disk, newest first (at most RECENT_COUNT).
    recent: function (task) {
      var checkpointStore = this;
      var ids = webui.storage.getJSON(RECENT_PREFIX + task);
      return Array.isArray(ids) ? ids.filter(function (id) {
        var entry = typeof id === 'string' ? checkpointStore.find(id) : null;
        return entry !== null && entry.disk_state === 'on_disk';
      }).slice(0, RECENT_COUNT) : [];
    },

    // Called when a reply starts or a result is asked for with this model.
    noteUsed: function (task, id) {
      var ids = this.recent(task);
      if (ids[0] === id) {
        return;
      }
      ids = [id].concat(ids.filter(function (other) {
        return other !== id;
      })).slice(0, RECENT_COUNT);
      webui.storage.set(RECENT_PREFIX + task, JSON.stringify(ids));
      this.notify();
    },

    // "#checkpoints/<task>/<id>" of a download job's entry, or null when unknown.
    downloadJobHash: function (job) {
      var entry = this.find((job.result && job.result.checkpoint_id) || this.downloadEntryIds[job.id] || '');
      return entry ? paneHash(entry.task, entry.id) : null;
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

    // The failure sentence to show for the entry, or ''.
    errorText: function (entry) {
      return this.requestErrors[entry.id] || entry.download_error || '';
    },

    // The model the task uses: the pinned one, else preferred(); null when it is not on disk.
    selected: function (task) {
      var onDisk = this.onDisk(task);
      var pin = this.pins[task];
      if (pin) {
        return onDisk.filter(function (entry) {
          return entry.id === pin.id;
        })[0] || null;
      }
      return this.preferred(task, onDisk);
    },

    // Of entries of the task: the remembered choice, else the recommended one, else the first; null without entries.
    preferred: function (task, entries) {
      var rememberedId = this.unsavedSelections[task] || webui.storage.get(STORAGE_PREFIX + task);
      return entries.filter(function (entry) {
        return entry.id === rememberedId;
      })[0] || entries.filter(function (entry) {
        return entry.recommended;
      })[0] || entries[0] || null;
    },

    // The model of the task's Video mode among those with takes_video: one on disk, else the one
    // downloading, else the one to download. null when the task has none.
    videoEntry: function (task) {
      var takers = this.byTask(task).filter(function (entry) {
        return entry.takes_video;
      });
      return this.preferred(task, takers.filter(function (entry) {
        return entry.disk_state === 'on_disk';
      })) || takers.filter(function (entry) {
        return entry.state === 'downloading';
      })[0] || takers.filter(function (entry) {
        return entry.recommended;
      })[0] || takers[0] || null;
    },

    select: function (task, id) {
      var key = STORAGE_PREFIX + task;
      webui.storage.set(key, id);
      this.unsavedSelections[task] = webui.storage.get(key) === id ? null : id;
      this.notify();
    },

    // In this page the task's model is id (null: the remembered choice again), whatever other tabs
    // choose; the model choice then calls onChoose(id), when given, in place of select.
    pin: function (task, id, onChoose) {
      if (id === null) {
        delete this.pins[task];
      } else {
        this.pins[task] = { id: id, onChoose: onChoose };
      }
      this.notify();
    },

    // {state: 'ready' | 'downloading' | 'missing' | 'unusable', entry} for a task
    // screen; unusable: its model is part of the program and its file is not usable. A pinned
    // model answers for itself, unless it was trained here: that one has no download to offer.
    availability: function (task) {
      var pinnedEntry = this.pins[task] ? this.find(this.pins[task].id) : null;
      if (pinnedEntry && !pinnedEntry.trained_by_user) {
        return this.availabilityOf(pinnedEntry);
      }
      var readyEntry = this.selected(task);
      if (readyEntry) {
        return { state: 'ready', entry: readyEntry };
      }
      var offeredEntry = this.offered(task);
      if (offeredEntry && (offeredEntry.bundled || offeredEntry.model_folder)) {
        return { state: 'unusable', entry: offeredEntry };
      }
      var downloadingEntry = this.byTask(task).filter(function (entry) {
        return entry.state === 'downloading';
      })[0];
      if (downloadingEntry) {
        return { state: 'downloading', entry: downloadingEntry };
      }
      return { state: 'missing', entry: offeredEntry };
    },

    // availability for this one entry, whatever else its task has.
    availabilityOf: function (entry) {
      return { state: entry.disk_state === 'on_disk' ? 'ready'
        : entry.bundled || entry.model_folder ? 'unusable'
          : entry.state === 'downloading' ? 'downloading' : 'missing', entry: entry };
    },

    // The server's "unusable_message" for a bundled entry whose file is missing or
    // damaged; a fixed sentence when the reply has none.
    unusableText: function (entry) {
      return entry.unusable_message || entry.name + ' is part of this program, but its file is missing or' +
        ' damaged. Install the program again to get the file back.';
    },

    // " <purpose>, choose <the task's first model that isWanted> under Model.", or '' without such a model.
    pointerTo: function (task, purpose, isWanted) {
      var other = this.byTask(task).filter(isWanted)[0];
      // "More models" shows with the model choice, so not before a model is on disk.
      return !other ? '' : ' ' + purpose + ', choose ' + other.name + (other.disk_state === 'on_disk' ? ' under Model.'
        : this.onDisk(task).length ? ' in More models.' : ' in Models.');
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

    // True when getMissing(id) may bring files: some are known to be missing, or
    // the entry was added by a version of the program that asked for fewer.
    canGetMissing: function (entry) {
      return entry.disk_state === 'on_disk' && (entry.missing_files.length > 0 || entry.file_list_outdated);
    },

    // True when getMissing(id) can ask Hugging Face again for files it did not have.
    canCheckFiles: function (entry) {
      return entry.disk_state === 'on_disk' && !entry.bundled && !entry.trained_by_user && !entry.model_folder;
    },

    // Downloads only the files a model on disk lacks; for an added model with none known
    // to be missing the file list is read again at Hugging Face first. Resolves the download job, or null when nothing is missing.
    getMissing: function (id) {
      var checkpointStore = this;
      var entry = this.find(id);
      if (!entry || !(entry.file_list_outdated || (entry.added_by_user && entry.missing_files.length === 0))) {
        return this.startDownload(id);
      }
      delete this.requestErrors[id];
      return webui.api.post('/api/added-models/' + encodeURIComponent(id) + '/refresh', {}, { timeoutMs: 0 }).then(function (reply) {
        return checkpointStore.applyListChange(reply);
      }, function (error) {
        checkpointStore.requestErrors[id] = error.message;
        checkpointStore.notify();
        throw error;
      }).then(function (reply) {
        return reply.job;
      });
    },

    cancelDownload: function (id) {
      var entry = this.find(id);
      if (!entry || entry.job_id === null) {
        return Promise.resolve();
      }
      return webui.jobs.cancel(entry.job_id);
    },

    // Frees the memory first when the entry is loaded, since the server refuses to
    // delete it then; buttonLabel names the button in the sentence of a wait that took too long.
    unloadIfLoaded: function (id, buttonLabel) {
      var checkpointStore = this;
      var entry = this.find(id);
      if (!entry || entry.state !== 'loaded') {
        return Promise.resolve();
      }
      return webui.api.post('/api/unload').then(function (reply) {
        return waitForJob(reply.job.id, buttonLabel, function (job, jobsStore) {
          checkpointStore.setNote(id, job.state === 'queued' ? waitingText(jobsStore, job) : '');
        });
      }).then(function () {
        checkpointStore.setNote(id, '');
      });
    },

    // Unloads the model first when it is in memory, then deletes its files; resolves the
    // DELETE reply. It announces nothing; it reads the states again only when it fails.
    deleteFiles: function (id) {
      var checkpointStore = this;
      delete this.requestErrors[id];
      return this.unloadIfLoaded(id, 'Delete').then(function () {
        return webui.api.del('/api/checkpoints/' + encodeURIComponent(id));
      }).then(function (reply) {
        checkpointStore.applyDetails(reply.checkpoint);
        return reply;
      }, function (error) {
        checkpointStore.notes[id] = '';
        checkpointStore.requestErrors[id] = error.message;
        checkpointStore.notify();
        checkpointStore.readAfterFailedDeletion();
        throw error;
      });
    },

    // The server may have deleted some of the files before it failed.
    readAfterFailedDeletion: function () {
      webui.refreshSystem().catch(function () {});
      this.fetch().catch(function () {});
    },

    // deleteFiles, announced; then the system line and the states are read again.
    remove: function (id) {
      var checkpointStore = this;
      return this.deleteFiles(id).then(function (reply) {
        webui.announce(reply.freed_bytes > 0
          ? 'Deleted ' + reply.checkpoint.name + '. ' + webui.formatBytes(reply.freed_bytes) + ' freed.'
          : 'Deleted ' + reply.checkpoint.name + '.');
        webui.refreshSystem().catch(function () {});
        return checkpointStore.fetch();
      });
    },

    setNote: function (id, text) {
      if ((this.notes[id] || '') !== text) {
        this.notes[id] = text;
        this.notify();
      }
    },

    // After this page added, renamed or removed a model: reads the catalogue of
    // reply.catalogue_version at once (not at the next GET /api/system), then the
    // states; a fetch on its way finishes first. The server has done the change, so
    // a failed read still resolves the reply (the next GET /api/system reads again).
    applyListChange: function (reply) {
      var checkpointStore = this;
      this.wantedCatalogueVersion = reply.catalogue_version;
      return Promise.resolve(this.fetchPromise).catch(function () {}).then(function () {
        return checkpointStore.fetch();
      }).then(function () {
        if (reply.checkpoint) {
          checkpointStore.applyDetails(reply.checkpoint);
        }
        return reply.job ? webui.jobs.refresh() : null;
      }).catch(function (error) {
        window.console.error('webui: the model list was not read again after the change', error);
      }).then(function () {
        checkpointStore.notify();
        return reply;
      });
    },

    // POST /api/added-models (body as the server takes it). Resolves the reply once
    // the store lists the new entry (or failed to read the list again).
    addModel: function (body) {
      var checkpointStore = this;
      return webui.api.post('/api/added-models', body, { timeoutMs: 0 }).then(function (reply) {
        return checkpointStore.applyListChange(reply);
      });
    },

    renameAdded: function (id, name) {
      var checkpointStore = this;
      return webui.api.post('/api/added-models/' + encodeURIComponent(id), { name: name }).then(function (reply) {
        return checkpointStore.applyListChange(reply);
      });
    },

    // Unlists a model the user added, deleting its files unless isKeepingFiles;
    // frees the memory first when it is loaded. Announces "<name> was removed."
    removeAdded: function (id, isKeepingFiles) {
      var checkpointStore = this;
      var name = this.find(id) ? this.find(id).name : id;
      var isTrained = Boolean(this.find(id) && this.find(id).trained_by_user);
      return this.unloadIfLoaded(id, isTrained ? 'Delete' : 'Remove from list').then(function () {
        return webui.api.del('/api/added-models/' + encodeURIComponent(id), isKeepingFiles ? { keep_files: true } : {});
      }).then(function (reply) {
        webui.announce(name + (isTrained ? ' was deleted.' : ' was removed.') +
          (reply.freed_bytes > 0 ? ' ' + diskBytesText(reply.freed_bytes) + ' freed.' : ''));
        webui.refreshSystem().catch(function () {});
        return checkpointStore.applyListChange(reply);
      }, function (error) {
        checkpointStore.setNote(id, '');
        checkpointStore.readAfterFailedDeletion();
        throw error;
      });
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

  // The models (memoryConfirmKey) the user chose "Try anyway" for, this page load.
  var memoryConfirmedKeys = newMap();

  // The words of the settings panel for the precisions above 4-bit.
  var PRECISION_LABELS = { int8: 'Balanced (8-bit)', fp32: 'Full (32-bit)' };

  // Bytes in GB as formatBytes shows them: one decimal below 10 GB, else whole.
  function shownGB(bytes) {
    var gb = bytes / webui.GB;
    return gb < 10 ? Math.round(gb * 10) / 10 : Math.round(gb);
  }

  // The precision a Chat model loads with; '' for the models of the other tasks.
  function precisionOf(entry) {
    return entry.task === 'chat' && webui.system ? webui.system.precision || '' : '';
  }

  // False while the server has not tried the graphics card yet ("not_checked").
  function runsOnCpu() {
    return Boolean(webui.system) && ['off', 'not_built', 'unusable'].indexOf(webui.system.graphics_card_state) >= 0;
  }

  // { bytes, isLowerBound } at the entry's precision, or null when nothing is known. The catalogue's
  // ram_bytes is for 4-bit, so it is the least that 8-bit and 32-bit need. At 32-bit the weights also
  // take the size of their files, and twice that on the CPU for the catalogue's models, whose files are 16-bit.
  function memoryNeed(entry) {
    var precision = precisionOf(entry);
    var bytes = entry.ram_bytes || 0;
    var isLowerBound = entry.ram_bytes_is_lower_bound;
    if (precision === 'int8') {
      isLowerBound = true;
    } else if (precision === 'fp32') {
      var hasFilesOf16Bit = !entry.added_by_user && !entry.model_folder && !entry.trained_by_user;
      bytes = Math.max(bytes, entry.ram_bytes_fp32 || entry.size_bytes * (runsOnCpu() && hasFilesOf16Bit ? 2 : 1));
      isLowerBound = !entry.ram_bytes_fp32;
    }
    return bytes > 0 ? { bytes: bytes, isLowerBound: isLowerBound } : null;
  }

  function isAboveServerMemory(bytes) {
    var system = webui.system;
    return Boolean(system && system.total_ram_bytes && shownGB(bytes) > shownGB(system.total_ram_bytes));
  }

  // True when the entry's memoryNeed is above the server's memory as both are shown.
  function needsMoreMemory(entry) {
    var need = entry ? memoryNeed(entry) : null;
    return Boolean(need && isAboveServerMemory(need.bytes));
  }

  // Changes when needsMoreMemory can answer otherwise for the same entry.
  function memoryConditions() {
    return webui.system ? webui.system.total_ram_bytes + ' ' + webui.system.precision + ' ' + runsOnCpu() : '';
  }

  // "Qwen-Image 2.1 needs about 17 GB of memory ..." when needsMoreMemory(entry); else ''.
  function memoryWarning(entry) {
    if (!needsMoreMemory(entry)) {
      return '';
    }
    var need = memoryNeed(entry);
    var precisionLabel = PRECISION_LABELS[precisionOf(entry)];
    var canFitAt4Bit = precisionLabel && !isAboveServerMemory(entry.ram_bytes || 0);
    return entry.name + ' needs ' + (need.isLowerBound ? 'at least ' : '') + 'about ' +
      webui.formatBytes(need.bytes) + ' of memory' +
      (precisionLabel ? ' at ' + precisionLabel : ' while it works' + (need.isLowerBound ? '' : ' (an estimate)')) +
      '. The server has ' + webui.formatBytes(webui.system.total_ram_bytes) +
      '. The program may become very slow or stop.' +
      (canFitAt4Bit
        ? ' Choose Smallest (4-bit) under Speed and memory in the Chat settings, or a smaller model.'
        : ' Choose a smaller model, or use a computer with more memory.');
  }

  // "This needs about 6.2 GB more disk space ..." when the server would refuse the
  // download: its free space is below the exact bytes still to fetch; else ''.
  function diskWarning(entry) {
    var freeBytes = store.reply ? store.reply.free_bytes : null;
    if (!entry || (entry.state !== 'missing' && entry.state !== 'partial') || entry.bundled || entry.trained_by_user ||
        entry.model_folder || typeof freeBytes !== 'number' || freeBytes >= entry.size_bytes - entry.bytes_on_disk) {
      return '';
    }
    return 'This needs about ' + webui.formatBytes(entry.size_bytes - entry.bytes_on_disk) +
      ' more disk space; the server has ' + diskBytesText(freeBytes) +
      ' free. The download cannot start until there is enough room.';
  }

  // At 32-bit the need depends on where the model runs, so a "Try anyway" counts only there.
  function memoryConfirmKey(entry) {
    var precision = precisionOf(entry);
    return entry.id + ' ' + precision + (precision === 'fp32' && runsOnCpu() ? ' cpu' : '');
  }

  // Resolves true at once when the entry fits or the user already chose "Try
  // anyway" for it under these conditions; else asks through the confirm dialog.
  function confirmMemory(entry) {
    var text = memoryWarning(entry);
    var confirmKey = memoryConfirmKey(entry);
    if (!text || memoryConfirmedKeys[confirmKey]) {
      return Promise.resolve(true);
    }
    return webui.confirm({
      title: entry.name + ' may not fit in the server\'s memory',
      text: text,
      acceptLabel: 'Try anyway',
      cancelLabel: 'Cancel'
    }).then(function (isAccepted) {
      if (isAccepted) {
        memoryConfirmedKeys[confirmKey] = true;
      }
      return isAccepted;
    });
  }

  // Shows a warning sentence in its element; '' hides it.
  function showWarning(element, text) {
    if (element) {
      webui.setTextIfChanged(element, text);
      element.hidden = text === '';
    }
  }

  // The disk space warning of a checkpoint panel or a size item (root), with "Free up space…"
  // while another model can be deleted. A focus on that button moves on when it goes.
  function showDiskWarning(root, entry) {
    var text = diskWarning(entry);
    var button = root.querySelector('[data-action="free-space"]');
    var hadFocus = document.activeElement === button;
    webui.setTextIfChanged(webui.field(root, 'disk-warning-text'), text);
    webui.field(root, 'disk-warning').hidden = text === '';
    button.hidden = text === '' || !webui.freeSpace || !webui.freeSpace.hasModels(entry.id);
    button.setAttribute('aria-label', 'Free up space… for ' + entry.name);
    if (hadFocus && button.hidden) {
      focusDownload(root);
    }
  }

  // Focuses the Download button shown in root (may be null), else the heading of the screen or the pane.
  function focusDownload(root) {
    var candidates = root ? Array.from(root.querySelectorAll('[data-action="download"]')) : [];
    candidates.push(document.querySelector('[data-screen]:not([hidden]) h1'), byId('checkpoint-pane-heading'));
    var target = candidates.filter(function (element) {
      return element && element.offsetParent !== null;
    })[0];
    if (target) {
      target.focus();
    }
  }

  // "Waiting for <title> to finish before freeing memory." for a queued unload.
  function waitingText(jobsStore, job) {
    var runningJob = jobsStore.jobs.filter(function (other) {
      return other.state === 'running' && other.lane === job.lane;
    })[0];
    return runningJob ? 'Waiting for ' + runningJob.title + ' to finish before freeing memory.' : '';
  }

  // Resolves when the job has finished (any final state), rejects when the program restarted or after
  // UNLOAD_WAIT_MS; onChange(job, jobsStore) meanwhile.
  function waitForJob(jobId, buttonLabel, onChange) {
    return new Promise(function (resolve, reject) {
      var startMs = Date.now();
      var isEnded = false;
      var unsubscribe = null;
      function end() {
        isEnded = true;
        document.removeEventListener('webui:server-restart', onRestart);
        if (unsubscribe) {
          unsubscribe();
        }
      }
      function onRestart() {
        end();
        reject(new webui.ApiError(0, webui.RESTART_TEXT + ' Press ' + buttonLabel + ' again.'));
      }
      document.addEventListener('webui:server-restart', onRestart);
      webui.jobs.follow(jobId);
      unsubscribe = webui.jobs.subscribe(function (jobsStore) {
        var job = jobsStore.find(jobId);
        if (job && !webui.isActiveJob(job)) {
          end();
          resolve(job);
        } else if (Date.now() - startMs > UNLOAD_WAIT_MS) {
          end();
          reject(new webui.ApiError(0, 'Freeing the memory took too long. Wait until the running task ends, then press ' +
            buttonLabel + ' again.'));
        } else if (job && onChange) {
          onChange(job, jobsStore);
        }
      });
      // subscribe calls the listener at once: the job may have ended already.
      if (isEnded) {
        unsubscribe();
      }
      webui.jobs.refresh().catch(function () {});
    });
  }

  webui.checkpoints = store;
  store.confirmMemory = confirmMemory;
  store.memoryWarning = memoryWarning;
  store.memoryNeed = memoryNeed;
  store.memoryConditions = memoryConditions;
  store.diskWarning = diskWarning;
  store.needsMoreMemory = needsMoreMemory;

  // ---------------------------------------------------------------- shared rendering

  // "Continue download (1.2 of 4.3 GB already here)"; below half a megabyte on
  // disk (only small files) that count would read "0 MB", so the size alone.
  function downloadLabel(entry) {
    if (entry.disk_state !== 'partial') {
      return 'Download ' + entry.name + ' (' + webui.formatBytes(entry.size_bytes) + ')';
    }
    if (entry.bytes_on_disk < HALF_MB) {
      return 'Continue download (' + webui.formatBytes(entry.size_bytes) + ')';
    }
    return 'Continue download (' + webui.formatBytesOf(entry.bytes_on_disk, entry.size_bytes) + ' already here)';
  }

  // Fills the progress parts (progress, percent, bytes, eta, file) inside root;
  // the server's "File 3 of 7: name" shows as "Part 3 of 7", the name as its title.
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

  // The button stays disabled from the press (before any question) until the
  // action has ended, so a second Enter never sends it twice.
  function runAction(button, action) {
    if (button.disabled) {
      return;
    }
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

  // The active classify job of a trained model (its result names the model from the submit on), or null.
  function classifyJobOf(entry) {
    return webui.jobs.active().filter(function (job) {
      return job.kind === 'classify' && job.result && job.result.checkpoint && job.result.checkpoint.id === entry.id;
    })[0] || null;
  }

  // Why removing a model the user added or trained waits; the server refuses it while the model
  // downloads or loads, and a waiting classification would fail without its model.
  function removeBlockedReason(entry) {
    if (entry.state === 'downloading') {
      return 'This model is downloading. Press Cancel download first.';
    }
    if (entry.state === 'loading') {
      return 'This model is loading into memory. Wait until it has loaded, then ' +
        (entry.trained_by_user ? 'delete' : 'remove') + ' it.';
    }
    if (entry.trained_by_user && classifyJobOf(entry)) {
      return 'A picture is being classified with this model, or waits for it. Delete it when that has ended' +
        ' (see Activity).';
    }
    return '';
  }

  // Remove a model the user added ("Remove but keep the files" when files are on disk) or delete one
  // trained here (its files always go); resolves true, 'other' or false.
  function confirmRemoveAdded(entry) {
    var hasFiles = entry.bytes_on_disk > 0;
    var freedText = !hasFiles ? '' : entry.bytes_on_disk < HALF_MB ? 'This frees less than 1 MB of disk space. '
      : 'This frees up to ' + webui.formatBytes(entry.bytes_on_disk) + ' of disk space. ';
    var memoryText = entry.state === 'loaded' ? ' It is in memory now; the program frees that memory first.' : '';
    if (entry.model_folder) {
      return webui.confirm({
        title: entry.external ? 'Remove ' + entry.name + ' from the library?' : 'Delete the uploaded copy of ' + entry.name + '?',
        text: (entry.external ? 'The original files stay in the server folder.' :
          'WebUI deletes the uploaded files from the server. Your computer keeps the originals.') + memoryText,
        acceptLabel: entry.external ? 'Remove from library' : 'Delete uploaded copy',
        cancelLabel: 'Keep'
      });
    }
    if (entry.trained_by_user) {
      return webui.confirm({
        title: 'Delete ' + entry.name + '?',
        text: 'The trained model is deleted from the server. ' + freedText +
          'Datasets stay. To have the model again, you need a file you saved with “Save to a file”, or you train it again.' + memoryText,
        acceptLabel: 'Delete',
        cancelLabel: 'Keep'
      });
    }
    // "up to": files another listed model uses stay (as with Delete).
    return webui.confirm({
      title: 'Remove ' + entry.name + ' from the list?',
      text: freedText + 'You can add it again later.' + memoryText,
      acceptLabel: 'Remove',
      cancelLabel: 'Keep',
      otherLabel: hasFiles ? 'Remove but keep the files' : ''
    });
  }

  // The name box of a model the user added or trained (the Models screen's pane, a row of the
  // Trained models list). el: see webui.wireNameBox.
  function wireAddedRename(el) {
    return webui.wireNameBox(el, {
      problem: addedNameProblem,
      save: function (id, name) {
        return store.renameAdded(id, trimAddedName(name)).then(function (reply) {
          return 'Renamed to ' + reply.checkpoint.name + '.';
        });
      }
    });
  }

  // The parts the Models screen (checkpoints-screen.js) shares with the panels.
  webui.checkpointParts = {
    paneHash: paneHash,
    wireAddedRename: wireAddedRename,
    removeBlockedReason: removeBlockedReason,
    confirmRemoveAdded: confirmRemoveAdded,
    fillDownloadProgress: fillDownloadProgress,
    showWarning: showWarning,
    showDiskWarning: showDiskWarning,
    focusDownload: focusDownload,
    runAction: runAction,
    confirmDelete: confirmDelete,
    diskBytesText: diskBytesText,
    isRepoId: isRepoId,
    trimAddedName: trimAddedName,
    addedNameProblem: addedNameProblem,
    newMap: newMap,
    HALF_MB: HALF_MB,
    TASKS: TASKS,
    SCREEN_TITLE_OF_TASK: SCREEN_TITLE_OF_TASK,
    TASK_WORD: TASK_WORD
  };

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

  // One record per screen with a panel: a task's own screen, and Moving 3D Photo, which uses the models of Blur Background.
  function panelRecords() {
    return TASKS.map(function (task) {
      return { task: task, screen: SCREEN_OF_TASK[task], title: SCREEN_TITLE_OF_TASK[task], missingTitle: MISSING_TITLE[task],
        submitButton: SUBMIT[task].button, submitLabel: SUBMIT[task].label };
    }).concat({ task: 'blur', screen: 'moving-photo', title: 'Moving 3D Photo', missingTitle: 'Moving 3D Photo needs a model',
      submitButton: 'moving-photo-submit', submitLabel: 'Make moving photo' });
  }

  // The in-place panel of a task screen: the download of the offered model while
  // none is on disk, its progress, and the screen state missing / downloading / ready.
  // panelRecord: one of panelRecords().
  function attachPanel(panelRecord) {
    var task = panelRecord.task;
    var screen = byId('screen-' + panelRecord.screen);
    var slot = byId(panelRecord.screen + '-checkpoint-panel');
    var panel = null;
    var shownId = null;

    function createPanel() {
      panel = webui.cloneTemplate('tpl-checkpoint-panel');
      webui.field(panel, 'other-checkpoints').href = '#checkpoints/' + task;
      webui.field(panel, 'other-checkpoints').textContent = 'Choose another ' + TASK_WORD[task] + ' model';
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
      webui.setDisabledReason(byId(panelRecord.submitButton), 'checkpoint', reasonText || null);
    }

    // webui:checkpoint goes out only once the entry's details are here, so the
    // screen scripts never fill voices, sizes or defaults without them.
    function render() {
      var availability = store.availability(task);
      var entry = availability.entry;
      var hasDetails = !entry || store.hasDetails(entry);
      var screenState = screen.getAttribute('data-screen-state');
      // The Video mode shows and its model may not be this screen's (store.pin): this screen keeps
      // its state and its failure message until it shows again.
      var isStateKept = Boolean(store.pins[task]) && screen.hidden;
      if (!hasDetails) {
        store.fetchDetails(entry.id).catch(function () {});
      }
      // Before generating: the screen's line; before downloading: the panel's.
      showWarning(byId(panelRecord.screen + '-memory-warning'),
        availability.state === 'ready' ? memoryWarning(entry) : '');
      if (availability.state === 'ready') {
        // Without the details the screen keeps what it shows and its button waits.
        setSubmitBlocked(hasDetails ? '' : !store.hasDetailFailure(entry) ||
          'The details of this model could not be read. Trying again.');
        if (!hasDetails) {
          return;
        }
        if (!isStateKept && (screenState === 'missing' || screenState === 'downloading' || screenState === 'unusable')) {
          webui.setScreenState(screen, 'ready');
        }
        screen.dispatchEvent(new CustomEvent('webui:checkpoint', { detail: availability }));
        return;
      }
      if (!entry) {
        return;
      }
      if (availability.state === 'unusable') {
        renderUnusable(entry, screenState, hasDetails, isStateKept);
        return;
      }
      if (!panel) {
        createPanel();
      }
      shownId = entry.id;
      panel.setAttribute('data-checkpoint-id', entry.id);
      webui.fillFields(panel, {
        'missing-title': panelRecord.missingTitle,
        description: entry.description + ' It downloads once and stays on the server.',
        name: entry.name,
        'download-label': downloadLabel(entry),
        error: store.errorText(entry)
      });
      showLicence(webui.field(panel, 'licence'), entry);
      // In the Video mode only another model that takes videos would help.
      var isForVideo = Boolean(store.pins[task]) && entry.takes_video;
      webui.field(panel, 'other-checkpoints').hidden = store.byTask(task).filter(function (other) {
        return !isForVideo || other.takes_video;
      }).length < 2;
      showWarning(webui.field(panel, 'memory-warning'), memoryWarning(entry));
      showDiskWarning(panel, entry);
      if (availability.state === 'downloading') {
        fillDownloadProgress(panel, entry);
        setSubmitBlocked(panelRecord.submitLabel + ' turns on when the download finishes.');
      } else {
        setSubmitBlocked(task === 'speech' ? 'Download the voice model first.' : 'Download the model first.');
      }
      if (!isStateKept && !webui.JOB_OWNED_SCREEN_STATES[screenState] && screenState !== availability.state) {
        webui.setScreenState(screen, availability.state);
      }
      if (hasDetails) {
        screen.dispatchEvent(new CustomEvent('webui:checkpoint', { detail: availability }));
      }
    }

    // A model that is part of the program cannot be downloaded: the error alert
    // shows the server's sentence and the submit button waits with it.
    function renderUnusable(entry, screenState, hasDetails, isStateKept) {
      var text = store.unusableText(entry);
      setSubmitBlocked(text);
      if (!isStateKept) {
        webui.setTextIfChanged(byId(panelRecord.screen + '-error-title'), panelRecord.title + ' cannot run.');
        webui.setTextIfChanged(byId(panelRecord.screen + '-error-text'), text);
        if (!webui.JOB_OWNED_SCREEN_STATES[screenState] && screenState !== 'unusable') {
          webui.setScreenState(screen, 'unusable');
        }
      }
      if (hasDetails) {
        screen.dispatchEvent(new CustomEvent('webui:checkpoint', { detail: { state: 'unusable', entry: entry } }));
      }
    }

    store.subscribe(render);
  }

  // ---------------------------------------------------------------- model choice

  // Options above this count are split into "Recently used" and "Downloaded".
  var CHOICE_GROUPING_COUNT = 8;

  // Translate chooses languages, so its models show as "English to German".
  function choiceName(entry) {
    return (entry.task === 'translate' && entry.variant) || entry.name;
  }

  // The task's models on disk in choice order: the one in memory, the recently
  // used ones, the others by name. [{entry, name, label, isRecent}]
  function choiceOptions(task) {
    var onDisk = store.onDisk(task);
    var recentIds = store.recent(task);
    function rank(entry) {
      if (entry.state === 'loaded') {
        return -1;
      }
      var recentPos = recentIds.indexOf(entry.id);
      return recentPos >= 0 ? recentPos : RECENT_COUNT;
    }
    return onDisk.slice().sort(function (entryA, entryB) {
      return rank(entryA) - rank(entryB) || entryA.name.localeCompare(entryB.name);
    }).map(function (entry) {
      return {
        entry: entry,
        name: choiceName(entry),
        label: choiceName(entry) + (entry.state === 'loaded' ? ' (in memory)' : ''),
        isRecent: rank(entry) < RECENT_COUNT
      };
    });
  }

  // Fills one choice box: hidden without a model on disk, "Model: <name>" with
  // one (data-state="one"), the select with more ("many"); optgroups above 8.
  function renderChoiceBox(box, select, options, selectedEntry) {
    box.hidden = options.length === 0;
    box.setAttribute('data-state', options.length === 1 ? 'one' : 'many');
    webui.fillFields(box, { name: options.length > 0 ? options[0].name : '' });
    var isGrouped = options.length > CHOICE_GROUPING_COUNT;
    var wantedKey = options.map(function (option) {
      return option.entry.id + '\t' + option.label + '\t' + (isGrouped && option.isRecent);
    }).join('\n');
    if (select.getAttribute('data-options-key') !== wantedKey) {
      select.setAttribute('data-options-key', wantedKey);
      select.textContent = '';
      var groups = { true: null, false: null };
      options.forEach(function (option) {
        var element = document.createElement('option');
        element.value = option.entry.id;
        element.textContent = option.label;
        if (!isGrouped) {
          select.appendChild(element);
          return;
        }
        if (!groups[option.isRecent]) {
          groups[option.isRecent] = document.createElement('optgroup');
          groups[option.isRecent].label = option.isRecent ? 'Recently used' : 'Downloaded';
          select.appendChild(groups[option.isRecent]);
        }
        groups[option.isRecent].appendChild(element);
      });
    }
    if (selectedEntry) {
      select.value = selectedEntry.id;
    }
  }

  // The model choice #<screen>-checkpoint-choice with its select and "More
  // models" link; Chat has a second one in its settings panel for narrow screens,
  // and the Coder, Sort Texts and Make a Table from Texts show the same choice.
  function attachChoice(task) {
    var boxIds = [SCREEN_OF_TASK[task] + '-checkpoint-choice'].concat(task === 'chat'
      ? ['chat-settings-checkpoint-choice', 'coder-checkpoint-choice', 'sort-texts-checkpoint-choice',
        'text-table-checkpoint-choice'] : []);
    var boxes = boxIds.map(byId);
    boxes.forEach(function (box) {
      var select = box.querySelector('select');
      select.addEventListener('change', function () {
        var pin = store.pins[task];
        if (pin && pin.onChoose) {
          pin.onChoose(select.value);
        } else {
          store.select(task, select.value);
        }
      });
      // The link in the settings panel also closes the panel.
      box.querySelector('.checkpoint-choice-more').addEventListener('click', function () {
        var panel = box.closest('.offcanvas');
        if (panel && window.bootstrap.Offcanvas.getInstance(panel)) {
          window.bootstrap.Offcanvas.getInstance(panel).hide();
        }
      });
    });
    store.subscribe(function () {
      var options = choiceOptions(task);
      var selectedEntry = store.selected(task);
      boxes.forEach(function (box) {
        renderChoiceBox(box, box.querySelector('select'), options, selectedEntry);
      });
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
      // A screen whose button changes its word sets data-label (Image: "Edit").
      var label = byId(SUBMIT[task].button).getAttribute('data-label') || SUBMIT[task].label;
      webui.setTextIfChanged(note, isShown ? (slot.name || slot.id) + ' is in memory now. ' + label +
        ' first replaces it with ' + entry.name + ', so the first result takes longer.' : '');
      note.hidden = !isShown;
    }

    store.subscribe(render);
    webui.onSystem(render);
    new MutationObserver(render).observe(screen, { attributes: true, attributeFilter: ['data-screen-state'] });
    new MutationObserver(render).observe(byId(SUBMIT[task].button), { attributes: true, attributeFilter: ['data-label'] });
  }

  // ---------------------------------------------------------------- start

  function slotKey(system) {
    var slot = system.loaded_checkpoint || {};
    return (slot.state || '') + ':' + (slot.id || '');
  }

  function start() {
    store.subscribe(renderHomeTiles);
    panelRecords().forEach(attachPanel);
    CHOICE_TASKS.forEach(attachChoice);
    CHOICE_TASKS.forEach(attachSwapNote);
    document.addEventListener('webui:server-restart', function () {
      store.downloadEntryIds = newMap();
    });
    webui.jobs.subscribe(function (jobsStore, changes) {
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
    var shownMemoryConditions = null;
    webui.onSystem(function (system) {
      if (memoryConditions() !== shownMemoryConditions) {
        shownMemoryConditions = memoryConditions();
        if (store.reply) {
          store.notify();
        }
      }
      store.wantedCatalogueVersion = system.catalogue_version;
      var key = slotKey(system);
      var isCatalogueChanged = store.catalogueVersion !== null && system.catalogue_version !== store.catalogueVersion;
      // The list is still unread after a failed first fetch: ask again.
      var isListMissing = !store.reply && !store.fetchPromise;
      if (isCatalogueChanged || (store.lastSlotKey !== null && (key !== store.lastSlotKey || isListMissing))) {
        store.fetch().catch(function () {});
      }
      store.lastSlotKey = key;
    });
    webui.connection.subscribe(function (isLost) {
      if (!isLost) {
        store.fetch().catch(function () {});
      }
    });
    store.fetch({ rescan: true }).catch(function () {});
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
