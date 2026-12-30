/*
 * taskscreen.js -- the shared part of the Speak, Music, Image and Synth Sound screens:
 * form memory and validation, submit, the screen state while the job loads
 * and generates, progress, Stop, errors, the result area and the recent list
 * of GET /api/outputs/<kind>. Each screen script calls
 * webui.createTaskScreen(config) once; see docs/CLIENT.md "Task screens".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var RECENT_PAGE = 20;
  var MAX_RECENT = 200; // GET /api/outputs/<kind> limit
  var MAX_UNSEARCHED = 8; // a list this short has no search box
  var PHONE_QUERY = '(max-width: 767.98px)';
  var REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';
  var STORAGE_PREFIX = 'webui.taskscreen.';
  var MAX_REMEMBERED_CHARS = 50000; // of one text of a form: Chat keeps its conversations in the same storage
  // The server stops ffmpeg after 300 s (csWebUIMp3TimeLimitMs); its answer comes before this.
  var MP3_TIMEOUT_MS = 330 * 1000;
  var LEAVING_PAGE_MS = 1000; // a page that reloads is gone after it
  var SAVE_INTERVAL_MS = 300; // between the files of one Save; browsers can drop faster downloads
  var SAVED_URL_LIFETIME_MS = 60000; // the browser may read the file after the click
  // A name without such a character looks blank; U+2800 is an empty braille cell.
  var VISIBLE_CHAR = /[^\s\p{Cf}\p{Default_Ignorable_Code_Point}\u2800]/u;

  // Of each task screen what home.js and results.js use of its results, see docs/CLIENT.md "Task screens".
  var resultLists = [];

  // The count in the bar of tpl-recent-selection: "Nothing selected" or "3 selected, 1 not shown".
  function selectionCountText(selectedCount, hiddenCount) {
    return selectedCount === 0 ? 'Nothing selected'
      : selectedCount + ' selected' + (hiddenCount > 0 ? ', ' + hiddenCount + ' not shown' : '');
  }

  // The question before several results are deleted; nouns names them ("images").
  function severalDeletionQuestion(selected, nouns, hiddenCount) {
    var keptCount = selected.filter(function (output) {
      return output.kept_by_user;
    }).length;
    return {
      title: 'Delete ' + selected.length + ' ' + nouns + '?',
      text: 'The files are deleted from the server.' +
        (hiddenCount > 0 ? ' ' + hiddenCount + (hiddenCount === 1 ? ' is' : ' are') + ' not shown now.' : '') +
        (keptCount === 1 ? ' 1 is marked Keep; deleting removes it anyway.'
          : keptCount > 1 ? ' ' + keptCount + ' are marked Keep; deleting removes them anyway.' : ''),
      acceptLabel: 'Delete',
      cancelLabel: 'Cancel'
    };
  }

  // "2 of 3 deleted. 1 was not deleted: <reason>"; participle: "deleted" or "kept".
  function partialFailureText(doneCount, total, participle, reason) {
    var failedCount = total - doneCount;
    return doneCount + ' of ' + total + ' ' + participle + '. ' + failedCount +
      (failedCount === 1 ? ' was' : ' were') + ' not ' + participle + ': ' + reason;
  }

  function savingText(fileCount) {
    return fileCount === 1 ? 'Saving 1 file.'
      : 'Saving ' + fileCount + ' files. The browser may ask to allow several downloads.';
  }

  function waitBetweenSaves() {
    return new Promise(function (resolve) {
      window.setTimeout(resolve, SAVE_INTERVAL_MS);
    });
  }

  // ------------------------------------------------------------ one output: Keep, Rename, Delete

  function outputPath(kind, outputId) {
    return '/api/outputs/' + kind + '/' + encodeURIComponent(outputId);
  }

  // The promise gives the output as the server now has it.
  function requestKeepOf(kind, outputId, isKept) {
    return webui.api.post(outputPath(kind, outputId) + '/keep', { keep: isKept }).then(function (reply) {
      return reply.output;
    });
  }

  // The promise gives {output, keep_limit_reached}; a name that looks blank brings the automatic one back.
  function requestNameOf(kind, outputId, name) {
    return webui.api.post(outputPath(kind, outputId) + '/name', { name: VISIBLE_CHAR.test(name) ? name : '' });
  }

  // What follows the sentence about a saved name or description when the server marked the output Keep with it.
  function newlyKeptText(before, output) {
    return !before || before.kept_by_user || !output.kept_by_user ? ''
      : recordingOf(output) ? ' All sections of this recording are now marked Keep.'
        : ' It is now marked Keep, so it is not deleted automatically.';
  }

  // Shown until Keep is pressed; subject: "The name", "The description".
  function keepLimitText(subject, maxKept) {
    return subject + ' was saved, but this result is not protected: too few of the ' + maxKept +
      ' places for kept results are free. Turn off Keep on others, then press Keep here.';
  }

  // An output the server no longer has counts as deleted.
  function requestDeletionOf(kind, output) {
    return webui.api.del(outputPath(kind, output.id)).catch(function (error) {
      if (error.status !== 404) {
        throw error;
      }
    });
  }

  function deletionQuestionOf(output, title, text) {
    return {
      title: title,
      text: (output.name_by_user ? 'You named it "' + shownName(output, '') + '". ' : '') + text +
        (output.kept_by_user ? ' It is marked Keep; deleting removes it anyway.' : ''),
      acceptLabel: 'Delete',
      cancelLabel: 'Cancel'
    };
  }

  function renamedText(output) {
    return output.name_by_user ? 'Renamed to ' + output.name_by_user + '.' : 'The automatic name is back.';
  }

  function renderKeepButton(button, output) {
    if (button && output) {
      button.setAttribute('aria-pressed', String(!!output.kept_by_user));
    }
  }

  // One line for a failed Keep or Delete request or the address's result; the screen itself stays in its state.
  function alertLine(id) {
    var line = document.createElement('div');
    line.id = id;
    line.className = 'form-error';
    line.setAttribute('role', 'alert');
    return line;
  }

  // Puts Rename before Keep in the panel #<prefix>-result and its form under the buttons. options: start(), which
  // calls open() for the shown output; save and onLateError of webui.wireNameBox.
  function createNameForm(prefix, keepButton, options) {
    var renameButton = webui.cloneTemplate('tpl-result-rename');
    var box = webui.cloneTemplate('tpl-result-rename-form');
    renameButton.id = prefix + '-rename';
    box.querySelectorAll('[data-part]').forEach(function (part) {
      part.id = prefix + '-rename-' + part.dataset.part;
    });
    keepButton.before(renameButton);
    keepButton.closest('.result-actions').after(box);
    var input = byId(prefix + '-rename-input');
    box.querySelector('label').htmlFor = input.id;
    input.setAttribute('aria-describedby', prefix + '-rename-hint ' + prefix + '-rename-error');
    byId(prefix + '-rename-save').setAttribute('aria-describedby', prefix + '-rename-reason');
    var nameBox = webui.wireNameBox({
      box: box,
      form: byId(prefix + '-rename-form'),
      input: input,
      error: byId(prefix + '-rename-error'),
      save: byId(prefix + '-rename-save'),
      cancel: byId(prefix + '-rename-cancel'),
      renameButton: renameButton
    }, { save: options.save, onLateError: options.onLateError });
    renameButton.addEventListener('click', options.start);

    return {
      button: renameButton,
      // The box is empty without a user's name; the automatic one shows as its placeholder.
      open: function (output, automaticName, hintStart) {
        if (nameBox.renamingId() === output.id) {
          input.focus();
          return;
        }
        input.placeholder = excerpt(automaticName, 60);
        webui.setTextIfChanged(byId(prefix + '-rename-hint'), (hintStart || '') + 'Empty restores the automatic name.');
        nameBox.start({ id: output.id, name: output.name_by_user || '' });
      },
      // Another result is shown. The focus goes to no button: the next key of a user who still types would press it.
      end: function () {
        if (nameBox.renamingId() !== null) {
          var hadFocus = byId(prefix + '-rename-form').contains(document.activeElement);
          nameBox.stop(false);
          if (hadFocus) {
            byId(prefix + '-result').tabIndex = -1;
            byId(prefix + '-result').focus({ preventScroll: true });
            webui.announce('The renaming ended because another result is shown.');
          }
        }
      }
    };
  }

  // config: see docs/CLIENT.md "Task screens"; every key not marked optional is required.
  function createTaskScreen(config) {
    var prefix = config.screen;
    var screen = byId('screen-' + prefix);
    var form = byId(prefix + '-form');
    var submitButton = byId(prefix + '-submit');
    var stopButton = byId(prefix + '-stop');
    var recentSection = byId(config.recentId || prefix + '-recent');
    var recentList = byId(config.recentListId || prefix + '-clip-list');
    var recentNote = byId(prefix + '-recent-note');
    var moreButton = byId(prefix + '-recent-more');
    var searchGroup = webui.cloneTemplate('tpl-recent-search');
    var searchInput = searchGroup.querySelector('input');
    var searchedWords = [];       // the words of the search box; empty without a search
    var keptOnlyButton = searchGroup.querySelector('[data-action="kept-only"]');
    var isKeptOnly = false;       // the list shows only the outputs marked Keep
    var selectButton = searchGroup.querySelector('[data-action="start-selection"]');
    var selectionBar = webui.cloneTemplate('tpl-recent-selection');
    var selectAllButton = selectionBar.querySelector('[data-action="select-all"]');
    var saveSelectedButton = selectionBar.querySelector('[data-action="save-selected"]');
    var deleteSelectedButton = selectionBar.querySelector('[data-action="delete-selected"]');
    var isSelecting = false;      // the rows have checkboxes, see wireSelection
    var selectedIds = {};         // the ticked outputs, also those a search hides
    var selectionRun = null;      // {verb, pos, total} while the ticked outputs are being saved or deleted
    var isAskingToDelete = false; // the question of deleteSelected is open
    var player = config.playerId ? byId(config.playerId) : null;
    var seedLine = config.seedLineId ? byId(config.seedLineId) : null;
    var storageKey = STORAGE_PREFIX + prefix + '.form.v1';
    var tracked = null;           // {id, watcher, hasFocus}: the job this screen shows
    var stopErrorLine = alertLine(prefix + '-stop-error');
    var stopErrorJobId = null;    // the job whose failed Stop stopErrorLine tells about
    var batchKey = STORAGE_PREFIX + prefix + '.batch.v1';
    // The jobs of one submit that starts several. jobs: the accepted ones in order, jobs[pos] the one shown;
    // outputIds: of the outputs made, in order; error: the first one; sentCount: bodies accepted or refused.
    // A named run also has names (of all entries), entryPositions (of jobs) and failures ({name, text, code}).
    var batch = null;
    // Several jobs of one submit give one notification; not with onBatchEnd (Speak), whose clips would
    // start to play in order in a hidden page.
    var hasRunNotice = Boolean(config.batchBodies) && !config.onBatchEnd;
    var entriesByJob = {};        // job id -> the entry of a named run it was started from, until it ends
    var runJobIds = {};           // the jobs of such runs, also ended ones: the jobs list may lag
    var outputs = [];             // newest first, as GET /api/outputs/<kind> sends them
    var recentRequest = null;     // pending list request and the first row requested by Show more
    var isListRead = false;       // the list was read, or a request of it failed; a batch ends only then
    var outputTotal = 0;          // how many the server keeps
    var maxKept = 0;
    var keptByUserTotal = 0;      // how many outputs the user marked Keep, and the most there can be
    var maxKeptByUser = 0;
    var currentId = null;         // the output in the result area
    var currentUrl = null;        // its url and its name_by_user as shown
    var currentUserName;
    var comparison = config.compareClips ? webui.cloneTemplate('tpl-clip-comparison') : null;
    var pair = null;              // {A, B}: the earlier clip and the result to compare it with
    var pendingTime = 0;          // seconds to seek once the new WAV has metadata
    var hasRestored = false;
    var finishedIds = {};         // jobs this screen saw end (the jobs list may lag)
    var isSending = false;        // a send() is on its way, until the server answered
    var mp3Button = config.hasMp3 ? byId(prefix + '-save-mp3') : null;
    var mp3MakingIds = {};        // outputs whose MP3 the server is making
    var keepButton = null;        // Keep of the result panel, see wireKeep
    var resultKeepError = alertLine(prefix + '-keep-error');
    var recentKeepError = alertLine(prefix + '-recent-keep-error');
    var keepSendingIds = {};      // outputs whose Keep request is on its way
    var nameForm = null;          // the form of Rename in the result panel, see createNameForm
    var linkedId = null;          // the output the page's address names on this screen, see openAddress
    var isLinkedMissing = false;  // the server no longer has it
    var linkNotice = alertLine(prefix + '-link-notice');
    var reuseUndoLine = config.hideReuseNote ? webui.cloneTemplate('tpl-reuse-undo') : null;
    var formBeforeReuse = null;   // see currentForm; set while reuseUndoLine shows

    // A word of config that may depend on the job or output (Image: an edit or a new image).
    function word(name, subject) {
      return typeof config[name] === 'function' ? config[name](subject || null) : config[name];
    }

    // ------------------------------------------------------------ form

    // A longer text is left out, so that a reload shows an empty field and not an earlier text.
    function rememberForm() {
      try {
        window.localStorage.setItem(storageKey, JSON.stringify(config.readForm(), function (name, value) {
          return typeof value === 'string' && value.length > MAX_REMEMBERED_CHARS ? undefined : value;
        }));
      } catch (storageError) {
        // Private windows may refuse; the values then last until reload.
      }
    }

    // True when restoreForm found saved values (a returning user).
    var isFormRestored = false;

    function restoreForm() {
      var saved = null;
      try {
        saved = JSON.parse(window.localStorage.getItem(storageKey) || 'null');
      } catch (storageError) {
        saved = null;
      }
      if (saved && typeof saved === 'object') {
        isFormRestored = true;
        config.writeForm(saved);
      }
    }

    // A screen of no model (config.task null: Synth Sound) is always ready.
    function isModelReady() {
      return !config.task || webui.checkpoints.availability(config.task).state === 'ready';
    }

    // Until a checkpoint is on disk the checkpoint panel's sentence is the one shown.
    function validate() {
      var reasonText = config.validate(config.readForm()) || null;
      var isReady = isModelReady();
      webui.setDisabledReason(submitButton, 'form', isReady || !reasonText ? reasonText : true);
    }

    function onFormChange() {
      forgetReuse();
      rememberForm();
      validate();
    }

    // ------------------------------------------------------------ state

    function screenState() {
      return screen.getAttribute('data-screen-state');
    }

    function isPhone() {
      return window.matchMedia && window.matchMedia(PHONE_QUERY).matches;
    }

    function scrollBehavior() {
      return window.matchMedia && window.matchMedia(REDUCED_MOTION_QUERY).matches ? 'auto' : 'smooth';
    }

    function showError(title, text, code) {
      webui.setTextIfChanged(byId(prefix + '-error-title'), title);
      webui.setErrorText(byId(prefix + '-error-text'), text, code);
      webui.setScreenState(screen, 'failed');
    }

    // Back from loading/generating: the checkpoint panel's state when the
    // checkpoint went away meanwhile, else ready.
    function settleState(state) {
      webui.setScreenState(screen, isModelReady() ? state : webui.checkpoints.availability(config.task).state);
    }

    // When the Stop button had focus it is hidden now: focus what replaced it.
    // A job that ends while the user is in the recent list or its search box leaves the focus there.
    function moveFocusAfterJob(hadFocus, target) {
      if (hadFocus && target && !recentSection.contains(document.activeElement)) {
        target.focus({ preventScroll: !isPhone() });
      }
    }

    // The form's own control for the focus: its text box, or config.formFocus().
    function formFocusTarget() {
      return config.formFocus ? config.formFocus() : form.querySelector('textarea');
    }

    function focusAfterStop() {
      return submitButton.disabled ? formFocusTarget() : submitButton;
    }

    function focusAfterDone() {
      return byId(config.focusAfterDoneId || prefix + '-player') || submitButton;
    }

    // ------------------------------------------------------------ progress

    // The step text is the live region; elapsed time and ETA are not read out.
    function renderDefaultProgress(job) {
      var text = (config.progressText && config.progressText(job)) || webui.jobProgressText(job);
      if (job.cancel_requested || isBatchStopping()) {
        text = config.stoppingText || 'Stopping…';
      }
      webui.setTextIfChanged(byId(prefix + '-progress-text'),
        batchPrefix() + (text || (job.state === 'running' ? 'Starting' : '')));
      var elapsed = job.state === 'running' ? webui.jobElapsedText(job) : '';
      webui.setTextIfChanged(byId(prefix + '-progress-eta'),
        [elapsed, job.cancel_requested ? '' : webui.jobEtaText(job)].filter(Boolean).join(' · '));
      webui.setProgress(byId(prefix + '-progress-bar'),
        job.state === 'running' && job.fraction > 0 ? job.fraction : null);
    }

    function renderJob(job) {
      var stage = job.result && job.result.stage === 'loading' ? 'loading' : 'generating';
      var checkpoint = (job.result && job.result.checkpoint) || {};
      if (screenState() !== stage) {
        webui.setScreenState(screen, stage);
      }
      // A job stopped from Activity leaves Stop usable for the rest of its batch.
      var isStopping = batch ? batch.isStopping : job.cancel_requested;
      if (job.id === stopErrorJobId && job.cancel_requested) {
        clearStopError();
      }
      webui.setDisabledReason(stopButton, 'stopping', isStopping ? true : null);
      webui.setTextIfChanged(byId(prefix + '-loading-name'), checkpoint.name || '');
      webui.setTextIfChanged(byId(prefix + '-loading-elapsed'),
        stage === 'loading' && job.state === 'running' ? webui.jobElapsedText(job) : '');
      webui.renderPhaseLog(byId(prefix + '-phase-log'), byId(prefix + '-phase-details'), job,
        (typeof config.phaseRules === 'function' ? config.phaseRules(job) : config.phaseRules) || []);
      (config.renderProgress || renderDefaultProgress)(job);
    }

    function finishJob(job) {
      var hadFocus = tracked.hasFocus || document.activeElement === stopButton;
      finishedIds[job.id] = true;
      if (job.id === stopErrorJobId) {
        clearStopError();
      }
      stopTracking();
      webui.setDisabledReason(stopButton, 'stopping', null);
      webui.jobs.refresh().catch(function () {});
      if (job.state === 'cancelled') {
        returnEntry(job.id);
      }
      delete entriesByJob[job.id];
      if (batch) {
        finishBatchJob(job, hadFocus);
        return;
      }
      if (job.state === 'done') {
        var output = job.result && job.result.output;
        settleState('ready');
        if (output) {
          addOutput(output);
          renderRecentKeepingFocus();
          if (pair) {
            pair.B = output.id;
          }
          if (config.onDone) {
            config.onDone(job);
          }
          showOtherResult(output, true);
        }
        webui.announce(word('doneAnnouncement', job) || 'Done.');
        moveFocusAfterJob(hadFocus, focusAfterDone());
        refreshRecent();
      } else if (job.state === 'failed') {
        showError(word('failureTitle', job), job.error || 'It ended without a reason. Press ' +
          word('submitLabel', job) + ' again.');
        webui.announce(word('failureTitle', job) + ' ' + (job.error || ''));
        moveFocusAfterJob(hadFocus, focusAfterStop());
      } else {
        settleState('ready');
        webui.announce('Stopped.');
        moveFocusAfterJob(hadFocus, focusAfterStop());
      }
      validate();
      restoreRunningJob();
    }

    function stopTracking() {
      if (tracked) {
        tracked.watcher.stop();
      }
      tracked = null;
      if (!batch) {
        clearStopError();
      }
      renderLinkNotice();
    }

    // After config.isOwnJob changed its answer: a followed job it no longer accepts goes back to Activity
    // (which announces its end), and a running one it accepts is followed.
    function followOwnJob() {
      if (tracked && config.isOwnJob && !config.isOwnJob(tracked.job)) {
        var jobId = tracked.id;
        stopTracking();
        webui.jobs.unfollow(jobId);
        webui.setDisabledReason(stopButton, 'stopping', null);
        settleState('ready');
      }
      restoreRunningJob();
      validate();
    }

    // Lost contact keeps the job tracked; the connection banner tells the user.
    function track(job, hasFocus) {
      stopTracking();
      // The later jobs of a batch leave a clip the user plays meanwhile alone.
      if (comparison && (!batch || batch.pos === 0)) {
        player.pause();
      }
      var jobTracked = { id: job.id, job: job, watcher: null, hasFocus: hasFocus };
      tracked = jobTracked;
      webui.jobs.follow(job.id);
      renderLinkNotice();
      byId(prefix + '-phase-log').textContent = '';
      // The next job of a batch shows with its first poll: the jobs list may still have the one before it running.
      if (!batch || !webui.JOB_OWNED_SCREEN_STATES[screenState()]) {
        renderJob(job);
      }
      jobTracked.watcher = webui.watchJob(job.id, {
        onUpdate: function (polledJob) {
          jobTracked.job = polledJob;
          jobTracked.hasFocus = jobTracked.hasFocus || document.activeElement === stopButton;
          renderJob(polledJob);
        },
        onFinish: function (polledJob) {
          jobTracked.hasFocus = jobTracked.hasFocus || document.activeElement === stopButton;
          finishJob(polledJob);
        },
        onError: function (error) {
          if (batch) {
            finishJob({ id: jobTracked.id, state: 'failed', error: error.message });
            return;
          }
          stopTracking();
          webui.setDisabledReason(stopButton, 'stopping', null);
          showError(word('failureTitle', jobTracked.job), error.message);
        }
      }, { isPolledWhileHidden: batch !== null && hasRunNotice });
    }

    // The restarted program lost its jobs: forget them; say so when one was shown.
    function onServerRestart() {
      var trackedJob = tracked && tracked.job;
      var wasTracked = tracked !== null;
      stopTracking();
      finishedIds = {};
      runJobIds = {};
      Object.keys(entriesByJob).forEach(returnEntry);
      entriesByJob = {};
      webui.setDisabledReason(stopButton, 'stopping', null);
      if (batch) {
        noteBatchError('The program was restarted, which ended this task. Press ' +
          word('submitLabel', trackedJob) + ' again.');
        endBatch();
        return;
      }
      if (wasTracked) {
        showError(word('failureTitle', trackedJob), 'The program was restarted, which ended it. Press ' +
          word('submitLabel', trackedJob) + ' again.');
      } else if (webui.JOB_OWNED_SCREEN_STATES[screenState()]) {
        settleState('ready');
      }
      validate();
    }

    // A running job of this kind (another tab, or this page before a reload); with config.isOwnJob(job)
    // only one it accepts (Classify: a job of the view's model).
    function restoreRunningJob() {
      if (tracked || batch || restoreBatch()) {
        return;
      }
      var running = webui.jobs.active().filter(function (job) {
        return job.kind === config.kind && !finishedIds[job.id] && (!config.isOwnJob || config.isOwnJob(job));
      })[0];
      if (running) {
        track(running, false);
      }
    }

    // ------------------------------------------------------------ several jobs from one submit

    // The batch of a submit whose first job was accepted; sessionStorage keeps it over a reload.
    function startBatch(bodies, firstJob) {
      batch = { startedMs: webui.system && webui.system.started_ms, jobs: [firstJob], pos: 0,
        wantedCount: bodies.length, outputIds: [], error: null, names: isNamedRun(bodies) ? entryNames(bodies) : null,
        partName: currentPartName(),
        entryPositions: [0], sentCount: 1, failures: [],
        isPosting: true, isStopping: false, hasFocus: false };
      runJobIds[firstJob.id] = true;
    }

    // config.batchPartName, or what it returns for the run that starts.
    function currentPartName() {
      return typeof config.batchPartName === 'function' ? config.batchPartName() : config.batchPartName;
    }

    // config.batchBodies returned entries {name, makeBody(), onEnd(error), onStopped()}: bodies made at their turn.
    // Optional: followers() gives more entries once the entry's own job was accepted; onUnsent(): it got no job.
    function isNamedRun(bodies) {
      return bodies.length > 0 && typeof bodies[0].makeBody === 'function';
    }

    function entryNames(entries) {
      return entries.map(function (entry) {
        return entry.name;
      });
    }

    // The entry's followers go right behind it, so the positions of the entries sent so far stay.
    function noteEntryAccepted(entries, entryPos, jobId) {
      var entry = entries[entryPos];
      entriesByJob[jobId] = entry;
      entry.onEnd(null);
      var followers = entry.followers ? entry.followers() : [];
      followers.forEach(function (follower) {
        follower.isFollower = true;
      });
      entries.splice.apply(entries, [entryPos + 1, 0].concat(followers));
    }

    // The sending ended. Followers that were never sent, though the entry before them was: as if their jobs had
    // been stopped.
    function endUnsentEntries(entries, sentCount) {
      entries.slice(sentCount).forEach(function (entry) {
        if (entry.isFollower) {
          entry.onStopped();
        }
        if (entry.onUnsent) {
          entry.onUnsent();
        }
      });
    }

    // The job was stopped, or lost with the program: its entry can be started again.
    function returnEntry(jobId) {
      if (entriesByJob[jobId]) {
        entriesByJob[jobId].onStopped();
      }
    }

    // A batch of one job needs no record, except a named run: restoreRunningJob finds that job.
    function saveBatch() {
      try {
        if (batch && (batch.names || batch.jobs.length > 1)) {
          window.sessionStorage.setItem(batchKey, JSON.stringify(batch));
        } else {
          window.sessionStorage.removeItem(batchKey);
        }
      } catch (storageError) {
        // Without the record, a reload follows the jobs one by one.
      }
    }

    // A named run, whose followed job another start must not replace.
    function isBatchRunning() {
      return batch !== null && Boolean(batch.names);
    }

    function isBatchPosting() {
      return isBatchRunning() && batch.isPosting;
    }

    function isBatchStopping() {
      return batch !== null && batch.isStopping;
    }

    // "Image 2 of 4 · "; empty without a batch and while it stops. A named run counts its refused entries too.
    function batchPrefix() {
      if (!batch || batch.isStopping) {
        return '';
      }
      var total = batch.isPosting || batch.names ? batch.wantedCount : batch.jobs.length;
      var entryPos = !batch.names ? batch.pos
        : batch.pos < batch.jobs.length ? batch.entryPositions[batch.pos] : batch.sentCount;
      return total > 1 ? batch.partName + ' ' + (entryPos + 1) + ' of ' + total + ' · ' : '';
    }

    function noteBatchError(text, code) {
      batch.error = batch.error || { text: text, code: code };
    }

    function noteBatchFailure(entryPos, text, code) {
      batch.failures.push({ name: batch.names[entryPos], text: text, code: code });
    }

    // What the error area says at the end, null without an error: what ended the run, else the first
    // failure with its name; then the names of the other failures.
    function batchEndError(ended) {
      var failures = ended.failures || [];
      var first = ended.error || failures[0];
      if (!first) {
        return null;
      }
      var others = (ended.error ? failures : failures.slice(1)).map(function (failure) {
        return '"' + failure.name + '"';
      });
      return { text: (ended.error ? '' : '"' + first.name + '": ') + first.text +
        (others.length ? ' Also not made: ' + others.join(', ') + '.' : ''), code: first.code };
    }

    // No job of the named run is left to show, and the next entry is on its way.
    function showBatchSending() {
      webui.setScreenState(screen, 'generating');
      webui.setTextIfChanged(byId(prefix + '-progress-text'),
        batchPrefix() + (config.batchSendingText || 'Sending the ' + batch.partName.toLowerCase()));
      webui.setTextIfChanged(byId(prefix + '-progress-eta'), '');
      webui.setProgress(byId(prefix + '-progress-bar'), null);
    }

    // Makes and posts one body of ownBatch; null when the run stopped meanwhile. An upload no job took is deleted.
    async function postEntry(ownBatch, entry, firstBody) {
      if (!ownBatch.names) {
        return postBody(entry);
      }
      var body = await entry.makeBody();
      var isTaken = false;
      try {
        if (batch !== ownBatch || !ownBatch.isPosting) {
          return null;
        }
        if (firstBody.model) {
          body.model = firstBody.model;
        }
        var reply = await postBody(body);
        isTaken = true;
        return reply;
      } finally {
        if (!isTaken && body.upload) {
          webui.api.del('/api/uploads/' + encodeURIComponent(body.upload)).catch(function () {});
        }
      }
    }

    // Sends the bodies after the first one by one. A refusal ends the sending and keeps the accepted jobs;
    // in a named run one that concerns only its entry is noted, and the sending goes on.
    async function postBatch(bodies, firstBody) {
      var ownBatch = batch;
      var isContactLost = false;
      function isPosting() {
        return batch === ownBatch && ownBatch.isPosting;
      }
      function showEnd() {
        if (batch === ownBatch && !tracked) {
          showNextBatchJob();
        }
      }
      saveBatch();
      try {
        for (var bodyPos = 1; bodyPos < bodies.length && isPosting(); bodyPos += 1) {
          var reply = null;
          try {
            reply = await postEntry(ownBatch, bodies[bodyPos], firstBody);
          } catch (error) {
            if (!isPosting() || !ownBatch.names || config.isRefusalForAll(error)) {
              throw error;
            }
            noteBatchFailure(bodyPos, error.message, error.code);
            ownBatch.sentCount += 1;
            bodies[bodyPos].onEnd(error);
            saveBatch();
            if (!tracked) {
              showNextBatchJob();
            }
            continue;
          }
          if (!reply && !isPosting()) {
            return;
          }
          if (!reply || !reply.job) {
            throw new Error('The program did not start the next one.');
          }
          webui.jobs.follow(reply.job.id);
          runJobIds[reply.job.id] = true;
          if (!isPosting()) {
            // Accepted after Stop.
            finishedIds[reply.job.id] = true;
            webui.jobs.cancel(reply.job.id).catch(function (error) {
              webui.announce(webui.jobStopErrorText(reply.job, error.message));
            });
            return;
          }
          ownBatch.jobs.push(reply.job);
          ownBatch.entryPositions.push(bodyPos);
          ownBatch.sentCount += 1;
          if (ownBatch.names) {
            noteEntryAccepted(bodies, bodyPos, reply.job.id);
            ownBatch.names = entryNames(bodies);
            ownBatch.wantedCount = bodies.length;
          }
          saveBatch();
          if (!tracked) {
            showNextBatchJob();
          }
        }
      } catch (error) {
        if (isPosting()) {
          isContactLost = error.isConnectionError;
          noteBatchError(error.message, error.code);
        }
      } finally {
        endUnsentEntries(bodies, ownBatch.sentCount);
      }
      if (isPosting()) {
        ownBatch.isPosting = false;
        // A reload during a POST also fails as lost contact; the reloaded page must not show that, and
        // the end, which drops the record, waits until a page that is going away is gone.
        if (isContactLost) {
          window.setTimeout(showEnd, LEAVING_PAGE_MS);
        } else {
          saveBatch();
          showEnd();
        }
      }
    }

    // When every accepted job ended while more are being sent, postBatch calls this again; when it ended
    // before the list was read, in which endBatch looks up the outputs, noteListRead does.
    function showNextBatchJob() {
      var next = batch.jobs[batch.pos];
      if (next) {
        track(webui.jobs.find(next.id) || next, batch.hasFocus);
      } else if (batch.isPosting && batch.names) {
        showBatchSending();
      } else if (!batch.isPosting && isListRead) {
        endBatch();
      }
    }

    function noteListRead() {
      var wasListRead = isListRead;
      isListRead = true;
      if (!wasListRead && batch && !tracked) {
        showNextBatchJob();
      }
    }

    function finishBatchJob(job, hadFocus) {
      var output = job.state === 'done' && job.result && job.result.output;
      var entryPos = batch.names ? batch.entryPositions[batch.pos] : 0;
      batch.pos += 1;
      batch.hasFocus = hadFocus;
      if (output) {
        batch.outputIds.push(output.id);
        addOutput(output);
        renderRecentKeepingFocus();
      } else if (job.state !== 'cancelled') {
        var problem = job.error || 'It ended without a reason.';
        if (batch.names) {
          noteBatchFailure(entryPos, problem);
        } else {
          noteBatchError(problem);
        }
      }
      saveBatch();
      showNextBatchJob();
    }

    // "4 clips are ready.", "2 of 4 clips were made." or "None of the 4 clips was made."
    function batchText(madeCount, wantedCount) {
      if (madeCount === wantedCount) {
        return madeCount + ' ' + config.keptNoun + ' are ready.';
      }
      return madeCount === 0 ? 'None of the ' + wantedCount + ' ' + config.keptNoun + ' was made.'
        : madeCount + ' of ' + wantedCount + ' ' + config.keptNoun + ' ' + (madeCount === 1 ? 'was' : 'were') + ' made.';
    }

    // The one notification of a run, unless the user pressed Stop.
    function notifyBatchEnd(ended, text, error) {
      if (hasRunNotice && !ended.isStopping) {
        webui.jobNotices.notify(screen.closest('[data-screen]').getAttribute('data-screen-title') + ' · ' +
          ended.wantedCount + ' ' + config.keptNoun, [text, error && error.text].filter(Boolean).join(' '),
        webui.outputHash(config.kind), '');
      }
    }

    // Shows the last output still listed (the user may delete one during the run), or the first with
    // config.showsFirstOfBatch. Several that play in order (config.onBatchEnd) wait on a hidden screen;
    // the last clip of a run followed in a hidden page (hasRunNotice) does not start to play there.
    function endBatch() {
      var ended = batch;
      var madeCount = ended.outputIds.length;
      var isComplete = madeCount === ended.wantedCount;
      var error = batchEndError(ended);
      var isStopped = ended.isStopping || (!isComplete && !error);
      var text = batchText(madeCount, ended.wantedCount);
      // The outputIds of an older page's record repeat the last one, see restoreBatch.
      var listedIds = ended.outputIds.filter(function (id, idPos) {
        return findOutput(id) && ended.outputIds.indexOf(id) === idPos;
      });
      var output = findOutput(listedIds[config.showsFirstOfBatch ? 0 : listedIds.length - 1]);
      var isWaiting = (!!config.onBatchEnd && listedIds.length > 1 && screen.hidden) ||
        (hasRunNotice && document.hidden);
      batch = null;
      saveBatch();
      clearStopError();
      if (error) {
        showError(text, error.text, error.code);
        webui.announce(text + ' ' + error.text);
      } else {
        settleState('ready');
        webui.announce([isComplete ? '' : 'Stopped.', madeCount > 0 ? text : ''].filter(Boolean).join(' '));
      }
      notifyBatchEnd(ended, text, error);
      if (config.onBatchEnd) {
        config.onBatchEnd(listedIds);
      }
      if (output) {
        if (pair) {
          pair.B = output.id;
        }
        showOtherResult(output, !isStopped && !isWaiting);
      }
      renderLinkNotice();
      moveFocusAfterJob(ended.hasFocus, isComplete ? focusAfterDone() : focusAfterStop());
      refreshRecent();
      validate();
      restoreRunningJob();
    }

    // Waiting jobs first, the newest first, so none starts when the running one ends.
    async function stopBatch() {
      var ownBatch = batch;
      ownBatch.isStopping = true;
      ownBatch.isPosting = false;
      saveBatch();
      if (!tracked) {
        // Every accepted job has ended; only the answer of a POST was awaited.
        endBatch();
        return;
      }
      var waiting = ownBatch.jobs.slice(ownBatch.pos).reverse();
      var jobPos = 0;
      try {
        for (; jobPos < waiting.length; jobPos += 1) {
          await webui.jobs.cancel(waiting[jobPos].id);
        }
      } catch (error) {
        if (batch === ownBatch) {
          ownBatch.isStopping = false;
          saveBatch();
          showStopError(waiting[jobPos].id, error);
        }
      }
    }

    // The files of a named run that were still to be sent are gone with the page.
    function noteUnsentEntries(unsentNames) {
      var unsentCount = unsentNames.length;
      var noun = batch.partName.toLowerCase();
      if (unsentCount > 0) {
        noteBatchError(config.unsentText ? config.unsentText(unsentCount, unsentNames, batch.partName)
          : 'The page was reloaded before the other ' + (unsentCount === 1
          ? noun + ' was sent. Choose it again.' : unsentCount + ' ' + noun + 's were sent. Choose them again.'));
      }
    }

    // After a reload; true while there is a stored batch. Another run of the program does not know its jobs.
    function restoreBatch() {
      var stored = null;
      try {
        stored = config.batchBodies ? JSON.parse(window.sessionStorage.getItem(batchKey) || 'null') : null;
      } catch (storageError) {
        stored = null;
      }
      if (!stored || !webui.system) {
        return stored !== null;
      }
      if (stored.startedMs !== webui.system.started_ms) {
        saveBatch();
        return false;
      }
      batch = stored;
      batch.partName = batch.partName || currentPartName(); // a page of an older version stored none
      // A page of an older version stored only how many outputs were made and the last one.
      batch.outputIds = batch.outputIds || Array(batch.madeCount).fill(batch.lastOutputId);
      if (batch.isPosting) {
        batch.isPosting = false;
        if (batch.names) {
          noteUnsentEntries(batch.names.slice(batch.sentCount));
        } else {
          batch.wantedCount = batch.jobs.length;
        }
      }
      batch.jobs.forEach(function (job) {
        webui.jobs.follow(job.id);
        runJobIds[job.id] = true;
      });
      showNextBatchJob();
      if (isBatchStopping()) {
        stopBatch();
      }
      return true;
    }

    // ------------------------------------------------------------ submit / stop

    function postBody(body) {
      return webui.api.post(typeof config.endpoint === 'function' ? config.endpoint(body) : config.endpoint, body,
        { timeoutMs: config.sendTimeoutMs });
    }

    function submit(event) {
      event.preventDefault();
      if (submitButton.disabled || tracked || batch || isSending) {
        return;
      }
      var values = config.readForm();
      var hadFocus = document.activeElement === submitButton || form.contains(document.activeElement);
      forgetReuse();
      send(function () {
        return config.requestBody(values);
      }, hadFocus);
    }

    // makeBody() returns the body or a promise of it (Image Enlarge uploads first);
    // a refusal on the way shows in the error area. A running job gives way to the new one.
    // isWithoutModel: a job that needs no model (Change blur) names none.
    function send(makeBody, hadFocus, isWithoutModel) {
      var entry = config.task && !isWithoutModel ? webui.checkpoints.selected(config.task) : null;
      var sentBody = null;
      var bodies = [];
      isSending = true;
      webui.setDisabledReason(submitButton, 'sending', true);
      return (entry ? webui.checkpoints.confirmMemory(entry) : Promise.resolve(true)).then(function (isAccepted) {
        if (!isAccepted) {
          return null;
        }
        return Promise.resolve().then(makeBody).then(function (body) {
          if (entry) {
            body.model = entry.id;
          }
          sentBody = body;
          bodies = config.batchBodies ? config.batchBodies(body) : [body];
          return postBody(isNamedRun(bodies) ? body : bodies[0]);
        }).then(onSubmitted, onSubmitFailed);
      }).finally(function () {
        isSending = false;
        webui.setDisabledReason(submitButton, 'sending', null);
        if (config.onSendingEnd) {
          config.onSendingEnd();
        }
      });

      function onSubmitted(reply) {
        if (!reply || !reply.job) {
          showError(word('failureTitle'), 'The program did not start it. Press ' +
            word('submitLabel') + ' again.');
          return;
        }
        // The user went on from the linked result.
        leaveLink();
        if (isNamedRun(bodies)) {
          noteEntryAccepted(bodies, 0, reply.job.id);
        }
        if (bodies.length > 1) {
          startBatch(bodies, reply.job);
        }
        track(reply.job, false);
        if (config.onStarted) {
          config.onStarted(sentBody, reply.job);
        }
        if (entry) {
          webui.checkpoints.noteUsed(config.task, entry.id);
        }
        if (hadFocus) {
          stopButton.focus({ preventScroll: true });
          tracked.hasFocus = true;
        }
        if (isPhone()) {
          byId(prefix + '-progress').scrollIntoView({ block: 'nearest', behavior: scrollBehavior() });
        }
        webui.jobs.refresh().catch(function () {});
        if (batch) {
          postBatch(bodies, sentBody);
        }
      }

      function onSubmitFailed(error) {
        var message = (config.onRefused && sentBody && config.onRefused(sentBody, error)) || error.message;
        var name = '';
        if (isNamedRun(bodies) && !config.isRefusalForAll(error)) {
          name = '"' + bodies[0].name + '": ';
          bodies[0].onEnd(error);
        }
        if (isNamedRun(bodies)) {
          endUnsentEntries(bodies, 0);
        }
        showError(word('failureTitle'), name + message, error.code);
        if (isPhone()) {
          byId(prefix + '-error').scrollIntoView({ block: 'nearest' });
        }
      }
    }

    // The shown job goes on: the reason stands under Stop, which works again. In a batch,
    // jobId may be a waiting job.
    function showStopError(jobId, error) {
      stopErrorJobId = jobId;
      webui.setTextIfChanged(stopErrorLine, webui.jobStopErrorText(null, error.message));
      if (tracked) {
        renderJob(tracked.job);
        if (tracked.hasFocus && document.activeElement === document.body) {
          stopButton.focus({ preventScroll: true });
        }
      }
    }

    function clearStopError() {
      stopErrorJobId = null;
      webui.setTextIfChanged(stopErrorLine, '');
    }

    function stop() {
      if (!tracked && !batch) {
        return;
      }
      (tracked || batch).hasFocus = (tracked || batch).hasFocus || document.activeElement === stopButton;
      clearStopError();
      webui.setDisabledReason(stopButton, 'stopping', true);
      webui.setTextIfChanged(byId(prefix + '-progress-text'), config.stoppingText || 'Stopping…');
      if (batch) {
        stopBatch();
      } else {
        var stopped = tracked;
        webui.jobs.cancel(stopped.id).catch(function (error) {
          if (tracked === stopped) {
            showStopError(stopped.id, error);
          }
        });
      }
    }

    // ------------------------------------------------------------ outputs

    function findOutput(outputId) {
      return outputs.filter(function (output) {
        return output.id === outputId;
      })[0] || null;
    }

    // The result of a job never carries the Keep mark; an item the list already has does.
    function addOutput(output) {
      outputs = [findOutput(output.id) || output].concat(outputs.filter(function (other) {
        return other.id !== output.id;
      }));
      outputTotal = Math.max(outputTotal, outputs.length);
    }

    function setDownloadLink(link, output) {
      if (link && output) {
        link.href = output.url;
        link.setAttribute('download', config.fileName(output));
      }
    }

    function showResult(output, isNew, seekTime) {
      if (mp3Button && (output ? output.id : null) !== currentId) {
        // A Save as MP3 failure belongs to the clip that was shown.
        webui.setAlertText(byId(prefix + '-mp3-error'), '');
      }
      if ((output ? output.id : null) !== currentId) {
        webui.setAlertText(resultKeepError, '');
        endRenaming();
      }
      currentId = output ? output.id : null;
      currentUrl = output ? output.url : null;
      currentUserName = output ? output.name_by_user : undefined;
      renderKeepButton(keepButton, findOutput(currentId));
      byId(prefix + '-result-empty').hidden = !!output;
      byId(config.resultBodyId || prefix + '-result-clip').hidden = !output;
      if (comparison) {
        renderComparison();
        if (!output && player.hasAttribute('src')) {
          clearPlayer();
        }
      }
      if (output) {
        setDownloadLink(byId(prefix + '-download'), output);
        renderMp3Button(mp3Button, output, false);
        config.renderResult(output, isNew);
        renderNameLine(output);
        renderSeedLine(output);
        if (player && player.getAttribute('src') !== output.url) {
          if (comparison) {
            pendingTime = seekTime || 0;
            player.preload = pendingTime ? 'metadata' : 'none';
          }
          player.src = output.url;
        }
        if (player && isNew && !config.isNewResultSilent && (!comparison || !screen.hidden)) {
          playQuietly(player);
        }
      }
    }

    // Draws the shown result again after a change elsewhere: a corrected transcript has new files, or it has another name.
    function showChangedResult() {
      var shown = findOutput(currentId);
      if (shown && (shown.url !== currentUrl || shown.name_by_user !== currentUserName)) {
        showResult(shown, false);
      }
    }

    // The user's name above the text or description, which it does not replace in the result panel.
    function renderNameLine(output) {
      if (config.nameLineId) {
        byId(config.nameLineId).hidden = !output.name_by_user;
        webui.setTextIfChanged(byId(config.nameLineId), shownName(output, ''));
      }
    }

    // ------------------------------------------------------------ the result the address names

    // #<screen>/<output id>, an Activity link. An address without an id leaves the shown result alone.
    function openAddress() {
      linkedId = webui.outputIdOfHash(config.kind) || null;
      isLinkedMissing = false;
      renderLinkNotice();
      if (linkedId) {
        if (findOutput(linkedId)) {
          showLinkedResult();
        }
        // In place of a pending Show more, whose end would move the focus; the reply tells whether the result is still there.
        recentRequest = null;
        refreshRecent();
      }
    }

    function showLinkedResult() {
      if (linkedId !== currentId) {
        showResult(findOutput(linkedId), false);
      }
      scrollToLinked();
    }

    // After webui-shell.js and the video mode have shown the screen.
    function scrollToLinked() {
      window.requestAnimationFrame(function () {
        if (linkedId && !screen.hidden) {
          (linkNotice.textContent ? linkNotice : byId(prefix + '-result'))
            .scrollIntoView({ block: isPhone() ? 'start' : 'nearest' });
        }
      });
    }

    function renderLinkNotice() {
      webui.setTextIfChanged(linkNotice, !linkedId ? ''
        : isLinkedMissing ? 'This result is no longer on the server.'
          : tracked || batch ? 'Wait until the running task ends, then open this result again.' : '');
    }

    // Back to the screen's own address, so that the same link opens its result again.
    function leaveLink() {
      if (linkedId && webui.outputIdOfHash(config.kind) === linkedId) {
        window.history.replaceState(window.history.state, '', webui.outputHash(config.kind));
      }
      linkedId = null;
      isLinkedMissing = false;
      renderLinkNotice();
    }

    // For a result the user chose or a job made, in place of the one the address names.
    function showOtherResult(output, isNew, seekTime) {
      if (!output || output.id !== linkedId) {
        leaveLink();
      }
      showResult(output, isNew, seekTime);
    }

    // Shown when the output recorded the seed it was made with.
    function renderSeedLine(output) {
      if (!seedLine) {
        return;
      }
      seedLine.hidden = !seedText(output);
      webui.setTextIfChanged(seedLine.querySelector('[data-field="seed"]'), seedText(output));
    }

    function clearPlayer() {
      pendingTime = 0;
      player.pause();
      player.removeAttribute('src');
      player.load();
    }

    // Keep the surviving side if a delete or the server's retention limit removed the other.
    function fallbackOutput() {
      return (pair && (findOutput(pair.A) || findOutput(pair.B))) || outputs[0] || null;
    }

    // Reuse the result player and currentId so every action follows the selected side.
    function selectSide(side) {
      var output = findOutput(pair[side]);
      if (output.id === currentId) {
        renderComparison();
        return;
      }
      var shouldPlay = !player.paused || player.ended;
      var position = player.ended ? 0 : pendingTime || player.currentTime;
      player.pause();
      showOtherResult(output, false, position);
      if (shouldPlay) {
        playQuietly(player);
      }
    }

    function renderComparison() {
      var hadFocus = comparison.contains(document.activeElement);
      if (pair && (!findOutput(pair.A) || !findOutput(pair.B) ||
          (pair.A !== currentId && pair.B !== currentId))) {
        pair = null;
      }
      comparison.hidden = outputs.length < 2;
      var toggle = comparison.querySelector('[data-action="toggle"]');
      webui.setTextIfChanged(toggle, pair ? 'Exit A/B' : 'Compare A/B');
      comparison.querySelectorAll('[data-side]').forEach(function (button) {
        button.hidden = !pair;
      });
      if (!pair && hadFocus && currentId) {
        (comparison.hidden ? player : toggle).focus({ preventScroll: true });
      }
      recentList.querySelectorAll('[data-action="compare"]').forEach(function (button) {
        var row = button.closest('[data-output-id]');
        var id = row.dataset.outputId;
        var side = pair && (id === pair.A ? 'A' : id === pair.B ? 'B' : '');
        var name = webui.field(row, 'excerpt').textContent;
        var label = side ? 'Select ' + side : pair ? 'Compare as A with B' : 'Compare A/B';
        button.hidden = comparison.hidden;
        button.title = label + ' · ' + name;
        button.setAttribute('aria-label', button.title);
        webui.setTextIfChanged(button, side || 'A/B');
        if (side) {
          var isSelected = id === currentId;
          var choice = comparison.querySelector('[data-side="' + side + '"]');
          var text = side + ' · ' + name + ' · ' + webui.field(row, 'duration').textContent;
          var seed = seedLine && (findOutput(id).info || {}).seed;
          webui.setTextIfChanged(choice, text);
          choice.title = text + (Number.isInteger(seed) ? ' · Seed ' + seed : '') +
            ' · ' + webui.field(row, 'detail').textContent;
          choice.setAttribute('aria-label', choice.title);
          choice.setAttribute('aria-pressed', String(isSelected));
          choice.classList.toggle('active', isSelected);
          button.setAttribute('aria-pressed', String(isSelected));
        } else {
          button.removeAttribute('aria-pressed');
        }
      });
    }

    function compareWith(id) {
      var reference = pair ? pair.B : currentId;
      if (!pair && id === reference) {
        var previous = outputs[outputs.indexOf(findOutput(reference)) + 1] || outputs[0];
        pair = { A: previous.id, B: reference };
      } else if (id !== reference) {
        pair = { A: id, B: reference };
      }
      var side = id === reference ? 'B' : 'A';
      selectSide(side);
      comparison.querySelector('[data-side="' + side + '"]').focus();
      byId(prefix + '-result').scrollIntoView({ block: 'nearest' });
    }

    function wireComparison() {
      byId(prefix + '-result-clip').prepend(comparison);
      comparison.querySelector('[data-action="toggle"]').addEventListener('click', function () {
        if (pair) {
          pair = null;
          renderComparison();
        } else {
          compareWith(currentId);
        }
      });
      comparison.querySelectorAll('[data-side]').forEach(function (button) {
        button.addEventListener('click', function () {
          selectSide(button.dataset.side);
        });
      });
      player.addEventListener('loadedmetadata', function () {
        // Hear short effects from the start, even when switching mid-clip.
        if (pendingTime > 0 && player.duration >= 1 && pendingTime < player.duration) {
          player.currentTime = pendingTime;
        }
        pendingTime = 0;
      });
      player.addEventListener('error', function () {
        if (player.error && player.hasAttribute('src')) {
          refreshRecent();
        }
      });
      document.addEventListener('webui:route', function (event) {
        if (screen.hidden) {
          player.pause();
        } else if (event.detail.isScreenChange) {
          refreshRecent();
        }
      });
    }

    // A deleted output's pictures must not stay in the result area while the
    // server answers 404 for them.
    function forgetShownImages(output) {
      byId(config.resultBodyId || prefix + '-result-clip').querySelectorAll('img').forEach(function (image) {
        var source = image.getAttribute('src');
        if (source && (source === output.url || source === output.input_url)) {
          image.removeAttribute('src');
        }
      });
    }

    // ------------------------------------------------------------ search in the recent list

    // The search box or Kept only hides rows.
    function isFiltering() {
      return searchedWords.length > 0 || isKeptOnly;
    }

    function hasUnlistedOutputs() {
      return outputs.length < Math.min(outputTotal, MAX_RECENT);
    }

    // The row's own words (not its buttons' labels) and those of outputSearchText.
    function searchTextOf(row, output) {
      return Array.from(row.querySelectorAll('[data-field]:not([data-action="again"] *)'), function (part) {
        return part.textContent;
      }).join('\n').toLowerCase() + '\n' + outputSearchText(output);
    }

    function searchStatusText(shownCount) {
      if (!isFiltering()) {
        return '';
      }
      if (hasUnlistedOutputs()) {
        return recentRequest ? 'Reading all results…'
          : 'Only the newest ' + outputs.length + ' results were searched.';
      }
      return shownCount > 0 ? shownCount + ' of ' + outputs.length : 'No matches';
    }

    // Hides the rows that do not match; the A/B comparison still reads its labels from them.
    function applySearch() {
      var shownCount = 0;
      outputs.forEach(function (output, listPos) {
        var row = recentList.children[listPos];
        row.hidden = (isKeptOnly && !output.kept_by_user) ||
          (searchedWords.length > 0 && !webui.matchesWords(searchTextOf(row, output), searchedWords));
        shownCount += row.hidden ? 0 : 1;
        if (!row.hidden && config.renderSearchedRow) {
          config.renderSearchedRow(row, output, searchedWords);
        }
      });
      searchInput.hidden = outputTotal <= MAX_UNSEARCHED && !searchInput.value &&
        document.activeElement !== searchInput;
      var hintText = config.fullTexts && searchedWords.length > 0 ? config.fullTexts.hintText(outputs) : '';
      webui.setTextIfChanged(webui.field(searchGroup, 'hint'), hintText);
      webui.field(searchGroup, 'hint').hidden = !hintText;
      keptOnlyButton.hidden = keptByUserTotal === 0 && !isKeptOnly && document.activeElement !== keptOnlyButton;
      keptOnlyButton.setAttribute('aria-pressed', String(isKeptOnly));
      selectButton.hidden = isSelecting || (outputs.length < 2 && document.activeElement !== selectButton);
      searchGroup.hidden = searchInput.hidden && keptOnlyButton.hidden && selectButton.hidden;
      searchGroup.querySelector('[data-action="clear-search"]').hidden = !searchInput.value;
      webui.setTextIfChanged(webui.field(searchGroup, 'status'), searchStatusText(shownCount));
      if (moreButton) {
        moreButton.hidden = isFiltering() || outputs.length >= outputTotal;
      }
      renderSelection();
    }

    // The ids of the listed results a search leaves visible, and of the result shown large, in list order.
    function shownIds() {
      return Array.from(recentList.children).filter(function (row) {
        return !row.hidden || row.dataset.outputId === currentId;
      }).map(function (row) {
        return row.dataset.outputId;
      });
    }

    // The whole texts of the listed outputs, for the words of the search.
    function loadFullTexts() {
      if (config.fullTexts && searchedWords.length > 0) {
        config.fullTexts.load(outputs);
      }
    }

    // The first word, or Kept only, loads every output, in place of a pending Show more.
    function setFilter(words, isOnlyKept) {
      var wasFiltering = isFiltering();
      searchedWords = words;
      isKeptOnly = isOnlyKept;
      if (!wasFiltering && isFiltering() && (recentRequest || hasUnlistedOutputs())) {
        refreshRecent();
      }
      loadFullTexts();
      applySearch();
    }

    function onSearchInput() {
      setFilter(webui.searchWords(searchInput.value), isKeptOnly);
    }

    function clearSearch() {
      searchInput.value = '';
      searchInput.focus();
      onSearchInput();
    }

    function wireSearch() {
      var heading = recentSection.querySelector('.recent-heading');
      var label = 'Search ' + heading.textContent.charAt(0).toLowerCase() + heading.textContent.slice(1);
      var hint = webui.field(searchGroup, 'hint');
      var head = document.createElement('div');
      head.className = 'recent-head';
      heading.replaceWith(head);
      head.append(heading, searchGroup);
      searchInput.id = prefix + '-recent-search';
      searchInput.placeholder = label;
      searchInput.setAttribute('aria-label', label);
      searchInput.setAttribute('aria-controls', recentList.id);
      if (config.fullTexts) {
        hint.id = prefix + '-recent-search-hint';
        searchInput.setAttribute('aria-describedby', hint.id);
        document.addEventListener('webui:transcript-texts', applySearch);
      }
      searchInput.addEventListener('input', onSearchInput);
      searchInput.addEventListener('keydown', function (event) {
        if (event.key === 'Escape' && searchInput.value && !event.isComposing) {
          event.preventDefault();
          event.stopPropagation();
          clearSearch();
        }
      });
      searchGroup.querySelector('[data-action="clear-search"]').addEventListener('click', clearSearch);
      keptOnlyButton.setAttribute('aria-controls', recentList.id);
      keptOnlyButton.addEventListener('click', function () {
        setFilter(searchedWords, !isKeptOnly);
      });
    }

    // ------------------------------------------------------------ several results of the recent list

    function selectedOutputs() {
      return outputs.filter(function (output) {
        return selectedIds[output.id];
      });
    }

    function hiddenCountOf(selected) {
      return selected.filter(function (output) {
        return recentList.children[outputs.indexOf(output)].hidden;
      }).length;
    }

    // The Save link of the output's row; null when the row offers none or is gone.
    function saveLinkOf(output) {
      return recentList.querySelector('[data-output-id="' + output.id + '"] [data-action="download"]:not([hidden])');
    }

    // "Deleting 2 of 3…", or the count of the ticks.
    function selectionText() {
      if (selectionRun) {
        return selectionRun.verb + ' ' + selectionRun.pos + ' of ' + selectionRun.total + '…';
      }
      var selected = selectedOutputs();
      return selectionCountText(selected.length, hiddenCountOf(selected));
    }

    // The bar above the list and the checkbox of every row.
    function renderSelection() {
      selectionBar.hidden = !isSelecting;
      webui.setTextIfChanged(webui.field(selectionBar, 'status'), isSelecting ? selectionText() : '');
      selectionBar.querySelectorAll('button').forEach(function (button) {
        button.disabled = selectionRun !== null;
      });
      deleteSelectedButton.disabled = selectionRun !== null || selectedOutputs().length === 0;
      saveSelectedButton.disabled = selectionRun !== null || !selectedOutputs().some(saveLinkOf);
      saveSelectedButton.hidden = !outputs.some(saveLinkOf);
      outputs.forEach(function (output, listPos) {
        var row = recentList.children[listPos];
        var label = row.querySelector('.row-select');
        if (!isSelecting) {
          if (label) {
            label.remove();
          }
          return;
        }
        if (!label) {
          label = webui.cloneTemplate('tpl-row-select');
          label.firstElementChild.setAttribute('aria-label', 'Select ' + resultName(output));
          row.prepend(label);
        }
        label.firstElementChild.checked = selectedIds[output.id] === true;
        label.firstElementChild.disabled = selectionRun !== null;
      });
    }

    function onSelectionChange() {
      webui.setAlertText(webui.field(selectionBar, 'error'), '');
      renderSelection();
    }

    function setSelecting(isOn) {
      isSelecting = isOn;
      selectedIds = {};
      webui.setAlertText(webui.field(selectionBar, 'error'), '');
      applySearch();
    }

    // listPos: where the focus goes in the list when Select is hidden, see focusNearRow.
    function focusAfterSelection(listPos) {
      if (selectButton.hidden) {
        focusNearRow(listPos, 'delete');
      } else {
        selectButton.focus();
      }
    }

    function selectionQuestion(selected) {
      return selected.length === 1 ? deletionQuestion(selected[0])
        : severalDeletionQuestion(selected, config.keptNoun, hiddenCountOf(selected));
    }

    // A user who went on to a row, the search box or another screen during a run stays there.
    function isFocusFree() {
      var focused = document.activeElement;
      return !focused || focused === document.body || selectionBar.contains(focused);
    }

    // Presses the Save link of each ticked row. The page cannot know whether the browser took a file.
    async function saveSelected() {
      if (selectionRun || isAskingToDelete) {
        return;
      }
      var selected = selectedOutputs();
      var savable = selected.filter(saveLinkOf);
      var unsavableCount = selected.length - savable.length;
      webui.announce(savingText(savable.length) +
        (unsavableCount > 0 ? ' ' + unsavableCount + ' of the selected results cannot be saved.' : ''));
      for (var pos = 0; pos < savable.length; pos += 1) {
        var link = saveLinkOf(savable[pos]);
        // A row deleted meanwhile has no file.
        if (link) {
          selectionRun = { verb: 'Saving', pos: pos + 1, total: savable.length };
          renderSelection();
          link.click();
          await waitBetweenSaves();
        }
      }
      selectionRun = null;
      var hasFreeFocus = isFocusFree();
      renderSelection();
      if (hasFreeFocus) {
        (saveSelectedButton.disabled ? selectAllButton : saveSelectedButton).focus({ preventScroll: true });
      }
    }

    // One request at a time; a lost connection ends the run. The list changes once, at the end.
    async function deleteSelected() {
      // Enter pressed twice on Delete reaches this again before the dialog has the focus.
      if (selectionRun || isAskingToDelete) {
        return;
      }
      var selected = selectedOutputs();
      isAskingToDelete = true;
      var isAccepted = await webui.confirm(selectionQuestion(selected));
      isAskingToDelete = false;
      if (!isAccepted) {
        deleteSelectedButton.focus();
        return;
      }
      var deleted = [];
      var firstError = null;
      webui.setAlertText(webui.field(selectionBar, 'error'), '');
      clearKeepErrors();
      for (var pos = 0; pos < selected.length; pos += 1) {
        selectionRun = { verb: 'Deleting', pos: pos + 1, total: selected.length };
        renderSelection();
        try {
          await requestDeletion(selected[pos]);
          deleted.push(selected[pos]);
        } catch (error) {
          firstError = firstError || error;
          if (error.isConnectionError) {
            break;
          }
        }
      }
      selectionRun = null;
      finishSelectionRun(selected.length, deleted, firstError);
    }

    function finishSelectionRun(total, deleted, firstError) {
      var hasFreeFocus = isFocusFree();
      var listPos = deleted.length > 0 ? outputs.indexOf(findOutput(deleted[0].id)) : -1;
      forgetOutputs(deleted);
      if (firstError) {
        webui.setAlertText(webui.field(selectionBar, 'error'),
          partialFailureText(deleted.length, total, 'deleted', firstError.message), firstError.code);
      } else {
        setSelecting(false);
        webui.announce(total + ' deleted.');
      }
      if (hasFreeFocus && firstError) {
        (deleteSelectedButton.disabled ? selectAllButton : deleteSelectedButton).focus();
      } else if (hasFreeFocus) {
        focusAfterSelection(listPos);
      }
      refreshRecent();
    }

    // Select stands beside the search box; the ticks are not stored.
    function wireSelection() {
      recentSection.querySelector('.recent-head').after(selectionBar);
      selectButton.addEventListener('click', function () {
        setSelecting(true);
        selectAllButton.focus();
      });
      selectAllButton.addEventListener('click', function () {
        outputs.forEach(function (output, listPos) {
          if (!recentList.children[listPos].hidden) {
            selectedIds[output.id] = true;
          }
        });
        onSelectionChange();
      });
      saveSelectedButton.addEventListener('click', saveSelected);
      deleteSelectedButton.addEventListener('click', deleteSelected);
      selectionBar.querySelector('[data-action="end-selection"]').addEventListener('click', function () {
        setSelecting(false);
        focusAfterSelection(0);
      });
      recentList.addEventListener('change', function (event) {
        if (event.target.matches('[data-action="select"]')) {
          var id = event.target.closest('[data-output-id]').dataset.outputId;
          if (event.target.checked) {
            selectedIds[id] = true;
          } else {
            delete selectedIds[id];
          }
          onSelectionChange();
        }
      });
    }

    // A reload replaces the rows: the same button of the same row keeps the focus, or that button
    // of a neighbour when Kept only hid the row or the reload no longer has it.
    function renderRecentKeepingFocus() {
      var focused = recentList.contains(document.activeElement) ? document.activeElement : null;
      var row = focused && focused.closest('[data-output-id]');
      var listPos = Array.from(recentList.children).indexOf(row);
      renderRecent();
      var newRow = row && recentList.querySelector('[data-output-id="' + row.dataset.outputId + '"]');
      var target = newRow && newRow.querySelector('[data-action="' + focused.dataset.action + '"]');
      if (row && (!newRow || newRow.hidden)) {
        focusNearRow(newRow ? Array.from(recentList.children).indexOf(newRow) : listPos, focused.dataset.action);
      } else if (target) {
        target.focus({ preventScroll: true });
      }
    }

    function renderRecent() {
      recentSection.hidden = outputs.length === 0;
      if (outputs.length === 0) {
        searchInput.value = '';
        searchedWords = [];
        isKeptOnly = false;
        isSelecting = false;
      }
      Object.keys(selectedIds).forEach(function (id) {
        if (!findOutput(id)) {
          delete selectedIds[id];
        }
      });
      recentList.textContent = '';
      outputs.forEach(function (output) {
        var item = config.renderItem(output);
        item.setAttribute('data-output-id', output.id);
        setDownloadLink(item.querySelector('[data-action="download"]'), output);
        var openButton = item.querySelector('[data-action="open"]');
        var playButton = item.querySelector('[data-action="play"]');
        if (comparison) {
          item.querySelector('[data-action="compare"]').addEventListener('click', function () {
            compareWith(output.id);
          });
        }
        var reuseButton = item.querySelector('[data-action="reuse-settings"]');
        var deleteButton = item.querySelector('[data-action="delete"]');
        var rowMp3Button = config.hasMp3 ? item.querySelector('[data-action="save-mp3"]') : null;
        if (rowMp3Button) {
          rowMp3Button.hidden = false;
          // The reason sentence is the result panel's, also read for this button.
          rowMp3Button.setAttribute('aria-describedby', prefix + '-mp3-reason');
          renderMp3Button(rowMp3Button, output, true);
          rowMp3Button.addEventListener('click', function () {
            saveMp3(output, rowMp3Button, true);
          });
        }
        if (openButton) {
          // On a phone the result area is above the list, out of sight.
          openButton.addEventListener('click', function () {
            showOtherResult(output, false);
            byId(prefix + '-result').scrollIntoView({ block: 'nearest' });
          });
        }
        if (playButton && player) {
          playButton.addEventListener('click', function () {
            showOtherResult(output, false);
            playQuietly(player);
          });
        }
        if (reuseButton && (!reuseButton.hidden || (config.resultActionIds || {}).reuse)) {
          reuseButton.hidden = false;
          reuseButton.addEventListener('click', function () {
            reuseSettings(output);
          });
        }
        if (deleteButton) {
          var rowKeepButton = webui.cloneTemplate('tpl-row-keep');
          deleteButton.before(rowKeepButton);
          renderKeepButton(rowKeepButton, output);
          rowKeepButton.addEventListener('click', function () {
            setKept(output.id, recentKeepError);
          });
          deleteButton.addEventListener('click', function () {
            deleteOutput(output, deleteButton, recentKeepError);
          });
        }
        recentList.appendChild(item);
      });
      if (recentNote) {
        webui.setTextIfChanged(recentNote, maxKept > 0 ? keptNoteText() : '');
      }
      renderKeepButton(keepButton, findOutput(currentId));
      if (comparison && findOutput(currentId)) {
        renderComparison();
      }
      loadFullTexts();
      applySearch();
      document.dispatchEvent(new CustomEvent('webui:outputs', { detail: { kind: config.kind } }));
    }

    function keptNoteText() {
      var noun = config.keptNoun;
      return 'The server holds up to ' + maxKept + ' ' + noun + ' and deletes the oldest automatically. ' +
        noun.charAt(0).toUpperCase() + noun.slice(1) + ' marked Keep stay (' + keptByUserTotal + ' of at most ' +
        maxKeptByUser + ').' + (config.keptNote ? ' ' + config.keptNote : '');
    }

    function applyList(reply, isAppend) {
      maxKept = reply.max_kept;
      keptByUserTotal = reply.kept_by_user_total;
      maxKeptByUser = reply.kept_by_user_max;
      outputTotal = reply.total;
      outputs = isAppend ? outputs.concat(reply.outputs.filter(function (output) {
        return !findOutput(output.id);
      })) : reply.outputs;
      renderRecentKeepingFocus();
    }

    // When Show more overlaps a refresh, load both pages together. The old offset
    // can point at a different clip after another tab adds or deletes one. A search, Kept only, the result
    // of the address or a ticked row reads all.
    function refreshRecent(showMore) {
      var isAppend = showMore && !recentRequest && !pair && !linkedId;
      var firstNewPos = showMore ? outputs.length : !isFiltering() && recentRequest ? recentRequest.firstNewPos : null;
      var request = { firstNewPos: firstNewPos };
      recentRequest = request;
      var limit = isFiltering() ? MAX_RECENT
        : Math.min(MAX_RECENT, Math.max(outputs.length, (firstNewPos || 0) + RECENT_PAGE));
      var query = pair || linkedId || selectedOutputs().length > 0 ? MAX_RECENT : limit;
      if (isAppend) {
        query = RECENT_PAGE + '&offset=' + firstNewPos;
      }
      return webui.api.get('/api/outputs/' + config.kind + '?limit=' + query).then(function (reply) {
        if (request !== recentRequest) {
          return;
        }
        // A new clip in another tab can push a saved side past the last visible row, also a ticked one; a linked one may be far down.
        if (!isAppend && reply.outputs.length > limit) {
          reply.outputs.forEach(function (output, index) {
            if (output.id === currentId || output.id === linkedId || selectedIds[output.id] ||
                (pair && (output.id === pair.A || output.id === pair.B))) {
              limit = Math.max(limit, index + 1);
            }
          });
          reply.outputs = reply.outputs.slice(0, limit);
        }
        applyList(reply, isAppend);
        var wasLinkedMissing = isLinkedMissing;
        isLinkedMissing = linkedId !== null && !findOutput(linkedId);
        renderLinkNotice();
        if (linkedId && linkedId !== currentId && !isLinkedMissing) {
          showLinkedResult();
        } else if (!findOutput(currentId)) {
          showResult(fallbackOutput(), false);
        } else {
          showChangedResult();
        }
        if (isLinkedMissing && !wasLinkedMissing) {
          scrollToLinked();
        }
        // A user who went on to a row while Show more loaded stays there.
        if (firstNewPos !== null && !recentList.contains(document.activeElement)) {
          var firstNew = recentList.children[firstNewPos];
          var target = firstNew && (firstNew.querySelector('button, a') || firstNew);
          (target || submitButton).focus();
        }
      }, function () {
        // The connection banner tells the user; the list stays as it was. Also a request that another one
        // replaced counts here, or a list that never answers would hold up the end of a batch.
        noteListRead();
      }).finally(function () {
        if (request === recentRequest) {
          recentRequest = null;
          applySearch();
          noteListRead();
        }
      });
    }

    function reuseSettings(output) {
      // A second press on the same result keeps the form from before the first one.
      var before = formBeforeReuse && formBeforeReuse.outputId === output.id ? formBeforeReuse
        : reuseUndoLine && currentForm(output.id);
      applySettings(config.settingsFromOutput ? config.settingsFromOutput(output) : (output.settings || {}));
      if (before && isFormChangedSince(before)) {
        formBeforeReuse = before;
        reuseUndoLine.hidden = false;
        webui.announce(reuseUndoLine.querySelector('span').textContent);
      }
    }

    // What Undo puts back after the reuse of outputId; null while a part of it is still being read:
    // the model's details, or a picture on its way from the server.
    function currentForm(outputId) {
      var entry = webui.checkpoints.selected(config.task);
      var picture = config.pictureChoice ? config.pictureChoice.chosen() : null;
      if ((entry && !webui.checkpoints.hasDetails(entry)) || (picture && picture.isReading && !picture.file)) {
        return null;
      }
      return { outputId: outputId, values: config.readForm(), modelId: entry && entry.id, picture: picture };
    }

    function isFormChangedSince(before) {
      var entry = webui.checkpoints.selected(config.task);
      return JSON.stringify(config.readForm()) !== JSON.stringify(before.values) ||
        (entry && entry.id) !== before.modelId ||
        Boolean(config.pictureChoice) && config.pictureChoice.chosen() !== before.picture;
    }

    // The form was changed after the reuse, or sent: Undo would lose more than the reuse.
    function forgetReuse() {
      if (reuseUndoLine) {
        formBeforeReuse = null;
        reuseUndoLine.hidden = true;
      }
    }

    function undoReuse() {
      var before = formBeforeReuse;
      var checkpoints = webui.checkpoints;
      var entry = checkpoints.selected(config.task);
      config.hideReuseNote();
      // First, so that no value of the reuse still waits for a model's details.
      config.writeForm(before.values);
      if (config.pictureChoice) {
        config.pictureChoice.restore(before.picture);
      }
      if ((entry && entry.id) !== before.modelId && checkpoints.onDisk(config.task).some(function (other) {
        return other.id === before.modelId;
      })) {
        checkpoints.select(config.task, before.modelId);
        // The limits of the reused model may have cut the values above.
        config.writeForm(before.values);
      } else {
        checkpoints.notify(); // Speak shows the voice on webui:checkpoint
      }
      onFormChange();
      focusFirstField();
      webui.announce('The earlier form is back.');
    }

    function applySettings(values) {
      config.writeForm(values);
      onFormChange();
      focusFirstField();
    }

    function focusFirstField() {
      // The screen's own choice (config.reuseFocus), else the form's first field the user types in (not the
      // hidden file input of a picture choice).
      var firstField = (config.reuseFocus && config.reuseFocus()) ||
        form.querySelector('textarea, input:not([type="file"]):not([type="hidden"]):not([hidden]), select');
      if (firstField) {
        firstField.focus();
      }
    }

    // After the row at listPos (-1: it was not listed) is gone or hidden: the button action of the next
    // visible row, else of the previous one, else Kept only or the search box when one of them hides rows.
    function focusNearRow(listPos, action) {
      var rows = listPos >= 0 ? Array.from(recentList.children) : [];
      var isVisible = function (row) {
        return !row.hidden;
      };
      var item = rows.slice(listPos).filter(isVisible)[0] || rows.slice(0, listPos).filter(isVisible).pop();
      var target = item && (item.querySelector('[data-action="' + action + '"]') || item.querySelector('button, a'));
      (target || (isKeptOnly && keptOnlyButton) || (searchedWords.length > 0 && searchInput) ||
        formFocusTarget() || submitButton).focus();
    }

    // The name of a result in the lists.
    function resultName(output) {
      return config.resultName ? config.resultName(output) : shownName(output, clipName(output));
    }

    function deletionQuestion(output) {
      return deletionQuestionOf(output, word('deleteTitle', output), config.deleteText(output));
    }

    // A list request sent before may still list the output.
    function requestDeletion(output) {
      return requestDeletionOf(config.kind, output).then(function () {
        recentRequest = null;
      });
    }

    // Takes a deleted output out of the list, the totals, the player and the shown pictures; draws nothing.
    function forgetOutput(output) {
      var listed = findOutput(output.id);
      outputs = outputs.filter(function (other) {
        return other !== listed;
      });
      if (listed) {
        outputTotal = Math.max(0, outputTotal - 1);
        keptByUserTotal -= listed.kept_by_user ? 1 : 0;
      }
      if (player && player.getAttribute('src') === output.url) {
        clearPlayer();
      }
      forgetShownImages(output);
      if (config.onDelete) {
        config.onDelete(output);
      }
    }

    // forgetOutput for several, then draws the list and, when the shown one is gone, another result.
    function forgetOutputs(deleted) {
      var isShownDeleted = deleted.some(function (output) {
        return output.id === currentId;
      });
      deleted.forEach(forgetOutput);
      if (isShownDeleted) {
        showOtherResult(fallbackOutput(), false);
      }
      renderRecentKeepingFocus();
    }

    // The reason of a failure goes to errorLine, or above the list once the panel shows another result; the row stays.
    function deleteOutput(output, button, errorLine) {
      webui.confirm(deletionQuestion(output)).then(function (isAccepted) {
        if (!isAccepted) {
          if (button) {
            button.focus();
          }
          return null;
        }
        clearKeepErrors();
        return requestDeletion(output).then(function () {
          var listPos = outputs.indexOf(findOutput(output.id));
          forgetOutput(output);
          if (output.id === currentId) {
            showOtherResult(fallbackOutput(), false);
          }
          renderRecent();
          focusNearRow(listPos, 'delete');
          if ((isFiltering() && hasUnlistedOutputs()) || (linkedId && !findOutput(linkedId))) {
            refreshRecent();
          }
          webui.announce(config.deletedAnnouncement || 'Deleted.');
        }, function (error) {
          var isOtherShown = errorLine === resultKeepError && output.id !== currentId;
          showKeepError(isOtherShown ? recentKeepError : errorLine,
            (config.deleteFailureTitle || 'The item was not deleted.') + ' ' + error.message, error.code);
        });
      });
    }

    // ------------------------------------------------------------ Keep

    function clearKeepErrors() {
      webui.setAlertText(resultKeepError, '');
      webui.setAlertText(recentKeepError, '');
    }

    function showKeepError(errorLine, text, code) {
      webui.setAlertText(errorLine, text, code);
      if (errorLine === recentKeepError) {
        // The pressed row may be far below the line.
        recentSection.querySelector('.recent-head').scrollIntoView({ block: 'nearest', behavior: scrollBehavior() });
      }
    }

    function requestKeep(outputId, isKept) {
      return requestKeepOf(config.kind, outputId, isKept);
    }

    // Puts outputs whose Keep mark or name changed in place of the listed ones.
    function replaceOutputs(changed) {
      changed.forEach(function (output) {
        var listed = findOutput(output.id);
        if (listed) {
          keptByUserTotal += (output.kept_by_user ? 1 : 0) - (listed.kept_by_user ? 1 : 0);
          outputs[outputs.indexOf(listed)] = output;
        }
      });
      renderRecentKeepingFocus();
    }

    // replaceOutputs for a change made outside this file; a list request sent before it would undo it.
    function takeChangedOutputs(changed) {
      replaceOutputs(changed);
      refreshRecent();
    }

    // Puts in the output of the reply to a saved name or description (subject: "The name"), shows keepLimitText
    // when no place for the Keep mark was left, and returns newlyKeptText.
    function takeEditReply(reply, subject) {
      var output = reply.output;
      var keptText = newlyKeptText(findOutput(output.id), output);
      clearKeepErrors();
      replaceOutputs([output]);
      if (reply.keep_limit_reached) {
        showKeepError(output.id === currentId ? resultKeepError : recentKeepError, keepLimitText(subject, maxKeptByUser));
      }
      return keptText;
    }

    // Turns the Keep mark of an output over, or sets it to isKept when given; the reason of a failure goes to errorLine.
    function setKept(outputId, errorLine, isKept) {
      var output = findOutput(outputId);
      if (!output || keepSendingIds[outputId]) {
        return;
      }
      isKept = isKept === undefined ? !output.kept_by_user : isKept;
      keepSendingIds[outputId] = true;
      clearKeepErrors();
      requestKeep(outputId, isKept).then(function (changed) {
        replaceOutputs([changed]);
        if (recordingOf(changed)) {
          webui.announce(isKept ? 'Kept, with all sections of this recording.'
            : 'All sections of this recording are no longer kept.');
        } else {
          webui.announce(isKept ? 'Kept.' : 'No longer kept.');
        }
        // Brings the marks of the other sections, and replaces a list request sent before the change, whose
        // answer would undo it here.
        refreshRecent();
      }, function (error) {
        var isGone = error.status === 404;
        return Promise.resolve(isGone ? refreshRecent() : null).then(function () {
          showKeepError(errorLine, 'Keep was not changed. ' +
            (isGone ? 'This result is no longer on the server.' : error.message), error.code);
        });
      }).finally(function () {
        delete keepSendingIds[outputId];
      });
    }

    // Keep stands before Delete in the result panel, its error line under the buttons.
    function wireKeep(removeButton) {
      keepButton = webui.cloneTemplate('tpl-result-keep');
      keepButton.id = prefix + '-keep';
      removeButton.before(keepButton);
      removeButton.closest('.result-actions').after(resultKeepError);
      recentList.before(recentKeepError);
      // Pressing the button leaves a changed description, whose save can turn Keep on before the click arrives.
      var isKeepWanted;
      keepButton.addEventListener('pointerdown', function () {
        isKeepWanted = keepButton.getAttribute('aria-pressed') !== 'true';
      });
      keepButton.addEventListener('click', function (event) {
        // detail 0: a key, without a pointer.
        setKept(currentId, resultKeepError, event.detail > 0 ? isKeepWanted : undefined);
      });
    }

    // ------------------------------------------------------------ Rename

    // The promise gives the sentence to announce, or fails with a sentence for the form.
    function saveName(outputId, name) {
      clearKeepErrors();
      return requestNameOf(config.kind, outputId, name).then(function (reply) {
        var output = reply.output;
        var keptText = takeEditReply(reply, 'The name');
        showChangedResult();
        // The other sections of a recording, and in place of a list request sent before the change.
        refreshRecent();
        return renamedText(output) + (recordingOf(output) ? ' This applies to all sections of this recording.' : '') + keptText;
      }, function (error) {
        // The result is gone, or only some sections of a recording took the name.
        return Promise.resolve(error.status >= 404 ? refreshRecent() : null).then(function () {
          throw error.status === 404 ? new Error('This result is no longer on the server.') : error;
        });
      });
    }

    function startRenaming() {
      var output = findOutput(currentId);
      if (output) {
        nameForm.open(output, resultName(Object.assign({}, output, { name_by_user: undefined })),
          recordingOf(output) ? 'Names all sections of this recording. ' : '');
      }
    }

    // Another result takes the place of the one being renamed.
    function endRenaming() {
      if (nameForm) {
        nameForm.end();
      }
    }

    function wireRename() {
      nameForm = createNameForm(prefix, keepButton, {
        start: startRenaming,
        save: saveName,
        onLateError: function (outputId, error) {
          showKeepError(outputId === currentId ? resultKeepError : recentKeepError,
            'The name was not saved. ' + error.message, error.code);
        }
      });
    }

    // ------------------------------------------------------------ MP3 (config.hasMp3)

    function renderMp3Button(button, output, isRow) {
      if (!button || !output) {
        return;
      }
      var isMaking = !!mp3MakingIds[output.id];
      var label = isMaking ? 'Making the MP3…' : 'Save as MP3';
      if (isRow) {
        button.setAttribute('aria-label', isMaking ? label : 'Save clip as MP3');
        button.title = mp3UnavailableText() || label;
      } else {
        webui.setTextIfChanged(button.querySelector('[data-field="label"]'), label);
      }
      webui.setDisabledReason(button, 'ffmpeg', mp3UnavailableText() || null);
      webui.setDisabledReason(button, 'making', isMaking || null);
    }

    function renderMp3Buttons() {
      renderMp3Button(mp3Button, findOutput(currentId), false);
      recentList.querySelectorAll('[data-action="save-mp3"]').forEach(function (button) {
        var item = button.closest('[data-output-id]');
        renderMp3Button(button, item && findOutput(item.getAttribute('data-output-id')), true);
      });
    }

    // POST .../mp3 (the server makes <id>.mp3 once and keeps it beside the WAV),
    // then the browser saves it as "<WAV name>.mp3".
    function saveMp3(output, button, isRow) {
      if (mp3MakingIds[output.id]) {
        return;
      }
      var errorElement = byId(prefix + '-mp3-error');
      webui.setAlertText(errorElement, '');
      mp3MakingIds[output.id] = true;
      renderMp3Buttons();
      saveMp3File(config.kind, output.id, baseName(config.fileName(output)) + '.mp3').then(function () {
        return null;
      }, function (error) {
        webui.setAlertText(errorElement, 'Save as MP3 of "' + shownName(output, clipName(output, 40)) + '": ' + error.message, error.code);
      }).finally(function () {
        delete mp3MakingIds[output.id];
        renderMp3Buttons();
        // The button lost the focus while it was disabled; a list reload may have replaced the row.
        var target = button;
        if (!document.body.contains(target)) {
          target = isRow ? recentList.querySelector('[data-output-id="' + output.id + '"] [data-action="save-mp3"]') : null;
        }
        if (document.activeElement === document.body && target) {
          target.focus();
        }
      });
    }

    // Optional buttons of the result panel that act on the output shown there.
    function wireResultActions() {
      var ids = config.resultActionIds || {};
      if (mp3Button) {
        mp3Button.addEventListener('click', function () {
          var output = findOutput(currentId);
          if (output) {
            saveMp3(output, mp3Button, false);
          }
        });
        webui.onSystem(renderMp3Buttons);
      }
      if (seedLine) {
        seedLine.querySelector('[data-action="use-seed"]').addEventListener('click', function () {
          var output = findOutput(currentId);
          if (output && output.info && Number.isInteger(output.info.seed)) {
            var target = config.useSeed(output.info.seed);
            onFormChange();
            if (target) {
              target.focus();
            }
          }
        });
      }
      if (ids.reuse) {
        byId(ids.reuse).addEventListener('click', function () {
          var output = findOutput(currentId);
          if (output) {
            reuseSettings(output);
          }
        });
      }
      if (ids.remove) {
        wireKeep(byId(ids.remove));
        wireRename();
        byId(ids.remove).addEventListener('click', function (event) {
          var output = findOutput(currentId);
          if (output) {
            deleteOutput(output, event.currentTarget, resultKeepError);
          }
        });
      }
    }

    // ------------------------------------------------------------ start

    restoreForm();
    form.addEventListener('input', onFormChange);
    form.addEventListener('change', onFormChange);
    form.addEventListener('submit', submit);
    form.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !submitButton.disabled) {
        event.preventDefault();
        form.requestSubmit();
      }
    });
    stopButton.addEventListener('click', stop);
    stopButton.after(stopErrorLine);
    if (moreButton) {
      moreButton.addEventListener('click', function () {
        refreshRecent(true);
      });
    }
    linkNotice.classList.add('mb-3');
    byId(prefix + '-result').before(linkNotice);
    if (reuseUndoLine) {
      byId(prefix + '-reuse-note').after(reuseUndoLine);
      reuseUndoLine.querySelector('button').addEventListener('click', undoReuse);
    }
    wireResultActions();
    wireSearch();
    wireSelection();
    if (comparison) {
      wireComparison();
    }
    screen.addEventListener('webui:checkpoint', validate);
    document.addEventListener('webui:server-restart', onServerRestart);
    if (hasRunNotice) {
      webui.jobNotices.leaveOut(function (jobId) {
        return runJobIds[jobId] === true;
      });
    }
    webui.jobs.subscribe(function (store, changes) {
      if (!hasRestored) {
        hasRestored = true;
        restoreRunningJob();
      }
      // A job of this kind finished elsewhere (another tab): list its output.
      var isOtherDone = changes.some(function (change) {
        return change.job.kind === config.kind && change.job.state === 'done' &&
          !(tracked && tracked.id === change.job.id);
      });
      if (isOtherDone) {
        refreshRecent();
      }
      restoreRunningJob();
    });
    webui.connection.subscribe(function (isLost) {
      if (!isLost) {
        refreshRecent();
        restoreRunningJob();
      }
    });
    if (config.batchBodies) {
      webui.onSystem(restoreRunningJob);
      webui.askBeforeUnload(isBatchPosting);
    }
    document.addEventListener('webui:route', openAddress);
    // An Activity link to the address already open fires no hashchange.
    byId('jobs-panel').addEventListener('click', function (event) {
      var link = event.target.closest('a');
      if (linkedId && link && link.hash === window.location.hash) {
        openAddress();
      }
    });
    // The first webui:route came before this script; the list's reply opens the result.
    linkedId = webui.outputIdOfHash(config.kind) || null;
    validate();
    resultLists.push({
      kind: config.kind,
      outputs: function () {
        return outputs;
      },
      firstRead: refreshRecent(),
      resultName: resultName,
      thumbnailUrl: config.thumbnailUrl || function () {
        return '';
      },
      fileName: config.fileName,
      saveFile: config.saveFile || null,
      deletionQuestion: deletionQuestion,
      requestDeletion: requestDeletion,
      requestKeep: requestKeep,
      forgetOutputs: function (deleted) {
        forgetOutputs(deleted);
        refreshRecent();
      },
      replaceOutputs: takeChangedOutputs
    });

    return {
      validate: validate,
      rememberForm: rememberForm,
      wasFormRestored: function () {
        return isFormRestored;
      },
      showError: showError,
      // Starts a job with this body, or the one this function returns or promises, not from the form (Enlarge again); the
      // focus goes to Stop, since the pressed button goes away. Nothing while a send runs.
      sendBody: function (body, isWithoutModel) {
        if (isSending) {
          return Promise.resolve(null);
        }
        return send(typeof body === 'function' ? body : function () {
          return body;
        }, true, isWithoutModel === true);
      },
      isSending: function () {
        return isSending;
      },
      showResult: showOtherResult,
      applySettings: applySettings,
      reuseSettings: reuseSettings,
      forgetReuse: forgetReuse,
      deleteOutput: deleteOutput,
      refreshRecent: refreshRecent,
      replaceOutputs: takeChangedOutputs,
      takeEditReply: function (reply, subject) {
        var keptText = takeEditReply(reply, subject);
        refreshRecent();
        return keptText;
      },
      currentOutput: function () {
        return findOutput(currentId);
      },
      outputs: function () {
        return outputs;
      },
      findOutput: findOutput,
      // The most outputs that can be marked Keep; 0 until the list was read.
      maxKeptByUser: function () {
        return maxKeptByUser;
      },
      shownIds: shownIds,
      isBusy: function () {
        return tracked !== null || batch !== null;
      },
      isBatchRunning: isBatchRunning,
      isBatchPosting: isBatchPosting,
      followOwnJob: followOwnJob
    };
  }

  // ------------------------------------------------------------ advanced settings

  // The Advanced boxes [{key, inputId, isInteger}] of screen prefix (empty = default,
  // range limits.<key>_min / _max) and its seed (#<prefix>-seed-random, -fixed, -seed).
  function advancedSettings(prefix, fields) {
    var details = byId(prefix + '-advanced');
    var seedRandom = byId(prefix + '-seed-random');
    var seedFixed = byId(prefix + '-seed-fixed');
    var seedBox = byId(prefix + '-seed');

    function showSeedMode() {
      seedBox.disabled = !seedFixed.checked;
    }

    seedRandom.addEventListener('change', showSeedMode);
    seedFixed.addEventListener('change', function () {
      showSeedMode();
      if (seedFixed.checked) {
        seedBox.focus();
      }
    });
    showSeedMode();

    return {
      // Box ranges, the defaults as placeholders and the highest seed.
      applyLimits: function (limits, defaults) {
        fields.forEach(function (fieldInfo) {
          var box = byId(fieldInfo.inputId);
          box.setAttribute('data-min', String(limits[fieldInfo.key + '_min']));
          box.setAttribute('data-max', String(limits[fieldInfo.key + '_max']));
          box.placeholder = typeof defaults[fieldInfo.key] === 'number'
            ? webui.formatSettingValue(defaults[fieldInfo.key]) : 'Model default';
        });
        seedBox.setAttribute('data-max', String(limits.seed_max));
      },
      // Adds the box texts, seedMode and seed to values.
      read: function (values) {
        fields.forEach(function (fieldInfo) {
          values[fieldInfo.key] = byId(fieldInfo.inputId).value.trim();
        });
        values.seedMode = seedFixed.checked ? 'fixed' : 'random';
        values.seed = seedBox.value.trim();
        return values;
      },
      // isOtherSet: a screen's own Advanced field is set, so Advanced opens too.
      write: function (values, isOtherSet) {
        fields.forEach(function (fieldInfo) {
          var value = values[fieldInfo.key];
          if (typeof value === 'string' || typeof value === 'number') {
            byId(fieldInfo.inputId).value = String(value);
          }
        });
        if (values.seedMode === 'fixed' || values.seedMode === 'random') {
          seedFixed.checked = values.seedMode === 'fixed';
          seedRandom.checked = !seedFixed.checked;
        }
        if (typeof values.seed === 'string' || typeof values.seed === 'number') {
          seedBox.value = String(values.seed);
        }
        showSeedMode();
        // Values the user set under Advanced stay in sight after a reload.
        if (isOtherSet || seedFixed.checked || fields.some(function (fieldInfo) {
          return byId(fieldInfo.inputId).value !== '';
        })) {
          details.open = true;
        }
      },
      // The reason an Advanced value cannot be sent, or ''.
      reason: function (values) {
        var badField = fields.filter(function (fieldInfo) {
          return !webui.readNumberBox(byId(fieldInfo.inputId), fieldInfo.isInteger).isValid;
        })[0];
        if (badField) {
          return webui.numberBoxReason(byId(badField.inputId), badField.isInteger, 'under Advanced');
        }
        seedBox.classList.remove('is-invalid');
        if (values.seedMode === 'fixed' && webui.readNumberBox(seedBox, true).value === null) {
          seedBox.classList.add('is-invalid');
          return 'Type a whole number as the seed under Advanced, or choose Random.';
        }
        return '';
      },
      // Only the values the user typed go into body; a Random seed is left out.
      addToBody: function (values, body) {
        fields.forEach(function (fieldInfo) {
          var read = webui.readNumberBox(byId(fieldInfo.inputId), fieldInfo.isInteger);
          if (read.value !== null) {
            body[fieldInfo.key] = read.value;
          }
        });
        var seed = webui.readNumberBox(seedBox, true).value;
        if (values.seedMode === 'fixed' && seed !== null) {
          body.seed = seed;
        }
        return body;
      },
      // "Use this seed": Fixed, with Seed, under Advanced; returns the seed box.
      useSeed: function (seed) {
        details.open = true;
        seedFixed.checked = true;
        seedRandom.checked = false;
        seedBox.value = String(seed);
        showSeedMode();
        return seedBox;
      }
    };
  }

  // The radio buttons <prefix>-count of Music and Image: how many results one submit makes, 1, 2 or 4.
  // noun: their plural in the seed sentence ("clips").
  function countChoice(prefix, noun) {
    var form = byId(prefix + '-form');

    function count() {
      return Number(form.elements[prefix + '-count'].value);
    }

    return {
      count: count,
      // A value that is not offered leaves the choice alone.
      write: function (value) {
        if ([1, 2, 4].indexOf(value) >= 0) {
          form.elements[prefix + '-count'].value = String(value);
        }
      },
      // Each result takes the next seed, so the last one must still be a seed the server takes; '' when it is.
      seedReason: function (values, limits) {
        var maxSeed = limits ? limits.seed_max - count() + 1 : Infinity;
        if (count() === 1 || values.seedMode !== 'fixed' || Number(values.seed) <= maxSeed) {
          return '';
        }
        byId(prefix + '-seed').classList.add('is-invalid');
        return 'For ' + count() + ' ' + noun + ', the seed under Advanced can be at most ' + maxSeed + '.';
      },
      // One body per result, a fixed seed counting up.
      bodies: function (body) {
        return Array.from({ length: count() }, function (unused, resultPos) {
          return Object.assign({}, body, Number.isInteger(body.seed) ? { seed: body.seed + resultPos } : {});
        });
      }
    };
  }

  // "took 1 min 12 s"; "took under 1 s" where the rounded time would read "0 s".
  function tookText(seconds) {
    return seconds < 0.5 ? 'took under 1 s' : 'took ' + webui.formatDuration(seconds * 1000);
  }

  // "Seed 123456", or '' when the output recorded no seed.
  function seedText(output) {
    var seed = output.info && output.info.seed;
    return Number.isInteger(seed) && seed >= 0 ? 'Seed ' + seed : '';
  }

  // settings.source of an output made from a file or an earlier result: {kind: 'upload', name}
  // or {kind: 'image' | 'upscale' | 'cutout' | 'colorize' | 'blur' | 'detect' | 'erase', id}; {} when it has none.
  function outputSource(output) {
    return (output.settings && output.settings.source) || {};
  }

  // {id, part, part_count, seconds} of a text made from a section of a recording; undefined for another output.
  function recordingOf(output) {
    return (output.settings || {}).recording;
  }

  // ", section 2 of 3" for a text made from a section of a recording, else ''.
  function sectionText(output) {
    var recording = recordingOf(output);
    return recording ? ', section ' + recording.part + ' of ' + recording.part_count : '';
  }

  // "Interview Ana" or "Interview Ana, section 2 of 3" when the user named the output, else automaticName.
  function shownName(output, automaticName) {
    return output.name_by_user ? output.name_by_user + sectionText(output) : automaticName;
  }

  // name without the characters that a file name cannot have: "Ana 1/2" -> "Ana 1-2".
  function cleanFileBase(name) {
    return name.replace(/[\\/:*?"<>|\u0000-\u001f\u007f-\u009f]/g, '-').replace(/[. ]+$/, '');
  }

  // shownName as a file name without extension, nothing left -> automaticBase.
  // isWhole: the file holds the whole recording, so the name has no section.
  function savedBase(output, automaticBase, isWhole) {
    var name = cleanFileBase(output.name_by_user || '');
    return name ? name + (isWhole ? '' : sectionText(output)) : automaticBase;
  }

  // detail with what the user's name replaced (a prompt, a file name) in front; as it is without a user's name.
  function namedDetail(output, replacedText, detail) {
    return [output.name_by_user && replacedText, detail].filter(Boolean).join(' · ');
  }

  // What a search finds an output by, in lower case; the whole text of a transcript once webui.transcriptTexts has it.
  function outputSearchText(output) {
    var settings = output.settings || {};
    var info = output.info || {};
    var labels = (info.detections || info.hidden || []).map(function (detection) {
      return detection.label;
    });
    return [output.name_by_user, settings.text, settings.prompt, settings.title, settings.sound, settings.words, outputSource(output).name,
      labels.join('\n'), info.preview, info.description, info.translation, output.description_by_user, (output.checkpoint || {}).name, seedText(output)
    ].filter(Boolean).join('\n').toLowerCase() + '\n' + webui.transcriptTexts.lowerText(output);
  }

  // The server's sentence when it cannot make MP3 files (no ffmpeg, no encoder), else ''.
  function mp3UnavailableText() {
    var ffmpeg = webui.system && webui.system.ffmpeg;
    return (ffmpeg && ffmpeg.mp3_unavailable_text) || '';
  }

  // The browser saves the file at Url as FileName (a hidden link with "download").
  function saveUrl(url, fileName) {
    var link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', fileName);
    link.hidden = true;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  // The browser saves blob as fileName.
  function saveBlob(blob, fileName) {
    var url = window.URL.createObjectURL(blob);
    saveUrl(url, fileName);
    window.setTimeout(function () {
      window.URL.revokeObjectURL(url);
    }, SAVED_URL_LIFETIME_MS);
  }

  // POST /api/outputs/<kind>/<id>/mp3 (the server makes <id>.mp3 once and keeps it beside the
  // WAV), then the browser saves it as FileName; announces "Making the MP3…" and "The MP3 is ready.".
  function saveMp3File(kind, outputId, fileName) {
    webui.announce('Making the MP3…');
    return webui.api.post('/api/outputs/' + kind + '/' + encodeURIComponent(outputId) + '/mp3', {},
      { timeoutMs: MP3_TIMEOUT_MS }).then(function (reply) {
      saveUrl(reply.url, fileName);
      webui.announce('The MP3 is ready.');
    });
  }

  // A file name without its extension: "photo.jpg" -> "photo".
  function baseName(fileName) {
    return fileName.replace(/\.[^.]*$/, '');
  }

  // The progress text of a job whose server words each step in its detail.
  function jobDetailText(job) {
    return job.state === 'running' ? job.detail || '' : '';
  }

  // ------------------------------------------------------------ audio helpers

  // Sound effects need millisecond precision even when the clip lasts several seconds.
  function clipDuration(seconds, withMilliseconds) {
    if (withMilliseconds) {
      if (!Number.isFinite(seconds)) {
        return '';
      }
      var milliseconds = Math.round(seconds * 1000);
      return milliseconds < 1000 ? milliseconds + ' ms' : milliseconds / 1000 + ' s';
    }
    return webui.formatClock(Math.max(1, Math.round(seconds || 0)) * 1000);
  }

  // A tpl-clip-row for an output of an audio kind; createTaskScreen wires its
  // play button to config.playerId.
  function audioClipRow(output, values) {
    var row = webui.cloneTemplate('tpl-clip-row');
    row.setAttribute('data-clip-id', output.id);
    webui.fillFields(row, values);
    return row;
  }

  // Text on one line, cut to maxChars characters (default 80) with "…".
  function excerpt(text, maxChars) {
    var limit = maxChars || 80;
    var characters = Array.from((text || '').replace(/\s+/g, ' ').trim());
    return characters.length > limit
      ? characters.slice(0, limit - 1).join('') + '…'
      : characters.join('');
  }

  // The clip's own words: its text or description, cut to maxChars characters (default 80).
  function clipName(output, maxChars) {
    var settings = output.settings || {};
    return excerpt(settings.text || settings.prompt || settings.title || settings.sound || output.id, maxChars);
  }

  // Browsers refuse play() without a user gesture; the controls stay usable.
  function playQuietly(player) {
    var playing = player.play();
    if (playing && playing.catch) {
      playing.catch(function () {});
    }
  }

  webui.createTaskScreen = createTaskScreen;
  webui.taskScreen = {
    resultLists: resultLists,
    requestKeep: requestKeepOf,
    requestName: requestNameOf,
    requestDeletion: requestDeletionOf,
    deletionQuestion: deletionQuestionOf,
    renamedText: renamedText,
    newlyKeptText: newlyKeptText,
    keepLimitText: keepLimitText,
    renderKeepButton: renderKeepButton,
    alertLine: alertLine,
    createNameForm: createNameForm,
    selectionCountText: selectionCountText,
    severalDeletionQuestion: severalDeletionQuestion,
    partialFailureText: partialFailureText,
    savingText: savingText,
    waitBetweenSaves: waitBetweenSaves,
    advancedSettings: advancedSettings,
    countChoice: countChoice,
    clipDuration: clipDuration,
    audioClipRow: audioClipRow,
    excerpt: excerpt,
    tookText: tookText,
    outputSource: outputSource,
    recordingOf: recordingOf,
    shownName: shownName,
    cleanFileBase: cleanFileBase,
    savedBase: savedBase,
    namedDetail: namedDetail,
    outputSearchText: outputSearchText,
    baseName: baseName,
    mp3UnavailableText: mp3UnavailableText,
    saveUrl: saveUrl,
    saveBlob: saveBlob,
    saveMp3File: saveMp3File,
    jobDetailText: jobDetailText,
    playQuietly: playQuietly
  };
})();
