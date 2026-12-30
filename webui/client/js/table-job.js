/*
 * table-job.js -- a screen that starts one job of a kind, follows it and shows the saved table it makes (webui.tableJob).
 * Used by text-job.js (Sort Texts, Make a Table from Texts), Label Texts from Examples, Predict a Column, Forecast a Column, Find
 * Duplicates, Match Two Tables, Put Tables Together, Group Rows, Find Unusual Rows, Totals of a Table, Find Similar Photos, Find Photos by Words and Search by Meaning. See docs/CLIENT.md
 * "Table job".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var SEND_TIMEOUT_MS = 120000;
  var BUSY_TEXT = 'Wait until the job on that screen has ended, or stop it there.';

  // The screen #screen-<prefix>, whose elements have ids that start with prefix. options: jobKind; path, whose GET gives
  // the limits; words {lost, notDone, partlyDone, heading, headingBefore}; problem(limits), the submit reason or '';
  // request(), which promises {path, body} to post, null when the user declined; hasRows(job), it made a table or rows;
  // stoppedText(job); doneText(job); keptTable, the options of webui.keptTable that this script does not set;
  // isOutputOfRun(output, job) and isWhole(output), for a run that a restart ended. Optional:
  // idleState(), the screen state without a running job, 'ready' when left out; onLimits(limits); onSent(job); loadingText(job), '' once the job works on the table;
  // onRender(job, isRunning, isWaiting for the job's table), which returns whether it hides the saved tables;
  // onLostRun(isSaved), which returns whether it kept rows of the run that a restart ended.
  function create(prefix, options) {
    var words = options.words;
    var screen = byId('screen-' + prefix);
    var submitButton = byId(prefix + '-submit');
    var stopButton = byId(prefix + '-stop');
    var errorAlert = byId(prefix + '-error');
    var stoppedLine = byId(prefix + '-stopped');

    var limits = null;          // of GET <path>
    var limitsProblem = '';
    var isReadingLimits = false;
    var shownJob = null;        // the newest job of this kind the page knows
    var wasActive = false;
    var isSending = false;
    var problem = '';           // a refused start, or a run that a restart ended
    var lostRun = null;         // the job a restart ended, until the list tells whether its table was saved
    var hasRowsOfLostRun = false;
    var shownErrorText = '';
    var keptTable = webui.keptTable.create(prefix, Object.assign({
      kind: options.jobKind,
      isShown: function () { return !screen.hidden; },
      isBusy: isActive,
      heading: function (isNewest) {
        // An older table also stays when a newer job made no row.
        return isNewest && !(shownJob && !isActive() && !options.hasRows(shownJob)) ? words.heading : words.headingBefore;
      },
      onChange: render,
      onListRead: settleLostRun
    }, options.keptTable));

    function isActive() {
      return shownJob !== null && webui.isActiveJob(shownJob);
    }

    // ---------------------------------------------------------------- the button

    function renderForm() {
      webui.setDisabledReason(submitButton, 'form', limits ? options.problem(limits)
        : options.problem(null) || limitsProblem || 'Reading the limits…');
    }

    function readLimits() {
      if (limits || isReadingLimits) {
        return;
      }
      isReadingLimits = true;
      webui.api.get(options.path).then(function (reply) {
        limits = reply.limits;
        limitsProblem = '';
        if (options.onLimits) {
          options.onLimits(limits);
        }
      }, function (error) {
        limitsProblem = error.message;
      }).then(function () {
        isReadingLimits = false;
        renderForm();
      });
    }

    // Posts what request() promises, {path, body}, and shows the job; promises whether the program took it.
    function send(request) {
      if (isSending || isActive()) {
        return Promise.resolve(false);
      }
      var isTaken = false;
      isSending = true;
      return request().then(function (asked) {
        if (!asked) {
          return null;
        }
        problem = '';
        lostRun = null;
        hasRowsOfLostRun = false;
        webui.setDisabledReason(submitButton, 'sending', true);
        return webui.api.post(asked.path, asked.body, asked.requestOptions).then(function (reply) {
          isTaken = true;
          if (options.onSent) {
            options.onSent(reply.job);
          }
          shownJob = reply.job || shownJob;
          // A list of jobs read meanwhile may already have its end.
          wasActive = true;
        });
      }).catch(function (error) {
        problem = error.message;
      }).then(function () {
        isSending = false;
        webui.setDisabledReason(submitButton, 'sending', null);
        render();
        if (isActive()) {
          stopButton.focus({ preventScroll: true });
          byId(prefix + '-progress').scrollIntoView({ block: 'nearest' });
        } else if (problem) {
          errorAlert.scrollIntoView({ block: 'nearest' });
        }
        webui.jobs.refresh().catch(function () {});
        return isTaken;
      });
    }

    // ---------------------------------------------------------------- the screen

    function newestJob() {
      var listed = webui.jobs.jobs.filter(function (job) { return job.kind === options.jobKind; })[0];
      // A list read before the start was answered does not have the new job yet.
      return listed && (!shownJob || listed.id >= shownJob.id) ? listed : shownJob;
    }

    function renderProgress(job) {
      var loadingText = options.loadingText ? options.loadingText(job) : '';
      webui.setTextIfChanged(byId(prefix + '-progress-text'), job.cancel_requested ? 'Stopping…'
        : loadingText || webui.jobProgressText(job));
      webui.setTextIfChanged(byId(prefix + '-progress-eta'), job.cancel_requested || loadingText ? '' : webui.jobEtaText(job));
      webui.setProgress(byId(prefix + '-progress-bar'), job.state === 'queued' || loadingText ? null : job.fraction);
    }

    function renderError() {
      var stopError = shownJob && webui.jobs.stopErrors[shownJob.id];
      var failure = problem || (shownJob && shownJob.state === 'failed' ? shownJob.error || webui.api.INTERNAL_ERROR_TEXT : '');
      var text = stopError ? webui.jobStopErrorText(shownJob, stopError)
        : failure ? ((problem ? hasRowsOfLostRun : options.hasRows(shownJob)) ? words.partlyDone : words.notDone) + ' ' + failure
          : keptTable.problem();
      if (shownErrorText !== text) {
        shownErrorText = text;
        errorAlert.hidden = !text;
        webui.setAlertText(byId(prefix + '-error-text'), text);
      }
    }

    function announceEnd(job) {
      if (job.state === 'done') {
        webui.announce(options.doneText(job));
      } else if (job.state === 'cancelled') {
        webui.announce(options.stoppedText(job));
      } else if (screen.hidden) {
        // The alert of a hidden screen is not spoken.
        webui.announce(words.notDone + ' ' + job.error);
      }
      if (job.result && job.result.save_error) {
        webui.announce(job.result.save_error);
      }
    }

    function render() {
      var job = newestJob();
      if (job && !(shownJob && shownJob.id === job.id)) {
        // A start whose answer was lost still made this job.
        problem = '';
      }
      shownJob = job;
      var isRunning = isActive();
      var hasEnded = wasActive && !isRunning;
      var focused = document.activeElement;
      wasActive = isRunning;
      webui.setScreenState(screen, isRunning ? 'generating' : options.idleState ? options.idleState() : 'ready');
      if (isRunning) {
        webui.jobs.follow(job.id);
        renderProgress(job);
      } else if (hasEnded && job) {
        keptTable.showJob(job);
      }
      var isTableHidden = Boolean(options.onRender) && options.onRender(job, isRunning,
        lostRun !== null || (job !== null && keptTable.isWaitingForJob(job.id)));
      renderError();
      stoppedLine.hidden = isRunning || !job || job.state !== 'cancelled' || Boolean(problem);
      stoppedLine.textContent = stoppedLine.hidden ? '' : options.stoppedText(job);
      byId(prefix + '-empty').hidden = isTableHidden || keptTable.hasTables() || !stoppedLine.hidden || Boolean(shownErrorText);
      keptTable.render(isTableHidden);
      // The focused button gives its place to the other one.
      if (!screen.hidden && (focused === stopButton || focused === submitButton)) {
        var successor = isRunning ? stopButton : submitButton.disabled ? byId(prefix + '-heading') : submitButton;
        successor.focus({ preventScroll: true });
      }
      if (hasEnded && job) {
        announceEnd(job);
      }
    }

    // A program that ended in good order saved the table of the lost run, which takes the place of its live rows.
    function settleLostRun(outputs) {
      var run = lostRun;
      if (!run) {
        return;
      }
      lostRun = null;
      var output = outputs.find(function (saved) {
        return saved.created_ms >= run.created_ms && options.isOutputOfRun(saved, run);
      });
      if (output) {
        keptTable.showOutput(output);
      }
      if (output && options.isWhole(output)) {
        problem = '';
      }
      hasRowsOfLostRun = Boolean(options.onLostRun && options.onLostRun(Boolean(output))) || Boolean(output);
    }

    function onRestart() {
      if (isActive()) {
        lostRun = shownJob;
        problem = words.lost;
      } else if (!lostRun) {
        problem = '';
        if (options.onLostRun) {
          // The run had ended before, so its table is saved.
          options.onLostRun(true);
        }
      }
      shownJob = null;
      wasActive = false;
      hasRowsOfLostRun = false;
      keptTable.onRestart();
      render();
    }

    function onShown() {
      if (!screen.hidden) {
        readLimits();
        // Reads what the screen missed while it was hidden.
        render();
      }
    }

    // Sending disables button, which takes its focus; after a refusal it gets it back. isTaken: what send() promised.
    function returnFocus(button, isTaken) {
      if (!isTaken && !screen.hidden && document.activeElement === document.body) {
        button.focus({ preventScroll: true });
      }
    }

    byId(prefix + '-form').addEventListener('submit', function (event) {
      event.preventDefault();
      if (!submitButton.disabled) {
        send(options.request).then(function (isTaken) { returnFocus(submitButton, isTaken); });
      }
    });
    stopButton.addEventListener('click', function () {
      if (isActive() && !shownJob.cancel_requested) {
        // The jobs store keeps the reason of a failed Stop; renderError shows it.
        webui.jobs.cancel(shownJob.id).catch(function () {});
      }
    });

    return {
      keptTable: keptTable,
      render: render,
      renderForm: renderForm,
      send: send,
      returnFocus: returnFocus,
      limits: function () { return limits; },
      // Lets other screens open this one with a table, which goes to takeFiles([file]); no job starts.
      acceptTables: function (takeFiles) {
        webui.fileTargets[prefix] = {
          busyText: function () { return isSending || isActive() ? BUSY_TEXT : ''; },
          choose: function (file) { takeFiles([file]); }
        };
      },
      // Shows the screen and follows the program; the owner calls it once, when its own fields are there.
      start: function () {
        keptTable.start();
        webui.jobs.subscribe(render);
        webui.connection.subscribe(function (isLost) {
          if (!isLost) {
            onShown();
          }
        });
        document.addEventListener('webui:server-restart', onRestart);
        document.addEventListener('webui:route', onShown);
        onShown();
      }
    };
  }

  // Promises what send() posts, with time for a large body. Rejects with tooLargeText('4 MB') when body is larger than
  // maxBytes, because the server may end the connection of such a request without an answer.
  function sizedRequest(path, body, maxBytes, tooLargeText) {
    return new window.Blob([JSON.stringify(body)]).size > maxBytes
      ? Promise.reject(new Error(tooLargeText(Math.round(maxBytes / 1024 / 1024) + ' MB')))
      : Promise.resolve({ path: path, body: body, requestOptions: { timeoutMs: SEND_TIMEOUT_MS } });
  }

  webui.tableJob = { create: create, sizedRequest: sizedRequest };
})();
