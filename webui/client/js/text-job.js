/*
 * text-job.js -- a screen that sends a list of texts to a chat model as one job and shows the table the job makes
 * (webui.textJob). Used by Sort Texts and Make a Table from Texts. See docs/CLIENT.md "Text job".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;

  var ONLY_HERE_NOTE = 'The program no longer has this table, so it is only on this page now.';

  // "340 texts", or "40 of 340 texts" when the table has fewer rows than the list had texts.
  function countText(rowCount, textCount) {
    return (rowCount < textCount ? rowCount.toLocaleString('en-US') + ' of ' : '') + count(textCount, 'text');
  }

  // The rows of fields in list, made from a template with [data-part="name"] and [data-action="remove"]. options: list;
  // templateId; noun ('columns'); addButton; min() and max(); mostText(max); label(row, number); onChange() after a row came or went.
  function createEntries(options) {
    function rows() {
      return Array.from(options.list.children);
    }

    function render() {
      var shown = rows();
      shown.forEach(function (row, rowPos) {
        options.label(row, rowPos + 1);
        // The least rows always stay; hidden and not disabled, because nothing is wrong.
        row.querySelector('[data-action="remove"]').hidden = shown.length <= options.min();
      });
      webui.setDisabledReason(options.addButton, 'most', shown.length >= options.max() ? options.mostText(options.max()) : null);
      options.onChange();
    }

    function add() {
      var row = webui.cloneTemplate(options.templateId);
      row.querySelector('[data-action="remove"]').addEventListener('click', function () {
        var next = row.nextElementSibling || row.previousElementSibling;
        row.remove();
        render();
        next.querySelector('[data-part="name"]').focus();
      });
      options.list.appendChild(row);
      return row;
    }

    // Enter in a field must not start the job.
    options.list.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' && event.target.tagName === 'INPUT') {
        event.preventDefault();
      }
    });
    options.addButton.addEventListener('click', function () {
      var row = add();
      render();
      row.querySelector('[data-part="name"]').focus();
    });

    // Fills the form with items, the values of the rows of another table. current: those of the rows now, empty ones
    // left out; the user is asked before they go. write(row, item) sets the fields. opener: the pressed button.
    function reuse(items, current, write, opener) {
      var isOther = current.length > 0 && JSON.stringify(current) !== JSON.stringify(items);
      return (isOther ? webui.confirm({ title: 'Replace the ' + options.noun + ' in the form?',
        text: 'The form has other ' + options.noun + ' now.', acceptLabel: 'Replace', cancelLabel: 'Cancel' })
        : Promise.resolve(true)).then(function (isAccepted) {
        if (!isAccepted) {
          opener.focus();
          return false;
        }
        options.list.replaceChildren();
        items.forEach(function (item) {
          write(add(), item);
        });
        render();
        rows()[0].querySelector('[data-part="name"]').focus();
        webui.announce('The form has the ' + options.noun + ' of this table now.');
        return true;
      });
    }

    return { add: add, rows: rows, render: render, reuse: reuse };
  }

  // The screen #screen-<prefix>, whose elements have ids that start with prefix. options: jobKind; path of the routes;
  // words (the sentences that differ); settings() to send beside the model and the texts; settingsProblem(limits), a
  // sentence or ''; onLimits(limits); csvLines(table); csvName; draw, drawRow, cell, hasColumns and reuse of
  // webui.keptTable. Optional:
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
    var textList = webui.textList.create(prefix, { screen: screen, onChange: renderForm, doneWord: words.doneWord,
      smallerHint: words.smallerHint });
    var keptTable = webui.keptTable.create(prefix, {
      kind: options.jobKind,
      isShown: function () { return !screen.hidden; },
      isBusy: isActive,
      automaticName: function (info) { return countText(info.row_count, info.text_count); },
      draw: options.draw,
      drawRow: options.drawRow,
      cell: options.cell,
      hasColumns: options.hasColumns,
      reuse: options.reuse,
      heading: function (isNewest) {
        // An older table also stays when a newer job made no row.
        return isNewest && !(shownJob && !isActive() && !(shownJob.result || {}).row_count) ? words.heading : words.headingBefore;
      },
      csvLines: options.csvLines,
      csvName: options.csvName,
      deleteText: 'The table and its texts are deleted from the server.',
      readUnsaved: function (jobId) { return webui.api.get(options.path + '/' + jobId); },
      onChange: render,
      onListRead: settleLostRun
    });

    function isActive() {
      return shownJob !== null && webui.isActiveJob(shownJob);
    }

    // ---------------------------------------------------------------- the button

    function modelProblem() {
      var store = webui.checkpoints;
      if (!store.reply) {
        return 'Reading the list of models…';
      }
      return store.selected('chat') ? '' : store.availability('chat').state === 'downloading'
        ? words.afterDownload : 'Download a chat model first.';
    }

    function renderForm() {
      webui.setDisabledReason(submitButton, 'form', modelProblem() ||
        (limits ? textList.problem(limits) || options.settingsProblem(limits) : limitsProblem || 'Reading the limits…'));
    }

    function readLimits() {
      if (limits || isReadingLimits) {
        return;
      }
      isReadingLimits = true;
      webui.api.get(options.path).then(function (reply) {
        limits = reply.limits;
        limitsProblem = '';
        options.onLimits(limits);
      }, function (error) {
        limitsProblem = error.message;
      }).then(function () {
        isReadingLimits = false;
        renderForm();
      });
    }

    function submit() {
      var entry = webui.checkpoints.selected('chat');
      if (submitButton.disabled || isSending || isActive()) {
        return;
      }
      isSending = true;
      webui.checkpoints.confirmMemory(entry).then(function (isAccepted) {
        if (!isAccepted) {
          return null;
        }
        problem = '';
        lostRun = null;
        hasRowsOfLostRun = false;
        webui.setDisabledReason(submitButton, 'sending', true);
        return webui.api.post(options.path, Object.assign({ model: entry.id, texts: textList.texts() },
          options.settings())).then(function (reply) {
          webui.checkpoints.noteUsed('chat', entry.id);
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
      });
    }

    // ---------------------------------------------------------------- the screen

    function newestJob() {
      var listed = webui.jobs.jobs.filter(function (job) { return job.kind === options.jobKind; })[0];
      // A list read before the start was answered does not have the new job yet.
      return listed && (!shownJob || listed.id >= shownJob.id) ? listed : shownJob;
    }

    function stoppedText(job) {
      return 'Stopped after ' + job.result.row_count.toLocaleString('en-US') + ' of ' + count(job.result.text_count, 'text') + '.';
    }

    function renderProgress(job) {
      var isLoading = job.state === 'running' && job.result.stage !== 'generating';
      webui.setTextIfChanged(byId(prefix + '-progress-text'), job.cancel_requested ? 'Stopping…'
        : isLoading ? 'Loading ' + job.result.checkpoint.name : webui.jobProgressText(job));
      webui.setTextIfChanged(byId(prefix + '-progress-eta'), job.cancel_requested || isLoading ? '' : webui.jobEtaText(job));
      webui.setProgress(byId(prefix + '-progress-bar'), job.state === 'queued' || isLoading ? null : job.fraction);
    }

    function renderError() {
      var stopError = shownJob && webui.jobs.stopErrors[shownJob.id];
      var failure = problem || (shownJob && shownJob.state === 'failed' ? shownJob.error || webui.api.INTERNAL_ERROR_TEXT : '');
      var text = stopError ? webui.jobStopErrorText(shownJob, stopError)
        : failure ? ((problem ? hasRowsOfLostRun : shownJob.result.row_count) ? words.partlyDone : words.notDone) + ' ' + failure
          : keptTable.problem();
      if (shownErrorText !== text) {
        shownErrorText = text;
        errorAlert.hidden = !text;
        webui.setAlertText(byId(prefix + '-error-text'), text);
      }
    }

    function announceEnd(job) {
      if (job.state === 'done') {
        webui.announce(count(job.result.text_count, 'text') + ' ' + words.doneWord + '.');
      } else if (job.state === 'cancelled') {
        webui.announce(stoppedText(job));
      } else if (screen.hidden) {
        // The alert of a hidden screen is not spoken.
        webui.announce(words.notDone + ' ' + job.error);
      }
      if (job.result.save_error) {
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
      webui.setScreenState(screen, isRunning ? 'generating' : 'ready');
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
      stoppedLine.textContent = stoppedLine.hidden ? '' : stoppedText(job);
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
        return saved.created_ms >= run.created_ms && saved.info.text_count === run.result.text_count;
      });
      if (output) {
        keptTable.showOutput(output);
      }
      if (output && output.info.row_count === output.info.text_count) {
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

    function renderModels() {
      var store = webui.checkpoints;
      byId(prefix + '-no-model').hidden = !store.reply || store.onDisk('chat').length > 0;
      renderForm();
    }

    function onShown() {
      if (!screen.hidden) {
        readLimits();
        // Reads what the screen missed while it was hidden.
        render();
      }
    }

    byId(prefix + '-form').addEventListener('submit', function (event) {
      event.preventDefault();
      submit();
    });
    stopButton.addEventListener('click', function () {
      if (isActive() && !shownJob.cancel_requested) {
        // The jobs store keeps the reason of a failed Stop; renderError shows it.
        webui.jobs.cancel(shownJob.id).catch(function () {});
      }
    });

    return {
      keptTable: {
        drawnTable: keptTable.drawnTable,
        hasTableOfJob: keptTable.hasTableOfJob,
        updateTabStop: keptTable.updateTabStop,
        // Keeps and shows rows that only this page has.
        addOnlyHere: function (table) { keptTable.add(table, ONLY_HERE_NOTE); }
      },
      render: render,
      renderForm: renderForm,
      // Shows the screen and follows the program; the owner calls it once, when its own fields are there.
      start: function () {
        textList.update();
        keptTable.start();
        webui.jobs.subscribe(render);
        webui.checkpoints.subscribe(renderModels);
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

  webui.textJob = { create: create, createEntries: createEntries, countText: countText };
})();
