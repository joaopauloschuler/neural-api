/*
 * kept-table.js -- the saved tables of one output kind (webui.keptTable), for a screen that shows one of them: the list
 * "Saved tables", Save CSV, Save as Excel, "Use in…", Rename, Keep and Delete, the correction of its cells (cell-edit.js), its result
 * addresses and its entry for Home and Results.
 * A table the server could not save is listed too, from the rows this page holds. See docs/CLIENT.md "Kept tables".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var taskScreen = webui.taskScreen;

  var READ_LIMIT = 200; // GET /api/outputs/<kind> limit
  // The server's 409 table_changed.
  var CHANGED_TEXT = 'This table was changed somewhere else. It was read again; make your correction once more.';

  var LOST_TEXT = 'Another table is shown now. The correction you were typing was not saved.';

  // The elements are #<prefix>-result and so on. options: noun of what is shown, 'table' when left out; kind of the outputs;
  // isShown() of the screen; isBusy(), a job hides the tables; automaticName(info, output) of a table without a user's name;
  // draw(table, canCorrect, isReread, output), which returns the detail line; heading(isNewest); savedRows(table, output,
  // isFromResults), the heading and the rows of cells (webui.csvFile.textCell); csvName(output, isFromResults), without
  // extension, isFromResults being whether the Results screen saves; deleteText(output); onChange() after a change made here;
  // onListRead(outputs) after each reading.
  // For tables with cells to correct: drawRow(table, rowPos) draws a corrected row and returns the detail line too;
  // cell(table, rowPos, columnPos) of webui.cellEdit; hasColumns, a correction names its column.
  // With a button of the screen that acts on the drawn table: renderButtons(isLoading), another table is on its way.
  // With a button #<prefix>-reuse: reuse(table) fills the form. For jobs that keep a table the server could not save:
  // readUnsaved(jobId), which promises the table of a job with result.save_error.
  // hasNoUseIn: the rows are no table for another screen, so there is no "Use in…".
  function create(prefix, options) {
    var noun = options.noun || 'table';
    var goneText = 'This ' + noun + ' is no longer on the server.';
    var select = byId(prefix + '-saved');
    var saveButton = byId(prefix + '-save');
    var saveExcelButton = byId(prefix + '-save-excel');
    var removeButton = byId(prefix + '-delete');
    var reuseButton = byId(prefix + '-reuse');
    var useInButton = null;   // the toggle of "Use in…"
    var keepButton = webui.cloneTemplate('tpl-result-keep');
    var actionError = taskScreen.alertLine(prefix + '-action-error');
    var linkNotice = taskScreen.alertLine(prefix + '-link-notice');

    // Newest first: {key, output, jobId, createdMs}, output null for a table that is not on the server's disk, with
    // {info, reason, table, isReading, isSavedAsFile} instead. jobId is 0 for a job this page did not follow.
    var items = [];
    var current = null;       // the item chosen or to be shown; one of items
    var drawn = null;         // {item, version, revision, table}: what the page shows until current is read
    var reading = null;       // the request for the table of current
    var isAskedByUser = false; // current is announced once it shows
    var isChosen = false;     // current was picked by the user, the address or a run, not by default
    var linkedId = '';        // the output the address names
    var isLinkedMissing = false;
    var maxKept = READ_LIMIT;
    var maxKeptByUser = 0;
    var problem = '';
    var listRequest = null;
    var hasList = false;
    var seenUnsavedJobs = {}; // jobs whose unsaved table is or was in items
    var keepSendingIds = {};
    var isSavingExcel = false;
    var pageItemCount = 0;
    var shownOptions = '';
    var nameForm = null;
    var cells = webui.cellEdit.create(byId(prefix + '-rows'), {
      cell: function (rowPos, columnPos) {
        // Not while another table is on its way.
        return isCurrentDrawn() ? options.cell(drawn.table, rowPos, columnPos) : null;
      },
      send: correctCell
    });

    // ------------------------------------------------------------ the items

    function outputs() {
      return items.filter(function (item) {
        return item.output;
      }).map(function (item) {
        return item.output;
      });
    }

    function findItem(outputId) {
      return items.find(function (item) {
        return item.output && item.output.id === outputId;
      }) || null;
    }

    function itemOfJob(jobId) {
      return items.find(function (item) {
        return item.jobId === jobId;
      }) || null;
    }

    function sortItems() {
      items.sort(function (itemA, itemB) {
        return itemB.createdMs - itemA.createdMs;
      });
    }

    function newItem(output) {
      return { key: output.id, output: output, jobId: 0, createdMs: output.created_ms };
    }

    function addPageItem(jobId, createdMs, info, reason, table) {
      pageItemCount++;
      var item = { key: 'page-' + pageItemCount, output: null, jobId: jobId, createdMs: createdMs, info: info, reason: reason,
        table: table, isReading: false, isSavedAsFile: false };
      items.push(item);
      sortItems();
      return item;
    }

    function resultName(output) {
      return taskScreen.shownName(output, options.automaticName(output.info || {}, output));
    }

    function nameOf(item) {
      return item.output ? resultName(item.output) : options.automaticName(item.info);
    }

    function revisionOf(output) {
      return (output.correction || {}).revision || 0;
    }

    // Changes when the server has another content for the table.
    function versionOf(item) {
      return item.output ? item.output.url + '|' + revisionOf(item.output) : '';
    }

    function isCurrentDrawn() {
      return drawn !== null && drawn.item === current && drawn.version === versionOf(current);
    }

    // ------------------------------------------------------------ the shown table

    function setCurrent(item, isAsked) {
      if (item !== current) {
        nameForm.end();
        webui.setAlertText(actionError, '');
        isAskedByUser = Boolean(isAsked);
        problem = '';
        forgetReadFailure(item);
      }
      current = item;
      readCurrent();
    }

    // Lets readCurrent try the item again.
    function forgetReadFailure(item) {
      if (item) {
        delete item.failedVersion;
      }
    }

    // For a table the user, a run or the page chose, in place of the one the address names.
    function choose(item) {
      isChosen = true;
      if (!item || !item.output || item.output.id !== linkedId) {
        leaveLink();
      }
      setCurrent(item);
    }

    function draw(item, version, revision, table) {
      var isReread = drawn !== null && drawn.item === item;
      if (isReread && cells.isEditing()) {
        webui.setAlertText(actionError, CHANGED_TEXT);
      } else if (!isReread && cells.hasUnsentChange() && items.indexOf(drawn.item) >= 0) {
        webui.setAlertText(actionError, LOST_TEXT);
      }
      var place = cells.leave();
      drawn = { item: item, version: version, revision: revision, table: table };
      problem = '';
      var detail = options.draw(table, item.output !== null, isReread, item.output);
      byId(prefix + '-result-detail').textContent = detail;
      if (isReread && place) {
        cells.focusCell(place);
      }
      if (isAskedByUser) {
        isAskedByUser = false;
        webui.announce(nameOf(item) + ': ' + detail + '.');
      }
    }

    function onReadFailure(item, error) {
      // Without contact the end of the interruption reads again.
      if (webui.connection.isLost()) {
        return;
      }
      item.failedVersion = versionOf(item);
      if (item === current) {
        // Back to the table that still shows.
        if (drawn && items.indexOf(drawn.item) >= 0) {
          choose(drawn.item);
        }
        problem = error.status === 404 ? goneText : error.message;
      }
      if (error.status === 404) {
        refresh();
      }
    }

    // Reads the current table once the screen shows; a table that failed is read again when it is chosen again.
    function readCurrent() {
      if (!current || !options.isShown() || isCurrentDrawn() || current.failedVersion === versionOf(current)) {
        return;
      }
      if (!current.output) {
        if (current.table) {
          draw(current, '', 0, current.table);
        }
        return;
      }
      var item = current;
      var version = versionOf(item);
      var revision = revisionOf(item.output);
      if (reading && reading.item === item && reading.version === version) {
        return;
      }
      var request = reading = { item: item, version: version };
      request.ended = webui.api.get(item.output.url).then(function (table) {
        if (request === reading && item === current) {
          draw(item, version, revision, table);
        }
      }, function (error) {
        if (request === reading) {
          reading = null;
          onReadFailure(item, error);
        }
      }).then(function () {
        if (request === reading) {
          reading = null;
        }
        options.onChange();
      });
    }

    // ------------------------------------------------------------ the list

    // Tells the screen, Home and Results.
    function publish() {
      options.onChange();
      document.dispatchEvent(new CustomEvent('webui:outputs', { detail: { kind: options.kind } }));
    }

    function takeList(reply) {
      var before = current;
      maxKept = reply.max_kept || READ_LIMIT;
      maxKeptByUser = reply.kept_by_user_max || 0;
      items = reply.outputs.map(function (output) {
        var item = findItem(output.id) || newItem(output);
        item.output = output;
        return item;
      }).concat(items.filter(function (item) {
        return !item.output;
      }));
      sortItems();
      isLinkedMissing = linkedId !== '' && !findItem(linkedId);
      if (linkedId && !isLinkedMissing) {
        isChosen = true;
        setCurrent(findItem(linkedId));
        if (current !== before) {
          scrollToLinked();
        }
      } else if (!current || items.indexOf(current) < 0 || (!hasList && !isChosen)) {
        setCurrent(items[0] || null);
      } else {
        readCurrent();
      }
      if (isLinkedMissing) {
        scrollToLinked();
      }
      hasList = true;
    }

    // The connection banner tells the user when it fails; the list stays as it was.
    function refresh() {
      var request = listRequest = {};
      return webui.api.get('/api/outputs/' + options.kind + '?limit=' + READ_LIMIT).then(function (reply) {
        // A reply asked for before a change here would undo it.
        if (request === listRequest) {
          takeList(reply);
          if (options.onListRead) {
            options.onListRead(outputs());
          }
          publish();
        }
      }, function () {});
    }

    function replaceOutputs(changed) {
      changed.forEach(function (output) {
        var item = findItem(output.id);
        if (item) {
          item.output = output;
        }
      });
      publish();
      refresh();
    }

    function forgetOutputs(deleted) {
      var goneIds = deleted.map(function (output) {
        return output.id;
      });
      items = items.filter(function (item) {
        return !item.output || goneIds.indexOf(item.output.id) < 0;
      });
      if (current && items.indexOf(current) < 0) {
        choose(items[0] || null);
      }
      publish();
      refresh();
    }

    // ------------------------------------------------------------ tables the server could not save

    function readUnsavedTable(item) {
      item.isReading = true;
      options.readUnsaved(item.jobId).then(function (table) {
        item.table = table;
      }, function (error) {
        // Without contact the next update of the jobs asks again. After a restart the item is gone.
        if (!error.isConnectionError && items.indexOf(item) >= 0) {
          items.splice(items.indexOf(item), 1);
          if (item === current) {
            choose(items[0] || null);
            problem = error.message;
          }
        }
      }).then(function () {
        item.isReading = false;
        if (item === current) {
          readCurrent();
        }
        options.onChange();
      });
    }

    // Holds the rows of each ended job with save_error, because only the job list of the server has them.
    function readUnsaved() {
      webui.jobs.jobs.forEach(function (job) {
        if (job.kind === options.kind && !webui.isActiveJob(job) && job.result && job.result.save_error &&
            job.result.row_count > 0 && !seenUnsavedJobs[job.id]) {
          seenUnsavedJobs[job.id] = true;
          var item = addPageItem(job.id, job.finished_ms, job.result, job.result.save_error, null);
          if (!current || (!isChosen && item.createdMs > current.createdMs)) {
            setCurrent(item);
          }
        }
      });
      items.forEach(function (item) {
        if (!item.output && !item.table && !item.isReading) {
          readUnsavedTable(item);
        }
      });
    }

    // Shows a table that only this page has: its rows, and reason, the sentence for the note.
    function add(table, reason) {
      choose(addPageItem(0, webui.jobs.serverNow(), { text_count: table.text_count, row_count: table.rows.length }, reason,
        table));
    }

    // Shows the table of a job that ended, if it made one.
    function showJob(job) {
      var output = job.result && job.result.output;
      if (output && !findItem(output.id)) {
        items.push(newItem(output));
        sortItems();
      }
      var item = output ? findItem(output.id) : itemOfJob(job.id);
      if (item) {
        item.jobId = job.id;
        choose(item);
      }
    }

    // The restarted program knows no job of before; rows it still had to send are lost.
    function onRestart() {
      seenUnsavedJobs = {};
      items = items.filter(function (item) {
        item.jobId = 0;
        return item.output || item.table;
      });
      if (current && items.indexOf(current) < 0) {
        choose(items[0] || null);
      }
      return refresh();
    }

    // ------------------------------------------------------------ the result the address names

    function openAddress() {
      forgetReadFailure(current);
      linkedId = webui.outputIdOfHash(options.kind);
      isLinkedMissing = false;
      if (linkedId) {
        if (findItem(linkedId)) {
          isChosen = true;
          setCurrent(findItem(linkedId));
          scrollToLinked();
        }
        // Tells whether the table is still there.
        refresh();
      } else {
        readCurrent();
      }
      options.onChange();
    }

    // After webui-shell.js has shown the screen.
    function scrollToLinked() {
      window.requestAnimationFrame(function () {
        if (linkedId && options.isShown()) {
          (linkNotice.textContent ? linkNotice : byId(prefix + '-result')).scrollIntoView({ block: 'nearest' });
        }
      });
    }

    // Back to the screen's own address, so that the same link opens its table again.
    function leaveLink() {
      if (linkedId && webui.outputIdOfHash(options.kind) === linkedId) {
        window.history.replaceState(window.history.state, '', webui.outputHash(options.kind));
      }
      linkedId = '';
      isLinkedMissing = false;
    }

    // ------------------------------------------------------------ a change of the shown table

    // Reads the list and then the shown table, if it changed.
    function reread() {
      return refresh().then(function () {
        return reading ? reading.ended : null;
      });
    }

    function hasChange(row, place, change) {
      var corrected = options.hasColumns ? (row.corrected || {})[place.column] : row.corrected;
      return corrected === (change.restore ? undefined : change.value);
    }

    // Posts a change of the drawn table with the revision the user sees, not that of the list, which can be newer. change:
    // {path, body, doneText, savedText, both sentences; take(table, reply), which puts the change into the drawn table and
    // returns the detail line; hasChange(table)}; optional changedText, the error when another change came first.
    // Promises the sentence to announce, '' when the table was drawn again or is gone instead.
    function sendChange(change) {
      var item = drawn.item;
      var before = item.output;
      var sentRevision = drawn.revision;
      webui.setAlertText(actionError, '');
      return webui.api.post(change.path, Object.assign({ revision: sentRevision }, change.body)).then(function (reply) {
        item.output = reply.output;
        if (drawn && drawn.item === item) {
          byId(prefix + '-result-detail').textContent = change.take(drawn.table, reply);
          drawn.version = versionOf(item);
          drawn.revision = revisionOf(item.output);
        }
        replaceOutputs([reply.output]);
        if (reply.keep_limit_reached) {
          webui.setAlertText(actionError, change.savedText + ', but this table is not protected: all ' + maxKeptByUser +
            ' places for kept tables are taken. Turn off Keep on others, then press Keep here.');
        }
        return change.doneText + (!before.kept_by_user && reply.output.kept_by_user ? ' This table is now marked Keep.' : '');
      }, function (error) {
        if (error.status === 404) {
          return reread().then(function () {
            showGone();
            return '';
          });
        }
        if (error.code !== 'table_changed') {
          throw error;
        }
        return reread().then(function () {
          var isShown = drawn !== null && drawn.item === item;
          if (isShown && drawn.revision === sentRevision) {
            // The table could not be read again.
            throw error;
          }
          // An earlier try whose answer was lost had arrived.
          if (isShown && change.hasChange(drawn.table)) {
            webui.setAlertText(actionError, '');
            return change.doneText;
          }
          if (change.changedText) {
            throw new Error(change.changedText);
          }
          return '';
        });
      });
    }

    function correctCell(place, change) {
      return sendChange({
        path: '/api/saved-tables/' + options.kind + '/' + encodeURIComponent(drawn.item.output.id) + '/cell',
        body: Object.assign({ row: place.row }, options.hasColumns ? { column: place.column } : {}, change),
        doneText: change.restore ? "The model's answer is back." : 'The correction was saved.',
        savedText: 'The correction was saved',
        take: function (table, reply) {
          table.rows[place.row] = reply.row;
          return options.drawRow(table, place.row);
        },
        hasChange: function (table) { return hasChange(table.rows[place.row], place, change); }
      });
    }

    // The table is gone, with its open field; another one shows, if there is one.
    function showGone() {
      webui.setAlertText(actionError, goneText);
      if (document.activeElement === document.body && options.isShown()) {
        (items.length > 0 ? select : byId(prefix + '-heading')).focus();
      }
    }

    // ------------------------------------------------------------ Save CSV, Save as Excel, Rename, Keep, Delete

    // isFromResults: also quiet, because Results announces the saves of all ticked results once.
    function saveCsv(table, output, isFromResults) {
      webui.csvFile.save(webui.csvFile.linesOf(options.savedRows(table, output, isFromResults)),
        fileName(output, isFromResults, '.csv'), isFromResults);
    }

    // The button looks and reads as disabled, but keeps the focus.
    function setSavingExcel(isSaving) {
      isSavingExcel = isSaving;
      saveExcelButton.classList.toggle('disabled', isSaving);
      saveExcelButton.setAttribute('aria-disabled', String(isSaving));
    }

    function saveExcel() {
      var item = drawn.item;
      if (isSavingExcel) {
        return;
      }
      setSavingExcel(true);
      webui.setAlertText(actionError, '');
      webui.xlsxWrite.save(options.savedRows(drawn.table, item.output, false), fileName(item.output, false, '.xlsx')).then(function () {
        item.isSavedAsFile = true;
        options.onChange();
      }, function (error) {
        if (item === current) {
          webui.setAlertText(actionError, error.message);
        } else {
          webui.announce(error.message);
        }
      }).then(function () {
        setSavingExcel(false);
      });
    }

    function fileName(output, isFromResults, extension) {
      var name = options.csvName(output, isFromResults);
      return (output ? taskScreen.savedBase(output, name) : name) + extension;
    }

    // Opens the screen targetPrefix with the drawn table as a file, without the apostrophes of a CSV file; returns why not, or ''.
    function useIn(targetPrefix) {
      webui.setAlertText(actionError, '');
      // Also one on its way to the server: the drawn table does not have it yet.
      if (cells.isChanged()) {
        cells.askToFinish();
        return '';
      }
      // Another table was chosen while the menu was open.
      if (useInButton.disabled) {
        return '';
      }
      var output = drawn.item.output;
      var rows = options.savedRows(drawn.table, output, false);
      var target = webui.fileTargets[targetPrefix];
      var refusal = rows.length < 2 ? 'This table has no rows to use.' : target.busyText();
      if (!refusal) {
        var file = new File([webui.csvFile.tsvOf(rows)], fileName(output, false, '.tsv'), { type: 'text/tab-separated-values' });
        var name = (output && output.name_by_user) || options.csvName(output, false);
        // The screens take the text after the last dot off the name of a file they save.
        file.shownName = name.indexOf('.') < 0 ? name : name + '.tsv';
        webui.openScreen(targetPrefix, function () { target.choose(file); });
      }
      return refusal;
    }

    function saveName(outputId, name) {
      webui.setAlertText(actionError, '');
      return taskScreen.requestName(options.kind, outputId, name).then(function (reply) {
        var item = findItem(outputId);
        var keptText = taskScreen.newlyKeptText(item && item.output, reply.output);
        replaceOutputs([reply.output]);
        if (reply.keep_limit_reached) {
          showActionError(outputId, taskScreen.keepLimitText('The name', maxKeptByUser));
        }
        return taskScreen.renamedText(reply.output) + keptText;
      }, function (error) {
        if (error.status === 404) {
          refresh();
          throw new Error(goneText);
        }
        throw error;
      });
    }

    // The reason of a failed request; only spoken when another table shows by now.
    function showActionError(outputId, text, code) {
      if (current && current.output && current.output.id === outputId) {
        webui.setAlertText(actionError, text, code);
      } else {
        webui.announce(text);
      }
    }

    function toggleKept() {
      var output = current.output;
      if (keepSendingIds[output.id]) {
        return;
      }
      keepSendingIds[output.id] = true;
      webui.setAlertText(actionError, '');
      taskScreen.requestKeep(options.kind, output.id, !output.kept_by_user).then(function (changed) {
        replaceOutputs([changed]);
        webui.announce(changed.kept_by_user ? 'Kept.' : 'No longer kept.');
      }, function (error) {
        showActionError(output.id, 'Keep was not changed. ' + (error.status === 404 ? goneText : error.message), error.code);
        if (error.status === 404) {
          refresh();
        }
      }).then(function () {
        delete keepSendingIds[output.id];
      });
    }

    function deletionQuestion(output) {
      return taskScreen.deletionQuestion(output, 'Delete this ' + noun + '?', options.deleteText(output));
    }

    function deleteCurrent() {
      var output = current.output;
      webui.confirm(deletionQuestion(output)).then(function (isAccepted) {
        if (!isAccepted) {
          removeButton.focus();
          return null;
        }
        webui.setAlertText(actionError, '');
        return taskScreen.requestDeletion(options.kind, output).then(function () {
          var isFocusFree = document.activeElement === document.body || document.activeElement === removeButton;
          forgetOutputs([output]);
          if (isFocusFree && options.isShown()) {
            (items.length > 0 ? select : byId(prefix + '-heading')).focus();
          }
          webui.announce('Deleted.');
        }, function (error) {
          showActionError(output.id, 'The ' + noun + ' was not deleted. ' + error.message, error.code);
        });
      });
    }

    // ------------------------------------------------------------ drawing

    function dateText(createdMs) {
      return new Date(createdMs).toLocaleString('en-US', { dateStyle: 'medium', timeStyle: 'short' });
    }

    // An unchanged list keeps its elements, so an open one stays open.
    function renderSelect() {
      var texts = items.map(function (item) {
        return [item.key, (item.output ? '' : 'Not saved · ') + taskScreen.excerpt(nameOf(item), 60) + ' · ' +
          dateText(item.createdMs)];
      });
      if (JSON.stringify(texts) !== shownOptions) {
        shownOptions = JSON.stringify(texts);
        select.replaceChildren.apply(select, texts.map(function (text) {
          return new Option(text[1], text[0]);
        }));
      }
      select.value = current ? current.key : '';
      byId(prefix + '-saved-box').hidden = items.length === 0;
    }

    function noteText(item) {
      return item.output ? 'Saved on the server. The newest ' + maxKept + ' ' + noun + 's are kept; Keep protects a ' + noun + '.'
        : item.reason + (item.isSavedAsFile ? ' You saved it as a file.' : ' Save the ' + noun + ' as a file before you close the page.');
    }

    // isTableHidden: the screen shows something else in its place.
    function render(isTableHidden) {
      var item = drawn && items.indexOf(drawn.item) >= 0 ? drawn.item : null;
      renderSelect();
      webui.setTextIfChanged(linkNotice, !linkedId ? '' : isLinkedMissing ? goneText
        : options.isBusy() ? 'Wait until the running task ends, then open this ' + noun + ' again.' : '');
      byId(prefix + '-result-body').hidden = !item || Boolean(isTableHidden);
      if (item) {
        webui.setTextIfChanged(byId(prefix + '-result-heading'),
          (item.output && item.output.name_by_user) || options.heading(item === items[0]));
        webui.setTextIfChanged(byId(prefix + '-keep-note'), noteText(item));
        taskScreen.renderKeepButton(keepButton, item.output);
        [nameForm.button, keepButton, removeButton].forEach(function (button) {
          button.hidden = !item.output;
        });
        // The buttons act on the chosen table, which is still on its way.
        [saveButton, saveExcelButton, useInButton, reuseButton, nameForm.button, keepButton, removeButton].filter(Boolean).forEach(function (button) {
          button.disabled = item !== current;
        });
        if (options.renderButtons) {
          options.renderButtons(item !== current);
        }
        if (options.cell) {
          byId(prefix + '-correct-note').hidden = !item.output;
        }
        // The table may have been hidden when it was drawn.
        cells.updateTabStop();
      }
    }

    // ------------------------------------------------------------ start

    function wire() {
      keepButton.id = prefix + '-keep';
      removeButton.before(keepButton);
      nameForm = taskScreen.createNameForm(prefix, keepButton, {
        start: function () {
          nameForm.open(current.output, options.automaticName(current.output.info || {}, current.output));
        },
        save: saveName,
        onLateError: function (outputId, error) {
          showActionError(outputId, 'The name was not saved. ' + error.message, error.code);
        }
      });
      removeButton.closest('.result-actions').after(actionError);
      linkNotice.classList.add('mb-3');
      byId(prefix + '-result').before(linkNotice);
      keepButton.addEventListener('click', toggleKept);
      removeButton.addEventListener('click', deleteCurrent);
      saveButton.addEventListener('click', function () {
        webui.setAlertText(actionError, '');
        saveCsv(drawn.table, drawn.item.output, false);
        drawn.item.isSavedAsFile = true;
        options.onChange();
      });
      saveExcelButton.addEventListener('click', saveExcel);
      if (!options.hasNoUseIn) {
        saveExcelButton.after(webui.fileChoice.createUseInMenu('tpl-use-table-in', prefix, useIn, function (toggle, text) {
          webui.setAlertText(actionError, text);
        }));
        useInButton = byId(prefix + '-use-in');
      }
      if (reuseButton) {
        reuseButton.addEventListener('click', function () {
          options.reuse(drawn.table, reuseButton);
        });
      }
      select.addEventListener('change', function () {
        if (cells.hasUnsentChange()) {
          select.value = current.key;
          cells.askToFinish();
          return;
        }
        leaveLink();
        isChosen = true;
        setCurrent(items.find(function (item) {
          return item.key === select.value;
        }), true);
        options.onChange();
      });
    }

    // The screen calls it once, before it subscribes to the jobs itself.
    function start() {
      webui.jobs.subscribe(function (store, changes) {
        readUnsaved();
        // Also a job of another tab.
        if (changes.some(function (change) {
          return change.job.kind === options.kind && !webui.isActiveJob(change.job);
        })) {
          refresh();
        }
      });
      webui.connection.subscribe(function (isLost) {
        if (!isLost) {
          refresh();
        }
      });
      document.addEventListener('webui:route', openAddress);
      webui.askBeforeUnload(function () {
        return cells.isChanged() || items.some(function (item) {
          return !item.output && item.table && !item.isSavedAsFile;
        });
      });
      // The first webui:route came before this script; the list's reply opens the table.
      linkedId = webui.outputIdOfHash(options.kind);
      taskScreen.resultLists.push({
        kind: options.kind,
        outputs: outputs,
        firstRead: refresh(),
        resultName: resultName,
        thumbnailUrl: function () {
          return '';
        },
        fileName: function (output) { return fileName(output, true, '.csv'); },
        saveFile: function (output) {
          return webui.api.get(output.url).then(function (table) {
            saveCsv(table, output, true);
          });
        },
        deletionQuestion: deletionQuestion,
        requestDeletion: function (output) {
          return taskScreen.requestDeletion(options.kind, output);
        },
        requestKeep: function (outputId, isKept) {
          return taskScreen.requestKeep(options.kind, outputId, isKept);
        },
        forgetOutputs: forgetOutputs,
        replaceOutputs: replaceOutputs
      });
    }

    wire();
    return {
      start: start,
      render: render,
      updateTabStop: cells.updateTabStop,
      refresh: refresh,
      add: add,
      showJob: showJob,
      sendChange: sendChange,
      showOutput: function (output) {
        choose(findItem(output.id));
      },
      onRestart: onRestart,
      hasTables: function () {
        return items.length > 0;
      },
      hasTableOfJob: function (jobId) {
        return itemOfJob(jobId) !== null;
      },
      // The table of the job is to be shown but not read yet.
      isWaitingForJob: function (jobId) {
        return current !== null && current.jobId === jobId && !isCurrentDrawn() && current.failedVersion !== versionOf(current);
      },
      // The table that draw got last, and its output, null when the server did not save it.
      drawnTable: function () {
        return drawn && drawn.table;
      },
      drawnOutput: function () {
        return drawn && drawn.item.output;
      },
      problem: function () {
        return problem;
      }
    };
  }

  webui.keptTable = { create: create };
})();
