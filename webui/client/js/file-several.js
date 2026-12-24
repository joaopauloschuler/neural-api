/*
 * file-several.js -- a list of 2 to 20 files chosen at once: the rows under the drop area, and the
 * entries from which the task screen (taskscreen.js, a named run) uploads and starts them one after
 * another. picture-several.js says what the list needs to know about pictures, transcribe.js about sounds. See docs/CLIENT.md
 * "Picture screens".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var MAX_FILES = 20;

  // config: the screen's prefix, words, busyText(), onOpen() and onChange(), and what differs between kinds of
  // files: noun, nouns, readRow, problemText, detailText, makeBody, ... See the table in docs/CLIENT.md.
  function createFileSeveral(config) {
    var prefix = config.prefix;
    var block = byId(prefix + '-several');
    var list = byId(prefix + '-several-list');
    var submitButton = byId(prefix + '-submit');
    var chooseButton = byId(prefix + '-choose');
    // {file, pos, name, sentName, isReading, problem, element} per file, and what readRow adds; pos: its place
    // in the choice; sentName: '' when the server would refuse the file's name.
    var rows = [];
    var chooseSerial = 0;
    var prepared = null;   // {body, entries}: the first body of the list and the entries of its run
    var isRefusalForBusy = false;

    // ------------------------------------------------------------ the list

    // "3 images".
    function countText(count) {
      return count + ' ' + (count === 1 ? config.noun : config.nouns);
    }

    // The refusal of a row that was read, by what the kind knows now; '' when it can go.
    function problemText(row) {
      return row.isReading || row.problem ? row.problem : config.problemText(row);
    }

    function isSendable(row) {
      return !row.isReading && !problemText(row);
    }

    function detailText(row) {
      return row.isReading ? 'Reading the ' + config.noun + '…' : problemText(row) || config.detailText(row);
    }

    // The label counts the files that can go, also those still being read.
    function render() {
      var goodCount = rows.filter(function (row) {
        return !problemText(row);
      }).length;
      block.hidden = rows.length === 0;
      webui.setTextIfChanged(byId(prefix + '-several-heading'), countText(rows.length));
      webui.setTextIfChanged(webui.field(submitButton, 'label'),
        goodCount ? (config.words.severalLabel || config.words.submitLabel) + ' ' + countText(goodCount) : config.words.submitLabel);
      rows.forEach(function (row) {
        row.element.setAttribute('data-state', problemText(row) ? 'refused' : 'chosen');
        webui.fillFields(row.element, { name: row.name, detail: detailText(row) });
      });
      webui.placeRows(list, rows.map(function (row) {
        return row.element;
      }));
    }

    function setRows(newRows) {
      rows = newRows;
      render();
      config.onChange();
    }

    function clear() {
      chooseSerial += 1;
      setRows([]);
    }

    // Why a result sent here does not join the open list.
    function refuseOutput() {
      showRefusal('This ' + config.noun + ' was not added, because ' + countText(rows.length) + (rows.length === 1 ? ' is' : ' are') +
        ' already chosen. Clear the list first.');
    }

    function reason() {
      if (rows.some(function (row) { return row.isReading; })) {
        return 'Wait until the ' + config.nouns + ' have been read.';
      }
      var sendableRows = rows.filter(isSendable);
      if (sendableRows.length === 0) {
        return 'None of these ' + config.nouns + ' can be used. Choose other ' + config.nouns + '.';
      }
      return config.listProblem ? config.listProblem(sendableRows) : '';
    }

    function showRefusal(text, isForBusy) {
      isRefusalForBusy = isForBusy === true;
      webui.setAlertText(byId(prefix + '-several-refusal'), text);
    }

    // ------------------------------------------------------------ choosing

    async function readRow(row) {
      try {
        await config.readRow(row);
      } catch (error) {
        row.problem = error.message;
      }
      row.isReading = false;
    }

    async function readRows(ownRows, serial, wasChooseFocused) {
      for (var rowPos = 0; rowPos < ownRows.length; rowPos += 1) {
        await readRow(ownRows[rowPos]);
        if (serial !== chooseSerial) {
          return;
        }
        render();
      }
      config.onChange();
      // Another screen or mode may show by now.
      if (chooseButton.closest('[data-screen-state]').hidden) {
        return;
      }
      var refusedCount = rows.filter(problemText).length;
      webui.announce(countText(rows.length) + ' chosen.' + (refusedCount ? ' ' + refusedCount + ' cannot be used.' : ''));
      if (wasChooseFocused && !submitButton.disabled &&
          (document.activeElement === chooseButton || document.activeElement === document.body)) {
        submitButton.focus();
      }
    }

    function open(files) {
      var focused = document.activeElement;
      var wasChooseFocused = focused === chooseButton || focused === byId(prefix + '-choose-other');
      config.onOpen();
      if (wasChooseFocused) {
        chooseButton.focus();
      }
      chooseSerial += 1;
      setRows(files.map(function (file, filePos) {
        var sentName = webui.fileChoice.displayName(file.name);
        return { file: file, pos: filePos, name: sentName || config.noun.charAt(0).toUpperCase() + config.noun.slice(1) +
          ' ' + (filePos + 1), sentName: sentName, isReading: true, problem: '',
        element: webui.cloneTemplate('tpl-picture-several-row') };
      }));
      list.scrollTop = 0;
      readRows(rows, chooseSerial, wasChooseFocused);
    }

    // Whether these files cannot be taken now; the reason shows then.
    function refuses(files) {
      var busyText = config.busyText();
      if (busyText) {
        showRefusal(busyText, true);
        return true;
      }
      if (files.length > MAX_FILES) {
        showRefusal('Choose up to ' + MAX_FILES + ' ' + config.nouns + ' at once. You chose ' + files.length + '.');
        return true;
      }
      showRefusal('');
      return false;
    }

    // The files of one choice, drop or paste: true when they are taken or refused here;
    // one file is left to the single choice.
    function takeFiles(files) {
      if (refuses(files)) {
        return true;
      }
      if (files.length === 1) {
        clear();
        return false;
      }
      open(files);
      return true;
    }

    // ------------------------------------------------------------ sending

    // The kind reads and uploads the file at its turn: a promise of its request body with the fields of the run.
    async function makeBody(row, fields) {
      var problem = problemText(row);
      if (problem) {
        throw new Error(problem);
      }
      return config.makeBody(row, fields);
    }

    function removeRow(row) {
      setRows(rows.filter(function (other) {
        return other !== row;
      }));
    }

    // A busy program or a full run (isAboutRun) says nothing about the file, which can be sent again.
    function refuseRow(row, error) {
      row.problem = error.code === 'busy' || error.isAboutRun ? '' : error.message;
      setRows(rows);
    }

    // The file sends nothing more in the run of fields: what makeBody kept for its followers can go.
    function release(row, fields) {
      if (config.release) {
        config.release(row, fields);
      }
    }

    // The entry of a file in the run (taskscreen.js, isNamedRun). The first accepted file also takes the
    // refused ones off the list.
    function entryOf(row, rowPos, fields) {
      var serial = chooseSerial;
      var isReturned = false;
      // A stopped job, also a follower's, brings the file back to its place, once in a run and unless the
      // user chose other files meanwhile.
      function onStopped() {
        if (serial === chooseSerial && !isReturned) {
          isReturned = true;
          setRows(rows.concat(row).sort(function (first, second) {
            return first.pos - second.pos;
          }));
        }
      }
      function onUnsent() {
        release(row, fields);
      }
      var entry = { name: row.name, makeBody: function () {
        return makeBody(row, fields);
      }, followers: function () {
        var followers = config.followers ? config.followers(row, fields) : [];
        entry.name = row.firstJobName || row.name;
        return followers.map(function (follower) {
          return { name: follower.name, makeBody: follower.makeBody, onEnd: function () {}, onStopped: onStopped,
            onUnsent: onUnsent };
        });
      }, onEnd: function (error) {
        if (error) {
          release(row, fields);
          refuseRow(row, error);
          return;
        }
        if (rowPos === 0) {
          rows = rows.filter(isSendable);
        }
        removeRow(row);
      }, onStopped: onStopped, onUnsent: onUnsent };
      return entry;
    }

    // The body of the first file that can go; the others follow through batchBodies.
    // fields: the screen's own request fields, the same for every file of the run.
    async function firstBody(fields) {
      var sentRows = rows.filter(isSendable);
      var sendStatus = byId(prefix + '-send-status');
      showRefusal('');
      webui.setTextIfChanged(sendStatus, 'Sending the ' + config.noun + '…');
      try {
        var body = await makeBody(sentRows[0], fields);
        prepared = { body: body, entries: sentRows.map(function (row, rowPos) {
          return entryOf(row, rowPos, fields);
        }) };
        return body;
      } catch (error) {
        release(sentRows[0], fields);
        if (webui.pictureScreens.isRefusalForAll(error)) {
          throw error;
        }
        refuseRow(sentRows[0], error);
        throw new webui.ApiError(error.status, '"' + sentRows[0].name + '": ' + error.message, false, error.code);
      } finally {
        webui.setTextIfChanged(sendStatus, '');
      }
    }

    // The entries of the list for the body that firstBody made; any other body (Enlarge again) stays one job.
    function batchBodies(body) {
      var entries = prepared && prepared.body === body ? prepared.entries : [body];
      prepared = null;
      return entries;
    }

    byId(prefix + '-several-clear').addEventListener('click', function () {
      var busyText = config.busyText();
      showRefusal(busyText, true);
      if (busyText) {
        return;
      }
      clear();
      (config.focusAfterClear ? config.focusAfterClear() : chooseButton).focus();
    });
    webui.jobs.subscribe(function () {
      if (isRefusalForBusy && !config.busyText()) {
        showRefusal('');
      }
    });

    return {
      refuses: refuses,
      takeFiles: takeFiles,
      isOpen: function () {
        return rows.length > 0;
      },
      reason: reason,
      render: render,
      refuseOutput: refuseOutput,
      firstBody: firstBody,
      batchBodies: batchBodies
    };
  }

  webui.createFileSeveral = createFileSeveral;
})();
