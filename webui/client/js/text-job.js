/*
 * text-job.js -- a screen that sends a list of texts to a chat model as one job (table-job.js) and shows the table the
 * job makes (webui.textJob). Used by Sort Texts and Make a Table from Texts. See docs/CLIENT.md "Text job".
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

  // The rows to save of a table with a source: the columns and rows of the file, then newNames with newCells(row), the cells
  // for a row of the table. They are empty for a row of the file without a text or after the end of a stopped job.
  function sourceSavedRows(table, newNames, newCells) {
    var csvTable = webui.csvTable;
    var fileCell = csvTable.fileCellMaker(table.source.rows);
    var source = table.source;
    var taken = new Set(source.columns.map(function (name) { return name.trim(); }));
    var names = source.columns.concat(newNames.map(function (name) {
      var unique = csvTable.uniqueName(name, taken);
      taken.add(unique);
      return unique;
    }));
    var rowOfSource = new Map(table.rows.map(function (row, rowPos) { return [source.text_rows[rowPos], row]; }));
    var noCells = newNames.map(function () { return webui.csvFile.plainCell(''); });
    return [names.map(webui.csvFile.textCell)].concat(source.rows.map(function (cells, sourcePos) {
      var row = rowOfSource.get(sourcePos);
      return cells.map(fileCell).concat(row ? newCells(row) : noCells);
    }));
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

  // The screen #screen-<prefix> on webui.tableJob. options: jobKind; path; words, those of tableJob and doneWord,
  // smallerHint, afterDownload; settings() to send beside the model and the texts; settingsProblem(limits), a sentence or
  // ''; onLimits(limits); savedRows(table); csvName; draw, drawRow, cell, hasColumns and reuse of webui.keptTable.
  // Optional: onRender and onLostRun of tableJob.
  function create(prefix, options) {
    var words = options.words;
    var sentModelId = '';
    var textList = webui.textList.create(prefix, { screen: byId('screen-' + prefix), onChange: renderForm, doneWord: words.doneWord,
      smallerHint: words.smallerHint });
    var job = webui.tableJob.create(prefix, {
      jobKind: options.jobKind,
      path: options.path,
      words: words,
      onLimits: options.onLimits,
      problem: function (limits) {
        return modelProblem() || (limits ? textList.problem(limits) || options.settingsProblem(limits) : '');
      },
      request: function () {
        var entry = webui.checkpoints.selected('chat');
        return webui.checkpoints.confirmMemory(entry).then(function (isAccepted) {
          sentModelId = entry.id;
          return isAccepted ? listRequest(entry.id) : null;
        });
      },
      onSent: function () { webui.checkpoints.noteUsed('chat', sentModelId); },
      hasRows: function (shownJob) { return ((shownJob.result || {}).row_count || 0) > 0; },
      loadingText: function (shownJob) {
        return shownJob.state === 'running' && shownJob.result.stage !== 'generating'
          ? 'Loading ' + shownJob.result.checkpoint.name : '';
      },
      stoppedText: function (shownJob) {
        return 'Stopped after ' + shownJob.result.row_count.toLocaleString('en-US') + ' of ' +
          count(shownJob.result.text_count, 'text') + '.';
      },
      doneText: function (shownJob) { return count(shownJob.result.text_count, 'text') + ' ' + words.doneWord + '.'; },
      isOutputOfRun: function (output, run) { return output.info.text_count === run.result.text_count; },
      isWhole: function (output) { return output.info.row_count === output.info.text_count; },
      onRender: options.onRender,
      onLostRun: options.onLostRun,
      keptTable: {
        automaticName: function (info) { return countText(info.row_count, info.text_count); },
        draw: function (table, canCorrect, isReread) {
          renderSourceNote(table.source);
          return options.draw(table, canCorrect, isReread);
        },
        drawRow: options.drawRow,
        cell: options.cell,
        hasColumns: options.hasColumns,
        reuse: options.reuse,
        savedRows: options.savedRows,
        csvName: function () { return options.csvName; },
        deleteText: function (output) {
          return (output.info.source_columns ? 'The table, its texts and the other columns of the file' : 'The table and its texts') +
            ' are deleted from the server.';
        },
        readUnsaved: function (jobId) { return webui.api.get(options.path + '/' + jobId); }
      }
    });

    function listRequest(modelId) {
      var source = textList.source();
      return webui.tableJob.sizedRequest(options.path, Object.assign({ model: modelId, texts: textList.texts() },
        options.settings(), source ? { source: source } : {}), job.limits().max_body_bytes, function (maxText) {
        return source ? "The list and the file's other columns are larger than " + maxText +
          '. Turn off Keep the other columns, then try again.' : 'The list is larger than ' + maxText + '. ' + words.smallerHint;
      });
    }

    function renderSourceNote(source) {
      var note = byId(prefix + '-source-note');
      var otherCount = source ? source.columns.length - 1 : 0;
      note.hidden = !source;
      note.textContent = !source ? '' : 'The saved file also has the ' + (otherCount === 1 ? 'other column' : otherCount + ' other columns') +
        ' of your file. Rows without a text, or after a Stop, have empty cells in the new columns.';
    }

    function modelProblem() {
      var store = webui.checkpoints;
      if (!store.reply) {
        return 'Reading the list of models…';
      }
      return store.selected('chat') ? '' : store.availability('chat').state === 'downloading'
        ? words.afterDownload : 'Download a chat model first.';
    }

    function renderForm() {
      job.renderForm();
    }

    function renderModels() {
      var store = webui.checkpoints;
      byId(prefix + '-no-model').hidden = !store.reply || store.onDisk('chat').length > 0;
      renderForm();
    }

    return {
      keptTable: {
        drawnTable: job.keptTable.drawnTable,
        hasTableOfJob: job.keptTable.hasTableOfJob,
        updateTabStop: job.keptTable.updateTabStop,
        // Keeps and shows rows that only this page has.
        addOnlyHere: function (table) { job.keptTable.add(table, ONLY_HERE_NOTE); }
      },
      render: job.render,
      renderForm: renderForm,
      // Shows the screen and follows the program; the owner calls it once, when its own fields are there.
      start: function () {
        textList.update();
        job.acceptTables(textList.takeFiles);
        job.start();
        webui.checkpoints.subscribe(renderModels);
      }
    };
  }

  webui.textJob = { create: create, createEntries: createEntries, countText: countText, sourceSavedRows: sourceSavedRows };
})();
