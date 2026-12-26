// The Make a Table from Texts screen: a chat model fills one row of the user's columns per text
// (POST /api/text-tables). webui.textJob sends the texts, follows the job and shows the saved tables; this script has the
// columns, the rows while the job runs and the CSV file. All texts are inserted as text. See docs/CLIENT.md.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var textCell = webui.csvFile.textCell;
  var plainCell = webui.csvFile.plainCell;

  var PATH = '/api/text-tables';
  var EMPTY_CELL = '–';
  var PROBLEM_TEXTS = { too_long: 'Too long for this model', cut_off: 'The answer was cut off' };
  var OTHER_PROBLEM_TEXT = 'No usable answer';

  var screen = byId('screen-text-table');
  var columnList = byId('text-table-columns');
  var resultTable = byId('text-table-rows');
  var resultBox = byId('text-table-box');
  var liveSection = byId('text-table-live');
  var liveTable = byId('text-table-live-rows');
  var liveBox = byId('text-table-live-box');

  var columnLimits = { max_columns: 20 };   // until GET /api/text-tables is answered
  // The rows of the running job: {jobId, reply, isReading, isRefused}. They stay until the finished table is shown.
  var live = null;
  var job = webui.textJob.create('text-table', {
    jobKind: 'text_table',
    path: PATH,
    words: {
      doneWord: 'put in the table',
      smallerHint: 'Make a table of fewer texts.',
      afterDownload: 'Make table turns on when the download finishes.',
      lost: 'The program was restarted before the end. Make the table again.',
      notDone: 'The table was not made.',
      partlyDone: 'The table was not finished.',
      heading: 'Table from texts',
      headingBefore: 'Table from before'
    },
    settings: function () { return { columns: readColumns() }; },
    settingsProblem: columnsProblem,
    onLimits: function (limits) {
      columnLimits = limits;
      columns.render();
    },
    draw: drawTable,
    drawRow: drawRow,
    cell: columnCell,
    hasColumns: true,
    reuse: reuseColumns,
    savedRows: savedRows,
    csvName: 'table-from-texts',
    onRender: renderLive,
    onLostRun: endLostRun
  });
  var columns = webui.textJob.createEntries({
    list: columnList,
    templateId: 'tpl-table-column',
    noun: 'columns',
    addButton: byId('text-table-add-column'),
    min: function () { return 1; },
    max: function () { return columnLimits.max_columns; },
    mostText: function (most) { return 'A table can have up to ' + most + ' columns.'; },
    label: labelColumn,
    onChange: function () { job.renderForm(); }
  });

  // ---------------------------------------------------------------- the columns

  function part(row, name) {
    return row.querySelector('[data-part="' + name + '"]');
  }

  // As the server reads them: {name, type}, and choices for that type only.
  function readColumns() {
    return columns.rows().map(function (row) {
      var column = { name: part(row, 'name').value.trim(), type: part(row, 'type').value };
      if (column.type === 'choice') {
        column.choices = part(row, 'choices').value.split('\n').map(function (choice) {
          return choice.trim();
        }).filter(Boolean);
      }
      return column;
    });
  }

  function labelColumn(row, number) {
    part(row, 'name').setAttribute('aria-label', 'Name of column ' + number);
    part(row, 'type').setAttribute('aria-label', 'Type of column ' + number);
    part(row, 'choices').setAttribute('aria-label', 'Choices of column ' + number + ', one per line');
    row.querySelector('[data-action="remove"]').setAttribute('aria-label', 'Remove column ' + number);
  }

  function renderColumnTypes() {
    columns.rows().forEach(function (row) {
      part(row, 'number-hint').hidden = part(row, 'type').value !== 'number';
      part(row, 'choices').hidden = part(row, 'type').value !== 'choice';
    });
  }

  function reuseColumns(table, opener) {
    columns.reuse(table.columns, readColumns().filter(function (column) {
      return column.name || (column.choices || []).length > 0;
    }), function (row, column) {
      part(row, 'name').value = column.name;
      part(row, 'type').value = column.type;
      part(row, 'choices').value = (column.choices || []).join('\n');
    }, opener).then(renderColumnTypes);
  }

  function isTooLong(name, limits) {
    return new window.TextEncoder().encode(name).length > limits.max_name_bytes;
  }

  // The first of names that an earlier one repeats, upper and lower case being the same; '' without one.
  function repeatedName(names) {
    var keys = names.map(function (name) { return name.toLowerCase(); });
    return names.filter(function (name, namePos) { return keys.indexOf(keys[namePos]) < namePos; })[0] || '';
  }

  function choicesProblem(column, limits) {
    var tooLong = column.choices.filter(function (choice) { return isTooLong(choice, limits); })[0];
    var repeated = repeatedName(column.choices);
    if (column.choices.length < limits.min_choices || column.choices.length > limits.max_choices) {
      return 'Enter ' + limits.min_choices + ' to ' + limits.max_choices + ' choices for "' + column.name + '", one per line.';
    }
    return tooLong ? 'The choice "' + Array.from(tooLong).slice(0, 30).join('') + '…" of "' + column.name + '" is too long. Shorten it.'
      : repeated ? '"' + column.name + '" has the choice "' + repeated + '" twice. Remove one.' : '';
  }

  function columnsProblem(limits) {
    var named = readColumns();
    for (var columnPos = 0; columnPos < named.length; columnPos++) {
      var column = named[columnPos];
      if (!column.name) {
        return 'Column ' + (columnPos + 1) + ' has no name. Type one' + (named.length > 1 ? ', or remove the column.' : '.');
      }
      if (isTooLong(column.name, limits)) {
        return 'The name of column ' + (columnPos + 1) + ' is too long. Shorten it.';
      }
      if (repeatedName(named.slice(0, columnPos + 1).map(function (other) { return other.name; }))) {
        return 'Two columns have the name "' + column.name + '". Give each column its own name.';
      }
      var problem = column.choices ? choicesProblem(column, limits) : '';
      if (problem) {
        return problem;
      }
    }
    return '';
  }

  // ---------------------------------------------------------------- the rows

  // The text of a cell, '' for an empty one.
  function valueText(value) {
    return value === null ? '' : typeof value === 'number' ? webui.cellEdit.numberText(value)
      : typeof value === 'boolean' ? (value ? 'Yes' : 'No') : value;
  }

  function isCorrected(row, columnPos) {
    return row.corrected !== undefined && row.corrected[columnPos] !== undefined;
  }

  // What the cell shows: the user's value, else the model's; null for an empty cell.
  function cellValue(row, columnPos) {
    return isCorrected(row, columnPos) ? row.corrected[columnPos] : row.problem ? null : row.values[columnPos];
  }

  // Gone once the user filled in every column.
  function problemText(row, tableColumns) {
    return row.problem && Object.keys(row.corrected || {}).length < tableColumns.length
      ? PROBLEM_TEXTS[row.problem] || OTHER_PROBLEM_TEXT : '';
  }

  function addCell(row, tagName, text, isNumber) {
    var cell = document.createElement(tagName);
    cell.textContent = text;
    cell.classList.toggle('text-end', Boolean(isNumber));
    row.appendChild(cell);
    return cell;
  }

  function tableRow(row, rowPos, tableColumns, canCorrect) {
    var element = document.createElement('tr');
    var textCell = addCell(element, 'td', row.text);
    var problem = problemText(row, tableColumns);
    element.dataset.row = rowPos;
    if (problem) {
      var line = document.createElement('div');
      line.className = 'is-problem';
      line.textContent = problem;
      textCell.appendChild(line);
    }
    tableColumns.forEach(function (column, columnPos) {
      var text = valueText(cellValue(row, columnPos)) || EMPTY_CELL;
      var cell = addCell(element, 'td', canCorrect ? '' : text, column.type === 'number');
      if (canCorrect) {
        cell.appendChild(webui.cellEdit.createButton(text, columnPos, isCorrected(row, columnPos)));
      }
    });
    return element;
  }

  function columnCell(table, rowPos, columnPos) {
    var row = table.rows[rowPos];
    var column = table.columns[columnPos];
    var isUsers = isCorrected(row, columnPos);
    var values = column.type === 'yes_no' ? [true, false] : column.choices || [];
    return {
      name: column.name,
      type: column.type === 'yes_no' ? 'choice' : column.type,
      choices: [{ text: EMPTY_CELL + ' (empty)', value: null }].concat(values.map(function (value) {
        return { text: valueText(value), value: value };
      })),
      value: cellValue(row, columnPos),
      isCorrected: isUsers,
      modelText: row.problem ? PROBLEM_TEXTS[row.problem] || OTHER_PROBLEM_TEXT : valueText(row.values[columnPos]) || EMPTY_CELL,
      // The user can leave a cell of a text without an answer empty.
      canConfirm: Boolean(row.problem) && !isUsers
    };
  }

  // An empty table with the head of these columns.
  function startTable(table, tableColumns) {
    var head = document.createElement('tr');
    [{ name: 'Text' }].concat(tableColumns).forEach(function (column) {
      addCell(head, 'th', column.name, column.type === 'number').scope = 'col';
    });
    table.replaceChildren(document.createElement('thead'), document.createElement('tbody'));
    table.tHead.appendChild(head);
  }

  function addRows(table, rows, tableColumns, canCorrect) {
    table.tBodies[0].append.apply(table.tBodies[0], rows.map(function (row, rowPos) {
      return tableRow(row, rowPos, tableColumns, canCorrect);
    }));
  }

  function drawTable(table, canCorrect, isReread) {
    var top = isReread ? resultBox.scrollTop : 0;
    var left = isReread ? resultBox.scrollLeft : 0;
    startTable(resultTable, table.columns);
    addRows(resultTable, table.rows, table.columns, canCorrect);
    resultBox.scrollTo(left, top);
    return detailText(table);
  }

  function drawRow(table, rowPos) {
    resultTable.tBodies[0].rows[rowPos].replaceWith(tableRow(table.rows[rowPos], rowPos, table.columns, true));
    return detailText(table);
  }

  function detailText(table) {
    var problemCount = table.rows.filter(function (row) {
      return problemText(row, table.columns);
    }).length;
    return [
      webui.textJob.countText(table.rows.length, table.text_count),
      table.model.name, problemCount ? count(problemCount, 'text') + ' without an answer' : ''
    ].filter(Boolean).join(' · ');
  }

  // Excel would change the last digits of a longer whole number.
  function numberCell(value) {
    var text = valueText(value);
    return webui.csvFile.numberCell(text, Number.isInteger(value) && Math.abs(value) >= 1e15 ? text : value);
  }

  function savedRows(table) {
    var names = table.columns.map(function (column) { return column.name; }).concat('Problem', 'Corrected');
    function answerCells(row) {
      return table.columns.map(function (column, columnPos) {
        var value = cellValue(row, columnPos);
        return typeof value === 'string' ? textCell(value) : typeof value === 'number' ? numberCell(value) : plainCell(valueText(value));
      }).concat(plainCell(problemText(row, table.columns)), plainCell(row.corrected ? 'Yes' : 'No'));
    }
    return table.source ? webui.textJob.sourceSavedRows(table, names, answerCells)
      : [['Text'].concat(names).map(textCell)].concat(table.rows.map(function (row) {
        return [textCell(row.text)].concat(answerCells(row));
      }));
  }

  // ---------------------------------------------------------------- the rows while the job runs

  // Reads the rows this page does not have yet, one request at a time.
  function readLiveRows() {
    var reading = live;
    reading.isReading = true;
    webui.api.get(PATH + '/' + reading.jobId + '?from=' + (reading.reply ? reading.reply.rows.length : 0)).then(function (reply) {
      reading.isReading = false;
      // A newer job or a restart took the place of this one.
      if (reading !== live) {
        return;
      }
      if (live.reply) {
        live.reply.rows = live.reply.rows.concat(reply.rows);
      } else {
        live.reply = reply;
        startTable(liveTable, reply.columns);
        liveBox.scrollTo(0, 0);
      }
      addRows(liveTable, reply.rows, reply.columns, false);
      job.render();
    }, function (error) {
      reading.isReading = false;
      // Without contact the next update of the jobs asks again.
      reading.isRefused = !error.isConnectionError;
    });
  }

  // The shown table takes the place of the live rows where the user had scrolled to.
  function hideLiveRows() {
    var top = liveBox.scrollTop;
    var left = liveBox.scrollLeft;
    var hadFocus = document.activeElement === liveBox;
    var wasShown = !liveSection.hidden;
    live = null;
    liveSection.hidden = true;
    byId('text-table-result-body').hidden = !job.keptTable.drawnTable();
    if (wasShown) {
      resultBox.scrollTo(left, top);
      if (hadFocus) {
        resultBox.focus({ preventScroll: true });
      }
    }
  }

  // Returns whether the live rows stand in the place of the saved table.
  function renderLive(newestJob, isRunning, isWaiting) {
    if (isRunning && !(live && live.jobId === newestJob.id)) {
      live = { jobId: newestJob.id, reply: null, isReading: false, isRefused: false };
    }
    if (live && !isRunning && !(isWaiting && live.reply)) {
      if (live.reply && !job.keptTable.hasTableOfJob(live.jobId)) {
        // The server has no table of this run any more.
        job.keptTable.addOnlyHere(live.reply);
      }
      hideLiveRows();
    }
    if (!live) {
      return false;
    }
    if (isRunning && !screen.hidden && !live.isReading && !live.isRefused &&
        newestJob.result.row_count > (live.reply ? live.reply.rows.length : 0)) {
      readLiveRows();
    }
    liveSection.hidden = !live.reply;
    return !isRunning;
  }

  // After a restart in the middle of a run that saved no table only this page still has its rows.
  function endLostRun(isSaved) {
    var hasRows = Boolean(live && live.reply);
    if (hasRows && !isSaved) {
      job.keptTable.addOnlyHere(live.reply);
    }
    hideLiveRows();
    return hasRows;
  }

  columnList.addEventListener('input', function () {
    renderColumnTypes();
    job.renderForm();
  });

  columns.add();
  columns.render();
  job.start();
})();
