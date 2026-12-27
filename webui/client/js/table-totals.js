/*
 * table-totals.js -- the Totals of a Table screen (no model from Models): a CSV or Excel file (table-file.js), the column with
 * the categories or dates, and a job that counts the rows or adds up or averages a column for each value, day, month or year
 * (POST /api/table-totals). webui.tableJob follows the job and shows the saved tables. All texts of the file are inserted
 * as text. See docs/CLIENT.md "Totals of a Table".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var excerpt = webui.taskScreen.excerpt;
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/table-totals';
  var ROWS_PER_STEP = 100;
  var MAX_SHOWN_CHARS = 200;
  // The server cuts its examples to 40 characters without a sign.
  var EXAMPLE_CHARS = 39;
  // Enough rows to suggest the columns.
  var SAMPLE_ROWS = 1000;
  var MAX_CATEGORIES = 200;
  var NO_COLUMN = -1;
  var UNITS = { value: 'group', day: 'day', month: 'month', year: 'year' };

  var screen = byId('screen-table-totals');
  var bySelect = byId('table-totals-by');
  var measureSelect = byId('table-totals-measure');
  var valueSelect = byId('table-totals-value');
  var markSelect = byId('table-totals-decimal');
  var datesBox = byId('table-totals-dates');
  var rowBody = byId('table-totals-rows');
  var moreButton = byId('table-totals-more');

  var optionsTable = null;    // the table whose names valueSelect has
  var isValueByUser = false;
  var userMarks = {};         // the decimal mark that the user chose for a column, by its position
  // The column with the categories or dates: {table, columnPos, cells, readings of csvTable.dateReadingsOf, keysOf(by), the keys
  // of the rows in each reading, answer, the readings the user chose, null before}.
  var group = null;
  // The column with the numbers: {cells, decimal of csvTable.decimalOf, mark, hasNumber in a row of a group, longRow, -1 for none};
  // null when it is not used.
  var numbers = null;
  var question = null;        // questionOf the chosen period, null when the dates are clear
  var shownQuestion = '';
  var shownTable = null;

  var file = webui.tableFile.create('table-totals', {
    words: { item: 'cell', column: 'column', purpose: 'used' },
    dropScreen: screen,
    limits: function () { return job.limits(); },
    onReading: function () { job.renderForm(); },
    onChange: chooseColumns
  });
  var job = webui.tableJob.create('table-totals', {
    jobKind: 'table_totals',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The totals were not made.',
      partlyDone: 'The totals were not made.',
      heading: 'Totals',
      headingBefore: 'Totals from before'
    },
    problem: formProblem,
    onLimits: function () {
      if (file.hasFile()) {
        onChoice();
      }
    },
    request: totalsRequest,
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    loadingText: function (shownJob) { return shownJob.state === 'running' && !shownJob.detail ? 'Preparing the table…' : ''; },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return foundText(shownJob.result.output); },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      automaticName: function (info, output) {
        return [excerpt(info.preview, 60), outputSource(output).name].filter(Boolean).join(' · ') || 'Totals';
      },
      draw: drawTable,
      savedRows: savedRows,
      csvName: function (output) {
        var name = outputSource(output).name;
        return name ? webui.taskScreen.baseName(name) + '-totals' : 'totals';
      },
      deleteText: function () { return 'The table with the totals is deleted from the server.'; }
    }
  });

  // ---------------------------------------------------------------- the columns

  // The server keeps other spaces than " " at the ends of a cell.
  function cellsOf(table, columnPos) {
    return table.rows.map(function (row) { return row[columnPos].trim(); });
  }

  // For the first columns to suggest: how the cells at the start of the file look.
  function describeSample(table) {
    var rows = table.rows.slice(0, SAMPLE_ROWS).map(function (row) { return row.map(function (cell) { return cell.trim(); }); });
    var sample = { names: table.names, rows: rows };
    var mark = csvTable.decimalOf(sample, Array.from(table.names.keys()), file.file()).mark;
    return table.names.map(function (unused, columnPos) {
      var column = csvTable.describeColumn(sample, columnPos, mark, MAX_CATEGORIES);
      column.hasDates = !column.isNumber && csvTable.dateReadingsOf(cellsOf(sample, columnPos)).length > 0;
      return column;
    });
  }

  // The first column that fits one of tests, the first test first; else NO_COLUMN.
  function firstColumn(columns, columnLeftOut, tests) {
    return tests.reduce(function (found, test) {
      return found !== NO_COLUMN ? found : columns.findIndex(function (column, columnPos) {
        return columnPos !== columnLeftOut && test(column);
      });
    }, NO_COLUMN);
  }

  // Runs after each change of the table or the column with the categories: sets what the user did not choose.
  function chooseColumns(isNewFile) {
    var table = file.table();
    var columns = describeSample(table);
    if (isNewFile) {
      isValueByUser = false;
      userMarks = {};
    }
    if (table !== optionsTable) {
      var valuePos = valueSelect.value;
      valueSelect.replaceChildren.apply(valueSelect, file.columnOptions());
      valueSelect.value = valuePos;
      optionsTable = table;
    }
    if (!file.isColumnByUser()) {
      file.setColumnPos(Math.max(0, firstColumn(columns, isValueByUser ? Number(valueSelect.value) : NO_COLUMN, [
        function (column) { return column.hasDates; },
        function (column) { return column.type === 'category'; }
      ])));
    }
    if (!isValueByUser || Number(valueSelect.value) === file.columnPos()) {
      isValueByUser = false;
      valueSelect.value = firstColumn(columns, file.columnPos(), [
        function (column) { return column.type === 'number'; },
        function (column) { return column.isMostlyNumbers && !column.hasDates; },
        function (column) { return column.isNumber; },
        function () { return true; }
      ]);
    }
    if (!group || group.table !== table || group.columnPos !== file.columnPos()) {
      readGroup(table, columns[file.columnPos()].isNumber);
    }
    onChoice();
  }

  // isNumber: years and days such as 20251101 may be numbers, so they start as values.
  function readGroup(table, isNumber) {
    var cells = cellsOf(table, file.columnPos());
    var keys = {};
    group = {
      table: table,
      columnPos: file.columnPos(),
      cells: cells,
      readings: csvTable.dateReadingsOf(cells),
      answer: null,
      keysOf: function (by) {
        keys[by] = keys[by] || group.readings.map(function (reading) {
          return cells.map(function (unused, rowPos) { return reading.keyAt(rowPos, by); });
        });
        return keys[by];
      }
    };
    bySelect.value = isNumber || !hasPeriod('month') ? 'value' : 'month';
  }

  function hasPeriod(by) {
    return group.readings.length > 0 && group.readings.every(function (reading) {
      return by === 'year' || (by === 'month' ? reading.hasMonth : reading.hasDay);
    });
  }

  function readNumbers() {
    var columnPos = Number(valueSelect.value);
    var maxChars = job.limits() ? job.limits().max_text_chars : Infinity;
    if (measureSelect.value === 'count' || valueSelect.value === '') {
      numbers = null;
      return;
    }
    var cells = cellsOf(group.table, columnPos);
    var decimal = decimalOfCells(cells);
    var mark = userMarks[columnPos] || decimal.mark;
    numbers = {
      cells: cells,
      decimal: decimal,
      mark: mark,
      hasNumber: hasNumberFor(cells, mark),
      longRow: cells.findIndex(function (cell) { return webui.textList.charCount(cell) > maxChars; })
    };
  }

  // Whether a row of a group has a number in cells.
  function hasNumberFor(cells, mark) {
    return cells.some(function (cell, rowPos) { return group.cells[rowPos] && csvTable.isNumber(cell, mark); });
  }

  function decimalOfCells(cells) {
    return csvTable.decimalOf({ rows: cells.map(function (cell) { return [cell]; }) }, [0], file.file());
  }

  // ---------------------------------------------------------------- how the dates are written

  function periodText(key, by) {
    return by === 'year' ? 'in ' + key
      : new Date(key).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
  }

  // The readings that give different periods: [{readings, their positions, text}], text: "03/04/2025 is 3 April 2025"; null when
  // all give the same.
  function questionOf(by) {
    if (by === 'value' || group.readings.length < 2) {
      return null;
    }
    var keys = group.keysOf(by);
    var days = by === 'year' ? keys : group.keysOf('day');
    var answers = [{ readings: Array.from(keys.keys()), texts: [] }];
    group.cells.forEach(function (cell, rowPos) {
      if (answers.length === keys.length || keys.every(function (ofReading) { return ofReading[rowPos] === keys[0][rowPos]; })) {
        return;
      }
      var split = [];
      answers.forEach(function (answer) {
        var parts = new Map();
        answer.readings.forEach(function (readingPos) {
          var key = keys[readingPos][rowPos];
          parts.set(key, (parts.get(key) || []).concat(readingPos));
        });
        parts.forEach(function (readings) {
          split.push({ readings: readings,
            texts: answer.texts.concat(excerpt(cell, 40) + ' is ' + periodText(days[readings[0]][rowPos], by)) });
        });
      });
      // A cell that tells nothing new is no example.
      answers = split.length > answers.length ? split : answers;
    });
    return answers.length < 2 ? null : answers.map(function (answer) {
      return { readings: answer.readings, text: answer.texts.join(', and ') };
    });
  }

  // The answer of question that the user gave, also for another period; undefined without one.
  function givenAnswer() {
    return group.answer ? question.find(function (answer) {
      return group.answer.every(function (readingPos) { return answer.readings.indexOf(readingPos) >= 0; });
    }) : undefined;
  }

  // The same question keeps its elements, and so the focus.
  function renderQuestion() {
    var texts = JSON.stringify(question && question.map(function (answer) { return answer.text; }));
    datesBox.hidden = !question;
    if (shownQuestion !== texts) {
      shownQuestion = texts;
      byId('table-totals-dates-choices').replaceChildren.apply(byId('table-totals-dates-choices'), (question || []).map(function (answer, answerPos) {
        var choice = csvTable.newElement('div', 'form-check', '');
        var input = csvTable.newElement('input', 'form-check-input', '');
        var label = csvTable.newElement('label', 'form-check-label', answer.text);
        input.type = 'radio';
        input.name = 'table-totals-dates';
        input.id = label.htmlFor = 'table-totals-dates-' + answerPos;
        input.value = answerPos;
        input.autocomplete = 'off';
        choice.append(input, label);
        return choice;
      }));
    }
    datesBox.querySelectorAll('input').forEach(function (input) {
      input.checked = question[Number(input.value)] === givenAnswer();
    });
  }

  // ---------------------------------------------------------------- the form

  function onChoice() {
    readNumbers();
    question = questionOf(bySelect.value);
    renderChoice();
  }

  function periodNote() {
    var name = '"' + excerpt(group.table.names[group.columnPos], 40) + '"';
    return group.readings.length === 0 ? 'The cells of ' + name + ' are not all dates written in the same way.'
      : !hasPeriod('month') ? 'The dates of ' + name + ' have only a year.'
        : !hasPeriod('day') ? 'The dates of ' + name + ' have no day.' : '';
  }

  function renderChoice() {
    if (file.hasFile()) {
      file.render();
      Array.from(bySelect.options).forEach(function (option) {
        option.disabled = option.value !== 'value' && !hasPeriod(option.value);
      });
      webui.setTextIfChanged(byId('table-totals-by-note'), periodNote());
      renderQuestion();
      byId('table-totals-value-box').hidden = measureSelect.value === 'count';
      Array.from(valueSelect.options).forEach(function (option) { option.disabled = Number(option.value) === group.columnPos; });
      if (numbers) {
        csvTable.renderDecimal('table-totals-decimal', { rows: numbers.cells.map(function (cell) { return [cell]; }) }, [0],
          numbers.decimal, numbers.mark);
      }
    }
    job.renderForm();
  }

  function valueProblem(max) {
    if (!numbers) {
      return 'This file has only one column. Choose "Number of rows", or a file with a column of numbers.';
    }
    if (numbers.longRow >= 0) {
      return 'The number of row ' + (numbers.longRow + 1).toLocaleString('en-US') + ' is longer than ' +
        max.max_text_chars.toLocaleString('en-US') + ' characters. Shorten it, or choose another column with the numbers.';
    }
    return numbers.hasNumber ? '' : 'No row with a cell in "' + excerpt(group.table.names[group.columnPos], 40) + '" has a number in "' +
      excerpt(group.table.names[Number(valueSelect.value)], 40) + '". Choose another column with the numbers' +
      (!numbers.decimal.isFixed && hasNumberFor(numbers.cells, numbers.mark === ',' ? '.' : ',') ? ' or the other decimal mark.' : '.');
  }

  // The first reason why the job cannot start, or ''. max: null until the limits are read.
  function formProblem(max) {
    // Only the body as a whole has a limit, which sizedRequest checks.
    var problem = file.problem(max && Object.assign({ max_total_chars: Infinity }, max));
    return problem || !max ? problem : (measureSelect.value === 'count' ? '' : valueProblem(max)) ||
      (question && !givenAnswer() ? 'Choose how the dates are written.' : '');
  }

  function totalsRequest() {
    var by = bySelect.value;
    var groupCells = by === 'value' ? group.cells : group.keysOf(by)[question ? givenAnswer().readings[0] : 0];
    var body = {
      name: webui.fileChoice.displayName(file.file().name),
      decimal: numbers ? numbers.mark : decimalOfCells(group.cells).mark,
      by: by,
      measure: measureSelect.value,
      group_column: group.table.names[group.columnPos],
      rows: groupCells.map(function (cell, rowPos) { return numbers ? [cell, numbers.cells[rowPos]] : [cell]; })
    };
    return webui.tableJob.sizedRequest(PATH, numbers ? Object.assign(body, { value_column: group.table.names[Number(valueSelect.value)] }) : body,
      job.limits().max_body_bytes, function (maxText) {
        return 'The two columns are larger than ' + maxText + '. Remove rows in the file, then choose it again.';
      });
  }

  // ---------------------------------------------------------------- the result

  // "1,201 of 1,204 rows in 24 months. 3 rows have no date and are left out."
  function foundText(output) {
    var info = output.info;
    var settings = output.settings;
    var valueName = '"' + excerpt(settings.value_column, 40) + '"';
    function cells(number, isAre) {
      return count(number, 'cell') + ' of ' + valueName + (number === 1 ? ' is ' : ' are ') + isAre;
    }
    return [
      (info.no_group_count ? (info.row_count - info.no_group_count).toLocaleString('en-US') + ' of ' : '') + count(info.row_count, 'row') +
        ' in ' + count(info.group_count, UNITS[settings.by]) + '.',
      !info.no_group_count ? '' : count(info.no_group_count, 'row') + (info.no_group_count === 1 ? ' has' : ' have') + ' no ' +
        (settings.by === 'value' ? '"' + excerpt(settings.group_column, 40) + '"' : 'date') + ' and ' +
        (info.no_group_count === 1 ? 'is' : 'are') + ' left out.',
      !info.empty_count ? '' : cells(info.empty_count, 'empty.'),
      !info.not_number_count ? '' : cells(info.not_number_count, info.not_number_count === 1 ? 'not a number and is not counted, for example '
        : 'not numbers and are not counted, for example ') + info.not_number_examples.map(function (example) {
        return '"' + excerpt(example, EXAMPLE_CHARS) + '"';
      }).join(', ') + '.'
    ].filter(Boolean).join(' ');
  }

  // The names of the two columns that Save CSV writes.
  function columnNames(table) {
    var name = table.measure === 'count' ? 'Rows' : (table.measure === 'sum' ? 'Sum of ' : 'Average of ') + table.value_column;
    return [table.group_column, csvTable.uniqueName(name, new Set([table.group_column]))];
  }

  // Appends the next rows; returns the first new one.
  function addRows() {
    var firstPos = rowBody.children.length;
    rowBody.append.apply(rowBody, shownTable.rows.slice(firstPos, firstPos + ROWS_PER_STEP).map(function (total) {
      var row = document.createElement('tr');
      csvTable.addCell(row, 'td', excerpt(total.group, MAX_SHOWN_CHARS));
      if (shownTable.measure !== 'count') {
        csvTable.addCell(row, 'td', total.value || '–', true);
      }
      csvTable.addCell(row, 'td', total.rows.toLocaleString('en-US'), true);
      return row;
    }));
    var rowCount = rowBody.children.length;
    moreButton.hidden = rowCount === shownTable.rows.length;
    byId('table-totals-more-note').textContent = moreButton.hidden ? '' : rowCount.toLocaleString('en-US') + ' of ' +
      count(shownTable.rows.length, 'row') + ' are shown.';
    return rowBody.children[firstPos];
  }

  function drawTable(table, canCorrect, isReread, output) {
    var head = document.createElement('tr');
    var names = columnNames(table);
    shownTable = table;
    // A count is the number of rows itself.
    (table.measure === 'count' ? names : names.concat('Rows')).forEach(function (name, namePos) {
      csvTable.addCell(head, 'th', name, namePos > 0).scope = 'col';
    });
    byId('table-totals-head').replaceChildren(head);
    rowBody.replaceChildren();
    addRows();
    byId('table-totals-box').scrollTo(0, 0);
    byId('table-totals-found').textContent = foundText(output);
    return webui.typedTable.detailText(output);
  }

  function savedRows(table) {
    return [columnNames(table).map(webui.csvFile.textCell)].concat(table.rows.map(function (total) {
      return [csvTable.fileCell(total.group, table.decimal),
        total.value === '' ? webui.csvFile.plainCell('') : csvTable.fileCell(total.value, table.decimal)];
    }));
  }

  // ---------------------------------------------------------------- start

  bySelect.addEventListener('change', onChoice);
  measureSelect.addEventListener('change', onChoice);
  valueSelect.addEventListener('change', function () {
    isValueByUser = true;
    onChoice();
  });
  markSelect.addEventListener('change', function () {
    userMarks[valueSelect.value] = markSelect.value;
    onChoice();
  });
  datesBox.addEventListener('change', function (event) {
    group.answer = question[Number(event.target.value)].readings;
    renderChoice();
  });
  moreButton.addEventListener('click', function () {
    var row = addRows();
    row.tabIndex = -1;
    row.focus();
  });

  webui.fileChoice.wireTablePaste(screen, file.takeFiles);
  job.acceptTables(file.takeFiles);
  job.start();
})();
