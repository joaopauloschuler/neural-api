/*
 * predict-column.js -- the Predict a Column screen (no model from Models): a CSV file read in the page (csv-table.js), the
 * types of its columns, the column to predict, and a job that trains a small network on the table and fills the empty
 * cells (POST /api/predict-column, and <id>/fill for another file). webui.tableJob follows the job and shows the saved
 * tables. All texts of the file are inserted as text. See docs/CLIENT.md "Predict a Column".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var excerpt = webui.taskScreen.excerpt;
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/predict-column';
  var SHOWN_ROWS = 200;
  var EXAMPLES = 3;
  var EMPTY_CELL = '–';
  var SEND_TIMEOUT_MS = 120000;
  var GUESS_TEXT = 'Predictions are guesses. Check them before you use them.';
  var DEFAULT_LIMITS = { max_values: 50 };   // until GET /api/predict-column is answered

  var screen = byId('screen-predict-column');
  var fileInput = byId('predict-column-file');
  var headerBox = byId('predict-column-header');
  var markSelect = byId('predict-column-decimal');
  var targetSelect = byId('predict-column-target');
  var columnList = byId('predict-column-columns');
  var resultBox = byId('predict-column-box');
  var showButton = byId('predict-column-show');
  var fillButton = byId('predict-column-fill-choose');
  var fillInput = byId('predict-column-fill-file');
  var fillPanel = byId('predict-column-fill');
  var fillMarkSelect = byId('predict-column-fill-decimal');
  var fillSubmit = byId('predict-column-fill-submit');

  // The chosen file: {name, rows, separator, columnCount}, its table (csvTable.create), decimal (csvTable.decimalOf), mark,
  // columns (csvTable.describeColumn), userTypes by column position, target and longCell; null without one.
  var chosen = null;
  // The file for the predictor of a saved table: {output, name, table, positions of its number columns, decimal, mark}.
  var fill = null;
  var fileSerial = 0;         // a file read before the last choice is dropped
  var fillSerial = 0;
  var shownOutput = null;     // of the drawn table

  var job = webui.tableJob.create('predict-column', {
    jobKind: 'column_prediction',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The column was not predicted.',
      partlyDone: 'The column was not predicted.',
      heading: 'Table with predictions',
      headingBefore: 'Table with predictions from before'
    },
    problem: formProblem,
    onLimits: function () {
      if (chosen) {
        describeColumns();
        renderChoice();
      }
    },
    request: trainingRequest,
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) {
      var info = shownJob.result.output.info;
      return (info.is_better ? 'The predictions are ready. ' : '') + qualityText(info, '.');
    },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      automaticName: function (info, output) {
        return [info.preview, outputSource(output).name].filter(Boolean).join(' · ') || 'Table with predictions';
      },
      draw: drawTable,
      csvLines: csvLines,
      csvName: function (output) {
        var name = outputSource(output).name;
        return name ? webui.taskScreen.baseName(name) + '-filled' : 'filled-table';
      },
      deleteText: function (output) {
        return 'The table is deleted from the server.' + (hasPredictor(output) ? ' Its predictor is deleted too.' : '');
      }
    }
  });

  function limits() {
    return job.limits() || DEFAULT_LIMITS;
  }

  // ---------------------------------------------------------------- the file and its columns

  function typeOf(columnPos) {
    return chosen.userTypes[columnPos] || chosen.columns[columnPos].type;
  }

  // Of the columns in use the one with the most empty cells; when none has one, the last.
  function likelyTarget() {
    var used = chosen.columns.map(function (unused, columnPos) { return columnPos; }).filter(function (columnPos) {
      return chosen.columns[columnPos].type !== 'ignore';
    });
    var mostEmpty = Math.max.apply(null, used.map(function (columnPos) { return chosen.columns[columnPos].emptyCount; }).concat(0));
    return used.length === 0 ? 0 : mostEmpty === 0 ? used[used.length - 1] : used.find(function (columnPos) {
      return chosen.columns[columnPos].emptyCount === mostEmpty;
    });
  }

  function describeColumns() {
    chosen.columns = chosen.table.names.map(function (unused, columnPos) {
      return csvTable.describeColumn(chosen.table, columnPos, chosen.mark, limits().max_values);
    });
  }

  // The first cell longer than the server takes, {row, column}, or null; a column that is left out counts too.
  function longCellOf(table, maxChars) {
    for (var rowPos = 0; rowPos < table.rows.length; rowPos++) {
      var columnPos = table.rows[rowPos].findIndex(function (cell) {
        return cell.length > maxChars && webui.textList.charCount(cell) > maxChars;
      });
      if (columnPos >= 0) {
        return { row: rowPos, column: columnPos };
      }
    }
    return null;
  }

  // Reads the table again after a new file or a change of "The first line has the column names".
  function readTable() {
    var allColumns = Array.from({ length: chosen.columnCount }, function (unused, columnPos) { return columnPos; });
    chosen.table = csvTable.create(chosen, headerBox.checked);
    chosen.decimal = csvTable.decimalOf(chosen.table, allColumns, chosen.separator);
    chosen.mark = chosen.userMark || chosen.decimal.mark;
    describeColumns();
    if (!chosen.isTargetByUser) {
      chosen.target = likelyTarget();
    }
    drawColumns();
    renderChoice();
  }

  function columnPart(row, name) {
    return row.querySelector('[data-part="' + name + '"]');
  }

  function drawColumns() {
    var names = chosen.table.names;
    targetSelect.replaceChildren.apply(targetSelect, names.map(function (name, columnPos) {
      return new Option(excerpt(name, 60), columnPos);
    }));
    columnList.replaceChildren.apply(columnList, names.map(function (name, columnPos) {
      var row = webui.cloneTemplate('tpl-predict-column');
      var typeSelect = columnPart(row, 'type');
      columnPart(row, 'name').textContent = name;
      typeSelect.setAttribute('aria-label', 'Type of the column ' + name);
      typeSelect.addEventListener('change', function () {
        chosen.userTypes[columnPos] = typeSelect.value;
        renderChoice();
      });
      return row;
    }));
  }

  function columnNote(columnPos) {
    var column = chosen.columns[columnPos];
    return [columnPos === chosen.target ? 'This column is predicted' : column.note,
      column.emptyCount > 0 && column.cells.length > 0 ? count(column.emptyCount, 'empty cell') : ''].filter(Boolean).join(' · ');
  }

  function renderColumns() {
    Array.from(columnList.children).forEach(function (row, columnPos) {
      row.classList.toggle('is-target', columnPos === chosen.target);
      columnPart(row, 'type').value = typeOf(columnPos);
      columnPart(row, 'examples').textContent = Array.from(chosen.columns[columnPos].counts.keys()).slice(0, EXAMPLES)
        .map(function (cell) { return excerpt(cell, 40); }).join(' · ');
      columnPart(row, 'note').textContent = columnNote(columnPos);
    });
    targetSelect.value = chosen.target;
  }

  function fileNote(table) {
    return [
      !table.emptyRowCount ? '' : count(table.emptyRowCount, 'empty row') + (table.emptyRowCount === 1 ? ' is' : ' are') + ' left out.',
      !table.renamedCount ? '' : count(table.renamedCount, 'column') + (table.renamedCount === 1 ? ' has' : ' have') +
        ' a changed name: a name was missing, there twice, too long or had signs that cannot be used.',
      !table.longRowCount ? '' : count(table.longRowCount, 'row') + (table.longRowCount === 1 ? ' has' : ' have') +
        ' more cells than the first line. In the file, put quotes around a text that has the separator.'
    ].filter(Boolean).join(' ');
  }

  // Whether a cell has a mark that the choice of the decimal mark can change.
  function hasMarks(table, columnPositions) {
    return table.rows.some(function (row) {
      return columnPositions.some(function (columnPos) {
        return /^[+-]?[\d.,]*[.,][\d.,]*(e[+-]?\d+)?$/i.test(row[columnPos]);
      });
    });
  }

  function renderDecimal(prefix, table, columnPositions, decimal, mark) {
    byId(prefix + '-box').hidden = !hasMarks(table, columnPositions);
    byId(prefix).value = mark;
    webui.setTextIfChanged(byId(prefix + '-note'), csvTable.decimalNote(decimal, mark));
  }

  // The rows the network can learn from: a category needs its values in several rows.
  function learningRowCount(column, type) {
    var minValueRows = limits().min_value_rows || 1;
    return type === 'number' ? column.cells.length : Array.from(column.counts.values()).reduce(function (sum, rowCount) {
      return sum + (rowCount >= minValueRows ? rowCount : 0);
    }, 0);
  }

  function planText() {
    var column = chosen.columns[chosen.target];
    return formProblem(job.limits()) ? '' : column.emptyCount > 0
      ? 'Learns from ' + count(learningRowCount(column, typeOf(chosen.target)), 'row') + ' and fills ' + count(column.emptyCount, 'empty cell') + '.'
      : 'No cell of this column is empty, so nothing is filled. The result shows how well the column can be predicted, and can then fill another file.';
  }

  function renderChoice() {
    byId('predict-column-drop').setAttribute('data-state', chosen ? 'chosen' : 'empty');
    byId('predict-column-table').hidden = !chosen;
    if (chosen) {
      byId('predict-column-file-name').textContent = chosen.name;
      byId('predict-column-file-size').textContent = count(chosen.table.rows.length, 'row') + ', ' + count(chosen.columnCount, 'column');
      webui.setTextIfChanged(byId('predict-column-file-note'), fileNote(chosen.table));
      renderDecimal('predict-column-decimal', chosen.table, chosen.columns.map(function (unused, columnPos) { return columnPos; }),
        chosen.decimal, chosen.mark);
      renderColumns();
      webui.setTextIfChanged(byId('predict-column-plan'), planText());
    }
    job.renderForm();
  }

  // ---------------------------------------------------------------- what cannot be sent

  function sizeProblem(table, max) {
    var columnCount = table.names.length;
    var rowCount = table.rows.length;
    if (rowCount === 0) {
      return 'This file has no rows below the column names. Choose another file.';
    }
    if (columnCount > max.max_columns) {
      return 'A table can have up to ' + max.max_columns + ' columns. This file has ' + columnCount + '. Remove some in the file.';
    }
    if (rowCount > max.max_rows) {
      return 'A table can have up to ' + max.max_rows.toLocaleString('en-US') + ' rows. This file has ' +
        rowCount.toLocaleString('en-US') + '. Split it into smaller files.';
    }
    if (rowCount * columnCount > max.max_cells) {
      return 'This table has ' + (rowCount * columnCount).toLocaleString('en-US') + ' cells; up to ' +
        max.max_cells.toLocaleString('en-US') + ' can be used. Remove columns or rows in the file.';
    }
    table.longCell = table.longCell === undefined ? longCellOf(table, max.max_cell_chars) : table.longCell;
    return !table.longCell ? '' : cellText(table, table.longCell.row, table.longCell.column) + ' is longer than ' +
      max.max_cell_chars.toLocaleString('en-US') + ' characters. Shorten it in the file.';
  }

  function cellText(table, rowPos, columnPos) {
    return 'Row ' + (rowPos + 1) + ' of the column "' + excerpt(table.names[columnPos], 40) + '"';
  }

  function numberProblem(table, rowPos, columnPos, mark) {
    return cellText(table, rowPos, columnPos) + ' is not a number: "' + excerpt(table.rows[rowPos][columnPos], 30) +
      '". The decimal mark is "' + mark + '", and a number has no other separators or units.';
  }

  function targetProblem(max) {
    var column = chosen.columns[chosen.target];
    var type = typeOf(chosen.target);
    var name = '"' + excerpt(chosen.table.names[chosen.target], 40) + '"';
    var values = Array.from(column.counts.keys());
    var learningCount = learningRowCount(column, type);
    if (type === 'ignore') {
      return 'Choose Number or Category for ' + name + ', the column to predict.';
    }
    if (values.length > 0 && (values.length === 1 || (type === 'number' && values.every(function (value) {
      return csvTable.numberOf(value, chosen.mark) === csvTable.numberOf(values[0], chosen.mark);
    })))) {
      return 'Every row has the same value in ' + name + ', so there is nothing to predict. Choose another column.';
    }
    if (type === 'category' && values.length > max.max_values) {
      return name + ' has ' + values.length.toLocaleString('en-US') + ' different values; up to ' + max.max_values +
        ' can be predicted. Choose another column' + (column.isNumber ? ', or the type Number.' : '.');
    }
    if (type === 'category' && Array.from(column.counts.values()).filter(function (rowCount) {
      return rowCount >= max.min_value_rows;
    }).length === 1 && learningCount >= max.min_rows) {
      return 'Only one value of ' + name + ' is in ' + max.min_value_rows + ' or more rows. Choose another column.';
    }
    return learningCount >= max.min_rows ? '' : 'At least ' + max.min_rows + ' rows with a value in ' + name +
      ' are needed to learn from. This file has ' + learningCount + (type === 'category' && learningCount < column.cells.length
      ? ', without the values that fewer than ' + max.min_value_rows + ' rows have.' : '.');
  }

  // The first reason why Start is off, or ''. max: the limits of the server, null until they are read.
  function formProblem(max) {
    if (!chosen) {
      return 'Choose a CSV file first.';
    }
    if (!max) {
      return '';
    }
    if (chosen.columnCount < max.min_columns) {
      return 'This file has only one column. The network needs other columns to learn from. If the file has more, save it as CSV again.';
    }
    var problem = sizeProblem(chosen.table, max);
    if (problem) {
      return problem;
    }
    var others = chosen.columns.filter(function (column, columnPos) {
      return columnPos !== chosen.target && typeOf(columnPos) !== 'ignore';
    });
    var badPos = chosen.columns.findIndex(function (column, columnPos) {
      return typeOf(columnPos) === 'number' && column.badRow >= 0;
    });
    if (badPos >= 0) {
      return numberProblem(chosen.table, chosen.columns[badPos].badRow, badPos, chosen.mark);
    }
    problem = targetProblem(max);
    if (problem) {
      return problem;
    }
    if (others.length === 0) {
      return 'Every other column is left out. Choose Number or Category for at least one more.';
    }
    // Two for a number; for a category one for each value, one for other values and one for an empty cell.
    var inputCount = chosen.columns.reduce(function (sum, column, columnPos) {
      var type = columnPos === chosen.target ? 'ignore' : typeOf(columnPos);
      return sum + (type === 'ignore' ? 0 : type === 'number' ? 2 : Math.min(max.max_values, column.counts.size) + 2);
    }, 0);
    return inputCount <= max.max_inputs ? '' : 'The categories have too many different values together. Leave out a column with many values.';
  }

  // {path, body} for webui.tableJob; rejects with the sentence when the table is too large to send.
  function requestOf(path, body) {
    var maxBytes = limits().max_body_bytes;
    if (new window.Blob([JSON.stringify(body)]).size > maxBytes) {
      return Promise.reject(new Error('The table is larger than ' + Math.round(maxBytes / 1024 / 1024) +
        ' MB. Remove columns or rows in the file, then choose it again.'));
    }
    return Promise.resolve({ path: path, body: body, requestOptions: { timeoutMs: SEND_TIMEOUT_MS } });
  }

  function trainingRequest() {
    return requestOf(PATH, {
      name: webui.fileChoice.displayName(chosen.name),
      decimal: chosen.mark,
      columns: chosen.table.names.map(function (name, columnPos) { return { name: name, type: typeOf(columnPos) }; }),
      target: chosen.target,
      rows: chosen.table.rows
    });
  }

  // ---------------------------------------------------------------- choosing files

  // Reads the one CSV file of files; rejects with the sentence to show.
  function readCsv(files) {
    if (files.length !== 1) {
      return Promise.reject(new Error('Choose one file at a time.'));
    }
    if (!/\.(csv|tsv)$/i.test(files[0].name)) {
      return Promise.reject(new Error('This is not a CSV file. In your spreadsheet program, save the table as "CSV UTF-8", then choose that file.'));
    }
    return webui.textList.readFile(files[0]);
  }

  function takeFiles(files) {
    var serial = ++fileSerial;
    webui.setAlertText(byId('predict-column-file-error'), '');
    readCsv(files).then(function (file) {
      if (serial !== fileSerial) {
        return;
      }
      chosen = Object.assign(file, { userTypes: {}, target: 0, isTargetByUser: false, userMark: '' });
      headerBox.checked = file.rows.length > 1;
      readTable();
      webui.announce(file.name + ' has ' + count(chosen.table.rows.length, 'row') + ' and ' + count(file.columnCount, 'column') + '.');
      if (document.activeElement === document.body) {
        byId('predict-column-choose-other').focus({ preventScroll: true });
      }
    }).catch(function (error) {
      if (serial === fileSerial) {
        webui.setAlertText(byId('predict-column-file-error'), error.message);
      }
    });
  }

  // The same file can be chosen again after a correction.
  function wireFileInput(input, onFiles) {
    input.addEventListener('change', function () {
      var files = Array.from(input.files);
      input.value = '';
      if (files.length > 0) {
        onFiles(files);
      }
    });
  }

  // ---------------------------------------------------------------- the result

  function hasPredictor(output) {
    return Boolean(output && output.network_url && output.encoder_url);
  }

  // Never 100% or 0% for a share that is not.
  function percentText(share) {
    var percent = Math.round(share * 100);
    return (percent === 100 && share < 1 ? 99 : percent === 0 && share > 0 ? 1 : percent) + '%';
  }

  // Three digits, with the decimal mark of the table; whole from 100 on.
  function amountText(amount, mark) {
    return amount.toLocaleString('en-US', amount >= 100 ? { maximumFractionDigits: 0, useGrouping: false }
      : { maximumSignificantDigits: 3, useGrouping: false }).replace('.', mark);
  }

  function constantText(info, mark) {
    return info.kind === 'number' ? info.baseline_value.replace(/[.,]/, mark) : '“' + excerpt(info.baseline_value, 60) + '”';
  }

  function scoreText(info, mark) {
    var constant = constantText(info, mark);
    return info.kind === 'number'
      ? 'Off by ' + amountText(info.score, mark) + ' on average in ' + count(info.held_out_rows, 'row') + ' it had not seen. Always answering ' +
        constant + ' would be off by ' + amountText(info.baseline_score, mark) + '.'
      : 'Right in ' + percentText(info.score) + ' of ' + count(info.held_out_rows, 'row') + ' it had not seen. Always answering ' +
        constant + ' would be right in ' + percentText(info.baseline_score) + '.';
  }

  function qualityText(info, mark) {
    return info.is_better ? scoreText(info, mark) : 'This did not work: the predictions are no better than always answering ' +
      constantText(info, mark) + '. The other columns may not tell enough, or there are too few rows.';
  }

  function leftOutText(info) {
    var values = info.left_out_values || [];
    return values.length === 0 ? '' : 'Never predicted, because fewer than ' + (limits().min_value_rows || 5) + ' rows have ' +
      (values.length === 1 ? 'it' : 'them') + ': ' + values.slice(0, 10).map(function (value) { return excerpt(value, 40); }).join(', ') +
      (values.length > 10 ? ' and ' + (values.length - 10) + ' more' : '') + '.';
  }

  function renderPredictorNote(output) {
    var predictor = (output.settings || {}).predictor;
    var link = document.createElement('a');
    byId('predict-column-predictor').hidden = !predictor;
    if (predictor) {
      link.href = webui.outputHash('column_prediction', predictor.id);
      link.textContent = predictor.name || 'an earlier table';
      byId('predict-column-predictor').replaceChildren('Filled with the predictor of ', link,
        '. The figures are those of that predictor, measured when it was trained.');
    }
  }

  function addCell(row, tagName, text, isNumber) {
    var cell = document.createElement(tagName);
    cell.textContent = text;
    cell.classList.toggle('text-end', Boolean(isNumber));
    row.appendChild(cell);
    return cell;
  }

  function percentOf(confidence) {
    return Math.floor(confidence * 100) + '%';
  }

  // The row number, the predicted column, the confidence of a category, then the other columns.
  function drawRows(table) {
    var filledPlaces = new Map(table.filled.map(function (rowPos, place) { return [rowPos, place]; }));
    var others = table.columns.map(function (unused, columnPos) { return columnPos; }).filter(function (columnPos) {
      return columnPos !== table.target;
    });
    var shownRows = table.filled.slice(0, SHOWN_ROWS);
    for (var rowPos = 0; rowPos < table.rows.length && shownRows.length < SHOWN_ROWS; rowPos++) {
      if (!filledPlaces.has(rowPos)) {
        shownRows.push(rowPos);
      }
    }
    var head = document.createElement('tr');
    var body = document.createElement('tbody');
    var target = table.columns[table.target];
    addCell(head, 'th', 'Row', true);
    addCell(head, 'th', target.name, target.type === 'number');
    if (table.confidence) {
      addCell(head, 'th', 'Confidence', true);
    }
    others.forEach(function (columnPos) {
      addCell(head, 'th', table.columns[columnPos].name, table.columns[columnPos].type === 'number');
    });
    head.childNodes.forEach(function (cell) { cell.scope = 'col'; });
    body.append.apply(body, shownRows.map(function (shownPos) {
      var row = document.createElement('tr');
      var place = filledPlaces.get(shownPos);
      addCell(row, 'td', (shownPos + 1).toLocaleString('en-US'), true);
      var cell = addCell(row, 'td', table.rows[shownPos][table.target] || EMPTY_CELL, target.type === 'number');
      if (place !== undefined) {
        var marker = document.createElement('span');
        marker.className = 'predict-column-marker';
        marker.textContent = 'Predicted';
        cell.append(' ', marker);
      }
      if (table.confidence) {
        addCell(row, 'td', place === undefined ? '' : percentOf(table.confidence[place]), true);
      }
      others.forEach(function (columnPos) {
        addCell(row, 'td', table.rows[shownPos][columnPos] || EMPTY_CELL, table.columns[columnPos].type === 'number');
      });
      return row;
    }));
    var headGroup = document.createElement('thead');
    headGroup.append(head);
    byId('predict-column-rows').replaceChildren(headGroup, body);
    resultBox.scrollTo(0, 0);
    webui.setTextIfChanged(byId('predict-column-rows-note'), table.rows.length <= SHOWN_ROWS ? ''
      : 'Shows ' + SHOWN_ROWS + ' of ' + table.rows.length.toLocaleString('en-US') + ' rows, the filled ones first. The CSV file has every row.');
  }

  function setPredictionsShown(isShown) {
    byId('predict-column-predictions').hidden = !isShown;
    showButton.setAttribute('aria-expanded', String(isShown));
    showButton.textContent = isShown ? 'Hide the predictions' : 'Show the predictions anyway';
  }

  function drawTable(table, canCorrect, isReread, output) {
    var info = output.info;
    var filledCount = table.filled.length;
    var quality = byId('predict-column-quality');
    shownOutput = output;
    quality.classList.toggle('alert-success', info.is_better);
    quality.classList.toggle('alert-warning', !info.is_better);
    byId('predict-column-quality-text').textContent = qualityText(info, table.decimal);
    byId('predict-column-quality-figures').textContent = info.is_better ? '' : scoreText(info, table.decimal);
    byId('predict-column-left-out').textContent = leftOutText(info);
    byId('predict-column-guess-note').textContent = filledCount > 0 ? GUESS_TEXT
      : 'No cell of the column was empty, so nothing was filled.';
    renderPredictorNote(output);
    showButton.hidden = info.is_better || filledCount === 0;
    setPredictionsShown(info.is_better && filledCount > 0);
    drawRows(table);
    fillButton.hidden = !hasPredictor(output);
    closeFill();
    return [table.columns[table.target].name, filledCount.toLocaleString('en-US') + ' of ' + count(table.rows.length, 'row') + ' filled',
      outputSource(output).name].filter(Boolean).join(' · ');
  }

  // Every row; a number stays a number for a spreadsheet, also "-5".
  function csvLines(table) {
    var filledRows = new Set(table.filled);
    var names = table.columns.map(function (column) { return column.name; });
    var field = function (cell) {
      return csvTable.isNumber(cell, table.decimal) ? webui.csvFile.numberField(cell) : webui.csvFile.quotedText(cell);
    };
    return [names.concat(csvTable.uniqueName('Predicted', new Set(names))).map(webui.csvFile.quotedText).join(',')]
      .concat(table.rows.map(function (row, rowPos) {
        return row.map(field).concat(filledRows.has(rowPos) ? 'Yes' : 'No').join(',');
      }));
  }

  // ---------------------------------------------------------------- filling another file

  function closeFill() {
    fill = null;
    fillSerial++;
    fillPanel.hidden = true;
    webui.setAlertText(byId('predict-column-fill-error'), '');
  }

  // The columns of settings that the predictor reads, but not the one it predicts.
  function neededColumns(settings) {
    return settings.columns.filter(function (column, columnPos) {
      return column.type !== 'ignore' && columnPos !== settings.target;
    });
  }

  function missingNames(table, settings) {
    return neededColumns(settings).map(function (column) { return column.name; }).filter(function (name) {
      return table.names.indexOf(name) < 0;
    });
  }

  // {table, positions, decimal, mark} of file for the predictor of settings; throws the sentence to show.
  function fillOf(file, settings) {
    var table = csvTable.create(file, true);
    var missing = missingNames(table, settings);
    if (missing.length > 0) {
      // A file without column names, as the predictor's own file was.
      var unnamedTable = csvTable.create(file, false);
      if (missingNames(unnamedTable, settings).length > 0) {
        throw new Error('This file has no column ' + missing.slice(0, 5).map(function (name) {
          return '"' + excerpt(name, 40) + '"';
        }).join(', ') + (missing.length > 5 ? ' and ' + (missing.length - 5) + ' more' : '') + '. The predictor needs ' +
          (missing.length === 1 ? 'it' : 'them') + ' under the same name.');
      }
      table = unnamedTable;
    }
    var positions = settings.columns.filter(function (column) {
      return column.type === 'number' && table.names.indexOf(column.name) >= 0;
    }).map(function (column) { return table.names.indexOf(column.name); });
    var decimal = csvTable.decimalOf(table, positions, file.separator);
    return { name: file.name, table: table, positions: positions, decimal: decimal, mark: decimal.mark };
  }

  function takeFillFiles(files) {
    closeFill();
    var serial = fillSerial;
    var output = shownOutput;
    readCsv(files).then(function (file) {
      if (serial === fillSerial) {
        fill = Object.assign(fillOf(file, output.settings), { output: output });
        renderFill();
        fillPanel.scrollIntoView({ block: 'nearest' });
        (fillSubmit.disabled ? byId('predict-column-fill-cancel') : fillSubmit).focus({ preventScroll: true });
      }
    }).catch(function (error) {
      if (serial === fillSerial) {
        webui.setAlertText(byId('predict-column-fill-error'), error.message);
      }
    });
  }

  function fillProblem() {
    var max = job.limits();
    if (!max) {
      return 'Reading the limits…';
    }
    var problem = sizeProblem(fill.table, max);
    for (var place = 0; place < fill.positions.length && !problem; place++) {
      var columnPos = fill.positions[place];
      var badRow = fill.table.rows.findIndex(function (row) {
        return row[columnPos] && !csvTable.isNumber(row[columnPos], fill.mark);
      });
      problem = badRow < 0 ? '' : numberProblem(fill.table, badRow, columnPos, fill.mark);
    }
    return problem;
  }

  function renderFill() {
    var settings = fill.output.settings;
    var targetPos = fill.table.names.indexOf(settings.columns[settings.target].name);
    var emptyCount = fill.table.rows.filter(function (row) { return targetPos < 0 || !row[targetPos]; }).length;
    fillPanel.hidden = false;
    byId('predict-column-fill-name').textContent = fill.name;
    byId('predict-column-fill-detail').textContent = count(fill.table.rows.length, 'row') + ' · ' +
      count(emptyCount, 'cell') + ' of "' + excerpt(settings.columns[settings.target].name, 40) + '" to fill';
    renderDecimal('predict-column-fill-decimal', fill.table, fill.positions, fill.decimal, fill.mark);
    webui.setDisabledReason(fillSubmit, 'form', fillProblem() || (emptyCount === 0 ? 'This file has no empty cell in that column.' : ''));
  }

  function sendFill() {
    var sent = fill;
    if (!sent || fillSubmit.disabled) {
      return;
    }
    webui.setDisabledReason(fillSubmit, 'sending', true);
    job.send(function () {
      return requestOf(PATH + '/' + encodeURIComponent(sent.output.id) + '/fill', {
        name: webui.fileChoice.displayName(sent.name), decimal: sent.mark, columns: sent.table.names, rows: sent.table.rows });
    }).then(function (isTaken) {
      webui.setDisabledReason(fillSubmit, 'sending', null);
      if (isTaken && fill === sent) {
        closeFill();
      }
      job.returnFocus(fillSubmit, isTaken);
    });
  }

  // ---------------------------------------------------------------- start

  ['predict-column-choose', 'predict-column-choose-other'].forEach(function (id) {
    byId(id).addEventListener('click', function () { fileInput.click(); });
  });
  wireFileInput(fileInput, takeFiles);
  webui.fileChoice.wireFileDrop(screen, byId('predict-column-drop'), function () {
    return !screen.hidden;
  }, function (event) {
    takeFiles(Array.from(event.dataTransfer.files));
  });
  headerBox.addEventListener('change', readTable);
  markSelect.addEventListener('change', function () {
    chosen.mark = chosen.userMark = markSelect.value;
    describeColumns();
    renderChoice();
  });
  targetSelect.addEventListener('change', function () {
    chosen.target = Number(targetSelect.value);
    chosen.isTargetByUser = true;
    if (typeOf(chosen.target) === 'ignore') {
      chosen.userTypes[chosen.target] = chosen.columns[chosen.target].isNumber ? 'number' : 'category';
    }
    renderChoice();
  });
  showButton.addEventListener('click', function () {
    setPredictionsShown(showButton.getAttribute('aria-expanded') !== 'true');
  });
  fillButton.addEventListener('click', function () { fillInput.click(); });
  wireFileInput(fillInput, takeFillFiles);
  fillMarkSelect.addEventListener('change', function () {
    fill.mark = fillMarkSelect.value;
    renderFill();
  });
  fillSubmit.addEventListener('click', sendFill);
  byId('predict-column-fill-cancel').addEventListener('click', function () {
    closeFill();
    fillButton.focus();
  });

  renderChoice();
  job.start();
})();
