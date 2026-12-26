/*
 * predict-column.js -- the Predict a Column screen (no model from Models): a CSV or Excel file read in the page (csv-table.js), the
 * types of its columns, the column to predict, and a job that trains a small network on the table and fills the empty
 * cells (POST /api/predict-column, <id>/fill for another file, <id>/try for typed values). webui.tableJob follows the job
 * and shows the saved tables. All texts of the file are inserted as text. See docs/CLIENT.md "Predict a Column".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var excerpt = webui.taskScreen.excerpt;
  var outputSource = webui.taskScreen.outputSource;
  var readCsv = csvTable.readCsv;
  var wireFileInput = csvTable.wireFileInput;
  var renderDecimal = csvTable.renderDecimal;
  var amountText = csvTable.amountText;
  var addCell = csvTable.addCell;

  var PATH = '/api/predict-column';
  var SHOWN_ROWS = 200;
  var EXAMPLES = 3;
  var MAX_TRIES = 20;
  // The predictor cuts a number off so many times scale from mean.
  var MAX_SCALES = 10;
  var EMPTY_CELL = '–';
  var GUESS_TEXT = 'Predictions are guesses. Check them before you use them.';
  var DEFAULT_LIMITS = { max_columns: 50, max_values: 50 };   // until GET /api/predict-column is answered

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
  var sheetSelect = byId('predict-column-sheet');
  var fillSheetSelect = byId('predict-column-fill-sheet');
  var tryButton = byId('predict-column-try-open');
  var tryPanel = byId('predict-column-try');
  var trySubmit = byId('predict-column-try-submit');
  var tryRowInput = byId('predict-column-try-row');

  // The chosen file of webui.textList.readFile, its table (csvTable.create), decimal (csvTable.decimalOf), mark,
  // columns (csvTable.describeColumn), userTypes by column position, target and longCell; null without one.
  var chosen = null;
  // The file for the predictor of a saved table: {output, file, name, table, positions of its number columns, decimal, mark}.
  var fill = null;
  var fileSerial = 0;         // a file read before the last choice is dropped
  var fillSerial = 0;
  var isReading = false;      // the file of the form
  var isReadingFill = false;
  var shownOutput = null;     // of the drawn table
  // The values to try with the predictor of the drawn table: {output, table, encoder of encoder_url, null until it is read,
  // fields of createField, tries, newest first: {answer, confidence, cells, notedFields}, isReading, isSending}.
  var trying = null;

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
    chosen.decimal = csvTable.decimalOf(chosen.table, allColumns, chosen);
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
      webui.setTextIfChanged(byId('predict-column-file-note'), csvTable.fileNote(chosen.table));
      renderDecimal('predict-column-decimal', chosen.table, chosen.columns.map(function (unused, columnPos) { return columnPos; }),
        chosen.decimal, chosen.mark);
      renderColumns();
      webui.setTextIfChanged(byId('predict-column-plan'), planText());
    }
    job.renderForm();
  }

  // ---------------------------------------------------------------- what cannot be sent

  function columnCountProblem(columnCount, max) {
    return columnCount <= max.max_columns ? '' : 'A table can have up to ' + max.max_columns + ' columns. This file has ' +
      columnCount.toLocaleString('en-US') + '. Remove some in the file.';
  }

  // For a file just read, before its table is made: a very wide one would stop the page for seconds.
  function refuseManyColumns(file) {
    var problem = columnCountProblem(file.columnCount, limits());
    if (problem) {
      throw new Error(problem);
    }
  }

  function sizeProblem(table, max) {
    var columnCount = table.names.length;
    var rowCount = table.rows.length;
    if (rowCount === 0) {
      return 'This file has no rows below the column names. Choose another file.';
    }
    var columnProblem = columnCountProblem(columnCount, max);
    if (columnProblem) {
      return columnProblem;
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
    if (isReading) {
      return webui.textList.READING_TEXT;
    }
    if (!chosen) {
      return 'Choose a CSV or Excel file first.';
    }
    if (!max) {
      return '';
    }
    if (chosen.columnCount < max.min_columns) {
      return 'This file has only one column. The network needs other columns to learn from. ' +
        (chosen.sheets ? 'Choose another one.' : 'If the file has more, save it as CSV again.');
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
    return webui.tableJob.sizedRequest(path, body, limits().max_body_bytes, function (maxText) {
      return 'The table is larger than ' + maxText + '. Remove columns or rows in the file, then choose it again.';
    });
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

  function takeFiles(files) {
    takeRead(readCsv(files, false, refuseManyColumns));
  }

  // reading: the promise of a file, or of another sheet of this one.
  function takeRead(reading) {
    var serial = ++fileSerial;
    isReading = true;
    webui.setAlertText(byId('predict-column-file-error'), '');
    job.renderForm();
    reading.then(function (file) {
      if (serial !== fileSerial) {
        return;
      }
      refuseManyColumns(file);
      isReading = false;
      chosen = Object.assign(file, { userTypes: {}, target: 0, isTargetByUser: false, userMark: '' });
      webui.textList.drawSheets('predict-column', chosen);
      headerBox.checked = file.rows.length > 1;
      readTable();
      webui.announce(file.name + ' has ' + count(chosen.table.rows.length, 'row') + ' and ' + count(file.columnCount, 'column') + '.');
      if (document.activeElement === document.body) {
        byId('predict-column-choose-other').focus({ preventScroll: true });
      }
    }).catch(function (error) {
      if (serial === fileSerial) {
        isReading = false;
        webui.setAlertText(byId('predict-column-file-error'), error.message);
        if (chosen) {
          // Back to the sheet the table is from.
          webui.textList.drawSheets('predict-column', chosen);
        }
        renderChoice();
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
    renderTryFor(output, table);
    return [table.columns[table.target].name, filledCount.toLocaleString('en-US') + ' of ' + count(table.rows.length, 'row') + ' filled',
      outputSource(output).name].filter(Boolean).join(' · ');
  }

  // Every row.
  function csvLines(table) {
    var filledRows = new Set(table.filled);
    var names = table.columns.map(function (column) { return column.name; });
    return [names.concat(csvTable.uniqueName('Predicted', new Set(names))).map(webui.csvFile.quotedText).join(',')]
      .concat(table.rows.map(function (row, rowPos) {
        return row.map(function (cell) { return csvTable.csvField(cell, table.decimal); }).concat(filledRows.has(rowPos) ? 'Yes' : 'No').join(',');
      }));
  }

  // ---------------------------------------------------------------- filling another file

  function closeFill() {
    fill = null;
    fillSerial++;
    isReadingFill = false;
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

  // How many columns of file to read: also an empty one at its end that the predictor knows only by its place, as "Column 3".
  function fillColumnCount(file, settings) {
    var cellCount = file.rows.reduce(function (most, row) { return Math.max(most, row.length); }, 0);
    return neededColumns(settings).reduce(function (most, column) {
      var place = settings.columns.indexOf(column) + 1;
      return place <= cellCount && column.name === 'Column ' + place ? Math.max(most, place) : most;
    }, file.columnCount);
  }

  // {file, name, table, positions, decimal, mark} of file for the predictor of settings; throws the sentence to show.
  function fillOf(read, settings) {
    var file = Object.assign({}, read, { columnCount: fillColumnCount(read, settings) });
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
    var decimal = csvTable.decimalOf(table, positions, file);
    return { file: read, name: file.name, table: table, positions: positions, decimal: decimal, mark: decimal.mark };
  }

  function takeFillFiles(files) {
    var settings = shownOutput.settings;
    takeReadFill(readCsv(files, false, function (file) {
      refuseManyColumns(file);
      fillOf(file, settings);
    })).then(function (isTaken) {
      if (isTaken) {
        fillPanel.scrollIntoView({ block: 'nearest' });
        (fillSubmit.disabled ? byId('predict-column-fill-cancel') : fillSubmit).focus({ preventScroll: true });
      }
    });
  }

  // reading: the promise of a file, or of another sheet of this one. Resolves whether it was taken.
  function takeReadFill(reading) {
    var serial = ++fillSerial;
    var output = shownOutput;
    isReadingFill = true;
    webui.setAlertText(byId('predict-column-fill-error'), '');
    if (fill) {
      renderFill();
    }
    return reading.then(function (file) {
      if (serial !== fillSerial) {
        return false;
      }
      refuseManyColumns(file);
      fill = Object.assign(fillOf(file, output.settings), { output: output });
      isReadingFill = false;
      webui.textList.drawSheets('predict-column-fill', file);
      renderFill();
      return true;
    }).catch(function (error) {
      if (serial === fillSerial) {
        isReadingFill = false;
        webui.setAlertText(byId('predict-column-fill-error'), error.message);
        if (fill) {
          webui.textList.drawSheets('predict-column-fill', fill.file);
          renderFill();
        }
      }
    });
  }

  function fillProblem() {
    if (isReadingFill) {
      return webui.textList.READING_TEXT;
    }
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

  // ---------------------------------------------------------------- trying values

  // The smallest and the largest number of a column, {lowest, highest} as its cells write them; null without one.
  function rangeOf(table, columnPos) {
    var range = null;
    table.rows.forEach(function (row) {
      var cell = row[columnPos];
      if (cell) {
        var number = csvTable.numberOf(cell, table.decimal);
        range = range || { lowest: cell, highest: cell };
        range.lowest = number < csvTable.numberOf(range.lowest, table.decimal) ? cell : range.lowest;
        range.highest = number > csvTable.numberOf(range.highest, table.decimal) ? cell : range.highest;
      }
    });
    return range;
  }

  function categoryOption(value) {
    return new Option(excerpt(value, 60), value);
  }

  // The field of an input of the encoder: {input, columnPos of the table, control, note, range, otherValue}.
  function createField(input, inputPos, table) {
    var element = webui.cloneTemplate('tpl-predict-column-try');
    var isNumber = input.type === 'number';
    var control = columnPart(element, input.type);
    var field = { input: input, control: control, note: columnPart(element, 'note'),
      columnPos: table.columns.findIndex(function (column) { return column.name === input.name; }) };
    control.id = 'predict-column-try-field-' + inputPos;
    field.note.id = control.id + '-note';
    control.setAttribute('aria-describedby', field.note.id);
    columnPart(element, 'name').htmlFor = control.id;
    columnPart(element, 'name').textContent = input.name;
    columnPart(element, isNumber ? 'category' : 'number').remove();
    if (isNumber) {
      field.range = rangeOf(table, field.columnPos);
      // The number keys of a phone may have no minus.
      control.inputMode = field.range && field.range.lowest.charAt(0) === '-' ? 'text' : 'decimal';
    } else {
      field.otherValue = csvTable.uniqueName('Another value', new Set(input.values));
      control.append.apply(control, [new Option(EMPTY_CELL + ' (empty)', '')].concat(input.values.slice().sort(function (first, second) {
        return first.localeCompare(second, undefined, { numeric: true });
      }).map(categoryOption), categoryOption(field.otherValue)));
    }
    control.addEventListener('input', renderTry);
    byId('predict-column-try-fields').append(element);
    return field;
  }

  function cellOf(field) {
    return field.control.value.trim();
  }

  function isWrongNumber(field) {
    var cell = cellOf(field);
    return field.input.type === 'number' && cell !== '' && !csvTable.isNumber(cell, trying.table.decimal);
  }

  function numberNote(field, cell) {
    var input = field.input;
    var mark = trying.table.decimal;
    var number = csvTable.numberOf(cell, mark);
    if (input.scale === 0) {
      return 'Every number here gives the same answer: the predictor did not learn from different numbers.';
    }
    var isOutside = field.range && (number < csvTable.numberOf(field.range.lowest, mark) || number > csvTable.numberOf(field.range.highest, mark));
    return [isOutside ? 'The table has numbers from ' + field.range.lowest + ' to ' + field.range.highest + '. The answer may be wrong for ' +
      excerpt(cell, 30) + '.' : '',
    Math.abs(number - input.mean) <= MAX_SCALES * input.scale ? ''
      : 'Every ' + (number > input.mean ? 'larger' : 'smaller') + ' number gives the same answer.'].filter(Boolean).join(' ');
  }

  // What the user must know about the value of a field, or ''.
  function fieldNote(field) {
    var input = field.input;
    var cell = cellOf(field);
    if (!cell) {
      return input.has_missing ? '' : 'Never empty in the rows the predictor learned from, so an empty field tells it nothing.';
    }
    if (isWrongNumber(field)) {
      return 'Not a number. The decimal mark is "' + trying.table.decimal + '".';
    }
    if (input.type === 'number') {
      return numberNote(field, cell);
    }
    if (input.values.indexOf(cell) >= 0) {
      return '';
    }
    var isAnyOther = cell === field.otherValue;
    var name = isAnyOther ? 'other values' : '“' + excerpt(cell, 40) + '”';
    return !input.has_other ? 'The predictor has not learned ' + name + ', so this tells it nothing.'
      : isAnyOther ? 'Stands for every value that is not in this list.'
        : 'The predictor does not know ' + name + ' and treats it like every other unknown value.';
  }

  function fieldNames(fields) {
    return fields.slice(0, 5).map(function (field) { return '"' + excerpt(field.input.name, 40) + '"'; }).join(', ') +
      (fields.length > 5 ? ' and ' + (fields.length - 5) + ' more' : '');
  }

  function renderTry() {
    var wrongFields = trying.fields.filter(isWrongNumber);
    trying.fields.forEach(function (field) {
      var isWrong = wrongFields.indexOf(field) >= 0;
      webui.setTextIfChanged(field.note, fieldNote(field));
      field.control.classList.toggle('is-invalid', isWrong);
      field.control.setAttribute('aria-invalid', String(isWrong));
    });
    webui.setDisabledReason(trySubmit, 'form', wrongFields.length === 0 ? '' : 'Not a number: ' + fieldNames(wrongFields) + '.');
    var isOld = trying.tries.length > 0 && trying.tries[0].cells.join('\n') !== trying.fields.map(cellOf).join('\n');
    byId('predict-column-try-old').hidden = !isOld;
    byId('predict-column-try-answer').classList.toggle('is-old', isOld);
  }

  function takeRow() {
    var rowCount = trying.table.rows.length;
    var rowNumber = Number(tryRowInput.value);
    var isRow = Number.isInteger(rowNumber) && rowNumber >= 1 && rowNumber <= rowCount;
    webui.setAlertText(byId('predict-column-try-row-error'), isRow ? '' : 'Type a row number from 1 to ' + rowCount.toLocaleString('en-US') + '.');
    tryRowInput.classList.toggle('is-invalid', !isRow);
    if (isRow) {
      trying.fields.forEach(function (field) {
        var cell = trying.table.rows[rowNumber - 1][field.columnPos];
        if (field.input.type === 'category' && !Array.from(field.control.options).some(function (option) { return option.value === cell; })) {
          field.control.append(categoryOption(cell));
        }
        field.control.value = cell;
      });
      renderTry();
    }
    return isRow;
  }

  function drawTries() {
    var target = trying.encoder.target;
    var isNumber = target.type === 'number';
    var headGroup = document.createElement('thead');
    var body = document.createElement('tbody');
    var head = headGroup.insertRow();
    addCell(head, 'th', target.name, isNumber);
    if (!isNumber) {
      addCell(head, 'th', 'Confidence', true);
    }
    trying.fields.forEach(function (field) { addCell(head, 'th', excerpt(field.input.name, 40), field.input.type === 'number'); });
    head.childNodes.forEach(function (cell) { cell.scope = 'col'; });
    trying.tries.forEach(function (tried) {
      var row = body.insertRow();
      addCell(row, 'td', tried.answer, isNumber);
      if (!isNumber) {
        addCell(row, 'td', percentOf(tried.confidence), true);
      }
      trying.fields.forEach(function (field, fieldPos) {
        addCell(row, 'td', tried.cells[fieldPos] || EMPTY_CELL, field.input.type === 'number');
      });
    });
    byId('predict-column-tries').replaceChildren(headGroup, body);
    byId('predict-column-tries-scroll').scrollTo(0, 0);
    byId('predict-column-tries-box').hidden = trying.tries.length === 0;
  }

  function drawAnswer() {
    var tried = trying.tries[0];
    byId('predict-column-try-answer').hidden = !tried;
    if (tried) {
      var info = trying.output.info;
      var answer = document.createElement('strong');
      answer.textContent = tried.answer;
      byId('predict-column-try-warning').textContent = info.is_better ? '' : qualityText(info, trying.table.decimal);
      byId('predict-column-try-value').replaceChildren(trying.encoder.target.name + ': ', answer);
      byId('predict-column-try-detail').textContent = [tried.confidence === null ? '' : 'Confidence ' + percentOf(tried.confidence) + '.',
        info.is_better ? scoreText(info, trying.table.decimal) : '',
        tried.notedFields.length === 0 ? '' : 'See the notes at ' + fieldNames(tried.notedFields) + '.'].filter(Boolean).join(' ');
    }
  }

  function sendTry() {
    var sent = trying;
    if (trySubmit.disabled || sent.isSending) {
      return;
    }
    var cells = sent.fields.map(cellOf);
    // The note of a column with one number says nothing about the values typed.
    var notedFields = sent.fields.filter(function (field) { return field.input.scale !== 0 && fieldNote(field); });
    sent.isSending = true;
    webui.api.post(PATH + '/' + encodeURIComponent(sent.output.id) + '/try', { decimal: sent.table.decimal,
      columns: sent.fields.map(function (field) { return field.input.name; }), rows: [cells] }).then(function (reply) {
      if (sent === trying) {
        sent.tries = [Object.assign({ cells: cells, notedFields: notedFields }, reply.prediction)].concat(sent.tries).slice(0, MAX_TRIES);
        webui.setAlertText(byId('predict-column-try-error'), '');
        drawAnswer();
        drawTries();
        renderTry();
        byId('predict-column-try-answer').scrollIntoView({ block: 'nearest' });
        webui.announce([byId('predict-column-try-value').textContent + '.', byId('predict-column-try-warning').textContent,
          byId('predict-column-try-detail').textContent].filter(Boolean).join(' '));
      }
    }).catch(function (error) {
      if (sent === trying) {
        webui.setAlertText(byId('predict-column-try-error'), error.message);
      }
    }).then(function () { sent.isSending = false; });
  }

  function setTryShown(isShown) {
    tryPanel.hidden = !isShown;
    tryButton.setAttribute('aria-expanded', String(isShown));
  }

  // For the drawn table. The same one drawn again keeps the values and the tries.
  function renderTryFor(output, table) {
    tryButton.hidden = !hasPredictor(output);
    if (trying && output && trying.output.id === output.id) {
      trying.output = output;
      return;
    }
    trying = { output: output, table: table, encoder: null, fields: [], tries: [], isReading: false, isSending: false };
    setTryShown(false);
    ['predict-column-try-open-error', 'predict-column-try-row-error', 'predict-column-try-error'].forEach(function (id) {
      webui.setAlertText(byId(id), '');
    });
    byId('predict-column-try-fields').replaceChildren();
    byId('predict-column-try-answer').hidden = true;
    byId('predict-column-tries-box').hidden = true;
  }

  function toggleTry() {
    var opened = trying;
    if (opened.encoder) {
      setTryShown(tryPanel.hidden);
    } else if (!opened.isReading) {
      opened.isReading = true;
      webui.setAlertText(byId('predict-column-try-open-error'), '');
      webui.api.get(opened.output.encoder_url).then(function (encoder) {
        if (opened === trying) {
          opened.encoder = encoder;
          opened.fields = encoder.inputs.map(function (input, inputPos) { return createField(input, inputPos, opened.table); });
          tryRowInput.max = opened.table.rows.length;
          tryRowInput.value = 1;
          takeRow();
          setTryShown(true);
        }
      }).catch(function (error) {
        if (opened === trying) {
          webui.setAlertText(byId('predict-column-try-open-error'), error.message);
        }
      }).then(function () {
        opened.isReading = false;
        if (opened === trying && !tryPanel.hidden) {
          tryPanel.scrollIntoView({ block: 'nearest' });
        }
      });
    }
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
  sheetSelect.addEventListener('change', function () {
    takeRead(chosen.readSheet(Number(sheetSelect.value)));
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
  fillSheetSelect.addEventListener('change', function () {
    takeReadFill(fill.file.readSheet(Number(fillSheetSelect.value)));
  });
  fillMarkSelect.addEventListener('change', function () {
    fill.mark = fillMarkSelect.value;
    renderFill();
  });
  fillSubmit.addEventListener('click', sendFill);
  byId('predict-column-fill-cancel').addEventListener('click', function () {
    closeFill();
    fillButton.focus();
  });

  tryButton.addEventListener('click', toggleTry);
  tryPanel.addEventListener('submit', function (event) {
    event.preventDefault();
    sendTry();
  });
  byId('predict-column-try-take').addEventListener('click', function () {
    if (!takeRow()) {
      tryRowInput.focus();
    }
  });
  tryRowInput.addEventListener('keydown', function (event) {
    if (event.key === 'Enter') {
      event.preventDefault();
      takeRow();
    }
  });

  renderChoice();
  job.start();
})();
