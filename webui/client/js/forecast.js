/*
 * forecast.js -- the Forecast a Column screen (no model from Models): a CSV or Excel file read in the page (csv-table.js), one of
 * its number columns, the dates of its rows, and a job that continues the numbers with a small network or, when that is no
 * better, a simple method (POST /api/forecast). webui.tableJob follows the job and shows the saved tables. All texts of
 * the file are inserted as text. See docs/CLIENT.md "Forecast a Column".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var amountText = csvTable.amountText;
  var excerpt = webui.taskScreen.excerpt;
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/forecast';
  var DEFAULT_HORIZON = 12;
  var NO_COLUMN = -1;
  // The page reads every column; more would stop it for seconds.
  var MAX_COLUMNS = 1000;
  // The rows of the history in the chart: so many for each row to forecast, within these limits.
  var CHART_ROWS_PER_STEP = 4;
  var CHART_ROWS_MIN = 50;
  var CHART_ROWS_MAX = 200;
  // Room for a date with seconds and time zone, such as 2020-01-01 12:00:00Z.
  var CHART_LABEL_CHARS = 20;
  // From this share of different values on, a column of texts can name the rows.
  var ROW_NAME_SHARE = 0.9;
  // 2025, 202511 or 20251101: numbers that may be dates, also when csvTable.datesOf does not read them.
  var DATE_LIKE_NUMBER = /^(19|20)\d{2}(\d{2}){0,2}$/;

  var screen = byId('screen-forecast');
  var fileInput = byId('forecast-file');
  var headerBox = byId('forecast-header');
  var markSelect = byId('forecast-decimal');
  var targetSelect = byId('forecast-target');
  var labelSelect = byId('forecast-label');
  var sheetSelect = byId('forecast-sheet');
  var horizonInput = byId('forecast-horizon');
  var seasonInput = byId('forecast-season');
  var orderInputs = [byId('forecast-order-last'), byId('forecast-order-first')];

  // The chosen file of webui.textList.readFile, its table (csvTable.create), decimal
  // (csvTable.decimalOf), mark, columns (csvTable.describeColumn), dates by column (csvTable.datesOf), target and label,
  // NO_COLUMN for none, newestByUser ('last', 'first' or '', the answer to "Which row is the newest?"), and series (seriesOf);
  // null without one.
  var chosen = null;
  var fileSerial = 0;         // a file read before the last choice is dropped
  var isReading = false;
  var isHorizonByUser = false;
  var chart = webui.lineChart.create(byId('forecast-chart'));

  var job = webui.tableJob.create('forecast', {
    jobKind: 'forecast',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The forecast was not made.',
      partlyDone: 'The forecast was not made.',
      heading: 'Forecast',
      headingBefore: 'Forecast from before'
    },
    problem: formProblem,
    onLimits: renderChoice,
    request: forecastRequest,
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return 'The forecast is ready. ' + qualityText(shownJob.result.output.info, '.'); },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      automaticName: function (info, output) {
        return [info.preview, outputSource(output).name].filter(Boolean).join(' · ') || 'Forecast';
      },
      draw: drawTable,
      savedRows: savedRows,
      csvName: function (output) {
        var name = outputSource(output).name;
        return name ? webui.taskScreen.baseName(name) + '-forecast' : 'forecast';
      },
      deleteText: function () { return 'The forecast and the numbers it was made from are deleted from the server.'; }
    }
  });

  // ---------------------------------------------------------------- the file and its columns

  function allColumns() {
    return chosen.table.names.map(function (unused, columnPos) { return columnPos; });
  }

  function cellsOf(columnPos) {
    return chosen.table.rows.map(function (row) { return row[columnPos]; });
  }

  function numberColumns() {
    return allColumns().filter(function (columnPos) { return chosen.columns[columnPos].isNumber; });
  }

  // Reads the table again after a new file or a change of "The first line has the column names".
  function readTable() {
    chosen.table = csvTable.create(chosen, headerBox.checked);
    chosen.decimal = csvTable.decimalOf(chosen.table, allColumns(), chosen);
    chosen.dates = allColumns().map(function (columnPos) { return csvTable.datesOf(cellsOf(columnPos)); });
    chosen.newestByUser = '';
    readNumbers(chosen.userMark || chosen.decimal.mark);
  }

  // mark decides which columns have numbers.
  function readNumbers(mark) {
    chosen.mark = mark;
    chosen.columns = allColumns().map(function (columnPos) {
      return csvTable.describeColumn(chosen.table, columnPos, mark, 0);
    });
    var numbers = numberColumns();
    if (!chosen.isTargetByUser || numbers.indexOf(chosen.target) < 0) {
      // 20251101 and 2025 are numbers too.
      var undated = numbers.filter(function (columnPos) { return !chosen.dates[columnPos]; });
      var likely = undated.find(function (columnPos) { return chosen.columns[columnPos].type === 'number'; });
      chosen.target = [likely, undated[0], numbers[0], NO_COLUMN].find(function (columnPos) { return columnPos !== undefined; });
    }
    chooseLabel();
    drawChoices();
    onSeriesChange();
  }

  // Whether the column can name the rows, such as dates that are not read: texts with a digit in every row, nearly all different.
  function hasRowNames(columnPos) {
    var column = chosen.columns[columnPos];
    return !column.isNumber && column.counts.size >= ROW_NAME_SHARE * chosen.table.rows.length &&
      cellsOf(columnPos).every(function (cell) { return /\d/.test(cell); });
  }

  // Suggests the dates or names of the rows, unless the user chose them.
  function chooseLabel() {
    if (chosen.isLabelByUser && chosen.label !== chosen.target) {
      return;
    }
    var others = allColumns().filter(function (columnPos) { return columnPos !== chosen.target; });
    var dated = others.find(function (columnPos) { return chosen.dates[columnPos]; });
    var named = dated !== undefined ? dated : others.find(hasRowNames);
    chosen.isLabelByUser = false;
    setLabel(named !== undefined ? named : NO_COLUMN);
  }

  // An answer about the newest row belongs to the labels it showed.
  function setLabel(columnPos) {
    if (chosen.label !== columnPos) {
      chosen.newestByUser = '';
    }
    chosen.label = columnPos;
  }

  function hasDates() {
    return chosen.label >= 0 && Boolean(chosen.dates[chosen.label]);
  }

  // Whether the column may tell the order of the rows, read as dates or not, such as Jan and Feb, or years that repeat.
  function mayHaveDates(columnPos) {
    var column = chosen.columns[columnPos];
    return column.counts.size > 1 && (!column.isNumber || Array.from(column.counts.keys()).every(function (cell) {
      return DATE_LIKE_NUMBER.test(cell);
    }));
  }

  // 'last' or 'first', the place of the newest row when no dates tell it; '' until the user answers. It is the last one without
  // labels when no other column may have dates.
  function newestRow() {
    return chosen.newestByUser || (chosen.label >= 0 || allColumns().some(function (columnPos) {
      return columnPos !== chosen.target && mayHaveDates(columnPos);
    }) ? '' : 'last');
  }

  function drawChoices() {
    function optionOf(columnPos) {
      return new Option(excerpt(chosen.table.names[columnPos], 60), columnPos);
    }
    targetSelect.replaceChildren.apply(targetSelect, numberColumns().map(optionOf));
    labelSelect.replaceChildren.apply(labelSelect, [new Option('None', NO_COLUMN)].concat(allColumns().map(optionOf)));
  }

  // The rows to send, oldest first, from the first to the last number of the target: {values, labels, rowNumbers of the
  // file, leadingCount and trailingCount of the rows left out, dates, isReversed, labelAt(step) of a row to forecast}.
  function seriesOf() {
    var values = cellsOf(chosen.target);
    var labels = chosen.label < 0 ? [] : cellsOf(chosen.label);
    var rowNumbers = chosen.table.rowNumbers.slice();
    var dates = hasDates() ? chosen.dates[chosen.label] : null;
    var isReversed = dates ? dates.order === 'newest first' : newestRow() === 'first';
    if (isReversed) {
      [values, labels, rowNumbers].forEach(function (cells) { cells.reverse(); });
      dates = dates && csvTable.datesOf(labels);
    }
    var firstPos = values.findIndex(Boolean);
    var endPos = values.length;
    while (endPos > 0 && !values[endPos - 1]) {
      endPos--;
    }
    return {
      values: values.slice(firstPos, endPos),
      labels: labels.slice(firstPos, endPos),
      rowNumbers: rowNumbers.slice(firstPos, endPos),
      leadingCount: firstPos,
      trailingCount: values.length - endPos,
      dates: dates,
      isReversed: isReversed,
      labelAt: function (step) {
        return labels[endPos + step] || (dates && dates.isEven ? dates.textAt(endPos + step) : '+' + (step + 1));
      }
    };
  }

  function onSeriesChange() {
    chosen.series = chosen.target < 0 ? null : seriesOf();
    renderChoice();
  }

  // ---------------------------------------------------------------- the form

  function mostHorizon(max) {
    return Math.min(max.max_horizon, Math.floor(chosen.series.values.length / max.rows_per_step));
  }

  // The columns that look like numbers but cannot be chosen.
  function targetNote() {
    var texts = allColumns().filter(function (columnPos) {
      return chosen.columns[columnPos].isMostlyNumbers && !chosen.dates[columnPos];
    }).map(function (columnPos) {
      var badRow = chosen.columns[columnPos].badRow;
      return excerpt(chosen.table.names[columnPos], 40) + ' (row ' + chosen.table.rowNumbers[badRow] + ' of the file has "' +
        excerpt(chosen.table.rows[badRow][columnPos], 30) + '")';
    });
    return texts.length === 0 ? '' : 'Not in this list, because a cell is not a number: ' + texts.slice(0, 3).join(', ') +
      (texts.length > 3 ? ' and ' + (texts.length - 3) + ' more' : '') + '.';
  }

  function labelNote() {
    var series = chosen.series;
    var dates = series.dates;
    return [
      !dates && chosen.label >= 0 ? 'These are not read as dates, so the new rows are called +1, +2 and so on.' : '',
      dates && series.isReversed ? 'The newest row is first in this file, so the rows are read from the bottom up.' : '',
      dates && dates.order !== 'mixed' && !dates.isEven ? 'The dates are not evenly spaced, so each row counts as one step.' : ''
    ].filter(Boolean).join(' ');
  }

  function rowsNote() {
    var series = chosen.series;
    var gapCount = series.values.filter(function (value) { return !value; }).length;
    return [
      !series.leadingCount ? '' : count(series.leadingCount, 'row') + ' before the first number ' +
        (series.leadingCount === 1 ? 'is' : 'are') + ' left out.',
      !series.trailingCount ? '' : (series.trailingCount === 1 ? 'The last row has' : 'The last ' + count(series.trailingCount, 'row') +
        ' have') + ' no number, so the forecast starts there.',
      !gapCount ? '' : count(gapCount, 'empty cell') + (gapCount === 1 ? ' gets' : ' get') + ' a straight line between the numbers around ' +
        (gapCount === 1 ? 'it.' : 'them.')
    ].filter(Boolean).join(' ');
  }

  function planText() {
    var max = job.limits();
    if (!max || formProblem(max)) {
      return '';
    }
    var series = chosen.series;
    var horizon = Number(horizonInput.value);
    function rangeText(first, last) {
      return first === last ? excerpt(first, 40) : excerpt(first, 40) + ' to ' + excerpt(last, 40);
    }
    var hasDates = Boolean(series.dates) && series.labels[0] && series.labels[series.labels.length - 1];
    return 'Learns from ' + count(series.values.length, 'row') + (hasDates
      ? ' (' + rangeText(series.labels[0], series.labels[series.labels.length - 1]) + ')' : '') + ' and forecasts ' +
      (hasDates && series.dates.isEven ? rangeText(series.labelAt(0), series.labelAt(horizon - 1))
        : horizon === 1 ? 'the next row' : 'the next ' + count(horizon, 'row')) + '. ' + rowsNote();
  }

  // Asks for the newest row when no dates tell it, with the labels of the first and the last row of the file.
  function renderOrder() {
    var labels = chosen.label < 0 ? [] : cellsOf(chosen.label);
    byId('forecast-order').hidden = !chosen.series || hasDates();
    orderInputs.forEach(function (input) {
      var label = labels[input.value === 'first' ? 0 : labels.length - 1];
      input.checked = input.value === newestRow();
      byId(input.id + '-label').textContent = 'The ' + input.value + ' row' + (label ? ' (' + excerpt(label, 40) + ')' : '');
    });
  }

  function renderChoice() {
    byId('forecast-drop').setAttribute('data-state', chosen ? 'chosen' : 'empty');
    byId('forecast-table').hidden = !chosen;
    if (chosen) {
      var numberLike = allColumns().filter(function (columnPos) {
        return !chosen.dates[columnPos] && (chosen.columns[columnPos].isNumber || chosen.columns[columnPos].isMostlyNumbers);
      });
      if (!isHorizonByUser && chosen.series && job.limits()) {
        horizonInput.value = Math.max(1, Math.min(DEFAULT_HORIZON, mostHorizon(job.limits())));
      }
      byId('forecast-file-name').textContent = chosen.name;
      byId('forecast-file-size').textContent = count(chosen.table.rows.length, 'row') + ', ' + count(chosen.columnCount, 'column');
      webui.setTextIfChanged(byId('forecast-file-note'), csvTable.fileNote(chosen.table));
      csvTable.renderDecimal('forecast-decimal', chosen.table, numberLike, chosen.decimal, chosen.mark);
      targetSelect.value = chosen.target;
      targetSelect.disabled = chosen.target < 0;
      labelSelect.value = chosen.label;
      Array.from(labelSelect.options).forEach(function (option) { option.disabled = option.value === targetSelect.value; });
      webui.setTextIfChanged(byId('forecast-target-note'), targetNote());
      webui.setTextIfChanged(byId('forecast-label-note'), chosen.series ? labelNote() : '');
      renderOrder();
      webui.setTextIfChanged(byId('forecast-plan'), planText());
    }
    job.renderForm();
  }

  // ---------------------------------------------------------------- what cannot be sent

  // The first gap longer than the server fills, in rows of the file; ''.
  function gapProblem(series, name, max) {
    var emptyCount = 0;
    var gapStart = 0;
    for (var rowPos = 0; rowPos < series.values.length; rowPos++) {
      if (!series.values[rowPos]) {
        emptyCount++;
      } else {
        if (rowPos - gapStart > max.max_gap_rows) {
          var ends = [series.rowNumbers[gapStart], series.rowNumbers[rowPos - 1]].sort(function (rowA, rowB) { return rowA - rowB; });
          return 'Rows ' + ends[0] + ' to ' + ends[1] + ' of the file have no number in ' + name +
            '. Fill them in the file, or use a part of the file without gaps.';
        }
        gapStart = rowPos + 1;
      }
    }
    return emptyCount * 100 <= max.max_filled_percent * series.values.length ? '' : name + ' has no number in ' +
      emptyCount.toLocaleString('en-US') + ' of ' + count(series.values.length, 'row') + ', which is more than ' + max.max_filled_percent +
      '%. Fill them in the file, or use a part of the file with fewer gaps.';
  }

  function seriesProblem(max) {
    var series = chosen.series;
    var name = '"' + excerpt(chosen.table.names[chosen.target], 40) + '"';
    var rowCount = series.values.length;
    if (series.dates && series.dates.order === 'mixed') {
      return 'The dates are not in order. Sort the file by date, oldest first.';
    }
    if (rowCount < max.min_rows) {
      return 'A forecast needs at least ' + max.min_rows + ' rows. ' + name + ' has ' + rowCount.toLocaleString('en-US') + '.';
    }
    if (rowCount > max.max_rows) {
      return 'A forecast can use up to ' + max.max_rows.toLocaleString('en-US') + ' rows. ' + name + ' has ' +
        rowCount.toLocaleString('en-US') + '. Remove the oldest rows in the file.';
    }
    var longPos = series.labels.findIndex(function (label) { return webui.textList.charCount(label) > max.max_cell_chars; });
    if (longPos >= 0) {
      return 'Row ' + series.rowNumbers[longPos] + ' of the file has a date or name longer than ' +
        max.max_cell_chars.toLocaleString('en-US') + ' characters. Choose another column for the dates or names.';
    }
    var values = Array.from(chosen.columns[chosen.target].counts.keys());
    return gapProblem(series, name, max) || (values.some(function (value) {
      return csvTable.numberOf(value, chosen.mark) !== csvTable.numberOf(values[0], chosen.mark);
    }) ? '' : 'Every row has the same number in ' + name + ', so there is nothing to forecast. Choose another column.');
  }

  // Whether a filled number field has a whole number from 1 to most.
  function isWholeUpTo(input, most) {
    var number = Number(input.value);
    return Number.isInteger(number) && number >= 1 && number <= most;
  }

  function fieldProblem(max) {
    var rowsText = 'With ' + count(chosen.series.values.length, 'row') + ', ';
    var mostRows = mostHorizon(max);
    var mostSeason = Math.min(max.max_season, Math.floor(chosen.series.values.length / max.season_repeats));
    if (!isWholeUpTo(horizonInput, mostRows)) {
      return rowsText + '1 to ' + mostRows + ' rows can be forecast. Correct "Rows to forecast".';
    }
    // A text that is no number reads as an empty field.
    var isSeasonGiven = seasonInput.value !== '' || seasonInput.validity.badInput;
    return !isSeasonGiven || isWholeUpTo(seasonInput, mostSeason) ? '' : rowsText + 'a pattern can repeat every 2 to ' + mostSeason +
      ' rows. Correct "Repeats every … rows", or leave it empty.';
  }

  // The first reason why Start is off, or ''. max: the limits of the server, null until they are read.
  function formProblem(max) {
    if (isReading) {
      return webui.textList.READING_TEXT;
    }
    if (!chosen) {
      return 'Choose a CSV or Excel file first.';
    }
    if (chosen.table.rows.length === 0) {
      return 'This file has no rows below the column names. Choose another file.';
    }
    if (!chosen.series) {
      return 'No column of this file has only numbers. Correct the file, or choose another one.';
    }
    return max ? seriesProblem(max) || (hasDates() || newestRow() ? '' : 'Choose which row is the newest.') || fieldProblem(max) : '';
  }

  function forecastRequest() {
    var series = chosen.series;
    var names = chosen.table.names;
    var horizon = Number(horizonInput.value);
    var hasLabels = chosen.label >= 0;
    return webui.tableJob.sizedRequest(PATH, {
      name: webui.fileChoice.displayName(chosen.name),
      decimal: chosen.mark,
      column: names[chosen.target],
      label_column: hasLabels ? names[chosen.label] : null,
      values: series.values,
      labels: series.labels,
      future_labels: hasLabels ? Array.from({ length: horizon }, function (unused, step) { return series.labelAt(step); }) : [],
      horizon: horizon,
      season: Number(seasonInput.value)
    }, job.limits().max_body_bytes, function (maxText) {
      return 'The table is larger than ' + maxText + '. Remove the oldest rows in the file, then choose it again.';
    });
  }

  function refuseManyColumns(file) {
    if (file.columnCount > MAX_COLUMNS) {
      throw new Error('A file can have up to ' + MAX_COLUMNS.toLocaleString('en-US') + ' columns here. This file has ' +
        file.columnCount.toLocaleString('en-US') + '. Remove some in the file.');
    }
  }

  function takeFiles(files) {
    takeRead(csvTable.readCsv(files, true, refuseManyColumns));
  }

  // reading: the promise of a file, or of another sheet of this one.
  function takeRead(reading) {
    var serial = ++fileSerial;
    isReading = true;
    webui.setAlertText(byId('forecast-file-error'), '');
    job.renderForm();
    reading.then(function (file) {
      if (serial !== fileSerial) {
        return;
      }
      refuseManyColumns(file);
      isReading = false;
      chosen = Object.assign(file, { target: NO_COLUMN, isTargetByUser: false, label: NO_COLUMN, isLabelByUser: false, newestByUser: '',
        userMark: '' });
      webui.textList.drawSheets('forecast', chosen);
      headerBox.checked = file.rows.length > 1;
      readTable();
      webui.announce(file.name + ' has ' + count(chosen.table.rows.length, 'row') + ' and ' + count(file.columnCount, 'column') + '.');
      if (document.activeElement === document.body) {
        byId('forecast-choose-other').focus({ preventScroll: true });
      }
    }).catch(function (error) {
      if (serial === fileSerial) {
        isReading = false;
        webui.setAlertText(byId('forecast-file-error'), error.message);
        if (chosen) {
          // Back to the sheet the table is from.
          webui.textList.drawSheets('forecast', chosen);
        }
        renderChoice();
      }
    });
  }

  // ---------------------------------------------------------------- the result

  function qualityText(info, mark) {
    var simple = info.method === 'season' ? 'the last season' : 'the last value';
    return info.is_better ? 'Off by ' + amountText(info.network_error, mark) + ' on average in the last ' + count(info.held_out_rows, 'row') +
      ', which it had not seen. Repeating the last value would be off by ' + amountText(info.last_value_error, mark) +
      (info.season_error === null ? '' : '; repeating the last season, by ' + amountText(info.season_error, mark)) + '.'
      : 'The network did not do better than simply repeating ' + simple + ', so this forecast repeats ' + simple + '.';
  }

  function figuresText(info, mark) {
    return info.is_better ? '' : 'Off on average in the last ' + count(info.held_out_rows, 'row') + ', which the network had not seen: the network by ' +
      amountText(info.network_error, mark) + ', repeating the last value by ' + amountText(info.last_value_error, mark) +
      (info.season_error === null ? '' : ', repeating the last season by ' + amountText(info.season_error, mark)) + '.';
  }

  function patternText(info) {
    return [
      info.season_source === 'none' ? 'No repeating pattern was found.'
        : info.season > 1 ? 'The pattern repeats every ' + count(info.season, 'row') + (info.season_source === 'found' ? ', found automatically.' : ', as you typed.')
          : '',
      !info.filled_gaps ? '' : count(info.filled_gaps, 'empty cell') + (info.filled_gaps === 1 ? ' was' : ' were') +
        ' filled with a straight line, and not measured.'
    ].filter(Boolean).join(' ');
  }

  // The name of a row to forecast; without names the rows are counted on.
  function stepLabel(table, step) {
    return table.future_labels[step] || String(table.values.length + step + 1);
  }

  function drawRows(table) {
    var head = document.createElement('tr');
    var body = document.createElement('tbody');
    var headGroup = document.createElement('thead');
    csvTable.addCell(head, 'th', table.label_column || 'Row');
    ['Forecast', 'Lowest likely', 'Highest likely'].forEach(function (name) { csvTable.addCell(head, 'th', name, true); });
    head.childNodes.forEach(function (cell) { cell.scope = 'col'; });
    body.append.apply(body, table.forecast.map(function (forecast, step) {
      var row = document.createElement('tr');
      csvTable.addCell(row, 'td', stepLabel(table, step));
      [forecast, table.low[step], table.high[step]].forEach(function (cell) { csvTable.addCell(row, 'td', cell, true); });
      return row;
    }));
    headGroup.append(head);
    byId('forecast-rows').replaceChildren(headGroup, body);
    byId('forecast-box').scrollTo(0, 0);
  }

  // The last rows of the history, then the forecast.
  function drawChart(table) {
    var rowCount = table.values.length;
    var shownCount = Math.min(rowCount, CHART_ROWS_MAX, Math.max(CHART_ROWS_MIN, CHART_ROWS_PER_STEP * table.forecast.length));
    var firstRow = rowCount - shownCount;
    var lastStep = table.forecast.length - 1;
    function numbersOf(cells) {
      return cells.map(function (cell) { return cell === '' ? null : csvTable.numberOf(cell, table.decimal); });
    }
    chart.draw({
      values: numbersOf(table.values.slice(firstRow)),
      forecast: numbersOf(table.forecast),
      low: numbersOf(table.low),
      high: numbersOf(table.high),
      rowLabels: table.values.slice(firstRow).map(function (unused, place) {
        return table.label_column ? excerpt(table.labels[firstRow + place], CHART_LABEL_CHARS) : String(firstRow + place + 1);
      }).concat(table.forecast.map(function (unused, step) { return excerpt(stepLabel(table, step), CHART_LABEL_CHARS); })),
      firstRowNumber: table.label_column ? 0 : firstRow + 1,
      mark: table.decimal,
      label: 'Chart of ' + excerpt(table.column, 40) + ': the last ' + count(shownCount, 'row') + ' and a forecast of ' +
        count(table.forecast.length, 'row') + '. It ends at ' + table.forecast[lastStep] + ', likely between ' + table.low[lastStep] +
        ' and ' + table.high[lastStep] + '. The table below has the numbers of the forecast.'
    });
    byId('forecast-chart-note').textContent = firstRow === 0 ? '' : 'The chart shows the last ' + shownCount + ' of ' +
      count(rowCount, 'row') + '.';
  }

  function drawTable(table, canCorrect, isReread, output) {
    var info = output.info;
    var quality = byId('forecast-quality');
    quality.classList.toggle('alert-success', info.is_better);
    quality.classList.toggle('alert-warning', !info.is_better);
    byId('forecast-quality-text').textContent = qualityText(info, table.decimal);
    byId('forecast-quality-figures').textContent = figuresText(info, table.decimal);
    byId('forecast-pattern-note').textContent = patternText(info);
    byId('forecast-range-note').textContent = 'In the last ' + count(info.held_out_rows, 'row') +
      ', about 8 of 10 values were inside a range this wide. The future can differ more. Those rows also chose the method, so expect somewhat larger errors on new rows.';
    drawChart(table);
    drawRows(table);
    return [table.column, count(table.forecast.length, 'row') + ' after ' + count(table.values.length, 'row'), outputSource(output).name]
      .filter(Boolean).join(' · ');
  }

  // Every row of the history, then the forecast. "+1" is a name: as a number, a spreadsheet would show 1.
  function savedRows(table) {
    var names = [table.label_column || csvTable.uniqueName('Row', new Set([table.column])), table.column];
    ['Forecast', 'Lowest likely', 'Highest likely'].forEach(function (name) {
      names.push(csvTable.uniqueName(name, new Set(names)));
    });
    function cellsOf(texts) {
      return texts.map(function (text) { return text === '' ? webui.csvFile.plainCell('') : csvTable.fileCell(text, table.decimal); });
    }
    return [names.map(webui.csvFile.textCell)].concat(table.values.map(function (value, rowPos) {
      return cellsOf([table.label_column ? table.labels[rowPos] : String(rowPos + 1), value, '', '', '']);
    }), table.forecast.map(function (forecast, step) {
      var label = stepLabel(table, step);
      return (/^\+\d+$/.test(label) ? [webui.csvFile.textCell(label)] : cellsOf([label]))
        .concat(cellsOf(['', forecast, table.low[step], table.high[step]]));
    }));
  }

  // ---------------------------------------------------------------- start

  ['forecast-choose', 'forecast-choose-other'].forEach(function (id) {
    byId(id).addEventListener('click', function () { fileInput.click(); });
  });
  csvTable.wireFileInput(fileInput, takeFiles);
  webui.fileChoice.wireFileDrop(screen, byId('forecast-drop'), function () {
    return !screen.hidden;
  }, function (event) {
    takeFiles(Array.from(event.dataTransfer.files));
  });
  webui.fileChoice.wireTablePaste(screen, takeFiles);
  sheetSelect.addEventListener('change', function () {
    takeRead(chosen.readSheet(Number(sheetSelect.value)));
  });
  headerBox.addEventListener('change', readTable);
  markSelect.addEventListener('change', function () {
    chosen.userMark = markSelect.value;
    readNumbers(chosen.userMark);
  });
  targetSelect.addEventListener('change', function () {
    chosen.target = Number(targetSelect.value);
    chosen.isTargetByUser = true;
    chooseLabel();
    onSeriesChange();
  });
  labelSelect.addEventListener('change', function () {
    setLabel(Number(labelSelect.value));
    chosen.isLabelByUser = true;
    onSeriesChange();
  });
  orderInputs.forEach(function (input) {
    input.addEventListener('change', function () {
      chosen.newestByUser = input.value;
      onSeriesChange();
    });
  });
  horizonInput.addEventListener('input', function () {
    isHorizonByUser = horizonInput.value !== '' || horizonInput.validity.badInput;
    webui.setTextIfChanged(byId('forecast-plan'), chosen ? planText() : '');
    job.renderForm();
  });
  seasonInput.addEventListener('input', renderChoice);

  renderChoice();
  job.acceptTables(takeFiles);
  job.start();
})();
