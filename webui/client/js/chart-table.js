/*
 * chart-table.js -- the Chart from a Table screen: a CSV or Excel file (table-file.js), the column with the labels, one to four
 * columns of numbers and the kind of chart, which table-chart.js draws; Save PNG and Save SVG.
 * Nothing goes to the server. All texts of the file are inserted as text. See docs/CLIENT.md "Chart from a Table".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var excerpt = webui.taskScreen.excerpt;
  var firstColumn = webui.tableFile.firstColumn;
  var NO_COLUMN = webui.tableFile.NO_COLUMN;

  var MAX_BAR_ROWS = 60;
  var MAX_POINT_ROWS = 2000;
  var LIMITS = { max_source_columns: 200, max_source_rows: Infinity, max_text_chars: Infinity, max_total_chars: Infinity };
  var MAX_LEFT_OUT_EXAMPLES = 5;
  var PNG_SCALE = 2;
  var PNG_FAILURE_TEXT = 'The picture could not be made. Save the chart as SVG instead.';
  var KIND_WORDS = { bars: 'Bars', horizontal: 'Horizontal bars', line: 'Line', points: 'Points' };

  var screen = byId('screen-chart-table');
  // The first one is "Numbers"; the others are optional.
  var valueSelects = [1, 2, 3, 4].map(function (number) { return byId('chart-table-value-' + number); });
  var markSelect = byId('chart-table-decimal');
  var kindSelect = byId('chart-table-kind');
  var titleInput = byId('chart-table-title');

  var optionsTable = null;    // the table whose names valueSelects have
  var isValueByUser = false;
  var isKindByUser = false;
  var userMarks = {};         // the decimal mark that the user chose for a column, by its position
  var areLabelsOrdered = false;
  var chart = webui.tableChart.create(byId('chart-table-chart'));

  var file = webui.tableFile.create('chart-table', {
    words: { item: 'cell', column: 'column with the labels', purpose: 'used' },
    dropScreen: screen,
    noColumnText: 'Row numbers',
    limits: function () { return LIMITS; },
    onReading: render,
    onChange: chooseColumns
  });

  function trimmedCells(columnPos) {
    return file.table().rows.map(function (row) { return row[columnPos].trim(); });
  }

  function chosenValues() {
    return valueSelects.map(function (select) { return Number(select.value); });
  }

  // Else the labels are the numbers of the rows in the file.
  function hasLabels() {
    return file.columnPos() !== NO_COLUMN;
  }

  // Runs after each change of the table or the labels: sets what the user did not choose.
  function chooseColumns(isNewFile) {
    var table = file.table();
    var columns = file.describeColumns();
    if (isNewFile) {
      isValueByUser = false;
      isKindByUser = false;
      userMarks = {};
      titleInput.value = '';
    }
    if (table !== optionsTable) {
      valueSelects.forEach(function (select, selectPos) {
        var value = isNewFile ? NO_COLUMN : select.value;
        select.replaceChildren.apply(select, (selectPos === 0 ? [] : [new Option('None', NO_COLUMN)]).concat(file.columnOptions()));
        select.value = value;
      });
      optionsTable = table;
    }
    if (!file.isColumnByUser()) {
      // A single filled column has the numbers of the chart.
      file.setColumnPos(columns.filter(isFilled).length < 2 ? NO_COLUMN : firstColumn(columns, isValueByUser ? chosenValues()[0] : NO_COLUMN, [
        function (column) { return isText(column) && column.emptyCount === 0 && column.cells.length > 1 && column.counts.size === column.cells.length; },
        function (column) { return column.hasDates; },
        isText,
        // Years, or the numbers of the rows.
        function (column) { return column.isNumber && column.type === 'ignore'; },
        isFilled
      ]));
    }
    if (!isValueByUser) {
      valueSelects[0].value = firstColumn(columns, file.columnPos(), [
        function (column) { return column.type === 'number'; },
        function (column) { return column.isMostlyNumbers && !column.hasDates; },
        function (column) { return column.isNumber; },
        function () { return true; }
      ]);
    }
    var labels = columns[file.columnPos()];
    areLabelsOrdered = !hasLabels() || labels.hasDates || labels.isNumber;
    if (!isKindByUser) {
      kindSelect.value = table.rows.length > MAX_BAR_ROWS || (hasLabels() && labels.hasDates) ? 'line' : 'bars';
    }
    render();
  }

  function isFilled(column) {
    return column.cells.length > 0;
  }

  function isText(column) {
    return isFilled(column) && !column.isNumber && !column.isMostlyNumbers;
  }

  function columnName(columnPos) {
    return '"' + excerpt(file.table().names[columnPos], 40) + '"';
  }

  // The first reason why there is no chart, or ''. numbers: of readNumbers.
  function problemOf(numbers) {
    var rowCount = file.table().rows.length;
    var isBars = kindSelect.value === 'bars' || kindSelect.value === 'horizontal';
    var columns = (hasLabels() ? [file.columnPos()] : []).concat(numbers.positions);
    var twice = columns.find(function (columnPos, place) { return columns.indexOf(columnPos) !== place; });
    var fileProblem = file.problem(LIMITS);
    if (fileProblem) {
      return fileProblem;
    }
    if (rowCount > (isBars ? MAX_BAR_ROWS : MAX_POINT_ROWS)) {
      return (isBars ? 'Bars show' : KIND_WORDS[kindSelect.value] + (kindSelect.value === 'line' ? ' shows' : ' show')) + ' up to ' +
        (isBars ? MAX_BAR_ROWS : MAX_POINT_ROWS).toLocaleString('en-US') + ' rows. This table has ' + rowCount.toLocaleString('en-US') + '. ' +
        (isBars && rowCount <= MAX_POINT_ROWS ? 'Choose Line, or add up the rows with Totals of a Table.' : 'Add up the rows with Totals of a Table.');
    }
    if (twice !== undefined) {
      return columnName(twice) + ' is chosen twice. Choose another column.';
    }
    var empty = numbers.series.find(function (series) { return series.values.every(function (value) { return value === null; }); });
    return !empty ? '' : 'No cell of ' + columnName(empty.columnPos) + ' is a number. Choose another column' +
      (!numbers.decimal.isFixed && empty.texts.some(function (text) { return csvTable.isNumber(text, numbers.mark === ',' ? '.' : ','); })
        ? ' or the other decimal mark.' : '.');
  }

  // {positions of the chosen columns, table of their trimmed cells, decimal of csvTable.decimalOf, mark, series}.
  function readNumbers() {
    var chosen = chosenValues();
    var positions = chosen.filter(function (columnPos) { return columnPos !== NO_COLUMN; });
    var table = { rows: file.table().rows.map(function (row) { return positions.map(function (columnPos) { return row[columnPos].trim(); }); }) };
    var decimal = csvTable.decimalOf(table, Array.from(positions.keys()), file.file());
    // A choice for one column stays when another column joins it.
    var mark = userMarks[positions.find(function (columnPos) { return userMarks[columnPos]; })] || decimal.mark;
    return {
      positions: positions, table: table, decimal: decimal, mark: mark,
      series: positions.map(function (columnPos, place) {
        var texts = table.rows.map(function (row) { return row[place]; });
        return {
          // The column of the second choice keeps its colour when the third one is taken away.
          slot: chosen.indexOf(columnPos) + 1,
          columnPos: columnPos,
          name: file.table().names[columnPos],
          texts: texts,
          values: texts.map(function (text) { return csvTable.isNumber(text, mark) ? csvTable.numberOf(text, mark) : null; })
        };
      })
    };
  }

  // "3 cells are not numbers and are left out: row 4 ("n/a"), row 9 ("?"), … 2 empty cells are left out."
  function leftOutText(series) {
    var emptyCount = 0;
    var others = [];
    series.forEach(function (column) {
      column.values.forEach(function (value, rowPos) {
        if (value === null && column.texts[rowPos]) {
          others.push('row ' + file.table().rowNumbers[rowPos].toLocaleString('en-US') + ' ("' + excerpt(column.texts[rowPos], 30) + '")');
        } else if (value === null) {
          emptyCount++;
        }
      });
    });
    return [
      others.length === 0 ? '' : count(others.length, 'cell') + (others.length === 1 ? ' is not a number and is' : ' are not numbers and are') +
        ' left out: ' + others.slice(0, MAX_LEFT_OUT_EXAMPLES).join(', ') + (others.length > MAX_LEFT_OUT_EXAMPLES ? ', …' : '.'),
      emptyCount === 0 ? '' : count(emptyCount, 'empty cell') + (emptyCount === 1 ? ' is' : ' are') + ' left out.'
    ].filter(Boolean).join(' ');
  }

  // "Price, Cost by Month"
  function titleOf(series) {
    return series.map(function (column) { return excerpt(column.name, 60); }).join(', ') +
      (hasLabels() ? ' by ' + excerpt(file.table().names[file.columnPos()], 60) : '');
  }

  // What a screen reader says for the picture.
  function chartLabel(series, labels, title) {
    return KIND_WORDS[kindSelect.value] + ': ' + title + '. ' + count(labels.length, 'row') + '. ' + series.map(function (column) {
      var lowestRow = -1;
      var highestRow = -1;
      column.values.forEach(function (value, rowPos) {
        if (value !== null) {
          lowestRow = lowestRow < 0 || value < column.values[lowestRow] ? rowPos : lowestRow;
          highestRow = highestRow < 0 || value > column.values[highestRow] ? rowPos : highestRow;
        }
      });
      return excerpt(column.name, 60) + ' goes from ' + column.texts[lowestRow] + ' (' + excerpt(labels[lowestRow], 40) + ') to ' +
        column.texts[highestRow] + ' (' + excerpt(labels[highestRow], 40) + ').';
    }).join(' ');
  }

  // An empty label is the number of the row in the file, as in leftOutText.
  function rowLabels() {
    var rowNumbers = file.table().rowNumbers;
    return hasLabels() ? trimmedCells(file.columnPos()).map(function (cell, rowPos) { return cell || 'Row ' + rowNumbers[rowPos]; })
      : rowNumbers.map(String);
  }

  function render() {
    var numbers = null;
    var hasOneColumn = file.hasFile() && file.table().names.length === 1;
    var problem = file.isEmpty() ? '' : file.problem(LIMITS);
    if (file.hasFile()) {
      numbers = readNumbers();
      file.render();
      problem = problemOf(numbers);
      byId('chart-table-column-box').hidden = hasOneColumn;
      valueSelects.slice(1).forEach(function (select, place) {
        select.parentElement.hidden = hasOneColumn || (Number(select.value) === NO_COLUMN && Number(valueSelects[place].value) === NO_COLUMN);
      });
      csvTable.renderDecimal('chart-table-decimal', numbers.table, Array.from(numbers.positions.keys()), numbers.decimal, numbers.mark);
      titleInput.placeholder = titleOf(numbers.series);
    }
    byId('chart-table-empty').hidden = file.hasFile() || Boolean(problem);
    webui.setTextIfChanged(byId('chart-table-problem'), problem);
    byId('chart-table-problem').hidden = !problem;
    byId('chart-table-result').hidden = !numbers || Boolean(problem);
    webui.setAlertText(byId('chart-table-save-error'), '');
    if (numbers && !problem) {
      var labels = rowLabels();
      var title = titleInput.value.trim() || titleOf(numbers.series);
      byId('chart-table-left-out').textContent = leftOutText(numbers.series);
      chart.draw({ kind: kindSelect.value, title: title, labels: labels, areLabelsOrdered: areLabelsOrdered,
        firstRowNumber: hasLabels() ? 0 : file.table().rowNumbers[0], series: numbers.series, mark: numbers.mark, label: chartLabel(numbers.series, labels, title) });
    }
  }

  function savedName(extension) {
    var name = webui.fileChoice.displayName(file.file().name);
    return (name ? webui.taskScreen.baseName(name) + '-chart' : 'chart') + extension;
  }

  function saveSvg() {
    webui.setAlertText(byId('chart-table-save-error'), '');
    webui.taskScreen.saveBlob(new window.Blob([chart.savedPicture().svgText(1)], { type: 'image/svg+xml;charset=utf-8' }), savedName('.svg'));
    webui.announce('SVG file saved.');
  }

  // A promise of picture, of chart.savedPicture(), as a PNG.
  function pngOf(picture) {
    var image = new window.Image();
    return new Promise(function (resolve, reject) {
      image.onload = resolve;
      image.onerror = reject;
      // The page may load images from data: addresses only.
      image.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(picture.svgText(PNG_SCALE));
    }).then(function () {
      var canvas = document.createElement('canvas');
      canvas.width = PNG_SCALE * picture.width;
      canvas.height = PNG_SCALE * picture.height;
      canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
      return webui.imageChoice.canvasToBlob(canvas, 'image/png', PNG_FAILURE_TEXT);
    });
  }

  function savePng() {
    var fileName = savedName('.png');
    webui.setAlertText(byId('chart-table-save-error'), '');
    pngOf(chart.savedPicture()).then(function (blob) {
      webui.taskScreen.saveBlob(blob, fileName);
      webui.announce('PNG file saved.');
    }).catch(function () {
      webui.setAlertText(byId('chart-table-save-error'), PNG_FAILURE_TEXT);
    });
  }

  valueSelects.forEach(function (select) {
    select.addEventListener('change', function () {
      isValueByUser = true;
      render();
    });
  });
  markSelect.addEventListener('change', function () {
    chosenValues().forEach(function (columnPos) { userMarks[columnPos] = markSelect.value; });
    render();
  });
  kindSelect.addEventListener('change', function () {
    isKindByUser = true;
    render();
  });
  titleInput.addEventListener('input', render);
  byId('chart-table-save-png').addEventListener('click', savePng);
  byId('chart-table-save-svg').addEventListener('click', saveSvg);
  byId('chart-table-form').addEventListener('submit', function (event) { event.preventDefault(); });

  webui.fileChoice.wireTablePaste(screen, file.takeFiles);
  webui.fileTargets['chart-table'] = {
    busyText: function () { return ''; },
    choose: function (chosenFile) { file.takeFiles([chosenFile]); }
  };
})();
