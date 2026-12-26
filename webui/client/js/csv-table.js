/*
 * csv-table.js -- the rows of a CSV file as a table with named columns (webui.csvTable): names the server takes, the
 * decimal mark of the whole file, and what each column looks like. Used by Predict a Column; Sort Texts and
 * Make a Table from Texts use its csvField and uniqueName. See docs/CLIENT.md.
 */
(function () {
  'use strict';

  var webui = window.webui;

  var MARKS = ['.', ','];
  // As the server reads a number (ParsePredictNumber): no thousands separators.
  var NUMBER_PATTERNS = {
    '.': /^[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d{1,3})?$/i,
    ',': /^[+-]?(\d+(,\d*)?|,\d+)(e[+-]?\d{1,3})?$/i
  };
  var MAX_NUMBER = 1e30;
  // 1,234 is 1234 for some people and 1.234 for others.
  var UNCLEAR_PATTERN = /^[+-]?[1-9]\d{0,2}[.,]\d{3}$/;
  // 1.234,5 shows the mark although it is not a number for the server.
  var GROUPED_PATTERNS = { '.': /^[+-]?\d{1,3}(,\d{3})+\.\d+$/, ',': /^[+-]?\d{1,3}(\.\d{3})+,\d+$/ };
  var NUMBERLIKE_PATTERN = /^[+-]?[.,]?\d[\d.,'\s]*%?$/;
  // A whole number written so is a code, such as a postal code.
  var LEADING_ZERO_PATTERN = /^0\d+$/;
  // The column that Save CSV of Predict a Column adds; its name can have a number.
  var PREDICTED_NAME_PATTERN = /^Predicted( \(\d+\))?$/;
  // What the server refuses in a name (IsWebUIDisplayText).
  var BAD_NAME_CHARS = /[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]+/g;
  var MAX_NAME_CHARS = 200;
  // From this share of different values on, nearly every row has its own.
  var OWN_VALUE_SHARE = 0.9;
  var MIN_ROW_NUMBERS = 3;
  // So few different whole numbers may stand for categories.
  var FEW_NUMBERS = 10;

  function isNumber(text, mark) {
    return NUMBER_PATTERNS[mark].test(text) && Math.abs(numberOf(text, mark)) <= MAX_NUMBER;
  }

  function numberOf(text, mark) {
    return Number(mark === ',' ? text.replace(',', '.') : text);
  }

  // cell as a field of a CSV file: a number for mark stays a number for a spreadsheet, also "-5". Without mark, a number
  // with either mark counts.
  function csvField(cell, mark) {
    return (mark ? [mark] : MARKS).some(function (tried) { return isNumber(cell, tried); })
      ? webui.csvFile.numberField(cell) : webui.csvFile.quotedText(cell);
  }

  // name, or "name (2)" and so on when it is in taken, an object with the names in use.
  function uniqueName(name, taken) {
    var unique = name;
    for (var number = 2; taken.has(unique); number++) {
      unique = Array.from(name).slice(0, MAX_NAME_CHARS - 8).join('') + ' (' + number + ')';
    }
    return unique;
  }

  // Names the server takes: "Column 3" for an empty one, "Price (2)" for one that is there twice.
  function repairedNames(cells) {
    var taken = new Set();
    var names = cells.map(function (cell) {
      return Array.from(cell.replace(BAD_NAME_CHARS, ' ').trim()).slice(0, MAX_NAME_CHARS).join('').trim();
    });
    // The first column with a name keeps it.
    return names.map(function (name, columnPos) {
      var isRepeated = !name || names.indexOf(name) < columnPos;
      var unique = uniqueName(name || 'Column ' + (columnPos + 1), isRepeated ? new Set(names.concat(Array.from(taken))) : taken);
      taken.add(unique);
      return unique;
    });
  }

  // {names, rows, renamedCount, emptyRowCount, longRowCount} of what webui.textList.readFile gave: every row has one
  // trimmed cell per column; rows of empty cells are left out.
  function create(file, hasHeader) {
    var columnPositions = Array.from({ length: file.columnCount }, function (unused, columnPos) { return columnPos; });
    var rows = file.rows.map(function (row) {
      return columnPositions.map(function (columnPos) { return (row[columnPos] || '').trim(); });
    });
    var headCells = hasHeader ? rows.shift() : columnPositions.map(function () { return ''; });
    var filledRows = rows.filter(function (row) { return row.some(Boolean); });
    var names = repairedNames(headCells);
    return {
      names: names,
      rows: filledRows,
      renamedCount: !hasHeader ? 0 : names.filter(function (name, columnPos) { return name !== headCells[columnPos]; }).length,
      emptyRowCount: rows.length - filledRows.length,
      longRowCount: file.rows.filter(function (row) {
        return row.slice(file.rows[0].length).some(function (cell) { return cell.trim(); });
      }).length
    };
  }

  // {mark, isCertain, example}: the decimal mark that fits the columns columnPositions of the whole table. isCertain: a cell
  // such as 3.5 shows it; else a file with ";" between its fields has the comma. example: the first cell such as 1,234.
  function decimalOf(table, columnPositions, separator) {
    var fittingColumns = { '.': 0, ',': 0 };
    var clearCells = { '.': 0, ',': 0 };
    var example = '';
    columnPositions.forEach(function (columnPos) {
      var isFitting = { '.': true, ',': true };
      var clearHere = { '.': 0, ',': 0 };
      table.rows.forEach(function (row) {
        var cell = row[columnPos];
        if (!cell) {
          return;
        }
        var isUnclear = UNCLEAR_PATTERN.test(cell);
        example = example || (isUnclear ? cell : '');
        MARKS.forEach(function (mark) {
          var isRead = isNumber(cell, mark);
          isFitting[mark] = isFitting[mark] && isRead;
          clearHere[mark] += (isRead && !isUnclear && cell.indexOf(mark) >= 0) || GROUPED_PATTERNS[mark].test(cell) ? 1 : 0;
        });
      });
      MARKS.forEach(function (mark) {
        clearCells[mark] += clearHere[mark];
        fittingColumns[mark] += isFitting[mark] && clearHere[mark] > 0 ? 1 : 0;
      });
    });
    var lead = fittingColumns[','] - fittingColumns['.'] || clearCells[','] - clearCells['.'];
    return { mark: lead > 0 || (lead === 0 && separator === ';') ? ',' : '.', isCertain: lead !== 0, example: example };
  }

  // What the user must know about a number such as 1,234 when mark is the decimal mark; '' when it is clear.
  function decimalNote(decimal, mark) {
    var example = decimal.example;
    if (!example || (example.indexOf(mark) >= 0 && decimal.isCertain)) {
      return '';
    }
    var plain = example.replace(/[.,]/, '');
    return example.indexOf(mark) >= 0
      ? 'Numbers such as ' + example + ' are read as ' + example.replace(',', '.') + ', not as ' + plain + '. If this is wrong, choose the other mark.'
      : example + ' is not read as a number. If it means ' + example.replace(',', '.') +
        ', choose the other mark. If it means ' + plain + ', remove such separators in the file.';
  }

  // Whole numbers that go up or down by the same step from row to row.
  function isRowNumber(cells) {
    var numbers = cells.map(Number);
    var step = numbers[1] - numbers[0];
    return cells.length >= MIN_ROW_NUMBERS && step !== 0 && numbers.every(function (number, cellPos) {
      return Number.isInteger(number) && (cellPos === 0 || number - numbers[cellPos - 1] === step);
    });
  }

  // {cells, the filled ones; emptyCount; counts, a Map of rows per value; isNumber; badRow, the first row without a
  // number, -1 for none; type ('number', 'category' or 'ignore') and note, the suggestion} of a column.
  function describeColumn(table, columnPos, mark, maxValues) {
    var column = { cells: [], emptyCount: 0, counts: new Map(), badRow: -1, isNumber: false, type: 'ignore', note: '' };
    var numberCount = 0;
    var numberlikeCount = 0;
    table.rows.forEach(function (row, rowPos) {
      var cell = row[columnPos];
      if (!cell) {
        column.emptyCount++;
        return;
      }
      column.cells.push(cell);
      column.counts.set(cell, (column.counts.get(cell) || 0) + 1);
      numberlikeCount += NUMBERLIKE_PATTERN.test(cell) ? 1 : 0;
      if (isNumber(cell, mark)) {
        numberCount++;
      } else if (column.badRow < 0) {
        column.badRow = rowPos;
      }
    });
    var filledCount = column.cells.length;
    var valueCount = column.counts.size;
    column.isNumber = filledCount > 0 && numberCount === filledCount;
    if (filledCount === 0) {
      column.note = 'Every cell is empty';
    } else if (valueCount === 1) {
      column.note = 'The same value in every row';
    } else if (column.emptyCount === 0 && PREDICTED_NAME_PATTERN.test(table.names[columnPos]) &&
        Array.from(column.counts.keys()).every(function (value) { return value === 'Yes' || value === 'No'; })) {
      column.note = 'Tells which cells were predicted before';
    } else if (column.isNumber) {
      if (isRowNumber(column.cells)) {
        column.note = 'Looks like a row number or name';
      } else {
        column.type = 'number';
        column.note = column.cells.some(function (cell) { return LEADING_ZERO_PATTERN.test(cell); }) ||
          (valueCount <= FEW_NUMBERS && filledCount >= 5 * valueCount && /^\d+$/.test(column.cells[0]))
          ? 'If these numbers are codes, choose Category' : '';
      }
    } else if (valueCount > OWN_VALUE_SHARE * filledCount) {
      column.note = 'Looks like a row number or name';
    } else if (valueCount <= maxValues) {
      column.type = 'category';
    } else {
      column.note = 'Too many different values';
    }
    if (filledCount > 0 && !column.isNumber && 2 * Math.max(numberCount, numberlikeCount) >= filledCount) {
      column.note = 'Not every cell is a number, for example "' + webui.taskScreen.excerpt(table.rows[column.badRow][columnPos], 30) +
        '"';
    }
    return column;
  }

  webui.csvTable = { create: create, isNumber: isNumber, numberOf: numberOf, csvField: csvField, uniqueName: uniqueName,
    decimalOf: decimalOf, decimalNote: decimalNote, describeColumn: describeColumn };
})();
