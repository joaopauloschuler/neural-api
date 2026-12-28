/*
 * csv-table.js -- the rows of a CSV or Excel file as a table with named columns (webui.csvTable): names the server takes, the
 * decimal mark of the whole file, what each column looks like, and its dates. Used by Predict a Column, Forecast a
 * Column, typed-table.js and table-file.js; Sort Texts and Make a Table from Texts use its fileCellMaker and uniqueName, Find Duplicates
 * its fileCellMaker and its parts of a row, Label Texts from Examples its cells, uniqueName and addCell, Group Rows and Find
 * Unusual Rows its addCell, Totals of a Table its dates and cells, Chart from a Table its numbers and cells, Put Tables Together all but its typed columns. See docs/CLIENT.md "CSV tables".
 */
(function () {
  'use strict';

  var webui = window.webui;

  var MARKS = ['.', ','];
  // As the server reads a number (ParsePredictNumber), without and with thousands separators.
  var NUMBER_PATTERNS = {
    '.': /^[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d{1,3})?$/i,
    ',': /^[+-]?(\d+(,\d*)?|,\d+)(e[+-]?\d{1,3})?$/i
  };
  var GROUPED_PATTERNS = {
    '.': /^[+-]?[1-9]\d{0,2}([, \u00a0\u202f\u2009'\u2019])\d{3}(\1\d{3})*(\.\d+)?$/,
    ',': /^[+-]?[1-9]\d{0,2}([. \u00a0\u202f\u2009'\u2019])\d{3}(\1\d{3})*(,\d+)?$/
  };
  var MAX_NUMBER = 1e30;
  // Excel keeps so many digits, and no smaller number.
  var MAX_SPREADSHEET_DIGITS = 15;
  var MIN_SPREADSHEET_NUMBER = 2.3e-308;
  // 1,234 is 1234 for some people and 1.234 for others.
  var UNCLEAR_PATTERN = /^[+-]?[1-9]\d{0,2}[.,]\d{3}$/;
  // 192.168.100.200 is an address, not a proof that the point separates thousands.
  var ADDRESS_PATTERN = /^[12]?\d?\d(\.[0-2]\d\d){3}$/;
  var NUMBERLIKE_PATTERN = /^[+-]?[.,]?\d[\d.,'\u2019\s]*%?$/;
  // 555 123 may be a phone number or another code.
  var SPACED_CODE_PATTERN = /^\d{1,3}(['\u2019\s]\d{3})+$/;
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
  // A text that is only nearly the same never reads 100%.
  var MAX_NEAR_PERCENT = 99;
  var MAX_OTHER_CELL_CHARS = 60;
  var MAX_OTHER_CELLS_CHARS = 300;

  function isNumber(text, mark) {
    return (NUMBER_PATTERNS[mark].test(text) || GROUPED_PATTERNS[mark].test(text)) && Math.abs(numberOf(text, mark)) <= MAX_NUMBER;
  }

  // Whether text is a number without thousands separators, the only one that a saved file has as a number.
  function isPlainNumber(text, mark) {
    return NUMBER_PATTERNS[mark].test(text) && isNumber(text, mark);
  }

  function numberOf(text, mark) {
    var plain = GROUPED_PATTERNS[mark].test(text) ? text.replace(mark === ',' ? /[^\d,+-]/g : /[^\d.+-]/g, '') : text;
    return Number(mark === ',' ? plain.replace(',', '.') : plain);
  }

  // cell as a field of a CSV file: a plain number for mark stays a number for a spreadsheet, also "-5". Without mark, a number
  // with either mark counts.
  function csvField(cell, mark) {
    return (mark ? [mark] : MARKS).some(function (tried) { return isPlainNumber(cell, tried); })
      ? webui.csvFile.numberField(cell) : webui.csvFile.quotedText(cell);
  }

  // The number a spreadsheet can hold for cell without a change of its digits, or null: no code such as 007, no "+5", at most
  // 15 digits, and 12E3 may be a code too. mark '': unknown, so only a cell without one can be a number.
  function spreadsheetNumber(cell, mark) {
    if (!isPlainNumber(cell, mark || '.') || (!mark && cell.indexOf('.') >= 0) || /^(\+|-?0\d)/.test(cell) || /^[^.,]*e\+?\d/i.test(cell)) {
      return null;
    }
    var digits = cell.replace(/e.*$/i, '').replace(/\D/g, '').replace(/^0+/, '');
    var number = numberOf(cell, mark || '.');
    // 1e-400 and -0 would become 0.
    return digits.length > MAX_SPREADSHEET_DIGITS || (digits && Math.abs(number) < MIN_SPREADSHEET_NUMBER) || Object.is(number, -0)
      ? null : number;
  }

  // cell of a table with the decimal mark mark, as a cell to save (webui.csvFile.textCell).
  function fileCell(cell, mark) {
    return cellToSave(cell, csvField(cell, mark), mark);
  }

  function cellToSave(cell, csv, mark) {
    var number = spreadsheetNumber(cell, mark);
    return { csv: csv, value: number === null ? cell : number, text: cell };
  }

  // fileCell for rows whose decimal mark nobody chose: that of all their cells, or none when they do not show it.
  function fileCellMaker(rows) {
    var decimal = decimalOf({ rows: rows }, rows.length > 0 ? Array.from(rows[0].keys()) : [], {});
    return function (cell) { return cellToSave(cell, csvField(cell), decimal.hasDecimals ? decimal.mark : ''); };
  }

  // name, or "name (2)" and so on when it is in taken, a Set of the names in use. nextNumbers, for many calls with a taken
  // that only grows: a Map from the shortened name to the first number not tried yet.
  function uniqueName(name, taken, nextNumbers) {
    if (!taken.has(name)) {
      return name;
    }
    var stem = Array.from(name).slice(0, MAX_NAME_CHARS - 8).join('');
    var number = (nextNumbers && nextNumbers.get(stem)) || 2;
    while (taken.has(stem + ' (' + number + ')')) {
      number++;
    }
    if (nextNumbers) {
      nextNumbers.set(stem, number + 1);
    }
    return stem + ' (' + number + ')';
  }

  // Names the server takes: "Column 3" for an empty one, "Price (2)" for one that is there twice.
  function repairedNames(cells) {
    var names = cells.map(function (cell) {
      return Array.from(cell.replace(BAD_NAME_CHARS, ' ').trim()).slice(0, MAX_NAME_CHARS).join('').trim();
    });
    var taken = new Set(names);
    var seen = new Set();
    var nextNumbers = new Map();
    return names.map(function (name, columnPos) {
      // The first column with a name keeps it.
      if (name && !seen.has(name)) {
        seen.add(name);
        return name;
      }
      var unique = uniqueName(name || 'Column ' + (columnPos + 1), taken, nextNumbers);
      taken.add(unique);
      return unique;
    });
  }

  // {names, rows, rowNumbers, renamedCount, emptyRowCount, longRowCount} of what webui.textList.readFile gave: every row
  // has one cell per column, trimmed unless keepsSpaces; rows of empty cells are left out, unless the file has one column.
  // rowNumbers: the place of each row in the file, from 1, with the line of the names.
  function create(file, hasHeader, keepsSpaces) {
    var columnPositions = Array.from({ length: file.columnCount }, function (unused, columnPos) { return columnPos; });
    function cellsOf(row) {
      return columnPositions.map(function (columnPos) { return (row[columnPos] || '').trim(); });
    }
    var rows = file.rows.slice(hasHeader ? 1 : 0);
    var headCells = cellsOf(hasHeader ? file.rows[0] : []);
    var filledRows = [];
    var rowNumbers = [];
    rows.forEach(function (row, rowPos) {
      // Looked at first, because a sheet can have a million empty rows.
      if (file.columnCount === 1 || row.slice(0, file.columnCount).some(function (cell) { return cell.trim(); })) {
        filledRows.push(keepsSpaces ? columnPositions.map(function (columnPos) { return row[columnPos] || ''; }) : cellsOf(row));
        rowNumbers.push(file.skippedLineCount + rowPos + (hasHeader ? 2 : 1));
      }
    });
    var names = repairedNames(headCells);
    return {
      names: names,
      rows: filledRows,
      rowNumbers: rowNumbers,
      renamedCount: !hasHeader ? 0 : names.filter(function (name, columnPos) { return name !== headCells[columnPos]; }).length,
      emptyRowCount: rows.length - filledRows.length,
      longRowCount: file.rows.filter(function (row) {
        return row.slice(file.rows[0].length).some(function (cell) { return cell.trim(); });
      }).length
    };
  }

  // {mark, isCertain, hasDecimals, example, isFixed}: the decimal mark that fits the columns columnPositions of the whole table of
  // file. isCertain: a cell such as 3.5 (hasDecimals) or else 1,234,567 shows it; else a file with ";" between its fields has the
  // comma. example: the first cell such as 1,234. isFixed: the file, an Excel file, has one mark, so there is nothing to choose.
  function decimalOf(table, columnPositions, file) {
    if (file.decimalMark) {
      return { mark: file.decimalMark, isCertain: true, hasDecimals: true, example: '', isFixed: true };
    }
    var fittingColumns = { '.': 0, ',': 0 };
    var clearCells = { '.': 0, ',': 0 };
    var groupedCells = { '.': 0, ',': 0 };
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
          if (isRead && !isUnclear) {
            clearHere[mark] += cell.indexOf(mark) >= 0 ? 1 : 0;
            groupedCells[mark] += cell.indexOf(mark) < 0 && /[.,]/.test(cell) && !ADDRESS_PATTERN.test(cell) ? 1 : 0;
          }
        });
      });
      MARKS.forEach(function (mark) {
        clearCells[mark] += clearHere[mark];
        fittingColumns[mark] += isFitting[mark] && clearHere[mark] > 0 ? 1 : 0;
      });
    });
    var decimalLead = fittingColumns[','] - fittingColumns['.'] || clearCells[','] - clearCells['.'];
    var lead = decimalLead || groupedCells[','] - groupedCells['.'];
    return { mark: lead > 0 || (lead === 0 && file.separator === ';') ? ',' : '.', isCertain: lead !== 0, hasDecimals: decimalLead !== 0,
      example: example, isFixed: false };
  }

  // What the user must know about a number such as 1,234 when mark is the decimal mark; '' when it is clear.
  function decimalNote(decimal, mark) {
    var example = decimal.example;
    if (!example || (decimal.isCertain && decimal.mark === mark)) {
      return '';
    }
    var readings = [example.replace(',', '.'), example.replace(/[.,]/, '')];
    if (example.indexOf(mark) < 0) {
      readings.reverse();
    }
    return 'Numbers such as ' + example + ' are read as ' + readings[0] + ', not as ' + readings[1] + '. If this is wrong, choose the other mark.';
  }

  // Whole numbers that go up or down by the same step from row to row.
  function isRowNumber(cells, mark) {
    var numbers = cells.map(function (cell) { return numberOf(cell, mark); });
    var step = numbers[1] - numbers[0];
    return cells.length >= MIN_ROW_NUMBERS && step !== 0 && numbers.every(function (number, cellPos) {
      return Number.isInteger(number) && (cellPos === 0 || number - numbers[cellPos - 1] === step);
    });
  }

  // {cells, the filled ones; emptyCount; counts, a Map of rows per value; isNumber; isMostlyNumbers, but not every cell;
  // badRow, the first row without a number, -1 for none; type ('number', 'category' or 'ignore') and note, the
  // suggestion} of a column.
  function describeColumn(table, columnPos, mark, maxValues) {
    var column = { cells: [], emptyCount: 0, counts: new Map(), badRow: -1, isNumber: false,
      isMostlyNumbers: false, type: 'ignore', note: '' };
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
      if (isRowNumber(column.cells, mark)) {
        column.note = 'Looks like a row number or name';
      } else {
        column.type = 'number';
        column.note = column.cells.some(function (cell) { return LEADING_ZERO_PATTERN.test(cell); }) ||
          column.cells.every(function (cell) { return SPACED_CODE_PATTERN.test(cell); }) ||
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
    column.isMostlyNumbers = filledCount > 0 && !column.isNumber && 2 * Math.max(numberCount, numberlikeCount) >= filledCount;
    if (column.isMostlyNumbers) {
      column.note = 'Not every cell is a number, for example "' + webui.taskScreen.excerpt(table.rows[column.badRow][columnPos], 30) +
        '"';
    }
    return column;
  }

  // ---------------------------------------------------------------- dates

  var HOUR_MS = 60 * 60 * 1000;
  var DAY_MS = 24 * HOUR_MS;
  var YEAR_MS = 365 * DAY_MS;
  // 70 to 99 are 1970 to 1999, 00 to 69 are 2000 to 2069.
  var FIRST_SHORT_YEAR = 70;
  // 5 January 1970.
  var FIRST_MONDAY_MS = 4 * DAY_MS;
  // So few rows cannot show that numbers are dates.
  var MIN_PROVING_ROWS = 3;
  var MONTH_NAMES = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November',
    'December'];
  var TIME_PATTERN = '(?:(?<gap>[T ])(?<hour>\\d{1,2}):(?<minute>\\d{2})(?::(?<second>\\d{2})(?<fraction>\\.\\d+)?)?' +
    '(?:(?<half> ?(?:[AP]M|[ap]m))|(?<zone>Z|[+-]\\d{2}:?\\d{2}))?)?';
  var PART_PATTERNS = { day: '(?<day>\\d{1,2})', month: '(?<month>\\d{1,2})', monthName: '(?<monthName>[A-Za-z]{3,9})' };

  // A way to write a date: its parts in their order, the digits of the year, and the patterns of the two separators.
  function dateFormat(parts, yearDigits, separator, secondSeparator, isProven) {
    var texts = parts.map(function (part) { return part === 'year' ? '(?<year>\\d{' + yearDigits + '})' : PART_PATTERNS[part]; });
    var hasDay = parts.indexOf('day') >= 0;
    return {
      parts: parts, yearDigits: yearDigits, hasDay: hasDay, isProven: isProven || function () { return true; },
      pattern: new RegExp('^' + texts[0] + '(?<separator>' + separator + ')' + texts[1] +
        (parts.length < 3 ? '' : '(?<secondSeparator>' + (secondSeparator || '\\k<separator>') + ')' + texts[2]) +
        (hasDay ? TIME_PATTERN : '') + '$')
    };
  }

  function isCommonYear(row) {
    var year = new Date(row.time).getUTCFullYear();
    return year >= 1900 && year <= 2099;
  }

  // 20251101 may be a number: only days that all go one way are dates.
  function areCompactDates(known) {
    var direction = Math.sign(known[known.length - 1].time - known[0].time);
    return known.length >= MIN_PROVING_ROWS && known.every(isCommonYear) && known.slice(1).every(function (row, place) {
      return Math.sign(row.time - known[place].time) === direction;
    });
  }

  // 2025 may be a number: only an equal step without a gap makes years.
  function areYears(known, timeAt, rowCount) {
    return known.length >= MIN_PROVING_ROWS && known.length === rowCount && timeAt !== null && known.every(isCommonYear);
  }

  // Mar-25 may be 25 March; those days are a year or more apart when they are read as months.
  function areShortMonths(known, timeAt) {
    return known.length >= MIN_PROVING_ROWS && timeAt !== null && Math.abs(timeAt(1) - timeAt(0)) < YEAR_MS;
  }

  var DATE_FORMATS = [
    dateFormat(['year', 'month', 'day'], 4, '[-/.]'),
    dateFormat(['day', 'month', 'year'], 4, '[-/.]'),
    dateFormat(['month', 'day', 'year'], 4, '[-/.]'),
    dateFormat(['year', 'month'], 4, '[-/]'),
    dateFormat(['month', 'year'], 4, '[-/]'),
    dateFormat(['day', 'month', 'year'], 2, '[-/.]'),
    dateFormat(['month', 'day', 'year'], 2, '[-/.]'),
    dateFormat(['year', 'month', 'day'], 2, '[-/.]'),
    dateFormat(['day', 'monthName', 'year'], 4, '[- ]'),
    dateFormat(['day', 'monthName', 'year'], 2, '[- ]'),
    dateFormat(['monthName', 'day', 'year'], 4, ' ', ',? '),
    dateFormat(['monthName', 'year'], 4, '[- ]'),
    dateFormat(['monthName', 'year'], 2, '-', '', areShortMonths),
    { parts: ['year', 'month', 'day'], yearDigits: 4, hasDay: true, isProven: areCompactDates,
      pattern: /^(?<year>\d{4})(?<month>\d{2})(?<day>\d{2})$/ },
    { parts: ['year'], yearDigits: 4, hasDay: false, isProven: areYears, pattern: /^(?<year>\d{4})$/ }
  ];

  // The time of a day in the month monthCount, counted from the year 0; a short month ends with its last day.
  function monthTime(monthCount, day, timeOfDay) {
    function dayTime(count, dayOfMonth) {
      return new Date(0).setUTCFullYear(Math.floor(count / 12), count % 12, dayOfMonth);
    }
    return Math.min(dayTime(monthCount, day), dayTime(monthCount + 1, 0)) + timeOfDay;
  }

  function monthCountOf(date) {
    return 12 * date.getUTCFullYear() + date.getUTCMonth();
  }

  function zoneMs(zone) {
    var digits = (zone || '').replace(/\D/g, '');
    return !digits ? 0 : (zone[0] === '-' ? -1 : 1) * (60 * Number(digits.slice(0, 2)) + Number(digits.slice(2))) * 60 * 1000;
  }

  // The month of an English name or its first three letters, from 1; 0 for another text.
  function monthOfName(name) {
    var lower = name.toLowerCase();
    return MONTH_NAMES.findIndex(function (monthName) {
      return lower === monthName.toLowerCase() || lower === monthName.slice(0, 3).toLowerCase();
    }) + 1;
  }

  function letterCaseOf(name) {
    return name === name.toUpperCase() ? 'upper' : name === name.toLowerCase() ? 'lower' : 'title';
  }

  // {time, day as written, 2025-03-04, zone, fraction, style, short and padded, the parts such as 3 and 03, or Mar and March} of
  // cell; null when it is no date of format.
  // Times have no time zone of this computer: a zone in the cell moves them, otherwise they count as UTC.
  function readDate(cell, format) {
    var match = format.pattern.exec(cell);
    if (!match) {
      return null;
    }
    var found = match.groups;
    var date = { zone: found.zone || '', fraction: found.fraction || '', short: [], padded: [] };
    ['day', 'month', 'hour'].forEach(function (part) {
      if (found[part] && found[part].length === 1) {
        date.short.push(part);
      } else if (found[part] && found[part][0] === '0') {
        date.padded.push(part);
      }
    });
    // May is both the name and its first three letters.
    if (found.monthName && found.monthName.length !== 3) {
      date.padded.push('monthName');
    } else if (found.monthName && found.monthName.toLowerCase() !== 'may') {
      date.short.push('monthName');
    }
    var year = Number(found.year) + (format.yearDigits === 4 ? 0 : Number(found.year) < FIRST_SHORT_YEAR ? 2000 : 1900);
    var month = found.monthName ? monthOfName(found.monthName) : Number(found.month || 1);
    var day = Number(found.day || 1);
    var hour = Number(found.hour || 0);
    var minute = Number(found.minute || 0);
    var second = Number(found.second || 0);
    var dayTime = monthTime(12 * year + month - 1, day, 0);
    if (month < 1 || month > 12 || new Date(dayTime).getUTCDate() !== day || hour > 23 || minute > 59 || second > 59 ||
        (found.half && (hour < 1 || hour > 12))) {
      return null;
    }
    if (found.half) {
      hour = hour % 12 + (/p/i.test(found.half) ? 12 : 0);
    }
    date.time = dayTime + ((hour * 60 + minute) * 60 + second) * 1000 - zoneMs(date.zone);
    date.day = String(year).padStart(4, '0') + '-' + String(month).padStart(2, '0') + '-' + String(day).padStart(2, '0');
    // Written the same way in every cell, or the column is not read.
    date.style = JSON.stringify({
      separators: [found.separator || '', found.secondSeparator || ''],
      gap: found.gap || '',
      hasSecond: found.second !== undefined,
      hasZone: Boolean(date.zone),
      morning: (found.half || '').replace('P', 'A').replace('p', 'a'),
      letterCase: found.monthName ? letterCaseOf(found.monthName) : ''
    });
    return date;
  }

  // time as text, written as the dates of the column.
  function dateText(time, format, last, shortParts) {
    var date = new Date(time + zoneMs(last.zone));
    var style = JSON.parse(last.style);
    function digits(part, number) {
      return String(number).padStart(shortParts.has(part) ? 1 : 2, '0');
    }
    function monthName() {
      var name = MONTH_NAMES[date.getUTCMonth()].slice(0, shortParts.has('monthName') ? 3 : undefined);
      return style.letterCase === 'upper' ? name.toUpperCase() : style.letterCase === 'lower' ? name.toLowerCase() : name;
    }
    var texts = {
      year: String(date.getUTCFullYear()).padStart(4, '0').slice(-format.yearDigits),
      month: digits('month', date.getUTCMonth() + 1),
      monthName: monthName(),
      day: digits('day', date.getUTCDate())
    };
    var hour = date.getUTCHours();
    var half = hour < 12 ? style.morning : style.morning.replace('A', 'P').replace('a', 'p');
    return format.parts.map(function (part, partPos) {
      return (partPos === 0 ? '' : style.separators[partPos - 1]) + texts[part];
    }).join('') + (!style.gap ? '' : style.gap + digits('hour', half ? hour % 12 || 12 : hour) + ':' +
      String(date.getUTCMinutes()).padStart(2, '0') +
      (style.hasSecond ? ':' + String(date.getUTCSeconds()).padStart(2, '0') + last.fraction : '') + half + last.zone);
  }

  // The working days, Monday to Friday, before the day of time; a weekend counts as the Monday after it.
  function workdayCountOf(time) {
    var dayCount = Math.floor((time - FIRST_MONDAY_MS) / DAY_MS);
    var weekCount = Math.floor(dayCount / 7);
    return 5 * weekCount + Math.min(dayCount - 7 * weekCount, 5);
  }

  function workdayTime(workdayCount) {
    var weekCount = Math.floor(workdayCount / 5);
    return FIRST_MONDAY_MS + (7 * weekCount + workdayCount - 5 * weekCount) * DAY_MS;
  }

  // The time of each row when the dates have an equal step in milliseconds or months, or are the working days one after the
  // other, as a function of its position; null without one. known: [{rowPos, time}].
  function evenTimes(known, rowCount, format) {
    var first = known[0];
    var last = known[known.length - 1];
    var rowSpan = last.rowPos - first.rowPos;
    if (known.length < 2 || 2 * known.length < rowCount || first.time === last.time) {
      return null;
    }
    var firstMonth = monthCountOf(new Date(first.time));
    var monthStep = (monthCountOf(new Date(last.time)) - firstMonth) / rowSpan;
    // 31 January, 28 February, 31 March: the highest day is the one meant.
    var day = known.reduce(function (highest, row) { return Math.max(highest, new Date(row.time).getUTCDate()); }, 1);
    var firstWorkday = workdayCountOf(first.time);
    var direction = Math.sign(last.time - first.time);
    function monthlyTime(rowPos) {
      return monthTime(firstMonth + (rowPos - first.rowPos) * Math.round(monthStep), day,
        first.time - Math.floor(first.time / DAY_MS) * DAY_MS);
    }
    // Months and years have no equal step in milliseconds, though a few in a row can seem to.
    return (!format.hasDay ? [monthlyTime] : [function (rowPos) {
      return first.time + (rowPos - first.rowPos) * (last.time - first.time) / rowSpan;
    }, monthlyTime, function (rowPos) {
      // Midnight, so rows with another time of day never match.
      return workdayTime(firstWorkday + direction * (rowPos - first.rowPos));
    }]).find(function (timeAt) {
      return known.every(function (row) { return timeAt(row.rowPos) === row.time; });
    }) || null;
  }

  // The filled cells of cells as dates of format: {known, [{rowPos, time, day, fraction}], shortParts and paddedParts of all, last date};
  // null without one, or when a cell is not such a date.
  function readDates(cells, format) {
    var known = [];
    var shortParts = new Set();
    var paddedParts = new Set();
    var last = null;
    for (var rowPos = 0; rowPos < cells.length; rowPos++) {
      if (cells[rowPos]) {
        var date = readDate(cells[rowPos], format);
        if (!date || (last && date.style !== last.style)) {
          return null;
        }
        date.short.forEach(function (part) { shortParts.add(part); });
        date.padded.forEach(function (part) { paddedParts.add(part); });
        known.push({ rowPos: rowPos, time: date.time, day: date.day, fraction: date.fraction });
        last = date;
      }
    }
    return last && { known: known, shortParts: shortParts, paddedParts: paddedParts, last: last };
  }

  // The dates of cells in one format, as datesOf gives them; null when a cell is not such a date.
  function datesInFormat(cells, format) {
    var read = readDates(cells, format);
    if (!read) {
      return null;
    }
    var known = read.known;
    var shortParts = read.shortParts;
    var paddedParts = read.paddedParts;
    var last = read.last;
    var timeAt = evenTimes(known, cells.length, format);
    // Without two different dates nothing tells which row is the newest.
    if (!known.some(function (row) { return row.time !== known[0].time; }) ||
        known.some(function (row) { return row.fraction !== last.fraction; }) || !format.isProven(known, timeAt, cells.length) ||
        (shortParts.has('monthName') && paddedParts.has('monthName'))) {
      return null;
    }
    // Beside a month name, and before AM or PM, a zero in front is rare.
    (format.parts.indexOf('monthName') < 0 ? [] : ['day']).concat(JSON.parse(last.style).morning ? ['hour'] : []).forEach(function (part) {
      if (!paddedParts.has(part)) {
        shortParts.add(part);
      }
    });
    // 10/1 to 12/31 does not show how January is written: like the day.
    [['day', 'month'], ['month', 'day']].forEach(function (parts) {
      if (shortParts.has(parts[0]) && !paddedParts.has(parts[1])) {
        shortParts.add(parts[1]);
      }
    });
    // Once a year a clock without a time zone goes back by an hour, so 2:45 is followed by 2:00.
    function isInOrder(direction) {
      var stepsBack = known.slice(1).map(function (row, place) { return direction * (row.time - known[place].time); })
        .filter(function (step) { return step < 0; });
      return stepsBack.length === 0 || (stepsBack.every(function (step) { return step > -HOUR_MS; }) &&
        stepsBack.length <= Math.ceil(Math.abs(last.time - known[0].time) / YEAR_MS));
    }
    return {
      order: isInOrder(1) ? 'oldest first' : isInOrder(-1) ? 'newest first' : 'mixed',
      isEven: timeAt !== null,
      textAt: function (rowPos) { return dateText(timeAt(rowPos), format, last, shortParts); }
    };
  }

  // {order ('oldest first', 'newest first' or 'mixed'), isEven, textAt(rowPos), the date of any row, also after the last,
  // when isEven} of a column of dates; empty cells are allowed. null for other cells, and when the dates leave open which row is the
  // newest. 3/4/20 is read when the column proves its parts: a day above 12, or only one reading has an equal step. Else the
  // readings only tell the order, when all that have one agree.
  function datesOf(cells) {
    var read = DATE_FORMATS.map(function (format) { return datesInFormat(cells, format); }).filter(Boolean);
    var even = read.filter(function (dates) { return dates.isEven; });
    if (read.length < 2 || even.length > 0) {
      return read.length === 1 ? read[0] : even.length === 1 ? even[0] : null;
    }
    var ordered = read.filter(function (dates) { return dates.order !== 'mixed'; });
    return ordered.some(function (dates) { return dates.order !== ordered[0].order; }) ? null : ordered[0] || read[0];
  }

  // Every way to read all filled cells as dates, for a column that the user calls dates: [{order, such as 'day-month-year' or
  // 'monthName-year', hasMonth, hasDay, keyAt(rowPos, by)}], the day (2025-03-04), month (2025-03) or year (2025) as written,
  // whatever its time zone; '' for an empty cell.
  function dateReadingsOf(cells) {
    return DATE_FORMATS.map(function (format) {
      var read = readDates(cells, format);
      // The calendar of the server starts with the year 1.
      if (!read || read.known.some(function (row) { return row.day < '0001'; })) {
        return null;
      }
      var days = new Map(read.known.map(function (row) { return [row.rowPos, row.day]; }));
      return {
        order: format.parts.join('-'),
        hasMonth: format.parts.length > 1,
        hasDay: format.hasDay,
        keyAt: function (rowPos, by) { return (days.get(rowPos) || '').slice(0, { day: 10, month: 7, year: 4 }[by]); }
      };
    }).filter(Boolean);
  }

  // ---------------------------------------------------------------- parts of the screens

  // Reads the one CSV or Excel file of files; rejects with the sentence to show. keepsEmptyRows and refuse as in
  // webui.textList.readFile.
  function readCsv(files, keepsEmptyRows, refuse) {
    if (files.length !== 1) {
      return Promise.reject(new Error('Choose one file at a time.'));
    }
    if (!/\.(csv|tsv|xlsx|xlsm|xls)$/i.test(files[0].name)) {
      return Promise.reject(new Error('This is not a CSV or Excel file. In your spreadsheet program, save the table as "CSV UTF-8", then choose that file.'));
    }
    return webui.textList.readFile(files[0], keepsEmptyRows, refuse);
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

  // What create changed or left out, in words.
  function fileNote(table) {
    return [
      !table.emptyRowCount ? '' : webui.textList.count(table.emptyRowCount, 'empty row') + (table.emptyRowCount === 1 ? ' is' : ' are') + ' left out.',
      !table.renamedCount ? '' : webui.textList.count(table.renamedCount, 'column') + (table.renamedCount === 1 ? ' has' : ' have') +
        ' a changed name: a name was missing, there twice, too long or had signs that cannot be used.',
      !table.longRowCount ? '' : webui.textList.count(table.longRowCount, 'row') + (table.longRowCount === 1 ? ' has' : ' have') +
        ' more cells than the first line. In the file, put quotes around a text that has the separator.'
    ].filter(Boolean).join(' ');
  }

  // Whether a cell has a mark that the choice of the decimal mark can change.
  function hasMarks(table, columnPositions) {
    return table.rows.some(function (row) {
      return columnPositions.some(function (columnPos) {
        var cell = row[columnPos];
        return /^[+-]?[\d.,]*[.,][\d.,]*(e[+-]?\d+)?$/i.test(cell) ||
          MARKS.some(function (mark) { return cell.indexOf(mark) >= 0 && GROUPED_PATTERNS[mark].test(cell); });
      });
    });
  }

  function renderDecimal(prefix, table, columnPositions, decimal, mark) {
    webui.byId(prefix + '-box').hidden = decimal.isFixed || !hasMarks(table, columnPositions);
    webui.byId(prefix).value = mark;
    webui.setTextIfChanged(webui.byId(prefix + '-note'), decimalNote(decimal, mark));
  }

  // Three digits, with the decimal mark of the table; whole from 100 on.
  function amountText(amount, mark) {
    return amount.toLocaleString('en-US', amount >= 100 ? { maximumFractionDigits: 0, useGrouping: false }
      : { maximumSignificantDigits: 3, useGrouping: false }).replace('.', mark);
  }

  function newElement(name, className, text) {
    var element = document.createElement(name);
    element.className = className;
    element.textContent = text;
    return element;
  }

  // How much alike two texts are that are not the same, in percent.
  function alikePercent(similarity) {
    return Math.min(MAX_NEAR_PERCENT, Math.round(similarity * 100));
  }

  function alikeText(similarity) {
    return alikePercent(similarity) + '% alike';
  }

  // The filled cells of row but the one of columnLeftOut, which tell whether two rows with one text are really the same.
  function otherCellsText(columns, row, columnLeftOut) {
    var excerpt = webui.taskScreen.excerpt;
    return excerpt(row.map(function (cell, columnPos) {
      return columnPos === columnLeftOut || !cell.trim() ? ''
        : (excerpt(columns[columnPos], MAX_OTHER_CELL_CHARS) || 'Column ' + (columnPos + 1)) + ': ' + excerpt(cell, MAX_OTHER_CELL_CHARS);
    }).filter(Boolean).join(' · '), MAX_OTHER_CELLS_CHARS);
  }

  // The tick box id for the row rowPos, with label, for a screen reader also with rowName ('row 3' when left out); the element
  // <id>-words describes it.
  function createTick(id, label, rowPos, isTicked, rowName) {
    var choice = newElement('div', 'form-check mb-0', '');
    var box = newElement('input', 'form-check-input', '');
    var labelElement = newElement('label', 'form-check-label', label);
    box.type = 'checkbox';
    box.id = id;
    box.autocomplete = 'off';
    box.dataset.row = rowPos;
    box.checked = isTicked;
    box.setAttribute('aria-describedby', id + '-words');
    labelElement.htmlFor = id;
    labelElement.append(newElement('span', 'visually-hidden', ' ' + (rowName || 'row ' + (rowPos + 1).toLocaleString('en-US'))));
    choice.append(box, labelElement);
    return choice;
  }

  function addCell(row, tagName, text, isNumber) {
    var cell = document.createElement(tagName);
    cell.textContent = text;
    cell.classList.toggle('text-end', Boolean(isNumber));
    row.appendChild(cell);
    return cell;
  }

  webui.csvTable = { create: create, isNumber: isNumber, numberOf: numberOf, csvField: csvField, fileCell: fileCell,
    fileCellMaker: fileCellMaker, uniqueName: uniqueName, repairedNames: repairedNames,
    decimalOf: decimalOf, decimalNote: decimalNote, describeColumn: describeColumn, datesOf: datesOf, dateReadingsOf: dateReadingsOf,
    readCsv: readCsv, wireFileInput: wireFileInput, fileNote: fileNote, renderDecimal: renderDecimal, amountText: amountText, addCell: addCell,
    newElement: newElement, alikePercent: alikePercent, alikeText: alikeText, otherCellsText: otherCellsText,
    createTick: createTick };
})();
