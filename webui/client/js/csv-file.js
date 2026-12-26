/*
 * csv-file.js -- CSV files made and read in the page (webui.csvFile), shared by Describe Pictures (describe.js),
 * Classify's several pictures (classify-batch.js), Sort Texts (sort-texts.js), Make a Table from Texts (text-table.js),
 * Predict a Column and Forecast a Column (csv-table.js), Find Duplicates (find-duplicates.js), Match Two Tables (match-tables.js),
 * Label Texts from Examples (label-texts.js) and Group Rows (group-rows.js).
 */
(function () {
  'use strict';

  var webui = window.webui;

  // Where a spreadsheet may read a formula: at the start of a text and, because one that separates fields
  // with ";" splits a quoted text too, after a ";" or a line end. Full-width signs count as well.
  var FORMULA_START = /^(?=[\s"]*[=+\-@\uFF1D\uFF0B\uFF0D\uFF20]|[\t\r\n])/;
  var FORMULA_INSIDE = /([;\t\r\n])(?=[\s"]*[=+\-@\uFF1D\uFF0B\uFF0D\uFF20])/g;

  // One text field, quoted; an apostrophe keeps "=1+1" from running as a formula.
  function quotedText(text) {
    return '"' + text.replace(FORMULA_INSIDE, "$1'").replace(FORMULA_START, "'").replace(/"/g, '""') + '"';
  }

  // One field that is a number, in quotes only for a decimal comma. No apostrophe: "-5" is no formula.
  function numberField(text) {
    return text.indexOf(',') < 0 ? text : '"' + text + '"';
  }

  // A cell of a table to save: csv is its field in a CSV file, value what it holds in an Excel file, a text or a number.
  function textCell(text) {
    return { csv: quotedText(text), value: text };
  }

  // For the program's own words, which need no quotes.
  function plainCell(text) {
    return { csv: text, value: text };
  }

  function numberCell(text, value) {
    return { csv: numberField(text), value: value };
  }

  // The lines of a CSV file with rows of such cells.
  function linesOf(rows) {
    return rows.map(function (row) {
      return row.map(function (cell) { return cell.csv; }).join(',');
    });
  }

  // The browser saves the lines as fileName. The byte order mark tells a spreadsheet that the text is UTF-8.
  // isQuiet: the caller tells the user about the save.
  function save(lines, fileName, isQuiet) {
    webui.taskScreen.saveBlob(new window.Blob(['\uFEFF' + lines.join('\r\n') + '\r\n'],
      { type: 'text/csv;charset=utf-8' }), fileName);
    if (!isQuiet) {
      webui.announce('CSV file saved.');
    }
  }

  // Without a byte order mark and empty lines before the first row.
  function withoutStart(text) {
    return text.replace(/^\uFEFF/, '').replace(/^[\r\n]+/, '');
  }

  // The separator the first line has most often outside quotes; '' when it has none, so that the commas of a
  // file with one column stay in its texts.
  function separatorOf(text) {
    text = withoutStart(text);
    var counts = { ',': 0, ';': 0, '\t': 0 };
    var isQuoted = false;
    for (var charPos = 0; charPos < text.length; charPos++) {
      var char = text[charPos];
      if (char === '"' && isQuoted && text[charPos + 1] === '"') {
        charPos++;
      } else if (char === '"' && (isQuoted || charPos === 0 || text[charPos - 1] in counts)) {
        isQuoted = !isQuoted;
      } else if (!isQuoted && (char === '\r' || char === '\n')) {
        break;
      } else if (!isQuoted && char in counts) {
        counts[char]++;
      }
    }
    return Object.keys(counts).reduce(function (best, char) {
      return counts[char] > (counts[best] || 0) ? char : best;
    }, '');
  }

  // The rows of a CSV text, each an array of its fields; rows without a character are left out, but
  // with keepsEmptyRows only those at both ends. null when a quoted field has no closing quote.
  function parse(text, keepsEmptyRows) {
    text = keepsEmptyRows ? withoutStart(text).replace(/[\r\n]+$/, '') : withoutStart(text);
    var separator = separatorOf(text);
    var rows = [];
    var row = [];
    var field = '';
    var isQuoted = false;

    function endRow() {
      row.push(field);
      if (row.length > 1 || field || keepsEmptyRows) {
        rows.push(row);
      }
      row = [];
      field = '';
    }

    for (var charPos = 0; charPos < text.length; charPos++) {
      var char = text[charPos];
      if (isQuoted) {
        if (char !== '"') {
          field += char;
        } else if (text[charPos + 1] === '"') {
          field += '"';
          charPos++;
        } else {
          isQuoted = false;
        }
      } else if (char === '"' && !field) {
        isQuoted = true;
      } else if (char === separator) {
        row.push(field);
        field = '';
      } else if (char === '\r' || char === '\n') {
        endRow();
        if (char === '\r' && text[charPos + 1] === '\n') {
          charPos++;
        }
      } else {
        field += char;
      }
    }
    if (isQuoted) {
      return null;
    }
    endRow();
    return rows;
  }

  webui.csvFile = { quotedText: quotedText, numberField: numberField, textCell: textCell, plainCell: plainCell,
    numberCell: numberCell, linesOf: linesOf, save: save, separatorOf: separatorOf, parse: parse };
})();
