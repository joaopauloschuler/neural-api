/*
 * csv-file.js -- CSV files made and read in the page (webui.csvFile), shared by Describe Pictures (describe.js),
 * Classify's several pictures (classify-batch.js), Sort Texts (sort-texts.js), Make a Table from Texts (text-table.js),
 * Predict a Column and Forecast a Column (csv-table.js), Find Duplicates (find-duplicates.js), Match Two Tables (match-tables.js), Put Tables Together (stack-tables.js),
 * Label Texts from Examples (label-texts.js), Group Rows (group-rows.js), Find Unusual Rows (unusual-rows.js), Totals of a Table
 * (table-totals.js), Find Similar Photos (similar-photos.js), Find Photos by Words (find-photos.js), Search by Meaning (search-texts.js) and the tables of an answer in Chat (chat.js).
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

  // A cell of a table to save: csv is its field in a CSV file, value what it holds in an Excel file, a text or a number, text what it
  // holds in another screen.
  function textCell(text) {
    return { csv: quotedText(text), value: text, text: text };
  }

  // For the program's own words, which need no quotes.
  function plainCell(text) {
    return { csv: text, value: text, text: text };
  }

  function numberCell(text, value) {
    return { csv: numberField(text), value: value, text: text };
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

  // The end of the quoted field that starts at startPos of a copied text, or -1: a spreadsheet can also copy a cell that
  // only starts with a quote as it is, so the closing quote has a tab, a line end or the end behind it.
  function quotedFieldEnd(text, startPos) {
    var quotePos = text[startPos] === '"' ? text.indexOf('"', startPos + 1) : -1;
    while (quotePos >= 0 && text[quotePos + 1] === '"') {
      quotePos = text.indexOf('"', quotePos + 2);
    }
    return quotePos < 0 || /[^\t\r\n]/.test(text.charAt(quotePos + 1)) ? -1 : quotePos + 1;
  }

  // The rows of cells copied in a spreadsheet: tabs between the cells, and a cell with a tab or a line break in quotes.
  function parseCopied(text) {
    var rows = [[]];
    var plainField = /[^\t\r\n]*/y;
    for (var charPos = 0; ; charPos++) {
      var endPos = quotedFieldEnd(text, charPos);
      if (endPos >= 0) {
        rows[rows.length - 1].push(text.slice(charPos + 1, endPos - 1).replace(/""/g, '"'));
      } else {
        plainField.lastIndex = charPos;
        rows[rows.length - 1].push(plainField.exec(text)[0]);
        endPos = plainField.lastIndex;
      }
      charPos = endPos;
      if (charPos >= text.length) {
        return rows;
      }
      if (text[charPos] !== '\t') {
        rows.push([]);
        charPos += text[charPos] === '\r' && text[charPos + 1] === '\n' ? 1 : 0;
      }
    }
  }

  // A row of texts as a line of a .tsv file. Every field has quotes, so that a comma in the first row does not become the separator.
  function tsvLine(texts) {
    return texts.map(function (text) { return '"' + text.replace(/"/g, '""') + '"'; }).join('\t');
  }

  // Rows of cells to save as the text of a .tsv file for another screen: without the apostrophes of csv, and not from value, which
  // drops zeros ("1.10") and changes the decimal mark of some cells only.
  function tsvOf(rows) {
    return rows.map(function (row) {
      return tsvLine(row.map(function (cell) { return cell.text; }));
    }).join('\n');
  }

  // Copied cells as the text of a .tsv file; empty rows at both ends are empty lines, which the reader of the file leaves out. null for a single cell.
  function tsvOfCopied(text) {
    var rows = parseCopied(text);
    function hasText(row) { return row.some(function (cell) { return cell.trim(); }); }
    var firstPos = rows.findIndex(hasText);
    while (rows.length > 0 && !hasText(rows[rows.length - 1])) {
      rows.pop();
    }
    if (rows.length === 1 && rows[0].length === 1) {
      return null;
    }
    return rows.map(function (row, rowPos) {
      return rowPos < firstPos ? '' : tsvLine(row);
    }).join('\n');
  }

  webui.csvFile = { quotedText: quotedText, numberField: numberField, textCell: textCell, plainCell: plainCell,
    numberCell: numberCell, linesOf: linesOf, save: save, separatorOf: separatorOf, parse: parse,
    tsvOf: tsvOf, tsvOfCopied: tsvOfCopied };
})();
