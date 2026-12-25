/*
 * csv-file.js -- CSV files made in the page (webui.csvFile), shared by Describe Pictures (describe.js)
 * and Classify's several pictures (classify-batch.js).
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

  // The browser saves the lines as fileName. The byte order mark tells a spreadsheet that the text is UTF-8.
  function save(lines, fileName) {
    webui.taskScreen.saveBlob(new window.Blob(['\uFEFF' + lines.join('\r\n') + '\r\n'],
      { type: 'text/csv;charset=utf-8' }), fileName);
    webui.announce('CSV file saved.');
  }

  webui.csvFile = { quotedText: quotedText, save: save };
})();
