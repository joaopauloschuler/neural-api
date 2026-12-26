/*
 * text-list.js -- the list of texts of a screen (webui.textList): typed one per line, or read from a CSV or text file of
 * which the user chooses the column. Used by Sort Texts and Make a Table from Texts; Predict a Column and Forecast a
 * Column use its readFile, Translate its readText. See docs/CLIENT.md "Text list".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var FILE_MAX_MEGABYTES = 20;
  // As many as a spreadsheet program can have.
  var FILE_MAX_COLUMNS = 16384;
  var PREVIEW_TEXTS = 3;

  function count(number, noun) {
    return number.toLocaleString('en-US') + ' ' + noun + (number === 1 ? '' : 's');
  }

  // Characters as the server counts them: a surrogate pair is one.
  function charCount(text) {
    return text.length - (text.match(/[\uD800-\uDBFF][\uDC00-\uDFFF]/g) || []).length;
  }

  // Also a line of control characters only, which the server calls empty.
  function isBlank(text) {
    return !/[^\s\x00-\x20]/.test(text);
  }

  function linesOf(text) {
    return text.split(/\r\n|\r|\n/);
  }

  // Resolves the text of a file, formatName ("UTF-8 text") being what to save it as; rejects with the sentence to show.
  function readText(chosen, maxMegabytes, formatName) {
    if (chosen.size > maxMegabytes * 1024 * 1024) {
      return Promise.reject(new Error('This file is larger than ' + maxMegabytes + ' MB. Split it into smaller files.'));
    }
    return chosen.arrayBuffer().catch(function () {
      throw new Error('This browser could not read this file. Choose it again.');
    }).then(function (bytes) {
      var text = null;
      try {
        text = new window.TextDecoder('utf-8', { fatal: true }).decode(bytes);
      } catch (decodeError) {
        // The sentence below.
      }
      if (text === null || text.indexOf('\u0000') >= 0) {
        throw new Error('This file is not UTF-8 text. Save it as ' + formatName + ' and try again.');
      }
      if (isBlank(text)) {
        throw new Error('This file is empty. Choose another file.');
      }
      return text;
    });
  }

  // The place of the last column with a cell that is not blank, also in the first row; at least 1.
  function filledColumnCount(rows) {
    return rows.reduce(function (most, row) {
      var columnCount = row.length;
      while (columnCount > most && isBlank(row[columnCount - 1])) {
        columnCount--;
      }
      return Math.max(most, columnCount);
    }, 1);
  }

  // Resolves {name, rows, isTable, separator of a table, columnCount (filledColumnCount; a row can have more cells),
  // skippedLineCount, the empty lines before the first row of a table}; rejects with the sentence to show. keepsEmptyRows as in webui.csvFile.parse.
  function readFile(chosen, keepsEmptyRows) {
    var isTable = /\.(csv|tsv)$/i.test(chosen.name);
    return readText(chosen, FILE_MAX_MEGABYTES, isTable ? 'CSV UTF-8' : 'UTF-8 text').then(function (text) {
      var rows = isTable ? webui.csvFile.parse(text, keepsEmptyRows) : linesOf(text.replace(/(\r\n|\r|\n)$/, '')).map(function (line) { return [line]; });
      if (!rows) {
        throw new Error('A quoted text in this file has no closing quote, so its rows cannot be told apart. Save the file as CSV again.');
      }
      var columnCount = filledColumnCount(rows);
      if (columnCount > FILE_MAX_COLUMNS) {
        throw new Error('This file has ' + count(columnCount, 'column') + '; up to ' + FILE_MAX_COLUMNS.toLocaleString('en-US') +
          ' can be read. Remove some in the file.');
      }
      return { name: chosen.name, rows: rows, isTable: isTable, separator: isTable ? webui.csvFile.separatorOf(text) : '',
        columnCount: columnCount,
        skippedLineCount: isTable ? linesOf(/^[\r\n]*/.exec(text)[0]).length - 1 : 0 };
    });
  }

  // The list whose elements have ids that start with prefix. options: screen; onChange() after a change of the texts;
  // doneWord ("sorted") and smallerHint, for the sentences about a list that is too long.
  function create(prefix, options) {
    var typedBox = byId(prefix + '-input');
    var fileInput = byId(prefix + '-file');
    var fileError = byId(prefix + '-file-error');
    var columnSelect = byId(prefix + '-column');
    var headerBox = byId(prefix + '-header');
    var keepBox = byId(prefix + '-keep-columns');
    var file = null;            // {name, rows, isTable, columnCount}: the texts come from it instead of the text box
    var fileSerial = 0;         // a file read before the last choice is dropped
    var texts = [];             // the texts to send, blank ones left out
    var sourceChars = null;     // the characters of source(), counted when problem() needs them

    function hasHeader() {
      return file.isTable && headerBox.checked;
    }

    function dataRows() {
      return file.rows.slice(hasHeader() ? 1 : 0);
    }

    function columnCells() {
      var columnPos = file.isTable ? Number(columnSelect.value) : 0;
      return dataRows().map(function (row) {
        return row[columnPos] || '';
      });
    }

    function hasOtherColumns() {
      return Boolean(file) && file.isTable && file.columnCount > 1;
    }

    function isSourceKept() {
      return hasOtherColumns() && keepBox.checked;
    }

    // The cells of row as they are in the file, with an empty one for each that a short row lacks.
    function wholeRow(row) {
      return Array.from({ length: file.columnCount }, function (unused, columnPos) { return row[columnPos] || ''; });
    }

    // The file as the server keeps it, {columns, rows, text_rows}; null when its other columns are not kept.
    function source() {
      if (!isSourceKept()) {
        return null;
      }
      var textRows = [];
      columnCells().forEach(function (cell, rowPos) {
        if (!isBlank(cell)) {
          textRows.push(rowPos);
        }
      });
      return {
        columns: hasHeader() ? wholeRow(file.rows[0]) : wholeRow([]).map(function (unused, columnPos) {
          return 'Column ' + (columnPos + 1);
        }),
        rows: dataRows().map(wholeRow),
        text_rows: textRows
      };
    }

    function sourceProblem(limits) {
      if (!isSourceKept()) {
        return '';
      }
      function tooMany(number, noun, most, remedy) {
        return 'This file has ' + count(number, noun) + '; up to ' + most.toLocaleString('en-US') +
          ' can be kept. Turn off Keep the other columns, or ' + remedy + ' the file.';
      }
      var rowCount = dataRows().length;
      if (file.columnCount > limits.max_source_columns) {
        return tooMany(file.columnCount, 'column', limits.max_source_columns, 'remove some in');
      }
      if (rowCount > limits.max_source_rows) {
        return tooMany(rowCount, 'row', limits.max_source_rows, 'remove some in');
      }
      if (sourceChars === null) {
        var kept = source();
        sourceChars = [kept.columns].concat(kept.rows).reduce(function (sum, row) {
          return sum + charCount(row.join(''));
        }, 0);
      }
      return sourceChars <= limits.max_source_chars ? ''
        : tooMany(sourceChars, 'character', limits.max_source_chars, 'shorten');
    }

    // The column with the most characters in the first rows: the texts are longer than ids and dates.
    function longestColumn(columnCount) {
      var sums = new Array(columnCount).fill(0);
      file.rows.slice(0, 100).forEach(function (row) {
        row.slice(0, columnCount).forEach(function (cell, columnPos) {
          sums[columnPos] += cell.length;
        });
      });
      return sums.indexOf(Math.max.apply(null, sums));
    }

    function renderColumns(chosenPos) {
      columnSelect.replaceChildren.apply(columnSelect, Array.from({ length: file.columnCount }, function (unused, columnPos) {
        var name = headerBox.checked ? (file.rows[0][columnPos] || '').trim() : '';
        return new Option(name || 'Column ' + (columnPos + 1), columnPos);
      }));
      columnSelect.value = chosenPos;
    }

    function fileNote(cells) {
      var emptyCount = cells.length - texts.length;
      var longRowCount = !file.isTable ? 0 : file.rows.filter(function (row) {
        return row.slice(file.rows[0].length).some(function (cell) { return !isBlank(cell); });
      }).length;
      return [
        !emptyCount ? '' : count(emptyCount, file.isTable ? 'row' : 'line') + ' without a text ' + (isSourceKept()
          ? (emptyCount === 1 ? 'gets no answer; it stays' : 'get no answer; they stay') + ' in the saved CSV file.'
          : (emptyCount === 1 ? 'is' : 'are') + ' left out.'),
        !longRowCount ? '' : count(longRowCount, 'row') + (longRowCount === 1 ? ' has' : ' have') +
          ' more columns than the first line, so a text there may be cut. In the file, put quotes around a text that has commas.'
      ].filter(Boolean).join(' ');
    }

    // Reads the texts again after a change of the box, the file or its column.
    function updateTexts() {
      var cells = file ? columnCells() : linesOf(typedBox.value);
      sourceChars = null;
      texts = cells.filter(function (text) { return !isBlank(text); });
      byId(prefix + '-count').textContent = count(texts.length, 'text');
      byId(prefix + '-typed').hidden = Boolean(file);
      byId(prefix + '-from-file').hidden = !file;
      if (file) {
        byId(prefix + '-file-name').textContent = file.name;
        byId(prefix + '-file-table').hidden = !file.isTable;
        byId(prefix + '-keep-columns-box').hidden = !hasOtherColumns();
        byId(prefix + '-file-note').textContent = fileNote(cells);
        byId(prefix + '-preview').replaceChildren.apply(byId(prefix + '-preview'),
          texts.slice(0, PREVIEW_TEXTS).map(function (text) {
            var item = document.createElement('li');
            item.textContent = text;
            return item;
          }));
      }
      options.onChange();
    }

    function takeFiles(files) {
      var serial = ++fileSerial;
      webui.setAlertText(fileError, '');
      if (files.length !== 1) {
        webui.setAlertText(fileError, files.length ? 'Choose one file at a time.' : '');
        return;
      }
      readFile(files[0]).then(function (read) {
        if (serial !== fileSerial) {
          return;
        }
        file = read;
        if (file.isTable) {
          headerBox.checked = file.rows.length > 1;
          renderColumns(longestColumn(file.columnCount));
        }
        updateTexts();
        webui.announce(file.name + ' has ' + count(texts.length, 'text') + '.');
      }, function (error) {
        if (serial === fileSerial) {
          webui.setAlertText(fileError, error.message);
        }
      });
    }

    // The sentence for the submit button about the texts and the kept columns, or ''.
    function problem(limits) {
      if (!texts.length) {
        return file ? 'This column has no texts. Choose another column or file.' : 'Enter the texts first.';
      }
      if (texts.length > limits.max_texts) {
        return 'Up to ' + limits.max_texts.toLocaleString('en-US') + ' texts can be ' + options.doneWord + ' at once. This list has ' +
          texts.length.toLocaleString('en-US') + '.';
      }
      var totalChars = 0;
      for (var textPos = 0; textPos < texts.length; textPos++) {
        var chars = charCount(texts[textPos]);
        if (chars > limits.max_text_chars) {
          return 'Text ' + (textPos + 1) + ' ("' + Array.from(texts[textPos].trim().slice(0, 60)).slice(0, 30).join('') +
            '…") is longer than ' + limits.max_text_chars.toLocaleString('en-US') + ' characters. Shorten it.';
        }
        totalChars += chars;
      }
      return totalChars <= limits.max_total_chars ? sourceProblem(limits) : 'The texts are too long together: they have ' +
        totalChars.toLocaleString('en-US') + ' characters, and up to ' + limits.max_total_chars.toLocaleString('en-US') +
        ' can be ' + options.doneWord + ' at once. ' + options.smallerHint;
    }

    typedBox.addEventListener('input', updateTexts);
    byId(prefix + '-file-choose').addEventListener('click', function () {
      fileInput.click();
    });
    fileInput.addEventListener('change', function () {
      takeFiles(Array.from(fileInput.files));
      // The same file can be chosen again after a correction.
      fileInput.value = '';
    });
    webui.fileChoice.wireFileDrop(options.screen, byId(prefix + '-source'), function () {
      return !options.screen.hidden;
    }, function (event) {
      takeFiles(Array.from(event.dataTransfer.files));
    });
    byId(prefix + '-type').addEventListener('click', function () {
      fileSerial++;
      file = null;
      webui.setAlertText(fileError, '');
      updateTexts();
      typedBox.focus();
    });
    columnSelect.addEventListener('change', updateTexts);
    keepBox.addEventListener('change', updateTexts);
    headerBox.addEventListener('change', function () {
      renderColumns(columnSelect.value);
      updateTexts();
    });

    return {
      // Shows the texts; the owner calls it once, when onChange can run.
      update: updateTexts,
      texts: function () { return texts; },
      source: source,
      problem: problem
    };
  }

  webui.textList = { create: create, count: count, charCount: charCount, readText: readText, readFile: readFile };
})();
