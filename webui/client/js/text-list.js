/*
 * text-list.js -- the list of texts of a screen (webui.textList): typed one per line, or read from a CSV, Excel or text
 * file of which the user chooses the column. Used by Sort Texts, Make a Table from Texts, Find Duplicates and Search by Meaning; Predict a Column, Forecast
 * a Column, typed-table.js and table-file.js use its readFile and drawSheets, Chat, Translate and Speak its readDocument. See docs/CLIENT.md "Text list".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var FILE_MAX_MEGABYTES = 20;
  // As many as a spreadsheet program can have.
  var FILE_MAX_COLUMNS = 16384;
  var PREVIEW_TEXTS = 3;
  var EXCEL_NAME = /\.(xlsx|xlsm|xls)$/i;
  var READING_TEXT = 'Reading the file…';
  var EMPTY_FILE_TEXT = 'This file is empty. Choose another file.';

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

  // Resolves the ArrayBuffer of a file; rejects with the sentence to show.
  function readBytes(chosen, maxMegabytes) {
    if (chosen.size > maxMegabytes * 1024 * 1024) {
      return Promise.reject(new Error('This file is larger than ' + maxMegabytes + ' MB. Split it into smaller files.'));
    }
    return chosen.arrayBuffer().catch(function () {
      throw new Error('This browser could not read this file. Choose it again.');
    });
  }

  // Resolves the text of a file, formatName ("UTF-8 text") being what to save it as; rejects with the sentence to show.
  function readText(chosen, maxMegabytes, formatName) {
    return readBytes(chosen, maxMegabytes).then(function (bytes) {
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
        throw new Error(EMPTY_FILE_TEXT);
      }
      return text;
    });
  }

  // The refusal of a document of a kind that readDocument cannot read, by the name of the file; '' for any other name.
  function documentRefusal(name) {
    if (/\.doc$/i.test(name)) {
      return webui.docxFile.OLD_FILE_TEXT;
    }
    if (/\.pdf$/i.test(name)) {
      return 'PDF files cannot be read here. Copy the text from the PDF and paste it, or save it as a Word (.docx) or text file.';
    }
    return /\.(odt|rtf)$/i.test(name)
      ? 'This kind of document cannot be read here. In your word processor, save it as .docx or plain text (UTF-8), then choose that file.' : '';
  }

  function isWordFile(name) {
    return /\.(docx|docm)$/i.test(name);
  }

  // Promises the text of a Word or text file, told apart by its name; rejects with the sentence to show. maxMegabytes: of a
  // text file; a Word file can be larger, because pictures take most of it.
  async function readDocument(chosen, maxMegabytes) {
    var refusal = documentRefusal(chosen.name);
    if (refusal) {
      throw new Error(refusal);
    }
    return isWordFile(chosen.name) ? webui.docxFile.read(await readBytes(chosen, FILE_MAX_MEGABYTES))
      : readText(chosen, maxMegabytes, 'UTF-8 text');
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

  // filledColumnCount; throws the sentence to show for too many.
  function readableColumnCount(rows) {
    var columnCount = filledColumnCount(rows);
    if (columnCount > FILE_MAX_COLUMNS) {
      throw new Error('This file has ' + count(columnCount, 'column') + '; up to ' + FILE_MAX_COLUMNS.toLocaleString('en-US') +
        ' can be read. Remove some in the file.');
    }
    return columnCount;
  }

  // An Excel file as readFile gives it. sheets: the names of its sheets, the hidden ones only when there is no other;
  // sheetPos: the one the rows are from, at first the first one with a text that refuse, as in readFile, lets pass;
  // readSheet(sheetPos) promises the file with another one.
  async function readWorkbook(chosen, refuse) {
    if (/\.xls$/i.test(chosen.name)) {
      throw new Error(webui.xlsxFile.OLD_FILE_TEXT);
    }
    var workbook = await webui.xlsxFile.read(await readBytes(chosen, FILE_MAX_MEGABYTES));
    var shown = workbook.sheets.filter(function (sheet) { return !sheet.isHidden; });
    shown = shown.length > 0 ? shown : workbook.sheets;

    // null for an empty sheet.
    async function fileOf(sheetPos) {
      var rows = await workbook.rowsOf(workbook.sheets.indexOf(shown[sheetPos]));
      function hasText(row) { return row.some(function (cell) { return !isBlank(cell); }); }
      var firstPos = rows.findIndex(hasText);
      if (firstPos < 0) {
        return null;
      }
      while (!hasText(rows[rows.length - 1])) {
        rows.pop();
      }
      rows = rows.slice(firstPos);
      var columnCount = readableColumnCount(rows);
      // A row of a sheet does not end early or late, so the first one is no shorter than the others.
      while (rows[0].length < columnCount) {
        rows[0].push('');
      }
      return { name: chosen.name, rows: rows, isTable: true, separator: ',', decimalMark: '.', columnCount: columnCount,
        skippedLineCount: firstPos, sheets: shown.map(function (sheet) { return sheet.name; }), sheetPos: sheetPos,
        readSheet: async function (otherPos) {
          var other = await fileOf(otherPos);
          if (!other) {
            throw new Error('The sheet "' + shown[otherPos].name + '" is empty. Choose another sheet.');
          }
          return other;
        } };
    }

    var firstError = null;
    for (var sheetPos = 0; sheetPos < shown.length; sheetPos++) {
      try {
        var file = await fileOf(sheetPos);
        if (file) {
          refuse(file);
          return file;
        }
      } catch (error) {
        firstError = firstError || error;
      }
    }
    throw firstError || new Error(EMPTY_FILE_TEXT);
  }

  // The choice of the sheet, <prefix>-sheet, for a file with two or more.
  function drawSheets(prefix, file) {
    var names = file.sheets || [];
    byId(prefix + '-sheet-box').hidden = names.length < 2;
    byId(prefix + '-sheet').replaceChildren.apply(byId(prefix + '-sheet'), names.map(function (name, sheetPos) {
      return new Option(name, sheetPos, false, sheetPos === file.sheetPos);
    }));
  }

  // Resolves {name (shownName of chosen, if it has one), rows, isTable, separator of a table, columnCount (filledColumnCount;
  // a row can have more cells), skippedLineCount, the empty lines before the first row of a table}, for an Excel file also what readWorkbook adds;
  // rejects with the sentence to show. keepsEmptyRows as in webui.csvFile.parse; the rows of an Excel file have them always.
  // refuse(file), if given, throws for a sheet that the screen cannot use, so that the next one is tried; not called for other files.
  function readFile(chosen, keepsEmptyRows, refuse) {
    if (EXCEL_NAME.test(chosen.name)) {
      return readWorkbook(chosen, refuse || function () {});
    }
    var isTable = /\.(csv|tsv)$/i.test(chosen.name);
    return readText(chosen, FILE_MAX_MEGABYTES, isTable ? 'CSV UTF-8' : 'UTF-8 text').then(function (text) {
      var rows = isTable ? webui.csvFile.parse(text, keepsEmptyRows) : linesOf(text.replace(/(\r\n|\r|\n)$/, '')).map(function (line) { return [line]; });
      if (!rows) {
        throw new Error('A quoted text in this file has no closing quote, so its rows cannot be told apart. Save the file as CSV again.');
      }
      return { name: chosen.shownName || chosen.name, rows: rows, isTable: isTable, separator: isTable ? webui.csvFile.separatorOf(text) : '',
        columnCount: readableColumnCount(rows),
        skippedLineCount: isTable ? linesOf(/^[\r\n]*/.exec(text)[0]).length - 1 : 0 };
    });
  }

  // The list whose elements have ids that start with prefix. options: screen; onChange() after a change of the texts;
  // doneWord ("sorted") and smallerHint, for the sentences about a list that is too long. Optional: blankRowWords, what
  // becomes of one row and of several rows without a text when the other columns are kept.
  function create(prefix, options) {
    var typedBox = byId(prefix + '-input');
    var fileInput = byId(prefix + '-file');
    var fileError = byId(prefix + '-file-error');
    var columnSelect = byId(prefix + '-column');
    var headerBox = byId(prefix + '-header');
    var keepBox = byId(prefix + '-keep-columns');
    var blankRowWords = options.blankRowWords || ['gets no answer', 'get no answer'];
    var sheetSelect = byId(prefix + '-sheet');
    var file = null;            // of readFile: the texts come from it instead of the text box
    var fileSerial = 0;         // a file read before the last choice is dropped
    var isReading = false;
    var texts = [];             // the texts to send, blank ones left out
    var sourceChars = null;     // the characters of source(), counted when problem() needs them

    function hasHeader() {
      return file.isTable && headerBox.checked;
    }

    function dataRows() {
      return file.rows.slice(hasHeader() ? 1 : 0);
    }

    // The place of the column with the texts, from 0; 0 also without a table.
    function column() {
      return file && file.isTable ? Number(columnSelect.value) : 0;
    }

    function columnCells() {
      var columnPos = column();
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
      if (rowCount * file.columnCount > (limits.max_source_cells || Infinity)) {
        return tooMany(rowCount * file.columnCount, 'cell', limits.max_source_cells, 'remove columns or rows in');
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
          ? (emptyCount === 1 ? blankRowWords[0] + '; it stays' : blankRowWords[1] + '; they stay') + ' in the saved file.'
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
      byId(prefix + '-paste-hint').hidden = Boolean(file);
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

    // Ends the reading of a file, also of one that is no longer wanted; returns the number of the next one.
    function nextSerial(isReadingNext) {
      isReading = isReadingNext;
      webui.setAlertText(fileError, '');
      return ++fileSerial;
    }

    function takeFiles(files) {
      if (files.length === 1) {
        takeRead(readFile(files[0]));
      } else {
        nextSerial(false);
        webui.setAlertText(fileError, files.length ? 'Choose one file at a time.' : '');
        showSheets();
        options.onChange();
      }
    }

    function showSheets() {
      if (file) {
        drawSheets(prefix, file);
      }
    }

    // reading: the promise of a file, or of another sheet of this one.
    function takeRead(reading) {
      var serial = nextSerial(true);
      options.onChange();
      reading.then(function (read) {
        if (serial !== fileSerial) {
          return;
        }
        isReading = false;
        file = read;
        showSheets();
        if (file.isTable) {
          headerBox.checked = file.rows.length > 1;
          renderColumns(longestColumn(file.columnCount));
        }
        updateTexts();
        webui.announce(file.name + ' has ' + count(texts.length, 'text') + '.');
      }, function (error) {
        if (serial === fileSerial) {
          isReading = false;
          webui.setAlertText(fileError, error.message);
          // Back to the sheet the texts are from.
          showSheets();
          options.onChange();
        }
      });
    }

    // The sentence for the submit button about the texts and the kept columns, or ''.
    function problem(limits) {
      if (isReading) {
        return READING_TEXT;
      }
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
    webui.fileChoice.wireTablePaste(options.screen, takeFiles);
    byId(prefix + '-type').addEventListener('click', function () {
      nextSerial(false);
      file = null;
      updateTexts();
      typedBox.focus();
    });
    sheetSelect.addEventListener('change', function () {
      takeRead(file.readSheet(Number(sheetSelect.value)));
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
      takeFiles: takeFiles,
      texts: function () { return texts; },
      source: source,
      column: column,
      // The name of that column in the file; '' without one.
      columnName: function () { return file && hasHeader() ? file.rows[0][column()] || '' : ''; },
      fileName: function () { return file ? file.name : ''; },
      problem: problem
    };
  }

  webui.textList = { create: create, count: count, charCount: charCount, readText: readText, readFile: readFile,
    readDocument: readDocument, documentRefusal: documentRefusal, isWordFile: isWordFile, drawSheets: drawSheets, READING_TEXT: READING_TEXT };
})();
