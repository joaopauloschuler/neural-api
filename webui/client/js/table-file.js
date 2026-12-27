/*
 * table-file.js -- one CSV or Excel file of a screen (webui.tableFile): its sheet, its column names, the column that the job
 * reads and the reasons why the table cannot be sent. Used by Match Two Tables and Label Texts from
 * Examples, twice each, Totals of a Table and Chart from a Table. See docs/CLIENT.md "Table file".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var excerpt = webui.taskScreen.excerpt;

  var EXAMPLES = 3;
  var DEFAULT_MAX_COLUMNS = 50;   // until the limits of the server are read
  // Enough rows to suggest the columns.
  var SAMPLE_ROWS = 1000;
  var MAX_CATEGORIES = 200;
  var NO_COLUMN = -1;

  // The first of columns, of describeColumns, that fits one of tests, the first test first; else NO_COLUMN.
  function firstColumn(columns, columnLeftOut, tests) {
    return tests.reduce(function (found, test) {
      return found !== NO_COLUMN ? found : columns.findIndex(function (column, columnPos) {
        return columnPos !== columnLeftOut && test(column);
      });
    }, NO_COLUMN);
  }

  // The elements have ids that start with prefix: -file, -drop, -sheet, -header, -column and so on. options: limits(), null
  // until they are read; words {item, column, purpose} of the sentences, such as 'key', 'key column' and 'compared';
  // onReading(), a file is on its way or was refused; onChange(isNewFile), the table or the column changed: the owner chooses the
  // columns that the user did not, and calls render(); isNewFile: another file or sheet. Optional: title, which starts the
  // problems; dropScreen, the element that takes a dropped file in place of -drop; noColumnText, the last choice of -column, whose
  // columnPos() is NO_COLUMN.
  function create(prefix, options) {
    var words = options.words;
    var titleStart = options.title ? options.title + ': ' : '';
    var headerBox = byId(prefix + '-header');
    var columnSelect = byId(prefix + '-column');
    var fileInput = byId(prefix + '-file');
    var file = null;            // of webui.textList.readFile
    var table = null;           // csvTable.create of it
    var isColumnByUser = false;
    var fileSerial = 0;         // a file read before the last choice is dropped
    var isReading = false;
    var charCount = null;       // of the names and cells, counted when a problem needs it
    var cellSizes = null;       // {longRow, charCount} of the column, likewise

    function refuseManyColumns(read) {
      var most = options.limits() ? options.limits().max_source_columns : DEFAULT_MAX_COLUMNS;
      if (read.columnCount > most) {
        throw new Error('A table can have up to ' + most + ' columns. This file has ' + read.columnCount.toLocaleString('en-US') +
          '. Remove some in the file.');
      }
    }

    function columnCells() {
      var columnPos = Number(columnSelect.value);
      return columnPos === NO_COLUMN ? [] : table.rows.map(function (row) { return row[columnPos]; });
    }

    // Reads the table again after a new file or a change of "The first line has the column names".
    function readTable() {
      var columnPos = isColumnByUser ? columnSelect.value : 0;
      table = csvTable.create(file, headerBox.checked, true);
      charCount = null;
      columnSelect.replaceChildren.apply(columnSelect, columnOptions().concat(options.noColumnText ? new Option(options.noColumnText, NO_COLUMN) : []));
      columnSelect.value = columnPos;
    }

    function columnOptions() {
      return table.names.map(function (name, columnPos) { return new Option(excerpt(name, 60), columnPos); });
    }

    // What csvTable.describeColumn tells of the start of each column, and hasDates, to suggest columns.
    function describeColumns() {
      var rows = table.rows.slice(0, SAMPLE_ROWS).map(function (row) { return row.map(function (cell) { return cell.trim(); }); });
      var sample = { names: table.names, rows: rows };
      var mark = csvTable.decimalOf(sample, Array.from(table.names.keys()), file).mark;
      return table.names.map(function (unused, columnPos) {
        var column = csvTable.describeColumn(sample, columnPos, mark, MAX_CATEGORIES);
        column.hasDates = !column.isNumber && csvTable.dateReadingsOf(rows.map(function (row) { return row[columnPos]; })).length > 0;
        return column;
      });
    }

    function render() {
      byId(prefix + '-drop').setAttribute('data-state', file ? 'chosen' : 'empty');
      byId(prefix + '-table').hidden = !file;
      cellSizes = null;
      if (file) {
        var examples = columnCells().filter(function (cell) { return cell.trim(); }).slice(0, EXAMPLES);
        byId(prefix + '-file-name').textContent = file.name;
        byId(prefix + '-file-size').textContent = count(table.rows.length, 'row') + ', ' + count(file.columnCount, 'column');
        byId(prefix + '-file-note').textContent = csvTable.fileNote(table);
        byId(prefix + '-column-note').textContent = examples.length === 0 ? '' : 'For example: ' +
          examples.map(function (cell) { return excerpt(cell, 40); }).join(' · ');
      }
    }

    function takeFiles(files) {
      takeRead(csvTable.readCsv(files, true, refuseManyColumns));
    }

    // reading: the promise of a file, or of another sheet of this one.
    function takeRead(reading) {
      var serial = ++fileSerial;
      isReading = true;
      webui.setAlertText(byId(prefix + '-file-error'), '');
      options.onReading();
      reading.then(function (read) {
        if (serial !== fileSerial) {
          return;
        }
        refuseManyColumns(read);
        isReading = false;
        file = read;
        isColumnByUser = false;
        webui.textList.drawSheets(prefix, file);
        headerBox.checked = file.rows.length > 1;
        readTable();
        options.onChange(true);
        webui.announce(titleStart + file.name + ' has ' + count(table.rows.length, 'row') + ' and ' + count(file.columnCount, 'column') + '.');
        if (document.activeElement === document.body) {
          byId(prefix + '-choose-other').focus({ preventScroll: true });
        }
      }).catch(function (error) {
        if (serial === fileSerial) {
          isReading = false;
          webui.setAlertText(byId(prefix + '-file-error'), error.message);
          if (file) {
            // Back to the sheet the table is from.
            webui.textList.drawSheets(prefix, file);
          }
          options.onReading();
        }
      });
    }

    function sizesOfCells(maxChars) {
      var sizes = { longRow: -1, charCount: 0 };
      columnCells().forEach(function (cell, rowPos) {
        var chars = webui.textList.charCount(cell);
        sizes.charCount += chars;
        if (chars > maxChars && sizes.longRow < 0) {
          sizes.longRow = rowPos;
        }
      });
      return sizes;
    }

    function tableProblem(limits) {
      if (table.rows.length === 0) {
        return 'This file has no rows below the column names. Choose another file.';
      }
      if (table.rows.length > limits.max_source_rows) {
        return 'A table can have up to ' + limits.max_source_rows.toLocaleString('en-US') + ' rows. This file has ' +
          table.rows.length.toLocaleString('en-US') + '. Split it into smaller files.';
      }
      cellSizes = cellSizes || sizesOfCells(limits.max_text_chars);
      if (cellSizes.longRow >= 0) {
        return 'The ' + words.item + ' of row ' + (cellSizes.longRow + 1).toLocaleString('en-US') + ' is longer than ' +
          limits.max_text_chars.toLocaleString('en-US') + ' characters. Shorten it, or choose another ' + words.column + '.';
      }
      if (cellSizes.charCount > limits.max_total_chars) {
        return 'The ' + words.item + 's have ' + cellSizes.charCount.toLocaleString('en-US') + ' characters together; up to ' +
          limits.max_total_chars.toLocaleString('en-US') + ' can be ' + words.purpose + '. Choose another ' + words.column +
          ' or a smaller file.';
      }
      return Number(columnSelect.value) === NO_COLUMN || byId(prefix + '-column-note').textContent ? '' : 'The ' + words.column + ' is empty. Choose another one.';
    }

    [prefix + '-choose', prefix + '-choose-other'].forEach(function (id) {
      byId(id).addEventListener('click', function () { fileInput.click(); });
    });
    csvTable.wireFileInput(fileInput, takeFiles);
    webui.fileChoice.wireFileDrop(options.dropScreen || byId(prefix + '-drop'), byId(prefix + '-drop'), function () { return true; }, function (event) {
      takeFiles(Array.from(event.dataTransfer.files));
    });
    byId(prefix + '-sheet').addEventListener('change', function () {
      takeRead(file.readSheet(Number(byId(prefix + '-sheet').value)));
    });
    headerBox.addEventListener('change', function () {
      readTable();
      options.onChange(false);
    });
    columnSelect.addEventListener('change', function () {
      isColumnByUser = true;
      options.onChange(false);
    });

    // Forgets the file, and one that is on its way.
    function clear() {
      fileSerial++;
      isReading = false;
      file = null;
      table = null;
      webui.setAlertText(byId(prefix + '-file-error'), '');
      render();
    }

    return {
      render: render,
      clear: clear,
      takeFiles: takeFiles,
      hasFile: function () { return file !== null; },
      // Of webui.textList.readFile; null without one.
      file: function () { return file; },
      // Without a file, and none is on its way.
      isEmpty: function () { return !file && !isReading; },
      // csvTable.create of the file; a new one after each change of the file, the sheet or the column names.
      table: function () { return table; },
      isColumnByUser: function () { return isColumnByUser; },
      // A new option per column, for another select of the screen.
      columnOptions: columnOptions,
      describeColumns: describeColumns,
      columnPos: function () { return Number(columnSelect.value); },
      setColumnPos: function (columnPos) { columnSelect.value = columnPos; },
      cellCount: function () { return table.rows.length * table.names.length; },
      charCount: function () {
        charCount = charCount === null ? [table.names].concat(table.rows).reduce(function (sum, row) {
          return sum + webui.textList.charCount(row.join(''));
        }, 0) : charCount;
        return charCount;
      },
      // The first reason why the job cannot start, or ''. limits: null until they are read.
      problem: function (limits) {
        var problem = isReading ? webui.textList.READING_TEXT : !file ? 'Choose a CSV or Excel file.' : limits ? tableProblem(limits) : '';
        return problem && titleStart + problem;
      },
      // The table as the request has it.
      body: function () {
        return { name: webui.fileChoice.displayName(file.name), columns: table.names, column: Number(columnSelect.value), rows: table.rows };
      }
    };
  }

  webui.tableFile = { create: create, firstColumn: firstColumn, NO_COLUMN: NO_COLUMN };
})();
