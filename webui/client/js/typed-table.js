/*
 * typed-table.js -- one CSV or Excel file of a form with a type for each of its columns (webui.typedTable): the sheet, the
 * column names, the decimal mark, Number / Category / Leave out per column, and the reasons why the table cannot be sent. Also
 * the rows of a saved table with typed columns. Used by Predict a Column, Group Rows and Find Unusual Rows. See
 * docs/CLIENT.md "Typed table".
 *
 * Options of create: limits(), null until they are read; onReading(), a file is on its way; onChange(), after each render().
 * Optional: onTable(isNewFile), the columns were read again but are not drawn yet, isNewFile for another file or sheet;
 * markedColumnNote(columnPos), the note of a column to stand out, in place of the suggested one, else '';
 * leftOutNote(name), the note of a column that Leave out is suggested for because of its name, else '';
 * takePasted(files), whether the owner took a pasted table; isAcceptingDrop(), false while the owner takes dropped files itself.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var field = webui.field;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var excerpt = webui.taskScreen.excerpt;

  var EXAMPLES = 3;
  var EMPTY_CELL = '–';
  // Until the limits of the server are read, and for one it does not name.
  var DEFAULT_LIMITS = { max_columns: 50, max_values: 50 };

  function withDefaults(limits) {
    return Object.assign({}, DEFAULT_LIMITS, limits);
  }

  function columnCountProblem(columnCount, limits) {
    return columnCount <= limits.max_columns ? '' : 'A table can have up to ' + limits.max_columns + ' columns. This file has ' +
      columnCount.toLocaleString('en-US') + '. Remove some in the file.';
  }

  // Throws the sentence for a file just read, before its table is made: a very wide one would stop the page for seconds.
  // limits: null until they are read.
  function refuseManyColumns(file, limits) {
    var problem = columnCountProblem(file.columnCount, withDefaults(limits));
    if (problem) {
      throw new Error(problem);
    }
  }

  // The first cell longer than the server takes, {row, column}, or null; a column that is left out counts too.
  function longCellOf(table, maxChars) {
    for (var rowPos = 0; rowPos < table.rows.length; rowPos++) {
      var columnPos = table.rows[rowPos].findIndex(function (cell) {
        return cell.length > maxChars && webui.textList.charCount(cell) > maxChars;
      });
      if (columnPos >= 0) {
        return { row: rowPos, column: columnPos };
      }
    }
    return null;
  }

  function cellText(table, rowPos, columnPos) {
    return 'Row ' + (rowPos + 1) + ' of the column "' + excerpt(table.names[columnPos], 40) + '"';
  }

  // Why the rows, columns or cells of table, of csvTable.create, are too many or too long for the server, or ''.
  function sizeProblem(table, limits) {
    var columnCount = table.names.length;
    var rowCount = table.rows.length;
    if (rowCount === 0) {
      return 'This file has no rows below the column names. Choose another file.';
    }
    var columnProblem = columnCountProblem(columnCount, limits);
    if (columnProblem) {
      return columnProblem;
    }
    if (rowCount > limits.max_rows) {
      return 'A table can have up to ' + limits.max_rows.toLocaleString('en-US') + ' rows. This file has ' +
        rowCount.toLocaleString('en-US') + '. Split it into smaller files.';
    }
    if (rowCount * columnCount > limits.max_cells) {
      return 'This table has ' + (rowCount * columnCount).toLocaleString('en-US') + ' cells; up to ' +
        limits.max_cells.toLocaleString('en-US') + ' can be used. Remove columns or rows in the file.';
    }
    table.longCell = table.longCell === undefined ? longCellOf(table, limits.max_cell_chars) : table.longCell;
    return !table.longCell ? '' : cellText(table, table.longCell.row, table.longCell.column) + ' is longer than ' +
      limits.max_cell_chars.toLocaleString('en-US') + ' characters. Shorten it in the file.';
  }

  // The sentence about a cell of a number column that is no number.
  function numberProblem(table, rowPos, columnPos, mark) {
    return cellText(table, rowPos, columnPos) + ' is not a number: "' + excerpt(table.rows[rowPos][columnPos], 30) +
      '". The decimal mark is "' + mark + '". Write numbers such as ' + (mark === ',' ? '1234,5 or 1.234,5' : '1234.5 or 1,234.5') +
      ', without units.';
  }

  // The form whose elements have ids that start with prefix, on #screen-<prefix>: -file, -drop, -sheet, -header, -decimal,
  // -columns and so on. The options are at the top of this file.
  function create(prefix, options) {
    var screen = byId('screen-' + prefix);
    var fileInput = byId(prefix + '-file');
    var sheetSelect = byId(prefix + '-sheet');
    var headerBox = byId(prefix + '-header');
    var markSelect = byId(prefix + '-decimal');
    var columnList = byId(prefix + '-columns');
    var file = null;            // of webui.textList.readFile
    var table = null;           // csvTable.create of it
    var decimal = null;         // csvTable.decimalOf the table
    var mark = '';              // the decimal mark in use
    var userMark = '';
    var columns = [];           // csvTable.describeColumn of each
    var userTypes = {};         // by column position
    var fileSerial = 0;         // a file read before the last choice is dropped
    var isReading = false;

    function columnPositions() {
      return table.names.map(function (unused, columnPos) { return columnPos; });
    }

    function typeOf(columnPos) {
      return userTypes[columnPos] || columns[columnPos].type;
    }

    function describeColumns() {
      var maxValues = withDefaults(options.limits()).max_values;
      columns = columnPositions().map(function (columnPos) {
        var column = csvTable.describeColumn(table, columnPos, mark, maxValues);
        var leftOutNote = options.leftOutNote && column.type !== 'ignore' ? options.leftOutNote(table.names[columnPos]) : '';
        return leftOutNote ? Object.assign(column, { type: 'ignore', note: leftOutNote }) : column;
      });
    }

    // Reads the table again after a new file or a change of "The first line has the column names".
    function readTable(isNewFile) {
      table = csvTable.create(file, headerBox.checked);
      decimal = csvTable.decimalOf(table, columnPositions(), file);
      mark = userMark || decimal.mark;
      describeColumns();
      if (options.onTable) {
        options.onTable(isNewFile);
      }
      drawColumns();
      render();
    }

    function drawColumns() {
      columnList.replaceChildren.apply(columnList, table.names.map(function (name, columnPos) {
        var row = webui.cloneTemplate('tpl-typed-column');
        var typeSelect = field(row, 'type');
        field(row, 'name').textContent = name;
        typeSelect.setAttribute('aria-label', 'Type of the column ' + name);
        typeSelect.addEventListener('change', function () {
          userTypes[columnPos] = typeSelect.value;
          render();
        });
        return row;
      }));
    }

    function renderColumns() {
      Array.from(columnList.children).forEach(function (row, columnPos) {
        var column = columns[columnPos];
        var markedNote = options.markedColumnNote ? options.markedColumnNote(columnPos) : '';
        row.classList.toggle('is-marked', markedNote !== '');
        field(row, 'type').value = typeOf(columnPos);
        field(row, 'examples').textContent = Array.from(column.counts.keys()).slice(0, EXAMPLES)
          .map(function (cell) { return excerpt(cell, 40); }).join(' · ');
        field(row, 'note').textContent = [markedNote || column.note,
          column.emptyCount > 0 && column.cells.length > 0 ? count(column.emptyCount, 'empty cell') : ''].filter(Boolean).join(' · ');
      });
    }

    function render() {
      byId(prefix + '-drop').setAttribute('data-state', file ? 'chosen' : 'empty');
      byId(prefix + '-table').hidden = !file;
      if (file) {
        byId(prefix + '-file-name').textContent = file.name;
        byId(prefix + '-file-size').textContent = count(table.rows.length, 'row') + ', ' + count(file.columnCount, 'column');
        webui.setTextIfChanged(byId(prefix + '-file-note'), csvTable.fileNote(table));
        csvTable.renderDecimal(prefix + '-decimal', table, columnPositions(), decimal, mark);
        renderColumns();
      }
      options.onChange();
    }

    function refuseWideFile(read) {
      refuseManyColumns(read, options.limits());
    }

    function takeFiles(files) {
      takeRead(csvTable.readCsv(files, false, refuseWideFile));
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
        refuseWideFile(read);
        isReading = false;
        file = read;
        userTypes = {};
        userMark = '';
        webui.textList.drawSheets(prefix, file);
        headerBox.checked = file.rows.length > 1;
        readTable(true);
        webui.announce(file.name + ' has ' + count(table.rows.length, 'row') + ' and ' + count(file.columnCount, 'column') + '.');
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
          render();
        }
      });
    }

    [prefix + '-choose', prefix + '-choose-other'].forEach(function (id) {
      byId(id).addEventListener('click', function () { fileInput.click(); });
    });
    csvTable.wireFileInput(fileInput, takeFiles);
    webui.fileChoice.wireFileDrop(screen, byId(prefix + '-drop'), function () {
      return !screen.hidden && (!options.isAcceptingDrop || options.isAcceptingDrop());
    }, function (event) {
      takeFiles(Array.from(event.dataTransfer.files));
    });
    webui.fileChoice.wireTablePaste(screen, function (files) {
      if (!options.takePasted || !options.takePasted(files)) {
        takeFiles(files);
      }
    });
    sheetSelect.addEventListener('change', function () {
      takeRead(file.readSheet(Number(sheetSelect.value)));
    });
    headerBox.addEventListener('change', function () { readTable(false); });
    markSelect.addEventListener('change', function () {
      mark = userMark = markSelect.value;
      describeColumns();
      render();
    });

    return {
      render: render,
      // Always fills this form; takePasted and isAcceptingDrop are not asked.
      takeFiles: takeFiles,
      // Suggests the types again; for onLimits of webui.tableJob.
      applyLimits: function () {
        if (file) {
          describeColumns();
          render();
        }
      },
      // null without one. The other functions below need a file, except fileProblem.
      file: function () { return file; },
      table: function () { return table; },
      mark: function () { return mark; },
      columns: function () { return columns; },
      typeOf: typeOf,
      // As if the user chose type; the owner calls render().
      setType: function (columnPos, type) { userTypes[columnPos] = type; },
      // Why there is no table yet, or ''.
      fileProblem: function () {
        return isReading ? webui.textList.READING_TEXT : !file ? 'Choose a CSV or Excel file first.' : '';
      },
      // The first reason why the server would refuse the table or a number in it, or ''.
      tableProblem: function (limits) {
        var badPos = columns.findIndex(function (column, columnPos) {
          return typeOf(columnPos) === 'number' && column.badRow >= 0;
        });
        return sizeProblem(table, limits) || (badPos < 0 ? '' : numberProblem(table, columns[badPos].badRow, badPos, mark));
      },
      // '' when the columns in use, but not columnLeftOut, need at most max_inputs inputs, counted as MaxInputCount of the server does.
      inputProblem: function (limits, columnLeftOut) {
        // Two for a number; for a category one for each value, one for other values and one for an empty cell.
        var maxValues = withDefaults(limits).max_values;
        var inputCount = columns.reduce(function (sum, column, columnPos) {
          var type = columnPos === columnLeftOut ? 'ignore' : typeOf(columnPos);
          return sum + (type === 'ignore' ? 0 : type === 'number' ? 2 : Math.min(maxValues, column.counts.size) + 2);
        }, 0);
        return inputCount <= limits.max_inputs ? '' : 'The categories have too many different values together. Leave out a column with many values.';
      },
      // Why the rows are too few for the columns in use, or ''; counts what the server counts (RowsWithUsedCell, HasDifferentRows).
      // tooFewText(differentCount) is the sentence for fewer than minDifferent rows that differ.
      rowsProblem: function (limits, minDifferent, tooFewText) {
        var used = columnPositions().filter(function (columnPos) { return typeOf(columnPos) !== 'ignore'; });
        if (used.length === 0) {
          return 'Every column is left out. Choose Number or Category for at least one.';
        }
        var rows = table.rows.filter(function (row) {
          return used.some(function (columnPos) { return row[columnPos]; });
        });
        if (rows.length < limits.min_rows) {
          return 'At least ' + limits.min_rows + ' rows with a filled cell in the columns that count are needed. This table has ' +
            rows.length + '.';
        }
        var different = new Set();
        for (var rowPos = 0; rowPos < rows.length && different.size < minDifferent; rowPos++) {
          different.add(JSON.stringify(used.map(function (columnPos) { return rows[rowPos][columnPos]; })));
        }
        return different.size === minDifferent ? '' : tooFewText(different.size);
      },
      // The table as the request has it.
      body: function () {
        return { name: webui.fileChoice.displayName(file.name), decimal: mark,
          columns: table.names.map(function (name, columnPos) { return { name: name, type: typeOf(columnPos) }; }), rows: table.rows };
      }
    };
  }

  // Promises what webui.tableJob posts; rejects with the sentence when the table in body is too large to send.
  function request(path, body, limits) {
    return webui.tableJob.sizedRequest(path, body, limits.max_body_bytes, function (maxText) {
      return 'The table is larger than ' + maxText + '. Remove columns or rows in the file, then choose it again.';
    });
  }

  // ---------------------------------------------------------------- a saved table, {decimal, columns: [{name, type}], rows}

  // Fills the thead head: leading, [{name, isNumber}], then the columns of saved.
  function drawHead(head, leading, saved) {
    var row = document.createElement('tr');
    leading.concat(saved.columns.map(function (column) {
      return { name: column.name, isNumber: column.type === 'number' };
    })).forEach(function (column) { csvTable.addCell(row, 'th', column.name, column.isNumber).scope = 'col'; });
    head.replaceChildren(row);
  }

  // Appends the cells of a row of saved to the tr row.
  function addCells(row, saved, rowPos) {
    saved.columns.forEach(function (column, columnPos) {
      csvTable.addCell(row, 'td', saved.rows[rowPos][columnPos] || EMPTY_CELL, column.type === 'number');
    });
  }

  // names of columns to add to saved, with a number behind one that is taken.
  function addedNames(saved, names) {
    var taken = new Set(saved.columns.map(function (column) { return column.name; }));
    return names.map(function (name) {
      var free = csvTable.uniqueName(name, taken);
      taken.add(free);
      return free;
    });
  }

  // Every row in the order of the file, then addedCells(rowPos), one cell to save for each of names; for savedRows of webui.keptTable.
  function savedRows(saved, names, addedCells) {
    return [saved.columns.map(function (column) { return column.name; }).concat(addedNames(saved, names)).map(webui.csvFile.textCell)]
      .concat(saved.rows.map(function (row, rowPos) {
        return row.map(function (cell) { return csvTable.fileCell(cell, saved.decimal); }).concat(addedCells(rowPos));
      }));
  }

  // addedText: "Group with the name of the group".
  function saveNote(output, addedText) {
    return 'The saved file has every row and column of ' + (webui.taskScreen.outputSource(output).name || 'the table') + ', then ' + addedText +
      '. In the CSV file, a text that starts with =, +, - or @ gets an apostrophe in front, so that a spreadsheet does not run it as a formula.';
  }

  // "Age, City · customers.csv"
  function detailText(output) {
    return [excerpt(output.info.preview, 60), webui.taskScreen.outputSource(output).name].filter(Boolean).join(' · ');
  }

  webui.typedTable = { create: create, refuseManyColumns: refuseManyColumns, sizeProblem: sizeProblem, numberProblem: numberProblem,
    request: request, drawHead: drawHead, addCells: addCells, addedNames: addedNames, savedRows: savedRows, saveNote: saveNote,
    detailText: detailText };
})();
