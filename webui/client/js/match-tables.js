/*
 * match-tables.js -- the Match Two Tables screen (no model from Models): two CSV or Excel files read in the page (csv-table.js),
 * the key column of each, a job that finds for each row of the first table the row of the second one with the same or the
 * most similar key (POST /api/match-tables), a CSV file with the columns of both, and one with the rows of the second table
 * that no match uses. webui.tableJob follows the job and shows the saved tables. All texts of the files are inserted as text.
 * See docs/CLIENT.md "Match Two Tables".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var newElement = csvTable.newElement;
  var excerpt = webui.taskScreen.excerpt;
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/match-tables';
  var ROWS_PER_STEP = 100;
  var EXAMPLES = 3;
  var DEFAULT_MAX_COLUMNS = 50;   // until GET /api/match-tables is answered
  // The order in which the first kind that has rows shows. 'unused' has rows of the second table, the others of the first one.
  var KINDS = ['near', 'none', 'same', 'unused'];
  // The server compares such a key with none (IsSpaceCodePoint).
  var BLANK_KEY_PATTERN = /^[\s\u0000-\u001f\u0085\u200b]*$/;
  var MATCH_NAMES = { same: 'the same text', near: 'nearly the same text', loose: 'also names with a typing error' };
  var SAVED_KINDS = { same: 'Exact', near: 'Similar', none: 'Not found', blank: 'No key' };

  var screen = byId('screen-match-tables');
  var rowList = byId('match-tables-rows');
  var moreButton = byId('match-tables-more');
  var saveUnusedButton = byId('match-tables-save-unused');
  var rejectedByOutput = new Map();   // output id -> Set of the rejected rows of the first table, from 0; a reload loses them
  // {table, rejected, positions, the rows of each kind, firstRowOf, the earlier row with the key of each repeated row, kind,
  // the one that shows} of the drawn table.
  var shown = null;

  var first = createSide('match-tables-first', 'First table');
  var second = createSide('match-tables-second', 'Second table');
  var job = webui.tableJob.create('match-tables', {
    jobKind: 'match_tables',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The tables were not matched.',
      partlyDone: 'The tables were not matched.',
      heading: 'Matched tables',
      headingBefore: 'Matched tables from before'
    },
    problem: function (limits) {
      return first.problem(limits) || second.problem(limits) || (limits ? togetherProblem(limits) : '');
    },
    request: matchRequest,
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return foundText(shownJob.result.output.info); },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      automaticName: function (info, output) {
        return [outputSource(output).name, output.settings.second_name].filter(Boolean).join(' · ') || info.preview;
      },
      draw: drawTable,
      renderButtons: function (isLoading) { webui.setDisabledReason(saveUnusedButton, 'loading', isLoading); },
      csvLines: csvLines,
      csvName: function (output) {
        var name = outputSource(output).name;
        return (name ? webui.taskScreen.baseName(name) : 'table') + '-matched';
      },
      deleteText: function () { return 'Both tables and their matches are deleted from the server.'; }
    }
  });

  // ---------------------------------------------------------------- the two files

  // The file, its sheet and its key column, in the elements whose ids start with prefix. title starts its problems.
  function createSide(prefix, title) {
    var headerBox = byId(prefix + '-header');
    var keySelect = byId(prefix + '-column');
    var fileInput = byId(prefix + '-file');
    var file = null;            // of webui.textList.readFile
    var table = null;           // csvTable.create of it
    var isKeyByUser = false;
    var fileSerial = 0;         // a file read before the last choice is dropped
    var isReading = false;
    var charCount = null;       // of the names and cells, counted when a problem needs it
    var keySizes = null;        // {longRow, charCount} of the key column, likewise

    function refuseManyColumns(read) {
      var most = job.limits() ? job.limits().max_source_columns : DEFAULT_MAX_COLUMNS;
      if (read.columnCount > most) {
        throw new Error('A table can have up to ' + most + ' columns. This file has ' + read.columnCount.toLocaleString('en-US') +
          '. Remove some in the file.');
      }
    }

    function keyCells() {
      var keyPos = Number(keySelect.value);
      return table.rows.map(function (row) { return row[keyPos]; });
    }

    // Reads the table again after a new file or a change of "The first line has the column names".
    function readTable() {
      var keyPos = isKeyByUser ? keySelect.value : 0;
      table = csvTable.create(file, headerBox.checked, true);
      charCount = null;
      keySelect.replaceChildren.apply(keySelect, table.names.map(function (name, columnPos) {
        return new Option(excerpt(name, 60), columnPos);
      }));
      keySelect.value = keyPos;
    }

    function render() {
      byId(prefix + '-drop').setAttribute('data-state', file ? 'chosen' : 'empty');
      byId(prefix + '-table').hidden = !file;
      keySizes = null;
      if (file) {
        var examples = keyCells().filter(function (cell) { return cell.trim(); }).slice(0, EXAMPLES);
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
      job.renderForm();
      reading.then(function (read) {
        if (serial !== fileSerial) {
          return;
        }
        refuseManyColumns(read);
        isReading = false;
        file = read;
        isKeyByUser = false;
        webui.textList.drawSheets(prefix, file);
        headerBox.checked = file.rows.length > 1;
        readTable();
        chooseKeys();
        webui.announce(title + ': ' + file.name + ' has ' + count(table.rows.length, 'row') + ' and ' + count(file.columnCount, 'column') + '.');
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
          job.renderForm();
        }
      });
    }

    function sizesOfKeys(maxChars) {
      var sizes = { longRow: -1, charCount: 0 };
      keyCells().forEach(function (cell, rowPos) {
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
      keySizes = keySizes || sizesOfKeys(limits.max_text_chars);
      if (keySizes.longRow >= 0) {
        return 'The key of row ' + (keySizes.longRow + 1).toLocaleString('en-US') + ' is longer than ' +
          limits.max_text_chars.toLocaleString('en-US') + ' characters. Shorten it, or choose another key column.';
      }
      if (keySizes.charCount > limits.max_total_chars) {
        return 'The keys have ' + keySizes.charCount.toLocaleString('en-US') + ' characters together; up to ' +
          limits.max_total_chars.toLocaleString('en-US') + ' can be compared. Choose another key column or a smaller file.';
      }
      return byId(prefix + '-column-note').textContent ? '' : 'The key column is empty. Choose another one.';
    }

    [prefix + '-choose', prefix + '-choose-other'].forEach(function (id) {
      byId(id).addEventListener('click', function () { fileInput.click(); });
    });
    csvTable.wireFileInput(fileInput, takeFiles);
    // Each table takes the files dropped on it.
    webui.fileChoice.wireFileDrop(byId(prefix + '-drop'), byId(prefix + '-drop'), function () { return true; }, function (event) {
      takeFiles(Array.from(event.dataTransfer.files));
    });
    byId(prefix + '-sheet').addEventListener('change', function () {
      takeRead(file.readSheet(Number(byId(prefix + '-sheet').value)));
    });
    headerBox.addEventListener('change', function () {
      readTable();
      chooseKeys();
    });
    keySelect.addEventListener('change', function () {
      isKeyByUser = true;
      chooseKeys();
    });

    return {
      render: render,
      hasFile: function () { return file !== null; },
      isKeyByUser: function () { return isKeyByUser; },
      // The names of the columns as chooseKeys compares them.
      plainNames: function () { return table.names.map(function (name) { return name.toLowerCase(); }); },
      keyPos: function () { return Number(keySelect.value); },
      setKeyPos: function (columnPos) { keySelect.value = columnPos; },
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
        return problem && title + ': ' + problem;
      },
      // The table as the request has it.
      body: function () {
        return { name: webui.fileChoice.displayName(file.name), columns: table.names, column: Number(keySelect.value), rows: table.rows };
      }
    };
  }

  // Where the user chose no key column, takes one whose name both tables have, else the first one.
  function chooseKeys() {
    if (first.hasFile() && second.hasFile() && !(first.isKeyByUser() && second.isKeyByUser())) {
      var firstNames = first.plainNames();
      var secondNames = second.plainNames();
      var firstPos = first.isKeyByUser() ? first.keyPos() : second.isKeyByUser() ? firstNames.indexOf(secondNames[second.keyPos()])
        : firstNames.findIndex(function (name) { return secondNames.indexOf(name) >= 0; });
      var secondPos = second.isKeyByUser() ? second.keyPos() : secondNames.indexOf(firstNames[firstPos]);
      first.setKeyPos(Math.max(0, firstPos));
      second.setKeyPos(Math.max(0, secondPos));
    }
    first.render();
    second.render();
    job.renderForm();
  }

  function togetherProblem(limits) {
    function tooMany(number, noun, most) {
      return number <= most ? '' : 'The two tables have ' + count(number, noun) + ' together; up to ' + most.toLocaleString('en-US') +
        ' can be matched. Remove columns or rows in the files.';
    }
    return tooMany(first.cellCount() + second.cellCount(), 'cell', limits.max_source_cells) ||
      tooMany(first.charCount() + second.charCount(), 'character', limits.max_source_chars);
  }

  function matchRequest() {
    return webui.tableJob.sizedRequest(PATH, {
      match: document.querySelector('input[name="match-tables-match"]:checked').value,
      first: first.body(),
      second: second.body()
    }, job.limits().max_body_bytes, function (maxText) {
      return 'The two tables are together larger than ' + maxText + '. Remove columns or rows in the files, then choose them again.';
    });
  }

  // ---------------------------------------------------------------- the rows

  // "Of 340 rows, 300 match exactly, 25 are similar, 15 were not found."
  function foundText(info) {
    function part(number, one, several) {
      return number.toLocaleString('en-US') + ' ' + (number === 1 ? one : several);
    }
    return 'Of ' + count(info.row_count, 'row') + ', ' + [part(info.same_count, 'matches exactly', 'match exactly'),
      part(info.near_count, 'is similar', 'are similar'), part(info.none_count, 'was not found', 'were not found')]
      .concat(info.blank_count ? part(info.blank_count, 'has no key', 'have no key') : []).join(', ') + '.';
  }

  function secondName(table) {
    return table.second.name || 'the second table';
  }

  function rowText(rowPos) {
    return 'Row ' + (rowPos + 1).toLocaleString('en-US');
  }

  // The key and the other cells of a row of table, first.
  function rowParts(table, rowPos, details) {
    var others = csvTable.otherCellsText(table.columns, table.rows[rowPos], table.column);
    var detail = newElement('p', 'result-detail mt-0 mb-0', '');
    detail.append.apply(detail, details);
    if (others) {
      detail.append(' · ' + others);
    }
    return [newElement('p', 'find-duplicates-text', table.rows[rowPos][table.column]), detail];
  }

  // Why a row of the second table could not be used, if the reason is its key.
  function unusedReason(rowPos) {
    var table = shown.table;
    return shown.firstRowOf.has(rowPos) ? ' · Same key as row ' + (shown.firstRowOf.get(rowPos) + 1).toLocaleString('en-US')
      : BLANK_KEY_PATTERN.test(table.second.rows[rowPos][table.second.column]) ? ' · No key' : '';
  }

  function rowElement(rowPos) {
    var table = shown.table;
    var isSecond = shown.kind === 'unused';
    var match = isSecond ? { kind: 'unused', row: null } : table.matches[rowPos];
    var item = newElement('li', 'find-duplicates-row match-tables-row', '');
    var words = newElement('div', 'find-duplicates-words', '');
    words.id = 'match-tables-row-' + rowPos + '-words';
    words.append.apply(words, rowParts(isSecond ? table.second : table.first, rowPos,
      [rowText(rowPos) + (isSecond ? ' of ' + secondName(table) + unusedReason(rowPos) : '')]));
    if (match.row !== null) {
      var partner = newElement('div', 'match-tables-partner', '');
      partner.append.apply(partner, rowParts(table.second, match.row, [rowText(match.row) + ' of ' + secondName(table) + ' · ',
        newElement('strong', '', match.kind === 'same' ? 'Same' : csvTable.alikeText(match.similarity))]));
      words.append(partner);
    }
    if (match.kind === 'near') {
      item.append(csvTable.createTick('match-tables-row-' + rowPos, 'Reject', rowPos, shown.rejected.has(rowPos)));
    }
    item.append(words);
    return item;
  }

  // Appends the next rows of the shown kind; returns the first new one.
  function addRows() {
    var positions = shown.positions[shown.kind];
    var firstPlace = rowList.children.length;
    rowList.append.apply(rowList, positions.slice(firstPlace, firstPlace + ROWS_PER_STEP).map(rowElement));
    var rowCount = rowList.children.length;
    moreButton.hidden = rowCount === positions.length;
    byId('match-tables-more-note').textContent = moreButton.hidden ? '' : rowCount.toLocaleString('en-US') + ' of ' +
      count(positions.length, 'row') + ' are shown.';
    return rowList.children[firstPlace];
  }

  function showKind(kind) {
    shown.kind = kind;
    byId('match-tables-kind-' + kind).checked = true;
    byId('match-tables-near-hint').hidden = kind !== 'near';
    byId('match-tables-same-hint').hidden = kind !== 'same';
    rowList.replaceChildren();
    addRows();
    byId('match-tables-box').scrollTo(0, 0);
  }

  function renderCount(kind) {
    byId('match-tables-kind-' + kind).disabled = shown.positions[kind].length === 0;
    byId('match-tables-count-' + kind).textContent = shown.positions[kind].length.toLocaleString('en-US');
  }

  // The rows of the second table that no match uses, without the rejected matches.
  function renderUnused() {
    var used = new Set();
    shown.table.matches.forEach(function (match, rowPos) {
      if (match.row !== null && !shown.rejected.has(rowPos)) {
        used.add(match.row);
      }
    });
    shown.positions.unused = Array.from(shown.table.second.rows.keys()).filter(function (rowPos) { return !used.has(rowPos); });
    renderCount('unused');
    webui.setDisabledReason(saveUnusedButton, 'none', shown.positions.unused.length === 0);
  }

  function renderRejected() {
    var nearCount = shown.positions.near.length;
    var rejectedCount = shown.rejected.size;
    webui.setTextIfChanged(byId('match-tables-rejected'), nearCount === 0 ? '' : rejectedCount.toLocaleString('en-US') + ' of ' +
      count(nearCount, 'similar row') + (rejectedCount === 1 ? ' is' : ' are') + ' rejected.');
  }

  // ---------------------------------------------------------------- the table

  function repeatsText(table) {
    var repeatCount = table.repeats.length;
    return repeatCount === 0 ? '' : count(repeatCount, 'row') + ' of ' + secondName(table) + (repeatCount === 1 ? ' has' : ' have') +
      ' a key that is there already. The first one is used.';
  }

  function drawTable(table, canCorrect, isReread, output) {
    var info = output.info;
    var kind = isReread ? shown.kind : '';
    if (!rejectedByOutput.has(output.id)) {
      rejectedByOutput.set(output.id, new Set());
    }
    shown = { table: table, rejected: rejectedByOutput.get(output.id), kind: kind,
      positions: { near: [], none: [], same: [], blank: [], unused: [] },
      firstRowOf: new Map(table.repeats.map(function (repeat) { return [repeat.row, repeat.first_row]; })) };
    table.matches.forEach(function (match, rowPos) { shown.positions[match.kind].push(rowPos); });
    KINDS.forEach(renderCount);
    renderUnused();
    byId('match-tables-found').textContent = foundText(info);
    byId('match-tables-repeats').textContent = repeatsText(table);
    byId('match-tables-source-note').textContent = 'The CSV file has every row and all columns of ' +
      (table.first.name || 'the first table') + ', then the columns of ' + secondName(table) + ', Match and Similarity (%).';
    kind = kind || KINDS.find(function (tried) { return shown.positions[tried].length > 0; });
    byId('match-tables-list').hidden = !kind;
    if (kind) {
      showKind(kind);
    }
    renderRejected();
    return [excerpt(info.preview, 60), MATCH_NAMES[table.match], outputSource(output).name, table.second.name].filter(Boolean).join(' · ');
  }

  // The column names of both tables and of the two about the match; one of the second table gets a number when the first one
  // has it too, one about the match when any table has it.
  function savedNames(table) {
    var firstNames = new Set(table.first.columns);
    var taken = new Set(table.first.columns.concat(table.second.columns));
    return table.first.columns.concat(table.second.columns.map(function (name) {
      var unique = firstNames.has(name) ? csvTable.uniqueName(name, taken) : name;
      taken.add(unique);
      return unique;
    }), ['Match', 'Similarity (%)'].map(function (name) { return csvTable.uniqueName(name, taken); }));
  }

  // The cells of the columns Match and Similarity (%).
  function matchCells(match, isRejected) {
    return [isRejected ? 'Rejected' : SAVED_KINDS[match.kind],
      match.kind === 'same' ? '100' : match.kind === 'near' ? String(csvTable.alikePercent(match.similarity)) : ''];
  }

  function csvLine(cells) {
    return cells.map(function (cell) { return csvTable.csvField(cell); }).join(',');
  }

  // Every row of the first table, with the cells of its match behind; the ticks do not show in Results, so a save there has
  // every match.
  function csvLines(table, output, isFromResults) {
    var rejected = (!isFromResults && rejectedByOutput.get(output.id)) || new Set();
    var noCells = table.second.columns.map(function () { return ''; });
    return [savedNames(table).map(webui.csvFile.quotedText).join(',')].concat(table.first.rows.map(function (row, rowPos) {
      var match = table.matches[rowPos];
      var isRejected = rejected.has(rowPos);
      return csvLine(row.concat(match.row === null || isRejected ? noCells : table.second.rows[match.row],
        matchCells(match, isRejected)));
    }));
  }

  function saveUnused() {
    var table = shown.table.second;
    webui.csvFile.save([table.columns.map(webui.csvFile.quotedText).join(',')].concat(shown.positions.unused.map(function (rowPos) {
      return csvLine(table.rows[rowPos]);
    })), (table.name ? webui.taskScreen.baseName(table.name) : 'second-table') + '-not-used.csv');
  }

  // ---------------------------------------------------------------- start

  KINDS.forEach(function (kind) {
    byId('match-tables-kind-' + kind).addEventListener('change', function () { showKind(kind); });
  });
  rowList.addEventListener('change', function (event) {
    var rowPos = Number(event.target.dataset.row);
    if (event.target.checked) {
      shown.rejected.add(rowPos);
    } else {
      shown.rejected.delete(rowPos);
    }
    renderRejected();
    renderUnused();
  });
  saveUnusedButton.addEventListener('click', saveUnused);
  moreButton.addEventListener('click', function () {
    var item = addRows();
    item.tabIndex = -1;
    item.focus();
  });
  // A file dropped beside the two tables does not open in place of the page.
  webui.fileChoice.wireFileDrop(screen, screen, function () { return false; }, null, function () {});

  job.start();
})();
