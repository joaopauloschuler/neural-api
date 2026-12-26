/*
 * match-tables.js -- the Match Two Tables screen (no model from Models): two CSV or Excel files read in the page (table-file.js),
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
  var usedSide = null;                // the table that was last clicked, focused or filled by a paste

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
      savedRows: savedRows,
      csvName: function (output) {
        var name = outputSource(output).name;
        return (name ? webui.taskScreen.baseName(name) : 'table') + '-matched';
      },
      deleteText: function () { return 'Both tables and their matches are deleted from the server.'; }
    }
  });

  // ---------------------------------------------------------------- the two files

  // The file of one table, with its key column; title starts its problems.
  function createSide(prefix, title) {
    return webui.tableFile.create(prefix, {
      title: title,
      words: { item: 'key', column: 'key column', purpose: 'compared' },
      limits: function () { return job.limits(); },
      onReading: function () { job.renderForm(); },
      onChange: chooseKeys
    });
  }

  // The names of the columns of side as chooseKeys compares them.
  function plainNames(side) {
    return side.table().names.map(function (name) { return name.toLowerCase(); });
  }

  // Where the user chose no key column, takes one whose name both tables have, else the first one.
  function chooseKeys() {
    if (first.hasFile() && second.hasFile() && !(first.isColumnByUser() && second.isColumnByUser())) {
      var firstNames = plainNames(first);
      var secondNames = plainNames(second);
      var firstPos = first.isColumnByUser() ? first.columnPos() : second.isColumnByUser() ? firstNames.indexOf(secondNames[second.columnPos()])
        : firstNames.findIndex(function (name) { return secondNames.indexOf(name) >= 0; });
      var secondPos = second.isColumnByUser() ? second.columnPos() : secondNames.indexOf(firstNames[firstPos]);
      first.setColumnPos(Math.max(0, firstPos));
      second.setColumnPos(Math.max(0, secondPos));
    }
    first.render();
    second.render();
    job.renderForm();
  }

  function noteUsedSide(event) {
    usedSide = event.target.closest('[id^="match-tables-first-"]') ? first
      : event.target.closest('[id^="match-tables-second-"]') ? second : usedSide;
  }

  // Pasted cells, or a table from another screen, go to an empty table, the last used one if it is empty; without one they
  // replace the last used table.
  function takePasted(files) {
    usedSide = [usedSide || first, first, second].find(function (side) { return side.isEmpty(); }) || usedSide || second;
    usedSide.takeFiles(files);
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
    byId('match-tables-source-note').textContent = 'The saved file has every row and all columns of ' +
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
      match.kind === 'same' ? '100' : match.kind === 'near' ? String(csvTable.alikePercent(match.similarity)) : '']
      .map(function (cell) { return csvTable.fileCell(cell); });
  }

  // Every row of the first table, with the cells of its match behind; the ticks do not show in Results, so a save there has
  // every match.
  function savedRows(table, output, isFromResults) {
    var firstCell = csvTable.fileCellMaker(table.first.rows);
    var secondCell = csvTable.fileCellMaker(table.second.rows);
    var rejected = (!isFromResults && rejectedByOutput.get(output.id)) || new Set();
    var noCells = table.second.columns.map(function () { return ''; });
    return [savedNames(table).map(webui.csvFile.textCell)].concat(table.first.rows.map(function (row, rowPos) {
      var match = table.matches[rowPos];
      var isRejected = rejected.has(rowPos);
      return row.map(firstCell).concat((match.row === null || isRejected ? noCells : table.second.rows[match.row]).map(secondCell),
        matchCells(match, isRejected));
    }));
  }

  function saveUnused() {
    var table = shown.table.second;
    webui.csvFile.save([table.columns.map(webui.csvFile.quotedText).join(',')].concat(shown.positions.unused.map(function (rowPos) {
      return table.rows[rowPos].map(function (cell) { return csvTable.csvField(cell); }).join(',');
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
  screen.addEventListener('pointerdown', noteUsedSide);
  screen.addEventListener('focusin', noteUsedSide);
  webui.fileChoice.wireTablePaste(screen, takePasted);
  // A file dropped beside the two tables does not open in place of the page.
  webui.fileChoice.wireFileDrop(screen, screen, function () { return false; }, null, function () {});

  job.acceptTables(takePasted);
  job.start();
})();
