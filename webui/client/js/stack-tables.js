/*
 * stack-tables.js -- the Put Tables Together screen (no model from Models): 2 to 20 CSV or Excel files read in the page, the
 * column of each file that goes into each column of the result, the columns that get another decimal mark, warnings about dates,
 * and a job that writes the rows below each other (POST /api/stack-tables). webui.tableJob follows the job and shows the saved
 * tables. All texts of the files are inserted as text. See docs/CLIENT.md "Put Tables Together".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var field = webui.field;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var newElement = csvTable.newElement;
  var excerpt = webui.taskScreen.excerpt;

  var PATH = '/api/stack-tables';
  var ROWS_PER_STEP = 50;
  var MAX_SHOWN_CHARS = 200;
  var EXAMPLES = 3;
  // Enough rows to see whether a column of the result has numbers.
  var SAMPLE_ROWS = 1000;
  var DEFAULT_MAX_TABLES = 20;     // until the limits of the server are read
  var DEFAULT_MAX_COLUMNS = 50;
  // From this share of numbers on, a column with a decimal mark gets the one of the result; from the lower one on, it is offered.
  var NUMBERS_SHARE = 0.8;
  var OFFERED_SHARE = 0.5;
  var FILE_COLUMN_NAME = 'File';
  var MARK_NAMES = { '.': 'point', ',': 'comma' };

  var screen = byId('screen-stack-tables');
  var fileInput = byId('stack-tables-file');
  var fileList = byId('stack-tables-files');
  var fileError = byId('stack-tables-file-error');
  var columnsBox = byId('stack-tables-columns');
  var gridHead = byId('stack-tables-grid-head');
  var gridBody = byId('stack-tables-grid-rows');
  var unusedList = byId('stack-tables-unused');
  var marksList = byId('stack-tables-marks');
  var fileColumnBox = byId('stack-tables-file-column');
  var fileColumnName = byId('stack-tables-file-column-name');
  var rowBody = byId('stack-tables-rows');
  var moreButton = byId('stack-tables-more');

  // The files in the order of their rows: {id, name (no two equal), file of webui.textList.readFile, table of csvTable.create,
  // hasHeader, decimal of csvTable.decimalOf, userMark, picks (result column id -> position in table), switches (position ->
  // whether the user lets its mark change), isOpen, isReading another sheet, cache of what one column shows}.
  var entries = [];
  var columns = [];                // of the result: {id, name, sourceName, the name in the file it came from}
  var leftOutKeys = new Set();     // keyOf the names of columns that the user left out, of every file
  var nextId = 1;
  var waitingFiles = [];           // chosen, not read yet
  var isReadingFiles = false;
  var fileErrors = [];
  var wasMatching = true;
  var drawnParts = new Map();      // element -> what drawPart drew last
  var sentChanges = [];            // changesText of the files in the request that is on its way
  var changesByJob = new Map();    // job id -> its sentChanges; a reload loses them
  var shownTable = null;

  var job = webui.tableJob.create('stack-tables', {
    jobKind: 'stack_tables',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The tables were not put together.',
      partlyDone: 'The tables were not put together.',
      heading: 'One table',
      headingBefore: 'Table from before'
    },
    problem: formProblem,
    request: stackRequest,
    onSent: function (sentJob) {
      if (sentJob) {
        changesByJob.set(sentJob.id, sentChanges);
      }
    },
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    loadingText: function (shownJob) { return shownJob.state === 'running' && !shownJob.detail ? 'Preparing the tables…' : ''; },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return foundText(shownJob.result.output.info); },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      automaticName: function (info) { return excerpt(info.preview, 60) || 'Tables together'; },
      draw: drawTable,
      savedRows: savedRows,
      csvName: function (output) {
        var name = webui.taskScreen.outputSource(output).name;
        return (name ? webui.taskScreen.baseName(name) : 'tables') + '-together';
      },
      deleteText: function () { return 'The table with the rows of all files is deleted from the server.'; }
    }
  });

  function limitOr(name, defaultLimit) {
    return job.limits() ? job.limits()[name] : defaultLimit;
  }

  // As the server compares names.
  function keyOf(name) {
    return name.trim().toLowerCase();
  }

  function quoted(name) {
    return '"' + excerpt(name, 40) + '"';
  }

  // name, or "name (2)" and so on, when others has it in any mix of upper and lower case.
  function uniqueColumnName(name, others) {
    var keys = new Set(others.map(keyOf));
    return csvTable.uniqueName(name, { has: function (tried) { return keys.has(keyOf(tried)); } });
  }

  // ---------------------------------------------------------------- the files

  function takeFiles(files) {
    var room = limitOr('max_tables', DEFAULT_MAX_TABLES) - entries.length - waitingFiles.length;
    var refused = files.slice(Math.max(0, room));
    fileErrors = refused.length === 0 ? [] : ['Up to ' + limitOr('max_tables', DEFAULT_MAX_TABLES) + ' files can be put together. Not added: ' +
      refused.map(function (file) { return file.shownName || file.name; }).join(', ') + '.'];
    waitingFiles = waitingFiles.concat(files.slice(0, Math.max(0, room)));
    showFileErrors();
    readWaitingFiles();
  }

  function showFileErrors() {
    webui.setAlertText(fileError, fileErrors.join('\n'));
  }

  function refuseManyColumns(file) {
    webui.typedTable.refuseManyColumns(file, { max_columns: limitOr('max_source_columns', DEFAULT_MAX_COLUMNS) });
  }

  // One file after the other, so that they keep their order and only one is unpacked at a time.
  async function readWaitingFiles() {
    if (isReadingFiles) {
      return;
    }
    isReadingFiles = true;
    var added = [];
    while (waitingFiles.length > 0) {
      var chosen = waitingFiles[0];
      job.renderForm();
      try {
        var file = await csvTable.readCsv([chosen], true, refuseManyColumns);
        refuseManyColumns(file);
        added.push(addEntry(file));
        renderFiles();
      } catch (error) {
        fileErrors.push((chosen.shownName || chosen.name) + ': ' + error.message);
        showFileErrors();
      }
      waitingFiles.shift();
    }
    isReadingFiles = false;
    renderAll();
    if (added.length > 0 && !screen.hidden) {
      webui.announce(added.map(function (entry) { return entry.name + ' has ' + sizeText(entry) + '.'; }).join(' '));
      if (document.activeElement === document.body) {
        byId('stack-tables-choose-other').focus({ preventScroll: true });
      }
    }
  }

  function sizeText(entry) {
    return count(entry.table.rows.length, 'row') + ' and ' + count(entry.table.names.length, 'column');
  }

  function addEntry(file) {
    var entry = { id: nextId++, name: '', file: null, table: null, hasHeader: true, decimal: null, userMark: '', picks: new Map(),
      switches: new Map(), isOpen: false, isReading: false, cache: new Map() };
    entries.push(entry);
    setFile(entry, file);
    return entry;
  }

  // file: of webui.textList.readFile, new or another sheet.
  function setFile(entry, file) {
    entry.file = file;
    // A file with nothing but the names of the other files is a month without rows.
    var keys = new Set(columns.map(function (column) { return keyOf(column.sourceName); }));
    entry.hasHeader = file.rows.length > 1 || file.rows[0].some(function (cell) { return keys.has(keyOf(cell)); });
    readTable(entry);
    entry.isOpen = entry.isOpen || csvTable.decimalNote(entry.decimal, markOf(entry)) !== '';
  }

  // Reads the table of the file again and forgets what the user chose for it.
  function readTable(entry) {
    var table = csvTable.create(entry.file, entry.hasHeader, true);
    entry.table = table;
    entry.trimmed = { rows: table.rows.map(function (row) { return row.map(function (cell) { return cell.trim(); }); }) };
    entry.decimal = csvTable.decimalOf(entry.trimmed, Array.from(table.names.keys()), entry.file);
    entry.userMark = '';
    entry.cache = new Map();
    entry.switches.clear();
    entry.picks.clear();
    onEntriesChanged();
    if (!startResult()) {
      matchColumns(entry, columns);
    }
  }

  // Gives a result without columns those of the first file, unless the user left them all out; returns whether it did.
  function startResult() {
    var first = entries[0];
    if (!first || columns.length > 0 || leftOutKeys.size > 0) {
      return false;
    }
    first.table.names.forEach(function (name, columnPos) { first.picks.set(addColumn(name).id, columnPos); });
    entries.forEach(function (entry) { matchColumns(entry, columns); });
    return true;
  }

  function removeEntry(entry) {
    var entryPos = entries.indexOf(entry);
    entries.splice(entryPos, 1);
    // Drops a sheet that is on its way.
    entry.isReading = false;
    onEntriesChanged();
    startResult();
    renderAll();
    webui.announce(entry.name + ' is removed.');
    var next = entries[Math.min(entryPos, entries.length - 1)];
    byId(next ? 'stack-tables-file-' + next.id + '-remove' : 'stack-tables-choose').focus({ preventScroll: true });
  }

  // direction: -1 for up, 1 for down.
  function moveEntry(entry, direction) {
    var entryPos = entries.indexOf(entry) + direction;
    var prefix = 'stack-tables-file-' + entry.id;
    entries.splice(entryPos - direction, 1);
    entries.splice(entryPos, 0, entry);
    renderAll();
    // The last step disables the pressed button.
    var pressed = byId(prefix + (direction < 0 ? '-up' : '-down'));
    (pressed.disabled ? byId(prefix + (direction < 0 ? '-down' : '-up')) : pressed).focus({ preventScroll: true });
    byId(prefix + '-remove').closest('li').scrollIntoView({ block: 'nearest' });
    webui.announce(entry.name + ' is file ' + (entryPos + 1) + ' of ' + entries.length + ' now.');
  }

  // Names the files in the order in which they were added, so that a move changes no name, and drops the columns and answers that belong to no file any more.
  function onEntriesChanged() {
    var taken = new Set();
    entries.slice().sort(function (entry, other) { return entry.id - other.id; }).forEach(function (entry, entryPos) {
      entry.name = csvTable.uniqueName(webui.fileChoice.displayName(entry.file.name) || 'Table ' + (entryPos + 1), taken);
      taken.add(entry.name);
    });
    columns = columns.filter(function (column) { return entries.some(function (entry) { return entry.picks.has(column.id); }); });
    var keys = new Set(entries.flatMap(function (entry) { return entry.table.names.map(keyOf); }));
    leftOutKeys.forEach(function (key) {
      if (!keys.has(key)) {
        leftOutKeys.delete(key);
      }
    });
  }

  // reading: another sheet of entry; a sheet chosen later, or a removed file, drops it.
  function readSheet(entry, sheetPos) {
    var reading = entry.isReading = entry.file.readSheet(sheetPos);
    fileErrors = [];
    showFileErrors();
    job.renderForm();
    reading.then(function (file) {
      if (entry.isReading === reading) {
        refuseManyColumns(file);
        setFile(entry, file);
        webui.announce(entry.name + ' has ' + sizeText(entry) + '.');
      }
    }).catch(function (error) {
      if (entry.isReading === reading) {
        fileErrors = [entry.name + ': ' + error.message];
        showFileErrors();
        // Back to the sheet the table is from.
        drawnParts.delete(fileList);
      }
    }).then(function () {
      if (entry.isReading === reading) {
        entry.isReading = false;
        renderAll();
      }
    });
  }

  function markOf(entry) {
    return entry.userMark || entry.decimal.mark;
  }

  // That of the first file that shows one, so that a list of names in front does not decide.
  function resultMark() {
    var deciding = entries.find(function (entry) { return entry.userMark || entry.decimal.isCertain; }) || entries[0];
    return deciding ? markOf(deciding) : '.';
  }

  // What make() finds in a column of the file, kept until its table changes.
  function cached(entry, key, make) {
    if (!entry.cache.has(key)) {
      entry.cache.set(key, make());
    }
    return entry.cache.get(key);
  }

  function examplesOf(entry, columnPos) {
    return cached(entry, 'examples ' + columnPos, function () {
      var examples = [];
      for (var rowPos = 0; rowPos < entry.table.rows.length && examples.length < EXAMPLES; rowPos++) {
        var cell = entry.trimmed.rows[rowPos][columnPos];
        if (cell && examples.indexOf(cell) < 0) {
          examples.push(cell);
        }
      }
      return examples.length === 0 ? 'No cell has a text' : examples.map(function (cell) { return excerpt(cell, 25); }).join(' · ');
    });
  }

  // ---------------------------------------------------------------- the columns of the result

  function addColumn(sourceName) {
    var column = { id: nextId++, sourceName: sourceName,
      name: uniqueColumnName(sourceName, columns.map(function (other) { return other.name; })) };
    columns.push(column);
    return column;
  }

  // Gives each of wanted that has no column of the file yet a free one with its name; equal upper and lower case goes first.
  function matchColumns(entry, wanted) {
    var names = entry.table.names;
    var taken = new Set(entry.picks.values());
    [
      function (name, column) { return name === column.sourceName; },
      function (name, column) { return keyOf(name) === keyOf(column.sourceName); },
      function (name, column) { return keyOf(name) === keyOf(column.name); }
    ].forEach(function (isMatch) {
      wanted.forEach(function (column) {
        var columnPos = entry.picks.has(column.id) ? -1 : names.findIndex(function (name, tried) {
          return !taken.has(tried) && isMatch(name, column);
        });
        if (columnPos >= 0) {
          entry.picks.set(column.id, columnPos);
          taken.add(columnPos);
        }
      });
    });
  }

  // columnPos: -1 for none. A column of the file goes into one column of the result, so another one loses it.
  function pickColumn(entry, column, columnPos) {
    entry.picks.delete(column.id);
    if (columnPos < 0) {
      return;
    }
    var loser = columns.find(function (other) { return entry.picks.get(other.id) === columnPos; });
    if (loser) {
      entry.picks.delete(loser.id);
      webui.announce(quoted(loser.name) + ' has no column of ' + entry.name + ' now.');
    }
    entry.picks.set(column.id, columnPos);
  }

  // The columns of the files that no column of the result has, those with one name together: [{key, name, isLeftOut,
  // places: [{entry, columnPos}]}].
  function unusedColumns() {
    var unused = new Map();
    entries.forEach(function (entry) {
      var used = new Set(entry.picks.values());
      entry.table.names.forEach(function (name, columnPos) {
        var key = keyOf(name);
        if (!used.has(columnPos)) {
          if (!unused.has(key)) {
            unused.set(key, { key: key, name: name, isLeftOut: leftOutKeys.has(key), places: [] });
          }
          unused.get(key).places.push({ entry: entry, columnPos: columnPos });
        }
      });
    });
    return Array.from(unused.values());
  }

  function placesText(places) {
    return namesText(Array.from(new Set(places.map(function (place) { return place.entry; }))));
  }

  function namesText(someEntries) {
    return someEntries.map(function (entry) { return entry.name; }).join(', ');
  }

  function useAsNewColumn(unused) {
    leftOutKeys.delete(unused.key);
    var column = addColumn(unused.name);
    entries.forEach(function (entry) { matchColumns(entry, [column]); });
    return column;
  }

  function leaveOutColumn(column) {
    entries.forEach(function (entry) {
      if (entry.picks.has(column.id)) {
        leftOutKeys.add(keyOf(entry.table.names[entry.picks.get(column.id)]));
        entry.picks.delete(column.id);
      }
    });
    columns.splice(columns.indexOf(column), 1);
  }

  function fileColumn() {
    return fileColumnBox.checked ? fileColumnName.value : null;
  }

  // Until the user writes one, a name that no column has.
  function suggestFileColumnName() {
    if (!fileColumnName.dataset.isByUser) {
      fileColumnName.value = uniqueColumnName(FILE_COLUMN_NAME, columns.map(function (column) { return column.name; }));
    }
  }

  // ---------------------------------------------------------------- decimal marks

  // Without the characters that the server takes off (Trim); a no-break space stays.
  function serverTrim(cell) {
    return cell.replace(/^[\u0000-\u0020]+|[\u0000-\u0020]+$/g, '');
  }

  function isNetworkAddress(text) {
    return /^\d{1,3}(\.\d{1,3}){3}$/.test(text) && text.split('.').every(function (part) { return Number(part) <= 255; });
  }

  // cell as the job writes it in a column whose mark changes (CellWithDecimalMark of the server), without outer spaces.
  function changedCell(cell, fromMark, toMark) {
    var text = serverTrim(cell);
    if (!csvTable.isNumber(text, fromMark) || isNetworkAddress(text) ||
        (csvTable.isNumber(text, toMark) && csvTable.numberOf(text, fromMark) === csvTable.numberOf(text, toMark))) {
      return text;
    }
    return Array.from(text).map(function (char) {
      return char === fromMark ? toMark : /[\d+\-e]/i.test(char) ? char : '';
    }).join('');
  }

  // {filledCount, numberCount, hasDecimals, hasMisread, whether toMark reads one as another number, such as 1.234, changedCount, example and exampleAfter of a changed cell, keptCount and keptExample of
  // the cells with fromMark that stay} of a column of the file.
  function markStats(entry, columnPos, fromMark, toMark) {
    return cached(entry, 'marks ' + columnPos + fromMark + toMark, function () {
      var stats = { filledCount: 0, numberCount: 0, hasDecimals: false, hasMisread: false, changedCount: 0, example: '', exampleAfter: '', keptCount: 0, keptExample: '' };
      entry.table.rows.forEach(function (row) {
        var text = serverTrim(row[columnPos]);
        if (!text) {
          return;
        }
        var hasMark = text.indexOf(fromMark) >= 0;
        var after = changedCell(text, fromMark, toMark);
        stats.filledCount++;
        if (csvTable.isNumber(text, fromMark)) {
          stats.numberCount++;
          stats.hasDecimals = stats.hasDecimals || hasMark;
          stats.hasMisread = stats.hasMisread || (after !== text && csvTable.isNumber(text, toMark));
        }
        if (after !== text) {
          stats.changedCount++;
          if (!stats.example) {
            stats.example = text;
            stats.exampleAfter = after;
          }
        } else if (hasMark && /\d/.test(text)) {
          stats.keptCount++;
          stats.keptExample = stats.keptExample || text;
        }
      });
      return stats;
    });
  }

  // The used columns of the file with numbers in another mark than the result: [{columnPos, stats, isOn, the mark changes}].
  function markColumns(entry) {
    var fromMark = markOf(entry);
    var toMark = resultMark();
    return fromMark === toMark ? [] : columns.filter(function (column) {
      return entry.picks.has(column.id);
    }).map(function (column) {
      var columnPos = entry.picks.get(column.id);
      var stats = markStats(entry, columnPos, fromMark, toMark);
      return { columnPos: columnPos, stats: stats, isOn: entry.switches.has(columnPos) ? entry.switches.get(columnPos)
        : (stats.hasDecimals || stats.hasMisread) && stats.numberCount >= NUMBERS_SHARE * stats.filledCount };
    }).filter(function (marked) {
      return marked.stats.changedCount > 0 && marked.stats.numberCount >= OFFERED_SHARE * marked.stats.filledCount;
    });
  }

  // {mark, example} of the decimal mark that at least half of the filled cells of a column of the file show, also beside a unit such
  // as "1,5 €"; null when there is none. 1,234 shows no mark.
  function writtenMark(entry, columnPos) {
    return cached(entry, 'written ' + columnPos, function () {
      var filledCount = 0;
      var amountCount = 0;
      var found = { '.': [], ',': [] };
      entry.trimmed.rows.forEach(function (row) {
        var match = /^\D*(\d(?:[\d.,]*\d)?)\D*$/.exec(row[columnPos].replace(/(\d)[\s'\u2019](?=\d{3})/g, '$1'));
        filledCount += row[columnPos] ? 1 : 0;
        var marks = !match ? [] : ['.', ','].filter(function (mark) { return csvTable.isNumber(match[1], mark); });
        amountCount += marks.length > 0 ? 1 : 0;
        marks.forEach(function (mark) {
          if (match[1].indexOf(mark) >= 0 && !/^[1-9]\d{0,2}[.,]\d{3}$/.test(match[1])) {
            found[mark].push(row[columnPos]);
          }
        });
      });
      var mark = found[','].length > found['.'].length ? ',' : '.';
      return found[mark].length === 0 || amountCount < OFFERED_SHARE * filledCount ? null : { mark: mark, example: found[mark][0] };
    });
  }

  // '' unless column of the result gets decimal points from some files and commas from others; the marks that the user can change
  // with a box are left out. markedOf: a Map from each file to its markColumns.
  function mixedMarksNote(column, markedOf) {
    var files = { '.': [], ',': [] };
    var examples = {};
    entries.forEach(function (entry) {
      var columnPos = entry.picks.get(column.id);
      var item = markedOf.get(entry).find(function (marked) { return marked.columnPos === columnPos; });
      var written = columnPos === undefined ? null : !item ? writtenMark(entry, columnPos)
        : item.isOn && item.stats.hasDecimals ? { mark: resultMark(), example: item.stats.exampleAfter } : null;
      if (written) {
        files[written.mark].push(entry);
        examples[written.mark] = examples[written.mark] || written.example;
      }
    });
    return files['.'].length === 0 || files[','].length === 0 ? '' : quoted(column.name) + ' gets both decimal marks: ' + [',', '.'].map(function (mark) {
      return 'a ' + MARK_NAMES[mark] + ' from ' + namesText(files[mark]) + ', for example "' + excerpt(examples[mark], 30) + '"';
    }).join(', and ') + '. To have one mark, correct the files or the mark in their options.';
  }

  // What happens to the marks of the file, '' when nothing does: "The decimal comma becomes a point in "Price". …".
  function changesText(entry, marked) {
    var fromName = MARK_NAMES[markOf(entry)];
    var changed = marked.filter(function (item) { return item.isOn; });
    if (changed.length === 0) {
      return '';
    }
    function changedNames(hasDecimals) {
      return changed.filter(function (item) { return item.stats.hasDecimals === hasDecimals; }).map(function (item) {
        return quoted(entry.table.names[item.columnPos]);
      }).join(', ');
    }
    return [
      changedNames(true) && 'The decimal ' + fromName + ' becomes a ' + MARK_NAMES[resultMark()] + ' in ' + changedNames(true) + '.',
      changedNames(false) && 'The thousands separators are taken out of ' + changedNames(false) + '.'
    ].filter(Boolean).join(' ') + changed.filter(function (item) { return item.stats.keptCount > 0; }).map(function (item) {
      var keptCount = item.stats.keptCount;
      return ' ' + count(keptCount, 'cell') + ' of ' + quoted(entry.table.names[item.columnPos]) + ' with a ' + fromName +
        (keptCount === 1 ? ' stays as it is: "' : ' stay as they are, for example "') + excerpt(item.stats.keptExample, 30) + '".';
    }).join('');
  }

  // ---------------------------------------------------------------- dates

  // {orders, the ways to read the dates of the column, example of a cell that they read as different days, '' for none}; null for
  // a column without dates. Cells without a digit, such as "open", do not count; numbers such as 2025 and 20250131 are no dates here.
  function datesOf(entry, columnPos) {
    return cached(entry, 'dates ' + columnPos, function () {
      var cells = entry.trimmed.rows.map(function (row) { return /\d/.test(row[columnPos]) ? row[columnPos] : ''; });
      var first = cells.find(function (cell) { return cell; });
      var readings = !first || /^\d+$/.test(first) ? [] : csvTable.dateReadingsOf(cells);
      if (readings.length === 0) {
        return null;
      }
      var examplePos = cells.findIndex(function (unused, rowPos) {
        return readings.some(function (reading) { return reading.keyAt(rowPos, 'day') !== readings[0].keyAt(rowPos, 'day'); });
      });
      return { orders: Array.from(new Set(readings.map(function (reading) { return reading.order; }))), example: examplePos < 0 ? '' : cells[examplePos] };
    });
  }

  function orderText(order) {
    return order.replace('monthName', 'month name').split('-').join('/');
  }

  // '' unless the files write the dates of column in different ways, or one file leaves open whether it does.
  function datesNote(column) {
    var dated = entries.filter(function (entry) { return entry.picks.has(column.id); }).map(function (entry) {
      return { entry: entry, dates: datesOf(entry, entry.picks.get(column.id)) };
    }).filter(function (item) { return item.dates; });
    if (dated.length < 2) {
      return '';
    }
    var common = dated[0].dates.orders.filter(function (order) {
      return dated.every(function (item) { return item.dates.orders.indexOf(order) >= 0; });
    });
    var start = quoted(column.name) + ': ';
    if (common.length === 0) {
      var byOrder = new Map();
      dated.forEach(function (item) {
        var text = item.dates.orders.map(orderText).join(' or ');
        byOrder.set(text, (byOrder.get(text) || []).concat(item.entry));
      });
      return start + Array.from(byOrder, function (pair) { return pair[0] + ' in ' + namesText(pair[1]); }).join(', ') + '. The dates are not changed.';
    }
    var certain = dated.filter(function (item) { return item.dates.orders.length === 1; });
    var unclear = dated.filter(function (item) { return item.dates.orders.length > 1 && item.dates.example; });
    return certain.length === 0 || unclear.length === 0 ? '' : start + orderText(common[0]) + ' in ' +
      namesText(certain.map(function (item) { return item.entry; })) + '. The page cannot tell whether ' +
      namesText(unclear.map(function (item) { return item.entry; })) + ' has the same order, for example ' + unclear[0].dates.example +
      '. The dates are not changed.';
  }

  // ---------------------------------------------------------------- drawing the form

  // Draws element again only when content, what it shows, changed; the focus stays on the control with the same id.
  function drawPart(element, content, draw) {
    var drawn = JSON.stringify(content);
    if (drawnParts.get(element) === drawn) {
      return;
    }
    var focusedId = element.contains(document.activeElement) ? document.activeElement.id : '';
    drawnParts.set(element, drawn);
    draw();
    if (focusedId && byId(focusedId)) {
      byId(focusedId).focus({ preventScroll: true });
    }
  }

  function drawEntry(entry) {
    var item = webui.cloneTemplate('tpl-stack-tables-file');
    var prefix = 'stack-tables-file-' + entry.id;
    var sheets = entry.file.sheets || [];
    item.querySelectorAll('[data-id]').forEach(function (element) { element.id = prefix + '-' + element.dataset.id; });
    item.querySelectorAll('[data-for]').forEach(function (label) { label.htmlFor = prefix + '-' + label.dataset.for; });
    field(item, 'decimal').setAttribute('aria-describedby', prefix + '-decimal-note');
    item.dataset.entry = entry.id;
    field(item, 'name').textContent = entry.name;
    field(item, 'size').textContent = count(entry.table.rows.length, 'row') + ', ' + count(entry.table.names.length, 'column') +
      (sheets.length < 2 ? '' : ' · sheet "' + excerpt(sheets[entry.file.sheetPos], 40) + '" of ' + sheets.length);
    field(item, 'note').textContent = csvTable.fileNote(entry.table);
    field(item, 'header').checked = entry.hasHeader;
    [['up', 'Move up '], ['down', 'Move down '], ['remove', 'Remove ']].forEach(function (pair) {
      field(item, pair[0]).setAttribute('aria-label', pair[1] + entry.name);
    });
    field(item, 'up').hidden = field(item, 'down').hidden = entries.length === 1;
    field(item, 'up').disabled = entry === entries[0];
    field(item, 'down').disabled = entry === entries[entries.length - 1];
    field(item, 'options').open = entry.isOpen;
    field(item, 'options-of').textContent = ' of ' + entry.name;
    field(item, 'options').addEventListener('toggle', function (event) { entry.isOpen = event.target.open; });
    return item;
  }

  function renderFiles() {
    byId('stack-tables-drop').setAttribute('data-state', entries.length > 0 ? 'chosen' : 'empty');
    fileList.hidden = entries.length === 0;
    drawPart(fileList, entries.map(function (entry) {
      return [entry.id, entry.name, entry.file.sheetPos, entry.hasHeader, markOf(entry), entry.table.rows.length];
    }), function () {
      fileList.replaceChildren.apply(fileList, entries.map(drawEntry));
      entries.forEach(function (entry) {
        var prefix = 'stack-tables-file-' + entry.id;
        webui.textList.drawSheets(prefix, entry.file);
        csvTable.renderDecimal(prefix + '-decimal', entry.trimmed, Array.from(entry.table.names.keys()), entry.decimal, markOf(entry));
      });
    });
  }

  function pickId(entry, column) {
    return 'stack-tables-pick-' + entry.id + '-' + column.id;
  }

  function drawGrid() {
    var headRow = document.createElement('tr');
    ['Result'].concat(entries.map(function (entry) { return entry.name; })).forEach(function (name) {
      csvTable.addCell(headRow, 'th', name).scope = 'col';
    });
    gridHead.replaceChildren(headRow);
    gridBody.replaceChildren.apply(gridBody, columns.map(function (column) {
      var row = document.createElement('tr');
      var nameCell = webui.cloneTemplate('tpl-stack-tables-column');
      var nameInput = field(nameCell, 'name');
      var removeButton = field(nameCell, 'leave-out');
      row.dataset.column = column.id;
      nameInput.id = 'stack-tables-column-' + column.id;
      nameInput.value = column.name;
      removeButton.id = nameInput.id + '-leave-out';
      row.append(nameCell);
      entries.forEach(function (entry) {
        var cell = document.createElement('td');
        var select = newElement('select', 'form-select form-select-sm', '');
        select.id = pickId(entry, column);
        select.autocomplete = 'off';
        select.dataset.entry = entry.id;
        select.setAttribute('aria-describedby', select.id + '-examples');
        select.append(new Option('(missing)', -1));
        entry.table.names.forEach(function (name, columnPos) { select.append(new Option(excerpt(name, 60), columnPos)); });
        var examples = newElement('div', 'stack-tables-examples', '');
        examples.id = select.id + '-examples';
        cell.append(select, examples);
        row.append(cell);
      });
      return row;
    }));
  }

  // The selects are set in place, because a grid of 20 files and 50 columns takes long to draw.
  function renderGrid() {
    drawPart(byId('stack-tables-grid'), [columns.map(function (column) { return column.id; }), entries.map(function (entry) {
      return [entry.id, entry.name, entry.table.names];
    })], drawGrid);
    columns.forEach(function (column) {
      byId('stack-tables-column-' + column.id).setAttribute('aria-label', 'Name of the column ' + column.name);
      byId('stack-tables-column-' + column.id + '-leave-out').setAttribute('aria-label', 'Leave out ' + column.name);
      entries.forEach(function (entry) {
        var select = byId(pickId(entry, column));
        select.setAttribute('aria-label', column.name + ' from ' + entry.name);
        var isMissing = !entry.picks.has(column.id);
        select.value = isMissing ? -1 : entry.picks.get(column.id);
        select.classList.toggle('is-missing', isMissing);
        webui.setTextIfChanged(byId(select.id + '-examples'), isMissing ? '' : examplesOf(entry, entry.picks.get(column.id)));
      });
    });
  }

  // Says which columns are missing in which files, or that all match; the grid opens when that changes to a difference.
  function renderMatch(unused) {
    var missing = columns.map(function (column) {
      return { column: column, without: entries.filter(function (entry) { return !entry.picks.has(column.id); }) };
    }).filter(function (item) { return item.without.length > 0; });
    var undecided = unused.filter(function (item) { return !item.isLeftOut; });
    var isMatching = missing.length === 0 && undecided.length === 0;
    var texts = missing.slice(0, EXAMPLES).map(function (item) { return quoted(item.column.name) + ' is missing in ' + namesText(item.without) + '.'; });
    if (missing.length > EXAMPLES) {
      texts.push((missing.length - EXAMPLES).toLocaleString('en-US') + ' more ' + (missing.length === EXAMPLES + 1 ? 'column is' : 'columns are') +
        ' missing in a file.');
    }
    byId('stack-tables-match').dataset.state = isMatching ? 'matching' : 'different';
    webui.setTextIfChanged(byId('stack-tables-match-text'), isMatching ? (columns.length === 1 ? 'The column matches.' : 'All ' + columns.length + ' columns match.')
      : texts.join(' ') || 'Not every column has a place yet.');
    if (isMatching !== wasMatching) {
      columnsBox.open = !isMatching;
    }
    wasMatching = isMatching;
  }

  function unusedElement(item, itemPos) {
    var element = webui.cloneTemplate('tpl-stack-tables-unused');
    element.dataset.key = item.key;
    field(element, 'name').textContent = quoted(item.name) + ' of ' + placesText(item.places);
    field(element, 'examples').textContent = item.isLeftOut ? 'Left out' : examplesOf(item.places[0].entry, item.places[0].columnPos);
    [['add', 'Add as new column'], ['leave-out', 'Leave out']].forEach(function (pair) {
      var button = field(element, pair[0]);
      button.id = 'stack-tables-unused-' + itemPos + '-' + pair[0];
      button.setAttribute('aria-label', pair[1] + ': ' + item.name);
    });
    field(element, 'leave-out').hidden = item.isLeftOut;
    return element;
  }

  function renderUnused(unused) {
    var undecidedCount = unused.filter(function (item) { return !item.isLeftOut; }).length;
    byId('stack-tables-unused-box').hidden = unused.length === 0;
    byId('stack-tables-unused-hint').hidden = undecidedCount === 0;
    byId('stack-tables-unused-all').hidden = undecidedCount < 2;
    drawPart(unusedList, unused.map(function (item) { return [item.key, item.name, item.isLeftOut, placesText(item.places),
      examplesOf(item.places[0].entry, item.places[0].columnPos)]; }), function () {
      unusedList.replaceChildren.apply(unusedList, unused.map(unusedElement));
    });
  }

  function renderMarks() {
    var markedOf = new Map(entries.map(function (entry) { return [entry, markColumns(entry)]; }));
    var shown = entries.map(function (entry) { return { entry: entry, marked: markedOf.get(entry) }; })
      .filter(function (item) { return item.marked.length > 0; });
    var mixedNotes = columns.map(function (column) { return mixedMarksNote(column, markedOf); }).filter(Boolean);
    byId('stack-tables-marks-box').hidden = shown.length === 0 && mixedNotes.length === 0;
    drawNotes(byId('stack-tables-mixed'), mixedNotes);
    drawPart(marksList, shown.map(function (item) {
      return [item.entry.id, item.entry.name, changesText(item.entry, item.marked), item.marked.map(function (marked) {
        return [marked.columnPos, marked.isOn, item.entry.table.names[marked.columnPos], marked.stats.example];
      })];
    }), function () {
      marksList.replaceChildren.apply(marksList, shown.map(marksElement));
    });
  }

  function marksElement(item) {
    var element = newElement('div', 'stack-tables-marks', '');
    element.setAttribute('role', 'group');
    element.setAttribute('aria-label', 'Decimal marks of ' + item.entry.name);
    element.append(newElement('p', 'mb-1', item.entry.name + ': ' + (changesText(item.entry, item.marked) || 'No decimal mark is changed.')));
    item.marked.forEach(function (marked) {
      var choice = newElement('div', 'form-check', '');
      var box = newElement('input', 'form-check-input', '');
      var label = newElement('label', 'form-check-label', 'Change ' + quoted(item.entry.table.names[marked.columnPos]) + ', for example ' +
        excerpt(marked.stats.example, 30) + ' to ' + excerpt(marked.stats.exampleAfter, 30));
      box.type = 'checkbox';
      box.id = label.htmlFor = 'stack-tables-marks-' + item.entry.id + '-' + marked.columnPos;
      box.autocomplete = 'off';
      box.checked = marked.isOn;
      box.dataset.entry = item.entry.id;
      box.dataset.column = marked.columnPos;
      choice.append(box, label);
      element.append(choice);
    });
    return element;
  }

  function drawNotes(element, notes) {
    drawPart(element, notes, function () {
      element.replaceChildren.apply(element, notes.map(function (note) { return newElement('p', 'mb-1', note); }));
    });
  }

  function renderDates() {
    var notes = columns.map(datesNote).filter(Boolean);
    byId('stack-tables-dates-box').hidden = notes.length === 0;
    drawNotes(byId('stack-tables-dates'), notes);
  }

  function renderAll() {
    var hasSeveral = entries.length > 1;
    renderFiles();
    suggestFileColumnName();
    byId('stack-tables-together').hidden = !hasSeveral;
    byId('stack-tables-file-column-name-box').hidden = !fileColumnBox.checked;
    if (hasSeveral) {
      var unused = unusedColumns();
      renderGrid();
      renderMatch(unused);
      renderUnused(unused);
      renderMarks();
      renderDates();
    }
    job.renderForm();
  }

  // ---------------------------------------------------------------- the job

  // {charCount, longRow, the first row with a cell above maxChars, -1 for none} of a column of the file.
  function columnSize(entry, columnPos, maxChars) {
    return cached(entry, 'size ' + columnPos, function () {
      var size = { charCount: 0, longRow: -1 };
      entry.table.rows.forEach(function (row, rowPos) {
        var chars = webui.textList.charCount(row[columnPos]);
        size.charCount += chars;
        size.longRow = size.longRow < 0 && chars > maxChars ? rowPos : size.longRow;
      });
      return size;
    });
  }

  function columnsProblem(max) {
    var names = columns.map(function (column) { return column.name; }).concat(fileColumn() === null ? [] : fileColumn());
    var keys = names.map(keyOf);
    var undecided = unusedColumns().find(function (item) { return !item.isLeftOut; });
    var emptyColumn = columns.find(function (column) { return !entries.some(function (entry) { return entry.picks.has(column.id); }); });
    var twicePos = keys.findIndex(function (key, keyPos) { return keys.indexOf(key) < keyPos; });
    return columns.length === 0 ? 'Every column is left out. Add at least one.'
      : undecided ? 'Choose what to do with ' + quoted(undecided.name) + ' of ' + placesText(undecided.places) + '.'
        : emptyColumn ? 'No file has a column for ' + quoted(emptyColumn.name) + '. Choose one, or leave it out.'
          : keys.indexOf('') >= 0 ? 'A column of the result has no name. Give it one.'
            : twicePos >= 0 ? 'Two columns of the result have the name ' + quoted(names[twicePos]) + '. Give one of them another name.'
              : names.length > max.max_source_columns ? 'The result has ' + names.length + ' columns' + (fileColumn() === null ? '' : ' with the file names') +
                '; up to ' + max.max_source_columns + ' are possible. Leave some out.' : '';
  }

  function sizeProblem(max) {
    var rowCount = entries.reduce(function (sum, entry) { return sum + entry.table.rows.length; }, 0);
    var cellCount = rowCount * (columns.length + (fileColumn() === null ? 0 : 1));
    var charCount = 0;
    if (rowCount === 0) {
      return 'The files have no rows below the column names. Choose other files.';
    }
    if (rowCount > max.max_source_rows) {
      return 'The files have ' + count(rowCount, 'row') + ' together; up to ' + max.max_source_rows.toLocaleString('en-US') +
        ' can be put together. Remove a file.';
    }
    if (cellCount > max.max_source_cells) {
      return 'The result has ' + count(cellCount, 'cell') + '; up to ' + max.max_source_cells.toLocaleString('en-US') +
        ' are possible. Leave out columns or remove a file.';
    }
    for (var entry of entries) {
      charCount += fileColumn() === null ? 0 : entry.table.rows.length * webui.textList.charCount(entry.name);
      for (var columnPos of entry.picks.values()) {
        var size = columnSize(entry, columnPos, max.max_text_chars);
        if (size.longRow >= 0) {
          return entry.name + ': the cell of ' + quoted(entry.table.names[columnPos]) + ' in row ' + (size.longRow + 1).toLocaleString('en-US') +
            ' is longer than ' + max.max_text_chars.toLocaleString('en-US') + ' characters. Shorten it, or leave out the column.';
        }
        charCount += size.charCount;
      }
    }
    return charCount <= max.max_source_chars ? '' : 'The result has ' + count(charCount, 'character') + '; up to ' +
      max.max_source_chars.toLocaleString('en-US') + ' are possible. Leave out columns or remove a file.';
  }

  // The first reason why the job cannot start, or ''. max: null until the limits are read.
  function formProblem(max) {
    return waitingFiles.length > 0 || entries.some(function (entry) { return entry.isReading; }) ? webui.textList.READING_TEXT
      : entries.length === 0 ? 'Choose two or more CSV or Excel files.'
        : entries.length === 1 ? 'Choose at least one more file.'
          : max ? columnsProblem(max) || sizeProblem(max) : '';
  }

  // The file as the request has it, with the used cells only.
  function tableBody(entry) {
    var switchedOn = new Set(markColumns(entry).filter(function (marked) { return marked.isOn; }).map(function (marked) { return marked.columnPos; }));
    var usedPositions = columns.filter(function (column) { return entry.picks.has(column.id); })
      .map(function (column) { return entry.picks.get(column.id); });
    return {
      name: entry.name,
      decimal: markOf(entry),
      columns: columns.map(function (column) {
        var columnPos = entry.picks.get(column.id);
        return columnPos === undefined ? { from: null } : { from: usedPositions.indexOf(columnPos), numbers: switchedOn.has(columnPos) };
      }),
      rows: entry.table.rows.map(function (row) { return usedPositions.map(function (columnPos) { return row[columnPos]; }); })
    };
  }

  function stackRequest() {
    sentChanges = entries.map(function (entry) { return changesText(entry, markColumns(entry)); });
    return webui.tableJob.sizedRequest(PATH, {
      columns: columns.map(function (column) { return column.name; }),
      file_column: fileColumn(),
      decimal: resultMark(),
      tables: entries.map(tableBody)
    }, job.limits().max_body_bytes, function (maxText) {
      return 'The files are together larger than ' + maxText + '. Leave out columns or remove a file.';
    });
  }

  // ---------------------------------------------------------------- the result

  function foundText(info) {
    return count(info.row_count, 'row') + ' and ' + count(info.column_count, 'column') + ' from ' + count(info.table_count, 'file') + '.';
  }

  // "feb.csv: 400 rows. No "Price". 12 numbers got another decimal mark."; changes: of changesText, when this page sent the job.
  function tableText(table, changes) {
    return [
      table.name + ': ' + count(table.row_count, 'row') + '.',
      table.missing.length === 0 ? '' : 'No ' + table.missing.map(quoted).join(', ') + '.',
      table.converted_count === 0 ? '' : count(table.converted_count, 'number') + ' got the decimal mark of the result.',
      changes
    ].filter(Boolean).join(' ');
  }

  // Appends the next rows; returns the first new one.
  function addRows() {
    var firstPos = rowBody.children.length;
    rowBody.append.apply(rowBody, shownTable.rows.slice(firstPos, firstPos + ROWS_PER_STEP).map(function (cells) {
      var row = document.createElement('tr');
      cells.forEach(function (cell, columnPos) { csvTable.addCell(row, 'td', excerpt(cell, MAX_SHOWN_CHARS), shownTable.areNumbers[columnPos]); });
      return row;
    }));
    var rowCount = rowBody.children.length;
    moreButton.hidden = rowCount === shownTable.rows.length;
    byId('stack-tables-more-note').textContent = moreButton.hidden ? '' : rowCount.toLocaleString('en-US') + ' of ' +
      count(shownTable.rows.length, 'row') + ' are shown.';
    return rowBody.children[firstPos];
  }

  function drawTable(table, canCorrect, isReread, output) {
    var sample = table.rows.slice(0, SAMPLE_ROWS);
    var ownJob = webui.jobs.jobs.find(function (listed) { return listed.result && listed.result.output && listed.result.output.id === output.id; });
    var changes = (ownJob && changesByJob.get(ownJob.id)) || [];
    var head = document.createElement('tr');
    shownTable = { rows: table.rows, areNumbers: table.columns.map(function (unused, columnPos) {
      var filled = sample.map(function (row) { return row[columnPos].trim(); }).filter(Boolean);
      return filled.length > 0 && filled.every(function (cell) { return csvTable.isNumber(cell, table.decimal); });
    }) };
    table.columns.forEach(function (name, columnPos) {
      csvTable.addCell(head, 'th', excerpt(name, MAX_SHOWN_CHARS), shownTable.areNumbers[columnPos]).scope = 'col';
    });
    byId('stack-tables-head').replaceChildren(head);
    rowBody.replaceChildren();
    addRows();
    byId('stack-tables-box').scrollTo(0, 0);
    byId('stack-tables-found').textContent = foundText(output.info);
    byId('stack-tables-tables').replaceChildren.apply(byId('stack-tables-tables'), table.tables.map(function (source, sourcePos) {
      return newElement('li', '', tableText(source, changes[sourcePos]));
    }));
    return excerpt(output.info.preview, 100);
  }

  function savedRows(table) {
    return [table.columns.map(webui.csvFile.textCell)].concat(table.rows.map(function (row) {
      return row.map(function (cell) { return csvTable.fileCell(cell, table.decimal); });
    }));
  }

  // ---------------------------------------------------------------- start

  function entryOf(element) {
    var id = Number(element.closest('[data-entry]').dataset.entry);
    return entries.find(function (entry) { return entry.id === id; });
  }

  function columnOf(element) {
    var id = Number(element.closest('[data-column]').dataset.column);
    return columns.find(function (column) { return column.id === id; });
  }

  // What the user typed as a name the server takes; '' stays.
  function takeName(input) {
    input.value = input.value.trim() && csvTable.repairedNames([input.value])[0];
  }

  // A button that goes away with its line gives the focus to id, else to the next line.
  function focusAfter(id) {
    var next = byId(id) || unusedList.querySelector('button:not([hidden])') || columnsBox.querySelector('summary');
    next.focus({ preventScroll: true });
  }

  ['stack-tables-choose', 'stack-tables-choose-other'].forEach(function (id) {
    byId(id).addEventListener('click', function () { fileInput.click(); });
  });
  csvTable.wireFileInput(fileInput, takeFiles);
  webui.fileChoice.wireFileDrop(screen, byId('stack-tables-drop'), function () { return true; }, function (event) {
    takeFiles(Array.from(event.dataTransfer.files));
  });
  fileList.addEventListener('change', function (event) {
    var entry = entryOf(event.target);
    var name = event.target.dataset.field;
    if (name === 'sheet') {
      readSheet(entry, Number(event.target.value));
      return;
    }
    if (name === 'header') {
      entry.hasHeader = event.target.checked;
      readTable(entry);
    } else {
      entry.userMark = event.target.value;
      entry.switches.clear();
    }
    renderAll();
  });
  fileList.addEventListener('click', function (event) {
    var button = event.target.closest('button');
    if (button && button.dataset.field === 'remove') {
      removeEntry(entryOf(button));
    } else if (button) {
      moveEntry(entryOf(button), button.dataset.field === 'up' ? -1 : 1);
    }
  });
  gridBody.addEventListener('change', function (event) {
    var column = columnOf(event.target);
    if (event.target.dataset.field === 'name') {
      takeName(event.target);
      column.name = event.target.value;
    } else {
      pickColumn(entryOf(event.target), column, Number(event.target.value));
    }
    renderAll();
  });
  gridBody.addEventListener('click', function (event) {
    if (event.target.closest('[data-field="leave-out"]')) {
      leaveOutColumn(columnOf(event.target));
      renderAll();
      focusAfter('');
    }
  });
  unusedList.addEventListener('click', function (event) {
    var button = event.target.closest('button');
    var item = button && unusedColumns().find(function (unused) { return unused.key === button.closest('[data-key]').dataset.key; });
    if (!item) {
      return;
    }
    var column = null;
    if (button.dataset.field === 'add') {
      column = useAsNewColumn(item);
    } else {
      leftOutKeys.add(item.key);
    }
    renderAll();
    focusAfter(column ? 'stack-tables-column-' + column.id : '');
  });
  [['add-all', useAsNewColumn], ['leave-all', function (item) { leftOutKeys.add(item.key); }]].forEach(function (pair) {
    byId('stack-tables-' + pair[0]).addEventListener('click', function () {
      unusedColumns().filter(function (item) { return !item.isLeftOut; }).forEach(pair[1]);
      renderAll();
      focusAfter('');
    });
  });
  marksList.addEventListener('change', function (event) {
    entryOf(event.target).switches.set(Number(event.target.dataset.column), event.target.checked);
    renderAll();
  });
  fileColumnBox.addEventListener('change', renderAll);
  fileColumnName.addEventListener('change', function () {
    takeName(fileColumnName);
    fileColumnName.dataset.isByUser = fileColumnName.value;
    renderAll();
  });
  moreButton.addEventListener('click', function () {
    var row = addRows();
    row.tabIndex = -1;
    row.focus();
  });

  webui.fileChoice.wireTablePaste(screen, takeFiles);
  job.acceptTables(takeFiles);
  job.start();
})();
