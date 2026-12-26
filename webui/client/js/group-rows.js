/*
 * group-rows.js -- the Group Rows screen (no model from Models): a CSV or Excel file with the types of its columns
 * (typed-table.js), a number of groups, and a job that puts similar rows together (POST /api/group-rows). Each group has a
 * card in plain words and a name the user can change (<id>/names). webui.tableJob follows the job and shows the saved
 * tables. All texts of the file are inserted as text. See docs/CLIENT.md "Group Rows".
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
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/group-rows';
  var ROWS_PER_STEP = 100;
  var CARD_COLUMNS = 5;
  var NO_GROUP = -1;
  var NO_GROUP_NAME = 'No group';
  var EMPTY_CELL = '–';
  // The column that Save CSV adds; its name can have a number.
  var GROUP_COLUMN = 'Group';
  var GROUP_COLUMN_PATTERN = /^Group( \(\d+\))?$/;
  var CHANGED_TEXT = 'The groups were renamed somewhere else. The names were read again; save this one once more.';

  var groupsSelect = byId('group-rows-groups');
  var cardList = byId('group-rows-rows');
  var groupSelect = byId('group-rows-group');
  var rowList = byId('group-rows-list-rows');
  var moreButton = byId('group-rows-more');
  // {table, cards, of createCard, positions, a Map from the group to its rows} of the drawn table.
  var shown = null;
  var lastRename = Promise.resolve();   // names are sent one after the other, each with the revision before it

  var groupedTable = webui.typedTable.create('group-rows', {
    limits: function () { return job.limits(); },
    leftOutNote: function (name) {
      return GROUP_COLUMN_PATTERN.test(name) ? 'May be the groups of an earlier run. If it should count, choose Category' : '';
    },
    onReading: function () { job.renderForm(); },
    onChange: function () { job.renderForm(); }
  });

  var job = webui.tableJob.create('group-rows', {
    jobKind: 'group_rows',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The rows were not grouped.',
      partlyDone: 'The rows were not grouped.',
      heading: 'Groups of rows',
      headingBefore: 'Groups of rows from before'
    },
    problem: formProblem,
    onLimits: groupedTable.applyLimits,
    request: groupRequest,
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    // A large table takes seconds before the first try.
    loadingText: function (shownJob) { return shownJob.state === 'running' && !shownJob.detail ? 'Preparing the table…' : ''; },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return foundText(shownJob.result.output); },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      automaticName: function (info, output) {
        return [outputSource(output).name || excerpt(info.preview, 60), count(info.group_count, 'group')].filter(Boolean).join(' · ');
      },
      draw: drawTable,
      renderButtons: function (isLoading) {
        shown.cards.forEach(function (card) { card.renameButton.disabled = isLoading; });
      },
      savedRows: savedRows,
      csvName: function (output) {
        var name = outputSource(output).name;
        return (name ? webui.taskScreen.baseName(name) : 'table') + '-groups';
      },
      deleteText: function () { return 'The table and the names of its groups are deleted from the server.'; }
    }
  });

  // ---------------------------------------------------------------- the form

  function usedPositions() {
    return groupedTable.table().names.map(function (unused, columnPos) { return columnPos; }).filter(function (columnPos) {
      return groupedTable.typeOf(columnPos) !== 'ignore';
    });
  }

  // Why the rows cannot make groups, or ''; counts what the server counts (RowsToGroup, HasDifferentRows).
  function rowsProblem(max) {
    var used = usedPositions();
    var groupCount = Number(groupsSelect.value);
    if (used.length === 0) {
      return 'Every column is left out. Choose Number or Category for at least one.';
    }
    var rows = groupedTable.table().rows.filter(function (row) {
      return used.some(function (columnPos) { return row[columnPos]; });
    });
    if (rows.length < max.min_rows) {
      return 'At least ' + max.min_rows + ' rows with a filled cell in the columns that count are needed. This table has ' +
        rows.length + '.';
    }
    var different = new Set();
    for (var rowPos = 0; rowPos < rows.length && different.size < groupCount; rowPos++) {
      different.add(JSON.stringify(used.map(function (columnPos) { return rows[rowPos][columnPos]; })));
    }
    return different.size === groupCount ? '' : 'Only ' + count(different.size, 'row') + (different.size === 1 ? ' is' : ' are') +
      ' different in the columns that count, so they cannot make ' + groupCount + ' groups. Choose fewer groups or use more columns.';
  }

  // The first reason why the button is off, or ''. max: the limits of the server, null until they are read.
  function formProblem(max) {
    var problem = groupedTable.fileProblem();
    return problem || !max ? problem : groupedTable.tableProblem(max) || rowsProblem(max) || groupedTable.inputProblem(max);
  }

  function groupRequest() {
    return webui.tableJob.sizedRequest(PATH, Object.assign(groupedTable.body(), { groups: Number(groupsSelect.value) }),
      job.limits().max_body_bytes, function (maxText) {
        return 'The table is larger than ' + maxText + '. Remove columns or rows in the file, then choose it again.';
      });
  }

  // ---------------------------------------------------------------- the groups in words

  // rowCount of wholeCount in percent. "Under 1%" and "over 99%" do not hide a few rows.
  function shareText(rowCount, wholeCount) {
    var percent = wholeCount === 0 ? 0 : 100 * rowCount / wholeCount;
    return percent > 0 && percent < 1 ? 'under 1%' : percent > 99 && percent < 100 ? 'over 99%' : Math.round(percent) + '%';
  }

  // "340 rows in 3 groups. The groups account for 62% of the differences between the rows."
  function foundText(output) {
    var info = output.info;
    var groupedCount = info.row_count - info.no_group_count;
    var askedCount = output.settings.groups;
    return [(info.no_group_count ? groupedCount.toLocaleString('en-US') + ' of ' : '') + count(info.row_count, 'row') + ' in ' +
        count(info.group_count, 'group') + '.',
    !info.no_group_count ? '' : count(info.no_group_count, 'row') + (info.no_group_count === 1 ? ' has' : ' have') +
        ' no group, because every cell that counts is empty.',
    info.group_count >= askedCount ? '' : 'You asked for ' + askedCount + ', but too few rows are different.',
    'The groups account for ' + shareText(info.explained_share, 1) + ' of the differences between the rows.'].filter(Boolean).join(' ');
  }

  // '' for the rows without a group.
  function groupName(table, groupPos) {
    return groupPos === NO_GROUP ? '' : table.groups[groupPos].name || automaticGroupName(groupPos);
  }

  function automaticGroupName(groupPos) {
    return 'Group ' + (groupPos + 1);
  }

  // What the group has in a column, after its name: "typically 29" and "all rows: 41".
  function columnParts(group, columnPos) {
    var here = group.columns[columnPos];
    var whole = shown.table.whole[columnPos];
    if (here.filled === 0) {
      return [['no filled cell', count(whole.filled, 'filled cell') + ' in all rows']];
    }
    return here.values ? here.values.map(function (value) {
      return [excerpt(value.text, 60) + ' ' + shareText(value.rows, here.filled), 'all rows: ' + shareText(value.whole_rows, whole.filled)];
    }) : [['typically ' + here.median, 'all rows: ' + whole.median]];
  }

  function columnElement(group, columnPos) {
    var item = newElement('li', '', '');
    item.append(newElement('span', 'group-card-column', excerpt(shown.table.columns[columnPos].name, 60)), ': ');
    columnParts(group, columnPos).forEach(function (part, partPos) {
      item.append((partPos > 0 ? ', ' : '') + part[0] + ' ', newElement('span', 'group-card-whole', '(' + part[1] + ')'));
    });
    var filled = group.columns[columnPos].filled;
    if (filled > 0 && 2 * filled < group.rows) {
      item.append(newElement('span', 'group-card-whole', ' · filled in ' + filled.toLocaleString('en-US') + ' of ' + count(group.rows, 'row')));
    }
    return item;
  }

  // ---------------------------------------------------------------- the cards

  // {element, renameButton, nameBox, of webui.wireNameBox} of a group.
  function createCard(group, groupPos) {
    var element = webui.cloneTemplate('tpl-group-card');
    var idPrefix = 'group-rows-card-' + groupPos + '-';
    var showAllButton = field(element, 'show-all');
    var columnBox = field(element, 'columns');
    ['name', 'input', 'hint', 'error', 'reason'].forEach(function (name) { field(element, name).id = idPrefix + name; });
    field(element, 'label').htmlFor = idPrefix + 'input';
    field(element, 'input').setAttribute('aria-describedby', idPrefix + 'hint ' + idPrefix + 'error');
    field(element, 'input').placeholder = automaticGroupName(groupPos);
    field(element, 'save').setAttribute('aria-describedby', idPrefix + 'reason');
    field(element, 'size').textContent = count(group.rows, 'row') + ' (' + shareText(group.rows, shown.table.rows.length) + ')';

    function drawColumns(isAll) {
      var order = isAll ? group.order : group.order.slice(0, CARD_COLUMNS);
      columnBox.replaceChildren.apply(columnBox, order.map(function (columnPos) { return columnElement(group, columnPos); }));
      showAllButton.textContent = isAll ? 'Show fewer columns' : 'Show all columns';
      showAllButton.setAttribute('aria-expanded', String(isAll));
    }
    showAllButton.hidden = group.order.length <= CARD_COLUMNS;
    showAllButton.setAttribute('aria-describedby', idPrefix + 'name');
    showAllButton.addEventListener('click', function () {
      drawColumns(showAllButton.getAttribute('aria-expanded') === 'false');
    });
    drawColumns(false);

    var renameButton = field(element, 'rename');
    var nameBox = webui.wireNameBox({
      box: field(element, 'name-box'),
      form: field(element, 'form'),
      input: field(element, 'input'),
      error: field(element, 'error'),
      save: field(element, 'save'),
      cancel: field(element, 'cancel'),
      renameButton: renameButton
    }, {
      problem: function (name) { return nameProblem(groupPos, name.trim()); },
      save: function (unused, name) { return saveName(groupPos, name.trim()); },
      onLateError: function (unused, error) { webui.announce('The name was not saved. ' + error.message); }
    });
    renameButton.addEventListener('click', function () {
      nameBox.start({ id: groupPos, name: shown.table.groups[groupPos].name });
    });
    return { element: element, renameButton: renameButton, nameBox: nameBox };
  }

  // The names on the cards, in the list of groups and in the labels of the buttons.
  function drawNames() {
    shown.cards.forEach(function (card, groupPos) {
      var name = groupName(shown.table, groupPos);
      field(card.element, 'name').textContent = name;
      field(card.element, 'label').textContent = 'Name of ' + automaticGroupName(groupPos);
      card.renameButton.setAttribute('aria-label', 'Rename ' + name);
    });
    Array.from(groupSelect.options).forEach(function (option) {
      var groupPos = Number(option.value);
      option.textContent = (groupName(shown.table, groupPos) || NO_GROUP_NAME) + ' · ' + count(shown.positions.get(groupPos).length, 'row');
    });
  }

  // Why the server would refuse name for a group, or ''. An empty name stands for "Group 2".
  function nameProblem(groupPos, name) {
    var maxChars = (job.limits() || {}).max_group_name_chars || Infinity;
    if (webui.textList.charCount(name) > maxChars) {
      return 'A name can have up to ' + maxChars + ' characters. Shorten it.';
    }
    var newName = name || automaticGroupName(groupPos);
    return shown.table.groups.some(function (unused, otherPos) { return otherPos !== groupPos && groupName(shown.table, otherPos) === newName; })
      ? 'Another group has the name "' + newName + '". Type a different one.' : '';
  }

  // Promises the sentence to announce once the server has the name.
  function saveName(groupPos, name) {
    var named = shown;
    lastRename = lastRename.catch(function () {}).then(function () {
      if (shown !== named) {
        throw new Error('Another table is shown now.');
      }
      var problem = nameProblem(groupPos, name);
      if (problem) {
        throw new Error(problem);
      }
      if (shown.table.groups[groupPos].name === name) {
        return 'The name stays the same.';
      }
      return job.keptTable.sendChange({
        path: PATH + '/' + encodeURIComponent(job.keptTable.drawnOutput().id) + '/names',
        body: { names: shown.table.groups.map(function (group, otherPos) { return otherPos === groupPos ? name : group.name; }) },
        doneText: 'The group is called ' + (name || automaticGroupName(groupPos)) + ' now.',
        savedText: 'The name was saved',
        changedText: CHANGED_TEXT,
        take: function (table) {
          table.groups[groupPos].name = name;
          drawNames();
          return detailText(job.keptTable.drawnOutput());
        },
        hasChange: function (table) { return table.groups[groupPos].name === name; }
      });
    });
    return lastRename;
  }

  // ---------------------------------------------------------------- the rows of one group

  // Appends the next rows of the chosen group; returns the first new one.
  function addRows() {
    var positions = shown.positions.get(Number(groupSelect.value));
    var firstPlace = rowList.children.length;
    rowList.append.apply(rowList, positions.slice(firstPlace, firstPlace + ROWS_PER_STEP).map(function (rowPos) {
      var row = document.createElement('tr');
      csvTable.addCell(row, 'td', (rowPos + 1).toLocaleString('en-US'), true);
      shown.table.columns.forEach(function (column, columnPos) {
        csvTable.addCell(row, 'td', shown.table.rows[rowPos][columnPos] || EMPTY_CELL, column.type === 'number');
      });
      return row;
    }));
    var rowCount = rowList.children.length;
    moreButton.hidden = rowCount === positions.length;
    byId('group-rows-more-note').textContent = moreButton.hidden ? '' : rowCount.toLocaleString('en-US') + ' of ' +
      count(positions.length, 'row') + ' are shown.';
    return rowList.children[firstPlace];
  }

  function showGroup() {
    rowList.replaceChildren();
    addRows();
    byId('group-rows-box').scrollTo(0, 0);
  }

  function drawListHead(table) {
    var head = document.createElement('tr');
    csvTable.addCell(head, 'th', 'Row', true);
    table.columns.forEach(function (column) { csvTable.addCell(head, 'th', column.name, column.type === 'number'); });
    head.childNodes.forEach(function (cell) { cell.scope = 'col'; });
    byId('group-rows-list-head').replaceChildren(head);
  }

  // ---------------------------------------------------------------- the table

  function detailText(output) {
    return [excerpt(output.info.preview, 60), outputSource(output).name].filter(Boolean).join(' · ');
  }

  function drawTable(table, canCorrect, isReread, output) {
    // Only names change on the server, so a card that is being renamed stays.
    if (isReread) {
      shown.table = table;
      drawNames();
      return detailText(output);
    }
    if (shown && shown.cards.some(function (card) { return card.nameBox.renamingId() !== null; })) {
      webui.announce('The renaming ended because another result is shown.');
    }
    shown = { table: table, cards: [], positions: new Map() };
    table.groups.forEach(function (unused, groupPos) { shown.positions.set(groupPos, []); });
    if (table.row_groups.indexOf(NO_GROUP) >= 0) {
      shown.positions.set(NO_GROUP, []);
    }
    table.row_groups.forEach(function (groupPos, rowPos) { shown.positions.get(groupPos).push(rowPos); });
    shown.cards = table.groups.map(createCard);
    cardList.replaceChildren.apply(cardList, shown.cards.map(function (card) { return card.element; }));
    groupSelect.replaceChildren.apply(groupSelect, Array.from(shown.positions.keys()).map(function (groupPos) {
      return new Option('', groupPos);
    }));
    drawNames();
    drawListHead(table);
    showGroup();
    byId('group-rows-found').textContent = foundText(output);
    byId('group-rows-save-note').textContent = 'The saved file has every row and column of ' + (outputSource(output).name || 'the table') +
      ', then ' + groupColumnName(table) + ' with the name of the group. In the CSV file, a text that starts with =, +, - or @ gets an apostrophe' +
      ' in front, so that a spreadsheet does not run it as a formula.';
    return detailText(output);
  }

  function columnNames(table) {
    return table.columns.map(function (column) { return column.name; });
  }

  // "Group", with a number when the file has such a column.
  function groupColumnName(table) {
    return csvTable.uniqueName(GROUP_COLUMN, new Set(columnNames(table)));
  }

  // Every row in the order of the file; the last cell is empty for a row without a group.
  function savedRows(table) {
    return [columnNames(table).concat(groupColumnName(table)).map(webui.csvFile.textCell)]
      .concat(table.rows.map(function (row, rowPos) {
        return row.map(function (cell) { return csvTable.fileCell(cell, table.decimal); })
          .concat(webui.csvFile.textCell(groupName(table, table.row_groups[rowPos])));
      }));
  }

  // ---------------------------------------------------------------- start

  groupsSelect.addEventListener('change', function () { job.renderForm(); });
  groupSelect.addEventListener('change', showGroup);
  moreButton.addEventListener('click', function () {
    var row = addRows();
    row.tabIndex = -1;
    row.focus();
  });

  job.acceptTables(groupedTable.takeFiles);
  job.start();
})();
