/*
 * find-duplicates.js -- the Find Duplicates screen (no model from Models): a list of texts (webui.textList), a job that groups
 * the rows whose texts are the same or nearly the same (POST /api/find-duplicates), and a CSV file without the rows the user
 * ticks. webui.tableJob follows the job and shows the saved tables. All texts are inserted as text. See docs/CLIENT.md.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvField = webui.csvTable.csvField;
  var excerpt = webui.taskScreen.excerpt;
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/find-duplicates';
  var GROUPS_PER_STEP = 100;
  // A group can have every row of the table, so its rows come in steps too.
  var FIRST_ROWS_PER_GROUP = 20;
  var ROWS_PER_STEP = 200;
  // A text that is only nearly the same never reads 100%.
  var MAX_NEAR_PERCENT = 99;
  var MAX_OTHER_CELL_CHARS = 60;
  var MAX_OTHER_CELLS_CHARS = 300;
  var MATCH_NAMES = { same: 'the same text', near: 'nearly the same text', loose: 'also names with a typing error' };

  var groupList = byId('find-duplicates-rows');
  var moreButton = byId('find-duplicates-more');
  var ticksByOutput = new Map();   // output id -> Set of the ticked rows, from 0; a reload loses them
  var shown = null;                // {table, ticks, groupCount} of the drawn table, groupCount being the groups on the page

  var textList = webui.textList.create('find-duplicates', {
    screen: byId('screen-find-duplicates'),
    onChange: function () { job.renderForm(); },
    doneWord: 'compared',
    smallerHint: 'Use a smaller list.',
    blankRowWords: ['is in no group', 'are in no group']
  });
  var job = webui.tableJob.create('find-duplicates', {
    jobKind: 'find_duplicates',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The texts were not compared.',
      partlyDone: 'The texts were not compared.',
      heading: 'Duplicates',
      headingBefore: 'Duplicates from before'
    },
    problem: function (limits) {
      return !limits ? '' : textList.problem(limits) || (textList.texts().length < limits.min_texts
        ? 'Comparing needs at least ' + limits.min_texts + ' texts.' : '');
    },
    request: duplicatesRequest,
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return foundText(shownJob.result.output.info); },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      automaticName: function (info, output) {
        var name = outputSource(output).name;
        return name ? [info.preview, name].filter(Boolean).join(' · ') : count(info.row_count, 'text');
      },
      draw: drawTable,
      csvLines: csvLines,
      csvName: function (output, isFromResults) {
        var name = outputSource(output).name;
        return (name ? webui.taskScreen.baseName(name) : 'texts') + (leftOutRows(output, isFromResults).size ? '-cleaned' : '');
      },
      deleteText: function () { return 'The table and its texts are deleted from the server.'; }
    }
  });

  function duplicatesRequest() {
    var source = textList.source();
    return webui.tableJob.sizedRequest(PATH, {
      name: webui.fileChoice.displayName(textList.fileName()),
      columns: source ? source.columns : [textList.columnName() || 'Text'],
      rows: source ? source.rows : textList.texts().map(function (text) { return [text]; }),
      column: source ? textList.column() : 0,
      match: document.querySelector('input[name="find-duplicates-match"]:checked').value
    }, job.limits().max_body_bytes, function (maxText) {
      return source ? 'The table is larger than ' + maxText + '. Turn off Keep the other columns, then try again.'
        : 'The list is larger than ' + maxText + '. Use a smaller list.';
    });
  }

  // ---------------------------------------------------------------- the groups

  function foundText(info) {
    return info.group_count === 0 ? 'No duplicates were found in ' + count(info.row_count, 'row') + '.'
      : count(info.group_count, 'group') + ' of duplicates ' + (info.group_count === 1 ? 'was' : 'were') + ' found in ' +
        count(info.row_count, 'row') + '.';
  }

  function kindText(member) {
    return member.kind === 'first' ? 'First' : member.kind === 'same' ? 'Same'
      : Math.min(MAX_NEAR_PERCENT, Math.round(member.similarity * 100)) + '% alike';
  }

  // The filled cells of the other columns, which tell whether two rows with one text are really the same.
  function otherCellsText(rowPos) {
    var table = shown.table;
    return excerpt(table.rows[rowPos].map(function (cell, columnPos) {
      return columnPos === table.column || !cell.trim() ? ''
        : (excerpt(table.columns[columnPos], MAX_OTHER_CELL_CHARS) || 'Column ' + (columnPos + 1)) + ': ' +
          excerpt(cell, MAX_OTHER_CELL_CHARS);
    }).filter(Boolean).join(' · '), MAX_OTHER_CELLS_CHARS);
  }

  function newElement(name, className, text) {
    var element = document.createElement(name);
    element.className = className;
    element.textContent = text;
    return element;
  }

  function memberElement(member) {
    var id = 'find-duplicates-row-' + member.row;
    var item = newElement('li', 'find-duplicates-row', '');
    var choice = newElement('div', 'form-check mb-0', '');
    var box = newElement('input', 'form-check-input', '');
    var label = newElement('label', 'form-check-label', 'Remove');
    var words = newElement('div', 'find-duplicates-words', '');
    var text = newElement('p', 'find-duplicates-text', shown.table.rows[member.row][shown.table.column]);
    var detail = newElement('p', 'result-detail mb-0', 'Row ' + (member.row + 1).toLocaleString('en-US') + ' · ');
    var others = otherCellsText(member.row);
    box.type = 'checkbox';
    box.id = id;
    box.autocomplete = 'off';
    box.dataset.row = member.row;
    box.checked = shown.ticks.has(member.row);
    box.setAttribute('aria-describedby', id + '-words');
    label.htmlFor = id;
    label.append(newElement('span', 'visually-hidden', ' row ' + (member.row + 1).toLocaleString('en-US')));
    words.id = id + '-words';
    detail.append(newElement('strong', '', kindText(member)));
    words.append(text, detail);
    if (others) {
      words.append(newElement('p', 'result-detail mb-0', others));
    }
    choice.append(box, label);
    item.append(choice, words);
    return item;
  }

  function isWholeGroupTicked(group) {
    return group.rows.every(function (member) { return shown.ticks.has(member.row); });
  }

  // Adds the next rowCount rows of the group to its element; returns the tick box of the first one.
  function addMembers(element, group, rowCount) {
    var list = element.querySelector('ul');
    var firstPos = list.children.length;
    var rows = group.rows.slice(firstPos, firstPos + rowCount).map(memberElement);
    var leftCount = group.rows.length - firstPos - rows.length;
    var button = element.querySelector('button');
    list.append.apply(list, rows);
    button.hidden = leftCount === 0;
    button.textContent = 'Show ' + count(Math.min(leftCount, ROWS_PER_STEP), 'more row');
    return rows[0].querySelector('input');
  }

  function groupElement(group, groupPos) {
    var element = newElement('section', 'find-duplicates-group', '');
    var heading = newElement('h3', 'find-duplicates-group-heading', 'Group ' + (groupPos + 1).toLocaleString('en-US') + ' · ' +
      count(group.rows.length, 'row'));
    var button = newElement('button', 'text-button', '');
    heading.id = 'find-duplicates-group-' + groupPos;
    heading.tabIndex = -1;
    element.dataset.group = groupPos;
    element.setAttribute('aria-labelledby', heading.id);
    button.type = 'button';
    button.addEventListener('click', function () { addMembers(element, group, ROWS_PER_STEP).focus(); });
    element.append(heading, newElement('ul', 'find-duplicates-members', ''), button,
      newElement('p', 'find-duplicates-warning', 'Every row of this group is ticked, so none of them stays in the file.'));
    addMembers(element, group, FIRST_ROWS_PER_GROUP);
    return element;
  }

  // Draws the groups up to groupCount that are not on the page yet; returns the heading of the first new one.
  function addGroups(groupCount) {
    var firstPos = groupList.children.length;
    var groups = shown.table.groups;
    shown.groupCount = Math.min(groupCount, groups.length);
    groupList.append.apply(groupList, groups.slice(firstPos, shown.groupCount).map(function (group, place) {
      return groupElement(group, firstPos + place);
    }));
    moreButton.hidden = shown.groupCount === groups.length;
    byId('find-duplicates-more-note').textContent = moreButton.hidden ? '' : shown.groupCount.toLocaleString('en-US') + ' of ' +
      count(groups.length, 'group') + ' are shown.';
    return groupList.children[firstPos] && groupList.children[firstPos].querySelector('h3');
  }

  // ---------------------------------------------------------------- the ticks

  function renderTicks() {
    var groups = shown.table.groups;
    var rowCount = shown.table.rows.length;
    var wholeCount = groups.filter(isWholeGroupTicked).length;
    Array.from(groupList.children).forEach(function (element) {
      element.querySelector('.find-duplicates-warning').hidden = !isWholeGroupTicked(groups[element.dataset.group]);
    });
    webui.setTextIfChanged(byId('find-duplicates-left-out'), shown.ticks.size.toLocaleString('en-US') + ' of ' +
      count(rowCount, 'row') + ' will be left out.');
    webui.setTextIfChanged(byId('find-duplicates-whole-groups'), !wholeCount ? '' : 'In ' + count(wholeCount, 'group') +
      ' every row is ticked, so none of ' + (wholeCount === 1 ? 'its' : 'their') + ' rows stays in the file.');
  }

  function renderBoxes() {
    groupList.querySelectorAll('input').forEach(function (box) {
      box.checked = shown.ticks.has(Number(box.dataset.row));
    });
    renderTicks();
  }

  function forEachRepeat(visit) {
    shown.table.groups.forEach(function (group) {
      group.rows.forEach(function (member) {
        if (member.kind === 'same') {
          visit(member.row);
        }
      });
    });
  }

  // ---------------------------------------------------------------- the table

  function drawTable(table, canCorrect, isReread, output) {
    var info = output.info;
    var hasGroups = table.groups.length > 0;
    var groupCount = isReread ? shown.groupCount : GROUPS_PER_STEP;
    var hasRepeats = false;
    if (!ticksByOutput.has(output.id)) {
      ticksByOutput.set(output.id, new Set());
    }
    shown = { table: table, ticks: ticksByOutput.get(output.id), groupCount: 0 };
    forEachRepeat(function () { hasRepeats = true; });
    byId('find-duplicates-none').hidden = hasGroups;
    byId('find-duplicates-none').textContent = hasGroups ? '' : foundText(info);
    byId('find-duplicates-found').hidden = !hasGroups;
    byId('find-duplicates-save-note').hidden = !hasGroups;
    byId('find-duplicates-save').hidden = !hasGroups;
    byId('find-duplicates-tick-repeats').hidden = !hasRepeats;
    byId('find-duplicates-source-note').textContent = table.columns.length === 1 ? 'The CSV file has only the texts.'
      : 'The CSV file has all ' + table.columns.length + ' columns of your file.';
    byId('find-duplicates-number-note').textContent = table.columns.length === 1 ? 'Row numbers count only the rows with a text.'
      : 'Row numbers do not count the line of the column names.';
    groupList.replaceChildren();
    addGroups(groupCount);
    renderTicks();
    if (!isReread) {
      byId('find-duplicates-box').scrollTo(0, 0);
    }
    return [excerpt(info.preview, 60), hasGroups ? count(info.group_count, 'group') + ' in ' + count(info.row_count, 'row')
      : count(info.row_count, 'row'), MATCH_NAMES[table.match], outputSource(output).name].filter(Boolean).join(' · ');
  }

  // The ticks do not show in Results, so a save there has every row.
  function leftOutRows(output, isFromResults) {
    return (!isFromResults && ticksByOutput.get(output.id)) || new Set();
  }

  // Every row that is not left out, in the order of the table.
  function csvLines(table, output, isFromResults) {
    var leftOut = leftOutRows(output, isFromResults);
    return [table.columns.map(webui.csvFile.quotedText).join(',')].concat(table.rows.filter(function (unused, rowPos) {
      return !leftOut.has(rowPos);
    }).map(function (row) {
      return row.map(function (cell) { return csvField(cell); }).join(',');
    }));
  }

  // ---------------------------------------------------------------- start

  groupList.addEventListener('change', function (event) {
    var rowPos = Number(event.target.dataset.row);
    if (event.target.checked) {
      shown.ticks.add(rowPos);
    } else {
      shown.ticks.delete(rowPos);
    }
    renderTicks();
  });
  byId('find-duplicates-tick-repeats').addEventListener('click', function () {
    forEachRepeat(function (rowPos) { shown.ticks.add(rowPos); });
    renderBoxes();
  });
  byId('find-duplicates-clear').addEventListener('click', function () {
    shown.ticks.clear();
    renderBoxes();
  });
  moreButton.addEventListener('click', function () {
    var heading = addGroups(shown.groupCount + GROUPS_PER_STEP);
    renderTicks();
    heading.focus();
  });

  textList.update();
  job.start();
})();
