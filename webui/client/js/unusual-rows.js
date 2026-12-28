/*
 * unusual-rows.js -- the Find Unusual Rows screen (no model from Models): a CSV or Excel file with the types of its columns
 * (typed-table.js) and a job that ranks its rows by how far their cells are from what a small network expects
 * (POST /api/unusual-rows). webui.tableJob follows the job and shows the saved tables. All texts of the file are inserted as
 * text. See docs/CLIENT.md "Find Unusual Rows".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var csvFile = webui.csvFile;
  var typedTable = webui.typedTable;
  var newElement = csvTable.newElement;
  var excerpt = webui.taskScreen.excerpt;
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/unusual-rows';
  // Below this number of rows the ranking often misses a wrong one.
  var FEW_ROWS = 100;
  // The columns that Save CSV adds; their names can have a number.
  var ADDED_COLUMNS = ['Unusual rank', 'Unusual score', 'Stands out'];
  var ADDED_COLUMN_PATTERN = /^(Unusual rank|Unusual score|Stands out)( \(\d+\))?$/;
  // The columns of the page before those of the file.
  var LEADING_COLUMNS = [{ name: 'Rank', isNumber: true }, { name: 'Row', isNumber: true }, { name: 'Score', isNumber: true },
    { name: 'Stands out', isNumber: false }];

  var showSelect = byId('unusual-rows-show');
  var rowList = byId('unusual-rows-rows');
  var shownTable = null;

  var checkedTable = typedTable.create('unusual-rows', {
    limits: function () { return job.limits(); },
    leftOutNote: function (name) {
      return ADDED_COLUMN_PATTERN.test(name) ? 'May be from an earlier run. If it should count, choose Number or Category' : '';
    },
    onReading: function () { job.renderForm(); },
    onChange: function () { job.renderForm(); }
  });

  var job = webui.tableJob.create('unusual-rows', {
    jobKind: 'unusual_rows',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The rows were not ranked.',
      partlyDone: 'The rows were not ranked.',
      heading: 'Unusual rows',
      headingBefore: 'Unusual rows from before'
    },
    problem: formProblem,
    onLimits: checkedTable.applyLimits,
    request: function () { return typedTable.request(PATH, checkedTable.body(), job.limits()); },
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    loadingText: function (shownJob) { return shownJob.state === 'running' && !shownJob.detail ? 'Preparing the table…' : ''; },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return comparedText(shownJob.result.output.info) + ' The most unusual ones are listed.'; },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      automaticName: function (info, output) {
        return [outputSource(output).name || excerpt(info.preview, 60), count(info.row_count, 'row')].filter(Boolean).join(' · ');
      },
      draw: drawTable,
      savedRows: savedRows,
      csvName: function (output) {
        var name = outputSource(output).name;
        return (name ? webui.taskScreen.baseName(name) : 'table') + '-unusual';
      },
      deleteText: function () { return 'The table and its ranking are deleted from the server.'; }
    }
  });

  // The first reason why the button is off, or ''. max: the limits of the server, null until they are read.
  function formProblem(max) {
    var problem = checkedTable.fileProblem();
    return problem || !max ? problem : checkedTable.tableProblem(max) || checkedTable.rowsProblem(max, 2, function () {
      return 'All rows are the same in the columns that count, so none is unusual. Use more columns.';
    }) || checkedTable.inputProblem(max);
  }

  // ---------------------------------------------------------------- the table

  // "336 of 340 rows were compared. 4 rows have no score, because every cell that counts is empty."
  function comparedText(info) {
    var emptyCount = info.row_count - info.scored_count;
    return emptyCount === 0 ? count(info.row_count, 'row') + ' were compared.'
      : info.scored_count.toLocaleString('en-US') + ' of ' + count(info.row_count, 'row') + ' were compared. ' + count(emptyCount, 'row') +
        (emptyCount === 1 ? ' has' : ' have') + ' no score, because every cell that counts is empty.';
  }

  function standingOutText(table) {
    var rowCount = table.standing_out.filter(function (cells) { return cells.length > 0; }).length;
    return rowCount === 0 ? 'No cell stands out.' : 'In ' + count(rowCount, 'row') + ' at least one cell stands out.';
  }

  function scoreText(table, score) {
    return score.toFixed(2).replace('.', table.decimal);
  }

  // Frames the text of a cell that stands out and tells the expected one below it.
  function markCell(cell, expected) {
    var framed = newElement('span', 'unusual-rows-cell', cell.textContent);
    framed.prepend(newElement('span', 'visually-hidden', 'Stands out: '));
    cell.replaceChildren(framed, newElement('span', 'unusual-rows-expected', 'expected ' + excerpt(expected, 60)));
  }

  function rowElement(table, rowPos, rank) {
    var row = document.createElement('tr');
    var standingOut = table.standing_out[rowPos];
    csvTable.addCell(row, 'td', String(rank), true);
    csvTable.addCell(row, 'td', (rowPos + 1).toLocaleString('en-US'), true);
    csvTable.addCell(row, 'td', scoreText(table, table.scores[rowPos]), true);
    csvTable.addCell(row, 'td', standingOut.map(function (cell) {
      return excerpt(table.columns[cell.column].name, 40);
    }).join(', ') || 'No single cell');
    typedTable.addCells(row, table, rowPos);
    standingOut.forEach(function (cell) { markCell(row.children[LEADING_COLUMNS.length + cell.column], cell.expected); });
    return row;
  }

  function drawRows() {
    rowList.replaceChildren.apply(rowList, shownTable.order.slice(0, Number(showSelect.value)).map(function (rowPos, orderPos) {
      return rowElement(shownTable, rowPos, orderPos + 1);
    }));
    byId('unusual-rows-box').scrollTo(0, 0);
  }

  function drawTable(table, canCorrect, isReread, output) {
    // Nothing in the table changes on the server.
    if (!isReread) {
      shownTable = table;
      typedTable.drawHead(byId('unusual-rows-list-head'), LEADING_COLUMNS, table);
      drawRows();
      byId('unusual-rows-found').textContent = comparedText(output.info) + ' ' + standingOutText(table);
      byId('unusual-rows-few').hidden = output.info.scored_count >= FEW_ROWS;
      byId('unusual-rows-show-box').hidden = table.order.length <= Number(showSelect.options[0].value);
      var added = typedTable.addedNames(table, ADDED_COLUMNS);
      byId('unusual-rows-save-note').textContent = typedTable.saveNote(output, added[0] + ' (1 is the most unusual row), ' + added[1] +
        ' and ' + added[2] + ' with the cells that stand out');
    }
    return typedTable.detailText(output);
  }

  // The added cells are empty for a row without a score.
  function savedRows(table) {
    var ranks = [];
    table.order.forEach(function (rowPos, orderPos) { ranks[rowPos] = orderPos + 1; });
    return typedTable.savedRows(table, ADDED_COLUMNS, function (rowPos) {
      var score = table.scores[rowPos];
      return score === null ? ADDED_COLUMNS.map(function () { return csvFile.textCell(''); }) : [
        csvFile.numberCell(String(ranks[rowPos]), ranks[rowPos]),
        csvFile.numberCell(String(score).replace('.', table.decimal), score),
        csvFile.textCell(table.standing_out[rowPos].map(function (cell) {
          return table.columns[cell.column].name + ' (expected ' + cell.expected + ')';
        }).join('; '))
      ];
    });
  }

  showSelect.addEventListener('change', drawRows);
  job.acceptTables(checkedTable.takeFiles);
  job.start();
})();
