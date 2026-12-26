/*
 * label-texts.js -- the Label Texts from Examples screen (no model from Models): a CSV or Excel file (table-file.js), the
 * column with the texts and the one with the labels, a job that trains a small network on the labelled rows and labels the
 * others (POST /api/label-texts), and a CSV file that says who labelled each row. webui.tableJob follows the job and shows
 * the saved tables. All texts of the file are inserted as text. See docs/CLIENT.md "Label Texts from Examples".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var csvTable = webui.csvTable;
  var addCell = csvTable.addCell;
  var newElement = csvTable.newElement;
  var predictionText = webui.predictionText;
  var excerpt = webui.taskScreen.excerpt;
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/label-texts';
  var ROWS_PER_STEP = 100;
  var UNSURE_BELOW = 0.7;
  var MAX_SHOWN_CHARS = 500;
  var DEFAULT_LIMITS = { max_labels: 50, min_label_rows: 5 };   // until GET /api/label-texts is answered
  // The order in which the first kind that has rows shows. 'labelled': all rows the network labelled, the unsure ones too.
  var KINDS = ['unsure', 'labelled', 'yours'];
  var SAVED_NAMES = ['Labelled by', 'Confidence (%)', 'Unsure'];
  // What the server leaves out at both ends of a label (UTF8Trim); a cell of nothing else is empty.
  var SPACE_PATTERN = /[\u0000-\u0020\u007f-\u00a0\u2007\u200e\u200f\u2026\ufeff]/;

  var screen = byId('screen-label-texts');
  var labelSelect = byId('label-texts-label-column');
  var labelList = byId('label-texts-labels');
  var showButton = byId('label-texts-show');
  var rowBody = byId('label-texts-rows');
  var moreButton = byId('label-texts-more');

  var optionsTable = null;      // the table whose names labelSelect has
  var isLabelByUser = false;
  var labels = null;            // countLabels of the chosen columns
  // {table, confidences, by the row the network labelled, positions, the rows of each kind, kind, the one that shows} of the
  // drawn table.
  var shown = null;

  var file = webui.tableFile.create('label-texts', {
    words: { item: 'text', column: 'text column', purpose: 'read' },
    dropScreen: screen,
    limits: function () { return job.limits(); },
    onReading: function () { job.renderForm(); },
    onChange: chooseColumns
  });
  var job = webui.tableJob.create('label-texts', {
    jobKind: 'text_labels',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The texts were not labelled.',
      partlyDone: 'The texts were not labelled.',
      heading: 'Labelled texts',
      headingBefore: 'Labelled texts from before'
    },
    problem: formProblem,
    onLimits: renderChoice,
    request: function () {
      return webui.tableJob.sizedRequest(PATH, Object.assign(file.body(), { label_column: Number(labelSelect.value) }),
        job.limits().max_body_bytes, function (maxText) {
          return 'The table is larger than ' + maxText + '. Remove columns or rows in the file, then choose it again.';
        });
    },
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) {
      var info = shownJob.result.output.info;
      return (info.is_better ? 'The labels are ready. ' : '') + qualityText(info);
    },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      automaticName: function (info, output) {
        return [info.preview, outputSource(output).name].filter(Boolean).join(' · ') || 'Labelled texts';
      },
      draw: drawTable,
      csvLines: csvLines,
      csvName: function (output) {
        var name = outputSource(output).name;
        return name ? webui.taskScreen.baseName(name) + '-labelled' : 'labelled-texts';
      },
      deleteText: function () { return 'The table and its texts are deleted from the server.'; }
    }
  });

  function limits() {
    return job.limits() || DEFAULT_LIMITS;
  }

  // ---------------------------------------------------------------- the two columns

  // cell without what the server leaves out at its ends.
  function labelOf(cell) {
    var start = 0;
    var end = cell.length;
    while (start < end && SPACE_PATTERN.test(cell[start])) {
      start++;
    }
    while (end > start && SPACE_PATTERN.test(cell[end - 1])) {
      end--;
    }
    return cell.slice(start, end);
  }

  function isFilled(cell) {
    return labelOf(cell) !== '';
  }

  // The column with the most characters, but not columnLeftOut.
  function longestColumn(table, columnLeftOut) {
    var sizes = table.names.map(function (unused, columnPos) {
      return columnPos === columnLeftOut ? -1 : table.rows.reduce(function (sum, row) { return sum + row[columnPos].length; }, 0);
    });
    return sizes.indexOf(Math.max.apply(null, sizes));
  }

  // The first column with empty cells whose 2 to 50 values repeat, else the first one with such values, else any but
  // textPos. A column that Save CSV added does not count.
  function likelyLabelColumn(table, textPos) {
    var withValues = -1;
    for (var columnPos = 0; columnPos < table.names.length; columnPos++) {
      if (columnPos !== textPos && !isSavedName(table.names[columnPos])) {
        var values = new Set();
        var filledCount = 0;
        for (var rowPos = 0; rowPos < table.rows.length && values.size <= limits().max_labels; rowPos++) {
          if (isFilled(table.rows[rowPos][columnPos])) {
            values.add(labelOf(table.rows[rowPos][columnPos]));
            filledCount++;
          }
        }
        if (values.size >= 2 && values.size <= limits().max_labels && 2 * values.size <= filledCount) {
          if (filledCount < table.rows.length) {
            return columnPos;
          }
          withValues = withValues < 0 ? columnPos : withValues;
        }
      }
    }
    return withValues >= 0 ? withValues : textPos === 0 && table.names.length > 1 ? 1 : 0;
  }

  function isSavedName(name) {
    return SAVED_NAMES.indexOf(name.replace(/ \(\d+\)$/, '')) >= 0;
  }

  // Runs after each change of the table or a column: sets the columns that the user did not choose.
  function chooseColumns(isNewFile) {
    var table = file.table();
    if (table !== optionsTable) {
      var labelPos = labelSelect.value;
      isLabelByUser = isLabelByUser && !isNewFile;
      labelSelect.replaceChildren.apply(labelSelect, file.columnOptions());
      labelSelect.value = labelPos;
      optionsTable = table;
    }
    if (!file.isColumnByUser()) {
      file.setColumnPos(longestColumn(table, isLabelByUser ? Number(labelSelect.value) : -1));
    }
    if (!isLabelByUser) {
      labelSelect.value = likelyLabelColumn(table, file.columnPos());
    }
    renderChoice();
  }

  // {counts, [label, rows] with a text, the commonest first; missingCount, the rows with a text and no label; longRow, the first
  // one with a label above the limit, -1 for none}
  function countLabels(table, textPos, labelPos) {
    var counts = new Map();
    var found = { counts: [], missingCount: 0, longRow: -1 };
    table.rows.forEach(function (row, rowPos) {
      var label = labelOf(row[labelPos]);
      if (found.longRow < 0 && job.limits() && webui.textList.charCount(label) > job.limits().max_label_chars) {
        found.longRow = rowPos;
      }
      if (isFilled(row[textPos])) {
        if (label) {
          counts.set(label, (counts.get(label) || 0) + 1);
        } else {
          found.missingCount++;
        }
      }
    });
    found.counts = Array.from(counts).sort(function (a, b) { return b[1] - a[1]; });
    return found;
  }

  function isLearned(labelCount) {
    return labelCount[1] >= limits().min_label_rows;
  }

  function learnedRowCount() {
    return labels.counts.filter(isLearned).reduce(function (sum, labelCount) { return sum + labelCount[1]; }, 0);
  }

  function planText() {
    var learned = 'Learns ' + count(labels.counts.filter(isLearned).length, 'label') + ' from ' + count(learnedRowCount(), 'row');
    return labels.missingCount > 0 ? learned + ', then labels ' + count(labels.missingCount, 'row') + '.'
      : learned + '. No label is missing, so nothing is filled. The result shows how well the labels can be learned.';
  }

  // Each label with its rows, so that two spellings of one label are noticed.
  function renderLabels() {
    var labelCount = labels.counts.length;
    var isListed = labelCount > 0 && labelCount <= limits().max_labels;
    byId('label-texts-labels-box').hidden = !isListed;
    byId('label-texts-labels-note').textContent = isListed && !labels.counts.every(isLearned)
      ? 'A label that fewer than ' + limits().min_label_rows + ' rows have is not learned. Its rows keep it.' : '';
    labelList.replaceChildren.apply(labelList, !isListed ? [] : labels.counts.map(function (labelCount) {
      var item = newElement('li', isLearned(labelCount) ? '' : 'is-not-learned', excerpt(labelCount[0], 60) + ' ');
      item.append(newElement('span', 'label-texts-label-rows', labelCount[1].toLocaleString('en-US')));
      return item;
    }));
  }

  function renderChoice() {
    if (file.hasFile()) {
      labels = countLabels(file.table(), file.columnPos(), Number(labelSelect.value));
      file.render();
      renderLabels();
      webui.setTextIfChanged(byId('label-texts-plan'), job.limits() && !formProblem(job.limits()) ? planText() : '');
    }
    job.renderForm();
  }

  // The first reason why the job cannot start, or ''. max: null until the limits are read.
  function formProblem(max) {
    var problem = file.problem(max);
    if (problem || !max) {
      return problem;
    }
    return sizeProblem(max) || labelsProblem(max);
  }

  function sizeProblem(max) {
    function tooMany(number, noun, most) {
      return number <= most ? '' : 'This table has ' + count(number, noun) + '; up to ' + most.toLocaleString('en-US') +
        ' can be used. Remove columns or rows in the file.';
    }
    return tooMany(file.cellCount(), 'cell', max.max_source_cells) || tooMany(file.charCount(), 'character', max.max_source_chars);
  }

  function labelsProblem(max) {
    var labelPos = Number(labelSelect.value);
    var name = '"' + excerpt(file.table().names[labelPos], 40) + '"';
    var learnedCount = learnedRowCount();
    if (file.table().names.length < 2) {
      return 'This file has only one column. The labels need a column of their own, beside the texts.';
    }
    if (labelPos === file.columnPos()) {
      return 'The texts and the labels need two different columns.';
    }
    if (labels.longRow >= 0) {
      return 'The label of row ' + (labels.longRow + 1).toLocaleString('en-US') + ' is longer than ' + max.max_label_chars +
        ' characters. Shorten it, or choose another column with the labels.';
    }
    if (labels.counts.length === 0) {
      return 'No row with a text has a label in ' + name + '. Label at least ' + max.min_labelled_rows +
        ' rows in the file, or choose another column with the labels.';
    }
    if (labels.counts.length > max.max_labels) {
      return name + ' has ' + labels.counts.length.toLocaleString('en-US') + ' different labels; up to ' + max.max_labels +
        ' can be used, the rare ones included. Choose another column with the labels.';
    }
    if (learnedCount < max.min_labelled_rows) {
      return 'At least ' + max.min_labelled_rows + ' rows with a text and a label are needed to learn from. ' + name + ' has ' + learnedCount +
        (labels.counts.every(isLearned) ? '.' : ', without the labels that fewer than ' + max.min_label_rows + ' rows have.');
    }
    return labels.counts.filter(isLearned).length >= 2 ? '' : 'Only one label of ' + name + ' is in ' + max.min_label_rows +
      ' or more rows. Label more rows, or choose another column with the labels.';
  }

  // ---------------------------------------------------------------- the result

  function qualityText(info) {
    return predictionText.qualityText(info, '', 'The texts may not tell enough, or too few rows have a label.');
  }

  function isUnsure(confidence) {
    return confidence < UNSURE_BELOW;
  }

  function rowElement(rowPos) {
    var table = shown.table;
    var confidence = shown.confidences.get(rowPos);
    var row = document.createElement('tr');
    row.classList.toggle('is-unsure', confidence !== undefined && isUnsure(confidence));
    addCell(row, 'td', (rowPos + 1).toLocaleString('en-US'), true);
    addCell(row, 'td', labelOf(table.rows[rowPos][table.label_column]));
    addCell(row, 'td', confidence === undefined ? '–' : predictionText.percentOf(confidence), true);
    addCell(row, 'td', excerpt(table.rows[rowPos][table.column], MAX_SHOWN_CHARS));
    return row;
  }

  // Appends the next rows of the shown kind; returns the first new one.
  function addRows() {
    var positions = shown.positions[shown.kind];
    var firstPlace = rowBody.children.length;
    rowBody.append.apply(rowBody, positions.slice(firstPlace, firstPlace + ROWS_PER_STEP).map(rowElement));
    var rowCount = rowBody.children.length;
    moreButton.hidden = rowCount === positions.length;
    byId('label-texts-more-note').textContent = moreButton.hidden ? '' : rowCount.toLocaleString('en-US') + ' of ' +
      count(positions.length, 'row') + ' are shown.';
    return rowBody.children[firstPlace];
  }

  function showKind(kind) {
    shown.kind = kind;
    byId('label-texts-kind-' + kind).checked = true;
    byId('label-texts-unsure-hint').hidden = kind !== 'unsure';
    rowBody.replaceChildren();
    addRows();
    byId('label-texts-box').scrollTo(0, 0);
  }

  function setLabelsShown(isShown) {
    byId('label-texts-list').hidden = !isShown;
    showButton.setAttribute('aria-expanded', String(isShown));
    showButton.textContent = isShown ? 'Hide the labels' : 'Show the labels anyway';
  }

  // Sorts the rows of table into the kinds; returns how many have neither a text nor a label.
  function sortRows(table) {
    table.filled.forEach(function (rowPos, place) {
      shown.confidences.set(rowPos, table.confidence[place]);
      shown.positions.labelled.push(rowPos);
      if (isUnsure(table.confidence[place])) {
        shown.positions.unsure.push(rowPos);
      }
    });
    table.rows.forEach(function (row, rowPos) {
      if (!shown.confidences.has(rowPos) && isFilled(row[table.label_column])) {
        shown.positions.yours.push(rowPos);
      }
    });
    return table.rows.length - table.filled.length - shown.positions.yours.length;
  }

  function drawTable(table, canCorrect, isReread, output) {
    var info = output.info;
    var filledCount = table.filled.length;
    var quality = byId('label-texts-quality');
    var kind = isReread ? shown.kind : '';
    shown = { table: table, confidences: new Map(), positions: { unsure: [], labelled: [], yours: [] }, kind: kind };
    var emptyCount = sortRows(table);
    quality.classList.toggle('alert-success', info.is_better);
    quality.classList.toggle('alert-warning', !info.is_better);
    byId('label-texts-quality-text').textContent = qualityText(info);
    byId('label-texts-quality-figures').textContent = info.is_better ? '' : predictionText.scoreText(info);
    byId('label-texts-left-out').textContent = predictionText.leftOutText(info, limits().min_label_rows);
    byId('label-texts-guess-note').textContent = filledCount === 0 ? 'No label was missing, so nothing was filled.'
      : shown.positions.unsure.length > 0 ? 'Labels are guesses. Check the unsure ones first.' : 'Labels are guesses. Check them before you use them.';
    byId('label-texts-empty-note').textContent = emptyCount === 0 ? '' : count(emptyCount, 'row') +
      (emptyCount === 1 ? ' has no text, so it' : ' have no text, so they') + ' got no label.';
    byId('label-texts-source-note').textContent = 'The CSV file has every row and column of ' + (table.name || 'your file') +
      ', then ' + savedNames(table).slice(-SAVED_NAMES.length).join(', ').replace(/, ([^,]*)$/, ' and $1') + '.';
    byId('label-texts-unsure-hint').textContent = 'Labels with a confidence below ' + 100 * UNSURE_BELOW + '%.' +
      (table.confidence.indexOf(0) >= 0 ? ' At 0% no part of the text was in your examples.' : '');
    KINDS.forEach(function (kindName) {
      byId('label-texts-kind-' + kindName).disabled = shown.positions[kindName].length === 0;
      byId('label-texts-count-' + kindName).textContent = shown.positions[kindName].length.toLocaleString('en-US');
    });
    kind = kind || KINDS.find(function (tried) { return shown.positions[tried].length > 0; });
    if (kind) {
      showKind(kind);
    }
    if (!isReread) {
      showButton.hidden = info.is_better || filledCount === 0;
      setLabelsShown(showButton.hidden && Boolean(kind));
    }
    return [table.columns[table.label_column], filledCount.toLocaleString('en-US') + ' of ' + count(table.rows.length, 'row') + ' labelled',
      outputSource(output).name].filter(Boolean).join(' · ');
  }

  // The names of the columns of table and of the three behind them.
  function savedNames(table) {
    var taken = new Set(table.columns);
    return table.columns.concat(SAVED_NAMES.map(function (name) { return csvTable.uniqueName(name, taken); }));
  }

  // Every row.
  function csvLines(table) {
    var confidences = new Map(table.filled.map(function (rowPos, place) { return [rowPos, table.confidence[place]]; }));
    function addedCells(row, rowPos) {
      var confidence = confidences.get(rowPos);
      return confidence === undefined ? [isFilled(row[table.label_column]) ? 'You' : '', '', 'No']
        : ['Network', predictionText.percentOf(confidence).replace('%', ''), isUnsure(confidence) ? 'Yes' : 'No'];
    }
    return [savedNames(table).map(webui.csvFile.quotedText).join(',')].concat(table.rows.map(function (row, rowPos) {
      return row.concat(addedCells(row, rowPos)).map(function (cell) { return csvTable.csvField(cell); }).join(',');
    }));
  }

  // ---------------------------------------------------------------- start

  labelSelect.addEventListener('change', function () {
    isLabelByUser = true;
    chooseColumns();
  });
  showButton.addEventListener('click', function () { setLabelsShown(byId('label-texts-list').hidden); });
  KINDS.forEach(function (kind) {
    byId('label-texts-kind-' + kind).addEventListener('change', function () { showKind(kind); });
  });
  moreButton.addEventListener('click', function () {
    var row = addRows();
    row.tabIndex = -1;
    row.focus();
  });

  job.start();
})();
