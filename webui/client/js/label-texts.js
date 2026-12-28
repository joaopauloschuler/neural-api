/*
 * label-texts.js -- the Label Texts from Examples screen (no model from Models): a CSV or Excel file (table-file.js), the
 * column with the texts and the one with the labels, a job that trains a small network on the labelled rows and labels the
 * others (POST /api/label-texts, <id>/fill for another file, <id>/try for one text), and a CSV file that says who labelled
 * each row. webui.tableJob follows the job and shows the saved tables. All texts of the file are inserted as text.
 * See docs/CLIENT.md "Label Texts from Examples".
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
  // What the server leaves out at both ends of a label (IsSpaceCodePoint); a cell of nothing else is empty.
  var SPACE_PATTERN = /[\s\u0000-\u001f\u0085\u200b]/;

  var screen = byId('screen-label-texts');
  var labelSelect = byId('label-texts-label-column');
  var labelList = byId('label-texts-labels');
  var showButton = byId('label-texts-show');
  var rowBody = byId('label-texts-rows');
  var moreButton = byId('label-texts-more');
  var fillButton = byId('label-texts-fill-open');
  var fillPanel = byId('label-texts-fill');
  var fillLabelSelect = byId('label-texts-fill-label-column');
  var fillSubmit = byId('label-texts-fill-submit');
  var tryButton = byId('label-texts-try-open');
  var tryPanel = byId('label-texts-try');
  var tryInput = byId('label-texts-try-text');
  var trySubmit = byId('label-texts-try-submit');

  var optionsTable = null;      // the table whose names labelSelect has
  var isLabelByUser = false;
  var labels = null;            // countLabels of the chosen columns
  var fillOptionsTable = null;  // the table whose names fillLabelSelect has
  var isFillLabelByUser = false;
  // Of the text to try with the network of the drawn table: {outputId, sentText, '' unless one is on its way, answeredText, null
  // without an answer}.
  var trying = null;
  // {table, output, confidences, by the row the network labelled, positions, the rows of each kind, kind, the one that shows} of the
  // drawn table.
  var shown = null;

  var file = webui.tableFile.create('label-texts', {
    words: { item: 'text', column: 'text column', purpose: 'read' },
    dropScreen: screen,
    limits: function () { return job.limits(); },
    onReading: function () { job.renderForm(); },
    onChange: chooseColumns
  });
  // The file for the network of the drawn table.
  var fillFile = webui.tableFile.create('label-texts-fill', {
    words: { item: 'text', column: 'text column', purpose: 'read' },
    dropScreen: fillPanel,
    limits: function () { return job.limits(); },
    onReading: renderFill,
    onChange: chooseFillColumns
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
    onLimits: function () {
      renderChoice();
      renderFill();
      renderTry();
    },
    request: function () { return requestOf(PATH, file, Number(labelSelect.value)); },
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
      savedRows: savedRows,
      csvName: function (output) {
        var name = outputSource(output).name;
        return name ? webui.taskScreen.baseName(name) + '-labelled' : 'labelled-texts';
      },
      deleteText: function (output) {
        return 'The table and its texts are deleted from the server.' +
          (predictionText.hasPredictor(output) ? ' What was learned from them is deleted too.' : '');
      }
    }
  });

  function limits() {
    return job.limits() || DEFAULT_LIMITS;
  }

  // labelPos: null adds a column.
  function requestOf(path, tableFile, labelPos) {
    return webui.tableJob.sizedRequest(path, Object.assign(tableFile.body(), { label_column: labelPos }),
      job.limits().max_body_bytes, function (maxText) {
        return 'The table is larger than ' + maxText + '. Remove columns or rows in the file, then choose it again.';
      });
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
    return sizeProblem(file, max) || labelsProblem(max);
  }

  function sizeProblem(tableFile, max) {
    function tooMany(number, noun, most) {
      return number <= most ? '' : 'This table has ' + count(number, noun) + '; up to ' + most.toLocaleString('en-US') +
        ' can be used. Remove columns or rows in the file.';
    }
    return tooMany(tableFile.cellCount(), 'cell', max.max_source_cells) || tooMany(tableFile.charCount(), 'character', max.max_source_chars);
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
    if (!shown || shown.output.id !== output.id) {
      closeFill();
      closeTry(output.id);
    }
    shown = { table: table, output: output, confidences: new Map(), positions: { unsure: [], labelled: [], yours: [] }, kind: kind };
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
    byId('label-texts-source-note').textContent = 'The saved file has every row and column of ' + (table.name || 'your file') +
      ', then ' + savedNames(table).slice(-SAVED_NAMES.length).join(', ').replace(/, ([^,]*)$/, ' and $1') + '.';
    byId('label-texts-unsure-hint').textContent = 'Labels with a confidence below ' + 100 * UNSURE_BELOW + '%.' +
      (table.confidence.indexOf(0) >= 0 ? ' At 0% no part of the text was in your examples.' : '');
    predictionText.renderPredictorNote(byId('label-texts-predictor'), 'text_labels', output, 'Labelled with what was learned from ',
      '. The figures are from there too.');
    fillButton.hidden = tryButton.hidden = !predictionText.hasPredictor(output);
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
  function savedRows(table) {
    var fileCell = csvTable.fileCellMaker(table.rows);
    var confidences = new Map(table.filled.map(function (rowPos, place) { return [rowPos, table.confidence[place]]; }));
    function addedCells(row, rowPos) {
      var confidence = confidences.get(rowPos);
      return confidence === undefined ? [isFilled(row[table.label_column]) ? 'You' : '', '', 'No']
        : ['Network', predictionText.percentOf(confidence).replace('%', ''), isUnsure(confidence) ? 'Yes' : 'No'];
    }
    return [savedNames(table).map(webui.csvFile.textCell)].concat(table.rows.map(function (row, rowPos) {
      return row.concat(addedCells(row, rowPos)).map(fileCell);
    }));
  }

  // ---------------------------------------------------------------- another file

  function closeFill() {
    fillPanel.hidden = true;
    fillButton.setAttribute('aria-expanded', 'false');
    isFillLabelByUser = false;
    fillFile.clear();
    renderFill();
  }

  function toggleFill() {
    if (fillPanel.hidden) {
      fillPanel.hidden = false;
      fillButton.setAttribute('aria-expanded', 'true');
      fillPanel.scrollIntoView({ block: 'nearest' });
      byId('label-texts-fill-choose').focus({ preventScroll: true });
    } else {
      closeFill();
      fillButton.focus();
    }
  }

  // null: a column is added.
  function fillLabelPos() {
    return fillLabelSelect.value === '' ? null : Number(fillLabelSelect.value);
  }

  // Sets the columns that the user did not choose: those with the names of the table that was learned from, else the longest
  // texts and a new column for the labels.
  function chooseFillColumns(isNewFile) {
    var table = fillFile.table();
    var learned = shown.table;
    if (table !== fillOptionsTable) {
      var labelPos = fillLabelSelect.value;
      isFillLabelByUser = isFillLabelByUser && !isNewFile;
      fillLabelSelect.replaceChildren.apply(fillLabelSelect, [new Option('Add a column', '')].concat(fillFile.columnOptions()));
      fillLabelSelect.value = labelPos;
      fillOptionsTable = table;
    }
    var namedLabelPos = table.names.indexOf(learned.columns[learned.label_column]);
    if (!fillFile.isColumnByUser()) {
      var labelPosLeftOut = isFillLabelByUser && fillLabelPos() !== null ? fillLabelPos() : namedLabelPos;
      var namedTextPos = table.names.indexOf(learned.columns[learned.column]);
      fillFile.setColumnPos(namedTextPos >= 0 && namedTextPos !== labelPosLeftOut ? namedTextPos : longestColumn(table, labelPosLeftOut));
    }
    if (!isFillLabelByUser) {
      fillLabelSelect.value = namedLabelPos >= 0 && namedLabelPos !== fillFile.columnPos() ? namedLabelPos : '';
    }
    fillFile.render();
    renderFill();
    if (isNewFile) {
      fillPanel.scrollIntoView({ block: 'nearest' });
    }
  }

  // The rows with a text and no label.
  function fillRowCount() {
    var labelPos = fillLabelPos();
    return fillFile.table().rows.filter(function (row) {
      return isFilled(row[fillFile.columnPos()]) && (labelPos === null || !isFilled(row[labelPos]));
    }).length;
  }

  function fillProblem(max, rowCount) {
    var problem = fillFile.problem(max) || (max ? sizeProblem(fillFile, max) : 'Reading the limits…');
    return problem || (fillLabelPos() === fillFile.columnPos() ? 'The texts and the labels need two different columns.'
      : rowCount > 0 ? '' : 'Every row with a text has a label in "' + excerpt(fillFile.table().names[fillLabelPos()], 40) +
        '". Choose another column with the labels, or "Add a column".');
  }

  function renderFill() {
    var rowCount = fillFile.hasFile() ? fillRowCount() : 0;
    var problem = fillProblem(job.limits(), rowCount);
    webui.setDisabledReason(fillSubmit, 'form', problem);
    webui.setTextIfChanged(byId('label-texts-fill-plan'), problem ? '' : 'Labels ' + count(rowCount, 'row') + (fillLabelPos() === null
      ? ' in a new column "' + excerpt(csvTable.uniqueName(shown.table.columns[shown.table.label_column], new Set(fillFile.table().names)), 40) + '".'
      : '. A row that has a label keeps it.'));
  }

  // The panel stays until the new table shows, so that the file is still there after Stop or a failure.
  function sendFill() {
    var outputId = shown.output.id;
    webui.setDisabledReason(fillSubmit, 'sending', true);
    job.send(function () { return requestOf(PATH + '/' + encodeURIComponent(outputId) + '/fill', fillFile, fillLabelPos()); })
      .then(function (isTaken) {
        webui.setDisabledReason(fillSubmit, 'sending', null);
        job.returnFocus(fillSubmit, isTaken);
      });
  }

  // ---------------------------------------------------------------- one text

  // outputId: of the table that is drawn now. The text stays, to try it with another network.
  function closeTry(outputId) {
    trying = { outputId: outputId, sentText: '', answeredText: null };
    tryPanel.hidden = true;
    tryButton.setAttribute('aria-expanded', 'false');
    webui.setAlertText(byId('label-texts-try-error'), '');
    renderTry();
  }

  function toggleTry() {
    tryPanel.hidden = !tryPanel.hidden;
    tryButton.setAttribute('aria-expanded', String(!tryPanel.hidden));
    if (!tryPanel.hidden) {
      tryPanel.scrollIntoView({ block: 'nearest' });
      tryInput.focus({ preventScroll: true });
    }
  }

  function tryProblem(max) {
    var chars = webui.textList.charCount(tryInput.value);
    return !max ? 'Reading the limits…' : !isFilled(tryInput.value) ? 'Type or paste a text.' : chars <= max.max_text_chars ? ''
      : 'This text has ' + chars.toLocaleString('en-US') + ' characters; up to ' + max.max_text_chars.toLocaleString('en-US') + ' can be read. Shorten it.';
  }

  function renderTry() {
    var hasAnswer = Boolean(trying) && trying.answeredText !== null;
    var isOld = hasAnswer && trying.answeredText !== tryInput.value;
    webui.setDisabledReason(trySubmit, 'form', tryProblem(job.limits()));
    byId('label-texts-try-answer').hidden = !hasAnswer;
    byId('label-texts-try-answer').classList.toggle('is-old', isOld);
    byId('label-texts-try-old').hidden = !isOld;
  }

  function drawAnswer(prediction) {
    var info = shown.output.info;
    var isKnown = prediction.confidence > 0;
    var answer = newElement('strong', '', prediction.answer);
    byId('label-texts-try-value').replaceChildren.apply(byId('label-texts-try-value'), isKnown
      ? [excerpt(shown.table.columns[shown.table.label_column], 60) + ': ', answer] : ['No word of this text was in your examples.']);
    byId('label-texts-try-unsure').hidden = !isKnown || !isUnsure(prediction.confidence);
    byId('label-texts-try-detail').textContent = !isKnown ? '' : 'Confidence ' + predictionText.percentOf(prediction.confidence) + '. Next: ' +
      prediction.scores.slice(1).map(function (score) { return excerpt(score.label, 60) + ' ' + predictionText.percentOf(score.confidence); }).join(', ') + '.';
    byId('label-texts-try-warning').textContent = !isKnown || info.is_better ? '' : qualityText(info);
  }

  // The reply counts only while the same table is drawn and the text box still has the text that was sent.
  function sendTry() {
    var sent = trying;
    var text = tryInput.value;
    if (trySubmit.disabled || sent.sentText === text) {
      return;
    }
    function isExpected() {
      return sent === trying && sent.sentText === text && tryInput.value === text;
    }
    sent.sentText = text;
    webui.setAlertText(byId('label-texts-try-error'), '');
    webui.api.post(PATH + '/' + encodeURIComponent(sent.outputId) + '/try', { text: text }).then(function (reply) {
      if (isExpected()) {
        sent.answeredText = text;
        drawAnswer(reply.prediction);
        renderTry();
        byId('label-texts-try-answer').scrollIntoView({ block: 'nearest' });
        webui.announce(['value', 'unsure', 'detail', 'warning'].map(function (part) { return byId('label-texts-try-' + part); })
          .filter(function (element) { return !element.hidden && element.textContent; })
          .map(function (element) { return element.textContent.replace(/\.?$/, '.'); }).join(' '));
      }
    }).catch(function (error) {
      if (isExpected()) {
        webui.setAlertText(byId('label-texts-try-error'), error.message);
      }
    }).then(function () {
      if (sent.sentText === text) {
        sent.sentText = '';
      }
    });
  }

  // ---------------------------------------------------------------- start

  // With the panel for another file open, a paste must not replace the file of the form.
  webui.fileChoice.wireTablePaste(screen, function (files) {
    (fillPanel.offsetParent ? fillFile : file).takeFiles(files);
  });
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
  fillButton.addEventListener('click', toggleFill);
  byId('label-texts-fill-cancel').addEventListener('click', toggleFill);
  fillLabelSelect.addEventListener('change', function () {
    isFillLabelByUser = true;
    chooseFillColumns();
  });
  fillSubmit.addEventListener('click', sendFill);
  tryButton.addEventListener('click', toggleTry);
  tryInput.addEventListener('input', function () {
    webui.setAlertText(byId('label-texts-try-error'), '');
    renderTry();
  });
  tryInput.addEventListener('keydown', function (event) {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      sendTry();
    }
  });
  tryPanel.addEventListener('submit', function (event) {
    event.preventDefault();
    sendTry();
  });

  renderTry();
  job.acceptTables(file.takeFiles);
  job.start();
})();
