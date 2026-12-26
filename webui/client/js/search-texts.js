/*
 * search-texts.js -- the Search by Meaning screen: a list of texts (webui.textList) and a question, a job that ranks the texts by
 * how close their meaning is to the question (POST /api/search-texts), and the best ones. webui.tableJob follows the job and
 * shows the saved results. All texts are inserted as text. See docs/CLIENT.md "Search by Meaning".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var newElement = webui.csvTable.newElement;
  var numberCell = webui.csvFile.numberCell;
  var textCell = webui.csvFile.textCell;
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/search-texts';

  var questionInput = byId('search-texts-question');
  var textList = webui.textList.create('search-texts', {
    screen: byId('screen-search-texts'),
    onChange: function () { job.renderForm(); },
    doneWord: 'searched',
    smallerHint: 'Use a smaller list.',
    blankRowWords: ['is not searched', 'are not searched']
  });
  var job = webui.tableJob.create('search-texts', {
    jobKind: 'text_search',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Search again.',
      notDone: 'The texts were not searched.',
      partlyDone: 'The texts were not searched.',
      heading: 'Results',
      headingBefore: 'Results from before'
    },
    // Without a model the download panel of checkpoints.js shows.
    idleState: function () { return webui.checkpoints.reply ? webui.checkpoints.availability('search').state : 'missing'; },
    problem: function (limits) {
      return !question() ? 'Type a question first.' : !limits ? ''
        : webui.textList.charCount(question()) > limits.max_question_chars
          ? 'The question is longer than ' + limits.max_question_chars + ' characters. Shorten it.' : textList.problem(limits);
    },
    request: function () {
      var entry = webui.checkpoints.selected('search');
      return (entry ? webui.checkpoints.confirmMemory(entry) : Promise.resolve(true)).then(function (isAccepted) {
        return isAccepted ? searchRequest(entry) : null;
      });
    },
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    loadingText: function (shownJob) {
      return shownJob.state === 'running' && shownJob.result.stage !== 'generating' ? 'Loading ' + shownJob.result.checkpoint.name : '';
    },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return 'The search is done: ' + hitsText(shownJob.result.output.info) + '.'; },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      noun: 'result',
      automaticName: function (info, output) { return [info.preview, outputSource(output).name].filter(Boolean).join(' · '); },
      draw: drawTable,
      savedRows: savedRows,
      csvName: function (output) {
        var name = outputSource(output).name;
        return name ? webui.taskScreen.baseName(name) + '-search' : 'search-results';
      },
      deleteText: function () { return 'The question and the texts it found are deleted from the server.'; }
    }
  });

  function question() {
    return questionInput.value.trim();
  }

  function searchRequest(entry) {
    var source = textList.source();
    return webui.tableJob.sizedRequest(PATH, Object.assign(entry ? { model: entry.id } : {}, {
      question: question(),
      name: webui.fileChoice.displayName(textList.fileName()),
      columns: source ? source.columns : [textList.columnName() || 'Text'],
      rows: source ? source.rows : textList.texts().map(function (text) { return [text]; }),
      column: source ? textList.column() : 0
    }), job.limits().max_body_bytes, function (maxText) {
      return source ? 'The table is larger than ' + maxText + '. Turn off Keep the other columns, then try again.'
        : 'The list is larger than ' + maxText + '. Use a smaller list.';
    });
  }

  // "5 texts", or "the best 100 of 340 texts".
  function hitsText(info) {
    return info.hit_count < info.searched_count ? 'the best ' + info.hit_count + ' of ' + count(info.searched_count, 'text')
      : count(info.hit_count, 'text');
  }

  // 0 to 100, the cosine in percent; a negative one has 0.
  function scoreOf(hit) {
    return Math.max(0, Math.round(hit.score * 100));
  }

  function hitElement(hit, hitPos, table) {
    var item = newElement('li', 'find-duplicates-row match-tables-row', '');
    var words = newElement('div', 'find-duplicates-words', '');
    var others = webui.csvTable.otherCellsText(table.columns, hit.cells, table.column);
    var detail = newElement('p', 'result-detail mb-0', '');
    detail.append(newElement('strong', '', 'Score ' + scoreOf(hit)), ' · Row ' + (hit.row + 1).toLocaleString('en-US'));
    words.append(newElement('p', 'find-duplicates-text', hit.passage), detail);
    if (others) {
      words.append(newElement('p', 'result-detail mb-0', others));
    }
    item.append(newElement('span', 'search-texts-rank', String(hitPos + 1)), words);
    return item;
  }

  function drawTable(table, canCorrect, isReread, output) {
    var list = byId('search-texts-rows');
    var isOneColumn = table.columns.length === 1;
    byId('search-texts-asked').textContent = table.question;
    byId('search-texts-number-note').textContent = isOneColumn ? 'Row numbers count only the rows with a text.'
      : 'Row numbers do not count the line of the column names.';
    byId('search-texts-source-note').textContent = 'The saved file has the rank, the score, ' + (isOneColumn ? 'the whole text'
      : 'all ' + table.columns.length + ' columns of your file') + ' and the closest passage of each result.';
    list.replaceChildren.apply(list, table.hits.map(function (hit, hitPos) { return hitElement(hit, hitPos, table); }));
    if (!isReread) {
      byId('search-texts-box').scrollTo(0, 0);
    }
    return [hitsText(output.info), outputSource(output).name].filter(Boolean).join(' · ');
  }

  // Rank and score, the columns of the file, then the passage; the names of the file stay.
  function savedRows(table) {
    var fileCell = webui.csvTable.fileCellMaker(table.hits.map(function (hit) { return hit.cells; }));
    var taken = new Set(table.columns.map(function (name) { return name.trim(); }));
    var names = ['Rank', 'Score', 'Closest passage'].map(function (name) { return webui.csvTable.uniqueName(name, taken); });
    return [names.slice(0, 2).concat(table.columns, names[2]).map(textCell)].concat(table.hits.map(function (hit, hitPos) {
      return [hitPos + 1, scoreOf(hit)].map(function (number) { return numberCell(String(number), number); })
        .concat(hit.cells.map(fileCell), textCell(hit.passage));
    }));
  }

  questionInput.addEventListener('input', job.renderForm);
  textList.update();
  job.acceptTables(textList.takeFiles);
  job.start();
})();
