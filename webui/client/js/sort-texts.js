// The Sort Texts screen: a chat model puts each text of a list into one of the user's categories
// (POST /api/sort-texts). The page follows the newest sort_texts job in webui.jobs, reads its rows once it has
// ended and saves them as a CSV file. Texts and names are inserted as text. See docs/CLIENT.md "Sort Texts".
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var csvText = webui.csvFile.quotedText;

  var PATH = '/api/sort-texts';
  var UNSURE_BELOW = 0.5;
  var FILE_MAX_BYTES = 20 * 1024 * 1024;
  var PREVIEW_TEXTS = 3;
  var TOO_LONG_TEXT = 'Too long for this model';
  var KEEP_NOTE = 'This page shows only the newest table. The table is lost when the program restarts.';
  var ONLY_HERE_NOTE = 'The program was restarted, so this table is only on this page now. Save it before you close the page.';
  var LOST_TEXT = 'The program was restarted before the end. Sort them again.';

  var screen = byId('screen-sort-texts');
  var typedBox = byId('sort-texts-input');
  var fileInput = byId('sort-texts-file');
  var fileButton = byId('sort-texts-file-choose');
  var fileError = byId('sort-texts-file-error');
  var columnSelect = byId('sort-texts-column');
  var headerBox = byId('sort-texts-header');
  var categoryList = byId('sort-texts-categories');
  var addButton = byId('sort-texts-add-category');
  var carefulBox = byId('sort-texts-careful');
  var submitButton = byId('sort-texts-submit');
  var stopButton = byId('sort-texts-stop');
  var errorAlert = byId('sort-texts-error');
  var stoppedLine = byId('sort-texts-stopped');
  var unsureBox = byId('sort-texts-unsure');

  var limits = null;          // of GET /api/sort-texts
  var limitsProblem = '';
  var isReadingLimits = false;
  var file = null;            // {name, rows, isTable}: the texts come from it instead of the text box
  var fileSerial = 0;         // a file read before the last choice is dropped
  var texts = [];             // the texts to send, blank ones left out
  var shownJob = null;        // the newest sort_texts job this page knows
  var wasActive = false;
  var isSending = false;
  var problem = '';           // a refused start, or a run that a restart ended
  var shownErrorText = '';
  var table = null;           // {jobId, reply}; the job id is 0 after a restart, which gives the ids again
  var tableProblem = '';
  var refusedTableId = 0;
  var isReadingTable = false;

  function count(number, noun) {
    return number.toLocaleString('en-US') + ' ' + noun + (number === 1 ? '' : 's');
  }

  // Characters as the server counts them: a surrogate pair is one.
  function charCount(text) {
    return text.length - (text.match(/[\uD800-\uDBFF][\uDC00-\uDFFF]/g) || []).length;
  }

  // Also a line of control characters only, which the server calls empty.
  function isBlank(text) {
    return !/[^\s\x00-\x20]/.test(text);
  }

  function isActive() {
    return shownJob !== null && webui.isActiveJob(shownJob);
  }

  // ---------------------------------------------------------------- the texts

  function linesOf(text) {
    return text.split(/\r\n|\r|\n/);
  }

  function hasHeader() {
    return file.isTable && headerBox.checked;
  }

  function columnCells(columnPos, isHeaderLeftOut) {
    return file.rows.slice(isHeaderLeftOut ? 1 : 0).map(function (row) {
      return row[columnPos] || '';
    });
  }

  // The column with the most characters in the first rows: the texts are longer than ids and dates.
  function longestColumn(columnCount) {
    var sums = new Array(columnCount).fill(0);
    file.rows.slice(0, 100).forEach(function (row) {
      row.forEach(function (cell, columnPos) {
        sums[columnPos] += cell.length;
      });
    });
    return sums.indexOf(Math.max.apply(null, sums));
  }

  function renderColumns(chosenPos) {
    columnSelect.replaceChildren.apply(columnSelect, Array.from({ length: file.columnCount }, function (unused, columnPos) {
      var name = headerBox.checked ? (file.rows[0][columnPos] || '').trim() : '';
      return new Option(name || 'Column ' + (columnPos + 1), columnPos);
    }));
    columnSelect.value = chosenPos;
  }

  function fileNote(cells) {
    var emptyCount = cells.length - texts.length;
    var longRowCount = !file.isTable ? 0 : file.rows.filter(function (row) {
      return row.slice(file.rows[0].length).some(function (cell) { return !isBlank(cell); });
    }).length;
    return [
      !emptyCount ? '' : count(emptyCount, file.isTable ? 'row' : 'line') + ' without a text ' +
        (emptyCount === 1 ? 'is' : 'are') + ' left out.',
      !longRowCount ? '' : count(longRowCount, 'row') + (longRowCount === 1 ? ' has' : ' have') +
        ' more columns than the first line, so a text there may be cut. In the file, put quotes around a text that has commas.'
    ].filter(Boolean).join(' ');
  }

  // Reads the texts again after a change of the box, the file or its column.
  function updateTexts() {
    var cells = file ? columnCells(file.isTable ? Number(columnSelect.value) : 0, hasHeader()) : linesOf(typedBox.value);
    texts = cells.filter(function (text) { return !isBlank(text); });
    byId('sort-texts-count').textContent = count(texts.length, 'text');
    byId('sort-texts-typed').hidden = Boolean(file);
    byId('sort-texts-from-file').hidden = !file;
    if (file) {
      byId('sort-texts-file-name').textContent = file.name;
      byId('sort-texts-file-table').hidden = !file.isTable;
      byId('sort-texts-file-note').textContent = fileNote(cells);
      byId('sort-texts-preview').replaceChildren.apply(byId('sort-texts-preview'),
        texts.slice(0, PREVIEW_TEXTS).map(function (text) {
          var item = document.createElement('li');
          item.textContent = text;
          return item;
        }));
    }
    renderForm();
  }

  // Resolves {name, rows, isTable, columnCount}; rejects with the sentence to show.
  function readFile(chosen) {
    if (chosen.size > FILE_MAX_BYTES) {
      return Promise.reject(new Error('This file is larger than 20 MB. Split it into smaller files.'));
    }
    return chosen.arrayBuffer().catch(function () {
      throw new Error('This browser could not read this file. Choose it again.');
    }).then(function (bytes) {
      var isTable = /\.(csv|tsv)$/i.test(chosen.name);
      var text = null;
      try {
        text = new window.TextDecoder('utf-8', { fatal: true }).decode(bytes);
      } catch (decodeError) {
        // The sentence below.
      }
      if (text === null || text.indexOf('\u0000') >= 0) {
        throw new Error('This file is not UTF-8 text. Save it as ' + (isTable ? 'CSV UTF-8' : 'UTF-8 text') + ' and try again.');
      }
      if (isBlank(text)) {
        throw new Error('This file is empty. Choose another file.');
      }
      var rows = isTable ? webui.csvFile.parse(text) : linesOf(text.replace(/(\r\n|\r|\n)$/, '')).map(function (line) { return [line]; });
      if (!rows) {
        throw new Error('A quoted text in this file has no closing quote, so its rows cannot be told apart. Save the file as CSV again.');
      }
      return { name: chosen.name, rows: rows, isTable: isTable,
        columnCount: rows.reduce(function (most, row) { return Math.max(most, row.length); }, 1) };
    });
  }

  function takeFiles(files) {
    var serial = ++fileSerial;
    webui.setAlertText(fileError, '');
    if (files.length !== 1) {
      webui.setAlertText(fileError, files.length ? 'Choose one file at a time.' : '');
      return;
    }
    readFile(files[0]).then(function (read) {
      if (serial !== fileSerial) {
        return;
      }
      file = read;
      if (file.isTable) {
        headerBox.checked = file.rows.length > 1;
        renderColumns(longestColumn(file.columnCount));
      }
      updateTexts();
      webui.announce(file.name + ' has ' + count(texts.length, 'text') + '.');
    }, function (error) {
      if (serial === fileSerial) {
        webui.setAlertText(fileError, error.message);
      }
    });
  }

  // ---------------------------------------------------------------- the categories

  function categoryRows() {
    return Array.from(categoryList.children);
  }

  function readCategories() {
    return categoryRows().map(function (row) {
      return { name: row.querySelector('[data-part="name"]').value.trim(),
        description: row.querySelector('[data-part="description"]').value.trim() };
    });
  }

  function renderCategoryRows() {
    var rows = categoryRows();
    rows.forEach(function (row, rowPos) {
      var number = rowPos + 1;
      row.querySelector('[data-part="name"]').setAttribute('aria-label', 'Name of category ' + number);
      row.querySelector('[data-part="description"]').setAttribute('aria-label', 'Description of category ' + number + ' (optional)');
      var removeButton = row.querySelector('[data-action="remove"]');
      removeButton.setAttribute('aria-label', 'Remove category ' + number);
      // Two rows always stay; hidden and not disabled, because nothing is wrong.
      removeButton.hidden = rows.length <= (limits ? limits.min_categories : 2);
    });
    byId('sort-texts-careful-hint').textContent = 'Reads each text once per category, with the categories in another order each time.' +
      ' Takes about ' + rows.length + ' times as long.';
    webui.setDisabledReason(addButton, 'most', limits && rows.length >= limits.max_categories
      ? 'Up to ' + limits.max_categories + ' categories can be used at once.' : null);
  }

  function addCategory() {
    var row = webui.cloneTemplate('tpl-sort-category');
    row.querySelector('[data-action="remove"]').addEventListener('click', function () {
      var next = row.nextElementSibling || row.previousElementSibling;
      row.remove();
      renderCategoryRows();
      renderForm();
      next.querySelector('[data-part="name"]').focus();
    });
    categoryList.appendChild(row);
    return row;
  }

  function categoriesProblem() {
    var categories = readCategories();
    var seenNames = {};
    for (var categoryPos = 0; categoryPos < categories.length; categoryPos++) {
      var category = categories[categoryPos];
      var number = categoryPos + 1;
      var key = ' ' + category.name.toLowerCase();
      if (!category.name) {
        return 'Category ' + number + ' has no name. Type one' +
          (categories.length > limits.min_categories ? ', or remove the category.' : '.');
      }
      if (charCount(category.name) > limits.max_name_chars) {
        return 'The name of category ' + number + ' is longer than ' + limits.max_name_chars + ' characters. Shorten it.';
      }
      if (seenNames[key]) {
        return 'Two categories have the name "' + category.name + '". Give each category its own name.';
      }
      if (charCount(category.description) > limits.max_description_chars) {
        return 'The description of "' + category.name + '" is longer than ' + limits.max_description_chars + ' characters. Shorten it.';
      }
      seenNames[key] = true;
    }
    return '';
  }

  // ---------------------------------------------------------------- the button

  function textsProblem() {
    if (!texts.length) {
      return file ? 'This column has no texts. Choose another column or file.' : 'Enter the texts first.';
    }
    if (texts.length > limits.max_texts) {
      return 'Up to ' + limits.max_texts.toLocaleString('en-US') + ' texts can be sorted at once. This list has ' +
        texts.length.toLocaleString('en-US') + '.';
    }
    var totalChars = 0;
    for (var textPos = 0; textPos < texts.length; textPos++) {
      var chars = charCount(texts[textPos]);
      if (chars > limits.max_text_chars) {
        return 'Text ' + (textPos + 1) + ' ("' + Array.from(texts[textPos].trim().slice(0, 60)).slice(0, 30).join('') +
          '…") is longer than ' + limits.max_text_chars.toLocaleString('en-US') + ' characters. Shorten it.';
      }
      totalChars += chars;
    }
    return totalChars <= limits.max_total_chars ? '' : 'The texts are too long together: they have ' +
      totalChars.toLocaleString('en-US') + ' characters, and up to ' + limits.max_total_chars.toLocaleString('en-US') +
      ' can be sorted at once. Sort them in smaller lists.';
  }

  function modelProblem() {
    var store = webui.checkpoints;
    if (!store.reply) {
      return 'Reading the list of models…';
    }
    return store.selected('chat') ? '' : store.availability('chat').state === 'downloading'
      ? 'Sort texts turns on when the download finishes.' : 'Download a chat model first.';
  }

  function renderForm() {
    webui.setDisabledReason(submitButton, 'form', modelProblem() ||
      (limits ? textsProblem() || categoriesProblem() : limitsProblem || 'Reading the limits…'));
  }

  function readLimits() {
    if (limits || isReadingLimits) {
      return;
    }
    isReadingLimits = true;
    webui.api.get(PATH).then(function (reply) {
      limits = reply.limits;
      limitsProblem = '';
    }, function (error) {
      limitsProblem = error.message;
    }).then(function () {
      isReadingLimits = false;
      renderCategoryRows();
      renderForm();
    });
  }

  function requestBody(entry) {
    return { model: entry.id, careful: carefulBox.checked, texts: texts, categories: readCategories().map(function (category) {
      return category.description ? category : { name: category.name };
    }) };
  }

  function submit() {
    var entry = webui.checkpoints.selected('chat');
    if (submitButton.disabled || isSending || isActive()) {
      return;
    }
    isSending = true;
    webui.checkpoints.confirmMemory(entry).then(function (isAccepted) {
      if (!isAccepted) {
        return null;
      }
      problem = '';
      webui.setDisabledReason(submitButton, 'sending', true);
      return webui.api.post(PATH, requestBody(entry)).then(function (reply) {
        webui.checkpoints.noteUsed('chat', entry.id);
        shownJob = reply.job || shownJob;
      });
    }).catch(function (error) {
      problem = error.message;
    }).then(function () {
      isSending = false;
      webui.setDisabledReason(submitButton, 'sending', null);
      render();
      if (isActive()) {
        stopButton.focus({ preventScroll: true });
        byId('sort-texts-progress').scrollIntoView({ block: 'nearest' });
      } else if (problem) {
        errorAlert.scrollIntoView({ block: 'nearest' });
      }
      webui.jobs.refresh().catch(function () {});
    });
  }

  // ---------------------------------------------------------------- the table

  function isUnsure(row) {
    return row.confidence === null || row.confidence < UNSURE_BELOW;
  }

  // Rounded down, so that a row below 50% never reads 50%. The server sends four decimals.
  function percentOf(row) {
    return Math.floor(Math.round(row.confidence * 10000) / 100);
  }

  function categoryText(row) {
    return row.category === null ? TOO_LONG_TEXT : table.reply.categories[row.category];
  }

  function tableRow(row) {
    var element = document.createElement('tr');
    [row.text, categoryText(row), row.confidence === null ? '–' : percentOf(row) + '%'].forEach(function (text) {
      var cell = document.createElement('td');
      cell.textContent = text;
      element.appendChild(cell);
    });
    element.lastChild.className = 'text-end';
    element.classList.toggle('is-unsure', isUnsure(row));
    return element;
  }

  function showTable() {
    var reply = table.reply;
    var body = byId('sort-texts-rows');
    var unsureCount = reply.rows.filter(isUnsure).length;
    byId('sort-texts-result-detail').textContent = [
      (reply.rows.length < reply.text_count ? reply.rows.length.toLocaleString('en-US') + ' of ' : '') +
        count(reply.text_count, 'text'),
      reply.model.name, reply.careful ? 'more careful' : ''
    ].filter(Boolean).join(' · ');
    byId('sort-texts-unsure-count').textContent = unsureCount.toLocaleString('en-US') + ' of ' +
      reply.rows.length.toLocaleString('en-US');
    body.replaceChildren.apply(body, reply.rows.map(tableRow));
    body.closest('.classifiers-table-box').scrollTop = 0;
    byId('sort-texts-keep-note').textContent = KEEP_NOTE;
    filterRows();
  }

  function filterRows() {
    var hasUnsure = table.reply.rows.some(isUnsure);
    byId('sort-texts-rows').classList.toggle('is-unsure-only', unsureBox.checked);
    byId('sort-texts-no-unsure').hidden = !unsureBox.checked || hasUnsure;
  }

  function saveCsv() {
    webui.csvFile.save(['Text,Category,Confidence (%),Unsure'].concat(table.reply.rows.map(function (row) {
      return [csvText(row.text), csvText(categoryText(row)), row.confidence === null ? '' : percentOf(row),
        isUnsure(row) ? 'Yes' : 'No'].join(',');
    })), 'sorted-texts.csv');
  }

  // Reads the rows of the newest ended job that has some, once.
  function readTable() {
    var job = webui.jobs.jobs.filter(function (listed) {
      return listed.kind === 'sort_texts' && !webui.isActiveJob(listed) && listed.result && listed.result.row_count > 0;
    })[0];
    if (screen.hidden || !job || isReadingTable || job.id <= (table ? table.jobId : 0) || job.id === refusedTableId) {
      return;
    }
    isReadingTable = true;
    webui.api.get(PATH + '/' + job.id).then(function (reply) {
      // After a restart the id is another job's.
      if (webui.jobs.find(job.id) !== null) {
        table = { jobId: job.id, reply: reply };
        tableProblem = '';
        unsureBox.checked = false;
        showTable();
      }
    }, function (error) {
      // Without contact the next update of the jobs asks again.
      if (!error.isConnectionError) {
        refusedTableId = job.id;
        tableProblem = error.message;
      }
    }).then(function () {
      isReadingTable = false;
      render();
    });
  }

  // ---------------------------------------------------------------- the screen

  function newestJob() {
    var listed = webui.jobs.jobs.filter(function (job) { return job.kind === 'sort_texts'; })[0];
    // A list read before the start was answered does not have the new job yet.
    return listed && (!shownJob || listed.id >= shownJob.id) ? listed : shownJob;
  }

  function stoppedText(job) {
    return 'Stopped after ' + job.result.row_count.toLocaleString('en-US') + ' of ' + count(job.result.text_count, 'text') + '.';
  }

  function renderProgress(job) {
    var isLoading = job.state === 'running' && job.result.stage !== 'generating';
    webui.setTextIfChanged(byId('sort-texts-progress-text'), job.cancel_requested ? 'Stopping…'
      : isLoading ? 'Loading ' + job.result.checkpoint.name : webui.jobProgressText(job));
    webui.setTextIfChanged(byId('sort-texts-progress-eta'), job.cancel_requested || isLoading ? '' : webui.jobEtaText(job));
    webui.setProgress(byId('sort-texts-progress-bar'), job.state === 'queued' || isLoading ? null : job.fraction);
  }

  function renderError() {
    var stopError = shownJob && webui.jobs.stopErrors[shownJob.id];
    var failure = problem || (shownJob && shownJob.state === 'failed' ? shownJob.error || webui.api.INTERNAL_ERROR_TEXT : '');
    var text = stopError ? webui.jobStopErrorText(shownJob, stopError)
      : failure ? 'The texts were not ' + (shownJob && !problem && shownJob.result.row_count ? 'all ' : '') + 'sorted. ' + failure
        : tableProblem;
    if (shownErrorText !== text) {
      shownErrorText = text;
      errorAlert.hidden = !text;
      webui.setAlertText(byId('sort-texts-error-text'), text);
    }
  }

  function announceEnd(job) {
    if (job.state === 'done') {
      webui.announce(count(job.result.text_count, 'text') + ' sorted.');
    } else if (job.state === 'cancelled') {
      webui.announce(stoppedText(job));
    } else if (screen.hidden) {
      // The alert of a hidden screen is not spoken.
      webui.announce('The texts were not sorted. ' + job.error);
    }
  }

  function render() {
    var job = newestJob();
    if (job && !(shownJob && shownJob.id === job.id)) {
      // A start whose answer was lost still made this job.
      problem = '';
    }
    shownJob = job;
    var isRunning = isActive();
    var hasEnded = wasActive && !isRunning;
    var focused = document.activeElement;
    wasActive = isRunning;
    webui.setScreenState(screen, isRunning ? 'generating' : 'ready');
    if (isRunning) {
      webui.jobs.follow(job.id);
      renderProgress(job);
    } else {
      readTable();
    }
    renderError();
    stoppedLine.hidden = isRunning || !job || job.state !== 'cancelled' || Boolean(problem);
    stoppedLine.textContent = stoppedLine.hidden ? '' : stoppedText(job);
    byId('sort-texts-result-body').hidden = !table;
    byId('sort-texts-empty').hidden = Boolean(table) || !stoppedLine.hidden || Boolean(shownErrorText);
    // An older table stays when a newer job made no row.
    byId('sort-texts-result-heading').textContent = table && job && table.jobId !== job.id ? 'Sorted texts from before' : 'Sorted texts';
    // The focused button gives its place to the other one.
    if (!screen.hidden && (focused === stopButton || focused === submitButton)) {
      var successor = isRunning ? stopButton : submitButton.disabled ? byId('sort-texts-heading') : submitButton;
      successor.focus({ preventScroll: true });
    }
    if (hasEnded && job) {
      announceEnd(job);
    }
  }

  // The rows on the page are the only ones left.
  function onRestart() {
    problem = isActive() ? LOST_TEXT : '';
    shownJob = null;
    refusedTableId = 0;
    tableProblem = '';
    wasActive = false;
    if (table) {
      table.jobId = 0;
      byId('sort-texts-keep-note').textContent = ONLY_HERE_NOTE;
    }
    render();
  }

  function renderModels() {
    var store = webui.checkpoints;
    byId('sort-texts-no-model').hidden = !store.reply || store.onDisk('chat').length > 0;
    renderForm();
  }

  function onShown() {
    if (!screen.hidden) {
      readLimits();
      readTable();
    }
  }

  byId('sort-texts-form').addEventListener('submit', function (event) {
    event.preventDefault();
    submit();
  });
  typedBox.addEventListener('input', updateTexts);
  fileButton.addEventListener('click', function () {
    fileInput.click();
  });
  fileInput.addEventListener('change', function () {
    takeFiles(Array.from(fileInput.files));
    // The same file can be chosen again after a correction.
    fileInput.value = '';
  });
  webui.fileChoice.wireFileDrop(screen, byId('sort-texts-source'), function () {
    return !screen.hidden;
  }, function (event) {
    takeFiles(Array.from(event.dataTransfer.files));
  });
  byId('sort-texts-type').addEventListener('click', function () {
    fileSerial++;
    file = null;
    webui.setAlertText(fileError, '');
    updateTexts();
    typedBox.focus();
  });
  columnSelect.addEventListener('change', updateTexts);
  headerBox.addEventListener('change', function () {
    renderColumns(columnSelect.value);
    updateTexts();
  });
  categoryList.addEventListener('input', renderForm);
  // Enter in a name must not start the sorting.
  categoryList.addEventListener('keydown', function (event) {
    if (event.key === 'Enter' && event.target.tagName === 'INPUT') {
      event.preventDefault();
    }
  });
  addButton.addEventListener('click', function () {
    var row = addCategory();
    renderCategoryRows();
    renderForm();
    row.querySelector('[data-part="name"]').focus();
  });
  stopButton.addEventListener('click', function () {
    if (isActive() && !shownJob.cancel_requested) {
      // The jobs store keeps the reason of a failed Stop; renderError shows it.
      webui.jobs.cancel(shownJob.id).catch(function () {});
    }
  });
  unsureBox.addEventListener('change', filterRows);
  byId('sort-texts-save').addEventListener('click', saveCsv);

  addCategory();
  addCategory();
  renderCategoryRows();
  updateTexts();
  webui.jobs.subscribe(render);
  webui.checkpoints.subscribe(renderModels);
  webui.connection.subscribe(function (isLost) {
    if (!isLost) {
      onShown();
    }
  });
  document.addEventListener('webui:server-restart', onRestart);
  document.addEventListener('webui:route', onShown);
  onShown();
})();
