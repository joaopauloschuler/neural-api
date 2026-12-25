/*
 * classify-batch.js -- 2 to 50 pictures in the Classify view (classifiers-classify.js): the table that
 * takes the place of the single picture's layout, and the run that reads, uploads and classifies the
 * pictures one after another with POST /api/classify. A sample of a dataset's held-out pictures (View
 * pictures) is compared with the dataset's classes. A thumbnail in a Done row opens a dialog with the
 * larger picture and its classes. "Add to a dataset…" puts the ticked pictures into a dataset with the
 * model's classes (dataset-add.js). See docs/CLIENT.md "Classifiers".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var pictures = webui.imageChoice;
  var csvText = webui.csvFile.quotedText;

  var MAX_PICTURES = 50;
  var MAX_MIX_UPS = 3;
  var TASK = 'classify';
  // {startedMs, ids}: the jobs of the last run and the start of the program that numbered them.
  var JOBS_KEY = 'webui.classify.batchJobs.v1';
  var STATUS_TEXT = { waiting: 'Waiting', sending: 'Sending', classifying: 'Classifying', done: 'Done',
    failed: 'Failed', stopped: 'Stopped' };
  var DATASET_READ_ERROR = 'This picture could not be read from the dataset.';
  var NO_DATASET_TEXT = 'No dataset here has the same classes and picture size as this model.';
  var LOST_CONTACT_REASON = 'The program does not answer now. Wait until this page has contact with it again.';

  // config: modelId() (the view's model), busyText() (why the single picture's screen cannot give way, or ''),
  // onOpen() (it gives way), probabilityText(probability), closeText(categories),
  // renderClasses(list, output) and classCountText(output) (a result's classes, as the single layout shows them),
  // classNamesOf(modelId) (every class of the model, null before its details are here).
  function createClassifyBatch(config) {
    var panel = byId('classify-batch');
    var singleLayout = byId('classify-single');
    var submitButton = byId('classify-batch-submit');
    var stopButton = byId('classify-batch-stop');
    var chooseButton = byId('classify-batch-choose');
    var closeButton = byId('classify-batch-close');
    var saveButton = byId('classify-batch-save');
    var disagreementsButton = byId('classify-batch-disagreements');
    // {file, name, thumbnailUrl, status, className, probability, isClose, output, error, element} per picture, in
    // the order chosen; className, probability and output are set when status is 'done', error when it is
    // 'failed'. A picture of a sample also has url (fetched as file at its turn), datasetClass and, when 'done',
    // agreement: 'Yes', 'No' or '' when the model does not have datasetClass. A picture of the user has rightClass
    // (the model's answer until isClassSet), isTicked and isAdded (to a dataset).
    var rows = [];
    var isSample = false;
    // {modelId, modelName, classNames, limits, isStopping, endText, jobId, interrupt, upload} from Start to the end.
    var run = null;
    var firstModel = null;    // {id, name}: the model of the last run, so of every Done row; null before the first run
    var keptJobs = readKeptJobs();
    var isRefusalForBusy = false;
    var addPanel = byId('classify-add');
    var addButton = byId('classify-batch-add');
    var addSelect = byId('classify-add-dataset');
    var addSubmit = byId('classify-add-submit');
    var addClassNames = null;   // the model's classes while the ticks show, else null
    var addSerial = 0;          // a new number for each opening and closing of the panel
    var adder = webui.createDatasetAdd(byId('classify-add-run'), { hasDatasetName: true, onAdded: onPictureAdded,
      onEnd: onAddEnd });

    // ---------------------------------------------------------------- the jobs of a run

    function readKeptJobs() {
      try {
        var kept = JSON.parse(window.sessionStorage.getItem(JOBS_KEY) || 'null');
        return kept && Array.isArray(kept.ids) ? kept : { startedMs: null, ids: [] };
      } catch (storageError) {
        return { startedMs: null, ids: [] };
      }
    }

    function keepJobs(ids) {
      keptJobs = { startedMs: webui.system && webui.system.started_ms, ids: ids };
      try {
        if (ids.length) {
          window.sessionStorage.setItem(JOBS_KEY, JSON.stringify(keptJobs));
        } else {
          window.sessionStorage.removeItem(JOBS_KEY);
        }
      } catch (storageError) {
        // Without the record, the single screen follows a run's last job after a reload.
      }
    }

    // Adds a job to the kept ones, unless those are of another run of the program.
    function keepJob(jobId) {
      var isSameProgram = keptJobs.startedMs === (webui.system && webui.system.started_ms);
      keepJobs((isSameProgram ? keptJobs.ids : []).concat(jobId));
    }

    // Another run of the program numbers its jobs from 1 again.
    function isBatchJob(jobId) {
      return keptJobs.ids.indexOf(jobId) >= 0 &&
        (!webui.system || keptJobs.startedMs === null || keptJobs.startedMs === webui.system.started_ms);
    }

    // ---------------------------------------------------------------- the panel

    function isEnded(row) {
      return row.status === 'done' || row.status === 'failed' || row.status === 'stopped';
    }

    function isLeft(row) {
      return row.status !== 'done';
    }

    function renderRow(row) {
      row.element.setAttribute('data-status', row.status);
      webui.fillFields(row.element, {
        name: row.name,
        status: STATUS_TEXT[row.status],
        'dataset-class': row.datasetClass,
        'class': row.className,
        probability: row.status === 'done' ? config.probabilityText(row.probability) : '',
        note: row.error || [comparisonNote(row), row.isClose ? 'Close call' : ''].filter(Boolean).join(' · ')
      });
      var isDone = row.status === 'done';
      thumbnailButton(row).hidden = !isDone;
      if (isDone) {
        webui.field(row.element, 'thumbnail').src = row.thumbnailUrl;
      }
      renderRightClass(row);
    }

    function thumbnailButton(row) {
      return row.element.querySelector('[data-action="show"]');
    }

    function comparisonNote(row) {
      if (!isSample || row.status !== 'done') {
        return '';
      }
      return row.agreement === 'No' ? 'Disagrees' : row.agreement ? '' : 'The model does not have this class';
    }

    function setStatus(row, status) {
      row.status = status;
      renderRow(row);
      if (isEnded(row)) {
        // A picture left is sent from its file again; one of a dataset is fetched again.
        if (!isLeft(row) || row.url) {
          row.file = null;
        }
        renderProgress('');
        detail.refresh();
      }
    }

    // "7 of 30", and what the current picture waits for.
    function renderProgress(detail) {
      var endedCount = rows.filter(isEnded).length;
      webui.setTextIfChanged(byId('classify-batch-progress-text'), endedCount + ' of ' + rows.length);
      webui.setTextIfChanged(byId('classify-batch-progress-detail'), run && run.isStopping ? 'Stopping…' : detail);
      webui.setProgress(byId('classify-batch-progress-bar'), endedCount / rows.length);
    }

    function renderJob(job) {
      var isLoading = job.result && job.result.stage === 'loading';
      renderProgress(job.state === 'queued' ? webui.jobProgressText(job)
        : isLoading ? 'Loading ' + run.modelName : '');
    }

    // The parts for pictures chosen (no run yet), running, or ended.
    function renderState() {
      var hasStarted = rows.some(isEnded);
      submitButton.hidden = Boolean(run) || !rows.some(isLeft);
      renderSubmit();
      byId('classify-batch-shrink-note').hidden = Boolean(run) || hasStarted;
      stopButton.hidden = !run;
      byId('classify-batch-progress').hidden = !run;
      chooseButton.hidden = Boolean(run);
      closeButton.hidden = Boolean(run);
      saveButton.hidden = Boolean(run) || !hasStarted;
      addButton.hidden = Boolean(run) || isSample || rows.every(isLeft);
      byId('classify-batch-counts').hidden = Boolean(run) || !hasStarted;
      byId('classify-batch-filter').hidden = Boolean(run) || !rows.some(isDisagreement);
    }

    // "Classify 30 pictures", or after a run "Classify the 22 pictures left"; and why it cannot be pressed.
    function renderSubmit() {
      var leftCount = rows.filter(isLeft).length;
      var hadFocus = document.activeElement === submitButton;
      webui.setTextIfChanged(webui.field(submitButton, 'label'), !firstModel ? 'Classify ' + rows.length + ' pictures'
        : leftCount === 1 ? 'Classify the picture left' : 'Classify the ' + leftCount + ' pictures left');
      webui.setDisabledReason(submitButton, 'contact',
        !submitButton.hidden && webui.connection.isLost() ? LOST_CONTACT_REASON : null);
      webui.setDisabledReason(submitButton, 'model', submitButton.hidden ? null : otherModelText());
      if (hadFocus && submitButton.disabled && !run) {
        chooseButton.focus();
      }
    }

    // The table, its CSV file and the agreement are of one model: why the model shown now cannot go on, or ''.
    function otherModelText() {
      var modelId = config.modelId();
      var hasDone = rows.some(function (row) {
        return !isLeft(row);
      });
      return hasDone && modelId && modelId !== firstModel.id ? 'The other pictures were classified with ' +
        firstModel.name + '. Choose that model again to classify the rest, or choose the pictures again.' : '';
    }

    function focusSubmit() {
      (submitButton.hidden || submitButton.disabled ? chooseButton : submitButton).focus();
    }

    function isDisagreement(row) {
      return row.agreement === 'No';
    }

    // Disagreements only: hides the other rows and says how many are left.
    function showDisagreementsOnly(isOn) {
      rows.forEach(function (row) {
        row.element.hidden = isOn && !isDisagreement(row);
      });
      disagreementsButton.setAttribute('aria-pressed', String(isOn));
      webui.setTextIfChanged(byId('classify-batch-shown'),
        isOn ? rows.filter(isDisagreement).length + ' of ' + rows.length + ' pictures shown' : '');
    }

    // A line of the panel that shows only while it has a text.
    function showLine(id, text) {
      webui.setTextIfChanged(byId(id), text);
      byId(id).hidden = !text;
    }

    function showError(text) {
      byId('classify-batch-error').hidden = !text;
      webui.setTextIfChanged(byId('classify-batch-error-text'), text);
    }

    // Beside whichever layout shows; '' clears it.
    function showRefusal(text, isForBusy) {
      isRefusalForBusy = Boolean(isForBusy);
      webui.setAlertText(byId('classify-batch-refusal'), text);
    }

    function hasFocusIn(element) {
      return element.contains(document.activeElement) || document.activeElement === document.body;
    }

    // sampleText: the line above the table of a sample, '' for the user's own pictures.
    function open(pictureItems, sampleText) {
      detail.close();
      closeAdd();
      var hadFocus = hasFocusIn(singleLayout) || hasFocusIn(panel);
      config.onOpen();
      var list = byId('classify-batch-rows');
      list.textContent = '';
      isSample = sampleText !== '';
      byId('classify-batch-dataset-class').hidden = !isSample;
      firstModel = null;
      rows = pictureItems.map(function (item) {
        var row = Object.assign({ file: null, url: '', datasetClass: '', thumbnailUrl: '', status: 'waiting',
          className: '', probability: null, isClose: false, output: null, agreement: '', error: '',
          rightClass: '', isClassSet: false, isTicked: false, isAdded: false,
          element: webui.cloneTemplate('tpl-classify-batch-row') }, item);
        webui.field(row.element, 'dataset-class').hidden = !isSample;
        thumbnailButton(row).setAttribute('aria-label', 'Show ' + row.name + ' and its classes');
        thumbnailButton(row).addEventListener('click', function () {
          detail.open(row);
        });
        wireRightClass(row);
        renderRow(row);
        list.appendChild(row.element);
        return row;
      });
      byId('classify-batch-table-box').scrollTop = 0;
      webui.setTextIfChanged(byId('classify-batch-heading'), rows.length + ' pictures');
      showLine('classify-batch-sample', sampleText);
      byId('classify-batch-model').hidden = true;
      showLine('classify-batch-summary', '');
      showLine('classify-batch-agreement', '');
      showLine('classify-batch-mix-ups', '');
      showDisagreementsOnly(false);
      showError('');
      renderState();
      singleLayout.hidden = true;
      panel.hidden = false;
      webui.announce(rows.length + ' pictures chosen.');
      if (hadFocus) {
        focusSubmit();
      }
    }

    // The single picture's layout comes back; the focus is the caller's.
    function close() {
      detail.close();
      closeAdd();
      showRefusal('');
      showDisagreementsOnly(false);
      rows = [];
      firstModel = null;
      panel.hidden = true;
      singleLayout.hidden = false;
    }

    // The files of one choice, drop or paste: true when they are taken or refused here;
    // one file is left to the single picture's screen.
    function takeFiles(files) {
      if (refusalText()) {
        showRefusal(refusalText());
        return true;
      }
      if (files.length === 1) {
        detail.close();
        var hadFocus = panel.contains(document.activeElement);
        close();
        if (hadFocus) {
          // The file choice moves the focus on from its own button.
          byId('classify-choose').focus();
        }
        return false;
      }
      if (files.length > MAX_PICTURES) {
        showRefusal('Choose up to ' + MAX_PICTURES + ' pictures at once. You chose ' + files.length + '.');
        return true;
      }
      var busyText = config.busyText();
      showRefusal(busyText, true);
      if (!busyText) {
        open(files.map(function (file, filePos) {
          return { file: file, name: webui.fileChoice.displayName(file.name) || 'Picture ' + (filePos + 1) };
        }), '');
      }
      return true;
    }

    // The pictures of a dataset {text, pictures: [{url, name, className}]} in the table; returns '', or why not.
    function openSample(sample) {
      if (refusalText()) {
        return refusalText();
      }
      if (config.busyText()) {
        return 'Wait until the current picture is classified, or press Stop in Classify.';
      }
      showRefusal('');
      open(sample.pictures.map(function (picture) {
        return { url: picture.url, name: picture.name, datasetClass: picture.className };
      }), sample.text);
      return '';
    }

    // Why no picture can be taken now, or ''.
    function refusalText() {
      return run ? 'Wait until the ' + rows.length + ' pictures are classified, or press Stop in Classify.'
        : adder.isRunning() ? 'Wait until the pictures are added to the dataset, or press Stop in Classify.' : '';
    }

    // ---------------------------------------------------------------- adding pictures to a dataset

    // The class the user checked, or ''.
    function checkedClass(row) {
      return row.isTicked || row.isClassSet || row.isAdded ? row.rightClass : '';
    }

    function wireRightClass(row) {
      var tick = webui.field(row.element, 'add');
      var select = webui.field(row.element, 'right-class');
      tick.setAttribute('aria-label', 'Add ' + row.name);
      select.setAttribute('aria-label', 'Right class of ' + row.name);
      tick.addEventListener('change', function () {
        row.isTicked = tick.checked;
        renderAdd();
      });
      select.addEventListener('change', function () {
        row.rightClass = select.value;
        row.isClassSet = row.isTicked = tick.checked = true;
        renderAdd();
      });
    }

    function renderRightClass(row) {
      var isShown = addClassNames !== null && row.status === 'done';
      var select = webui.field(row.element, 'right-class');
      webui.field(row.element, 'right-class-cell').hidden = addClassNames === null;
      webui.field(row.element, 'right-class-choice').hidden = !isShown || row.isAdded;
      webui.setTextIfChanged(webui.field(row.element, 'added'), isShown && row.isAdded ? 'Added · ' + row.rightClass : '');
      if (isShown && !row.isAdded) {
        if (!select.options.length) {
          select.replaceChildren.apply(select, addClassNames.map(function (className) {
            return new Option(className, className);
          }));
        }
        row.rightClass = row.rightClass || row.className;
        select.value = row.rightClass;
        webui.field(row.element, 'add').checked = row.isTicked;
      }
    }

    function tickedRows() {
      return rows.filter(function (row) {
        return row.isTicked && !row.isAdded;
      });
    }

    function renderAdd() {
      var count = tickedRows().length;
      var isAdding = adder.isRunning();
      byId('classify-batch-right-class').hidden = addClassNames === null;
      addButton.setAttribute('aria-expanded', String(!addPanel.hidden));
      rows.forEach(renderRightClass);
      byId('classify-add-inputs').disabled = isAdding;
      byId('classify-batch-rows').querySelectorAll('[data-field="add"], [data-field="right-class"]')
        .forEach(function (control) {
          control.disabled = isAdding;
        });
      webui.setTextIfChanged(addSubmit, count ? 'Add ' + webui.classifiers.count(count, 'picture') : 'Add pictures');
      webui.setDisabledReason(addSubmit, 'ticks', isAdding ? true : count ? '' : 'Tick the pictures to add first.');
      [submitButton, chooseButton, closeButton, addButton].forEach(function (button) {
        webui.setDisabledReason(button, 'adding', isAdding || null);
      });
    }

    function closeAdd() {
      addSerial++;
      addClassNames = null;
      addPanel.hidden = true;
      byId('classify-add-train').hidden = true;
      adder.clear();
      renderAdd();
    }

    function showAddText(text) {
      webui.setTextIfChanged(byId('classify-add-text'), text);
      byId('classify-add-text').hidden = !text;
    }

    // The datasets here that this model can train on: they have its classes in its order and its picture size.
    async function readDatasets(modelId) {
      try {
        var reply = await webui.api.get('/api/classifier-training?start_from=' + encodeURIComponent(modelId));
      } catch (error) {
        if (error.code === 'start_from_not_classifier') {
          return [];
        }
        throw error;
      }
      await webui.classifiers.refreshList();
      return reply.datasets.filter(function (dataset) {
        var listed = webui.classifiers.listedDataset(dataset.id);
        return listed && !listed.external;
      });
    }

    async function readClassNames(modelId) {
      if (!config.classNamesOf(modelId)) {
        await webui.checkpoints.fetchDetails(modelId);
      }
      return config.classNamesOf(modelId);
    }

    async function openAdd() {
      closeAdd();
      var serial = addSerial;
      var datasets = [];
      var classNames = null;
      var text = '';
      addPanel.hidden = false;
      byId('classify-add-inputs').hidden = true;
      addButton.setAttribute('aria-expanded', 'true');
      showAddText('Looking for datasets with the classes of this model…');
      try {
        datasets = await readDatasets(firstModel.id);
        classNames = datasets.length ? await readClassNames(firstModel.id) : [];
        text = !datasets.length ? NO_DATASET_TEXT
          : classNames ? '' : 'WebUI could not read the classes of this model. Reload the page, then try again.';
      } catch (error) {
        text = webui.classifiers.failureText(error);
      }
      if (serial !== addSerial) {
        return;
      }
      showAddText(text);
      if (text) {
        webui.announce(text);
        return;
      }
      addClassNames = classNames;
      addSelect.replaceChildren.apply(addSelect, datasets.map(function (dataset) {
        return new Option(dataset.name + (dataset.is_trained_on ? ' (trained this model)' : ''), dataset.id);
      }));
      byId('classify-add-inputs').hidden = false;
      renderAdd();
      if (document.activeElement === addButton) {
        addSelect.focus();
      }
    }

    function onPictureAdded(picture) {
      picture.row.isAdded = true;
      renderRightClass(picture.row);
    }

    function onAddEnd(result) {
      byId('classify-add-train').hidden = !result.addedCount ||
        Boolean(result.error && result.error.code === 'dataset_not_found');
      byId('classify-add-train').onclick = function () {
        webui.classifierTraining.trainMore(firstModel.id, result.datasetId);
      };
      showRefusal('');
      renderAdd();
    }

    function startAdd(event) {
      event.preventDefault();
      if (addSubmit.disabled) {
        return;
      }
      byId('classify-add-train').hidden = true;
      adder.start(addSelect.value, 'auto', tickedRows().map(function (row) {
        return { row: row, name: row.name, url: row.output.url, classIndex: addClassNames.indexOf(row.rightClass) };
      }));
      renderAdd();
    }

    // ---------------------------------------------------------------- one picture

    // The dialog with the larger picture and the classes of a Done row; Previous and Next follow the visible ones.
    function createDetail() {
      var element = byId('classify-picture-dialog');
      var pictureBox = byId('classify-picture-box');
      var previousButton = byId('classify-picture-previous');
      var nextButton = byId('classify-picture-next');
      var shownRow = null;   // the row shown; null while the dialog is closed
      var closedRow = null;  // the row shown last, whose thumbnail gets the focus
      var modal = pictures.createPictureModal(element, function () {
        return thumbnailButton(closedRow);
      });

      function visibleDoneRows() {
        return rows.filter(function (row) {
          return row.status === 'done' && !row.element.hidden;
        });
      }

      // "3 of 29 classified pictures", or "3 of 7 disagreements" with the filter on.
      function positionText() {
        var doneRows = visibleDoneRows();
        var isFiltered = disagreementsButton.getAttribute('aria-pressed') === 'true';
        return doneRows.indexOf(shownRow) + 1 + ' of ' + (isFiltered
          ? webui.classifiers.count(doneRows.length, 'disagreement')
          : webui.classifiers.count(doneRows.length, 'classified picture'));
      }

      // A disabled button loses the focus: it goes to the other button, else to Close.
      function refresh() {
        if (!shownRow) {
          return;
        }
        var doneRows = visibleDoneRows();
        var rowPos = doneRows.indexOf(shownRow);
        var focused = document.activeElement;
        webui.setTextIfChanged(byId('classify-picture-position'), positionText());
        previousButton.disabled = rowPos === 0;
        nextButton.disabled = rowPos === doneRows.length - 1;
        if ((focused === previousButton || focused === nextButton) && focused.disabled) {
          var other = focused === nextButton ? previousButton : nextButton;
          (other.disabled ? byId('classify-picture-close') : other).focus();
        }
      }

      // A new <img> for each picture, so a late error of the one before changes nothing.
      function renderPicture(row) {
        var image = document.createElement('img');
        var failure = byId('classify-picture-failure');
        image.alt = 'Classified picture: ' + row.name;
        image.addEventListener('error', function () {
          if (image.parentNode) {
            image.remove();
            failure.hidden = false;
          }
        });
        removePicture();
        pictureBox.insertBefore(image, failure);
        image.src = row.output.url;
      }

      function removePicture() {
        byId('classify-picture-failure').hidden = true;
        pictureBox.querySelectorAll('img').forEach(function (image) {
          image.remove();
        });
      }

      // The table behind the dialog follows, so the thumbnail that gets the focus is in view.
      function show(row) {
        shownRow = row;
        closedRow = row;
        byId('classify-picture-title').textContent = row.name;
        renderPicture(row);
        showLine('classify-picture-dataset-class', isSample
          ? ['Dataset class: ' + row.datasetClass, comparisonNote(row)].filter(Boolean).join(' · ') : '');
        config.renderClasses(byId('classify-picture-classes'), row.output);
        byId('classify-picture-class-count').textContent = config.classCountText(row.output);
        showLine('classify-picture-close-call', config.closeText(row.output.info.categories));
        refresh();
        row.element.scrollIntoView({ block: 'nearest' });
      }

      // step -1 or 1: the visible Done row before or after the one shown.
      function move(step) {
        var doneRows = visibleDoneRows();
        show(doneRows[doneRows.indexOf(shownRow) + step]);
        byId('classify-picture-spoken').textContent = shownRow.name + '. Most likely: ' + shownRow.className + ', ' +
          config.probabilityText(shownRow.probability) + '. ' + positionText() + '.';
      }

      previousButton.addEventListener('click', function () {
        move(-1);
      });
      nextButton.addEventListener('click', function () {
        move(1);
      });
      element.addEventListener('hidden.bs.modal', function () {
        shownRow = null;
        removePicture();
      });

      return {
        open: function (row) {
          byId('classify-picture-spoken').textContent = '';
          show(row);
          modal.show();
        },
        close: function () {
          modal.hide();
        },
        refresh: refresh
      };
    }

    var detail = createDetail();

    // ---------------------------------------------------------------- the run

    function isEnding(ownRun) {
      return ownRun.isStopping || ownRun.endText !== '';
    }

    // Ends the run with one sentence instead of a failure on every picture left.
    function endRun(text) {
      if (!run || run.endText) {
        return;
      }
      run.endText = text;
      run.upload.abort();
      if (run.interrupt) {
        run.interrupt(new Error(text));
      }
    }

    // The file of a sample's picture. A program that does not answer rejects with its connection error.
    async function fetchPicture(ownRun, row) {
      try {
        return await webui.fileChoice.fetchFile(row.url, row.name, ownRun.upload.signal);
      } catch (error) {
        if (!isEnding(ownRun)) {
          await webui.refreshSystem();
        }
        throw new Error(DATASET_READ_ERROR);
      }
    }

    // The bytes to send, a picture above the pixel limits made smaller; the row gets its thumbnail.
    async function preparePicture(row, limits) {
      var picture = null;
      try {
        picture = await pictures.readPicture(row.file);
      } catch (error) {
        throw new Error(row.url ? DATASET_READ_ERROR : pictures.unreadableText(row.name));
      }
      var bitmap = picture.bitmap;
      try {
        row.thumbnailUrl = pictures.thumbnailUrl(bitmap);
        return await pictures.blobWithinLimits(row.file, picture, limits);
      } finally {
        bitmap.close();
      }
    }

    // A promise of the ended job; endRun rejects it.
    function followToEnd(ownRun, jobId) {
      var watcher = null;
      return new Promise(function (resolve, reject) {
        ownRun.interrupt = reject;
        watcher = webui.watchJob(jobId, {
          onUpdate: renderJob,
          onFinish: resolve,
          onError: function (error) {
            // A restarted program does not know the job: its webui:server-restart ends the run first.
            webui.refreshSystem().catch(function () {}).then(function () {
              reject(error);
            });
          }
        }, { isPolledWhileHidden: true });
      }).finally(function () {
        ownRun.interrupt = null;
        watcher.stop();
      });
    }

    function takeAnswer(ownRun, row, job) {
      var output = job.result && job.result.output;
      var categories = (output && output.info && output.info.categories) || [];
      if (job.state === 'cancelled') {
        setStatus(row, 'stopped');
      } else if (job.state === 'done' && categories.length) {
        row.className = categories[0].name;
        row.probability = categories[0].probability;
        row.output = output;
        row.isClose = config.closeText(categories) !== '';
        if (isSample && ownRun.classNames.indexOf(row.datasetClass) >= 0) {
          row.agreement = row.className === row.datasetClass ? 'Yes' : 'No';
        }
        setStatus(row, 'done');
      } else if (job.error && job.result && job.result.stage === 'loading') {
        // A model that does not load fails every later picture too.
        endRun(job.error);
        setStatus(row, 'stopped');
      } else {
        row.error = job.error || 'It ended without a reason.';
        setStatus(row, 'failed');
      }
    }

    async function classifyRow(ownRun, row) {
      var uploadId = '';   // an upload no job has taken
      try {
        setStatus(row, 'sending');
        if (row.url) {
          row.file = await fetchPicture(ownRun, row);
        }
        var blob = await preparePicture(row, ownRun.limits);
        if (isEnding(ownRun)) {
          setStatus(row, 'stopped');
          return;
        }
        var uploaded = await webui.api.postFile('/api/uploads', blob, { timeoutMs: 0, signal: ownRun.upload.signal });
        uploadId = uploaded.upload.id;
        if (isEnding(ownRun)) {
          setStatus(row, 'stopped');
          return;
        }
        var body = { model: ownRun.modelId, upload: uploadId };
        var sentName = webui.fileChoice.displayName(row.file.name);
        if (sentName) {
          body.name = sentName;
        }
        var reply = await webui.api.post('/api/classify', body);
        uploadId = '';
        webui.jobs.follow(reply.job.id);
        keepJob(reply.job.id);
        webui.checkpoints.noteUsed(TASK, ownRun.modelId);
        ownRun.jobId = reply.job.id;
        setStatus(row, 'classifying');
        if (isEnding(ownRun)) {
          cancelJob(ownRun);
        }
        webui.jobs.refresh().catch(function () {});
        takeAnswer(ownRun, row, await followToEnd(ownRun, reply.job.id));
      } catch (error) {
        if (!isEnding(ownRun) && webui.pictureScreens.isRefusalForAll(error)) {
          endRun(error.message);
        }
        row.error = isEnding(ownRun) ? '' : error.message;
        setStatus(row, isEnding(ownRun) ? 'stopped' : 'failed');
      } finally {
        ownRun.jobId = null;
        if (uploadId) {
          webui.api.del('/api/uploads/' + encodeURIComponent(uploadId)).catch(function () {});
        }
      }
    }

    // "Classified all 30 pictures.", "Stopped. Classified 7 of 30 pictures."
    function summaryText(ownRun) {
      var doneCount = rows.filter(function (row) {
        return row.status === 'done';
      }).length;
      return (ownRun.isStopping && doneCount < rows.length ? 'Stopped. ' : '') + 'Classified ' +
        (doneCount === rows.length ? 'all ' : doneCount + ' of ') + rows.length + ' pictures.';
    }

    // "Agrees with the dataset: 43 of 50" of the classified pictures whose class the model has; '' without any.
    function agreementText(ownRun) {
      if (!isSample) {
        return '';
      }
      var hasSharedClass = rows.some(function (row) {
        return ownRun.classNames.indexOf(row.datasetClass) >= 0;
      });
      if (!hasSharedClass) {
        return 'This model does not have the classes of these pictures, so there is no comparison.';
      }
      var comparedCount = rows.filter(function (row) {
        return row.agreement !== '';
      }).length;
      var agreedCount = rows.filter(function (row) {
        return row.agreement === 'Yes';
      }).length;
      return comparedCount ? 'Agrees with the dataset: ' + agreedCount + ' of ' + comparedCount : '';
    }

    // [text, count] of each different text, the largest count first and ties by first appearance.
    function countTexts(texts) {
      var countOfText = new Map();
      texts.forEach(function (text) {
        countOfText.set(text, (countOfText.get(text) || 0) + 1);
      });
      return Array.from(countOfText).sort(function (one, other) {
        return other[1] - one[1];
      });
    }

    // "Most frequent mix-ups: cat taken for dog (3), fox taken for dog (2)", the dataset class first; '' without any.
    function mixUpsText() {
      var mixUps = countTexts(rows.filter(isDisagreement).map(function (row) {
        return row.datasetClass + ' taken for ' + row.className;
      })).slice(0, MAX_MIX_UPS).map(function (entry) {
        return entry[0] + ' (' + entry[1] + ')';
      });
      return mixUps.length ? 'Most frequent mix-ups: ' + mixUps.join(', ') : '';
    }

    // "dog: 17 · cat: 12 · 1 not classified": the pictures of each best class, the largest first.
    function countsText() {
      var doneRows = rows.filter(function (row) {
        return row.status === 'done';
      });
      var notClassifiedCount = rows.length - doneRows.length;
      var parts = countTexts(doneRows.map(function (row) {
        return row.className;
      })).map(function (entry) {
        return entry[0] + ': ' + entry[1];
      });
      return parts.concat(notClassifiedCount ? notClassifiedCount + ' not classified' : []).join(' · ');
    }

    // The table as a file: every text is quoted, the probability is the model's number.
    function saveCsv() {
      var hasRightClass = rows.some(checkedClass);
      var lines = ['No.,File,Status,Best class,Probability,Close call,Model,Error' +
        (isSample ? ',Dataset class,Agrees' : '') + (hasRightClass ? ',Right class' : '')];
      rows.forEach(function (row, rowPos) {
        var isDone = row.status === 'done';
        lines.push([rowPos + 1, csvText(row.name), csvText(STATUS_TEXT[row.status]), csvText(row.className),
          isDone ? row.probability : '', csvText(isDone ? (row.isClose ? 'Yes' : 'No') : ''),
          csvText(firstModel.name), csvText(row.error)].concat(isSample ? [csvText(row.datasetClass),
          csvText(row.agreement)] : [], hasRightClass ? csvText(checkedClass(row)) : []).join(','));
      });
      webui.csvFile.save(lines, 'classified-pictures.csv');
    }

    function finish(ownRun) {
      var hadFocus = hasFocusIn(stopButton);
      run = null;
      rows.forEach(function (row) {
        if (!isEnded(row)) {
          setStatus(row, 'stopped');
        }
      });
      webui.setDisabledReason(stopButton, 'stopping', null);
      showRefusal('');
      showLine('classify-batch-summary', summaryText(ownRun));
      var agreement = agreementText(ownRun);
      showLine('classify-batch-agreement', agreement);
      var mixUps = mixUpsText();
      showLine('classify-batch-mix-ups', mixUps);
      webui.setTextIfChanged(byId('classify-batch-counts'), countsText());
      showError(ownRun.endText);
      renderState();
      webui.announce([summaryText(ownRun), agreement && agreement.replace(/\.?$/, '.'), mixUps && mixUps + '.',
        countsText()].filter(Boolean).join(' '));
      if (!ownRun.isStopping) {
        webui.jobNotices.notify('Classify · ' + rows.length + ' pictures',
          [summaryText(ownRun), ownRun.endText].filter(Boolean).join(' '), webui.classifyView.hash(ownRun.modelId), '');
      }
      if (hadFocus) {
        focusSubmit();
      }
      webui.jobs.refresh().catch(function () {});
    }

    // The limits of the model; null when the user cancelled at the memory question.
    async function askLimits(entry) {
      if (!await webui.checkpoints.confirmMemory(entry)) {
        return null;
      }
      var detailed = await webui.checkpoints.fetchDetails(entry.id);
      if (detailed && !webui.checkpoints.hasDetails(detailed)) {
        throw new Error('The details of this model are being read again. Try again in a moment.');
      }
      if (!detailed || !detailed.limits) {
        throw new Error('WebUI could not read what this model takes. Reload the page, then try again.');
      }
      return Object.assign({ taker: 'Classify' }, detailed.limits);
    }

    // The pictures stay while the model is checked.
    function setStarting(isOn) {
      [submitButton, chooseButton, closeButton].forEach(function (button) {
        webui.setDisabledReason(button, 'starting', isOn || null);
      });
    }

    // The rows left wait again; the lines of the run before go.
    function prepareRows() {
      rows.filter(isLeft).forEach(function (row) {
        row.error = '';
        setStatus(row, 'waiting');
      });
      ['classify-batch-summary', 'classify-batch-agreement', 'classify-batch-mix-ups'].forEach(function (id) {
        showLine(id, '');
      });
      showDisagreementsOnly(false);
    }

    // The first run of the table, or the next one for the rows left.
    async function start() {
      renderSubmit();
      var entry = webui.checkpoints.find(config.modelId() || '');
      if (run || !entry || submitButton.disabled) {
        return;
      }
      var ownRun = { modelId: entry.id, modelName: entry.name, classNames: null, limits: null, isStopping: false,
        endText: '', jobId: null, interrupt: null, upload: new window.AbortController() };
      run = ownRun;
      closeAdd();
      showRefusal('');
      showError('');
      setStarting(true);
      try {
        ownRun.limits = await askLimits(entry);
        ownRun.classNames = config.classNamesOf(entry.id);
        if (isSample && ownRun.limits && !ownRun.classNames) {
          throw new Error('WebUI could not read the classes of this model. Reload the page, then try again.');
        }
      } catch (error) {
        endRun(error.message);
      }
      setStarting(false);
      if (!ownRun.limits || ownRun.endText) {
        run = null;
        showError(ownRun.endText);
        focusSubmit();
        return;
      }
      if (!firstModel) {
        keepJobs([]);
      }
      firstModel = { id: ownRun.modelId, name: ownRun.modelName };
      prepareRows();
      webui.setTextIfChanged(byId('classify-batch-model'), 'Model: ' + ownRun.modelName);
      byId('classify-batch-model').hidden = false;
      renderState();
      renderProgress('');
      stopButton.focus();
      for (var rowPos = 0; rowPos < rows.length && !isEnding(ownRun); rowPos += 1) {
        if (isLeft(rows[rowPos])) {
          await classifyRow(ownRun, rows[rowPos]);
        }
      }
      finish(ownRun);
    }

    function cancelJob(ownRun) {
      webui.jobs.cancel(ownRun.jobId).catch(function (error) {
        if (run === ownRun && !ownRun.endText) {
          webui.setDisabledReason(stopButton, 'stopping', null);
          showError(error.message);
        }
      });
    }

    // The current picture ends first: an upload on its way is deleted when it has arrived.
    function stop() {
      if (!run) {
        return;
      }
      run.isStopping = true;
      webui.setDisabledReason(stopButton, 'stopping', true);
      renderProgress('');
      if (run.jobId !== null) {
        cancelJob(run);
      }
    }

    // ---------------------------------------------------------------- wiring

    submitButton.addEventListener('click', start);
    stopButton.addEventListener('click', stop);
    saveButton.addEventListener('click', saveCsv);
    addButton.addEventListener('click', function () {
      if (addPanel.hidden) {
        openAdd();
      } else {
        closeAdd();
      }
    });
    addPanel.addEventListener('submit', startAdd);
    byId('classify-add-cancel').addEventListener('click', function () {
      closeAdd();
      addButton.focus();
    });
    disagreementsButton.addEventListener('click', function () {
      showDisagreementsOnly(disagreementsButton.getAttribute('aria-pressed') !== 'true');
    });
    chooseButton.addEventListener('click', function () {
      byId('classify-file').click();
    });
    closeButton.addEventListener('click', function () {
      close();
      byId('classify-choose').focus();
    });
    webui.askBeforeUnload(function () {
      return run !== null || adder.isRunning();
    });
    webui.jobNotices.leaveOut(isBatchJob);
    webui.connection.subscribe(function (isLost) {
      if (isLost) {
        endRun('This page lost contact with the program, so the other pictures were not classified. When the program' +
          ' answers again, classify the pictures left.');
      }
      renderSubmit();
    });
    document.addEventListener('webui:server-restart', function () {
      keepJobs([]);
      endRun('The program was restarted, so the other pictures were not classified yet. You can classify the' +
        ' pictures left.');
    });
    webui.jobs.subscribe(function () {
      if (isRefusalForBusy && !config.busyText()) {
        showRefusal('');
      }
    });

    return {
      takeFiles: takeFiles,
      openSample: openSample,
      refusalText: refusalText,
      close: close,
      isBatchJob: isBatchJob,
      // The view opened, perhaps on another model.
      onModel: renderSubmit,
      isRunning: function () {
        return run !== null;
      }
    };
  }

  webui.createClassifyBatch = createClassifyBatch;
})();
