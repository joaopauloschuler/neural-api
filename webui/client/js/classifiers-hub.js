// Image import dialogs on Datasets look up a Hub source and follow its download.
window.webui.createClassifierHub = function (form, dialog) {
  'use strict';

  var webui = window.webui;
  var byId = dialog.byId;

  var REVISION_DIGITS = 12;
  var NOT_GIVEN_TEXT = 'not given';
  var WHOLE_NUMBER = /^\d+$/;
  var JOB_KIND = 'dataset_download';
  var LOOKING_UP_REASON = 'Wait until the look-up has ended.';

  var isStarted = false;
  var isOpen = false;
  var facts = null;          // the "dataset" of the last look-up that answered, or null
  var changedText = '';      // the dataset changed on the Hub since that look-up: Download waits for a new one
  var lookUpSerial = 0;
  var isLookingUp = false;
  var dialogSerial = 0;
  var isStarting = false;    // the download request is on its way
  var keptId = '';           // the dataset "Open the dataset" shows
  var tracked = null;        // the download shown: {id, job, watcher, isConfirmed, isStopping}

  function parts() {
    return form;
  }

  function numberText(number) {
    return number === null ? NOT_GIVEN_TEXT : number.toLocaleString('en-US');
  }

  // ---------------------------------------------------------------- what the form holds

  // The class column the user trains on: the only one, else the one chosen; null before a choice.
  function chosenColumn() {
    if (!facts || !facts.columns.length) {
      return null;
    }
    var name = facts.column || byId('classifiers-hub-column').value;
    return facts.columns.filter(function (column) {
      return column.name === name;
    })[0] || null;
  }

  function hasHeldOutPart() {
    return Boolean(facts && facts.parts.held_out);
  }

  // "All" is offered when the Hub counts every picture and the whole set fits in one dataset.
  function isAllOffered(column) {
    return Boolean(column) && column.training_pictures !== null &&
      (!hasHeldOutPart() || column.held_out_pictures !== null) &&
      column.training_pictures + (column.held_out_pictures || 0) <= facts.pictures_max;
  }

  // The cap of a part: {cap: number or 'all'} or {reason}.
  function capOf(part) {
    var allBox = byId('classifiers-hub-' + part + '-all');
    if (allBox.checked && !byId('classifiers-hub-' + part + '-all-box').hidden) {
      return { cap: 'all' };
    }
    var box = byId('classifiers-hub-' + part);
    var text = box.value.trim();
    var value = Number(text);
    var isValid = WHOLE_NUMBER.test(text) && value >= 1 && value <= facts.pictures_max;
    box.classList.toggle('is-invalid', !isValid);
    if (isValid) {
      return { cap: value };
    }
    var label = document.querySelector('label[for="' + box.id + '"]').textContent;
    return { reason: '"' + label + '" must be a whole number from 1 to ' + facts.pictures_max.toLocaleString('en-US') + '.' };
  }

  // The pictures a part takes: per class the cap, or fewer when the class has fewer.
  function plannedPictures(column, part, cap) {
    return column.categories.reduce(function (sum, category) {
      var available = category[part === 'training' ? 'training' : 'held_out'];
      if (cap === 'all') {
        return sum + available;
      }
      return sum + (available === null ? cap : Math.min(cap, available));
    }, 0);
  }

  // {planned, training, heldOut, seconds, reason}: the plan of the form, or the reason it cannot go.
  function downloadPlan() {
    var column = chosenColumn();
    var trainingCap = capOf('training');
    var heldOutCap = hasHeldOutPart() ? capOf('held-out') : { cap: null };
    var result = { trainingCap: trainingCap.cap, heldOutCap: heldOutCap.cap, reason: trainingCap.reason ||
      heldOutCap.reason || '' };
    if (result.reason || !column) {
      return result;
    }
    result.training = plannedPictures(column, 'training', trainingCap.cap);
    result.heldOut = heldOutCap.cap === null ? 0 : plannedPictures(column, 'held-out', heldOutCap.cap);
    result.planned = result.training + result.heldOut;
    // The estimate covers the pictures and each part's /rows pages.
    result.seconds = result.planned * facts.seconds_per_picture + (Math.ceil(result.training / facts.rows_per_page) +
      Math.ceil(result.heldOut / facts.rows_per_page)) * facts.seconds_per_rows_page;
    if (result.planned > facts.pictures_max) {
      result.reason = 'This choice makes ' + result.planned.toLocaleString('en-US') + ' pictures; a dataset holds at' +
        ' most ' + facts.pictures_max.toLocaleString('en-US') + '. Choose fewer pictures per class.';
    }
    return result;
  }

  function downloadReason(plan) {
    if (isLookingUp) {
      return LOOKING_UP_REASON;
    }
    if (changedText) {
      return facts.dataset + ' changed on Hugging Face since the look-up. Press "Look it up" to read it again.';
    }
    if (facts.config === null) {
      return 'Choose a config first.';
    }
    if (!chosenColumn()) {
      return 'Choose the class column first.';
    }
    if (plan.reason) {
      return plan.reason;
    }
    var nameReason = parts().newDatasetReason(byId('classifiers-hub-name').value);
    if (nameReason) {
      return nameReason;
    }
    return isStarting ? 'Starting the download…' : '';
  }

  function showError(text) {
    if (dialog.catalogue) {
      byId('classifiers-hub-form').hidden = !text || Boolean(facts && !changedText);
    }
    byId('classifiers-hub-error').hidden = !text;
    webui.setAlertText(byId('classifiers-hub-error-text'), text);
  }

  // result: that of a stopped or failed download whose pictures were kept, if any.
  function showNote(text, result) {
    byId('classifiers-hub-note').hidden = !text;
    webui.setTextIfChanged(byId('classifiers-hub-note-text'), text);
    parts().fillList('classifiers-hub-kept-details', result ? keptDetails(result) : []);
    keptId = result ? result.dataset.id : '';
    byId('classifiers-hub-open').hidden = !keptId;
  }

  // "Missing classes: ship, truck and 3 more."; '' without items. total also counts the unlisted ones.
  function listedText(title, items, total, itemText) {
    var more = total - items.length;
    return items.length ? title + ': ' + items.map(itemText).join(', ') +
      (more > 0 ? ' and ' + more.toLocaleString('en-US') + ' more' : '') + '.' : '';
  }

  // What a dataset kept from an unfinished download lacks, a sentence each.
  function keptDetails(result) {
    return [
      listedText('Missing classes', result.missing_classes, result.missing_class_count, function (category) {
        return category.name;
      }),
      listedText('Classes with fewer pictures than planned', result.incomplete_classes, result.incomplete_class_count,
        function (category) {
          return category.name + ' (' + category.kept.toLocaleString('en-US') + ' of ' +
            category.planned.toLocaleString('en-US') + ')';
        }),
      result.held_out_complete ? '' : 'Not all test pictures arrived. Each class without any got some of its training' +
        ' pictures instead.'
    ].filter(Boolean);
  }

  function fillSelect(select, names, placeholder, chosenName) {
    select.textContent = '';
    if (placeholder) {
      var empty = document.createElement('option');
      empty.value = '';
      empty.textContent = placeholder;
      select.appendChild(empty);
    }
    names.forEach(function (name) {
      var option = document.createElement('option');
      option.value = name;
      option.textContent = name;
      select.appendChild(option);
    });
    select.value = chosenName || '';
  }

  // The parts of a look-up that change only with a new answer.
  function showFacts() {
    byId('classifiers-hub-facts').hidden = !facts;
    if (!facts) {
      return;
    }
    webui.setTextIfChanged(byId('classifiers-hub-heading'), facts.dataset);
    var licence = byId('classifiers-hub-licence');
    licence.hidden = !facts.licence;
    webui.setTextIfChanged(licence, facts.licence || '');
    var revision = byId('classifiers-hub-revision');
    webui.setTextIfChanged(revision, 'Revision ' + facts.revision.slice(0, REVISION_DIGITS) +
      ': the pictures come from this version of the dataset.');
    revision.title = facts.revision;
    byId('classifiers-hub-config-box').hidden = facts.configs.length < 2;
    fillSelect(byId('classifiers-hub-config'), facts.configs, facts.config === null ? 'Choose a config' : '',
      facts.config);
    byId('classifiers-hub-column-box').hidden = facts.columns.length < 2;
    fillSelect(byId('classifiers-hub-column'), facts.columns.map(function (column) {
      return column.name;
    }), facts.column === null ? 'Choose a class column' : '', facts.column);
    byId('classifiers-hub-held-out-box').hidden = !hasHeldOutPart();
  }

  // Everything that follows the choices, the boxes and the store's list.
  function render() {
    var address = byId('classifiers-hub-address').value.trim();
    webui.setDisabledReason(byId('classifiers-hub-look-up'), 'look-up', isLookingUp ? LOOKING_UP_REASON
      : address ? null : 'Type the name of a dataset or the address of its page first.');
    if (!facts) {
      return;
    }
    webui.setDisabledReason(byId('classifiers-hub-config'), 'look-up', isLookingUp ? LOOKING_UP_REASON : null);
    var column = chosenColumn();
    var choiceNote = byId('classifiers-hub-choice-note');
    var choiceText = facts.config === null ? facts.dataset + ' comes in several configs. Choose one to see its classes.'
      : !column ? 'Choose the class column to see its classes.' : '';
    choiceNote.hidden = !choiceText;
    webui.setTextIfChanged(choiceNote, choiceText);
    byId('classifiers-hub-classes').hidden = !column;
    if (!column) {
      webui.setTextIfChanged(byId('classifiers-hub-summary'), '');
      webui.setDisabledReason(byId('classifiers-hub-download'), 'form', downloadReason({}));
      return;
    }
    var hasHeldOut = hasHeldOutPart();
    webui.setTextIfChanged(byId('classifiers-hub-summary'), parts().count(column.category_count, 'class', 'classes') +
      ' · ' + (column.training_pictures === null ? 'training pictures not given'
        : parts().count(column.training_pictures, 'picture') + ' for training') +
      (!hasHeldOut ? '' : column.held_out_pictures === null ? ' · held-out pictures not given'
        : ' · ' + column.held_out_pictures.toLocaleString('en-US') + ' held out'));
    parts().fillRows('classifiers-hub-class-list', column.categories.map(function (category) {
      return [category.name, numberText(category.training), hasHeldOut ? numberText(category.held_out) : 'none'];
    }));
    webui.setTextIfChanged(byId('classifiers-hub-parts'), hasHeldOut
      ? 'The pictures for training come from the part "' + facts.parts.training + '" of the dataset, the held-out ones' +
        ' from "' + facts.parts.held_out + '".'
      : facts.dataset + ' has no test part, so the program keeps 1 picture in 10 of each class away from training,' +
        ' as it does for a folder.');
    var isAll = isAllOffered(column);
    ['training', 'held-out'].forEach(function (part) {
      var allBox = byId('classifiers-hub-' + part + '-all');
      byId('classifiers-hub-' + part + '-all-box').hidden = !isAll;
      webui.setDisabledReason(byId('classifiers-hub-' + part), 'all', isAll && allBox.checked
        ? 'All the pictures of each class are taken.' : null);
    });
    var plan = downloadPlan();
    webui.setTextIfChanged(byId('classifiers-hub-estimate'), plan.planned === undefined ? ''
      : parts().count(plan.planned, 'picture') + ' in all (' + plan.training.toLocaleString('en-US') + ' for training' +
        (hasHeldOut ? ', ' + plan.heldOut.toLocaleString('en-US') + ' held out' : '') + '). We estimate the download will take ' +
        webui.formatDuration(Math.max(1, Math.ceil(plan.seconds)) * 1000) +
        '. Large pictures or a dataset arranged by class can take longer.');
    webui.setDisabledReason(byId('classifiers-hub-download'), 'form', downloadReason(plan));
  }

  function setStatus(text) {
    webui.setTextIfChanged(byId('classifiers-hub-status'), text);
  }

  // ---------------------------------------------------------------- look-up

  // config: the config chosen in the page, '' for the dataset's own. A refused look-up of another
  // config of the dataset shown keeps what it shows (the config select goes back).
  function lookUp(address, config) {
    if (!address || isLookingUp) {
      return;
    }
    lookUpSerial += 1;
    var serial = lookUpSerial;
    var previousName = facts ? facts.dataset : '';
    var isConfigChange = Boolean(facts) && address === facts.dataset && Boolean(config) && config !== facts.config;
    isLookingUp = true;
    showError('');
    showNote('');
    setStatus('Looking up ' + address + ' on Hugging Face…');
    render();
    var body = { dataset: address };
    if (config) {
      body.config = config;
    }
    webui.api.post('/api/hub-datasets/look-up', body, { timeoutMs: 0 }).then(function (reply) {
      if (serial !== lookUpSerial) {
        return;
      }
      facts = reply.dataset;
      changedText = '';
      showFacts();
      if (facts.dataset !== previousName) {
        byId('classifiers-hub-training').value = String(facts.defaults.training_per_category);
        byId('classifiers-hub-held-out').value = String(facts.defaults.held_out_per_category);
        byId('classifiers-hub-training-all').checked = false;
        byId('classifiers-hub-held-out-all').checked = false;
        byId('classifiers-hub-name').value = facts.suggested_name;
      }
      var column = chosenColumn();
      webui.announce(facts.dataset + ': ' + (facts.config === null ? 'choose a config.' : !column
        ? 'choose the class column.' : parts().count(column.category_count, 'class', 'classes') + '.'));
      byId('classifiers-hub-heading').focus();
    }, function (error) {
      if (serial !== lookUpSerial) {
        return;
      }
      if (!isConfigChange) {
        facts = null;
      }
      showFacts();
      showError(parts().failureText(error));
    }).then(function () {
      if (serial === lookUpSerial) {
        isLookingUp = false;
        setStatus('');
        render();
      }
    });
  }

  // ---------------------------------------------------------------- the download

  function startDownload() {
    var plan = downloadPlan();
    if (!facts || downloadReason(plan)) {
      return;
    }
    var column = chosenColumn();
    var body = { dataset: facts.dataset, revision: facts.revision, column: column.name,
      training_per_category: plan.trainingCap, name: byId('classifiers-hub-name').value.trim() };
    if (facts.config !== null) {
      body.config = facts.config;
    }
    if (hasHeldOutPart()) {
      body.held_out_per_category = plan.heldOutCap;
    }
    var serial = dialogSerial;
    isStarting = true;
    showError('');
    showNote('');
    render();
    webui.api.post('/api/hub-datasets/download', body, { timeoutMs: 0 }).then(function (reply) {
      dialog.watchDownload(reply.job.id);
      webui.jobs.refresh().catch(function () {});
      if (isOpen && serial === dialogSerial) {
        if (!parts().isFolderBusy()) {
          attach(String(reply.job.id));
        }
      }
    }, function (error) {
      if (serial !== dialogSerial) {
        return;
      }
      if (error.code === 'dataset_changed') {
        changedText = error.message;
      }
      showError(parts().failureText(error));
    }).then(function () {
      isStarting = false;
      render();
    });
  }

  function renderProgress(job) {
    webui.setTextIfChanged(byId('classifiers-hub-task-title'), job.title);
    webui.setTextIfChanged(byId('classifiers-hub-progress-text'), job.state === 'queued' ? webui.jobProgressText(job)
      : job.detail || 'Starting');
    webui.setTextIfChanged(byId('classifiers-hub-progress-eta'), webui.jobEtaText(job));
    webui.setProgress(byId('classifiers-hub-progress-bar'), job.state === 'queued' ? null : job.fraction);
    webui.setDisabledReason(byId('classifiers-hub-stop'), 'stopping', tracked && tracked.isStopping
      ? 'Stopping…' : null);
  }

  // Back to the form after a download that left no dataset (or one the page cannot show).
  function backToForm(errorText, noteText, keptResult) {
    parts().setStep('hub');
    showError(errorText);
    showNote(noteText, keptResult);
    render();
  }

  function skippedText(skippedCount) {
    return 'This program skipped ' + parts().count(skippedCount, 'picture') + ' that ' +
      (skippedCount === 1 ? 'was' : 'were') + ' missing, too large or unreadable, or had no class.';
  }

  function finishDownload(current, job) {
    current.job = job;
    current.watcher.stop();
    parts().refreshList();
    var result = job.result || {};
    var keptResult = result.kept ? result : null;
    if (job.state === 'cancelled') {
      backToForm('', result.summary || 'The download stopped.', keptResult);
      webui.announce(result.summary || 'The download stopped.');
      byId(keptResult ? 'classifiers-hub-open' : 'classifiers-hub-download').focus();
      return;
    }
    if (job.state === 'failed') {
      if (result.error_code === 'dataset_changed') {
        changedText = job.error;
      }
      backToForm(result.summary || job.error || webui.api.INTERNAL_ERROR_TEXT, keptResult
        ? 'The dataset "' + result.dataset.name + '" holds the pictures saved before the error.' : '', keptResult);
      return;
    }
    if (!result.dataset) {
      backToForm(webui.api.INTERNAL_ERROR_TEXT, '');
      return;
    }
    webui.api.get(parts().datasetPath(result.dataset.id)).then(function (reply) {
      if (tracked !== current) {
        return;
      }
      parts().showSaved(reply.dataset, result.pictures_skipped > 0 ? [skippedText(result.pictures_skipped)] : [], []);
    }, function (error) {
      if (tracked === current) {
        backToForm(error.status === 404 ? 'The dataset of this download is no longer kept: it was deleted.'
          : parts().failureText(error), '');
      }
    });
  }

  // Shows and follows download jobId of the address; another kind of task is refused.
  function attach(jobId) {
    release();
    if (!WHOLE_NUMBER.test(jobId)) {
      backToForm('This address names no download of a dataset. Look up a dataset to download one.', '');
      return;
    }
    var current = { id: Number(jobId), job: null, watcher: null, isConfirmed: false, isStopping: false };
    tracked = current;
    parts().chooseSource('huggingface');
    parts().setStep('downloading');
    webui.setTextIfChanged(byId('classifiers-hub-task-title'), 'Reading the download…');
    webui.setTextIfChanged(byId('classifiers-hub-progress-text'), '');
    webui.setTextIfChanged(byId('classifiers-hub-progress-eta'), '');
    webui.setProgress(byId('classifiers-hub-progress-bar'), null);
    function isConfirmed(job) {
      if (current.isConfirmed) {
        return true;
      }
      if (job.kind === JOB_KIND && job.result && job.result.source) {
        current.isConfirmed = true;
        webui.jobs.follow(current.id);
        return true;
      }
      release();
      backToForm('This address names no download of a dataset. Look up a dataset to download one.', '');
      return false;
    }
    current.watcher = webui.watchJob(current.id, {
      onUpdate: function (job) {
        if (tracked === current && isConfirmed(job)) {
          current.job = job;
          renderProgress(job);
        }
      },
      onFinish: function (job) {
        if (tracked === current && isConfirmed(job)) {
          finishDownload(current, job);
        }
      },
      onError: function (error) {
        if (tracked !== current) {
          return;
        }
        release();
        backToForm(error.status === 404 ? 'The program no longer knows this download: it was restarted, or many' +
          ' newer tasks have ended since.' : parts().failureText(error), '');
      }
    });
  }

  function release() {
    if (tracked) {
      tracked.watcher.stop();
      webui.jobs.unfollow(tracked.id);
      tracked = null;
    }
  }

  function stopDownload() {
    var current = tracked;
    if (!current || !current.job || current.isStopping) {
      return;
    }
    current.isStopping = true;
    renderProgress(current.job);
    webui.jobs.cancel(current.id).then(function () {
      current.watcher.pollNow();
    }, function (error) {
      current.isStopping = false;
      if (tracked === current && current.job) {
        renderProgress(current.job);
      }
      webui.announce(parts().failureText(error));
    });
  }

  // ---------------------------------------------------------------- wiring

  function onFormChange() {
    render();
  }

  function start() {
    if (isStarted) {
      return;
    }
    isStarted = true;
    byId('classifiers-hub-form').addEventListener('submit', function (event) {
      event.preventDefault();
      // The same dataset looked up again (after it changed) keeps the config chosen.
      var address = byId('classifiers-hub-address').value.trim();
      lookUp(address, facts && address === facts.dataset ? facts.config || '' : '');
    });
    byId('classifiers-hub-address').addEventListener('input', onFormChange);
    byId('classifiers-hub-config').addEventListener('change', function () {
      if (facts && byId('classifiers-hub-config').value) {
        lookUp(facts.dataset, byId('classifiers-hub-config').value);
      }
    });
    ['classifiers-hub-column', 'classifiers-hub-training-all', 'classifiers-hub-held-out-all'].forEach(function (id) {
      byId(id).addEventListener('change', onFormChange);
    });
    ['classifiers-hub-training', 'classifiers-hub-held-out', 'classifiers-hub-name'].forEach(function (id) {
      byId(id).addEventListener('input', onFormChange);
    });
    byId('classifiers-hub-download').addEventListener('click', startDownload);
    byId('classifiers-hub-stop').addEventListener('click', stopDownload);
    // The closing dialog shows the row of the saved dataset.
    byId('classifiers-hub-open').addEventListener('click', function () {
      dialog.saved(keptId);
      dialog.guard.hide();
    });
    parts().onList(render);
    render();
  }

  return {
    open: function (suggestion, config) {
      start();
      isOpen = true;
      release();
      if (parts().step() === 'downloading') {
        parts().setStep('hub');
      }
      if (suggestion) {
        // Switching cards keeps a chosen folder. Leave a read or upload in progress alone.
        if (parts().step() === 'chosen' || !parts().isFolderBusy()) {
          parts().chooseSource('huggingface');
        }
        lookUpSerial += 1;
        isLookingUp = false;
        facts = null;
        changedText = '';
        byId('classifiers-hub-address').value = suggestion;
        showFacts();
        showError('');
        showNote('');
        setStatus('');
        onFormChange();
        lookUp(suggestion, config || '');
      }
    },
    close: function () {
      if (isStarted) {
        isOpen = false;
        if (dialog) {
          dialogSerial += 1;
          lookUpSerial += 1;
          isLookingUp = false;
          setStatus('');
          render();
        }
        release();
      }
    }
  };
};
