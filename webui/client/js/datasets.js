(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var classifiers = webui.classifiers;
  var screen = byId('screen-datasets');
  var imports = '/api/dataset-imports';
  var catalogue = '/api/dataset-catalogue';
  var types = { image: 'Image classification', text: 'Text', chat: 'Chat' };
  var search = byId('datasets-search');
  var downloadedOnly = byId('datasets-downloaded');
  var sortBy = byId('datasets-sort');
  var entries = [];
  var imageList;
  var requestSerial = 0;
  var loaded = false;
  var pendingId = '';
  var pendingTransform = null;
  var trackedJobId = null;
  var dialogOpen = false;

  function showError(text) {
    classifiers.showListAlert(byId('datasets-error'), text);
  }

  function failed(error) {
    showError(classifiers.failureText(error));
  }

  function selectedType() {
    return screen.querySelector('input[name="datasets-type"]:checked').value;
  }

  function matchesSearch(entry) {
    return (entry.name + ' ' + (entry.repo || '')).toLowerCase().includes(search.value.trim().toLowerCase());
  }

  // Keep the filters and the row to return to in this history entry.
  function rememberFilters(id) {
    if (screen.hidden || !/^#datasets(\/|$)/.test(window.location.hash)) {
      return;
    }
    var hash = webui.datasetHash(selectedType(), id);
    screen.dataset.route = hash.slice('#datasets/'.length);
    window.history.replaceState({ search: search.value, downloaded: downloadedOnly.checked, sort: sortBy.value }, '', hash);
  }

  function showRows() {
    if (dialogOpen) {
      render();
      return;
    }
    var target = pendingId && entries.find(function (entry) { return entry.id === pendingId; });
    if (target) {
      if (!matchesSearch(target)) {
        search.value = '';
      }
      if (target.stored_bytes == null) {
        downloadedOnly.checked = false;
      }
      if (selectedType() !== 'all' && selectedType() !== target.kind) {
        byId('datasets-type-' + target.kind).checked = true;
      }
      rememberFilters(target.id);
    }
    render();
    if (target) {
      target.row.focus({ preventScroll: true });
      target.row.scrollIntoView({ block: 'nearest' });
      if (pendingTransform) {
        if (target.kind === 'image' && target.state === 'ready') {
          transform.open(webui.field(target.row, 'transform'), target, imageList, pendingTransform);
        } else {
          showError('Choose a finished image dataset to transform.');
        }
      }
    } else if (pendingId) {
      showError('WebUI could not find this dataset. Someone may have removed it.');
      byId('datasets-heading').focus();
    }
    pendingId = '';
    pendingTransform = null;
  }

  function refresh() {
    var serial = ++requestSerial;
    if (!loaded) {
      byId('datasets-summary').textContent = 'Reading datasets…';
    }
    return Promise.all([webui.api.get(catalogue), webui.api.get('/api/datasets'), webui.api.get(imports)]).then(function (results) {
      if (serial !== requestSerial) {
        return;
      }
      imageList = results[1];
      var images = imageList.datasets.map(function (dataset) {
        dataset.kind = 'image';
        if (dataset.source.kind === 'huggingface') {
          dataset.repo = dataset.source.address;
        }
        return dataset;
      });
      var previous = new Map(entries.map(function (entry) { return [entry.id, entry.row]; }));
      entries = images.concat(results[2].datasets, results[0].entries);
      entries.forEach(function (entry) { makeRow(entry, previous.get(entry.id)); });
      if (!byId('datasets-retry').hidden) {
        byId('datasets-retry').hidden = true;
        showError('');
      }
      loaded = true;
      showRows();
    }).catch(function (error) {
      if (serial === requestSerial) {
        loaded = false;
        render();
        byId('datasets-summary').textContent = 'WebUI could not read the datasets.';
        byId('datasets-retry').hidden = false;
        failed(error);
      }
    });
  }

  function reveal(id) {
    if (!screen.hidden) {
      pendingId = id;
      refresh();
    } else if (classifiers.isDatasetListShown()) {
      classifiers.refreshList();
    }
  }

  function watchDatasetJob(jobId) {
    if (!screen.hidden) {
      trackedJobId = jobId;
    }
  }

  function completedDataset() {
    var job = trackedJobId && webui.jobs.find(trackedJobId);
    if (job && !webui.isActiveJob(job)) {
      trackedJobId = null;
      return webui.savedDatasetId(job);
    }
  }

  function perform(button, request) {
    showError('');
    webui.setDisabledReason(button, 'pending', true);
    return request.catch(failed).then(refresh).finally(function () {
      webui.setDisabledReason(button, 'pending', null);
    });
  }

  function remove(entry, button, path) {
    classifiers.confirmDeleteDataset(entry).then(function (accepted) {
      if (accepted && button.isConnected && !button.disabled && !screen.hidden) {
        perform(button, webui.api.del(path).then(function () {
          if (!screen.hidden) {
            rememberFilters();
            byId('datasets-heading').focus();
          }
          webui.announce('Dataset ' + classifiers.quoted(entry.name) + (entry.external ? ' removed.' : ' deleted.'));
        }));
      }
    });
  }

  function removePartial(entry, button, download, path) {
    webui.confirm({
      title: 'Delete partial files?',
      text: 'Delete the partial files of ' + classifiers.quoted(entry.name) + '? The next download starts from the beginning.'
    }).then(function (accepted) {
      if (accepted && button.isConnected && !button.hidden && !button.disabled && !screen.hidden) {
        perform(button, webui.api.del(path + '/partial').then(function () {
          webui.announce('Partial files of ' + classifiers.quoted(entry.name) + ' deleted.');
        })).then(function () {
          if (button.hidden && !screen.hidden) {
            (download.getClientRects().length ? download : byId('datasets-heading')).focus();
          }
        });
      }
    });
  }

  function datasetImport(modal, guard, imageControls, imageForm, saved) {
    var inputs = byId('dataset-inputs');
    var source = byId('dataset-source');
    var kind = byId('dataset-kind');
    var name = byId('dataset-name');
    var path = byId('dataset-path');
    var files = byId('dataset-files');
    var config = byId('dataset-config');
    var address = byId('dataset-address');
    var submit = byId('dataset-submit');
    var status = byId('dataset-status');
    var stop = byId('dataset-stop');
    var back = byId('dataset-back');
    var facts;
    var active;
    var selected = [];

    function error(message) {
      classifiers.showListAlert(byId('dataset-error'), message);
    }

    function imageOptions() {
      return kind.value === 'image' && source.value !== 'server';
    }

    function renderOptions() {
      var hub = source.value === 'hub';
      var client = source.value === 'client';
      var image = kind.value === 'image';
      var details = '';
      byId('dataset-lookup').hidden = !hub;
      byId('dataset-options').hidden = !source.value || (hub && !facts);
      byId('dataset-config-box').hidden = !facts || facts.configs.length < 2;
      byId('dataset-detection').textContent = !facts ? '' : facts.kind ?
        'Suggested type: ' + types[facts.kind] + '. Change it if needed.' : 'WebUI could not identify the type.';
      byId('dataset-path-box').hidden = source.value !== 'server';
      byId('dataset-files-box').hidden = !client || image || !kind.value;
      byId('dataset-name-box').hidden = imageOptions() || !kind.value;
      byId('dataset-storage').hidden = !kind.value || image;
      if (image) {
        details = hub ? 'Choose the class column and picture counts in the next step.' :
          'Each class needs a subfolder with at least two PNG, JPEG or BMP pictures.';
      } else if (facts && !facts.file_count && kind.value) {
        details = 'This configuration has no supported files for Text or Chat.';
      } else if (facts) {
        details = classifiers.count(facts.file_count, 'file') + ' · ' + webui.formatBytes(facts.download_bytes);
      } else if (client && files.files.length && selected.length) {
        var bytes = selected.reduce(function (total, file) { return total + file.size; }, 0);
        details = selected.length + ' of ' + files.files.length + ' files · ' + webui.formatBytes(bytes);
      } else if (kind.value) {
        details = (client && files.files.length ? 'No supported nonempty files found. ' : '') +
          'WebUI reads TXT, JSON, JSONL, NDJSON, Parquet, CSV, MD, TSV, ZIP and GZ files.';
      }
      byId('dataset-details').textContent = details;
      submit.textContent = imageOptions() ? 'Continue' : hub ? 'Download' : client ? 'Upload' : 'Add dataset';
      submit.disabled = !kind.value || (!imageOptions() && (!name.value.trim() ||
        (client ? !selected.length : hub ? !facts || !facts.file_count : !path.value.trim())));
    }

    function reset() {
      error('');
      name.value = kind.value = path.value = files.value = '';
      selected = [];
      facts = null;
      renderOptions();
    }

    function finish(operation, problem) {
      if (operation.watcher) {
        operation.watcher.stop();
      }
      if (active !== operation) {
        return;
      }
      active = null;
      inputs.disabled = false;
      status.textContent = '';
      stop.hidden = true;
      if (problem) {
        error(classifiers.failureText(problem));
      }
    }

    function begin(message) {
      error('');
      inputs.disabled = true;
      status.textContent = message;
      active = {};
      return active;
    }

    function lookUp(configuration) {
      var operation = begin('Looking up the dataset…');
      var body = { dataset: address.value.trim() };
      if (configuration) {
        body.config = configuration;
      }
      webui.api.post('/api/dataset-hub/look-up', body, { timeoutMs: 0 }).then(function (reply) {
        if (operation !== active) {
          return;
        }
        finish(operation);
        facts = reply.dataset;
        config.textContent = '';
        facts.configs.forEach(function (item) { config.add(new Option(item, item)); });
        config.value = facts.config;
        kind.value = facts.kind;
        if (!name.value) {
          name.value = facts.repo.split('/').pop();
        }
        renderOptions();
      }, function (problem) {
        if (operation === active && facts) {
          config.value = facts.config;
        }
        finish(operation, problem);
      });
    }

    function added(operation, id) {
      if (operation === active) {
        saved(id);
        finish(operation);
        modal.hide();
      } else {
        reveal(id);
      }
    }

    function follow(operation, job) {
      watchDatasetJob(job.id);
      webui.jobs.refresh().catch(failed);
      if (operation !== active) {
        return;
      }
      operation.jobId = job.id;
      stop.hidden = false;
      operation.watcher = webui.watchJob(job.id, {
        onUpdate: function (current) { status.textContent = webui.jobProgressText(current); },
        onFinish: function (current) {
          if (current.state === 'done') {
            added(operation, webui.jobDatasetId(current));
          } else {
            finish(operation, current.error && new Error(current.error));
          }
        },
        onError: function (problem) { finish(operation, problem); }
      });
    }

    submit.onclick = function () {
      error('');
      if (imageOptions()) {
        inputs.hidden = true;
        back.hidden = imageControls.hidden = false;
        imageForm.open(facts ? facts.repo : '', facts && facts.configs.length > 1 ? facts.config : '');
        back.focus();
        return;
      }
      var operation = begin('Adding dataset…');
      var body = { name: name.value.trim(), kind: kind.value };
      function rejected(problem) { finish(operation, problem); }
      if (facts) {
        body.dataset = facts.repo;
        body.revision = facts.revision;
        body.config = facts.config;
        webui.api.post('/api/dataset-hub/download', body, { timeoutMs: 0 }).then(function (reply) {
          follow(operation, reply.job);
        }, rejected);
      } else if (source.value === 'client') {
        stop.hidden = false;
        webui.uploadFolder(imports, operation, body, selected, status, function () {
          return operation === active;
        }, guard).then(function (reply) {
          if (reply) {
            added(operation, reply.dataset.id);
          } else {
            finish(operation);
          }
        }, rejected);
      } else {
        body.path = path.value.trim();
        webui.api.post(imports, body, { timeoutMs: 0 }).then(function (reply) {
          added(operation, reply.dataset.id);
        }, rejected);
      }
    };
    stop.onclick = function () {
      var operation = active;
      if (operation.jobId) {
        webui.jobs.cancel(operation.jobId).catch(function (problem) {
          if (operation === active) {
            error(classifiers.failureText(problem));
            stop.hidden = false;
          }
        });
      } else {
        guard.setSending(false);
        operation.cancelled = true;
        if (operation.controller) {
          operation.controller.abort();
        }
        status.textContent = 'Stopping upload…';
      }
      stop.hidden = true;
    };
    back.onclick = function () {
      guard.ask('Stop and go back', function () {
        imageForm.close();
        inputs.hidden = false;
        back.hidden = imageControls.hidden = true;
        kind.focus();
      });
    };
    source.onchange = function () {
      address.value = '';
      reset();
    };
    address.oninput = reset;
    kind.onchange = name.oninput = path.oninput = renderOptions;
    files.onchange = function () {
      selected = Array.from(files.files).filter(function (file) {
        return file.size && /\.(txt|jsonl?|ndjson|parquet|csv|md|tsv|zip|gz)$/i.test(file.name);
      });
      if (selected.length && !name.value) {
        name.value = selected[0].webkitRelativePath.split('/')[0];
      }
      renderOptions();
    };
    config.onchange = function () { lookUp(config.value); };
    byId('dataset-lookup').onsubmit = function (event) {
      event.preventDefault();
      lookUp('');
    };
    return {
      open: function () {
        back.hidden = imageControls.hidden = true;
        inputs.hidden = false;
        source.value = '';
        source.onchange();
      },
      close: function () {
        if (active) {
          if (active.controller) {
            active.controller.abort();
          }
          finish(active);
        }
        files.value = '';
        selected = [];
      }
    };
  }

  function datasetDialog(element) {
    var modal = window.bootstrap.Modal.getOrCreateInstance(element);
    var guard = webui.guardUpload(element);
    var opener = null;
    var savedId = '';
    var dialog = {
      modal: modal,
      guard: guard,
      isOpen: function () { return Boolean(opener); },
      show: function (button) {
        opener = button;
        dialogOpen = true;
        savedId = '';
        trackedJobId = null;
        modal.show();
      },
      saved: function (id) {
        savedId = id;
        trackedJobId = null;
      },
      watchJob: watchDatasetJob
    };
    element.addEventListener('hidden.bs.modal', function () {
      dialog.close();
      dialogOpen = false;
      if (!screen.hidden) {
        var id = savedId || completedDataset() || pendingId;
        if (id) {
          reveal(id);
        } else {
          (opener.isConnected ? opener : byId('datasets-heading')).focus();
        }
      }
      opener = null;
    });
    document.addEventListener('webui:route', function () {
      if (opener && screen.hidden) {
        guard.hide();
      }
    });
    return dialog;
  }

  // Distinct IDs keep labels, disabled reasons, radio groups and form state local to each dialog.
  function imageDialog(id, catalogueImage) {
    var element = webui.cloneTemplate('tpl-image-dataset-dialog');
    var title = webui.field(element, 'title');
    var controls = webui.cloneTemplate('tpl-image-import-controls');
    function controlId(name) {
      return name.replace(/classifiers-/g, id + '-');
    }
    function control(name) {
      return byId(controlId(name));
    }
    controls.querySelectorAll('[id], [name], [for], [aria-labelledby], [aria-describedby]').forEach(function (item) {
      ['id', 'name', 'for', 'aria-labelledby', 'aria-describedby'].forEach(function (attribute) {
        if (item.hasAttribute(attribute)) {
          item.setAttribute(attribute, controlId(item.getAttribute(attribute)));
        }
      });
    });
    controls.id = controlId(controls.id);
    controls.hidden = false;
    controls.querySelector('.classifiers-source').hidden = true;
    title.id = id + '-title';
    element.id = id;
    element.setAttribute('aria-labelledby', title.id);
    if (!catalogueImage) {
      webui.field(element, 'body').appendChild(webui.cloneTemplate('tpl-dataset-import'));
    }
    webui.field(element, 'body').appendChild(controls);
    document.body.appendChild(element);
    control('classifiers-hub-form').hidden = true;
    control('classifiers-hub-address').readOnly = true;
    control('classifiers-hub-address-hint').hidden = true;
    var dialog = datasetDialog(element);
    var form = webui.createImageDatasetForm({
      element: element, guard: dialog.guard, byId: control, catalogue: catalogueImage,
      isOpen: dialog.isOpen, refresh: reveal, saved: dialog.saved, watchDownload: watchDatasetJob
    });
    var importer = catalogueImage ? null : datasetImport(dialog.modal, dialog.guard, controls, form, dialog.saved);
    dialog.close = function () {
      if (importer) {
        importer.close();
      }
      form.close();
    };
    return function (button, entry) {
      title.textContent = entry ? 'Download ' + entry.name : 'Add a dataset';
      dialog.show(button);
      if (entry) {
        form.open(entry.repo);
      } else {
        importer.open();
      }
    };
  }

  var addDataset = imageDialog('add-dataset', false);
  var downloadImage = imageDialog('download-image-dataset', true);
  var transform = webui.createDatasetTransform(datasetDialog(byId('dataset-transform')));
  // A dataset that arrives while the classes are shown takes the focus after the dialog closes.
  byId('dataset-pictures').addEventListener('show.bs.modal', function () { dialogOpen = true; });
  byId('dataset-pictures').addEventListener('hidden.bs.modal', function () {
    dialogOpen = false;
    var id = !screen.hidden && (completedDataset() || pendingId);
    if (id) {
      reveal(id);
    }
  });
  byId('datasets-add').addEventListener('click', function () {
    addDataset(this);
  });

  function makeRow(entry, previous) {
    var row = previous || webui.cloneTemplate('tpl-dataset-entry');
    entry.row = row;
    row.dataset.datasetId = entry.id;
    var description = [];
    webui.field(row, 'added-by-user').hidden = !entry.source;
    var image = entry.kind === 'image';
    row.querySelector('.dataset-resolution').hidden = !image;
    if (image) {
      webui.field(row, 'resolution').textContent = classifiers.datasetResolutionText(entry);
    }
    var path = image ? classifiers.datasetPath(entry.id) : (entry.source ? imports : catalogue) + '/' + encodeURIComponent(entry.id);
    var link = webui.field(row, 'classifier');
    var hub = webui.field(row, 'hub');
    var download = webui.field(row, 'download');
    var cancel = webui.field(row, 'cancel');
    var deleteButton = webui.field(row, 'delete');
    var deletePartial = webui.field(row, 'delete-partial');
    webui.field(row, 'view').hidden = true;
    link.hidden = download.hidden = cancel.hidden = deleteButton.hidden = deletePartial.hidden = true;
    hub.hidden = !entry.repo;
    if (entry.repo) {
      hub.textContent = entry.repo + ' on Hugging Face ↗';
      hub.href = 'https://huggingface.co/datasets/' + entry.repo;
    }
    if (image && entry.state) {
      description.push(classifiers.datasetStateText(entry), classifiers.count(entry.picture_count, 'picture'),
        classifiers.count(entry.category_count, 'class', 'classes'), classifiers.datasetResolutionDetails(entry),
        classifiers.datasetTransformText(entry));
      classifiers.setDatasetActions(row, entry, 'dataset-');
      if (entry.state === 'ready') {
        link.onclick = function () { rememberFilters(entry.id); };
        webui.field(row, 'transform').onclick = function (event) {
          if (!event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
            event.preventDefault();
            rememberFilters(entry.id);
            transform.open(this, entry, imageList);
          }
        };
      }
    } else if (image) {
      description.push('Choose how many pictures to download per class.');
      download.hidden = false;
      download.setAttribute('aria-haspopup', 'dialog');
      download.textContent = 'Download…';
      download.onclick = function () { downloadImage(download, entry); };
    }
    if (entry.stored_bytes != null) {
      webui.field(row, 'size').textContent = webui.checkpointParts.diskBytesText(entry.stored_bytes);
      deleteButton.hidden = false;
      if (entry.external) {
        deleteButton.textContent = 'Remove from library';
        description.push(entry.path || entry.source.address);
      }
      deleteButton.setAttribute('aria-label', deleteButton.textContent + ' ' + entry.name);
      classifiers.setDatasetDeleteReason(row, deleteButton, entry, 'dataset-');
      deleteButton.onclick = function () { remove(entry, deleteButton, path); };
    } else if (!image) {
      webui.field(row, 'size').textContent = webui.formatBytes(entry.download_bytes);
      if (entry.job_id) {
        cancel.hidden = false;
        cancel.onclick = function () { perform(cancel, webui.jobs.cancel(entry.job_id)); };
      } else {
        download.hidden = false;
        deletePartial.hidden = !entry.partial_bytes;
        download.textContent = entry.partial_bytes ?
          'Continue download (' + webui.formatBytesOf(entry.partial_bytes, entry.download_bytes) + ')' : 'Download';
        deletePartial.setAttribute('aria-label', 'Delete partial files of ' + entry.name);
        deletePartial.onclick = function () { removePartial(entry, deletePartial, download, path); };
        download.onclick = function () {
          perform(download, webui.api.post(path + '/download').then(function (reply) {
            watchDatasetJob(reply.job.id);
            return webui.jobs.refresh();
          }));
        };
      }
    }
    webui.fillFields(row, { name: entry.name, type: types[entry.kind], description: description.filter(Boolean).join(' · ') });
  }

  function progress() {
    var active = new Map();
    webui.jobs.active().forEach(function (job) {
      if (job.kind === 'dataset_download') {
        active.set(webui.jobDatasetId(job), job);
      } else if (job.kind === 'dataset_transform' && job.result && !active.has(job.result.source_id)) {
        active.set(job.result.source_id, job);
      }
    });
    entries.forEach(function (entry) {
      var job = entry.job_id ? webui.jobs.find(entry.job_id) : active.get(entry.id);
      webui.fillFields(entry.row, { progress: job ? webui.jobProgressText(job) : entry.job_id ? 'Starting…' : '' });
    });
  }

  function byteCount(entry) {
    return entry.stored_bytes != null ? entry.stored_bytes : entry.download_bytes || Infinity;
  }

  function place(group, matches) {
    byId('datasets-' + group).hidden = !matches.length;
    byId('datasets-' + group + '-count').textContent = '(' + matches.length + ')';
    webui.placeRows(byId('datasets-' + group + '-list'), matches.map(function (entry) { return entry.row; }));
  }

  function render() {
    if (!loaded) {
      byId('datasets-empty').hidden = byId('datasets-installed').hidden = byId('datasets-available').hidden = true;
      return;
    }
    var kind = selectedType();
    var sort = sortBy.value;
    var downloaded = downloadedOnly.checked;
    var totalBytes = 0;
    var installed = [];
    var available = [];
    var counts = { 'count-all': 0, 'count-image': 0, 'count-text': 0, 'count-chat': 0 };
    var matches = entries.filter(function (entry) {
      if ((downloaded && entry.stored_bytes == null) || !matchesSearch(entry)) {
        return false;
      }
      counts['count-all']++;
      counts['count-' + entry.kind]++;
      return kind === 'all' || entry.kind === kind;
    });
    webui.fillFields(screen, counts);
    if (sort === 'name') {
      matches.sort(function (a, b) { return a.name.localeCompare(b.name); });
    } else if (sort === 'size') {
      matches.sort(function (a, b) { return byteCount(a) - byteCount(b); });
    }
    matches.forEach(function (entry) {
      if (entry.stored_bytes != null) {
        installed.push(entry);
        totalBytes += entry.stored_bytes;
      } else {
        available.push(entry);
      }
    });
    place('installed', installed);
    place('available', available);
    byId('datasets-empty').hidden = Boolean(matches.length);
    var filtered = downloaded || search.value.trim() || kind !== 'all';
    byId('datasets-clear').hidden = !filtered;
    byId('datasets-empty-text').textContent = filtered ? 'No datasets match these filters.' :
      'No datasets yet. Choose Add a dataset to get started.';
    webui.setTextIfChanged(byId('datasets-summary'), classifiers.count(installed.length, 'dataset') +
      ' on the server · ' + (totalBytes ? webui.checkpointParts.diskBytesText(totalBytes) : webui.formatBytes(0)) +
      (downloaded ? '' : ' · ' + available.length + ' available'));
    progress();
  }

  function open() {
    requestSerial++;
    pendingId = '';
    pendingTransform = null;
    trackedJobId = null;
    transform.hide();
    if (screen.hidden) {
      return;
    }
    showError('');
    var route = screen.dataset.route.split('/');
    var kind = Object.prototype.hasOwnProperty.call(types, route[0]) ? route[0] : 'all';
    byId('datasets-type-' + kind).checked = true;
    var filters = window.history.state || {};
    search.value = filters.search || '';
    downloadedOnly.checked = Boolean(filters.downloaded);
    sortBy.value = filters.sort || sortBy.value;
    if (kind === 'image' && route[2] === 'transform') {
      if (route.length === 3) {
        pendingTransform = {};
      } else if (route.length === 5 && route.slice(3).every(function (side) { return /^[1-9]\d*$/.test(side); })) {
        pendingTransform = { width: Number(route[3]), height: Number(route[4]) };
      } else {
        showError('This transform link is invalid.');
      }
    }
    if ((route.length === 2 || pendingTransform) && route[0] === kind) {
      try {
        pendingId = decodeURIComponent(route[1]);
      } catch (error) {
        pendingTransform = null;
        showError('This dataset link is invalid.');
      }
    }
    loaded = false;
    render();
    refresh();
  }

  function filter(event) {
    pendingId = '';
    pendingTransform = null;
    if (!event || event.target !== search || event.type === 'change') {
      rememberFilters();
    }
    render();
  }

  byId('datasets-clear').onclick = function () {
    search.value = '';
    byId('datasets-type-all').checked = true;
    downloadedOnly.checked = false;
    filter();
    search.focus();
  };
  byId('datasets-retry').onclick = refresh;
  // An Activity link to the current row does not fire hashchange.
  byId('jobs-panel').addEventListener('click', function (event) {
    var link = event.target.closest('a');
    if (!screen.hidden && link && link.hash === window.location.hash) {
      open();
    }
  });
  webui.bindSearchShortcut(screen, search);
  screen.addEventListener('input', filter);
  search.addEventListener('change', filter);
  document.addEventListener('webui:route', open);
  document.addEventListener('webui:server-restart', open);
  // View pictures or Classify added, moved or removed pictures.
  document.addEventListener('webui:dataset-changed', function () {
    if (!screen.hidden) {
      refresh();
    } else if (classifiers.isDatasetListShown()) {
      classifiers.refreshList();
    }
  });
  webui.connection.subscribe(function (lost) {
    if (!lost && !screen.hidden) {
      refresh();
    }
  });

  // The download can acquire a dataset id between polls while its state stays "running".
  var imageJobs = '';
  webui.jobs.subscribe(function (store, changes) {
    var key = store.jobs.filter(function (job) {
      return job.kind === 'training' || job.kind === 'dataset_transform' || job.kind === 'classifier_check' ||
        (job.kind === 'dataset_download' && job.result && (job.result.source || job.result.dataset));
    }).map(function (job) {
      return job.id + ':' + job.state + ':' + (webui.jobDatasetId(job) || '');
    }).join(',');
    var changed = key !== imageJobs;
    imageJobs = key;
    if (screen.hidden) {
      if (changed && classifiers.isDatasetListShown()) {
        classifiers.refreshList();
      }
      return;
    }
    changes.forEach(function (change) {
      var job = change.job;
      if (job.kind === 'dataset_download' || job.kind === 'dataset_transform') {
        changed = true;
        if (job.state === 'failed' && !(job.kind === 'dataset_transform' && dialogOpen && trackedJobId === job.id)) {
          showError((job.result && job.result.kept && job.result.summary) || job.error || webui.api.INTERNAL_ERROR_TEXT);
        }
      }
    });
    var id = !dialogOpen && completedDataset();
    // The first jobs poll reports no changes, even if a listed download has already ended.
    if (id) {
      reveal(id);
    } else if (changed || (store.hasLoaded && entries.some(function (entry) {
      if (!entry.job_id) {
        return false;
      }
      var job = store.find(entry.job_id);
      return !job || !webui.isActiveJob(job);
    }))) {
      refresh();
    } else {
      progress();
    }
  });
  open();
})();
