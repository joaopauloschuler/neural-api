(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var classifiers = webui.classifiers;
  var screen = byId('screen-datasets');
  var catalogue = '/api/dataset-catalogue';
  var types = { image: 'Image classification', text: 'Text', chat: 'Chat' };
  var entries = [];
  var requestSerial = 0;

  function showError(text) {
    classifiers.showListAlert(byId('datasets-error'), text);
  }

  function failed(error) {
    showError(classifiers.failureText(error));
  }

  function refresh() {
    var serial = ++requestSerial;
    return Promise.all([webui.api.get(catalogue), webui.api.get('/api/datasets')]).then(function (results) {
      if (serial !== requestSerial) {
        return;
      }
      var images = results[1].datasets.map(function (dataset) {
        dataset.kind = 'image';
        dataset.repo = dataset.source.address;
        return dataset;
      });
      entries = images.concat(results[0].entries);
      entries.forEach(makeRow);
      render();
    }).catch(function (error) {
      if (serial === requestSerial) {
        failed(error);
      }
    });
  }

  function perform(button, request) {
    showError('');
    button.disabled = true;
    request.then(refresh, function (error) {
      button.disabled = false;
      failed(error);
      refresh();
    });
  }

  function remove(entry, button, path) {
    webui.confirm({
      title: 'Delete this dataset?',
      text: 'Delete ' + classifiers.quoted(entry.name) + ' and its files from the server? This cannot be undone.',
      acceptLabel: 'Delete'
    }).then(function (accepted) {
      if (accepted) {
        perform(button, webui.api.del(path));
      }
    });
  }

  // Copy the pristine import controls before Classifiers restores its own form.
  // Distinct IDs keep labels, disabled reasons, radio groups and form state local to each dialog.
  function imageDialog(id, catalogueImage) {
    var element = webui.cloneTemplate('tpl-image-dataset-dialog');
    var title = webui.field(element, 'title');
    var controls = byId('classifiers-new').cloneNode(true);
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
    controls.querySelector('.result-actions').hidden = true;
    controls.querySelector('.classifiers-source').hidden = catalogueImage;
    title.id = id + '-title';
    element.id = id;
    element.setAttribute('aria-labelledby', title.id);
    webui.field(element, 'body').appendChild(controls);
    document.body.appendChild(element);
    if (catalogueImage) {
      control('classifiers-hub-form').hidden = true;
      control('classifiers-hub-address').readOnly = true;
      control('classifiers-hub-address-hint').hidden = true;
    }
    var modal = window.bootstrap.Modal.getOrCreateInstance(element);
    var opener = null;
    var form = webui.createImageDatasetForm({
      element: element, byId: control, catalogue: catalogueImage,
      isOpen: function () { return Boolean(opener); }, refresh: refresh
    });
    element.addEventListener('hidden.bs.modal', function () {
      form.close();
      if (!screen.hidden) {
        (opener.isConnected ? opener : byId('datasets-heading')).focus();
      }
      opener = null;
    });
    document.addEventListener('webui:route', function () {
      if (opener && screen.hidden) {
        modal.hide();
      }
    });
    return function (button, entry) {
      opener = button;
      title.textContent = entry ? 'Download ' + entry.name : 'Add an image dataset';
      modal.show();
      form.open(entry ? entry.repo : '');
    };
  }

  var addImage = imageDialog('add-image-dataset', false);
  var downloadImage = imageDialog('download-image-dataset', true);
  byId('datasets-add').addEventListener('click', function () {
    addImage(this);
  });

  function makeRow(entry) {
    var row = webui.cloneTemplate('tpl-dataset-entry');
    entry.row = row;
    var description = [];
    var image = entry.kind === 'image';
    var path = image ? classifiers.datasetPath(entry.id) : catalogue + '/' + encodeURIComponent(entry.id);
    var link = webui.field(row, 'classifier');
    var hub = webui.field(row, 'hub');
    if (entry.repo) {
      hub.hidden = false;
      hub.textContent = entry.repo + ' on Hugging Face ↗';
      hub.href = 'https://huggingface.co/datasets/' + entry.repo;
    }
    if (entry.state) {
      description.push(classifiers.count(entry.picture_count, 'picture'),
        classifiers.count(entry.category_count, 'class', 'classes'));
      if (entry.in_use) {
        description.push('In use');
      }
      if (entry.state === 'ready') {
        link.hidden = false;
        link.href = classifiers.networkHash(entry.id);
        link.textContent = 'Train with it';
      } else {
        description.push(entry.state === 'receiving' ? 'Receiving pictures' : 'Incomplete');
      }
    } else if (image) {
      description.push('Choose how many pictures to download per class.');
      var imageButton = webui.field(row, 'download');
      imageButton.hidden = false;
      imageButton.setAttribute('aria-haspopup', 'dialog');
      imageButton.textContent = 'Download…';
      imageButton.onclick = function () { downloadImage(imageButton, entry); };
    }
    if (entry.stored_bytes != null) {
      description.push(webui.formatBytes(entry.stored_bytes) + ' on disk');
      var deleteButton = webui.field(row, 'delete');
      deleteButton.hidden = false;
      webui.setDisabledReason(deleteButton, 'busy', entry.in_use ? 'A training uses this dataset.'
        : entry.state === 'receiving' ? 'The server is receiving pictures.' : null);
      deleteButton.onclick = function () { remove(entry, deleteButton, path); };
    } else if (!image) {
      description.push(webui.formatBytes(entry.download_bytes) + ' download');
      if (entry.job_id) {
        var cancel = webui.field(row, 'cancel');
        cancel.hidden = false;
        cancel.onclick = function () { perform(cancel, webui.jobs.cancel(entry.job_id)); };
      } else {
        var download = webui.field(row, 'download');
        download.hidden = false;
        download.onclick = function () {
          perform(download, webui.api.post(path + '/download').then(function () {
            return webui.jobs.refresh();
          }));
        };
      }
    }
    webui.fillFields(row, { name: entry.name, type: types[entry.kind], description: description.join(' · ') });
  }

  function progress() {
    entries.forEach(function (entry) {
      if (entry.job_id) {
        var job = webui.jobs.find(entry.job_id);
        webui.fillFields(entry.row, { progress: job ? webui.jobProgressText(job) : 'Starting…' });
      }
    });
  }

  function byteCount(entry) {
    return entry.stored_bytes != null ? entry.stored_bytes : entry.download_bytes || Infinity;
  }

  function place(group, matches) {
    byId('datasets-' + group).hidden = !matches.length;
    webui.placeRows(byId('datasets-' + group + '-list'), matches.map(function (entry) { return entry.row; }));
  }

  function render() {
    var query = byId('datasets-search').value.trim().toLowerCase();
    var kind = screen.querySelector('input[name="datasets-type"]:checked').value;
    var sort = byId('datasets-sort').value;
    var downloaded = byId('datasets-downloaded').checked;
    var totalBytes = 0;
    var installed = [];
    var available = [];
    var matches = entries.filter(function (entry) {
      return (kind === 'all' || entry.kind === kind) &&
        (entry.name + ' ' + (entry.repo || '')).toLowerCase().includes(query);
    });
    if (sort === 'name') {
      matches.sort(function (a, b) { return a.name.localeCompare(b.name); });
    } else if (sort === 'size') {
      matches.sort(function (a, b) { return byteCount(a) - byteCount(b); });
    }
    matches.forEach(function (entry) {
      if (entry.stored_bytes != null) {
        installed.push(entry);
        totalBytes += entry.stored_bytes;
      } else if (!downloaded) {
        available.push(entry);
      }
    });
    place('installed', installed);
    place('available', available);
    byId('datasets-empty').hidden = Boolean(installed.length || available.length);
    webui.setTextIfChanged(byId('datasets-summary'), classifiers.count(installed.length, 'dataset') +
      ' on the server · ' + webui.formatBytes(totalBytes) + (downloaded ? '' : ' · ' + available.length + ' available'));
    progress();
  }

  function open() {
    if (!screen.hidden) {
      showError('');
      refresh();
    }
  }

  screen.addEventListener('input', render);
  document.addEventListener('webui:route', open);
  document.addEventListener('webui:server-restart', open);
  webui.connection.subscribe(function (lost) {
    if (!lost) {
      open();
    }
  });
  webui.jobs.subscribe(function (store, changes) {
    if (screen.hidden) {
      return;
    }
    var changed = false;
    changes.forEach(function (change) {
      var job = change.job;
      if (job.kind === 'dataset_download' || job.kind === 'training') {
        changed = true;
        if (job.kind === 'dataset_download' && job.state === 'failed') {
          showError(job.error || webui.api.INTERNAL_ERROR_TEXT);
        }
      }
    });
    // The first jobs poll reports no changes, even if a listed download has already ended.
    if (changed || (store.hasLoaded && entries.some(function (entry) {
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
