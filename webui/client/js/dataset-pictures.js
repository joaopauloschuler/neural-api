// The dialog that shows what an image dataset holds. Datasets and Train open it from their rows.
(function () {
  'use strict';

  var webui = window.webui;
  var classifiers = webui.classifiers;
  var store = webui.checkpoints;
  var change = webui.datasetPictureChange;
  var byId = webui.byId;
  var element = byId('dataset-pictures');
  var status = byId('dataset-pictures-status');
  var warning = byId('dataset-pictures-imbalance');
  var tableBox = byId('dataset-pictures-table');
  var body = byId('dataset-pictures-classes');
  var retry = byId('dataset-pictures-retry');
  var area = byId('dataset-pictures-area');
  var grid = byId('dataset-pictures-grid');
  var classifyReason = byId('dataset-pictures-classify-reason');
  var countLine = byId('dataset-pictures-count');
  var more = byId('dataset-pictures-more');
  var checkButton = byId('dataset-pictures-check');
  var external = byId('dataset-pictures-external');
  var partInputs = element.querySelectorAll('[name="dataset-pictures-part"]');
  var modal = window.bootstrap.Modal.getOrCreateInstance(element);
  var addButton = byId('dataset-pictures-add');
  var addForm = byId('dataset-add-form');
  var addClass = byId('dataset-add-class');
  var addFiles = byId('dataset-add-files');
  var addSubmit = byId('dataset-add-submit');
  var addGuard = webui.guardUpload(element, 'Stop adding pictures? The pictures added so far stay in the dataset.');
  var adder = webui.createDatasetAdd(byId('dataset-add-run'), { onAdded: function (picture, dataset) {
    updateDataset(dataset);
  }, onEnd: onAddEnd });
  // The largest class has at least this many times the training pictures of the smallest.
  var IMBALANCE_RATIO_MIN = 5;
  var PICTURES_PER_STEP = 12;
  var NAMES_PER_REQUEST_MAX = 100;
  var IN_USE_CHECK_MS = 3000;
  // The most pictures Classify takes at once.
  var SAMPLE_PICTURES_MAX = 50;
  var ADDED_PICTURES_MAX = 100;
  var ADD_IN_USE_TEXT = 'A training run, transform or check uses this dataset. Wait until it ends to add pictures.';
  var datasetId = '';
  var datasetName = '';
  var shownDataset = null;    // the dataset the dialog shows; null while it shows none
  var classes = [];           // its categories
  var classIndex = 0;
  var part = 'training';
  var openerButton = null;
  var requestSerial = 0;
  var group = change.createGroup(grid, byId('dataset-pictures-change-reason'), countLine);
  var gridSerial = 0;         // a new number for each class or part shown
  var gridRevision = 0;       // the revision of the dataset that the tiles belong to
  var lastFile = '';          // the last file name read from the list of the server
  var isReading = false;
  var inUseTimer = null;
  var datasetJobsKey = '';

  function showError(text) {
    classifiers.showListAlert(byId('dataset-pictures-error'), text);
  }

  // Every class has a training picture: the server refuses a dataset without one.
  function imbalanceText(categories) {
    var largest = categories[0];
    var smallest = categories[0];
    categories.forEach(function (category) {
      if (category.training > largest.training) {
        largest = category;
      }
      if (category.training < smallest.training) {
        smallest = category;
      }
    });
    var ratio = largest.training / smallest.training;
    if (ratio < IMBALANCE_RATIO_MIN) {
      return '';
    }
    var smallestName = classifiers.quoted(smallest.name);
    return classifiers.quoted(largest.name) + ' has ' + (Number.isInteger(ratio) ? '' : 'about ') +
      Math.round(ratio).toLocaleString('en-US') + ' times as many training pictures as ' + smallestName +
      '. The classifier may recognise ' + smallestName + ' less well.';
  }

  function clearGrid() {
    // The focused control hides, so the line that counts the pictures takes the focus.
    if (grid.contains(document.activeElement) || document.activeElement === more) {
      countLine.focus();
    }
    change.clearGroup(group);
    countLine.textContent = lastFile = '';
    more.hidden = true;
    gridSerial++;
    isReading = false;
  }

  function clear() {
    showError('');
    clearGrid();
    hideAddForm();
    webui.datasetCheck.hide();
    change.hide();
    window.clearTimeout(inUseTimer);
    shownDataset = null;
    status.textContent = warning.textContent = body.textContent = '';
    status.hidden = warning.hidden = tableBox.hidden = retry.hidden = area.hidden = external.hidden =
      checkButton.hidden = addButton.hidden = true;
  }

  function showDeleted() {
    requestSerial++;
    // The focused control hides, so the dialog keeps the focus.
    element.focus();
    clear();
    showError('This dataset was deleted.');
  }

  function partCount() {
    return classes[classIndex][part === 'training' ? 'training' : 'held_out'];
  }

  // The picture buttons wait for a usable classifier; one line says why, or what a press does.
  function renderClassifyReason() {
    var reason = !store.reply ? 'Reading the list of models…'
      : adder.isRunning() ? 'Wait until the pictures are added, or press Stop.'
      : store.onDisk('classify').length ? '' : 'Train a classifier first to classify these pictures.';
    grid.querySelectorAll('.dataset-picture-square button').forEach(function (button) {
      webui.setDisabledReason(button, 'model', reason);
    });
    // While the button is enabled, that line describes only the picture buttons.
    if (reason) {
      checkButton.setAttribute('aria-describedby', classifyReason.id);
    } else {
      checkButton.removeAttribute('aria-describedby');
    }
    webui.setDisabledReason(checkButton, 'model', reason);
    webui.setTextIfChanged(classifyReason, reason || 'Press a picture to classify it.');
  }

  function picturesPath(index, partName) {
    return classifiers.datasetPath(datasetId) + '/pictures/' + index + '/' + partName;
  }

  // A stored picture as Classify takes it.
  function storedPicture(index, partName, position) {
    var className = classes[index].name;
    return {
      url: picturesPath(index, partName) + '/' + position,
      name: className + ', ' + partName + ' picture ' + (position + 1) + '.png',
      className: className,
      part: partName
    };
  }

  function showRefusal(refusal) {
    if (refusal) {
      classifyReason.textContent = refusal;
      webui.announce(refusal);
    }
  }

  function classifyPicture(picture) {
    showRefusal(webui.classifyView.takePicture(picture));
  }

  // Up to SAMPLE_PICTURES_MAX held-out pictures, always the same ones of a dataset: one more of each class
  // per round, evenly spaced within the class; of more classes than that, evenly spaced classes.
  function heldOutSample() {
    var classCount = Math.min(classes.length, SAMPLE_PICTURES_MAX);
    var picked = [];
    for (var pick = 0; pick < classCount; pick++) {
      picked.push({ index: Math.floor(pick * classes.length / classCount), count: 0 });
    }
    var rounds = [];
    var sampleCount = 0;
    var isAdding = true;
    while (isAdding) {
      isAdding = false;
      picked.forEach(function (entry) {
        if (sampleCount < SAMPLE_PICTURES_MAX && entry.count < classes[entry.index].held_out) {
          rounds.push({ entry: entry, round: entry.count });
          entry.count++;
          sampleCount++;
          isAdding = true;
        }
      });
    }
    return rounds.map(function (item) {
      var heldOutCount = classes[item.entry.index].held_out;
      return storedPicture(item.entry.index, 'held-out', Math.floor(item.round * heldOutCount / item.entry.count));
    });
  }

  function sampleText(sampleCount) {
    var heldOutCount = classes.reduce(function (sum, category) {
      return sum + category.held_out;
    }, 0);
    var ofDataset = heldOutCount.toLocaleString('en-US') + ' held-out pictures of ' + classifiers.quoted(datasetName);
    if (sampleCount === heldOutCount) {
      return 'All ' + ofDataset + '.';
    }
    return 'A sample of ' + sampleCount + ' of the ' + ofDataset + ', spread evenly over ' +
      (classes.length > sampleCount ? sampleCount + ' of ' + classes.length.toLocaleString('en-US') + ' classes'
        : 'the classes') + '. This is not the held-out accuracy of the whole dataset.';
  }

  checkButton.onclick = function () {
    var pictures = heldOutSample();
    showRefusal(webui.classifyView.takeSample({ text: sampleText(pictures.length), pictures: pictures }));
  };

  // Sets every number of the dialog; the tiles stay.
  function showCounts() {
    classes.forEach(function (category, index) {
      var cells = body.rows[index].cells;
      webui.setTextIfChanged(cells[1], category.training.toLocaleString('en-US'));
      webui.setTextIfChanged(cells[2], category.held_out.toLocaleString('en-US'));
    });
    var imbalance = imbalanceText(classes);
    // Shown before it is filled, so a screen reader speaks the sentence.
    warning.hidden = !imbalance;
    webui.setTextIfChanged(warning, imbalance);
    if (group.tiles.length) {
      showPictureCount();
    }
  }

  function showPictureCount() {
    var total = partCount();
    var shownCount = group.tiles.filter(change.isInPlace).length;
    var hadFocus = document.activeElement === more;
    webui.setTextIfChanged(countLine, shownCount.toLocaleString('en-US') + ' of ' + classifiers.count(total, 'picture'));
    more.textContent = 'Show more';
    more.hidden = shownCount >= total;
    if (more.hidden && hadFocus) {
      countLine.focus();
    }
  }

  // Takes a newer reply for the shown dataset and keeps the chosen class, the part and the tiles.
  function updateDataset(dataset) {
    if (!shownDataset || dataset.id !== shownDataset.id || dataset.revision < shownDataset.revision) {
      return;
    }
    shownDataset = dataset;
    classes = dataset.categories;
    showCounts();
    change.update(dataset);
    webui.datasetCheck.update(dataset);
    renderAdd();
    watchUse();
  }

  // After a change made in this dialog the tiles are current, unless another tab changed pictures too.
  function onPictureChanged(dataset) {
    if (gridRevision === dataset.revision - 1) {
      gridRevision = dataset.revision;
    }
    updateDataset(dataset);
    // Undo draws a new picture button.
    renderClassifyReason();
  }

  function refreshDataset() {
    var serial = requestSerial;
    return webui.api.get(classifiers.datasetPath(datasetId)).then(function (reply) {
      if (serial === requestSerial) {
        updateDataset(reply.dataset);
      }
    }, function (error) {
      if (serial === requestSerial && error.status === 404) {
        showDeleted();
      } else if (serial === requestSerial) {
        watchUse();
      }
    });
  }

  // A transform preview reserves the dataset without a job, so only another read tells its end.
  function watchUse() {
    window.clearTimeout(inUseTimer);
    if (shownDataset && shownDataset.in_use && !shownDataset.external) {
      inUseTimer = window.setTimeout(refreshDataset, IN_USE_CHECK_MS);
    }
  }

  function addTile(file) {
    var category = classes[classIndex];
    var name = category.name + ', ' + part + ' picture ' + (group.tiles.length + 1).toLocaleString('en-US');
    var tilePart = part;
    change.addTile(group, {
      picture: change.pictureAt(classIndex, part, file),
      classIndex: classIndex,
      name: name,
      wrapImage: function (image, url) {
        var button = document.createElement('button');
        button.type = 'button';
        button.title = 'Classify this picture';
        button.setAttribute('aria-label', button.title + ': ' + name);
        button.setAttribute('aria-describedby', classifyReason.id);
        button.onclick = classifyPicture.bind(null, { url: url, name: name + '.png', className: category.name, part: tilePart });
        button.appendChild(image);
        return button;
      }
    });
  }

  // The names of the next pictures after lastFile. An undone move gives a picture a new last name, so the list can
  // name pictures that are shown already. isReloaded: the counts were just read.
  function showMore(isReloaded, tileCount) {
    if (isReading) {
      return;
    }
    isReading = true;
    var serial = gridSerial;
    var shownPictures = group.tiles.filter(change.isInPlace).map(function (tile) { return tile.picture; });
    var from = shownPictures.filter(function (picture) { return picture.place.file <= lastFile; }).length;
    var addCount = tileCount || PICTURES_PER_STEP;
    var count = Math.min(NAMES_PER_REQUEST_MAX, addCount + shownPictures.length - from);
    var path = picturesPath(classIndex, part) + '?from=' + from + '&count=' + count;
    if (!group.tiles.length) {
      countLine.textContent = 'Reading the pictures…';
    }
    change.retryOnce(function () {
      return webui.api.get(path);
    }).then(function (reply) {
      if (serial !== gridSerial) {
        return;
      }
      isReading = false;
      if (reply.revision !== gridRevision && !isReloaded) {
        reloadPictures();
        return;
      }
      gridRevision = reply.revision;
      var newFiles = reply.files.filter(function (file) {
        return shownPictures.indexOf(change.pictureAt(classIndex, part, file)) < 0;
      }).slice(0, addCount);
      newFiles.forEach(addTile);
      lastFile = newFiles.length ? newFiles[newFiles.length - 1] : reply.files[reply.files.length - 1] || lastFile;
      renderClassifyReason();
      showPictureCount();
    }, function (error) {
      if (serial !== gridSerial) {
        return;
      }
      isReading = false;
      if (error.code === 'dataset_not_found') {
        showDeleted();
        return;
      }
      countLine.textContent = classifiers.failureText(error);
      more.textContent = 'Try again';
      more.hidden = false;
    });
  }

  // Another tab changed pictures: reads the counts and the shown pictures again.
  function reloadPictures() {
    var serial = gridSerial;
    var tileCount = group.tiles.length + PICTURES_PER_STEP;
    isReading = true;
    refreshDataset().then(function () {
      if (serial === gridSerial) {
        clearGrid();
        showMore(true, Math.min(tileCount, NAMES_PER_REQUEST_MAX));
      }
    });
  }

  function showPictures() {
    clearGrid();
    byId('dataset-pictures-class').textContent = classes[classIndex].name;
    area.hidden = false;
    gridRevision = shownDataset.revision;
    showMore();
  }

  function chooseClass(index) {
    [classIndex, index].forEach(function (rowIndex) {
      var isChosen = rowIndex === index;
      body.rows[rowIndex].classList.toggle('table-active', isChosen);
      body.rows[rowIndex].querySelector('button').setAttribute('aria-pressed', String(isChosen));
    });
    classIndex = index;
    if (!adder.isRunning()) {
      addClass.value = String(index);
    }
    showPictures();
  }

  // The class name becomes the button that shows its pictures.
  function addClassButton(row, index) {
    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'text-button';
    button.textContent = row.cells[0].textContent;
    button.setAttribute('aria-pressed', 'false');
    button.onclick = chooseClass.bind(null, index);
    row.cells[0].replaceChildren(button);
  }

  // ---------------------------------------------------------------- adding pictures

  function hideAddForm() {
    addForm.hidden = true;
    addButton.setAttribute('aria-expanded', 'false');
    addFiles.value = '';
    if (!adder.isRunning()) {
      adder.clear();
    }
  }

  // Why no picture can be added now; the button says it while the form is closed, else the form's.
  function renderAdd() {
    var isRunning = adder.isRunning();
    var inUse = !isRunning && shownDataset && shownDataset.in_use ? ADD_IN_USE_TEXT : '';
    var fileCount = addFiles.files.length;
    byId('dataset-add-inputs').disabled = isRunning;
    webui.setDisabledReason(addButton, 'running', isRunning ? 'Wait until the pictures are added.' : '');
    webui.setDisabledReason(addButton, 'in-use', addForm.hidden ? inUse : '');
    webui.setDisabledReason(addSubmit, 'in-use', inUse);
    webui.setDisabledReason(addSubmit, 'files', isRunning ? true : !fileCount ? 'Choose the pictures first.'
      : fileCount > ADDED_PICTURES_MAX ? 'Choose up to ' + ADDED_PICTURES_MAX + ' pictures at once. You chose ' +
        fileCount.toLocaleString('en-US') + '.' : '');
    webui.setTextIfChanged(addSubmit, fileCount ? 'Add ' + classifiers.count(fileCount, 'picture') : 'Add pictures');
  }

  function showAddForm() {
    addClass.replaceChildren.apply(addClass, classes.map(function (category, index) {
      return new Option(category.name, String(index));
    }));
    addClass.value = String(classIndex);
    byId('dataset-add-part').value = 'auto';
    var sizeNote = byId('dataset-add-size-note');
    sizeNote.hidden = !classifiers.hasUniformResolution(shownDataset);
    sizeNote.textContent = 'Pictures are cropped and resized to ' + classifiers.datasetResolutionText(shownDataset) + ' px.';
    addForm.hidden = false;
    addButton.setAttribute('aria-expanded', 'true');
    renderAdd();
    addClass.focus();
  }

  function onAddEnd(result) {
    addGuard.setSending(false);
    if (!shownDataset || shownDataset.id !== result.datasetId) {
      adder.clear();
      renderAdd();
      renderClassifyReason();
      return;
    }
    if (result.error && result.error.code === 'dataset_not_found') {
      showDeleted();
      return;
    }
    // The browser cannot choose the same files again while they are still chosen.
    addFiles.value = '';
    renderAdd();
    renderClassifyReason();
    if (result.addedCount || result.isUnknown) {
      reloadPictures();
    } else {
      refreshDataset();
    }
  }

  addButton.onclick = function () {
    if (addForm.hidden) {
      showAddForm();
    } else {
      hideAddForm();
      renderAdd();
    }
  };
  byId('dataset-add-cancel').onclick = function () {
    hideAddForm();
    renderAdd();
    (addButton.disabled ? element : addButton).focus();
  };
  addFiles.onchange = function () {
    adder.clear();
    renderAdd();
  };
  addForm.onsubmit = function (event) {
    event.preventDefault();
    if (addSubmit.disabled) {
      return;
    }
    var pictures = Array.from(addFiles.files).map(function (file, position) {
      return { file: file, name: webui.fileChoice.displayName(file.name) || 'Picture ' + (position + 1),
        classIndex: Number(addClass.value) };
    });
    adder.start(datasetId, byId('dataset-add-part').value, pictures);
    addGuard.setSending(true);
    renderAdd();
    renderClassifyReason();
  };

  function showClasses(dataset) {
    var categories = dataset.categories;
    shownDataset = dataset;
    classes = categories;
    categories.forEach(function (category) {
      classifiers.appendTableRow(body, [category.name, category.training.toLocaleString('en-US'),
        category.held_out.toLocaleString('en-US')]);
    });
    external.hidden = !dataset.external;
    tableBox.classList.toggle('is-choosing', !dataset.external);
    tableBox.hidden = false;
    tableBox.scrollTop = 0;
    showCounts();
    change.show(dataset, { changed: onPictureChanged, gone: showCounts, refresh: refreshDataset, deleted: showDeleted });
    webui.datasetCheck.show(dataset);
    watchUse();
    if (!dataset.external) {
      checkButton.hidden = addButton.hidden = false;
      renderAdd();
      Array.prototype.forEach.call(body.rows, addClassButton);
      classIndex = 0;
      part = 'training';
      partInputs[0].checked = true;
      chooseClass(0);
    }
  }

  function load() {
    var serial = ++requestSerial;
    clear();
    status.hidden = false;
    status.textContent = 'Reading the classes…';
    webui.api.get(classifiers.datasetPath(datasetId)).then(function (reply) {
      if (serial === requestSerial) {
        clear();
        showClasses(reply.dataset);
      }
    }, function (error) {
      if (serial === requestSerial) {
        var isDeleted = error.status === 404;
        clear();
        showError(isDeleted ? 'This dataset was deleted.' : classifiers.failureText(error));
        retry.hidden = isDeleted;
      }
    });
  }

  partInputs.forEach(function (input) {
    input.onchange = function () {
      part = input.value;
      showPictures();
    };
  });
  more.onclick = function () {
    showMore();
  };

  store.subscribe(renderClassifyReason);

  // A job that starts or ends can reserve or free the dataset.
  webui.jobs.subscribe(function (jobs) {
    var key = jobs.jobs.filter(function (job) {
      return ['training', 'dataset_transform', 'classifier_check'].indexOf(job.kind) >= 0;
    }).map(function (job) {
      return job.id + ':' + webui.isActiveJob(job);
    }).join(',');
    var isChanged = key !== datasetJobsKey;
    datasetJobsKey = key;
    if (isChanged && shownDataset && !shownDataset.external) {
      refreshDataset();
    }
  });

  retry.onclick = function () {
    // The button hides while the request runs, so the dialog keeps the focus.
    element.focus();
    load();
  };

  element.addEventListener('hidden.bs.modal', function () {
    requestSerial++;
    adder.stop();
    clear();
    var isOpenerShown = openerButton.isConnected && openerButton.getClientRects().length;
    (isOpenerShown ? openerButton : document.querySelector('[data-screen]:not([hidden]) h1')).focus();
    openerButton = null;
  });
  document.addEventListener('webui:route', function () {
    addGuard.hide();
  });

  webui.openDatasetPictures = function (dataset, opener) {
    datasetId = dataset.id;
    openerButton = opener;
    datasetName = dataset.name;
    byId('dataset-pictures-title').textContent = datasetName;
    modal.show();
    load();
  };
})();
