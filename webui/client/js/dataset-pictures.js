// The dialog that shows what an image dataset holds. Datasets and Train open it from their rows.
(function () {
  'use strict';

  var webui = window.webui;
  var classifiers = webui.classifiers;
  var store = webui.checkpoints;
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
  // The largest class has at least this many times the training pictures of the smallest.
  var IMBALANCE_RATIO_MIN = 5;
  var PICTURES_PER_STEP = 12;
  // The most pictures Classify takes at once.
  var SAMPLE_PICTURES_MAX = 50;
  var datasetId = '';
  var datasetName = '';
  var classes = [];
  var classIndex = 0;
  var part = 'training';
  var openerButton = null;
  var requestSerial = 0;
  // Changes with the class, the part and the dataset, so late picture errors are dropped.
  var gridSerial = 0;
  var deletionCheck = null;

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
    gridSerial++;
    grid.textContent = countLine.textContent = '';
    more.hidden = true;
  }

  function clear() {
    showError('');
    clearGrid();
    webui.datasetCheck.hide();
    deletionCheck = null;
    status.textContent = warning.textContent = body.textContent = '';
    status.hidden = warning.hidden = tableBox.hidden = retry.hidden = area.hidden = external.hidden =
      checkButton.hidden = true;
  }

  function showDeleted() {
    requestSerial++;
    // The focused control hides, so the dialog keeps the focus.
    element.focus();
    clear();
    showError('This dataset was deleted.');
  }

  // Asks once for all pictures that fail together; true when the dataset is gone.
  function checkDeleted() {
    if (!deletionCheck) {
      var check = deletionCheck = webui.api.get(classifiers.datasetPath(datasetId)).then(function () {
        return false;
      }, function (error) {
        return error.status === 404;
      }).finally(function () {
        if (deletionCheck === check) {
          deletionCheck = null;
        }
      });
    }
    return deletionCheck;
  }

  function onPictureError(tile, serial) {
    if (serial !== gridSerial) {
      return;
    }
    checkDeleted().then(function (isDeleted) {
      if (serial !== gridSerial) {
        return;
      }
      if (isDeleted) {
        showDeleted();
      } else {
        if (tile.contains(document.activeElement)) {
          // The focused button goes, so the dialog keeps the focus.
          element.focus();
        }
        tile.textContent = 'This picture could not be read.';
      }
    });
  }

  function partCount() {
    return classes[classIndex][part === 'training' ? 'training' : 'held_out'];
  }

  // The picture buttons wait for a usable classifier; one line says why, or what a press does.
  function renderClassifyReason() {
    var reason = !store.reply ? 'Reading the list of models…'
      : store.onDisk('classify').length ? '' : 'Train a classifier first to classify these pictures.';
    grid.querySelectorAll('button').forEach(function (button) {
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

  // A stored picture as Classify takes it.
  function storedPicture(index, partName, position) {
    var className = classes[index].name;
    return {
      url: classifiers.datasetPath(datasetId) + '/pictures/' + index + '/' + partName + '/' + position,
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

  function showMore() {
    var serial = gridSerial;
    var total = partCount();
    var shownCount = Math.min(grid.children.length + PICTURES_PER_STEP, total);
    for (var position = grid.children.length; position < shownCount; position++) {
      var tile = document.createElement('li');
      var button = document.createElement('button');
      var picture = document.createElement('img');
      var stored = storedPicture(classIndex, part, position);
      picture.loading = 'lazy';
      picture.alt = 'Picture ' + (position + 1).toLocaleString('en-US');
      picture.onerror = onPictureError.bind(null, tile, serial);
      button.type = 'button';
      button.title = 'Classify this picture';
      button.setAttribute('aria-label', button.title + ': ' + picture.alt);
      button.setAttribute('aria-describedby', classifyReason.id);
      button.onclick = classifyPicture.bind(null, stored);
      button.appendChild(picture);
      tile.appendChild(button);
      grid.appendChild(tile);
      picture.src = stored.url;
    }
    renderClassifyReason();
    countLine.textContent = shownCount.toLocaleString('en-US') + ' of ' + classifiers.count(total, 'picture');
    more.hidden = shownCount === total;
  }

  function showPictures() {
    clearGrid();
    byId('dataset-pictures-class').textContent = classes[classIndex].name;
    area.hidden = false;
    showMore();
  }

  function chooseClass(index) {
    [classIndex, index].forEach(function (rowIndex) {
      var isChosen = rowIndex === index;
      body.rows[rowIndex].classList.toggle('table-active', isChosen);
      body.rows[rowIndex].querySelector('button').setAttribute('aria-pressed', String(isChosen));
    });
    classIndex = index;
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

  function showClasses(dataset) {
    var categories = dataset.categories;
    classes = categories;
    categories.forEach(function (category) {
      classifiers.appendTableRow(body, [category.name, category.training.toLocaleString('en-US'),
        category.held_out.toLocaleString('en-US')]);
    });
    external.hidden = !dataset.external;
    tableBox.classList.toggle('is-choosing', !dataset.external);
    tableBox.hidden = false;
    tableBox.scrollTop = 0;
    var imbalance = imbalanceText(categories);
    // Shown before it is filled, so a screen reader speaks the sentence.
    warning.hidden = !imbalance;
    warning.textContent = imbalance;
    webui.datasetCheck.show(dataset);
    if (!dataset.external) {
      checkButton.hidden = false;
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
    if (more.hidden) {
      countLine.focus();
    }
  };

  store.subscribe(renderClassifyReason);

  retry.onclick = function () {
    // The button hides while the request runs, so the dialog keeps the focus.
    element.focus();
    load();
  };

  element.addEventListener('hidden.bs.modal', function () {
    requestSerial++;
    clear();
    var isOpenerShown = openerButton.isConnected && openerButton.getClientRects().length;
    (isOpenerShown ? openerButton : document.querySelector('[data-screen]:not([hidden]) h1')).focus();
    openerButton = null;
  });
  document.addEventListener('webui:route', function () {
    modal.hide();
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
