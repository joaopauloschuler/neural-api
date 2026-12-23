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
  var external = byId('dataset-pictures-external');
  var partInputs = element.querySelectorAll('[name="dataset-pictures-part"]');
  var modal = window.bootstrap.Modal.getOrCreateInstance(element);
  // The largest class has at least this many times the training pictures of the smallest.
  var IMBALANCE_RATIO_MIN = 5;
  var PICTURES_PER_STEP = 12;
  var datasetId = '';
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
    deletionCheck = null;
    status.textContent = warning.textContent = body.textContent = '';
    status.hidden = warning.hidden = tableBox.hidden = retry.hidden = area.hidden = external.hidden = true;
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
    webui.setTextIfChanged(classifyReason, reason || 'Press a picture to classify it.');
  }

  function classifyPicture(url, position) {
    var className = classes[classIndex].name;
    var refusal = webui.classifyView.takePicture({
      url: url,
      name: className + ', ' + (part === 'training' ? 'training' : 'held-out') + ' picture ' + (position + 1) + '.png',
      className: className,
      part: part
    });
    if (refusal) {
      classifyReason.textContent = refusal;
      webui.announce(refusal);
    }
  }

  function showMore() {
    var serial = gridSerial;
    var total = partCount();
    var shownCount = Math.min(grid.children.length + PICTURES_PER_STEP, total);
    for (var position = grid.children.length; position < shownCount; position++) {
      var tile = document.createElement('li');
      var button = document.createElement('button');
      var picture = document.createElement('img');
      var url = classifiers.datasetPath(datasetId) + '/pictures/' + classIndex + '/' + part + '/' + position;
      picture.loading = 'lazy';
      picture.alt = 'Picture ' + (position + 1).toLocaleString('en-US');
      picture.onerror = onPictureError.bind(null, tile, serial);
      button.type = 'button';
      button.title = 'Classify this picture';
      button.setAttribute('aria-label', button.title + ': ' + picture.alt);
      button.setAttribute('aria-describedby', classifyReason.id);
      button.onclick = classifyPicture.bind(null, url, position);
      button.appendChild(picture);
      tile.appendChild(button);
      grid.appendChild(tile);
      picture.src = url;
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
    if (!dataset.external) {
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
    byId('dataset-pictures-title').textContent = dataset.name;
    modal.show();
    load();
  };
})();
