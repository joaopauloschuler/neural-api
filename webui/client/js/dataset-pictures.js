// The dialog that shows what an image dataset holds. Datasets and Train open it from their rows.
(function () {
  'use strict';

  var webui = window.webui;
  var classifiers = webui.classifiers;
  var byId = webui.byId;
  var element = byId('dataset-pictures');
  var status = byId('dataset-pictures-status');
  var warning = byId('dataset-pictures-imbalance');
  var tableBox = byId('dataset-pictures-table');
  var body = byId('dataset-pictures-classes');
  var retry = byId('dataset-pictures-retry');
  var modal = window.bootstrap.Modal.getOrCreateInstance(element);
  // The largest class has at least this many times the training pictures of the smallest.
  var IMBALANCE_RATIO_MIN = 5;
  var datasetId = '';
  var openerButton = null;
  var requestSerial = 0;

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

  function clear() {
    showError('');
    status.textContent = warning.textContent = body.textContent = '';
    status.hidden = warning.hidden = tableBox.hidden = retry.hidden = true;
  }

  function showClasses(categories) {
    categories.forEach(function (category) {
      classifiers.appendTableRow(body, [category.name, category.training.toLocaleString('en-US'),
        category.held_out.toLocaleString('en-US')]);
    });
    tableBox.hidden = false;
    tableBox.scrollTop = 0;
    var imbalance = imbalanceText(categories);
    // Shown before it is filled, so a screen reader speaks the sentence.
    warning.hidden = !imbalance;
    warning.textContent = imbalance;
  }

  function load() {
    var serial = ++requestSerial;
    clear();
    status.hidden = false;
    status.textContent = 'Reading the classes…';
    webui.api.get(classifiers.datasetPath(datasetId)).then(function (reply) {
      if (serial === requestSerial) {
        clear();
        showClasses(reply.dataset.categories);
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
