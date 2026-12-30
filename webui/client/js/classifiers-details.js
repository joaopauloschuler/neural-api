// Training details of a saved classifier (#classifiers/details/<model id>): its epochs, settings and
// trainings from GET /api/classifier-training/<model id>. classifiers.js calls open and close.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var store = webui.checkpoints;
  var training = webui.classifierTraining;

  var view = null;          // {modelId, details, isListed}; null while closed
  var epochPanel = training.createEpochPanel('classifiers-details');

  function parts() {
    return webui.classifiers;
  }

  function detailsHash(modelId) {
    return '#classifiers/details/' + encodeURIComponent(modelId);
  }

  function setState(state) {
    byId('classifiers-details').setAttribute('data-state', state);
  }

  function showSaveError(text) {
    parts().showListAlert(byId('classifiers-details-save-error'), text);
  }

  function showUnavailable(text) {
    view.details = null;
    setState('unusable');
    webui.setTextIfChanged(byId('classifiers-details-unavailable-text'), text);
  }

  function renderFacts(details) {
    webui.setTextIfChanged(byId('classifiers-details-facts'), [
      details.dataset ? 'Trained on ' + parts().quoted(details.dataset.name) : '',
      training.bestText(details) || training.heldOutText(details),
      parts().count(details.epoch_count, 'epoch'),
      'trained ' + parts().addedText(details.trained_ms, webui.jobs.serverNow())
    ].filter(Boolean).join(' · '));
  }

  function renderEpochs() {
    epochPanel.render(view.modelId, view.details, view.details.best_epoch);
  }

  // Drawn again when the optimizers' names arrive; until then a row shows the optimizer's id.
  function renderSettings(details) {
    var first = (details.stretches || [])[0];
    parts().fillRows('classifiers-details-settings', training.SETTINGS.map(function (setting) {
      return [setting.label, training.settingText(setting, details)];
    }).concat([
      ['Input size', webui.classifierNetwork.inputText(details) + ' px'],
      ['Network', training.networkText(details)],
      ['Starting point', training.startText(details)]
    ]).concat(details.start_from && first && first.reused_from
      ? [['First starting point', training.startText(first)]] : []));
    renderStretches(details.stretches || []);
  }

  // Each training the model went through; the column of its epochs stands for the Epochs setting.
  function renderStretches(stretches) {
    var settings = training.SETTINGS.filter(function (setting) {
      return setting.key !== 'epochs';
    });
    byId('classifiers-details-stretch-section').hidden = stretches.length < 2;
    var head = byId('classifiers-details-stretch-head');
    while (head.children.length < settings.length + 2) {
      var cell = head.appendChild(document.createElement('th'));
      cell.scope = 'col';
      cell.className = 'text-end';
      cell.textContent = settings[head.children.length - 3].label;
    }
    parts().fillRows('classifiers-details-stretch-list', stretches.map(function (stretch) {
      var lastEpoch = stretch.first_epoch + stretch.epoch_count - 1;
      return [stretch.epoch_count === 1 ? String(lastEpoch) : stretch.first_epoch + ' to ' + lastEpoch,
        typeof stretch.dataset.name === 'string' && stretch.dataset.name || 'not recorded'
      ].concat(settings.map(function (setting) {
        return training.settingText(setting, stretch);
      }));
    }));
  }

  // The list of models tells of a rename or removal while the view is open. A model just trained can
  // be missing from it at first, so only one that was listed counts as deleted.
  function followModel() {
    if (!view || !view.details) {
      return;
    }
    var entry = store.find(view.modelId);
    if (entry) {
      view.isListed = true;
      webui.setTextIfChanged(byId('classifiers-details-name'), entry.name);
    } else if (view.isListed) {
      showUnavailable('This model was deleted.');
    }
  }

  function open(modelId) {
    var current = { modelId: modelId, details: null, isListed: false };
    view = current;
    setState('loading');
    showSaveError('');
    webui.classifierFile.renderSaveButtons();
    webui.setTextIfChanged(byId('classifiers-details-status'), 'Reading the training details…');
    webui.api.get('/api/classifier-training/' + encodeURIComponent(modelId)).then(function (reply) {
      if (view !== current) {
        return;
      }
      current.details = reply.training;
      // The chart takes the width of its box, so the box shows first.
      setState('ready');
      webui.setTextIfChanged(byId('classifiers-details-name'), current.details.classifier.name);
      byId('classifiers-details-view-model').href = webui.checkpointParts.paneHash('classify', modelId);
      renderFacts(current.details);
      webui.setTextIfChanged(byId('classifiers-details-own-input'), webui.classifierNetwork.inputText(current.details));
      byId('classifiers-details-legacy').hidden = !current.details.is_legacy_input;
      byId('classifiers-details-example-box').hidden = Boolean(current.details.is_legacy_input);
      byId('classifiers-details-no-epochs').hidden = (current.details.epochs || []).length > 0;
      epochPanel.reset();
      renderEpochs();
      renderSettings(current.details);
      followModel();
      training.loadInfo().then(function () {
        if (view === current && current.details) {
          renderSettings(current.details);
        }
      }, function () {});
    }, function (error) {
      if (view === current) {
        showUnavailable(parts().failureText(error));
      }
    });
  }

  function close() {
    view = null;
  }

  webui.classifierFile.wireSaveButton(byId('classifiers-details-save'), function () {
    return view && view.modelId;
  }, showSaveError);
  store.subscribe(followModel);
  var resizeFrame = 0;
  window.addEventListener('resize', function () {
    window.cancelAnimationFrame(resizeFrame);
    resizeFrame = window.requestAnimationFrame(function () {
      if (view && view.details) {
        renderEpochs();
      }
    });
  });

  webui.classifierDetails = { open: open, close: close, hash: detailsHash };
})();
