// Starting point, training settings, progress and the Trainings list. classifiers.js supplies
// the route and the server decides which models and datasets can train together.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var designer = webui.classifierNetwork;

  var SVG_NS = 'http://www.w3.org/2000/svg';
  // An epoch ending is announced when the last one was this long ago (and always the first and last).
  var EPOCH_ANNOUNCE_MS = 30000;
  var CHART_HEIGHT = 220;
  var CHART_MARGIN = { left: 46, right: 14, top: 10, bottom: 30 };
  // Markers on every epoch only while they stay apart.
  var CHART_MARKERS_MAX = 60;
  var CHART_TICKS_MAX = 8;
  var COMPARE_MAX = 4;
  var TICK_STEPS = [1, 2, 5, 10, 20, 25, 50, 100];
  var OPTIMIZER_AFRESH_TEXT = 'The optimizer starts afresh on the saved weights. The first new epoch may lose' +
    ' a little accuracy before it gains again.';
  var REUSE_TEXT = 'All layers are trained further. The class layer starts from new weights.';
  // The number boxes: key of the request, defaults and limits (<key>_min, <key>_max).
  var FIELDS = [
    { key: 'learning_rate', inputId: 'classifiers-train-learning-rate', isInteger: false, isMore: false },
    { key: 'epochs', inputId: 'classifiers-train-epochs', isInteger: true, isMore: false },
    { key: 'batch_size', inputId: 'classifiers-train-batch-size', isInteger: true, isMore: false },
    { key: 'learning_rate_decay', inputId: 'classifiers-train-learning-rate-decay', isInteger: false, isMore: true },
    { key: 'l2_decay', inputId: 'classifiers-train-l2-decay', isInteger: false, isMore: true },
    { key: 'momentum', inputId: 'classifiers-train-momentum', isInteger: false, isMore: true },
    { key: 'colour_shift', inputId: 'classifiers-train-colour-shift', isInteger: false, isMore: true }
  ];
  var NOT_RECORDED = 'not recorded';
  // The settings of Compare runs and Training details; type (default number) and isNullable say
  // which recorded values can be shown; missing: what a record from before the setting trained with.
  var SETTINGS = [
    { key: 'optimizer', label: 'Optimizer', type: 'string', textOf: function (id) {
      return (optimizerOf(id) || { name: id }).name;
    } },
    { key: 'learning_rate', label: 'Learning rate' },
    { key: 'learning_rate_decay', label: 'Learning rate decay' },
    { key: 'l2_decay', label: 'L2 decay' },
    { key: 'momentum', label: 'Momentum', isNullable: true, textOf: function (value) {
      return value === null ? 'not used' : String(value);
    } },
    { key: 'epochs', label: 'Epochs', textOf: function (value, result) {
      return value + (result.start_from ? ' more' : '');
    } },
    { key: 'batch_size', label: 'Batch size' },
    { key: 'flip', label: 'Flip', type: 'boolean', textOf: function (value) {
      return value ? 'on' : 'off';
    } },
    { key: 'grey', label: 'Grey copies', type: 'boolean', missing: true, textOf: function (value) {
      return value ? 'on' : 'off';
    } },
    { key: 'colour_shift', label: 'Random colour change', missing: 0 }
  ];

  var isStarted = false;
  var view = null;          // the route and its validated starting point or fresh network
  var infoRequest = null;   // the promise of GET /api/classifier-training
  var info = null;          // its answer
  var hasListAskedInfo = false; // the Trainings list asks once, not at every poll after a failure
  var dataset = null;       // GET /api/datasets/<id> of the view, or null when it could not be read
  var formDatasetId = '';   // the dataset the form's values belong to
  var refused = null;       // {box, text}: a value the server refused, until the box changes
  var isSending = false;
  var startedJob = null;    // the job of the last Start, shown at once when its route opens
  var tracked = null;       // {id, job, watcher, epochCount, announcedMs, hasFocus, isNew}
  var sentForms = {};       // the form as it was at each Start of this page, by job id
  var isFormFocusWanted = false;
  var epochPanel = createEpochPanel('classifiers-train');
  var trainingRows = {};    // Trainings list rows by job id
  var comparedIds = [];     // job ids; the position gives the curve's colour and dashes, null is free
  var comparedKey = '';     // what the comparison shows

  function parts() {
    return webui.classifiers;
  }

  function percentText(rate) {
    return parts().percentText(rate);
  }

  function secondsText(seconds) {
    return seconds < 10 ? seconds.toFixed(1) + ' s' : webui.formatDuration(seconds * 1000);
  }

  // Every digit: two settings that differ must not read the same.
  function exactNumberText(value) {
    return value.toLocaleString('en-US', { maximumFractionDigits: 20 });
  }

  function setState(state) {
    byId('classifiers-train').setAttribute('data-state', state);
  }

  function optimizerOf(id) {
    return (info ? info.optimizers : []).filter(function (optimizer) {
      return optimizer.id === id;
    })[0] || null;
  }

  function chosenOptimizer() {
    return optimizerOf(byId('classifiers-train-optimizer').value);
  }

  // ---------------------------------------------------------------- the form

  // Return null when the server can supply the default for an empty box.
  function reducedDefault(key) {
    if (key === 'batch_size') {
      var pictures = trainingPictureCount();
      return pictures < info.defaults.batch_size ? pictures : null;
    }
    if (key === 'epochs' && view.point && view.point.more_epochs_max < info.defaults.epochs) {
      return view.point.more_epochs_max;
    }
    return null;
  }

  function defaultOf(key) {
    if (key === 'learning_rate') {
      return chosenOptimizer() ? chosenOptimizer().learning_rate : info.defaults.learning_rate;
    }
    var reduced = reducedDefault(key);
    return reduced === null ? info.defaults[key] : reduced;
  }

  function isMomentumUsed() {
    return Boolean(chosenOptimizer() && chosenOptimizer().uses_momentum);
  }

  function trainingPictureCount() {
    return (dataset.categories || []).reduce(function (sum, category) {
      return sum + category.training;
    }, 0);
  }

  function heldOutPictureCount() {
    return (dataset.categories || []).reduce(function (sum, category) {
      return sum + category.held_out;
    }, 0);
  }

  function decayHelpText() {
    var decay = info.defaults.learning_rate_decay;
    var staircase = info.staircase_epochs;
    var factor = Math.round(Math.pow(1 - decay, staircase) * 1000) / 1000;
    return 'The part taken off the learning rate per epoch, applied every ' + staircase + ' epochs at once' +
      (decay > 0 ? ': the default ' + webui.formatSettingValue(decay) + ' multiplies it by ' + factor + ' every ' +
      staircase + ' epochs' : '') + '. 0 keeps the learning rate as it is.';
  }

  // Ranges, the defaults as placeholders (the learning rate's follows the optimizer) and momentum's state.
  function applyLimits() {
    FIELDS.forEach(function (fieldInfo) {
      var box = byId(fieldInfo.inputId);
      box.setAttribute('data-min', String(info.limits[fieldInfo.key + '_min']));
      box.setAttribute('data-max', String(info.limits[fieldInfo.key + '_max']));
      box.placeholder = webui.formatSettingValue(defaultOf(fieldInfo.key));
    });
    var momentumBox = byId('classifiers-train-momentum');
    var users = info.optimizers.filter(function (optimizer) {
      return optimizer.uses_momentum;
    }).map(function (optimizer) {
      return optimizer.name;
    });
    momentumBox.disabled = !isMomentumUsed();
    webui.setTextIfChanged(byId('classifiers-train-momentum-reason'), isMomentumUsed() ? ''
      : 'Only ' + users.join(' and ') + ' uses momentum; ' + (chosenOptimizer() ? chosenOptimizer().name : 'this optimizer') +
      ' does not, so this box is off.');
    webui.setTextIfChanged(byId('classifiers-train-learning-rate-decay-help'), decayHelpText());
  }

  function fillOptimizers() {
    var select = byId('classifiers-train-optimizer');
    if (select.options.length) {
      return;
    }
    info.optimizers.forEach(function (optimizer) {
      var option = document.createElement('option');
      option.value = optimizer.id;
      option.textContent = optimizer.name;
      select.appendChild(option);
    });
  }

  function clearRefused() {
    if (refused) {
      refused.box.classList.remove('is-invalid');
      refused.box.removeAttribute('aria-invalid');
    }
    refused = null;
  }

  function showStartError(title, text) {
    byId('classifiers-train-error').hidden = !title;
    webui.setTextIfChanged(byId('classifiers-train-error-title'), title || '');
    webui.setTextIfChanged(byId('classifiers-train-error-text'), text || '');
  }

  // settings: {optimizer, flip, grey, <key>: number or null}; name: the model name box.
  function writeForm(settings, name) {
    byId('classifiers-train-optimizer').value = settings.optimizer;
    byId('classifiers-train-flip').checked = settings.flip;
    byId('classifiers-train-grey').checked = settings.grey;
    FIELDS.forEach(function (fieldInfo) {
      var value = settings[fieldInfo.key];
      byId(fieldInfo.inputId).value = value === null || value === undefined ? '' : String(value);
    });
    byId('classifiers-train-name').value = name;
    byId('classifiers-train-more').open = FIELDS.some(function (fieldInfo) {
      return fieldInfo.isMore && byId(fieldInfo.inputId).value !== '';
    }) || settings.flip !== info.defaults.flip || settings.grey !== info.defaults.grey;
    clearRefused();
    showStartError('');
  }

  // Every number box empty.
  function defaultSettings() {
    return { optimizer: info.defaults.optimizer, flip: info.defaults.flip, grey: info.defaults.grey };
  }

  function writeDefaults() {
    writeForm(defaultSettings(), byId('classifiers-train-name').value);
    byId('classifiers-train-more').open = false;
  }

  // ---------------------------------------------------------------- the starting point

  // Both the Train more shortcut and a continued training form check the model with the server.
  function loadContinuation(modelId, datasetId) {
    var path = '/api/classifier-training?start_from=' + encodeURIComponent(modelId) +
      (datasetId ? '&dataset=' + encodeURIComponent(datasetId) : '');
    return webui.api.get(path).then(function (reply) {
      if (!reply.start_from || reply.start_from.id !== modelId) {
        return { error: 'The program could not verify the selected model.' };
      }
      if (!reply.start_from.more_epochs_max) {
        return { error: 'This model has reached the training epoch limit.', datasets: reply.datasets };
      }
      var answer = { point: reply.start_from, datasets: reply.datasets || [],
        resizeDataset: reply.resize_dataset };
      if (!answer.datasets.length) {
        var size = designer.inputText(answer.point);
        answer.error = answer.resizeDataset
          ? parts().quoted(answer.resizeDataset.name) + ' has the right classes. This model needs every picture to be ' +
            size + ' px.'
          : 'No ready dataset has ' + size + ' px pictures and the same class names in the same order as this model.';
      }
      return answer;
    }, function (error) {
      return { error: parts().failureText(error) };
    });
  }

  // The form that reuses a model's layers: the server says whether they can be reused.
  function loadReused(modelId) {
    return webui.api.get('/api/classifier-training?reuse_from=' + encodeURIComponent(modelId)).then(function (reply) {
      return reply.reuse_from && reply.reuse_from.id === modelId ? { point: reply.reuse_from }
        : { error: 'The program could not verify the selected model.' };
    }, function (error) {
      return { error: parts().failureText(error) };
    });
  }

  // Without datasetId the form takes the first dataset that fits, the original before the others.
  function trainMore(modelId, datasetId) {
    window.location.hash = datasetId ? parts().trainHash(datasetId, modelId)
      : '#classifiers/continue/' + encodeURIComponent(modelId);
  }

  // The starting point cards that take a trained model: the list of the server's answer each offers.
  function modelCards() {
    return [
      { radio: byId('classifiers-train-start-model'), isReuse: false, listName: 'starting_points',
        help: 'These models match the dataset\'s width, height and class names in the same order.',
        emptyText: 'No trained model can continue on this dataset. Models need ' +
          parts().datasetResolutionText(dataset) + ' pictures and the same class names in the same order.' },
      { radio: byId('classifiers-train-start-reuse'), isReuse: true, listName: 'reuse_points',
        help: 'These models match the dataset\'s width and height. Their classes can be different.',
        emptyText: 'No trained model has layers to reuse on this dataset. Models need ' +
          parts().datasetResolutionText(dataset) + ' pictures.' }
    ];
  }

  function chosenCard() {
    return modelCards().filter(function (card) {
      return card.radio.checked;
    })[0] || null;
  }

  // The models of the chosen card, once the server's answer is there; modelId is selected if listed.
  function fillStartModels(modelId) {
    var card = chosenCard();
    var select = byId('classifiers-train-start-select');
    select.textContent = '';
    if (!card) {
      return;
    }
    webui.setTextIfChanged(byId('classifiers-train-start-help'), card.help);
    (view.startLists ? view.startLists[card.listName] : []).forEach(function (point) {
      var option = document.createElement('option');
      option.value = point.id;
      option.textContent = point.name + ' (' + designer.inputText(point) + ' · ' +
        parts().count(point.epochs_done, 'epoch') + ')';
      select.appendChild(option);
    });
    if (modelId) {
      select.value = modelId;
    }
  }

  function renderStartChoice() {
    var card = chosenCard();
    var select = byId('classifiers-train-start-select');
    byId('classifiers-train-start-details').hidden = !card || card.radio.disabled;
    markStepTwo(Boolean(card));
    var next = byId('classifiers-start-next');
    webui.setTextIfChanged(next, card ? 'Next: train' : 'Next: network');
    var mismatch = card && !select.value && view.resizeModel &&
      designer.mismatchReason(dataset, view.resizeModel);
    designer.setTransformLink(byId('classifiers-start-transform'), mismatch && dataset, view.resizeModel);
    var problem = mismatch || card && card.radio.disabled ||
      'The selected model is unavailable. Choose another model or start from scratch.';
    webui.setDisabledReason(next, 'model', card && !select.value ? problem : '');
  }

  function prepareStart(current) {
    modelCards().forEach(function (card) {
      card.radio.checked = Boolean(current.modelId) && card.isReuse === Boolean(current.isReuse);
      webui.setDisabledReason(card.radio, 'models', 'Reading the trained models…');
    });
    byId('classifiers-train-start-nothing').checked = !current.modelId;
    current.startLists = null;
    fillStartModels('');
    setState('chosen');
    renderStartChoice();
    webui.api.get('/api/classifier-training?dataset=' + encodeURIComponent(dataset.id)).then(function (reply) {
      if (view !== current) {
        return;
      }
      current.startLists = {
        starting_points: (reply.starting_points || []).filter(function (point) {
          return point.more_epochs_max > 0;
        }),
        reuse_points: reply.reuse_points || []
      };
      modelCards().forEach(function (card) {
        webui.setDisabledReason(card.radio, 'models', current.startLists[card.listName].length ? '' : card.emptyText);
      });
      fillStartModels(current.modelId);
      renderStartChoice();
    }, function (error) {
      if (view === current) {
        var text = 'Could not read the trained models. ' + parts().failureText(error);
        modelCards().forEach(function (card) {
          webui.setDisabledReason(card.radio, 'models', text);
        });
      }
    });
  }

  function onStartChange(event) {
    var card = chosenCard();
    view.resizeModel = null;
    if (event.target.name === 'classifiers-train-start') {
      fillStartModels('');
    }
    view.modelId = card ? byId('classifiers-train-start-select').value : '';
    view.isReuse = Boolean(card && card.isReuse);
    window.history.replaceState(window.history.state, '', parts().startHash(dataset.id, view.modelId, view.isReuse));
    renderStartChoice();
  }

  function nextFromStart() {
    if (view && view.mode === 'start' && !byId('classifiers-start-next').disabled) {
      designer.goTo(view.modelId ? parts().trainHash(dataset.id, view.modelId, view.isReuse)
        : parts().networkHash(dataset.id));
    }
  }

  function renderStartDatasets(datasets) {
    byId('classifiers-train-start-dataset-box').hidden = datasets.length < 2;
    var select = byId('classifiers-train-start-dataset');
    select.textContent = '';
    datasets.forEach(function (candidate) {
      var option = document.createElement('option');
      option.value = candidate.id;
      option.textContent = candidate.name + ' · ' + designer.inputText(candidate) +
        (candidate.is_trained_on ? ' (the original dataset)' : '');
      select.appendChild(option);
    });
    select.value = dataset.id;
  }

  function renderStart() {
    var point = view.point;
    var reused = view.reused;
    var summary;
    if (reused) {
      summary = 'Reuse the layers of ' + parts().quoted(reused.name) + ' (' + designer.networkWords(reused.network) +
        ' at ' + designer.inputText(reused) + '). Training saves a new model and leaves the original unchanged.';
    } else if (point) {
      summary = 'Continue ' + parts().quoted(point.name) + ' from epoch ' + point.start_epoch +
        (point.network ? ' using ' + designer.networkWords(point.network) : '') + ' at ' + designer.inputText(point) +
        '. Training saves a new model and leaves the original unchanged.';
    } else {
      summary = 'Start from scratch with ' + designer.networkWords(view.network) + ' at ' +
        designer.inputText(view.network) + '.';
    }
    webui.setTextIfChanged(byId('classifiers-train-network'), summary);
    byId('classifiers-train-start-link').href = parts().startHash(dataset.id, view.modelId, Boolean(reused));
    var note = reused ? REUSE_TEXT : point ? OPTIMIZER_AFRESH_TEXT : '';
    byId('classifiers-train-network-link').hidden = Boolean(point || reused);
    byId('classifiers-train-start-note').hidden = !note;
    webui.setTextIfChanged(byId('classifiers-train-start-note'), note);
    renderStartDatasets(view.datasets || []);
    webui.setTextIfChanged(byId('classifiers-train-epochs-label'), point ? 'More epochs' : 'Epochs');
    webui.setTextIfChanged(byId('classifiers-train-epochs-so-far'), point ? point.start_epoch.toLocaleString('en-US') +
      ' so far' : '');
    var epochs = reducedDefault('epochs');
    var epochsHelp = point ? 'How many more times training goes through' +
      ' all the training pictures. The epochs are numbered on from ' + (point.start_epoch + 1) + ', and the learning' +
      ' rate is the one these settings give at epoch ' + (point.start_epoch + 1) + '.'
      : 'How many times training goes through all the training pictures.';
    webui.setTextIfChanged(byId('classifiers-train-epochs-help'), epochsHelp + (epochs === null ? ''
      : ' The default is ' + epochs + ', the most this model can take.'));
    var batchSize = reducedDefault('batch_size');
    webui.setTextIfChanged(byId('classifiers-train-batch-size-help'),
      'How many pictures the network sees before each change of its weights.' + (batchSize === null ? ''
      : ' The default is ' + batchSize + ', the number of training pictures in this dataset.'));
    var bestNote = point && point.start_epoch < point.epochs_done ? 'The saved model is the one of its best epoch, ' +
      point.start_epoch + ' of ' + point.epochs_done + '; training goes on from there.' : '';
    webui.setTextIfChanged(byId('classifiers-train-best-note'), bestNote);
    byId('classifiers-train-best-note').hidden = !bestNote;
  }

  // Step 2 is not needed while a trained model is the starting point: its network is the model's.
  function markStepTwo(isSkipped) {
    var item = byId('classifiers-step-network');
    if (isSkipped) {
      item.setAttribute('data-skipped', '');
    } else {
      item.removeAttribute('data-skipped');
    }
    webui.setTextIfChanged(byId('classifiers-step-network-note'), isSkipped ? '(use the model’s network)' : '');
  }

  // The reason Start waits, '' when the form can go.
  function startReason() {
    if (view.networkProblem) {
      return view.networkProblem;
    }
    var point = view.point;
    var moreEpochs = webui.readNumberBox(byId('classifiers-train-epochs'), true).value;
    if (point && moreEpochs !== null && moreEpochs > point.more_epochs_max) {
      return parts().quoted(point.name) + ' can take at most ' + parts().count(point.more_epochs_max, 'more epoch') +
        ' (a model trains at most ' + info.limits.chain_epochs_max.toLocaleString('en-US') + ' epochs in all).';
    }
    var nameProblem = webui.checkpointParts.addedNameProblem(byId('classifiers-train-name').value);
    if (nameProblem) {
      return nameProblem;
    }
    var badField = FIELDS.filter(function (fieldInfo) {
      var box = byId(fieldInfo.inputId);
      return !box.disabled && !webui.readNumberBox(box, fieldInfo.isInteger).isValid;
    })[0];
    if (badField) {
      return webui.numberBoxReason(byId(badField.inputId), badField.isInteger,
        badField.isMore ? 'under More settings' : 'in the training settings', 'the default');
    }
    var batchSize = webui.readNumberBox(byId('classifiers-train-batch-size'), true).value;
    var trainingCount = trainingPictureCount();
    if (batchSize !== null && batchSize > trainingCount) {
      return 'The batch size (' + batchSize + ') is larger than the ' + trainingCount + ' training pictures of this' +
        ' dataset. Choose ' + trainingCount + ' or less.';
    }
    return refused ? refused.text : '';
  }

  // readNumberBox sets each box's is-invalid from its text: a box the server refused is marked again.
  function validate() {
    webui.setDisabledReason(byId('classifiers-train-start'), 'form', view && view.isReady ? startReason() : true);
    if (refused) {
      refused.box.classList.add('is-invalid');
    }
  }

  function requestBody() {
    var body = view.point ? { dataset: dataset.id, start_from: view.point.id } :
      view.reused ? { dataset: dataset.id, reuse_from: view.reused.id } :
      designer.networkRequest(dataset.id, view.network);
    body.name = webui.checkpointParts.trimAddedName(byId('classifiers-train-name').value);
    body.optimizer = byId('classifiers-train-optimizer').value;
    body.flip = byId('classifiers-train-flip').checked;
    body.grey = byId('classifiers-train-grey').checked;
    FIELDS.forEach(function (fieldInfo) {
      var box = byId(fieldInfo.inputId);
      var number = webui.readNumberBox(box, fieldInfo.isInteger);
      var value = number.isValid && number.value === null ? reducedDefault(fieldInfo.key) : number.value;
      if (!box.disabled && value !== null) {
        body[fieldInfo.key] = value;
      }
    });
    return body;
  }

  // The box a refusal names: <field>_out_of_range, batch_size_too_large, name_invalid.
  function refusedBox(code) {
    if (code === 'name_invalid') {
      return byId('classifiers-train-name');
    }
    var key = code === 'batch_size_too_large' ? 'batch_size' : code.replace(/_out_of_range$/, '');
    var fieldInfo = FIELDS.filter(function (candidate) {
      return candidate.key === key;
    })[0];
    return fieldInfo ? byId(fieldInfo.inputId) : null;
  }

  function startTraining(event) {
    event.preventDefault();
    var startButton = byId('classifiers-train-start');
    var current = view;
    if (!current || !current.isReady || startButton.disabled || isSending) {
      return;
    }
    var hadFocus = byId('classifiers-train-form').contains(document.activeElement);
    isSending = true;
    webui.setDisabledReason(startButton, 'sending', 'Starting the training…');
    showStartError('');
    var snapshot = formSnapshot();
    var focusTarget = null;
    webui.api.post('/api/classifier-training', requestBody()).then(function (reply) {
      sentForms[reply.job.id] = snapshot;
      webui.jobs.refresh().catch(function () {});
      // A user who left the form meanwhile is not pulled back; Activity shows the training.
      if (view === current) {
        startedJob = { job: reply.job, hasFocus: hadFocus };
        window.location.replace(webui.jobScreenHash(reply.job));
      }
    }, function (error) {
      if (view !== current) {
        return;
      }
      if (['dataset_unavailable', 'dataset_resolution_mixed', 'input_size_mismatch'].indexOf(error.code) >= 0) {
        showUnavailable(parts().failureText(error), dataset, current.point || current.reused || current.network);
        return;
      }
      if (/^(start|reuse)_from/.test(error.code || '') || error.code === 'categories_differ' ||
          error.code === 'dataset_not_found' || error.code === 'dataset_not_ready') {
        showUnavailable(parts().failureText(error));
        return;
      }
      var box = error.code ? refusedBox(error.code) : null;
      clearRefused();
      if (box) {
        refused = { box: box, text: error.message };
        box.setAttribute('aria-invalid', 'true');
        if (byId('classifiers-train-more').contains(box)) {
          byId('classifiers-train-more').open = true;
        }
      }
      // role="alert" speaks it.
      showStartError('The training did not start.', parts().failureText(error));
      focusTarget = box || startButton;
    }).finally(function () {
      isSending = false;
      webui.setDisabledReason(startButton, 'sending', null);
      validate();
      if (focusTarget) {
        (focusTarget.disabled ? byId('classifiers-train-name') : focusTarget).focus();
      }
    });
  }

  // ---------------------------------------------------------------- the job

  // The starting model, network and settings of a run; hasInput adds the input size after the network.
  function settingsItems(job, hasInput) {
    var result = job.result || {};
    var settings = result.settings;
    var start = result.start_from;
    var items = [];
    if (start) {
      items.push('continued from ' + parts().quoted(start.name) + ' after its epoch ' + start.epochs);
    }
    if (result.reused_from) {
      items.push('reuses the layers of ' + parts().quoted(result.reused_from.name));
    }
    if (result.network) {
      items.push(designer.networkWords(result.network));
    }
    if (hasInput && result.input_width && result.input_height) {
      items.push('input ' + designer.inputText(result));
    }
    if (settings) {
      var optimizer = optimizerOf(settings.optimizer);
      items.push((optimizer ? optimizer.name : settings.optimizer) + ', learning rate ' +
        exactNumberText(settings.learning_rate));
      items.push(parts().count(settings.epochs, start ? 'more epoch' : 'epoch') + ', batch ' + settings.batch_size);
      items.push('flip ' + (settings.flip ? 'on' : 'off'));
      if (settingValue('grey', settings)) {
        items.push('grey copies on');
      }
      if (settingValue('colour_shift', settings)) {
        items.push('random colour change ' + exactNumberText(settings.colour_shift));
      }
    } else if (result.epoch_count) {
      // epoch_count includes the starting model's epochs.
      items.push(parts().count(result.epoch_count, 'epoch') + (start ? ' in total' : ''));
    }
    return items;
  }

  function settingsSummary(job) {
    var name = job.result && job.result.name || job.title;
    return ['Model ' + parts().quoted(name)].concat(settingsItems(job, true)).join(' · ');
  }

  // The recorded value, or the one a record from before the setting trained with.
  function settingValue(key, settings) {
    return key in settings ? settings[key] : SETTINGS.filter(function (setting) {
      return setting.key === key;
    })[0].missing;
  }

  // A setting of a training's result as words; result.settings can come from an old or damaged record.
  function settingText(setting, result) {
    var value = result.settings ? settingValue(setting.key, result.settings) : undefined;
    if (typeof value !== (setting.type || 'number') && !(setting.isNullable && value === null)) {
      return NOT_RECORDED;
    }
    return setting.textOf ? setting.textOf(value, result) : exactNumberText(value);
  }

  function networkText(result) {
    return result.network ? designer.networkWords(result.network) : NOT_RECORDED;
  }

  function startText(result) {
    var start = result.start_from;
    return start ? parts().quoted(start.name) + ' after its epoch ' + start.epochs
      : result.reused_from ? 'the layers of ' + parts().quoted(result.reused_from.name) : 'from scratch';
  }

  function heldOutText(result) {
    return 'held-out accuracy ' + percentText(result.best_held_out_accuracy) + ' on ' +
      result.held_out_counted + ' of ' + result.held_out_pictures + ' pictures';
  }

  function bestText(result) {
    return result.best_epoch ? heldOutText(result) + ' (epoch ' + result.best_epoch + ')' : '';
  }

  // continuedAt: the starting model's epoch count (0: from nothing); its next epoch is marked.
  function epochCells(epoch, bestEpoch, continuedAt) {
    var marks = [epoch.epoch === bestEpoch ? 'best' : '', continuedAt && epoch.epoch === continuedAt + 1
      ? 'continued here' : ''].filter(Boolean);
    return [epoch.epoch + (marks.length ? ' (' + marks.join(', ') + ')' : ''), percentText(epoch.training_accuracy),
      percentText(epoch.held_out_accuracy), epoch.learning_rate === undefined ? NOT_RECORDED
        : webui.formatSettingValue(epoch.learning_rate), epoch.seconds === undefined ? NOT_RECORDED
        : secondsText(epoch.seconds)];
  }

  function svgElement(name, attributes, text) {
    var element = document.createElementNS(SVG_NS, name);
    Object.keys(attributes).forEach(function (attributeName) {
      element.setAttribute(attributeName, String(attributes[attributeName]));
    });
    if (text !== undefined) {
      element.textContent = text;
    }
    return element;
  }

  // Epochs labelled on the x axis: 1 and the multiples of a round step, at most CHART_TICKS_MAX.
  function epochTicks(epochCount) {
    var step = TICK_STEPS.filter(function (candidate) {
      return epochCount / candidate <= CHART_TICKS_MAX;
    })[0] || Math.ceil(epochCount / CHART_TICKS_MAX);
    var ticks = [1];
    for (var epoch = step; epoch <= epochCount; epoch += step) {
      if (epoch > 1) {
        ticks.push(epoch);
      }
    }
    return ticks;
  }

  function chartWidth(box) {
    return Math.max(280, Math.round(box.clientWidth || 600));
  }

  // Accuracy lines ({series, words, key, epochs}) over the epochs as inline SVG, as wide as box.
  function renderChart(box, lines, epochCount, label, continuedAt) {
    var width = chartWidth(box);
    var plotWidth = width - CHART_MARGIN.left - CHART_MARGIN.right;
    var plotHeight = CHART_HEIGHT - CHART_MARGIN.top - CHART_MARGIN.bottom;
    function xOf(epoch) {
      return CHART_MARGIN.left + (epochCount <= 1 ? plotWidth / 2 : (epoch - 1) / (epochCount - 1) * plotWidth);
    }
    function yOf(rate) {
      return CHART_MARGIN.top + (1 - rate) * plotHeight;
    }
    var svg = svgElement('svg', {
      viewBox: '0 0 ' + width + ' ' + CHART_HEIGHT, width: width, height: CHART_HEIGHT, role: 'img',
      'aria-label': label
    });
    [0, 0.25, 0.5, 0.75, 1].forEach(function (rate) {
      svg.appendChild(svgElement('line', { class: 'training-chart-grid', x1: CHART_MARGIN.left, x2: width -
        CHART_MARGIN.right, y1: yOf(rate), y2: yOf(rate) }));
      svg.appendChild(svgElement('text', { class: 'training-chart-axis', x: CHART_MARGIN.left - 6, y: yOf(rate) + 4,
        'text-anchor': 'end' }, (rate * 100) + '%'));
    });
    epochTicks(epochCount).forEach(function (epoch) {
      svg.appendChild(svgElement('text', { class: 'training-chart-axis', x: xOf(epoch), y: CHART_HEIGHT - 10,
        'text-anchor': 'middle' }, String(epoch)));
    });
    svg.appendChild(svgElement('text', { class: 'training-chart-axis', x: CHART_MARGIN.left - 12, y: CHART_HEIGHT - 10,
      'text-anchor': 'end' }, 'epoch'));
    if (continuedAt && epochCount > 1) {
      var continuedX = xOf(continuedAt + 0.5);
      svg.appendChild(svgElement('line', { class: 'training-chart-continued', x1: continuedX, x2: continuedX,
        y1: CHART_MARGIN.top, y2: CHART_HEIGHT - CHART_MARGIN.bottom }));
      svg.appendChild(svgElement('text', { class: 'training-chart-axis', x: continuedX + 4, y: CHART_MARGIN.top + 12 },
        'continued'));
    }
    lines.forEach(function (line) {
      svg.appendChild(svgElement('polyline', { class: 'training-chart-line', 'data-series': line.series,
        points: line.epochs.map(function (epoch) {
          return xOf(epoch.epoch).toFixed(1) + ',' + yOf(epoch[line.key]).toFixed(1);
        }).join(' ') }));
      if (line.epochs.length <= CHART_MARKERS_MAX) {
        line.epochs.forEach(function (epoch) {
          var dot = svgElement('circle', { class: 'training-chart-dot', 'data-series': line.series,
            cx: xOf(epoch.epoch).toFixed(1), cy: yOf(epoch[line.key]).toFixed(1), r: 4 });
          dot.appendChild(svgElement('title', {}, 'Epoch ' + epoch.epoch + ': ' + line.words + ' ' +
            percentText(epoch[line.key])));
          svg.appendChild(dot);
        });
      }
    });
    box.textContent = '';
    box.appendChild(svg);
  }

  // The "Accuracy per epoch" section whose element ids start with prefix. reset() makes the next
  // render(sourceId, result, bestEpoch) draw all again; sourceId names the training or model shown.
  function createEpochPanel(prefix) {
    var drawn = null;       // what the table and chart show: {sourceId, rowCount, bestEpoch, width}

    // The table gets the new epochs' rows (all again when the best mark moved); the chart is drawn
    // again only when the epoch count or its box's width changed.
    function render(sourceId, result, bestEpoch) {
      var epochs = result.epochs || [];
      var body = byId(prefix + '-epoch-list');
      var chart = byId(prefix + '-chart');
      byId(prefix + '-epoch-section').hidden = !epochs.length;
      if (!epochs.length) {
        body.textContent = '';
        chart.textContent = '';
        drawn = null;
        return;
      }
      var continuedAt = result.start_from ? result.start_from.epochs : 0;
      var note = continuedAt ? (continuedAt === 1 ? 'Epoch 1 is ' : 'Epochs 1 to ' + continuedAt + ' are ') +
        parts().quoted(result.start_from.name) + '\'s, carried over; this training continued it from epoch ' +
        (continuedAt + 1) + '.' : '';
      webui.setTextIfChanged(byId(prefix + '-continued-note'), note);
      byId(prefix + '-continued-note').hidden = !note;
      var width = chartWidth(chart);
      var isSameSource = drawn && drawn.sourceId === sourceId;
      var firstNewRow = isSameSource && drawn.bestEpoch === bestEpoch ? drawn.rowCount : 0;
      if (!firstNewRow) {
        body.textContent = '';
      }
      epochs.slice(firstNewRow).forEach(function (epoch) {
        parts().appendTableRow(body, epochCells(epoch, bestEpoch, continuedAt));
      });
      if (!(isSameSource && drawn.rowCount === epochs.length && drawn.width === width)) {
        renderChart(chart, [
          { key: 'training_accuracy', series: 'training', words: 'training accuracy', epochs: epochs },
          { key: 'held_out_accuracy', series: 'held-out', words: 'held-out accuracy', epochs: epochs }
        ], Math.max(result.epoch_count || 1, epochs.length),
        'Chart of the training and held-out accuracy per epoch; the table below gives the same numbers.', continuedAt);
      }
      drawn = { sourceId: sourceId, rowCount: epochs.length, bestEpoch: bestEpoch, width: width };
    }

    return {
      render: render,
      reset: function () {
        drawn = null;
      }
    };
  }

  function renderEpochs(job) {
    var result = job.result || {};
    epochPanel.render(job.id, result, webui.isActiveJob(job) ? 0 : result.best_epoch);
  }

  // Start, each ended epoch when the last such sentence is EPOCH_ANNOUNCE_MS old, and the last epoch.
  function announceProgress(job, previousJob) {
    var result = job.result || {};
    var epochCount = (result.epochs || []).length;
    if (!previousJob && !tracked.isNew) {
      return;
    }
    if (!previousJob || previousJob.state !== job.state) {
      if (job.state === 'running') {
        webui.announce('Training started.');
      } else if (job.state === 'queued') {
        webui.announce('The training waits. ' + webui.jobProgressText(job) + '.');
      }
      return;
    }
    if (epochCount > tracked.epochCount && tracked.epochCount >= 0) {
      var last = result.epochs[epochCount - 1];
      var nowMs = Date.now();
      if (epochCount === 1 || epochCount === result.epoch_count || nowMs - tracked.announcedMs >= EPOCH_ANNOUNCE_MS) {
        tracked.announcedMs = nowMs;
        webui.announce('Epoch ' + last.epoch + ' of ' + result.epoch_count + ' ended: held-out accuracy ' +
          percentText(last.held_out_accuracy) + '.');
      }
    }
  }

  function renderHeader(job) {
    var name = dataset ? dataset.name : job && job.result && job.result.dataset ? job.result.dataset.name : '';
    webui.setTextIfChanged(byId('classifiers-train-heading'), 'Dataset ' + parts().quoted(name));
    webui.setTextIfChanged(byId('classifiers-train-dataset-summary'), dataset
      ? parts().datasetResolutionText(dataset) + ' · ' +
        parts().count((dataset.categories || []).length, 'class', 'classes') + ' · ' +
        parts().count(trainingPictureCount(), 'picture') + ' for training · ' + heldOutPictureCount().toLocaleString('en-US') +
        ' held out'
      : 'This dataset is no longer in the list of datasets.');
  }

  // What Stop does, true whenever it takes effect (a Stop during an epoch's held-out pass waits for it).
  function stopNoteText(job) {
    var result = job.result || {};
    if (job.state === 'queued') {
      return 'Nothing is trained yet: removing it from the queue keeps nothing.';
    }
    return 'Stop keeps the best model of the epochs that have ended when it takes effect' +
      (result.best_epoch ? ' (so far epoch ' + result.best_epoch + ').' : '; none has ended yet.');
  }

  function renderRunning(job) {
    var result = job.result || {};
    var stopButton = byId('classifiers-train-stop');
    var isQueued = job.state === 'queued';
    var isStopping = job.cancel_requested || tracked.isStopping;
    setState(job.state);
    renderHeader(job);
    webui.setTextIfChanged(byId('classifiers-train-settings-summary'), settingsSummary(job));
    var heading = isQueued ? 'Waiting' : job.step_count > 0 ? job.detail : job.detail || 'Starting';
    webui.setTextIfChanged(byId('classifiers-train-epoch-text'), isStopping ? 'Stopping…' : heading);
    webui.setTextIfChanged(byId('classifiers-train-progress-text'), isQueued ? webui.jobProgressText(job)
      : job.step_count > 0 ? 'Batch ' + job.step + ' of ' + job.step_count : '');
    webui.setTextIfChanged(byId('classifiers-train-progress-eta'), job.state === 'running'
      ? [webui.jobElapsedText(job), isStopping ? '' : webui.jobEtaText(job)].filter(Boolean).join(' · ') : '');
    webui.setProgress(byId('classifiers-train-progress-bar'), job.state === 'running' && job.fraction > 0
      ? job.fraction : null);
    webui.setTextIfChanged(byId('classifiers-train-best'), bestText(result) ? 'Best so far: ' + bestText(result) + '.'
      : '');
    webui.setTextIfChanged(byId('classifiers-train-stop-label'), isQueued ? 'Remove from the queue' : 'Stop');
    webui.setTextIfChanged(byId('classifiers-train-stop-note'), tracked.stopError || stopNoteText(job));
    webui.setDisabledReason(stopButton, 'stopping', isStopping
      ? 'The training is stopping: the program ends it after the batch or held-out pass under way.' : null);
    renderEpochs(job);
  }

  // Only a saved model can continue, including one kept after Stop.
  function renderWhere(job) {
    var where = byId('classifiers-train-where');
    var classifyLink = byId('classifiers-train-classify');
    var modelLink = byId('classifiers-train-view-model');
    var result = job.result || {};
    var classifier = result.classifier;
    var hasModel = Boolean(classifier && classifier.id);
    where.hidden = !hasModel;
    classifyLink.hidden = !hasModel;
    modelLink.hidden = !hasModel;
    byId('classifiers-train-continue').hidden = !hasModel;
    var scratchReason = '';
    if (!result.network || !result.input_width || !result.input_height) {
      scratchReason = 'To train from scratch, choose a network in step 2. This training has no record of the network' +
        ' or its size.';
    } else if (!resultForm(job)) {
      scratchReason = 'The program no longer has the settings for this training.';
    }
    webui.setDisabledReason(byId('classifiers-train-from-scratch'), 'training', scratchReason);
    if (!hasModel) {
      return;
    }
    where.textContent = 'WebUI saved ' + parts().quoted(classifier.name) + ' in Models. Train from scratch uses new' +
      ' weights. Train more uses this model’s saved weights. Both save a separate model.';
    classifyLink.href = webui.classifyView.hash(classifier.id);
    modelLink.href = webui.checkpointParts.paneHash('classify', classifier.id);
  }

  var RUN_STATE_WORDS = { running: 'Running', done: 'Done', failed: 'Failed', cancelled: 'Stopped' };
  var END_HEADINGS = { done: 'Training ended', cancelled: 'Training stopped', failed: 'Training failed' };

  function renderEnded(job) {
    var result = job.result || {};
    setState(job.state);
    renderHeader(job);
    webui.setTextIfChanged(byId('classifiers-train-settings-summary'), settingsSummary(job));
    webui.setTextIfChanged(byId('classifiers-train-end-heading'), END_HEADINGS[job.state]);
    var text = job.state === 'failed' ? job.error || result.summary : result.summary;
    if (!text && job.state === 'cancelled') {
      text = 'It was removed from the queue before it started, so nothing was kept.';
    }
    webui.setTextIfChanged(byId('classifiers-train-end-text'), text || 'It ended without a reason.');
    renderWhere(job);
    renderEpochs(job);
    return text;
  }

  // The view no longer shows the tracked training: no more watching, and Activity announces it again.
  function release() {
    if (tracked) {
      tracked.watcher.stop();
      webui.jobs.unfollow(tracked.id);
    }
    tracked = null;
  }

  function isViewShowing(current) {
    return Boolean(view) && view.jobId === String(current.id) && !byId('classifiers-train').hidden;
  }

  // The end is announced only when this page saw the training wait or run, also from another screen.
  function finishJob(current, job) {
    var wasSeenActive = current.job !== null && webui.isActiveJob(current.job);
    var hadFocus = current.hasFocus || document.activeElement === byId('classifiers-train-stop');
    current.watcher.stop();
    current.job = job;
    current.isStopping = false;
    var text = renderEnded(job);
    webui.setDisabledReason(byId('classifiers-train-stop'), 'stopping', null);
    if (wasSeenActive) {
      webui.announce(END_HEADINGS[job.state] + '. ' + (text || ''));
    }
    if (hadFocus && isViewShowing(current)) {
      byId('classifiers-train-end-heading').focus();
    }
    webui.jobs.refresh().catch(function () {});
  }

  function showUnavailable(text, transformDataset, input) {
    if (view) {
      view.isReady = false;
    }
    validate();
    setState('unusable');
    webui.setTextIfChanged(byId('classifiers-train-unavailable-text'), text);
    designer.setTransformLink(byId('classifiers-train-unavailable-transform'), transformDataset, input);
  }

  // Watches job jobId of the view's dataset (firstJob: the answer of this page's Start). The watch
  // goes on while another screen shows, so the end is announced; release() ends it.
  function attach(datasetId, jobId, firstJob, hasFocus) {
    release();
    var current = { id: Number(jobId), datasetId: datasetId, job: null, watcher: null, epochCount: -1,
      announcedMs: 0, hasFocus: hasFocus, isNew: Boolean(firstJob), isConfirmed: false, isStopping: false,
      stopError: '' };
    tracked = current;
    // Only a training of this dataset is shown (and followed); another id in the address is refused.
    function isConfirmed(job) {
      if (current.isConfirmed) {
        return true;
      }
      if (job.kind === 'training' && job.result && job.result.dataset && job.result.dataset.id === datasetId) {
        current.isConfirmed = true;
        webui.jobs.follow(current.id);
        return true;
      }
      current.watcher.stop();
      tracked = null;
      showUnavailable('This address names no training of this dataset. Open a training from the list of' +
        ' trainings on the Train Image Classifiers screen.');
      return false;
    }
    function onJob(job) {
      if (tracked !== current || !isConfirmed(job)) {
        return;
      }
      current.hasFocus = current.hasFocus || document.activeElement === byId('classifiers-train-stop');
      announceProgress(job, current.job);
      current.job = job;
      current.epochCount = ((job.result || {}).epochs || []).length;
      renderRunning(job);
    }
    current.watcher = { stop: function () {}, pollNow: function () {} };
    if (firstJob) {
      onJob(firstJob);
      if (hasFocus) {
        byId('classifiers-train-stop').focus({ preventScroll: true });
      }
    }
    if (tracked !== current) {
      return;
    }
    current.watcher = webui.watchJob(current.id, {
      onUpdate: onJob,
      onFinish: function (job) {
        if (tracked === current && isConfirmed(job)) {
          finishJob(current, job);
        }
      },
      onError: function (error) {
        if (tracked !== current) {
          return;
        }
        release();
        showUnavailable(error.status === 404 ? 'The program no longer knows this training: it was restarted, or' +
          ' many newer tasks have ended since.' : parts().failureText(error));
      }
    });
  }

  function stopTraining() {
    if (!tracked || !tracked.job) {
      return;
    }
    var current = tracked;
    current.hasFocus = current.hasFocus || document.activeElement === byId('classifiers-train-stop');
    current.isStopping = true;
    current.stopError = '';
    renderRunning(current.job);
    webui.jobs.cancel(current.id).then(function () {
      current.watcher.pollNow();
    }, function (error) {
      current.isStopping = false;
      current.stopError = parts().failureText(error);
      if (tracked === current && current.job && webui.isActiveJob(current.job)) {
        renderRunning(current.job);
      }
      webui.announce(current.stopError);
    });
  }

  // The box texts, optimizer, flip, grey copies and name as the form holds them.
  function formSnapshot() {
    var snapshot = { optimizer: byId('classifiers-train-optimizer').value, flip: byId('classifiers-train-flip').checked,
      grey: byId('classifiers-train-grey').checked, name: byId('classifiers-train-name').value };
    FIELDS.forEach(function (fieldInfo) {
      snapshot[fieldInfo.key] = byId(fieldInfo.inputId).value;
    });
    return snapshot;
  }

  // Prefer the original box texts. After reload, use the actual batch size and leave defaults empty.
  function resultForm(job) {
    var sent = view && view.lastJob === job ? view.lastForm : sentForms[job.id];
    var settings = job.result && job.result.settings;
    if (sent || !settings) {
      return sent;
    }
    var optimizer = optimizerOf(settings.optimizer);
    var snapshot = { optimizer: settings.optimizer, flip: settings.flip,
      grey: settingValue('grey', settings), name: job.result.name || '' };
    FIELDS.forEach(function (fieldInfo) {
      var value = settings[fieldInfo.key];
      var defaultValue = fieldInfo.key === 'learning_rate' && optimizer ? optimizer.learning_rate
        : info.defaults[fieldInfo.key];
      snapshot[fieldInfo.key] = value === null || value === undefined ||
        Math.abs(value - defaultValue) <= 1e-7 * Math.abs(defaultValue) ? '' : String(value);
    });
    return snapshot;
  }

  // Reuse the settings on the same dataset. A continuation always starts from the result's saved model.
  function openResultForm(event) {
    var current = view;
    var job = current && (current.lastJob || tracked && tracked.job);
    if (!job || !job.result || !isViewShowing(job)) {
      return;
    }
    var snapshot = resultForm(job);
    function restoreForm() {
      formDatasetId = snapshot ? current.datasetId : '';
      if (snapshot) {
        writeForm(snapshot, snapshot.name);
      }
      isFormFocusWanted = true;
    }
    if (event.currentTarget.id === 'classifiers-train-continue') {
      var classifier = job.result.classifier;
      if (classifier && classifier.id) {
        restoreForm();
        trainMore(classifier.id);
      }
      return;
    }
    if (!snapshot) {
      return;
    }
    designer.takeNetwork(job.result, function () {
      return view === current;
    }).then(function (choice) {
      if (view !== current || !choice) {
        return;
      }
      restoreForm();
      designer.goTo(parts().trainHash(current.datasetId), choice);
    }, function (error) {
      if (view === current) {
        showUnavailable(parts().failureText(error));
      }
    });
  }

  // ---------------------------------------------------------------- open / close

  function loadInfo() {
    if (!infoRequest) {
      infoRequest = webui.api.get('/api/classifier-training').then(function (reply) {
        info = reply;
        fillOptimizers();
        renderTrainings();
        return reply;
      }, function (error) {
        infoRequest = null;
        throw error;
      });
    }
    return infoRequest;
  }

  function showNetworkProblem(text, canTransform) {
    view.networkProblem = text;
    byId('classifiers-train-network-problem').hidden = !text;
    webui.setTextIfChanged(byId('classifiers-train-network-reason'), text);
    designer.setTransformLink(byId('classifiers-train-transform'), canTransform && dataset, view.network);
    validate();
  }

  // A direct link and a restored history entry may never have passed the editor's last check.
  function checkFreshNetwork(current) {
    function isCurrent() {
      return view === current;
    }
    var mismatch = designer.mismatchReason(dataset, current.network);
    if (mismatch) {
      showNetworkProblem(mismatch, true);
      return;
    }
    showNetworkProblem('Checking the network…');
    designer.checkNetwork(dataset.id, current.network, isCurrent).then(function (answer) {
      if (isCurrent()) {
        showNetworkProblem(answer.is_valid ? '' : answer.error.message);
      }
    }, function (error) {
      if (isCurrent()) {
        showNetworkProblem('Could not check the network. ' + parts().failureText(error));
      }
    });
  }

  function prepareForm() {
    if (formDatasetId !== dataset.id) {
      writeForm(defaultSettings(), dataset.name);
      formDatasetId = dataset.id;
    }
    if (view.mode === 'fresh') {
      view.network = designer.captureChoice(dataset);
      if (!view.network) {
        showUnavailable('The program cannot restore this network. Choose the network again.');
        return;
      }
    }
    view.isReady = true;
    applyLimits();
    byId('classifiers-train-network-link').setAttribute('href', parts().networkHash(dataset.id));
    renderStart();
    if (view.network) {
      checkFreshNetwork(view);
    } else {
      showNetworkProblem('');
    }
    setState('ready');
    if (isFormFocusWanted) {
      isFormFocusWanted = false;
      byId('classifiers-train-name').focus();
    }
  }

  function datasetRequest(datasetId) {
    return webui.api.get(parts().datasetPath(datasetId)).then(function (reply) {
      return reply.dataset;
    });
  }

  // Check a shortcut or explicit pair before showing training settings. Only a shortcut picks a dataset.
  function open(current) {
    ensureStarted();
    view = current;
    markStepTwo(current.mode === 'continue' || current.mode === 'reuse');
    webui.setDisabledReason(byId('classifiers-start-next'), 'model', true);
    designer.setTransformLink(byId('classifiers-train-unavailable-transform'));
    validate();
    if (!current.modelId || current.mode === 'start' && current.isReuse) {
      openDataset(current);
      return;
    }
    release();
    setState('loading');
    webui.setTextIfChanged(byId('classifiers-train-status'), 'Checking the trained model and its datasets…');
    if (current.mode === 'reuse') {
      loadReused(current.modelId).then(function (answer) {
        if (view !== current) {
          return;
        }
        if (answer.error) {
          showUnavailable(answer.error);
          return;
        }
        current.reused = answer.point;
        openDataset(current);
      });
      return;
    }
    loadContinuation(current.modelId, current.datasetId).then(function (answer) {
      if (view !== current) {
        return;
      }
      if (answer.resizeDataset && answer.resizeDataset.id === current.datasetId) {
        current.resizeModel = answer.point;
      }
      if (current.mode === 'start') {
        openDataset(current);
        return;
      }
      if (answer.error && (!answer.point || !current.datasetId)) {
        showUnavailable(answer.error, answer.resizeDataset, answer.point);
        return;
      }
      if (!current.datasetId) {
        current.datasetId = answer.datasets[0].id;
        window.history.replaceState(null, '', parts().trainHash(current.datasetId, current.modelId));
      }
      current.point = answer.point;
      current.datasets = answer.datasets;
      openDataset(current);
    });
  }

  function openDataset(current) {
    var datasetId = current.datasetId;
    var jobId = current.jobId;
    var shownJob = startedJob && String(startedJob.job.id) === jobId ? startedJob : null;
    startedJob = null;
    var isKept = tracked && tracked.datasetId === datasetId && String(tracked.id) === jobId;
    if (!isKept) {
      release();
    }
    if (dataset && dataset.id !== datasetId) {
      dataset = null;
    }
    epochPanel.reset();
    if (isKept && tracked.job) {
      (webui.isActiveJob(tracked.job) ? renderRunning : renderEnded)(tracked.job);
    } else if (!shownJob) {
      setState('loading');
      webui.setTextIfChanged(byId('classifiers-train-status'), jobId ? 'Reading the training…' : 'Reading the dataset…');
    }
    var datasetAnswer = dataset && dataset.id === datasetId && shownJob ? Promise.resolve(dataset)
      : datasetRequest(datasetId);
    if (shownJob) {
      attach(datasetId, jobId, shownJob.job, shownJob.hasFocus);
    }
    // The network line waits until the kept network is checked against the server's layer kinds.
    Promise.all([current.mode === 'start' ? null : loadInfo(), datasetAnswer.catch(function (error) {
      return { error: error };
    }), current.mode === 'fresh' ? designer.ready() : null]).then(function (answers) {
      if (view !== current) {
        return;
      }
      var datasetReply = answers[1];
      dataset = datasetReply.error ? null : datasetReply;
      if (jobId) {
        if (!tracked) {
          attach(datasetId, jobId, null, false);
        } else if (tracked.job) {
          renderHeader(tracked.job);
        }
        return;
      }
      if (!dataset) {
        showUnavailable(datasetReply.error.status === 404 ? 'There is no such dataset; it may have been deleted.'
          : parts().failureText(datasetReply.error));
      } else if (dataset.id !== datasetId) {
        showUnavailable('The program could not verify the selected dataset.');
      } else if (!parts().canTrainDataset(dataset)) {
        if (current.modelId && !current.isReuse && !current.reused && !current.resizeModel) {
          showUnavailable(dataset.resolution && dataset.resolution.kind === 'mixed'
            ? 'This model needs one picture size and the same class names in the same order.'
            : parts().datasetTrainingReason(dataset));
        } else {
          showUnavailable(parts().datasetTrainingReason(dataset), dataset, current.resizeModel || current.reused);
        }
      } else if (current.reused && designer.mismatchReason(dataset, current.reused)) {
        showUnavailable(designer.mismatchReason(dataset, current.reused), dataset, current.reused);
      } else if (current.point && designer.mismatchReason(dataset, current.point)) {
        showUnavailable(designer.mismatchReason(dataset, current.point) +
          ' A continued model also needs the same class names in the same order.', current.resizeModel && dataset,
          current.point);
      } else if (current.point && !current.datasets.some(function (candidate) { return candidate.id === datasetId; })) {
        showUnavailable('This model cannot continue on the selected dataset. Choose a ready dataset with ' +
          designer.inputText(current.point) + ' pictures and the same class names in the same order.');
      } else {
        renderHeader(null);
        if (current.mode === 'start') {
          prepareStart(current);
        } else {
          prepareForm();
        }
      }
    }, function (error) {
      if (view === current) {
        showUnavailable('The training settings could not be read: ' + parts().failureText(error));
      }
    });
  }

  // The view is hidden. A training it shows stays watched (as the task screens do), so its end is
  // announced and the lists follow; the next open of another address releases it.
  function close() {
    if (!view) {
      return;
    }
    view = null;
    validate();
    webui.setDisabledReason(byId('classifiers-start-next'), 'model', true);
    markStepTwo(false);
  }

  // ---------------------------------------------------------------- Trainings list

  function trainingJobs(store) {
    var isTraining = function (job) {
      return job.kind === 'training';
    };
    return store.active().filter(isTraining).concat(store.jobs.filter(function (job) {
      return isTraining(job) && !webui.isActiveJob(job);
    }).sort(function (jobA, jobB) {
      return (jobB.finished_ms || 0) - (jobA.finished_ms || 0);
    }));
  }

  function startEpochsOf(job) {
    return job.result && job.result.start_from ? job.result.start_from.epochs : 0;
  }

  // A continued training's result lists its starting model's epochs first (once it started): left out.
  function ownEpochs(job) {
    return (job.result && job.result.epochs || []).filter(function (item) {
      return item.epoch > startEpochsOf(job);
    });
  }

  function epochsDoneText(job) {
    var result = job.result || {};
    var startEpochs = startEpochsOf(job);
    var epochsDone = ownEpochs(job).length;
    var epochWord = startEpochs ? 'more epoch' : 'epoch';
    if (job.state === 'done' && !result.ended_early) {
      return parts().count(epochsDone, epochWord);
    }
    return result.epoch_count ? epochsDone + ' of ' + parts().count(result.epoch_count - startEpochs, epochWord) : '';
  }

  function trainingProgressText(job) {
    if (webui.isActiveJob(job)) {
      return job.cancel_requested ? 'Stopping…' : webui.jobProgressText(job);
    }
    return epochsDoneText(job);
  }

  function bestEpochText(result) {
    return result.best_epoch ? percentText(result.best_held_out_accuracy) + ' (epoch ' + result.best_epoch + ')' : '';
  }

  function showTrainingsError(text) {
    var alert = byId('classifiers-trainings-error');
    alert.hidden = !text;
    webui.setAlertText(alert, text);
  }

  function createTrainingRow(job) {
    var row = webui.cloneTemplate('tpl-training-row');
    row.setAttribute('data-job-id', String(job.id));
    var button = row.querySelector('[data-action="cancel"]');
    var reason = webui.field(row, 'cancel-reason');
    reason.id = 'classifiers-training-' + job.id + '-cancel-reason';
    button.setAttribute('aria-describedby', reason.id);
    button.addEventListener('click', function () {
      webui.setDisabledReason(button, 'stopping', 'Stopping this training…');
      webui.jobs.cancel(job.id).then(function () {
        showTrainingsError('');
      }, function (error) {
        showTrainingsError(parts().failureText(error));
      }).then(function () {
        var hadFocus = document.activeElement === button || document.activeElement === document.body;
        webui.setDisabledReason(button, 'stopping', null);
        // An ended training has no Stop: the focus goes to its Open link.
        if (hadFocus && row.getAttribute('data-state') !== 'queued' && row.getAttribute('data-state') !== 'running') {
          row.querySelector('[data-action="open"]').focus();
        }
      });
    });
    var compareBox = row.querySelector('[data-action="compare"]');
    compareBox.addEventListener('change', function () {
      var wasShown = !byId('classifiers-compare').hidden;
      var position = comparedIds.indexOf(compareBox.checked ? null : job.id);
      comparedIds[position < 0 ? comparedIds.length : position] = compareBox.checked ? job.id : null;
      renderTrainings();
      if (!wasShown && !byId('classifiers-compare').hidden) {
        webui.announce('Compare runs opened under the list.');
      }
    });
    return row;
  }

  // A run can outlive its dataset or its saved model.
  function updateTrainingLinks(row, job) {
    var result = job.result || {};
    var datasetLink = webui.field(row, 'dataset');
    var modelLink = webui.field(row, 'name');
    if (result.dataset && parts().hasDataset(result.dataset.id)) {
      datasetLink.href = webui.datasetHash('image', result.dataset.id);
    } else {
      datasetLink.removeAttribute('href');
    }
    if (result.classifier && webui.checkpoints.find(result.classifier.id)) {
      modelLink.href = webui.checkpointParts.paneHash('classify', result.classifier.id);
    } else {
      modelLink.removeAttribute('href');
    }
  }

  function refreshTrainingLinks() {
    webui.jobs.jobs.forEach(function (job) {
      if (trainingRows[job.id]) {
        updateTrainingLinks(trainingRows[job.id], job);
      }
    });
  }

  function updateTrainingRow(row, job) {
    var result = job.result || {};
    var name = result.name || job.title;
    row.setAttribute('data-state', job.state);
    webui.fillFields(row, {
      name: name,
      settings: settingsItems(job, false).join(' · '),
      error: job.state === 'failed' ? job.error : '',
      dataset: result.dataset ? result.dataset.name + (result.input_width && result.input_height ?
        ' · ' + designer.inputText(result) : '') : '',
      progress: trainingProgressText(job),
      best: bestEpochText(result) || (webui.isActiveJob(job) ? 'none yet' : ''),
      'compare-name': ' ' + name,
      'open-name': ' ' + name,
      'cancel-label': job.state === 'queued' ? 'Remove from the queue' : 'Stop',
      'cancel-name': ' ' + name
    });
    updateTrainingLinks(row, job);
    var compareBox = row.querySelector('[data-action="compare"]');
    compareBox.parentNode.hidden = !ownEpochs(job).length;
    compareBox.checked = comparedIds.indexOf(job.id) >= 0;
    compareBox.disabled = !compareBox.checked && comparedIds.filter(Boolean).length >= COMPARE_MAX;
    if (job.state === 'running') {
      webui.setProgress(row.querySelector('.progress'), job.fraction > 0 ? job.fraction : null);
    }
    var link = row.querySelector('[data-action="open"]');
    if (link.getAttribute('href') !== webui.jobScreenHash(job)) {
      link.setAttribute('href', webui.jobScreenHash(job));
    }
  }

  // The runs' names; runs of one name get their end time too.
  function runNames(runs) {
    var names = runs.map(function (run) {
      return run.result.name || run.job.title;
    });
    return names.map(function (name, runPos) {
      var endedMs = runs[runPos].job.finished_ms;
      return names.indexOf(name) === names.lastIndexOf(name) ? name : name + ' (' + (endedMs
        ? 'ended ' + new Date(endedMs).toLocaleString('en-US', { dateStyle: 'medium', timeStyle: 'medium' })
        : 'running') + ')';
    });
  }

  // The table's rows: {label, texts, mark}; mark is "Differs" for a setting the runs do not share.
  function comparisonRows(runs) {
    function row(label, textOf, valueOf) {
      var values = new Set(runs.map(function (run) {
        return valueOf && JSON.stringify(valueOf(run));
      }));
      return { label: label, texts: runs.map(textOf), mark: values.size > 1 ? 'Differs' : '' };
    }
    function inputOf(run) {
      return designer.inputText(run.result);
    }
    var network = row('Network', function (run) {
      return networkText(run.result);
    }, function (run) {
      return run.result.network;
    });
    if (network.mark && new Set(network.texts).size === 1) {
      network.mark = 'Differs (layers)';
    }
    return [
      row('Dataset', function (run) {
        return run.result.dataset.name;
      }, function (run) {
        return run.result.dataset.id;
      }),
      row('Input size', inputOf, inputOf),
      network,
      row('Starting point', function (run) {
        return startText(run.result);
      }, function (run) {
        return run.result.start_from || run.result.reused_from || null;
      })
    ].concat(SETTINGS.map(function (setting) {
      return row(setting.label, function (run) {
        return settingText(setting, run.result);
      }, function (run) {
        return settingValue(setting.key, run.result.settings);
      });
    }), [
      row('Status', function (run) {
        return RUN_STATE_WORDS[run.job.state] + ' · ' + epochsDoneText(run.job);
      }),
      row('Best held-out accuracy', function (run) {
        return bestEpochText(run.result);
      }),
      row('Held-out pictures', function (run) {
        return run.result.held_out_counted + ' of ' + run.result.held_out_pictures;
      }),
      row('Time of the ended epochs', function (run) {
        return secondsText(run.epochs.reduce(function (sum, epoch) {
          return sum + epoch.seconds;
        }, 0));
      })
    ]);
  }

  // The run's line as in the chart, then its name.
  function appendRunName(parent, run) {
    var key = svgElement('svg', { width: 32, height: 8, 'aria-hidden': 'true' });
    key.appendChild(svgElement('line', { class: 'training-chart-line', 'data-series': run.series,
      x1: 1, x2: 31, y1: 4, y2: 4 }));
    parent.append(key, ' ' + run.name);
  }

  // Draws again only when a run, an epoch, a name or the width changed.
  function renderComparison() {
    var runs = [];
    comparedIds.forEach(function (id, position) {
      var job = id && webui.jobs.find(id);
      if (job) {
        runs.push({ job: job, result: job.result, epochs: ownEpochs(job), series: 'run-' + (position + 1) });
      }
    });
    webui.setTextIfChanged(byId('classifiers-compare-hint'), runs.length === 1 ? 'Choose one more run to compare.'
      : runs.length === COMPARE_MAX ? 'Compare at most ' + COMPARE_MAX + ' runs.' : '');
    byId('classifiers-compare').hidden = runs.length < 2;
    var chart = byId('classifiers-compare-chart');
    if (!chart.clientWidth) {
      return;
    }
    runNames(runs).forEach(function (name, runPos) {
      runs[runPos].name = name;
    });
    var rows = comparisonRows(runs);
    var key = JSON.stringify([chartWidth(chart), rows, runs.map(function (run) {
      return [run.job.id, run.series, run.name, run.epochs];
    })]);
    if (key === comparedKey) {
      return;
    }
    comparedKey = key;
    renderChart(chart, runs.map(function (run) {
      return { key: 'held_out_accuracy', series: run.series, words: run.name + ', held-out accuracy', epochs: run.epochs };
    }), Math.max.apply(null, runs.map(function (run) {
      return run.epochs[run.epochs.length - 1].epoch;
    })), 'Chart of the held-out accuracy per epoch of ' + runs.map(function (run) {
      return parts().quoted(run.name);
    }).join(', ') + '; the table below gives the best accuracy of each run.');
    var legend = byId('classifiers-compare-legend');
    var head = byId('classifiers-compare-head');
    var body = byId('classifiers-compare-rows');
    legend.textContent = body.textContent = '';
    head.replaceChildren(head.firstElementChild);
    runs.forEach(function (run) {
      appendRunName(legend.appendChild(document.createElement('li')), run);
      var cell = head.appendChild(document.createElement('th'));
      cell.scope = 'col';
      cell.className = 'text-end';
      appendRunName(cell, run);
    });
    rows.forEach(function (row) {
      parts().appendTableRow(body, [row.label].concat(row.texts));
      if (row.mark) {
        var mark = document.createElement('span');
        mark.textContent = row.mark;
        body.lastElementChild.setAttribute('data-differs', '');
        body.lastElementChild.firstElementChild.append(' ', mark);
      }
    });
    var notes = runs.filter(function (run) {
      return run.result.start_from;
    }).map(function (run) {
      return parts().quoted(run.name) + ' continues ' + parts().quoted(run.result.start_from.name) +
        '; its curve starts at epoch ' + run.epochs[0].epoch + '.';
    });
    if (rows[0].mark) {
      notes.unshift('These runs used different datasets, so their held-out accuracies were measured on different' +
        ' pictures.');
    }
    byId('classifiers-compare-notes').textContent = notes.join(' ');
  }

  // The rows name optimizers by id until the server's names arrive, and keep the id when it refuses.
  function readOptimizerNames() {
    if (!info && !hasListAskedInfo && byId('classifiers-training-list').getClientRects().length) {
      hasListAskedInfo = true;
      loadInfo().catch(function () {});
    }
  }

  function renderTrainings() {
    var store = webui.jobs;
    var jobs = trainingJobs(store);
    var counts = { running: 0, queued: 0, ended: 0 };
    jobs.forEach(function (job) {
      counts[webui.isActiveJob(job) ? job.state : 'ended'] += 1;
    });
    // After a server restart the store is empty first, so this also clears the choice.
    comparedIds = comparedIds.map(function (id) {
      return id && store.find(id) ? id : null;
    });
    var keptRows = {};
    parts().placeDashboardRows('classifiers-all-trainings', jobs, 'runs', renderTrainings, function (job) {
      var row = trainingRows[job.id] || createTrainingRow(job);
      updateTrainingRow(row, job);
      keptRows[job.id] = row;
      return row;
    }, counts.running + counts.queued);
    trainingRows = keptRows;
    byId('classifiers-training-table-box').hidden = !jobs.length;
    var empty = byId('classifiers-trainings-empty');
    empty.hidden = jobs.length > 0;
    webui.setTextIfChanged(empty, store.hasLoaded ? 'No recent training runs.' : 'Reading training runs…');
    webui.setTextIfChanged(byId('classifiers-trainings-count'), [counts.running ? counts.running + ' running' : '',
      counts.queued ? counts.queued + ' queued' : '', counts.ended ? counts.ended + ' ended' : ''].filter(Boolean)
      .join(' · '));
    renderComparison();
    readOptimizerNames();
  }

  // ---------------------------------------------------------------- wiring

  function onFormInput(event) {
    if (refused && event.target === refused.box) {
      clearRefused();
      showStartError('');
    }
    if (event.target.id === 'classifiers-train-optimizer') {
      applyLimits();
    }
    validate();
  }

  // The restarted program lost its jobs: a watched training ended with it.
  function onServerRestart() {
    infoRequest = null;
    hasListAskedInfo = false;
    var job = tracked ? tracked.job : null;
    if (view && view.jobId && job) {
      view.lastJob = job;
      view.lastForm = sentForms[job.id];
    }
    // The restarted server assigns job ids from 1 again.
    sentForms = {};
    startedJob = null;
    release();
    if (!job || !webui.isActiveJob(job)) {
      return;
    }
    var hasEndedEpoch = Boolean(job.result && job.result.best_epoch);
    setState('failed');
    webui.setTextIfChanged(byId('classifiers-train-end-heading'), 'Training ended');
    webui.setTextIfChanged(byId('classifiers-train-end-text'), 'The program was restarted, which ended this' +
      ' training. ' + (hasEndedEpoch ? 'When the program was stopped normally, it kept the best model of the' +
      ' ended epochs and lists it on the Models screen.' : 'No epoch had ended, so nothing was kept.'));
    renderWhere(job);
    webui.announce('The program was restarted, which ended this training.');
  }

  function ensureStarted() {
    if (isStarted) {
      return;
    }
    isStarted = true;
    validate();
    webui.setDisabledReason(byId('classifiers-start-next'), 'model', true);
    var form = byId('classifiers-train-form');
    form.addEventListener('submit', startTraining);
    byId('classifiers-train-start-card').addEventListener('change', onStartChange);
    byId('classifiers-start-next').addEventListener('click', nextFromStart);
    byId('classifiers-train-start-dataset').addEventListener('change', function (event) {
      if (view && view.point && event.target.value && event.target.value !== dataset.id) {
        view.isReady = false;
        window.location.hash = parts().trainHash(event.target.value, view.point.id);
      }
    });
    form.addEventListener('input', onFormInput);
    form.addEventListener('change', onFormInput);
    byId('classifiers-train-defaults').addEventListener('click', function () {
      if (info) {
        writeDefaults();
        applyLimits();
        validate();
        webui.announce('The training settings are back to the defaults.');
      }
    });
    byId('classifiers-train-stop').addEventListener('click', stopTraining);
    byId('classifiers-train-from-scratch').addEventListener('click', openResultForm);
    byId('classifiers-train-continue').addEventListener('click', openResultForm);
    document.addEventListener('webui:server-restart', onServerRestart);
    var resizeFrame = 0;
    window.addEventListener('resize', function () {
      window.cancelAnimationFrame(resizeFrame);
      resizeFrame = window.requestAnimationFrame(function () {
        var job = tracked ? tracked.job : null;
        if (view && job && !byId('classifiers-train-epoch-section').hidden) {
          renderEpochs(job);
        }
        renderComparison();
      });
    });
    byId('classifiers-compare-clear').addEventListener('click', function () {
      comparedIds = [];
      renderTrainings();
      byId('classifiers-trainings-heading').focus();
    });
    webui.jobs.subscribe(renderTrainings);
    parts().onList(refreshTrainingLinks);
    parts().onList(readOptimizerNames);
    parts().onList(renderComparison);
    webui.checkpoints.subscribe(refreshTrainingLinks);
  }

  webui.classifierTraining = {
    open: open,
    close: close,
    trainMore: trainMore,
    loadContinuation: loadContinuation,
    // The parts Training details (classifiers-details.js) shares.
    createEpochPanel: createEpochPanel,
    loadInfo: loadInfo,
    SETTINGS: SETTINGS,
    settingText: settingText,
    networkText: networkText,
    startText: startText,
    heldOutText: heldOutText,
    bestText: bestText
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', ensureStarted);
  } else {
    ensureStarted();
  }
})();
