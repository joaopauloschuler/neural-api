/*
 * classifiers-classify.js -- the Classify view of the Classifiers screen
 * (#classifiers/classify[/<model id>]): one picture classified by a trained
 * model with POST /api/classify on the shared picture screen (picture-screen.js),
 * or several with classify-batch.js, a single answer explained with
 * classify-explanation.js; and the Trained models list of the lists view (catalogue
 * entries of task "classify" with trained_by_user; Rename and Delete through
 * /api/added-models/<id>, as on the Models screen; "Train more" opens step 3 of a
 * dataset GET /api/classifier-training?start_from=<id> offers). classifiers.js picks
 * the view and calls open / close. See docs/CLIENT.md "Classifiers".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var store = webui.checkpoints;
  var designer = webui.classifierNetwork;

  var TASK = 'classify';
  // The first two classes are called close when the first leads by less than this.
  var CLOSE_GAP = 0.15;
  var NAMED_CLASSES_MAX = 8;

  var routeModelId = null;  // the model id the open view's address names ('' = none); null while closed
  var modelCheck = null;
  var modelCheckError = '';
  var paneModelId = null;   // the usable classifier in the Models detail pane
  var modelRows = {};       // Trained models list rows by model id
  var rowSerial = 0;        // makes the ids of a row's parts
  var rowRenames = {};      // the name box of each row (webui.checkpointParts.wireAddedRename) by model id
  // Keep the last loadContinuation answer while refreshing (isStale), so the button does not flicker.
  var trainMoreAnswers = {};
  var trainMoreAsked = {};  // model ids with a request on its way
  // The dataset class {className, part} of a picture from View pictures: by its File, then by
  // the job that classifies it, then by that job's output.
  var knownClassOfFile = new window.WeakMap();
  var knownClassOfJob = {};
  var knownClassOfOutput = {};

  function parts() {
    return webui.classifiers;
  }

  function classifyHash(modelId) {
    return '#classifiers/classify' + (modelId ? '/' + encodeURIComponent(modelId) : '');
  }

  function trainedModels() {
    return store.byTask(TASK).filter(function (entry) {
      return entry.trained_by_user === true;
    });
  }

  function isUsable(entry) {
    return entry.disk_state === 'on_disk';
  }

  // ---------------------------------------------------------------- words

  // A probability as "87%"; "under 1%" and "over 99%" where rounding would say 0% or 100%.
  function probabilityText(probability) {
    var percent = Math.round(probability * 100);
    if (percent === 0 && probability > 0) {
      return 'under 1%';
    }
    if (percent === 100 && probability < 1) {
      return 'over 99%';
    }
    return percent + '%';
  }

  function categoriesOf(output) {
    return (output && output.info && output.info.categories) || [];
  }

  // "cat, 87%" for the most likely class of a result; '' without one.
  function bestClassText(output) {
    var best = categoriesOf(output)[0];
    return best ? best.name + ', ' + probabilityText(best.probability) : '';
  }

  // "The first two classes are close: 40% and 30%." when the first leads by less than CLOSE_GAP, else ''.
  function closeText(categories) {
    var first = categories[0];
    var second = categories[1];
    return first && second && first.probability - second.probability < CLOSE_GAP ? 'The first two classes are' +
      ' close: ' + probabilityText(first.probability) + ' and ' + probabilityText(second.probability) + '.' : '';
  }

  // All class names of a model, from its details; null until they are here.
  function classNamesOf(modelId) {
    var entry = store.find(modelId);
    return entry && entry.classifier ? entry.classifier.categories : null;
  }

  // Whether the answer is the dataset's class of the picture; '' for a picture of unknown class.
  function comparisonText(output) {
    var known = knownClassOfOutput[output.id];
    if (!known) {
      return '';
    }
    var answered = categoriesOf(output).map(function (category) {
      return category.name;
    });
    var classText = 'The dataset class is ' + known.className + '.';
    var trainingText = known.part === 'training' ? ' This is a training picture, so the model may have seen it.' : '';
    if (answered[0] === known.className) {
      return 'The model agrees with the dataset: ' + known.className + '.' + trainingText;
    }
    var modelClasses = classNamesOf((output.checkpoint || {}).id) ||
      (answered.length === output.info.category_count ? answered : null);
    if (answered.concat(modelClasses || []).indexOf(known.className) >= 0) {
      return 'The model does not agree with the dataset. ' + classText + trainingText;
    }
    // A short answer cannot tell a class the model lacks from one it finds unlikely.
    return modelClasses ? classText + ' This model does not have that class, so there is no comparison.'
      : classText + trainingText;
  }

  // The model's class list comes with its details; their arrival renders the view again.
  function renderComparison(output) {
    var text = comparisonText(output);
    if (text) {
      store.fetchDetails(output.checkpoint.id).catch(function () {});
    }
    webui.setTextIfChanged(byId('classify-known-class'), text);
    byId('classify-known-class').hidden = !text;
  }

  // Older results have no input size. Only the model that answered can supply it.
  function answerModelText(output, quoteName) {
    var kept = output.checkpoint || {};
    var entry = kept.id ? store.find(kept.id) : null;
    var name = entry ? entry.name : kept.name || 'an unknown model';
    var input = output.info && output.info.input_width ? output.info : entry && entry.classifier;
    return (quoteName ? parts().quoted(name) : name) + (input ? ' (' + designer.inputText(input) + ' px input)' : '');
  }

  // The result can arrive before the list of models or stay open while the chosen model changes.
  function renderAnswerModel(output) {
    var kept = output.checkpoint || {};
    var text = 'Answered by ' + answerModelText(output, true);
    if (store.reply && (!kept.id || !store.find(kept.id))) {
      text += ', a model deleted since';
    } else if (routeModelId && kept.id !== routeModelId) {
      text += ', not by the model chosen above';
    }
    webui.setTextIfChanged(byId('classify-result-model'), text + '.');
  }

  // "Held-out accuracy 100% on 24 of 24 pictures" without its first words.
  function accuracyText(facts) {
    return parts().percentText(facts.held_out_accuracy) + ' on ' + facts.held_out_counted + ' of ' +
      facts.held_out_pictures + ' pictures';
  }

  function trainedText(facts) {
    return parts().addedText(facts.trained_ms, webui.jobs.serverNow());
  }

  // "your own network of 3 layers · continued from "Shapes" after its epoch 6"; '' when the record says neither.
  function originText(facts) {
    return [facts.network ? webui.classifierNetwork.networkWords(facts.network) : '', facts.start_from
      ? 'continued from ' + parts().quoted(facts.start_from.name) + ' after its epoch ' + facts.start_from.epochs : '',
    facts.reused_from ? 'reused the layers of ' + parts().quoted(facts.reused_from.name) : '']
      .filter(Boolean).join(' · ');
  }

  // ---------------------------------------------------------------- the result

  // Fills list with the classes of a result, a bar each (the first emphasised).
  function renderClasses(list, output) {
    var categories = categoriesOf(output);
    list.textContent = '';
    categories.forEach(function (category) {
      var item = webui.cloneTemplate('tpl-classify-class');
      webui.fillFields(item, { name: category.name, percent: probabilityText(category.probability) });
      webui.setProgress(item.querySelector('.classify-class-bar'), category.probability);
      list.appendChild(item);
    });
  }

  // "4 classes in all.", or "12 classes in all; the list shows the 5 most likely."
  function classCountText(output) {
    var shownCount = categoriesOf(output).length;
    var classCount = (output.info && output.info.category_count) || shownCount;
    return parts().count(classCount, 'class', 'classes') + ' in all' +
      (shownCount < classCount ? '; the list shows the ' + shownCount + ' most likely.' : '.');
  }

  // The classes, the best one, the count and the unsure sentence.
  function renderAnswer(output) {
    renderClasses(byId('classify-classes'), output);
    var best = bestClassText(output);
    webui.setTextIfChanged(byId('classify-best'), best ? 'Most likely: ' + best : '');
    webui.setTextIfChanged(byId('classify-class-count'), classCountText(output));
    var close = closeText(categoriesOf(output));
    webui.setTextIfChanged(byId('classify-weak-note'), close);
    byId('classify-weak-note').hidden = !close;
    renderAnswerModel(output);
    renderComparison(output);
    webui.classifyExplanation.show(output);
  }

  // A card's line: "cat, 87% · Shapes C6".
  function cardText(output) {
    return bestClassText(output) + ' · ' + answerModelText(output, false);
  }

  // While it waits (a training runs, or another task): when it starts and why it waits.
  function progressText(job) {
    if (job.state === 'queued') {
      return webui.jobProgressText(job) + '. The program does one task at a time, so this picture waits.';
    }
    return webui.taskScreen.jobDetailText(job);
  }

  var batch = webui.createClassifyBatch({
    modelId: function () {
      return routeModelId;
    },
    busyText: function () {
      return pictureScreen.taskScreen.isBusy() || pictureScreen.taskScreen.isSending() ||
        pictureScreen.choice.isUploading() ? 'Wait until the current picture is classified, or press Stop.' : '';
    },
    onOpen: function () {
      pictureScreen.choice.clear();
    },
    probabilityText: probabilityText,
    closeText: closeText,
    renderClasses: renderClasses,
    classCountText: classCountText,
    classNamesOf: classNamesOf
  });

  var pictureScreen = webui.createPictureScreen({
    prefix: 'classify',
    task: TASK,
    kind: 'classify',
    endpoint: '/api/classify',
    isCardShowingInput: false,
    hasAgainAction: false,
    canMakeSmaller: true,
    onMadeSmaller: function (fromFile, toFile) {
      knownClassOfFile.set(toFile, knownClassOfFile.get(fromFile));
    },
    focusAfterDoneId: 'classify-again',
    progressText: progressText,
    renderAnswer: renderAnswer,
    cardText: cardText,
    onStarted: function (file, job) {
      knownClassOfJob[job.id] = knownClassOfFile.get(file);
    },
    onDone: function (job) {
      knownClassOfOutput[job.result.output.id] = knownClassOfJob[job.id];
    },
    // Drop and paste only while the view can classify (not beside its alert).
    isAccepting: function () {
      return !byId('classify-main').hidden;
    },
    takeFiles: batch.takeFiles,
    // Only a classification by the model of the address is followed here; another is left to Activity.
    // During a batch none is: the list of jobs can name its job before the answer of the POST does.
    isOwnJob: function (job) {
      return !batch.isRunning() && !batch.isBatchJob(job.id) && Boolean(routeModelId) &&
        Boolean(job.result && job.result.checkpoint) && job.result.checkpoint.id === routeModelId;
    },
    words: {
      taker: 'Classify',
      chooseFirst: 'Choose a picture first.',
      submitLabel: 'Classify',
      failureTitle: 'The picture was not classified.',
      doneAnnouncement: function (job) {
        var output = job && job.result && job.result.output;
        var best = bestClassText(output);
        return best ? ['Most likely: ' + best + '.', comparisonText(output)].filter(Boolean).join(' ')
          : 'The picture is classified.';
      },
      deleteTitle: 'Delete this result?',
      resultNoun: 'The classified picture',
      deletedFilesText: ' and its classes are deleted from the server.',
      deletedAnnouncement: 'Result deleted.',
      deleteLabel: 'Delete this result',
      deleteFailureTitle: 'The result was not deleted.',
      keptNoun: 'classified pictures',
      alt: 'Classified picture',
      openLabel: 'Show this result',
      outputName: 'Classified picture'
    }
  });

  // ---------------------------------------------------------------- the view

  function showViewState(statusText, unavailableText) {
    webui.setTextIfChanged(byId('classify-status'), statusText);
    webui.setTextIfChanged(byId('classify-unavailable-text'), unavailableText);
    byId('classify-unavailable').hidden = !unavailableText;
    byId('classify-main').hidden = Boolean(statusText || unavailableText);
  }

  // 'Trained on "Shapes" · 4 classes: ... · held-out accuracy 100% on 24 of 24 pictures · trained today'.
  function renderFacts(entry) {
    var facts = entry.classifier;
    if (!facts) {
      store.fetchDetails(entry.id).catch(function () {});
    }
    webui.setTextIfChanged(byId('classify-model-facts'), facts ? [facts.dataset_name ? 'Trained on ' + parts().quoted(facts.dataset_name) : '',
      'input ' + designer.inputText(facts) + ' px',
      parts().count(facts.category_count, 'class', 'classes') + ': ' + parts().namedList(facts.categories,
        NAMED_CLASSES_MAX), 'held-out accuracy ' + accuracyText(facts), parts().count(facts.epochs_done, 'epoch'),
      originText(facts), 'trained ' + trainedText(facts)].filter(Boolean).join(' · ') : '');
  }

  // The model of the address is the task's model; an address without one takes the last used.
  function renderView() {
    if (routeModelId === null) {
      return;
    }
    if (modelCheckError && (routeModelId ? !store.find(routeModelId) : !store.onDisk(TASK).length)) {
      showViewState('', modelCheckError);
      return;
    }
    if (!store.reply || modelCheck) {
      showViewState('Reading the list of models…', '');
      return;
    }
    if (!routeModelId) {
      var pick = store.selected(TASK);
      if (pick) {
        window.location.replace(classifyHash(pick.id));
        return;
      }
      showViewState('', 'There is no trained model yet. Train one first: press "Train a new classifier" on the' +
        ' Train Image Classifiers screen.');
      return;
    }
    var entry = store.find(routeModelId);
    if (!entry || entry.task !== TASK) {
      showViewState('', 'WebUI could not find this classifier. Someone may have removed it.');
      return;
    }
    if (!isUsable(entry)) {
      showViewState('', store.unusableText(entry));
      return;
    }
    showViewState('', '');
    byId('classify-view-model').href = webui.checkpointParts.paneHash(TASK, entry.id);
    renderFacts(entry);
    var output = pictureScreen.taskScreen.currentOutput();
    if (output) {
      renderAnswerModel(output);
      renderComparison(output);
    }
  }

  // Another model chosen in the view is another address.
  function chooseModel(modelId) {
    window.location.replace(classifyHash(modelId));
  }

  function checkModelList() {
    var check = store.refreshList();
    modelCheck = check;
    function finish(error) {
      if (modelCheck === check) {
        modelCheck = null;
        modelCheckError = error ? 'WebUI could not read the model list. ' + parts().failureText(error) : '';
        renderView();
      }
    }
    check.then(function () { finish(); }, finish);
  }

  // The address's model is this page's classify model (store.pin), whatever another tab chooses.
  function open(modelId) {
    var isNewModel = routeModelId !== modelId;
    routeModelId = modelId;
    byId('screen-classify').hidden = false;
    if (isNewModel) {
      webui.classifyExplanation.drop();
      modelCheck = null;
      modelCheckError = '';
      if (modelId ? !store.find(modelId) : !store.onDisk(TASK).length) {
        checkModelList();
      }
      byId('classify-model-facts').textContent = '';
      store.pin(TASK, modelId || null, chooseModel);
      if (modelId) {
        // Remembered for #classifiers/classify alone; the pin keeps this page on the address's model.
        store.select(TASK, modelId);
      }
      pictureScreen.taskScreen.followOwnJob();
    }
    batch.onModel();
    renderView();
    renderModels();
  }

  // The view is hidden (isLists: the lists view shows instead); a classification it shows goes on.
  function close(isLists) {
    if (routeModelId !== null) {
      routeModelId = null;
      modelCheck = null;
      webui.classifyExplanation.drop();
      store.pin(TASK, null);
    }
    byId('screen-classify').hidden = true;
    byId('classifiers-classify-link').hidden = true;
    if (isLists) {
      renderModels();
    }
  }

  // Why the view takes no picture now, or ''.
  function pictureRefusal() {
    return batch.refusalText() || (pictureScreen.choice.isUploading() ? 'Wait until the image has been sent.' : '');
  }

  // Shows one picture's layout of the view; an address without a model takes the last used one.
  function openForPicture() {
    batch.close();
    window.location.hash = classifyHash('');
  }

  // Opens the view with a stored picture {url, name, className, part} as its choice; the user presses Classify.
  // Returns '', or why the picture was not taken.
  function takePicture(picture) {
    var choice = pictureScreen.choice;
    var refusal = pictureRefusal();
    if (refusal) {
      return refusal;
    }
    var serial = choice.reserve(picture.name);
    openForPicture();
    webui.fileChoice.fetchFile(picture.url, picture.name).then(function (file) {
      knownClassOfFile.set(file, { className: picture.className, part: picture.part });
      choice.choose(file, serial);
    }, function () {
      choice.fail(serial, 'This picture could not be read. Choose another picture.');
    });
    return '';
  }

  // Opens the view with a result of a picture screen as its choice; the user presses Classify.
  // Returns '', or why the result was not taken.
  function takeOutput(sourceKind, output, name) {
    var refusal = pictureRefusal();
    if (!refusal) {
      openForPicture();
      pictureScreen.choice.chooseOutput(sourceKind, output, name);
      webui.announce(pictureScreen.choice.reason() || 'The image is in the drop area. Press Classify.');
    }
    return refusal;
  }

  // Opens the view with a sample {text, pictures: [{url, name, className}]} of a dataset in the table; the
  // user picks the model and presses Classify. Returns '', or why the sample was not taken.
  function takeSample(sample) {
    var refusal = batch.openSample(sample);
    if (!refusal) {
      window.location.hash = classifyHash('');
    }
    return refusal;
  }

  // ---------------------------------------------------------------- Trained models list

  function showModelsError(text) {
    parts().showListAlert(byId('classifiers-models-error'), text);
  }

  // One name box at a time: opening one ends the others.
  function startRename(id) {
    var entry = store.find(id);
    if (!entry) {
      return;
    }
    Object.keys(rowRenames).forEach(function (otherId) {
      if (otherId !== id && rowRenames[otherId].renamingId() !== null) {
        rowRenames[otherId].stop(false);
      }
    });
    rowRenames[id].start(entry);
  }

  // After the delete the focus goes to the next row's Delete, else the list's heading.
  function deleteModel(row, id, button) {
    var entry = store.find(id);
    if (!entry || button.disabled) {
      return;
    }
    showModelsError('');
    row.setAttribute('data-deleting', '');
    webui.setDisabledReason(button, 'deleting', true);
    webui.checkpointParts.confirmRemoveAdded(entry).then(function (isAccepted) {
      if (!isAccepted || !row.isConnected) {
        return null;
      }
      webui.setDisabledReason(button, 'deleting', 'Deleting this model…');
      var focusNext = parts().focusAfterRowDelete(row, 'data-checkpoint-id', byId('classifiers-models-heading'));
      return store.removeAdded(id, false).then(function () {
        renderModels();
        focusNext();
      });
    }).catch(function (error) {
      showModelsError(parts().failureText(error));
    }).then(function () {
      row.removeAttribute('data-deleting');
      webui.setDisabledReason(button, 'deleting', null);
    });
  }

  // Ask again when a dataset changes or the Models pane opens.
  function askTrainMore(id) {
    var kept = trainMoreAnswers[id];
    if (trainMoreAsked[id] || (kept && !kept.isStale)) {
      return;
    }
    var request = webui.classifierTraining.loadContinuation(id);
    trainMoreAsked[id] = request;
    trainMoreAnswers[id] = kept || null;
    request.then(function (answer) {
      if (trainMoreAsked[id] !== request) {
        return;
      }
      delete trainMoreAsked[id];
      trainMoreAnswers[id] = answer;
      renderModels();
      if (paneModelId === id) {
        renderPaneTraining();
      }
    });
  }

  function renderTrainMore(id, button, transform) {
    var answer = trainMoreAnswers[id];
    var reason = answer ? answer.error : 'Looking for datasets with matching picture sizes and classes…';
    webui.setDisabledReason(button, 'datasets', id ? reason : null);
    designer.setTransformLink(transform, answer && answer.error && answer.resizeDataset, answer && answer.point);
  }

  function trainingDataset(id) {
    var answer = trainMoreAnswers[id];
    return answer && (answer.resizeDataset || answer.datasets && answer.datasets.find(function (dataset) {
      return dataset.is_trained_on === true && dataset.id;
    }));
  }

  function renderPaneTraining() {
    renderTrainMore(paneModelId, byId('checkpoint-pane-train-more'), byId('checkpoint-pane-transform'));
    var original = trainingDataset(paneModelId);
    var link = byId('checkpoint-pane-dataset');
    link.hidden = !original;
    if (original) {
      link.href = webui.datasetHash('image', original.id);
      webui.setTextIfChanged(link, 'Training dataset ' + parts().quoted(original.name));
    }
  }

  // The pane and the trained models list share the same check and disabled reason.
  function showModelActions(entry) {
    var id = entry && entry.task === TASK && entry.trained_by_user && isUsable(entry) ? entry.id : null;
    if (paneModelId === id) {
      return;
    }
    paneModelId = id;
    byId('checkpoint-pane-classifier').hidden = !id;
    if (id) {
      byId('checkpoint-pane-classify').href = classifyHash(id);
      byId('checkpoint-pane-training-details').href = webui.classifierDetails.hash(id);
      trainMoreAnswers[id] = null;
      askTrainMore(id);
      renderPaneTraining();
    }
  }

  function createModelRow(id) {
    var row = webui.cloneTemplate('tpl-trained-row');
    rowSerial += 1;
    var idPrefix = 'classifiers-model-' + rowSerial + '-';
    row.setAttribute('data-checkpoint-id', id);
    var input = webui.field(row, 'rename-input');
    input.id = idPrefix + 'name';
    webui.field(row, 'rename-label').setAttribute('for', input.id);
    webui.field(row, 'rename-error').id = idPrefix + 'name-error';
    input.setAttribute('aria-describedby', idPrefix + 'name-error');
    webui.field(row, 'rename-reason').id = idPrefix + 'save-reason';
    row.querySelector('[data-action="rename-save"]').setAttribute('aria-describedby', idPrefix + 'save-reason');
    webui.field(row, 'delete-reason').id = idPrefix + 'delete-reason';
    var deleteButton = row.querySelector('[data-action="delete"]');
    deleteButton.setAttribute('aria-describedby', idPrefix + 'delete-reason');
    var trainMoreButton = row.querySelector('[data-action="train-more"]');
    webui.field(row, 'train-more-reason').id = idPrefix + 'train-more-reason';
    trainMoreButton.setAttribute('aria-describedby', idPrefix + 'train-more-reason');
    trainMoreButton.addEventListener('click', function () {
      webui.classifierTraining.trainMore(id);
    });
    row.querySelector('[data-action="training-details"]').href = webui.classifierDetails.hash(id);
    var saveButton = row.querySelector('[data-action="save-file"]');
    var saveReason = webui.field(row, 'save-file-reason');
    saveReason.id = idPrefix + 'save-file-reason';
    saveButton.setAttribute('aria-describedby', saveReason.id);
    webui.classifierFile.wireSaveButton(saveButton, function () {
      return id;
    }, showModelsError);
    var renameButton = row.querySelector('[data-action="rename"]');
    rowRenames[id] = webui.checkpointParts.wireAddedRename({
      box: row,
      form: row.querySelector('form'),
      input: input,
      error: webui.field(row, 'rename-error'),
      save: row.querySelector('[data-action="rename-save"]'),
      cancel: row.querySelector('[data-action="rename-cancel"]'),
      renameButton: renameButton
    });
    renameButton.addEventListener('click', function () {
      startRename(id);
    });
    deleteButton.addEventListener('click', function () {
      deleteModel(row, id, deleteButton);
    });
    return row;
  }

  // An unusable model (damaged files) shows the server's sentence and only Delete.
  function updateModelRow(row, entry) {
    var facts = entry.classifier;
    var isEntryUsable = isUsable(entry);
    if (!store.hasDetails(entry)) {
      store.fetchDetails(entry.id).catch(function () {});
    }
    webui.fillFields(row, {
      name: entry.name,
      state: isEntryUsable ? '' : store.stateText(entry),
      dataset: facts ? facts.dataset_name : '',
      facts: facts ? originText(facts) : '',
      classes: facts ? (facts.dataset_name ? ' · ' : '') + parts().count(facts.category_count, 'class', 'classes') +
        ' · input ' + designer.inputText(facts) + ' px' : '',
      accuracy: facts ? 'Held-out accuracy ' + accuracyText(facts) : '',
      trained: facts ? 'Trained ' + trainedText(facts) : '',
      'classify-name': ' ' + entry.name,
      'rename-name': ' ' + entry.name,
      'train-more-name': ' ' + entry.name,
      'details-name': ' ' + entry.name,
      'save-file-name': ' ' + entry.name,
      'delete-name': ' ' + entry.name
    });
    webui.field(row, 'name').href = webui.checkpointParts.paneHash(TASK, entry.id);
    var original = trainingDataset(entry.id);
    var datasetLink = webui.field(row, 'dataset');
    if (original && facts) {
      datasetLink.href = webui.datasetHash('image', original.id);
    } else {
      datasetLink.removeAttribute('href');
    }
    var classifyLink = row.querySelector('[data-action="classify"]');
    classifyLink.hidden = !isEntryUsable;
    if (classifyLink.getAttribute('href') !== classifyHash(entry.id)) {
      classifyLink.setAttribute('href', classifyHash(entry.id));
    }
    row.querySelector('[data-action="training-details"]').hidden = !isEntryUsable;
    row.querySelector('[data-action="save-file"]').hidden = !isEntryUsable;
    row.querySelector('[data-action="rename"]').hidden = !isEntryUsable;
    var trainMoreButton = row.querySelector('[data-action="train-more"]');
    trainMoreButton.hidden = !isEntryUsable;
    if (isEntryUsable) {
      askTrainMore(entry.id);
    }
    renderTrainMore(isEntryUsable ? entry.id : null, trainMoreButton, webui.field(row, 'transform'));
    webui.setDisabledReason(row.querySelector('[data-action="delete"]'), 'state',
      webui.checkpointParts.removeBlockedReason(entry));
  }

  // Newest first (the catalogue lists them in the order they were trained).
  function renderModels() {
    var entries = store.reply ? trainedModels().slice().reverse() : [];
    var list = byId('classifiers-model-list');
    var keptRows = {};
    parts().placeDashboardRows('classifiers-all-models', entries, 'models', renderModels, function (entry) {
      var row = modelRows[entry.id] || createModelRow(entry.id);
      updateModelRow(row, entry);
      keptRows[entry.id] = row;
      return row;
    });
    modelRows = keptRows;
    Object.keys(rowRenames).forEach(function (id) {
      if (!modelRows[id]) {
        delete rowRenames[id];
      }
    });
    webui.classifierFile.renderSaveButtons();
    var usableCount = entries.filter(isUsable).length;
    list.hidden = !entries.length;
    var empty = byId('classifiers-models-empty');
    empty.hidden = entries.length > 0;
    webui.setTextIfChanged(empty, store.reply ? 'Training saves the model with the best held-out accuracy here.' :
      'Reading trained models…');
    webui.setTextIfChanged(byId('classifiers-models-count'), [usableCount ? usableCount + ' ready' : '',
      entries.length > usableCount ? (entries.length - usableCount) + ' damaged' : ''].filter(Boolean).join(' · '));
    byId('classifiers-classify-link').hidden = byId('classifiers-lists').hidden || !usableCount;
  }

  // ---------------------------------------------------------------- wiring

  byId('checkpoint-pane-train-more').addEventListener('click', function () {
    if (paneModelId) {
      webui.classifierTraining.trainMore(paneModelId);
    }
  });

  byId('classify-again').addEventListener('click', function () {
    pictureScreen.choice.clear();
    var chooseButton = byId('classify-choose');
    chooseButton.scrollIntoView({ block: 'nearest' });
    chooseButton.focus();
  });
  store.subscribe(function () {
    renderModels();
    renderView();
  });
  // A restarted server counts its jobs from 1 again.
  document.addEventListener('webui:server-restart', function () {
    knownClassOfJob = {};
  });
  // Ready datasets come and go: the Train more buttons ask again then, not at every read of the list.
  var readyDatasetsKey = null;
  parts().onList(function () {
    var key = parts().readyDatasetsKey();
    if (key === readyDatasetsKey) {
      return;
    }
    readyDatasetsKey = key;
    Object.keys(trainMoreAnswers).forEach(function (id) {
      delete trainMoreAsked[id];
      if (trainMoreAnswers[id]) {
        trainMoreAnswers[id].isStale = true;
      }
    });
    if (paneModelId) {
      askTrainMore(paneModelId);
    }
    renderModels();
  });
  webui.jobs.subscribe(function (jobsStore, changes) {
    if (paneModelId && changes.some(function (change) {
      return change.job.state === 'done' &&
        (change.job.kind === 'dataset_transform' || change.job.kind === 'dataset_download');
    })) {
      parts().refreshList();
    }
    if (changes.some(function (change) {
      return change.job.kind === TASK;
    })) {
      renderModels();
    }
  });

  webui.classifyView = {
    open: open,
    close: close,
    hash: classifyHash,
    takePicture: takePicture,
    takeOutput: takeOutput,
    takeSample: takeSample,
    showModelActions: showModelActions
  };
})();
