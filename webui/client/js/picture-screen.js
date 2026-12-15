/*
 * picture-screen.js -- the shared part of the screens that make one picture from
 * one picture, Image Enlarge (enlarge.js) and Cut Out (cutout.js): the picture
 * choice, the task screen, the before / after view, the cards, and the actions
 * that send a result of Image, Image Enlarge or Cut Out to one of these screens.
 * See docs/CLIENT.md "Picture screens".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // The picture screens by output kind, in the order their actions show on a result.
  var PICTURE_ACTIONS = [{ kind: 'upscale', action: 'enlarge' }, { kind: 'cutout', action: 'cutout' }];
  // The caption of a result made from a result of another screen, by that result's kind.
  var FROM_TEXT = { image: 'From the Image screen', upscale: 'From Image Enlarge', cutout: 'From Cut Out' };
  var screensByKind = {};
  // Action button -> {outputOf(), isCard}: the result it sends.
  var actionTargets = new WeakMap();

  var sizeText = webui.imageChoice.sizeText;
  var outputSource = webui.taskScreen.outputSource;
  var excerpt = webui.taskScreen.excerpt;

  // ------------------------------------------------------------ actions on results

  // The action's id part on a result of sourceKind: "again" for the screen's own kind.
  function actionName(pictureAction, sourceKind) {
    return pictureAction.kind === sourceKind ? 'again' : pictureAction.action;
  }

  // An action on a result that cannot run (text): a card's button is hidden, a large
  // view's waits with the sentence under the caller's key. Image's Edit buttons use it too.
  function showResultActionBlock(button, isCard, key, text) {
    if (isCard) {
      button.hidden = text !== '';
    } else {
      webui.setDisabledReason(button, key, text || null);
    }
  }

  function showActionBlock(button) {
    var target = actionTargets.get(button);
    var screenOfKind = screensByKind[button.getAttribute('data-picture-target')];
    var output = target && target.outputOf();
    var text = output && screenOfKind ? screenOfKind.blockText(output) : '';
    showResultActionBlock(button, target && target.isCard, 'picture-action', text);
  }

  function refreshActions() {
    document.querySelectorAll('[data-picture-target]').forEach(showActionBlock);
  }

  // nameOf(output): the result's name in the drop area of the target screen.
  function wireAction(button, targetKind, sourceKind, outputOf, nameOf, isCard) {
    button.setAttribute('data-picture-target', targetKind);
    actionTargets.set(button, { outputOf: outputOf, isCard: isCard });
    button.addEventListener('click', function () {
      var output = outputOf();
      if (output && screensByKind[targetKind]) {
        screensByKind[targetKind].takeOutput(sourceKind, output, nameOf(output));
      }
    });
    showActionBlock(button);
  }

  // The large view's #<prefix>-enlarge and #<prefix>-cutout (#<prefix>-again for its own kind, when present).
  function wireResultActions(prefix, sourceKind, outputOf, nameOf) {
    PICTURE_ACTIONS.forEach(function (pictureAction) {
      var button = byId(prefix + '-' + actionName(pictureAction, sourceKind));
      if (button) {
        wireAction(button, pictureAction.kind, sourceKind, outputOf, nameOf, false);
      }
    });
  }

  // A card's data-action="enlarge", "cutout" and "again" buttons that are present.
  function wireCardActions(card, sourceKind, output, name) {
    PICTURE_ACTIONS.forEach(function (pictureAction) {
      var button = card.querySelector('[data-action="' + actionName(pictureAction, sourceKind) + '"]');
      if (button) {
        wireAction(button, pictureAction.kind, sourceKind, function () {
          return output;
        }, function () {
          return name;
        }, true);
      }
    });
  }

  // ------------------------------------------------------------ the screen

  // config: see docs/CLIENT.md "Picture screens"; the ids follow DESIGN.md "Image Enlarge".
  function createPictureScreen(config) {
    var prefix = config.prefix;
    var words = config.words;
    var screen = byId('screen-' + prefix);
    var submitButton = byId(prefix + '-submit');
    var chooseButton = byId(prefix + '-choose');
    var chooseOtherButton = byId(prefix + '-choose-other');
    var resultImage = byId(prefix + '-result-image');
    var editButton = byId(prefix + '-edit');
    var ownAction = PICTURE_ACTIONS.filter(function (pictureAction) {
      return pictureAction.kind === config.kind;
    })[0].action;
    var limits = null;           // "limits" of the screen's model
    var taskScreen = null;
    var pendingTake = null;      // a result sent here before the list of models was read

    // The input limits in the words of the shared picture checks.
    function inputLimits() {
      return limits ? { side_max: limits.side_max, pixels_max: limits.pixels_max,
        upload_bytes_max: limits.upload_bytes_max, taker: words.taker } : null;
    }

    var choice = webui.createImageChoice({
      prefix: prefix,
      screen: screen,
      limits: inputLimits,
      resultSize: function (width, height) {
        return config.resultSize ? config.resultSize(width, height, limits) : null;
      },
      resultWords: words.resultSizeWords || '',
      onChange: function () {
        taskScreen.validate();
      },
      // The Choose button went away with the choice: the focus goes on.
      focusAfterChoice: function () {
        return submitButton.disabled ? chooseOtherButton : submitButton;
      }
    });

    function validate() {
      return choice.chosen() ? choice.reason() : 'Choose an image first.';
    }

    function sourceName(output) {
      var source = outputSource(output);
      if (source.kind === 'upload') {
        return source.name || 'Image';
      }
      return (source.kind === config.kind && words.again) || FROM_TEXT[source.kind] || words.again || 'Image';
    }

    // "photo.jpg" -> "photo-enlarged.png"; without a name "enlarged-<id>.png".
    function fileName(output) {
      var source = outputSource(output);
      var base = source.kind === 'upload' && source.name ? webui.taskScreen.baseName(source.name) : '';
      return (base ? base + '-' + words.file : words.file + '-' + output.id) + '.png';
    }

    // "640 × 480 → 1280 × 960 · took 2 s"; "640 × 480 · took 2 s" without input_width.
    function detailText(output) {
      var info = output.info || {};
      var parts = [];
      if (info.width) {
        parts.push(info.input_width ? sizeText(info.input_width, info.input_height) + ' → ' +
          sizeText(info.width, info.height) : sizeText(info.width, info.height));
      }
      if (typeof info.elapsed_seconds === 'number') {
        parts.push(webui.taskScreen.tookText(info.elapsed_seconds));
      }
      return parts.join(' · ');
    }

    // The refusal when a result is above the input limits, else ''.
    function sourceTooLargeText(output) {
      var info = output.info || {};
      return info.width ? webui.imageChoice.tooLargeText(info.width, info.height, inputLimits()) : '';
    }

    // Why a result cannot come here: the model file is unusable, or the result is too large.
    function blockText(output) {
      var availability = webui.checkpoints.availability(config.task);
      return availability.state === 'unusable' ? webui.checkpoints.unusableText(availability.entry)
        : sourceTooLargeText(output);
    }

    // A result sent here: the job starts while the model is on disk; otherwise the
    // result waits in the drop area beside the model's download. Each refusal is said.
    function takeOutput(sourceKind, output, name) {
      if (taskScreen.isSending() || choice.isUploading()) {
        webui.announce('Wait until the image has been sent.');
        return;
      }
      if (window.location.hash !== '#' + prefix) {
        window.location.hash = '#' + prefix;
      }
      if (!webui.checkpoints.reply) {
        pendingTake = { sourceKind: sourceKind, output: output, name: name };
        return;
      }
      var problem = sourceTooLargeText(output);
      var modelState = webui.checkpoints.availability(config.task).state;
      if (modelState !== 'ready') {
        choice.chooseOutput(sourceKind, output, name);
        webui.announce('The image is in the drop area. ' + (modelState === 'downloading'
          ? 'Press ' + words.submitLabel + ' when the download finishes.'
          : 'Download the model first, then press ' + words.submitLabel + '.'));
      } else if (problem && taskScreen.isBusy()) {
        // The error area would hide the progress and Stop of the running job.
        webui.announce(problem);
      } else if (problem) {
        taskScreen.showError(words.failureTitle, problem);
      } else {
        taskScreen.sendBody({ output: { kind: sourceKind, id: output.id } });
      }
    }

    // A result of this screen goes to the Image screen as the picture to change.
    function editOutput(output) {
      webui.imageEdit.editOutput(config.kind, output, words.outputName);
    }

    var compareView = webui.createCompareView(prefix, words.compare);

    function renderResult(output) {
      var name = sourceName(output);
      compareView.show(output);
      webui.imageEdit.showEditBlock(editButton, false, output);
      resultImage.alt = words.alt + ': ' + name;
      webui.setTextIfChanged(byId(prefix + '-result-name'), name);
      webui.setTextIfChanged(byId(prefix + '-result-detail'), detailText(output));
      refreshActions();
    }

    // A tpl-picture-card without this screen's own icon action: its "again" text button
    // does that, or nothing without config.hasAgainAction (Cut Out).
    function renderItem(output) {
      var card = webui.cloneTemplate('tpl-picture-card');
      var info = output.info || {};
      var name = sourceName(output);
      card.setAttribute('data-image-id', output.id);
      webui.field(card, 'thumbnail').src = config.isCardShowingInput && output.input_url ? output.input_url : output.url;
      webui.fillFields(card, { name: name, size: info.width ? sizeText(info.width, info.height) : '',
        'again-label': config.hasAgainAction ? words.againLabel : '' });
      var againButton = card.querySelector('[data-action="again"]');
      if (config.hasAgainAction) {
        againButton.querySelector('use').setAttribute('href', '#icon-' + ownAction);
      } else {
        againButton.remove();
      }
      card.querySelector('[data-action="' + ownAction + '"]').remove();
      card.querySelector('[data-action="open"]').setAttribute('aria-label',
        'Show this image large: ' + excerpt(name, 60));
      wireCardActions(card, config.kind, output, words.outputName);
      var cardEdit = card.querySelector('[data-action="edit"]');
      cardEdit.addEventListener('click', function () {
        editOutput(output);
      });
      webui.imageEdit.showEditBlock(cardEdit, true, output);
      return card;
    }

    editButton.addEventListener('click', function () {
      var output = taskScreen.currentOutput();
      if (output) {
        editOutput(output);
      }
    });

    taskScreen = webui.createTaskScreen({
      screen: prefix,
      task: config.task,
      kind: config.kind,
      endpoint: config.endpoint,
      submitLabel: words.submitLabel,
      failureTitle: words.failureTitle,
      doneAnnouncement: words.doneAnnouncement,
      deleteTitle: words.deleteTitle,
      deleteText: function (output) {
        var source = outputSource(output);
        return (source.kind === 'upload' && source.name ? words.resultNoun + ' of "' + excerpt(source.name) + '"'
          : words.resultNoun) + ' and the copy of its original kept with it are deleted from this computer.';
      },
      deletedAnnouncement: words.deletedAnnouncement,
      deleteFailureTitle: 'The image was not deleted.',
      keptText: function (maxKept) {
        return 'This computer keeps your newest ' + maxKept + ' ' + words.keptNoun + '; older ones are deleted automatically.';
      },
      fileName: fileName,
      // The server words each step: "Reading the image", "Enlarging part 12 of 48", "Cutting out".
      progressText: webui.taskScreen.jobDetailText,
      readForm: function () {
        return {};
      },
      writeForm: function () {},
      validate: validate,
      // The upload, then the POST of the screen.
      requestBody: function () {
        return choice.sourceBody();
      },
      formFocus: function () {
        return choice.chosen() ? chooseOtherButton : chooseButton;
      },
      resultBodyId: prefix + '-result-figure',
      recentListId: prefix + '-gallery',
      resultActionIds: { remove: prefix + '-delete' },
      focusAfterDoneId: prefix + '-download',
      renderResult: renderResult,
      renderItem: renderItem
    });

    wireResultActions(prefix, config.kind, taskScreen.currentOutput, function () {
      return words.outputName;
    });

    screen.addEventListener('webui:checkpoint', function (event) {
      var entry = event.detail.entry;
      if (entry && entry.limits) {
        limits = entry.limits;
        choice.render();
        taskScreen.validate();
        refreshActions();
      }
    });

    webui.checkpoints.subscribe(function () {
      var waiting = pendingTake;
      if (waiting && webui.checkpoints.reply) {
        pendingTake = null;
        takeOutput(waiting.sourceKind, waiting.output, waiting.name);
      }
    });

    screensByKind[config.kind] = { takeOutput: takeOutput, blockText: blockText, outputName: words.outputName };
  }

  // The name of a result of kind in a drop area ("Enlarged image"), '' for another kind.
  function outputName(kind) {
    return screensByKind[kind] ? screensByKind[kind].outputName : '';
  }

  webui.checkpoints.subscribe(refreshActions);

  webui.createPictureScreen = createPictureScreen;
  webui.pictureScreens = {
    wireResultActions: wireResultActions,
    wireCardActions: wireCardActions,
    refreshActions: refreshActions,
    showResultActionBlock: showResultActionBlock,
    outputName: outputName
  };
})();
