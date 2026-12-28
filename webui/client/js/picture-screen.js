/*
 * picture-screen.js -- the shared part of the screens that start from one picture:
 * Image Enlarge (enlarge.js), Cut Out (cutout.js), Colorize (colorize.js), Blur
 * Background (blur.js), Find Objects (detect.js) and Erase (erase.js), which make a picture, Describe
 * Pictures (describe.js), whose answer is a sentence, Moving 3D Photo (moving-photo.js), whose answer is a GIF,
 * and the Classify view (classifiers-classify.js), whose answer is a list of classes: the
 * picture choice, the task screen, the before / after view, the cards, and the actions
 * that send a result of Image, Image Enlarge, Cut Out, Colorize, Blur Background, Find Objects or Erase to one of these screens,
 * to Chat or to Classify, or put it in the drop area of another screen ("Use in…").
 * See docs/CLIENT.md "Picture screens".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // The picture screens by output kind, in the order their actions show on a result (no result has a Colorize, Blur or Find Objects button, only items of "Use in…"; only Erase's own have "Erase more").
  var PICTURE_ACTIONS = [{ kind: 'upscale', action: 'enlarge' }, { kind: 'cutout', action: 'cutout' },
    { kind: 'colorize', action: 'colorize' }, { kind: 'blur', action: 'blur' },
    { kind: 'detect', action: 'detect' }, { kind: 'erase', action: 'erase' }];
  // The caption of a result made from a result of another screen, by that result's kind.
  var FROM_TEXT = { image: 'From the Image screen', upscale: 'From Image Enlarge', cutout: 'From Cut Out',
    colorize: 'From Colorize', blur: 'From Blur Background', detect: 'From Find Objects', erase: 'From Erase' };
  var ENDING_CODES = ['model_missing', 'invalid_model', 'unknown_model', 'wrong_model', 'model_not_downloaded',
    'upload_not_saved', 'language_unknown', 'recording_invalid'];
  var NO_CLASSIFIER_TEXT = 'Train a classifier first on the Train Image Classifiers screen.';
  var screensByKind = {};
  // Action button -> {outputOf(), isCard}: the result it sends.
  var actionTargets = new WeakMap();

  var sizeText = webui.imageChoice.sizeText;
  var outputSource = webui.taskScreen.outputSource;
  var excerpt = webui.taskScreen.excerpt;

  // Whether every later picture, or section of a recording (Transcribe), would get the same refusal (or the program does not answer).
  function isRefusalForAll(error) {
    return error.isConnectionError === true || ENDING_CODES.indexOf(error.code) >= 0;
  }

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

  // Shows why the pressed action on a result did nothing under its row of buttons, until the next press on a result
  // or another screen; '' shows nothing.
  function showActionRefusal(button, text) {
    if (!text) {
      return;
    }
    var actions = button.closest('.result-actions, .image-card-actions');
    var refusal = actions.nextElementSibling;
    if (!refusal || !refusal.hasAttribute('data-action-refusal')) {
      refusal = document.createElement('div');
      refusal.className = 'form-error';
      refusal.setAttribute('role', 'alert');
      refusal.setAttribute('data-action-refusal', '');
      actions.after(refusal);
    }
    webui.setAlertText(refusal, text);
  }

  function clearActionRefusals() {
    document.querySelectorAll('[data-action-refusal]').forEach(function (refusal) {
      webui.setAlertText(refusal, '');
    });
  }

  document.addEventListener('webui:route', clearActionRefusals);
  // While capturing: before the pressed button's own listener shows a new one.
  document.addEventListener('click', function (event) {
    if (event.target.closest('.result-actions, .image-card')) {
      clearActionRefusals();
    }
  }, true);

  // nameOf(output): the result's name in the drop area of the target screen.
  function wireAction(button, targetKind, sourceKind, outputOf, nameOf, isCard) {
    button.setAttribute('data-picture-target', targetKind);
    actionTargets.set(button, { outputOf: outputOf, isCard: isCard });
    button.addEventListener('click', function () {
      var output = outputOf();
      if (output && screensByKind[targetKind]) {
        showActionRefusal(button, screensByKind[targetKind].takeOutput(sourceKind, output, nameOf(output)));
      }
    });
    showActionBlock(button);
  }

  // "Ask in Chat" and "Classify" put the result in their screen and start nothing.
  function wireChatAction(button, outputOf, nameOf) {
    button.addEventListener('click', function () {
      var output = outputOf();
      if (output) {
        webui.chatScreen.startWithPicture(output.url, nameOf(output));
      }
    });
  }

  function wireClassifyAction(button, sourceKind, outputOf, nameOf) {
    function showBlock() {
      webui.setDisabledReason(button, 'picture-action', webui.checkpoints.reply &&
        !webui.checkpoints.onDisk('classify').length ? NO_CLASSIFIER_TEXT : null);
    }
    button.addEventListener('click', function () {
      var output = outputOf();
      if (output) {
        showActionRefusal(button, webui.classifyView.takeOutput(sourceKind, output, nameOf(output)));
      }
    });
    webui.checkpoints.subscribe(showBlock);
    showBlock();
  }

  // "Use in…" after classifyButton, without the item of the result's own screen: puts the result in the drop area
  // of the pressed item's screen and starts nothing.
  function addUseInMenu(classifyButton, prefix, sourceKind, outputOf, nameOf) {
    classifyButton.after(webui.fileChoice.createUseInMenu('tpl-use-in', prefix, function (targetPrefix) {
      var output = outputOf();
      return output ? webui.fileTargets[targetPrefix].holdOutput(sourceKind, output, nameOf(output)) : '';
    }, showActionRefusal));
  }

  // The large view's #<prefix>-enlarge and #<prefix>-cutout (#<prefix>-again for its own kind),
  // #<prefix>-chat and #<prefix>-classify, each when present; "Use in…" is added after the last.
  function wireResultActions(prefix, sourceKind, outputOf, nameOf) {
    PICTURE_ACTIONS.forEach(function (pictureAction) {
      var button = byId(prefix + '-' + actionName(pictureAction, sourceKind));
      if (button) {
        wireAction(button, pictureAction.kind, sourceKind, outputOf, nameOf, false);
      }
    });
    var chatButton = byId(prefix + '-chat');
    if (chatButton) {
      wireChatAction(chatButton, outputOf, nameOf);
    }
    var classifyButton = byId(prefix + '-classify');
    if (classifyButton) {
      wireClassifyAction(classifyButton, sourceKind, outputOf, nameOf);
      addUseInMenu(classifyButton, prefix, sourceKind, outputOf, nameOf);
    }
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

  // ------------------------------------------------------------ Save as JPEG

  // "Save as JPEG" (#<prefix>-save-jpeg) of the result last given to show(output), named as its PNG
  // fileName(output); background(), optional: the item of background-choice.js to put behind it.
  function createJpegSave(prefix, fileName, background) {
    var button = byId(prefix + '-save-jpeg');
    var errorElement = byId(prefix + '-jpeg-error');
    var shownOutput = null;
    var makingIds = {};           // results whose JPEG is being made
    var failureTexts = {};        // result id -> why its last JPEG was not made

    function chosenBackground() {
      return background ? background() : {};
    }

    function failureText(error, usedBackground) {
      if (error.status === 404) {
        return 'This image is no longer on the server, so it was not saved.';
      }
      if (error.isUnread) {
        return 'The image could not be read. Press Save as JPEG to try again.';
      }
      return 'This browser could not make the JPEG. ' + (usedBackground.name
        ? 'Choose See-through, then press Save image to save it as PNG.' : 'Press Save image to save it as PNG.');
    }

    function renderButton() {
      var isMaking = Boolean(makingIds[shownOutput.id]);
      webui.setTextIfChanged(button.querySelector('[data-field="label"]'), isMaking ? 'Making the JPEG…'
        : background && !chosenBackground().name ? 'Save as JPEG (white background)' : 'Save as JPEG');
      webui.setDisabledReason(button, 'making', isMaking || null);
    }

    function show(output) {
      var isOther = !shownOutput || shownOutput.id !== output.id;
      shownOutput = output;
      renderButton();
      if (isOther) {
        webui.setAlertText(errorElement, failureTexts[output.id] || '');
      }
    }

    function forgetFailure(output) {
      delete failureTexts[output.id];
      webui.setAlertText(errorElement, '');
    }

    function save() {
      var output = shownOutput;
      var usedBackground = chosenBackground();
      if (makingIds[output.id]) {
        return;
      }
      forgetFailure(output);
      makingIds[output.id] = true;
      renderButton();
      webui.announce('Making the JPEG…');
      webui.imageChoice.jpegOverBackground(output.url, usedBackground).then(function (blob) {
        webui.taskScreen.saveBlob(blob, webui.imageChoice.fileNameOver(fileName(output), usedBackground, '.jpg'));
        webui.announce('The JPEG is ready.');
      }).catch(function (error) {
        window.console.warn('Save as JPEG: the image could not be saved', error);
        failureTexts[output.id] = failureText(error, usedBackground);
        // Another result shown meanwhile keeps its own line; the sentence waits for this one.
        if (shownOutput.id === output.id) {
          webui.setAlertText(errorElement, failureTexts[output.id]);
        }
      }).finally(function () {
        delete makingIds[output.id];
        renderButton();
        // The button lost the focus while it was disabled.
        if (document.activeElement === document.body) {
          button.focus({ preventScroll: true });
        }
      });
    }

    button.addEventListener('click', save);
    return {
      show: show,
      // Another background was chosen: the label may change, and the failures with the earlier one are over.
      backgroundChanged: function () {
        failureTexts = {};
        webui.setAlertText(errorElement, '');
        if (shownOutput) {
          renderButton();
        }
      }
    };
  }

  // ------------------------------------------------------------ "Change ..." on a result

  // #<prefix>-change of the shown result, with Apply and Cancel, opened by #<prefix>-change-open: Apply starts another
  // result from the stored files of this one, without a model. config: createPictureScreen's changePanel.
  function createChangePanel(prefix, config, taskScreen, busyText) {
    var panel = byId(prefix + '-change');
    var openButton = byId(prefix + '-change-open');
    var applyButton = byId(prefix + '-change-apply');
    var errorLine = byId(prefix + '-change-error');
    var changedId = null;         // the result being changed; null while the panel is closed

    function setOpen(isOpen) {
      panel.hidden = !isOpen;
      openButton.hidden = isOpen;
      webui.setAlertText(errorLine, '');
      if (config.onToggle) {
        config.onToggle(isOpen);
      }
    }

    function open() {
      var output = taskScreen.currentOutput();
      if (output) {
        changedId = output.id;
        config.fill(output.settings || {});
        setOpen(true);
        config.firstControl().focus();
      }
    }

    function close() {
      changedId = null;
      setOpen(false);
    }

    function apply() {
      var problem = busyText();
      webui.setAlertText(errorLine, problem);
      if (problem) {
        return;
      }
      webui.setDisabledReason(applyButton, 'sending', true);
      taskScreen.sendBody(Object.assign({ id: changedId }, config.fields()), true).finally(function () {
        webui.setDisabledReason(applyButton, 'sending', null);
        // Refused: the button lost the focus while it was disabled.
        if (changedId && document.activeElement === document.body) {
          applyButton.focus();
        }
      });
    }

    openButton.addEventListener('click', open);
    applyButton.addEventListener('click', apply);
    byId(prefix + '-change-cancel').addEventListener('click', function () {
      close();
      openButton.focus();
    });
    return {
      // Another result, also the one Apply made, closes the panel.
      showsOutput: function (output) {
        if (changedId && output.id !== changedId) {
          close();
        }
      }
    };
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
    // The picture action of a screen that makes a picture; null for Classify, Describe Pictures and Moving 3D Photo.
    var ownPictureAction = PICTURE_ACTIONS.filter(function (pictureAction) {
      return pictureAction.kind === config.kind;
    })[0] || null;
    var limits = null;           // "limits" of the screen's model
    var taskScreen = null;
    var changePanel = null;
    var sentFile = null;         // the chosen file of the last start; the choice may change before its job does
    var pendingTake = null;      // a result sent here before the list of models was read

    // words.compare, .file and .alt: a text, or a function of the output (Find Objects: marked or hidden).
    function outputWord(key, output) {
      return typeof words[key] === 'function' ? words[key](output) : words[key];
    }

    // The input limits in the words of the shared picture checks.
    function inputLimits() {
      return limits ? { side_max: limits.side_max, pixels_max: limits.pixels_max,
        upload_bytes_max: limits.upload_bytes_max, taker: words.taker } : null;
    }

    // The screen's own fields of a request (Blur Background); hasPicture: for the picture in the drop area.
    function requestFields(hasPicture) {
      return config.requestFields ? config.requestFields(hasPicture) : {};
    }

    // What the screen's own fields still need (Cut Out's words), or ''.
    function formProblem() {
      return config.formProblem ? config.formProblem() : '';
    }

    // Why no picture can be taken now, or ''.
    function busyText() {
      return taskScreen.isBatchPosting() ? 'Wait until the images have been sent, or press Stop.'
        : taskScreen.isSending() || choice.isUploading() ? 'Wait until the image has been sent.' : '';
    }

    // Several pictures at once: on a screen that makes a picture unless config.isSinglePicture, else with config.takesSeveral.
    var several = config.takesSeveral || (ownPictureAction && !config.isSinglePicture) ? webui.createPictureSeveral({
      prefix: prefix,
      words: words,
      limits: inputLimits,
      canMakeSmaller: config.canMakeSmaller,
      resultSize: function (width, height) {
        return config.resultSize ? config.resultSize(width, height, limits) : null;
      },
      busyText: busyText,
      onOpen: function () {
        choice.clear();
      },
      onChange: function () {
        taskScreen.validate();
      }
    }) : null;

    function isSeveral() {
      return several !== null && several.isOpen();
    }

    var choice = webui.createImageChoice({
      prefix: prefix,
      screen: screen,
      limits: inputLimits,
      resultSize: function (width, height) {
        return config.resultSize ? config.resultSize(width, height, limits) : null;
      },
      resultWords: words.resultSizeWords || '',
      isAccepting: config.isAccepting,
      takeFiles: several ? several.takeFiles : config.takeFiles,
      canMakeSmaller: config.canMakeSmaller,
      onMadeSmaller: config.onMadeSmaller,
      canCrop: config.canCrop,
      waitingButtons: config.waitingButtons,
      secondUpload: config.secondUpload,
      onRestored: config.onRestored,
      onPictureChanged: config.onPictureChanged,
      onChange: function () {
        if (config.onChoice) {
          config.onChoice(choice.chosen());
        }
        taskScreen.validate();
      },
      // The Choose button went away with the choice: the focus goes on.
      focusAfterChoice: function () {
        return config.focusAfterChoice && config.focusAfterChoice() ||
          (submitButton.disabled ? chooseOtherButton : submitButton);
      }
    });

    function validate() {
      if (isSeveral()) {
        return several.reason() || formProblem();
      }
      return choice.chosen() ? choice.reason() || formProblem() : words.chooseFirst || 'Choose an image first.';
    }

    function sourceName(output) {
      var source = outputSource(output);
      if (source.kind === 'upload') {
        return source.name || 'Image';
      }
      return (source.kind === config.kind && words.again) || FROM_TEXT[source.kind] || words.again || 'Image';
    }

    function resultName(output) {
      return webui.taskScreen.shownName(output, sourceName(output));
    }

    // "photo.jpg" -> "photo-enlarged.png" (config.fileExtension in place of ".png"); without a name "enlarged-<id>.png". A user's name stands alone.
    function fileName(output) {
      var source = outputSource(output);
      var base = source.kind === 'upload' && source.name ? webui.taskScreen.baseName(source.name) : '';
      var word = outputWord('file', output);
      return webui.taskScreen.savedBase(output, base ? base + '-' + word : word + '-' + output.id) + (config.fileExtension || '.png');
    }

    // "640 × 480 → 1280 × 960 · took 2 s"; "640 × 480 · took 2 s" without input_width;
    // config.detailWords and showsModelName: '640 × 480 · "the red car" · CLIPSeg · took 12 s'.
    function detailText(output) {
      var info = output.info || {};
      var parts = [];
      if (info.width) {
        // Classify keeps the original picture and shows the network input beside the model.
        parts.push(ownPictureAction && info.input_width ? sizeText(info.input_width, info.input_height) + ' → ' +
          sizeText(info.width, info.height) : sizeText(info.width, info.height));
      }
      if (config.detailWords && config.detailWords(output)) {
        parts.push('"' + config.detailWords(output) + '"');
      }
      if (config.showsModelName && output.checkpoint && output.checkpoint.name) {
        parts.push(output.checkpoint.name);
      }
      if (typeof info.elapsed_seconds === 'number') {
        parts.push(webui.taskScreen.tookText(info.elapsed_seconds));
      }
      return webui.taskScreen.namedDetail(output, outputSource(output).name, parts.join(' · '));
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

    // What the user does first while the screen's model is not on disk, or '' (also before the list of models is read).
    function modelStepText() {
      var availability = webui.checkpoints.reply ? webui.checkpoints.availability(config.task) : { state: 'ready' };
      if (availability.state === 'unusable') {
        return webui.checkpoints.unusableText(availability.entry);
      }
      return availability.state === 'ready' ? '' : availability.state === 'downloading'
        ? 'Press ' + words.submitLabel + ' when the download finishes.'
        : 'Download the model first, then press ' + words.submitLabel + '.';
    }

    // Why no result can be taken now, or ''.
    function outputRefusal() {
      return taskScreen.isBatchRunning() ? 'Wait until the images are finished, or press Stop.' : busyText();
    }

    // Opens the screen with a result in its drop area and starts no job; an open list of several pictures stays and
    // says so. Returns '', or why the result was not taken and the screen did not change.
    function holdOutput(sourceKind, output, name) {
      var refusal = outputRefusal();
      if (refusal) {
        return refusal;
      }
      webui.openScreen(prefix, function () {
        if (isSeveral()) {
          several.refuseOutput();
          return;
        }
        choice.chooseOutput(sourceKind, output, name);
        webui.announce('The image is in the drop area. ' + (choice.reason() || modelStepText() || formProblem() ||
          // A running job hides the button.
          'Press ' + words.submitLabel + (taskScreen.isBusy() ? ' when the running task finishes.' : '.')));
        if (config.onOutputChosen) {
          config.onOutputChosen();
        }
      });
      return '';
    }

    // A result sent here: the job starts while the model is on disk; otherwise, and always with config.onOutputChosen,
    // the result waits in the drop area beside the model's download, or for a field to fill. Returns '', or why the
    // result was not taken and the screen did not change.
    function takeOutput(sourceKind, output, name) {
      if (config.onOutputChosen) {
        return holdOutput(sourceKind, output, name);
      }
      var refusal = outputRefusal();
      if (refusal) {
        return refusal;
      }
      var problem = sourceTooLargeText(output);
      var modelState = webui.checkpoints.availability(config.task).state;
      // The error area would hide the progress and Stop of the running job.
      if (webui.checkpoints.reply && modelState === 'ready' && problem && taskScreen.isBusy()) {
        return problem;
      }
      if (window.location.hash !== '#' + prefix) {
        window.location.hash = '#' + prefix;
      }
      if (!webui.checkpoints.reply) {
        pendingTake = { sourceKind: sourceKind, output: output, name: name };
        return '';
      }
      if (modelState !== 'ready' && isSeveral()) {
        several.refuseOutput();
      } else if (modelState !== 'ready') {
        choice.chooseOutput(sourceKind, output, name);
        webui.announce('The image is in the drop area. ' + modelStepText());
      } else if (problem) {
        taskScreen.showError(words.failureTitle, problem);
      } else if (formProblem() && isSeveral()) {
        several.refuseOutput();
      } else if (formProblem()) {
        choice.chooseOutput(sourceKind, output, name);
        webui.announce('The image is in the drop area. ' + formProblem());
      } else {
        // A list of pictures chosen but not started stays.
        taskScreen.sendBody(Object.assign({ output: { kind: sourceKind, id: output.id } }, requestFields(false)));
      }
      return '';
    }

    // A result of this screen goes to the Image screen as the picture to change.
    function editOutput(button, output) {
      showActionRefusal(button, webui.imageEdit.editOutput(config.kind, output, words.outputName));
    }

    function altText(output) {
      return outputWord('alt', output) + ': ' + resultName(output);
    }

    // Without #<prefix>-compare (Classify) the result picture shows alone.
    var compareView = byId(prefix + '-compare') ? webui.createCompareView(prefix, '', {
      ids: function () {
        return taskScreen.shownIds();
      },
      find: function (id) {
        return taskScreen.findOutput(id);
      },
      alt: altText,
      resultWord: function (output) {
        return outputWord('compare', output);
      }
    }) : null;

    var jpegSave = ownPictureAction ? createJpegSave(prefix, fileName, config.background) : null;

    // config.showResult(output) shows a result that is no still picture; config.renderAnswer(output) draws what a result says besides its picture (the classes, the description).
    function renderResult(output) {
      var name = resultName(output);
      if (compareView) {
        compareView.show(output, outputWord('compare', output));
      } else if (config.showResult) {
        config.showResult(output);
      } else if (resultImage.getAttribute('src') !== output.url) {
        resultImage.src = output.url;
      }
      if (editButton) {
        webui.imageEdit.showEditBlock(editButton, false, output);
      }
      resultImage.alt = altText(output);
      webui.setTextIfChanged(byId(prefix + '-result-name'), name);
      webui.setTextIfChanged(byId(prefix + '-result-detail'), detailText(output));
      if (jpegSave) {
        jpegSave.show(output);
      }
      if (changePanel) {
        changePanel.showsOutput(output);
      }
      if (config.renderAnswer) {
        config.renderAnswer(output);
      }
      refreshActions();
    }

    function thumbnailUrl(output) {
      return output.poster_url || (config.isCardShowingInput && output.input_url) || output.url;
    }

    // A tpl-picture-card without this screen's own icon action ("again" does it, if hasAgainAction);
    // a screen that makes no picture keeps only open, delete and, with words.saveLabel, download.
    function renderItem(output) {
      var card = webui.cloneTemplate('tpl-picture-card');
      var info = output.info || {};
      var name = resultName(output);
      card.setAttribute('data-image-id', output.id);
      webui.field(card, 'thumbnail').src = thumbnailUrl(output);
      webui.fillFields(card, { name: name, size: config.cardText ? config.cardText(output)
        : info.width ? sizeText(info.width, info.height) : '',
        'again-label': config.hasAgainAction ? words.againLabel : '' });
      var againButton = card.querySelector('[data-action="again"]');
      if (config.hasAgainAction) {
        againButton.querySelector('use').setAttribute('href', '#icon-' + ownPictureAction.action);
      } else {
        againButton.remove();
      }
      card.querySelector('[data-action="open"]').setAttribute('aria-label',
        (words.openLabel || 'Show this image large') + ': ' + excerpt(name, 60));
      if (words.deleteLabel) {
        card.querySelector('[data-action="delete"]').setAttribute('aria-label', words.deleteLabel);
      }
      if (!ownPictureAction) {
        ['enlarge', 'cutout', 'edit'].concat(words.saveLabel ? [] : 'download').forEach(function (action) {
          card.querySelector('[data-action="' + action + '"]').remove();
        });
        if (words.saveLabel) {
          var saveLink = card.querySelector('[data-action="download"]');
          saveLink.setAttribute('aria-label', words.saveLabel);
          saveLink.title = words.saveLabel;
        }
        return card;
      }
      var ownButton = card.querySelector('[data-action="' + ownPictureAction.action + '"]');
      if (ownButton) {
        ownButton.remove();
      }
      wireCardActions(card, config.kind, output, words.outputName);
      var cardEdit = card.querySelector('[data-action="edit"]');
      cardEdit.addEventListener('click', function () {
        editOutput(cardEdit, output);
      });
      webui.imageEdit.showEditBlock(cardEdit, true, output);
      return card;
    }

    if (editButton) {
      editButton.addEventListener('click', function () {
        var output = taskScreen.currentOutput();
        if (output) {
          editOutput(editButton, output);
        }
      });
    }

    taskScreen = webui.createTaskScreen({
      screen: prefix,
      task: config.task,
      kind: config.kind,
      isOwnJob: config.isOwnJob,
      endpoint: config.endpoint,
      submitLabel: words.submitLabel,
      failureTitle: words.failureTitle,
      doneAnnouncement: words.doneAnnouncement,
      deleteTitle: words.deleteTitle,
      deleteText: function (output) {
        var source = outputSource(output);
        return (source.kind === 'upload' && source.name ? words.resultNoun + ' of "' + excerpt(source.name) + '"'
          : words.resultNoun) + (words.deletedFilesText || ' and the copy of its original kept with it are deleted' +
          ' from the server.');
      },
      deletedAnnouncement: words.deletedAnnouncement,
      deleteFailureTitle: words.deleteFailureTitle || 'The image was not deleted.',
      keptNoun: words.keptNoun,
      fileName: fileName,
      saveFile: config.saveFile,
      // The server words each step: "Reading the image", "Enlarging part 12 of 48", "Cutting out".
      progressText: config.progressText || webui.taskScreen.jobDetailText,
      readForm: config.readForm || function () {
        return {};
      },
      writeForm: config.writeForm || function () {},
      validate: validate,
      // The upload, then the POST of the screen.
      requestBody: function () {
        // Read before the upload, during which the user can change them.
        var fields = requestFields(!isSeveral());
        if (isSeveral()) {
          return several.firstBody(fields);
        }
        sentFile = choice.chosen().file;
        return choice.sourceBody().then(function (body) {
          return Object.assign(body, fields);
        });
      },
      batchBodies: several ? several.batchBodies : undefined,
      batchPartName: 'Image',
      isRefusalForAll: isRefusalForAll,
      onStarted: function (body, job) {
        if (config.onStarted) {
          config.onStarted(sentFile, job);
        }
      },
      onDone: config.onDone,
      formFocus: function () {
        return choice.chosen() ? chooseOtherButton : chooseButton;
      },
      resultBodyId: prefix + '-result-figure',
      recentListId: prefix + '-gallery',
      resultActionIds: { remove: prefix + '-delete' },
      focusAfterDoneId: config.focusAfterDoneId || prefix + '-download',
      renderResult: renderResult,
      renderItem: renderItem,
      resultName: resultName,
      thumbnailUrl: thumbnailUrl
    });

    if (config.changePanel) {
      changePanel = createChangePanel(prefix, config.changePanel, taskScreen, busyText);
    }

    // config.saveResult(output, fileName) says whether it saves the file itself, in place of the link.
    if (config.saveResult) {
      byId(prefix + '-download').addEventListener('click', function (event) {
        var output = taskScreen.currentOutput();
        if (output && config.saveResult(output, fileName(output))) {
          event.preventDefault();
        }
      });
    }

    wireResultActions(prefix, config.kind, taskScreen.currentOutput, function () {
      return words.outputName;
    });

    screen.addEventListener('webui:checkpoint', function (event) {
      var entry = event.detail.entry;
      if (entry && entry.limits) {
        limits = entry.limits;
        choice.render();
        if (several) {
          several.render();
        }
        taskScreen.validate();
        refreshActions();
      }
    });

    webui.checkpoints.subscribe(function () {
      var waiting = pendingTake;
      if (waiting && webui.checkpoints.reply) {
        pendingTake = null;
        // The pressed button is on another screen.
        var refusal = takeOutput(waiting.sourceKind, waiting.output, waiting.name);
        if (refusal) {
          webui.announce(refusal);
        }
      }
    });

    // Only a screen that makes a picture takes results of the other screens.
    if (ownPictureAction) {
      screensByKind[config.kind] = { takeOutput: takeOutput, blockText: blockText, outputName: words.outputName };
    }
    if (ownPictureAction || config.isFileTarget) {
      webui.fileTargets[prefix] = { busyText: busyText, choose: choice.takeShown,
        holdOutput: holdOutput };
    }
    return { choice: choice, taskScreen: taskScreen, compareView: compareView, jpegSave: jpegSave,
      modelStepText: modelStepText };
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
    createJpegSave: createJpegSave,
    refreshActions: refreshActions,
    showResultActionBlock: showResultActionBlock,
    showActionRefusal: showActionRefusal,
    outputName: outputName,
    isRefusalForAll: isRefusalForAll
  };
})();
