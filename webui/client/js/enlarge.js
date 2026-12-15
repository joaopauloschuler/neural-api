/*
 * enlarge.js -- the Image Enlarge screen: one image chosen (button, drop or
 * paste; image-choice.js), sent with POST /api/uploads, then POST /api/upscale;
 * results from GET /api/outputs/upscale with a before / after slider. The limits
 * come from "limits" of the upscale model in GET /api/checkpoints/<id>.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var screen = byId('screen-enlarge');
  var submitButton = byId('enlarge-submit');
  var chooseButton = byId('enlarge-choose');
  var chooseOtherButton = byId('enlarge-choose-other');
  var resultImage = byId('enlarge-result-image');
  var againButton = byId('enlarge-again');
  var editButton = byId('enlarge-edit');
  var limits = null;           // "limits" of the upscale model
  var taskScreen = null;

  // ------------------------------------------------------------ words

  var sizeText = webui.imageChoice.sizeText;

  function scale() {
    return (limits && limits.scale) || 2;
  }

  // The input limits in the words of the shared picture checks.
  function inputLimits() {
    return limits ? { side_max: limits.side_max, pixels_max: limits.pixels_max,
      upload_bytes_max: limits.upload_bytes_max, taker: 'Image Enlarge' } : null;
  }

  function tooLargeText(width, height) {
    return webui.imageChoice.tooLargeText(width, height, inputLimits());
  }

  // ------------------------------------------------------------ the chosen image

  var choice = webui.createImageChoice({
    prefix: 'enlarge',
    screen: screen,
    limits: inputLimits,
    resultSize: function (width, height) {
      return { width: width * scale(), height: height * scale() };
    },
    resultWords: 'enlarged to',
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

  // ------------------------------------------------------------ results

  // settings.source of an output: {kind: 'upload', name} or {kind: 'image' | 'upscale', id}.
  function outputSource(output) {
    return (output.settings && output.settings.source) || {};
  }

  function sourceName(output) {
    var source = outputSource(output);
    if (source.kind === 'upload') {
      return source.name || 'Image';
    }
    return source.kind === 'image' ? 'From the Image screen' : 'Enlarged again';
  }

  // "photo.jpg" -> "photo-enlarged.png".
  function fileName(output) {
    var source = outputSource(output);
    var base = source.kind === 'upload' && source.name ? source.name.replace(/\.[^.]*$/, '') : '';
    return (base || 'enlarged-' + output.id) + (base ? '-enlarged' : '') + '.png';
  }

  // "640 × 480 → 1280 × 960 · took 2 s".
  function detailText(output) {
    var info = output.info || {};
    var parts = [];
    if (info.input_width && info.width) {
      parts.push(sizeText(info.input_width, info.input_height) + ' → ' + sizeText(info.width, info.height));
    }
    if (typeof info.elapsed_seconds === 'number') {
      parts.push(webui.taskScreen.tookText(info.elapsed_seconds));
    }
    return parts.join(' · ');
  }

  // The refusal when an output (of Image or of this screen) is above the input limits, else ''.
  function sourceTooLargeText(output) {
    var info = output.info || {};
    return info.width ? tooLargeText(info.width, info.height) : '';
  }

  var compareView = webui.createCompareView('enlarge', 'enlarged');

  function renderResult(output) {
    var name = sourceName(output);
    compareView.show(output);
    webui.imageEdit.showEditBlock(editButton, false, output);
    resultImage.alt = 'Enlarged: ' + name;
    webui.setTextIfChanged(byId('enlarge-result-name'), name);
    webui.setTextIfChanged(byId('enlarge-result-detail'), detailText(output));
    webui.setDisabledReason(againButton, 'size', sourceTooLargeText(output) || null);
  }

  // The card shows the input (a quarter of the pixels); the large view shows the result.
  function renderItem(output) {
    var card = webui.cloneTemplate('tpl-enlarge-card');
    var info = output.info || {};
    var name = sourceName(output);
    card.setAttribute('data-image-id', output.id);
    webui.field(card, 'thumbnail').src = output.input_url || output.url;
    webui.fillFields(card, { name: name, size: info.width ? sizeText(info.width, info.height) : '' });
    card.querySelector('[data-action="open"]').setAttribute('aria-label',
      'Show this image large: ' + webui.taskScreen.excerpt(name, 60));
    var cardAgain = card.querySelector('[data-action="enlarge-again"]');
    cardAgain.hidden = sourceTooLargeText(output) !== '';
    cardAgain.addEventListener('click', function () {
      enlargeOutput('upscale', output);
    });
    var cardEdit = card.querySelector('[data-action="edit"]');
    cardEdit.addEventListener('click', function () {
      editOutput(output);
    });
    webui.imageEdit.showEditBlock(cardEdit, true, output);
    return card;
  }

  // Sends an output of Image or of this screen to be enlarged; shows the job here.
  function enlargeOutput(kind, output) {
    if (window.location.hash !== '#enlarge') {
      window.location.hash = '#enlarge';
    }
    var problem = sourceTooLargeText(output);
    if (problem && taskScreen.isBusy()) {
      // The error area would hide the progress and Stop of the running job.
      webui.announce(problem);
    } else if (problem) {
      taskScreen.showError('The image was not enlarged.', problem);
    } else {
      taskScreen.sendBody({ output: { kind: kind, id: output.id } });
    }
  }

  // An enlarged image goes to the Image screen as the picture to change.
  function editOutput(output) {
    webui.imageEdit.editOutput('upscale', output, 'Enlarged image');
  }

  againButton.addEventListener('click', function () {
    var output = taskScreen.currentOutput();
    if (output) {
      enlargeOutput('upscale', output);
    }
  });

  editButton.addEventListener('click', function () {
    var output = taskScreen.currentOutput();
    if (output) {
      editOutput(output);
    }
  });

  taskScreen = webui.createTaskScreen({
    screen: 'enlarge',
    task: 'upscale',
    kind: 'upscale',
    endpoint: '/api/upscale',
    submitLabel: 'Enlarge',
    failureTitle: 'The image was not enlarged.',
    doneAnnouncement: 'The enlarged image is ready.',
    deleteTitle: 'Delete this enlarged image?',
    deleteText: function (output) {
      var source = outputSource(output);
      return (source.kind === 'upload' && source.name ? 'The enlarged image of "' +
        webui.taskScreen.excerpt(source.name) + '"' : 'The enlarged image') +
        ' and the copy of its original kept with it are deleted from this computer.';
    },
    deletedAnnouncement: 'Image deleted.',
    deleteFailureTitle: 'The image was not deleted.',
    keptText: function (maxKept) {
      return 'This computer keeps your newest ' + maxKept + ' enlarged images; older ones are deleted automatically.';
    },
    fileName: fileName,
    // "Reading the image", "Enlarging part 12 of 48", "Saving the image".
    progressText: function (job) {
      return job.state === 'running' ? job.detail || '' : '';
    },
    readForm: function () {
      return {};
    },
    writeForm: function () {},
    validate: validate,
    // The upload, then POST /api/upscale.
    requestBody: function () {
      return choice.sourceBody();
    },
    formFocus: function () {
      return choice.chosen() ? chooseOtherButton : chooseButton;
    },
    resultBodyId: 'enlarge-result-figure',
    recentListId: 'enlarge-gallery',
    resultActionIds: { remove: 'enlarge-delete' },
    focusAfterDoneId: 'enlarge-download',
    renderResult: renderResult,
    renderItem: renderItem
  });

  screen.addEventListener('webui:checkpoint', function (event) {
    var entry = event.detail.entry;
    if (entry && entry.limits) {
      limits = entry.limits;
      choice.render();
      taskScreen.validate();
      var output = taskScreen.currentOutput();
      if (output) {
        webui.setDisabledReason(againButton, 'size', sourceTooLargeText(output) || null);
      }
    }
  });

  webui.enlarge = { enlargeOutput: enlargeOutput };
})();
