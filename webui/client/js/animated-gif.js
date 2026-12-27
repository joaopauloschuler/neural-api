/*
 * animated-gif.js -- the Make an Animated GIF screen (no model from Models): the user puts pictures in an order, and
 * POST /api/animated-gif turns them into one GIF. The page reads each picture (upright, one at a time), keeps a small canvas of
 * it, and sends JPEG copies of one size. Results: GET /api/outputs/animated_gif. See docs/CLIENT.md "Make an Animated GIF".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var imageChoice = webui.imageChoice;
  var outputSource = webui.taskScreen.outputSource;
  var excerpt = webui.taskScreen.excerpt;

  var SCREEN_NAME = 'animated-gif';
  var PATH = '/api/animated-gif';
  var START_WIDTH = 480;
  var FRAME_MS_STEP = 10;          // a GIF counts in hundredths of a second
  // The first quality whose file is within the server's limit goes.
  var JPEG_QUALITIES = [0.9, 0.8, 0.65, 0.5, 0.3, 0.1];
  // Up to 50 pictures make tens of MB, which take a while from a phone.
  var SEND_TIMEOUT_MS = 120000;

  var screen = byId('screen-animated-gif');
  var drop = byId('animated-gif-drop');
  var fileInput = byId('animated-gif-file');
  var pictureList = byId('animated-gif-list');
  var secondsBox = byId('animated-gif-seconds');
  var widthSelect = byId('animated-gif-width');
  var repeatBox = byId('animated-gif-repeat');
  var backBox = byId('animated-gif-back');
  var resultImage = byId('animated-gif-result-image');
  var submitButton = byId('animated-gif-submit');
  var motionButton = byId('animated-gif-motion');
  var reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  var limits = null;               // of GET PATH
  var limitsProblem = '';
  var isReadingLimits = false;
  var wantedWidth = START_WIDTH;   // until the limits tell the widths
  var pictures = [];               // {name, width, height, canvas, row}, in the order of the GIF
  var waitingFiles = [];           // chosen, not read yet
  var isReading = false;
  var readPos = 0;                 // of the file being read, among those read in one go
  var clearSerial = 0;             // a picture read during "Remove all" is dropped
  var shownOutput = null;
  var isPlaying = true;
  var drawnMotion = '';            // what resultImage shows: output id and still or playing
  var taskScreen = null;

  // ---------------------------------------------------------------- the pictures

  function shownName(file) {
    return webui.fileChoice.displayName(file.name) || 'Picture';
  }

  function formProblem() {
    var isTimeWrong = frameMs() === null;
    if (!limits) {
      return limitsProblem || 'Reading the limits…';
    }
    if (isReading || waitingFiles.length > 0) {
      return 'Wait until the pictures have been read.';
    }
    if (pictures.length < limits.min_pictures) {
      return 'Choose at least ' + limits.min_pictures + ' pictures.';
    }
    if (pictures.length > limits.max_pictures) {
      return 'Up to ' + limits.max_pictures + ' pictures. Remove ' + (pictures.length - limits.max_pictures) + '.';
    }
    return isTimeWrong ? 'Time per picture must be ' + limits.min_frame_ms / 1000 + ' to ' + limits.max_frame_ms / 1000 +
      ' seconds.' : '';
  }

  // The time per picture as the server takes it; null while the box holds no such time.
  function frameMs() {
    var seconds = webui.readNumberBox(secondsBox, false).value;
    secondsBox.classList.toggle('is-invalid', seconds === null);
    return seconds === null ? null : Math.round(seconds * 1000 / FRAME_MS_STEP) * FRAME_MS_STEP;
  }

  // The size of the GIF: the chosen width in the shape of the first picture, smaller when that is too high.
  function gifSize() {
    var width = Number(widthSelect.value);
    var height = Math.max(1, Math.round(width * pictures[0].height / pictures[0].width));
    return height <= limits.max_side ? { width: width, height: height }
      : { width: Math.max(1, Math.round(limits.max_side * pictures[0].width / pictures[0].height)), height: limits.max_side };
  }

  function secondsText(seconds) {
    return seconds < 60 ? Number(seconds.toFixed(2)) + ' s' : webui.formatDuration(seconds * 1000);
  }

  function planText() {
    if (formProblem()) {
      return '';
    }
    var size = gifSize();
    var frameCount = backBox.checked ? 2 * pictures.length - 2 : pictures.length;
    return 'The GIF will be ' + imageChoice.sizeText(size.width, size.height) + ' pixels and ' +
      secondsText(frameCount * frameMs() / 1000) + ' long.' +
      (size.width < Number(widthSelect.value) ? ' It is narrower than you chose, because it can be at most ' + limits.max_side +
        ' pixels high.' : '');
  }

  function renderRows() {
    webui.placeRows(pictureList, pictures.map(function (picture) { return picture.row; }));
    pictures.forEach(function (picture, picturePos) {
      webui.fillFields(picture.row, { number: String(picturePos + 1) });
      picture.row.querySelector('[data-action="earlier"]').disabled = picturePos === 0;
      picture.row.querySelector('[data-action="later"]').disabled = picturePos === pictures.length - 1;
    });
  }

  function render() {
    var hasFiles = pictures.length > 0 || isReading || waitingFiles.length > 0;
    drop.setAttribute('data-state', hasFiles ? 'chosen' : 'empty');
    webui.setTextIfChanged(byId('animated-gif-count'), isReading ? 'Reading picture ' + readPos + ' of ' + (readPos + waitingFiles.length) + '…'
      : count(pictures.length || waitingFiles.length, 'picture'));
    byId('animated-gif-order').hidden = pictures.length === 0;
    renderRows();
    renderForm();
  }

  function renderForm() {
    webui.setTextIfChanged(byId('animated-gif-plan'), planText());
    if (taskScreen) {
      taskScreen.validate();
    }
  }

  function showFileError(text) {
    webui.setAlertText(byId('animated-gif-file-error'), text);
  }

  // More than twice the most pictures are refused as a whole: the user cannot remove so many one by one. earlierFiles still wait.
  function refuseTooMany(earlierFiles) {
    var total = pictures.length + waitingFiles.length + (isReading ? 1 : 0);
    if (total > 2 * limits.max_pictures) {
      waitingFiles = earlierFiles;
      showFileError('Up to ' + limits.max_pictures + ' pictures. You chose ' + total.toLocaleString('en-US') + '. Choose fewer.');
    }
  }

  // Files chosen together go in the order of their names, "2" before "10": browsers give them in no certain order.
  function addFiles(files) {
    if (files.length === 0) {
      return;
    }
    var earlierFiles = waitingFiles;
    showFileError('');
    waitingFiles = earlierFiles.concat(files.slice().sort(function (fileA, fileB) {
      return fileA.name.localeCompare(fileB.name, undefined, { numeric: true });
    }));
    if (limits) {
      refuseTooMany(earlierFiles);
    }
    render();
    moveLostFocus();
    readWaiting();
  }

  // The drop area has one button while it is empty and another one after that.
  function chooseButton() {
    return byId(drop.dataset.state === 'empty' ? 'animated-gif-choose' : 'animated-gif-add');
  }

  function moveLostFocus() {
    var focused = document.activeElement;
    if (!screen.hidden && (focused === document.body || !focused.offsetWidth)) {
      chooseButton().focus({ preventScroll: true });
    }
  }

  // The part of the picture that the largest GIF can show; an open large photo would take 4 bytes per pixel.
  function keptCanvas(bitmap) {
    var shrink = Math.min(1, limits.widths[limits.widths.length - 1] / bitmap.width, limits.max_side / bitmap.height);
    return imageChoice.canvasOfSize(bitmap, Math.max(1, Math.round(bitmap.width * shrink)),
      Math.max(1, Math.round(bitmap.height * shrink)), '#fff');
  }

  async function readFile(file) {
    var bitmap = (await imageChoice.readPicture(file, false)).bitmap;
    try {
      var picture = { name: shownName(file), width: bitmap.width, height: bitmap.height, canvas: keptCanvas(bitmap), row: null };
      picture.row = createRow(picture);
      return picture;
    } finally {
      bitmap.close();
    }
  }

  // One picture at a time. Files chosen before the limits were known wait for them.
  async function readWaiting() {
    if (isReading || !limits) {
      return;
    }
    refuseTooMany([]);
    var unreadNames = [];
    readPos = 0;
    while (waitingFiles.length > 0) {
      var file = waitingFiles.shift();
      var serial = clearSerial;
      isReading = true;
      readPos++;
      render();
      var picture = await readFile(file).catch(function () { return null; });
      if (serial !== clearSerial) {
        unreadNames = [];
      } else if (picture) {
        pictures.push(picture);
      } else {
        unreadNames.push(shownName(file));
      }
    }
    isReading = false;
    render();
    moveLostFocus();
    if (readPos > 0) {
      webui.announce('The list has ' + count(pictures.length, 'picture') + '.');
    }
    if (unreadNames.length > 0) {
      showFileError(imageChoice.leftOutText(unreadNames));
    }
  }

  // ---------------------------------------------------------------- the order

  function createRow(picture) {
    var row = webui.cloneTemplate('tpl-animated-gif-row');
    row.querySelector('img').src = imageChoice.thumbnailUrl(picture.canvas);
    webui.fillFields(row, { name: picture.name });
    row.querySelector('[data-field="name"]').title = picture.name;
    [['earlier', 'Move earlier'], ['later', 'Move later'], ['remove', 'Remove']].forEach(function (action) {
      row.querySelector('[data-action="' + action[0] + '"]').setAttribute('aria-label', action[1] + ': ' + excerpt(picture.name, 60));
    });
    row.addEventListener('click', function (event) {
      var button = event.target.closest('[data-action]');
      if (button && button.dataset.action === 'remove') {
        removePicture(picture);
      } else if (button) {
        movePicture(picture, button);
      }
    });
    return row;
  }

  function movePicture(picture, button) {
    var picturePos = pictures.indexOf(picture);
    var newPos = picturePos + (button.dataset.action === 'earlier' ? -1 : 1);
    pictures.splice(picturePos, 1);
    pictures.splice(newPos, 0, picture);
    render();
    // The row lost the focus when it moved; at an end of the list its other button takes it.
    (button.disabled ? picture.row.querySelector('[data-action]:not(:disabled)') : button).focus({ preventScroll: true });
    picture.row.scrollIntoView({ block: 'nearest' });
    webui.announce('Picture ' + (picturePos + 1) + ' is now ' + (newPos + 1) + ' of ' + pictures.length + '.');
  }

  function removePicture(picture) {
    var picturePos = pictures.indexOf(picture);
    pictures.splice(picturePos, 1);
    showFileError('');
    render();
    var next = pictures[Math.min(picturePos, pictures.length - 1)];
    (next ? next.row.querySelector('[data-action="remove"]') : chooseButton()).focus();
    webui.announce('Picture ' + (picturePos + 1) + ' was removed. ' + count(pictures.length, 'picture') + ' left.');
  }

  function removeAll() {
    clearSerial++;
    pictures = [];
    waitingFiles = [];
    showFileError('');
    render();
    chooseButton().focus();
    webui.announce('All pictures were removed.');
  }

  // ---------------------------------------------------------------- the request

  // Draws the whole picture in the middle of canvas, on white.
  function drawFrame(canvas, picture) {
    var context = canvas.getContext('2d');
    var scale = Math.min(canvas.width / picture.width, canvas.height / picture.height);
    // A picture of the same shape fills the canvas, also where rounding would leave a white line.
    var hasSameShape = Math.abs(canvas.width * picture.height / picture.width - canvas.height) < 1 ||
      Math.abs(canvas.height * picture.width / picture.height - canvas.width) < 1;
    var width = hasSameShape ? canvas.width : Math.max(1, Math.round(picture.width * scale));
    var height = hasSameShape ? canvas.height : Math.max(1, Math.round(picture.height * scale));
    context.imageSmoothingQuality = 'high';
    context.fillStyle = '#fff';
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(picture.canvas, Math.round((canvas.width - width) / 2), Math.round((canvas.height - height) / 2), width, height);
  }

  function jpegOf(canvas, picture) {
    drawFrame(canvas, picture);
    for (var tryPos = 0; tryPos < JPEG_QUALITIES.length; tryPos++) {
      var jpeg = imageChoice.jpegBase64(canvas, JPEG_QUALITIES[tryPos], limits.max_picture_bytes);
      if (jpeg) {
        return jpeg;
      }
    }
    throw new Error('This browser could not make a small copy of "' + excerpt(picture.name, 60) + '". Remove it, or choose a smaller width.');
  }

  async function requestBody() {
    // The user can change the list and the form meanwhile.
    var sentPictures = pictures.slice();
    // One canvas for all: phones limit the memory of all canvases together.
    var canvas = Object.assign(document.createElement('canvas'), gifSize());
    var body = { pictures: [], name: sentPictures[0].name, frame_ms: frameMs(), repeat: repeatBox.checked, back_and_forth: backBox.checked };
    webui.setDisabledReason(submitButton, 'pictures', 'Sending the pictures…');
    for (var picturePos = 0; picturePos < sentPictures.length; picturePos++) {
      body.pictures.push(jpegOf(canvas, sentPictures[picturePos]));
      // The page stays usable between two pictures.
      await new Promise(function (resolve) { window.setTimeout(resolve, 0); });
    }
    return body;
  }

  // ---------------------------------------------------------------- the limits

  function takeLimits(newLimits) {
    limits = newLimits;
    limitsProblem = '';
    secondsBox.setAttribute('data-min', String(limits.min_frame_ms / 1000));
    secondsBox.setAttribute('data-max', String(limits.max_frame_ms / 1000));
    widthSelect.replaceChildren.apply(widthSelect, limits.widths.map(function (width) {
      return new window.Option(width + ' pixels', String(width));
    }));
    setWidth(wantedWidth);
    webui.setTextIfChanged(byId('animated-gif-drop-text'), 'Drop pictures here, or paste them: ' + limits.min_pictures + ' to ' +
      limits.max_pictures + '.');
  }

  function setWidth(width) {
    wantedWidth = width;
    if (limits) {
      widthSelect.value = String(limits.widths.indexOf(width) >= 0 ? width : limits.widths[limits.widths.length - 1]);
    }
  }

  function readLimits() {
    if (limits || isReadingLimits) {
      return;
    }
    isReadingLimits = true;
    webui.api.get(PATH).then(function (reply) {
      takeLimits(reply.limits);
      readWaiting();
    }).catch(function (error) {
      limitsProblem = error.message;
    }).then(function () {
      isReadingLimits = false;
      render();
    });
  }

  function onShown() {
    if (!screen.hidden) {
      readLimits();
      showMotion();
    }
  }

  // ---------------------------------------------------------------- results

  // The first file's name, else "12 pictures"; the server's text can hold text-direction characters.
  function sourceName(output) {
    return webui.fileChoice.displayName(outputSource(output).name);
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, sourceName(output) || count(output.info.picture_count, 'picture'));
  }

  // "beach.jpg" -> "beach.gif".
  function fileName(output) {
    var base = webui.taskScreen.cleanFileBase(webui.taskScreen.baseName(sourceName(output)));
    return webui.taskScreen.savedBase(output, base || 'animated-' + output.id) + '.gif';
  }

  function sizeAndCount(output) {
    return imageChoice.sizeText(output.info.width, output.info.height) + ' · ' + count(output.info.picture_count, 'picture');
  }

  function detailText(output) {
    return webui.taskScreen.namedDetail(output, sourceName(output), [sizeAndCount(output),
      output.settings.back_and_forth && 'back and forth', secondsText(output.info.duration_seconds),
      output.settings.repeat === false && 'plays once', imageChoice.fileSizeText(output.bytes)].filter(Boolean).join(' · '));
  }

  // A canvas always gets the first picture of a GIF. source: an image that has the GIF.
  function drawStill(source, output) {
    resultImage.src = imageChoice.canvasOfSize(source, output.info.width, output.info.height).toDataURL('image/png');
  }

  // The server's small still shows until the page has the first picture of the GIF in its full size.
  function showStill(output) {
    var stillMotion = drawnMotion;
    var gif = new window.Image();
    if (resultImage.getAttribute('src') === output.url && resultImage.complete && resultImage.naturalWidth > 0) {
      drawStill(resultImage, output);
      return;
    }
    resultImage.src = output.poster_url;
    gif.src = output.url;
    gif.decode().then(function () {
      if (drawnMotion === stillMotion) {
        drawStill(gif, output);
      }
    }).catch(function () {
      // The small still stays.
    });
  }

  // Shows the GIF or its still. A hidden screen loads neither: a GIF can have 30 MB.
  function showMotion() {
    if (!shownOutput || screen.hidden) {
      return;
    }
    var motion = shownOutput.id + (isPlaying ? ' playing' : ' still');
    webui.setTextIfChanged(motionButton.querySelector('[data-field="label"]'), isPlaying ? 'Show still picture' : 'Play');
    motionButton.querySelector('use').setAttribute('href', isPlaying ? '#icon-pause' : '#icon-play');
    if (motion === drawnMotion) {
      return;
    }
    drawnMotion = motion;
    resultImage.style.setProperty('--gif-width', shownOutput.info.width);
    resultImage.style.setProperty('--gif-height', shownOutput.info.height);
    if (isPlaying) {
      resultImage.src = shownOutput.url;
    } else {
      showStill(shownOutput);
    }
  }

  function renderResult(output) {
    if (!shownOutput || shownOutput.id !== output.id) {
      isPlaying = !reducedMotion.matches;
    }
    shownOutput = output;
    resultImage.alt = 'Animated GIF: ' + resultName(output);
    webui.setTextIfChanged(byId('animated-gif-result-name'), resultName(output));
    webui.setTextIfChanged(byId('animated-gif-result-detail'), detailText(output));
    showMotion();
  }

  // A tpl-picture-card with the still picture; the other screens take no GIF.
  function renderItem(output) {
    var card = webui.cloneTemplate('tpl-picture-card');
    card.setAttribute('data-image-id', output.id);
    webui.field(card, 'thumbnail').src = output.poster_url;
    webui.fillFields(card, { name: resultName(output), size: sizeAndCount(output) });
    ['again', 'enlarge', 'cutout', 'edit'].forEach(function (action) {
      card.querySelector('[data-action="' + action + '"]').remove();
    });
    card.querySelector('[data-action="open"]').setAttribute('aria-label', 'Show this GIF large: ' + excerpt(resultName(output), 60));
    card.querySelector('[data-action="download"]').setAttribute('aria-label', 'Save GIF');
    card.querySelector('[data-action="download"]').title = 'Save GIF';
    card.querySelector('[data-action="delete"]').setAttribute('aria-label', 'Delete GIF');
    return card;
  }

  // ---------------------------------------------------------------- start

  taskScreen = webui.createTaskScreen({
    screen: SCREEN_NAME,
    task: null,
    kind: 'animated_gif',
    endpoint: PATH,
    sendTimeoutMs: SEND_TIMEOUT_MS,
    submitLabel: 'Make GIF',
    failureTitle: 'The GIF was not made.',
    doneAnnouncement: 'The GIF is ready.',
    deleteTitle: 'Delete this GIF?',
    deleteText: function (output) {
      return (sourceName(output) ? 'The GIF that starts with "' + excerpt(sourceName(output)) + '"' : 'This GIF') +
        ' is deleted from the server. Your pictures stay where they are.';
    },
    deletedAnnouncement: 'GIF deleted.',
    deleteFailureTitle: 'The GIF was not deleted.',
    keptNoun: 'GIFs',
    keptNote: 'The pictures you choose are not kept.',
    fileName: fileName,
    // "Picture 3 of 12".
    progressText: webui.taskScreen.jobDetailText,
    readForm: function () {
      return { seconds: secondsBox.value.trim(), width: limits ? Number(widthSelect.value) : wantedWidth,
        isRepeated: repeatBox.checked, isBackAndForth: backBox.checked };
    },
    writeForm: function (values) {
      secondsBox.value = values.seconds || secondsBox.value;
      setWidth(values.width || START_WIDTH);
      repeatBox.checked = values.isRepeated !== false;
      backBox.checked = values.isBackAndForth === true;
    },
    validate: formProblem,
    requestBody: requestBody,
    onSendingEnd: function () { webui.setDisabledReason(submitButton, 'pictures', null); },
    formFocus: chooseButton,
    resultBodyId: 'animated-gif-result-figure',
    recentListId: 'animated-gif-gallery',
    resultActionIds: { remove: 'animated-gif-delete' },
    focusAfterDoneId: 'animated-gif-download',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName,
    thumbnailUrl: function (output) { return output.poster_url; }
  });

  ['animated-gif-choose', 'animated-gif-add'].forEach(function (id) {
    byId(id).addEventListener('click', function () { fileInput.click(); });
  });
  fileInput.addEventListener('change', function () {
    var files = Array.from(fileInput.files);
    fileInput.value = '';
    addFiles(files);
  });
  byId('animated-gif-clear').addEventListener('click', removeAll);
  [secondsBox, widthSelect, repeatBox, backBox].forEach(function (field) {
    field.addEventListener('input', renderForm);
  });
  motionButton.addEventListener('click', function () {
    isPlaying = !isPlaying;
    showMotion();
  });
  webui.fileChoice.wireFileDrop(screen, drop, function () { return true; }, function (event) {
    addFiles(Array.from(event.dataTransfer.files));
  });
  webui.fileChoice.wireFilePaste(function () { return !screen.hidden; }, /^image\//, addFiles);
  // Home hands several pictures over.
  webui.fileTargets[SCREEN_NAME] = {
    busyText: function () { return ''; },
    choose: function (file, files) { addFiles(files); }
  };
  document.addEventListener('webui:route', onShown);
  webui.connection.subscribe(function (isLost) {
    if (!isLost) {
      onShown();
    }
  });
  render();
  onShown();
})();
