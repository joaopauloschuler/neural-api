/*
 * detect.js -- the Find Objects screen on the shared picture screen (picture-screen.js):
 * POST /api/detect marks the things the model knows, or what #detect-words names for a model
 * with "takes_words", in the chosen picture; "detections" of the
 * result's info fills the counts and the list below it. "Hide selected" covers the ticked
 * objects in the unmarked input (POST /api/detect/hide, no model needed): a new result whose
 * info has "hidden" and no "detections". "Erase…" opens Erase with that input and the ticked
 * objects marked. Results: GET /api/outputs/detect.
 * Its Video mode (#detect/video) is video-mode.js with POST /api/detect/video, which covers
 * every face RetinaFace finds. See docs/CLIENT.md "Find Objects".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var OLD_OBJECTS_MAX = 100;      // the most objects of a result without "has_more_detections"
  var NOT_COVERED_TEXT = 'The model found more objects than the list could show. Those are not covered.';
  var OUTPUT_NAME = 'Image from Find Objects';
  var store = webui.checkpoints;
  var slider = byId('detect-confidence');
  var wordsInput = byId('detect-words');
  var chosenEntry = null;         // the model of the last webui:checkpoint, with its limits
  var confidences = {};           // model id -> the percentage the user chose for it
  var sharedConfidence;           // the percentage stored before each model had its own: the recommended model's

  // The user's percentage for the model, else the default of its range.
  function confidenceOf(entry) {
    var range = entry.limits.min_confidence;
    var chosen = Object.prototype.hasOwnProperty.call(confidences, entry.id) ? confidences[entry.id]
      : entry.recommended ? sharedConfidence : undefined;
    return chosen >= range.min && chosen <= range.max ? chosen : range.default;
  }

  function showConfidence() {
    webui.setTextIfChanged(byId('detect-confidence-value'), slider.value + '%');
    slider.setAttribute('aria-valuetext', slider.value + '%');
  }

  // The browser cuts the value to the range, so the range comes first.
  function showSlider() {
    var range = chosenEntry.limits.min_confidence;
    slider.min = range.min;
    slider.max = range.max;
    slider.step = range.step;
    slider.value = confidenceOf(chosenEntry);
    showConfidence();
  }

  function findsFaces(entry) {
    return entry.family === 'retinaface';
  }

  function modelNote(entry) {
    if (findsFaces(entry)) {
      return 'Finds faces. It can miss small, turned or covered faces, so check the picture.';
    }
    return entry.takes_words ? 'Finds what you name. It can also mark something that only looks similar.'
      : 'Finds 80 kinds of everyday things, for example people, cats and cars.' +
        store.pointerTo('detect', 'To find faces', findsFaces) +
        store.pointerTo('detect', 'To find other things', function (candidate) {
          return candidate.takes_words;
        });
  }

  function takesWords() {
    return Boolean(chosenEntry && chosenEntry.takes_words);
  }

  function detectionsOf(output) {
    return (output.info && output.info.detections) || [];
  }

  // "cat × 2, sofa × 1", the most frequent first, equal counts by their surest object.
  function countsText(detections) {
    var counts = new Map();
    detections.forEach(function (detection) {
      counts.set(detection.label, (counts.get(detection.label) || 0) + 1);
    });
    return Array.from(counts).sort(function (first, second) {
      return second[1] - first[1];
    }).map(function (entry) {
      return entry[0] + ' × ' + entry[1].toLocaleString('en-US');
    }).join(', ');
  }

  function nothingFoundText(output) {
    var words = (output.settings || {}).words;
    return words ? 'Nothing found for "' + words + '".' : 'No objects found.';
  }

  // What to try after an empty result; the lowest percentage is that of the model which made it.
  function nextTryText(output) {
    var settings = output.settings || {};
    var entry = store.find((output.checkpoint || {}).id);
    var range = entry && entry.limits && entry.limits.min_confidence;
    var canLower = Boolean(range) && settings.min_confidence > range.min;
    return settings.words ? (canLower ? ' Try a lower percentage, or other words.' : ' Try other words.')
      : canLower ? ' Try a lower percentage.' : '';
  }

  // The objects covered in a result of "Hide selected"; null for a marked result.
  function hiddenOf(output) {
    return (output.info && output.info.hidden) || null;
  }

  // Whether the model found more objects than the result, or the one it was hidden from, lists.
  function hasMore(output) {
    var flag = (output.info || {}).has_more_detections;
    return typeof flag === 'boolean' ? flag : detectionsOf(output).length === OLD_OBJECTS_MAX;
  }

  function hiddenOrMarked(hiddenText, markedText) {
    return function (output) {
      return hiddenOf(output) ? hiddenText : markedText;
    };
  }

  // ------------------------------------------------------------ choosing objects

  var list = byId('detect-list');
  var marks = byId('detect-marks');
  var hideButton = byId('detect-hide-apply');
  var eraseButton = byId('detect-erase-selected');
  var hideError = byId('detect-hide-error');
  var shownOutput = null;         // the result that the list belongs to

  // The ticked positions in "detections".
  function selectedPositions() {
    return Array.from(list.querySelectorAll('input:checked')).map(function (box) {
      return Number(box.value);
    });
  }

  // An outline on the picture for each ticked object.
  function showSelection() {
    var info = shownOutput.info;
    var positions = selectedPositions();
    marks.replaceChildren.apply(marks, positions.map(function (position) {
      var detection = info.detections[position];
      var mark = document.createElement('span');
      mark.className = 'detect-mark';
      mark.style.left = detection.x / info.width * 100 + '%';
      mark.style.top = detection.y / info.height * 100 + '%';
      mark.style.width = detection.width / info.width * 100 + '%';
      mark.style.height = detection.height / info.height * 100 + '%';
      return mark;
    }));
    webui.setAlertText(hideError, '');
    [hideButton, eraseButton].forEach(function (button) {
      webui.setDisabledReason(button, 'selection', positions.length ? null : 'Select an object first.');
    });
  }

  function selectAll(isSelected) {
    list.querySelectorAll('input').forEach(function (box) {
      box.checked = isSelected;
    });
    showSelection();
    webui.announce(isSelected ? 'All objects are selected.' : 'No object is selected.');
  }

  function objectLine(detection, position, canChoose) {
    var item = document.createElement('li');
    var text = detection.label + ' · ' + Math.round(detection.score * 100) + '%';
    if (!canChoose) {
      item.textContent = text;
      return item;
    }
    var label = document.createElement('label');
    label.className = 'detect-choice';
    var box = document.createElement('input');
    box.type = 'checkbox';
    box.className = 'form-check-input';
    box.value = position;
    box.autocomplete = 'off';
    label.append(box, text);
    item.appendChild(label);
    return item;
  }

  // Also after each change of the store, which brings the limits of the result's model.
  function showCounts() {
    if (!shownOutput) {
      return;
    }
    var hidden = hiddenOf(shownOutput);
    var detections = detectionsOf(shownOutput);
    var maker = store.find((shownOutput.checkpoint || {}).id);
    if (!hidden && !detections.length && maker) {
      store.fetchDetails(maker.id).catch(function () {});
    }
    webui.setTextIfChanged(byId('detect-counts'), hidden ? 'Hidden: ' + countsText(hidden) + '.'
      : detections.length ? countsText(detections) : nothingFoundText(shownOutput) + nextTryText(shownOutput));
  }

  // Called often for the same result, whose ticks and focus stay.
  function renderAnswer(output) {
    if (shownOutput && shownOutput.id === output.id) {
      return;
    }
    shownOutput = output;
    var hidden = hiddenOf(output);
    var detections = detectionsOf(output);
    var canChoose = detections.length > 0 && Boolean(output.input_url);
    showCounts();
    byId('detect-check-note').hidden = !hidden;
    if (hidden) {
      pictureScreen.compareView.showWholeResult();
    }
    var mostNote = byId('detect-most-note');
    mostNote.hidden = !hasMore(output);
    mostNote.textContent = mostNote.hidden ? '' : hidden ? NOT_COVERED_TEXT
      : 'Only the ' + detections.length.toLocaleString('en-US') +
        ' surest objects are shown; the model found more.';
    list.hidden = !detections.length;
    list.replaceChildren.apply(list, detections.map(function (detection, position) {
      return objectLine(detection, position, canChoose);
    }));
    byId('detect-choice-actions').hidden = !canChoose;
    byId('detect-hide').hidden = !canChoose;
    showSelection();
  }

  // Ends the wait of a pressed button, which lost the focus while it was disabled.
  function endSending(button, output) {
    webui.setDisabledReason(button, 'sending', null);
    if (shownOutput === output && document.activeElement === document.body) {
      button.focus();
    }
  }

  function hideSelected() {
    var hiddenFrom = shownOutput;
    var busyText = webui.fileTargets.detect.busyText();
    webui.setAlertText(hideError, busyText);
    if (busyText) {
      return;
    }
    webui.setDisabledReason(hideButton, 'sending', true);
    pictureScreen.taskScreen.sendBody({ id: hiddenFrom.id, objects: selectedPositions(),
      style: byId('detect-hide-pixels').checked ? 'pixels' : 'solid' }, true).finally(function () {
      endSending(hideButton, hiddenFrom);
    });
  }

  // {first, count} of a side of a box, grown by 5% (at least 2 pixels) at both ends and cut to size, as "Hide selected" does.
  function grownSpan(start, count, size) {
    var margin = Math.max(2, Math.ceil(count / 20));
    var first = Math.max(0, start - margin);
    return { first: first, count: Math.min(size, start + count + margin) - first };
  }

  function grownBox(detection, info) {
    var across = grownSpan(detection.x, detection.width, info.width);
    var down = grownSpan(detection.y, detection.height, info.height);
    return { x: across.first, y: down.first, width: across.count, height: down.count };
  }

  // Opens Erase with the unmarked input and the ticked objects marked; the user presses Erase there.
  function eraseSelected() {
    var output = shownOutput;
    var info = output.info;
    var boxes = selectedPositions().map(function (position) {
      return grownBox(info.detections[position], info);
    });
    var busyText = webui.eraseScreen.busyText();
    webui.setAlertText(hideError, busyText);
    if (busyText) {
      return;
    }

    // The user can go elsewhere while the picture is read.
    function isStillShown() {
      return shownOutput === output && !byId('screen-detect').hidden;
    }

    webui.setDisabledReason(eraseButton, 'sending', true);
    Promise.all([
      webui.fileChoice.fetchFile(output.input_url, webui.taskScreen.outputSource(output).name || OUTPUT_NAME),
      webui.maskDialog.fileOfBoxes(info.width, info.height, boxes)
    ]).then(function (files) {
      var laterBusyText = webui.eraseScreen.busyText();
      if (isStillShown() && laterBusyText) {
        webui.setAlertText(hideError, laterBusyText);
      } else if (isStillShown()) {
        webui.openScreen('erase', function () {
          webui.eraseScreen.takeMarked(files[0], files[1]);
        });
      }
    }, function (error) {
      window.console.error('Find Objects: the picture could not be handed to Erase', error);
      if (isStillShown()) {
        webui.setAlertText(hideError, 'The original image could not be read. Try again.');
      }
    }).finally(function () {
      endSending(eraseButton, output);
    });
  }

  slider.addEventListener('input', function () {
    if (chosenEntry) {
      confidences[chosenEntry.id] = Number(slider.value);
    }
    showConfidence();
  });
  showConfidence();

  list.addEventListener('change', showSelection);
  byId('detect-select-all').addEventListener('click', function () {
    selectAll(true);
  });
  byId('detect-select-none').addEventListener('click', function () {
    selectAll(false);
  });
  hideButton.addEventListener('click', hideSelected);
  eraseButton.addEventListener('click', eraseSelected);
  // A sentence about a busy screen is over once the user has been elsewhere.
  document.addEventListener('webui:route', function () {
    webui.setAlertText(hideError, '');
  });

  // ------------------------------------------------------------ the screen

  var pictureScreen = webui.createPictureScreen({
    prefix: 'detect',
    task: 'detect',
    kind: 'detect',
    endpoint: function (body) {
      return body.id ? '/api/detect/hide' : '/api/detect';
    },
    isCardShowingInput: false,
    // No "Find again": a result has the marks drawn in.
    hasAgainAction: false,
    canMakeSmaller: true,
    canCrop: true,
    showsModelName: true,
    // The words stay typed while a model without words is chosen, but are not sent.
    requestFields: function () {
      var fields = { min_confidence: Number(slider.value) };
      if (takesWords()) {
        fields.words = wordsInput.value.trim();
      }
      return fields;
    },
    formProblem: function () {
      return takesWords() && !/[^\s,]/.test(wordsInput.value) ? 'Type what to find.' : '';
    },
    // "confidence" is read only for the recommended model without a percentage of its own.
    readForm: function () {
      return { confidences: confidences, confidence: sharedConfidence, words: wordsInput.value };
    },
    writeForm: function (values) {
      confidences = Object.assign({}, values.confidences);
      sharedConfidence = values.confidence;
      wordsInput.value = typeof values.words === 'string' ? values.words : '';
      if (chosenEntry) {
        showSlider();
      }
    },
    detailWords: function (output) {
      return (output.settings || {}).words;
    },
    renderAnswer: renderAnswer,
    words: {
      taker: 'Find Objects',
      compare: hiddenOrMarked('hidden', 'marked'),
      file: hiddenOrMarked('hidden', 'objects'),
      submitLabel: 'Find objects',
      severalLabel: 'Find objects in',
      failureTitle: 'Find Objects did not make an image.',
      doneAnnouncement: function (job) {
        var hidden = hiddenOf(job.result.output);
        var detections = detectionsOf(job.result.output);
        if (hidden) {
          return (hidden.length === 1 ? '1 object was' : hidden.length.toLocaleString('en-US') + ' objects were') +
            ' hidden. Check the picture before you share it.' +
            (hasMore(job.result.output) ? ' ' + NOT_COVERED_TEXT : '');
        }
        return detections.length ? 'Objects found: ' + countsText(detections) + '.'
          : nothingFoundText(job.result.output);
      },
      deleteTitle: 'Delete this image?',
      resultNoun: 'The image',
      deletedAnnouncement: 'Image deleted.',
      keptNoun: 'images from Find Objects',
      alt: hiddenOrMarked('Objects hidden', 'Objects marked'),
      outputName: OUTPUT_NAME
    }
  });

  byId('screen-detect').addEventListener('webui:checkpoint', function (event) {
    var entry = event.detail.entry;
    if (entry) {
      chosenEntry = entry;
      webui.setTextIfChanged(byId('detect-note'), modelNote(entry));
      byId('detect-words-field').hidden = !takesWords();
      showSlider();
      pictureScreen.taskScreen.validate();
    }
  });
  store.subscribe(showCounts);

  // ------------------------------------------------------------ the Video mode: hide faces

  // Shown beside the result: what was found, and that the user must check it.
  function videoNote(output) {
    var info = output.info || {};
    return (info.frames_with_faces ? 'Faces were found in ' + info.frames_with_faces + ' of ' +
      (info.frames === 1 ? '1 frame. ' : info.frames + ' frames. ')
      : 'No faces were found, so nothing was covered. ') +
      'Check the whole video before you share it. Small, turned or covered faces can be missed.';
  }

  webui.createVideoMode({
    screenName: 'detect',
    prefix: 'detect-video',
    task: 'detect',
    kind: 'video_detect',
    endpoint: '/api/detect/video',
    hasBackgrounds: false,
    // The server reads the video twice, and both readings count its frames.
    namesFramePhase: true,
    extraFields: {
      read: function () {
        return { style: byId('detect-video-style-pixels').checked ? 'pixels' : 'solid' };
      },
      write: function (values) {
        byId(values.style === 'pixels' ? 'detect-video-style-pixels' : 'detect-video-style-solid').checked = true;
      }
    },
    resultNote: videoNote,
    panelId: 'detect-checkpoint-panel',
    words: {
      taker: 'Find Objects',
      frameWork: 'searched for faces',
      fileSuffix: 'faces-hidden',
      submitLabel: 'Hide faces',
      failureTitle: 'The faces were not hidden.',
      doneAnnouncement: function (job) {
        return 'The video is ready. ' + videoNote(job.result.output);
      },
      noun: 'video with hidden faces',
      nouns: 'videos with hidden faces',
      // The list has Save too, also while no result shows with its note.
      recentWarning: 'Check a whole video before you share it.',
      unusableTitle: 'Faces in a video cannot be hidden.'
    }
  });
})();
