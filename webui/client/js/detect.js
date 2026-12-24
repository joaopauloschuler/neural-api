/*
 * detect.js -- the Find Objects screen on the shared picture screen (picture-screen.js):
 * POST /api/detect marks the things it knows in the chosen picture; "detections" of the
 * result's info fills the counts and the list below it. "Hide selected" covers the ticked
 * objects in the unmarked input (POST /api/detect/hide, no model needed): a new result whose
 * info has "hidden" and no "detections". Results: GET /api/outputs/detect.
 * See docs/CLIENT.md "Find Objects".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var OBJECTS_MAX = 100;          // the most objects the server returns
  var slider = byId('detect-confidence');

  function showConfidence() {
    byId('detect-confidence-value').textContent = slider.value + '%';
    slider.setAttribute('aria-valuetext', slider.value + '%');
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
      return entry[0] + ' × ' + entry[1];
    }).join(', ');
  }

  // The objects covered in a result of "Hide selected"; null for a marked result.
  function hiddenOf(output) {
    return (output.info && output.info.hidden) || null;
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
    webui.setDisabledReason(hideButton, 'selection', positions.length ? null : 'Select an object first.');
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

  // Called often for the same result, whose ticks and focus stay.
  function renderAnswer(output) {
    if (shownOutput && shownOutput.id === output.id) {
      return;
    }
    shownOutput = output;
    var hidden = hiddenOf(output);
    var detections = detectionsOf(output);
    var canChoose = detections.length > 0 && Boolean(output.input_url);
    var canLower = (output.settings || {}).min_confidence > Number(slider.min);
    webui.setTextIfChanged(byId('detect-counts'), hidden ? 'Hidden: ' + countsText(hidden) + '.'
      : detections.length ? countsText(detections)
      : 'No objects found.' + (canLower ? ' Try a lower percentage.' : ''));
    byId('detect-check-note').hidden = !hidden;
    if (hidden) {
      pictureScreen.compareView.showWholeResult();
    }
    byId('detect-most-note').hidden = detections.length < OBJECTS_MAX;
    list.hidden = !detections.length;
    list.replaceChildren.apply(list, detections.map(function (detection, position) {
      return objectLine(detection, position, canChoose);
    }));
    byId('detect-choice-actions').hidden = !canChoose;
    byId('detect-hide').hidden = !canChoose;
    showSelection();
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
      webui.setDisabledReason(hideButton, 'sending', null);
      // Refused: the button lost the focus while it was disabled.
      if (shownOutput === hiddenFrom && document.activeElement === document.body) {
        hideButton.focus();
      }
    });
  }

  slider.addEventListener('input', showConfidence);
  showConfidence();

  list.addEventListener('change', showSelection);
  byId('detect-select-all').addEventListener('click', function () {
    selectAll(true);
  });
  byId('detect-select-none').addEventListener('click', function () {
    selectAll(false);
  });
  hideButton.addEventListener('click', hideSelected);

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
    requestFields: function () {
      return { min_confidence: Number(slider.value) };
    },
    readForm: function () {
      return { confidence: Number(slider.value) };
    },
    writeForm: function (values) {
      if (values.confidence >= Number(slider.min) && values.confidence <= Number(slider.max)) {
        slider.value = values.confidence;
        showConfidence();
      }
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
          return (hidden.length === 1 ? '1 object was' : hidden.length + ' objects were') +
            ' hidden. Check the picture before you share it.';
        }
        return detections.length ? 'Objects found: ' + countsText(detections) + '.' : 'No objects found.';
      },
      deleteTitle: 'Delete this image?',
      resultNoun: 'The image',
      deletedAnnouncement: 'Image deleted.',
      keptNoun: 'images from Find Objects',
      alt: hiddenOrMarked('Objects hidden', 'Objects marked'),
      outputName: 'Image from Find Objects'
    }
  });
})();
