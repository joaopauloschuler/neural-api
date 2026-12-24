/*
 * detect.js -- the Find Objects screen on the shared picture screen (picture-screen.js):
 * POST /api/detect marks the things it knows in the chosen picture; "detections" of the
 * result's info fills the counts and the list below it. Results: GET /api/outputs/detect.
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

  function renderAnswer(output) {
    var detections = detectionsOf(output);
    var canLower = (output.settings || {}).min_confidence > Number(slider.min);
    webui.setTextIfChanged(byId('detect-counts'), detections.length ? countsText(detections)
      : 'No objects found.' + (canLower ? ' Try a lower percentage.' : ''));
    byId('detect-most-note').hidden = detections.length < OBJECTS_MAX;
    var list = byId('detect-list');
    list.hidden = !detections.length;
    list.replaceChildren.apply(list, detections.map(function (detection) {
      var item = document.createElement('li');
      item.textContent = detection.label + ' · ' + Math.round(detection.score * 100) + '%';
      return item;
    }));
  }

  slider.addEventListener('input', showConfidence);
  showConfidence();

  webui.createPictureScreen({
    prefix: 'detect',
    task: 'detect',
    kind: 'detect',
    endpoint: '/api/detect',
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
      compare: 'marked',
      file: 'objects',
      submitLabel: 'Find objects',
      severalLabel: 'Find objects in',
      failureTitle: 'The image was not searched for objects.',
      doneAnnouncement: function (job) {
        var detections = detectionsOf(job.result.output);
        return detections.length ? 'Objects found: ' + countsText(detections) + '.' : 'No objects found.';
      },
      deleteTitle: 'Delete this image with marked objects?',
      resultNoun: 'The image with marked objects',
      deletedAnnouncement: 'Image deleted.',
      keptNoun: 'images with marked objects',
      alt: 'Objects marked',
      outputName: 'Image with marked objects'
    }
  });
})();
