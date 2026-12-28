/*
 * moving-photo.js -- the Moving 3D Photo screen on the shared picture screen (picture-screen.js): POST /api/moving-photo makes
 * a looping GIF of the chosen picture; "Change movement" on a result posts new values to POST /api/moving-photo/adjust, which
 * needs no model. Results: GET /api/outputs/moving_photo. See docs/CLIENT.md "Moving 3D Photo".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var DEFAULTS = { movement: 'side', strength: 50, still: 'middle', side_max: 480 };

  // The controls <prefix>-movement-side, -movement-circle, -strength, -still and -size.
  // fields() gives all four values as the requests take them; fill(values) sets them, with the default of a missing or wrong one.
  function createMovementControls(prefix) {
    var sideRadio = byId(prefix + '-movement-side');
    var circleRadio = byId(prefix + '-movement-circle');
    var slider = byId(prefix + '-strength');
    var stillSelect = byId(prefix + '-still');
    var sizeSelect = byId(prefix + '-size');

    function showStrength() {
      byId(prefix + '-strength-value').textContent = slider.value;
    }

    function selectValue(select, value, defaultValue) {
      select.value = String(value);
      if (select.selectedIndex < 0) {
        select.value = String(defaultValue);
      }
    }

    slider.addEventListener('input', showStrength);

    return {
      firstControl: function () {
        return circleRadio.checked ? circleRadio : sideRadio;
      },
      fields: function () {
        return { movement: circleRadio.checked ? 'circle' : 'side', strength: Number(slider.value), still: stillSelect.value,
          side_max: Number(sizeSelect.value) };
      },
      fill: function (values) {
        circleRadio.checked = values.movement === 'circle';
        sideRadio.checked = !circleRadio.checked;
        slider.value = values.strength >= 1 && values.strength <= 100 ? values.strength : DEFAULTS.strength;
        showStrength();
        selectValue(stillSelect, values.still, DEFAULTS.still);
        selectValue(sizeSelect, values.side_max, DEFAULTS.side_max);
      }
    };
  }

  var formControls = createMovementControls('moving-photo');
  var gifView = webui.createGifView('moving-photo', true);

  webui.createPictureScreen({
    prefix: 'moving-photo',
    task: 'blur',
    kind: 'moving_photo',
    endpoint: function (body) {
      return body.id ? '/api/moving-photo/adjust' : '/api/moving-photo';
    },
    isFileTarget: true,
    isCardShowingInput: false,
    hasAgainAction: false,
    canMakeSmaller: true,
    canCrop: true,
    fileExtension: '.gif',
    requestFields: formControls.fields,
    readForm: formControls.fields,
    writeForm: formControls.fill,
    showResult: gifView.show,
    changePanel: createMovementControls('moving-photo-change'),
    words: {
      taker: 'Moving 3D Photo',
      file: 'moving',
      submitLabel: 'Make moving photo',
      failureTitle: 'The moving photo was not made.',
      doneAnnouncement: 'The moving photo is ready.',
      deleteTitle: 'Delete this moving photo?',
      resultNoun: 'The moving photo',
      deletedAnnouncement: 'Moving photo deleted.',
      deleteFailureTitle: 'The moving photo was not deleted.',
      keptNoun: 'moving photos',
      alt: 'Moving photo',
      openLabel: 'Show this moving photo large',
      saveLabel: 'Save GIF',
      deleteLabel: 'Delete moving photo',
      outputName: 'Moving photo'
    }
  });
})();
