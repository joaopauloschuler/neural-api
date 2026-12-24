/*
 * blur.js -- the Blur Background screen on the shared picture screen (picture-screen.js):
 * POST /api/blur blurs the chosen picture by its depth, with a strength and an optional
 * point in focus; "Change blur" on a result posts new values to POST /api/blur/adjust,
 * which needs no model. Results: GET /api/outputs/blur. See docs/CLIENT.md "Blur Background".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  var KEY_STEP = 0.05;
  var FINE_KEY_STEP = 0.01;
  var STRENGTH_DEFAULT = 50;

  // A place in the picture, 0 to 1 from the top left, with the digits that matter.
  function place(value) {
    return Math.min(1, Math.max(0, Math.round(value * 10000) / 10000));
  }

  // The strength slider and the point in focus, on the ids <prefix>-strength, -focus-pad, -focus-marker,
  // -focus-text and -focus-reset; fields() gives them as the request takes them.
  function createBlurControls(prefix) {
    var slider = byId(prefix + '-strength');
    var pad = byId(prefix + '-focus-pad');
    var marker = byId(prefix + '-focus-marker');
    var resetButton = byId(prefix + '-focus-reset');
    var focus = null;             // {x, y}; null: automatic, the nearest part

    function showStrength() {
      byId(prefix + '-strength-value').textContent = slider.value;
    }

    function setStrength(strength) {
      slider.value = strength;
      showStrength();
    }

    function setFocus(newFocus) {
      focus = newFocus;
      marker.hidden = !focus;
      resetButton.hidden = !focus;
      webui.setTextIfChanged(byId(prefix + '-focus-text'),
        focus ? 'The marked part stays sharp.' : 'The nearest part stays sharp.');
      if (focus) {
        marker.style.left = focus.x * 100 + '%';
        marker.style.top = focus.y * 100 + '%';
      }
    }

    function pick(x, y) {
      setFocus({ x: place(x), y: place(y) });
      webui.announce('Point in focus: ' + Math.round(focus.x * 100) + '% from the left, ' +
        Math.round(focus.y * 100) + '% from the top.');
    }

    slider.addEventListener('input', showStrength);

    // A click, not pointerdown: a finger that scrolls the page over the picture picks nothing.
    pad.addEventListener('click', function (event) {
      var box = pad.getBoundingClientRect();
      pick((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
    });

    // The first arrow key puts the point in the middle, the next ones move it.
    pad.addEventListener('keydown', function (event) {
      var arrow = ARROWS[event.key];
      if (!arrow || event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }
      event.preventDefault();
      var step = event.shiftKey ? FINE_KEY_STEP : KEY_STEP;
      if (focus) {
        pick(focus.x + arrow[0] * step, focus.y + arrow[1] * step);
      } else {
        pick(0.5, 0.5);
      }
    });

    resetButton.addEventListener('click', function () {
      // The pressed button hides.
      pad.focus({ preventScroll: true });
      setFocus(null);
      webui.announce('The nearest part stays sharp.');
    });

    return {
      pad: pad,
      setStrength: setStrength,
      setFocus: setFocus,
      fields: function () {
        var fields = { strength: Number(slider.value) };
        if (focus) {
          fields.focus = focus;
        }
        return fields;
      }
    };
  }

  // ------------------------------------------------------------ the chosen picture

  var formControls = createBlurControls('blur');
  var focusSource = null;         // the File, or the earlier result, whose point formControls holds

  // Crop, a turn, or another picture, clears the point; a picture made smaller keeps it.
  function onChoice(item) {
    var source = item && (item.file || item.result);
    // While the smaller, cropped or turned file is being made, the item holds no file yet.
    formControls.pad.hidden = !source || item.isReading || item.problem !== '';
    if (source !== focusSource && (source || !item)) {
      focusSource = source;
      formControls.setFocus(null);
    }
  }

  // ------------------------------------------------------------ "Change blur" on a result

  var compare = byId('blur-compare');
  var changePanel = byId('blur-change');
  var changeControls = createBlurControls('blur-change');
  var openButton = byId('blur-change-open');
  var applyButton = byId('blur-change-apply');
  var changeError = byId('blur-change-error');
  var changedId = null;           // the result whose blur is being changed; null while the panel is closed

  // While the panel is open the compare view shows the original, and its slider is hidden.
  function showChange(isOpen) {
    changePanel.hidden = !isOpen;
    changeControls.pad.hidden = !isOpen;
    openButton.hidden = isOpen;
    compare.setAttribute('data-picking', isOpen ? 'on' : 'off');
    webui.setAlertText(changeError, '');
  }

  function openChange() {
    var output = pictureScreen.taskScreen.currentOutput();
    if (!output) {
      return;
    }
    var settings = output.settings || {};
    changedId = output.id;
    changeControls.setStrength(settings.strength || STRENGTH_DEFAULT);
    changeControls.setFocus(settings.focus || null);
    showChange(true);
    changeControls.pad.focus();
  }

  function closeChange() {
    changedId = null;
    showChange(false);
  }

  function applyChange() {
    var busyText = webui.fileTargets.blur.busyText();
    webui.setAlertText(changeError, busyText);
    if (busyText) {
      return;
    }
    webui.setDisabledReason(applyButton, 'sending', true);
    pictureScreen.taskScreen.sendBody(Object.assign({ id: changedId }, changeControls.fields()), true).finally(function () {
      webui.setDisabledReason(applyButton, 'sending', null);
      // Refused: the button lost the focus while it was disabled.
      if (changedId && document.activeElement === document.body) {
        applyButton.focus();
      }
    });
  }

  // ------------------------------------------------------------ the screen

  var pictureScreen = webui.createPictureScreen({
    prefix: 'blur',
    task: 'blur',
    kind: 'blur',
    endpoint: function (body) {
      return body.id ? '/api/blur/adjust' : '/api/blur';
    },
    isCardShowingInput: false,
    // No "Blur again" on a card: "Change blur" starts from the original.
    hasAgainAction: false,
    canMakeSmaller: true,
    canCrop: true,
    onMadeSmaller: function (fromFile, toFile) {
      if (focusSource === fromFile) {
        focusSource = toFile;
      }
    },
    onChoice: onChoice,
    // The point belongs to the chosen picture; several pictures share only the strength.
    requestFields: function (hasPicture) {
      var fields = formControls.fields();
      return hasPicture ? fields : { strength: fields.strength };
    },
    readForm: function () {
      return { strength: formControls.fields().strength };
    },
    writeForm: function (values) {
      if (values.strength >= 1 && values.strength <= 100) {
        formControls.setStrength(values.strength);
      }
    },
    // Another result, also the one Apply made, closes the panel.
    renderAnswer: function (output) {
      if (changedId && output.id !== changedId) {
        closeChange();
      }
    },
    words: {
      taker: 'Blur Background',
      compare: 'blurred',
      file: 'blurred',
      submitLabel: 'Blur background',
      severalLabel: 'Blur background of',
      failureTitle: 'The background was not blurred.',
      doneAnnouncement: 'The blurred image is ready.',
      deleteTitle: 'Delete this blurred image?',
      resultNoun: 'The blurred image',
      deletedAnnouncement: 'Image deleted.',
      keptNoun: 'blurred images',
      alt: 'Blurred',
      outputName: 'Blurred image'
    }
  });

  openButton.addEventListener('click', openChange);
  applyButton.addEventListener('click', applyChange);
  byId('blur-change-cancel').addEventListener('click', function () {
    closeChange();
    openButton.focus();
  });
})();
