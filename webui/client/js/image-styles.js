/*
 * image-styles.js -- the Style box under Advanced on the Image screen: the list of
 * GET /api/image-styles, the chosen style and its strength, the dialog "Add a style"
 * and "Delete style". image.js creates the one box with webui.createImageStyles.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var STYLES_PATH = '/api/image-styles';
  var FILE_EXTENSION = '.safetensors';
  var FILE_NOUN = 'SafeTensors file';

  // The dialog #add-style-dialog; onAdded(style, isShown): isShown is false when the
  // user closed the dialog while the upload was already finishing.
  function createAddDialog(onAdded) {
    var dialogElement = byId('add-style-dialog');
    var fileInput = byId('add-style-file');
    var nameInput = byId('add-style-name');
    var status = byId('add-style-status');
    var submitButton = byId('add-style-submit');
    var nameSuggestion = webui.nameSuggestion(nameInput);
    var guard = webui.guardUpload(dialogElement);
    var operation = null;       // the upload the open dialog shows
    var isAdded = false;        // the open dialog added a style

    function setError(text) {
      webui.setAlertText(byId('add-style-error'), text);
    }

    function setSending(isSending) {
      byId('add-style-fields').disabled = isSending;
      submitButton.disabled = isSending;
      status.textContent = isSending ? 'Starting upload…' : '';
    }

    function fileProblem() {
      return webui.uploadFileProblem(fileInput.files[0], FILE_EXTENSION, FILE_NOUN);
    }

    async function upload() {
      if (operation) {
        return;
      }
      var parts = webui.checkpointParts;
      var body = { name: parts.trimAddedName(nameInput.value) };
      var problem = fileProblem() || parts.addedNameProblem(body.name);
      setError(problem);
      if (problem) {
        return;
      }
      var ownOperation = {};
      operation = ownOperation;
      function isCurrent() {
        return operation === ownOperation;
      }
      setSending(true);
      try {
        var reply = await webui.uploadFolder(STYLES_PATH, ownOperation, body, [fileInput.files[0]], status,
          isCurrent, guard);
        if (reply) {
          isAdded = isAdded || isCurrent();
          onAdded(reply.style, isCurrent());
        }
        if (isCurrent()) {
          guard.hide();
        }
      } catch (error) {
        if (isCurrent()) {
          operation = null;
          setSending(false);
          setError(error.message);
          submitButton.focus();
        }
      }
    }

    fileInput.addEventListener('change', function () {
      var file = fileInput.files[0];
      var problem = file ? fileProblem() : '';
      byId('add-style-selection').textContent = file ? file.name + ' · ' + webui.checkpointParts.diskBytesText(file.size) : '';
      setError(problem);
      if (file && !problem) {
        nameSuggestion.suggest(file.name.slice(0, -FILE_EXTENSION.length));
      }
    });
    byId('add-style-form').addEventListener('submit', function (event) {
      event.preventDefault();
      upload();
    });
    dialogElement.addEventListener('shown.bs.modal', function () {
      fileInput.focus();
    });
    dialogElement.addEventListener('hide.bs.modal', function (event) {
      if (!event.defaultPrevented && operation) {
        webui.cancelUpload(operation);
        operation = null;
      }
    });
    dialogElement.addEventListener('hidden.bs.modal', function () {
      byId(isAdded ? 'image-style' : 'image-style-add').focus();
    });
    document.addEventListener('webui:route', function (event) {
      if (event.detail.isScreenChange) {
        guard.hide();
      }
    });

    return {
      open: function () {
        byId('add-style-form').reset();
        byId('add-style-selection').textContent = '';
        nameSuggestion.forget();
        isAdded = false;
        setError('');
        setSending(false);
        window.bootstrap.Modal.getOrCreateInstance(dialogElement).show();
      }
    };
  }

  // onChange(isByUser): the choice changed outside the form's own fields.
  // onGone(name, isReused): the chosen style was deleted, so None is chosen now.
  webui.createImageStyles = function (onChange, onGone) {
    var box = byId('image-style-box');
    var select = byId('image-style');
    var strengthSlider = byId('image-style-strength');
    var deleteButton = byId('image-style-delete');
    var strengthDefault = webui.defaultedSlider(strengthSlider, showStrength, true);
    var styles = null;            // the last list read; null before the first
    var chosen = null;            // {id, name}; null = None
    var isChosenReused = false;   // chosen came with Reuse settings
    var isOffered = false;        // the model takes a style
    var readSerial = 0;           // a reply of an older read is dropped

    function find(id) {
      return (styles || []).filter(function (style) {
        return style.id === id;
      })[0] || null;
    }

    function showStrength() {
      byId('image-style-strength-value').textContent = strengthSlider.value;
    }

    // A chosen style that is not in the list yet has its option too.
    function render() {
      var options = (styles || []).slice();
      if (chosen && !find(chosen.id)) {
        options.push(chosen);
      }
      select.replaceChildren(new Option('None', ''));
      options.forEach(function (style) {
        select.add(new Option(style.name, style.id));
      });
      renderChoice();
    }

    function renderChoice() {
      select.value = chosen ? chosen.id : '';
      select.title = chosen ? chosen.name : '';
      byId('image-style-strength-box').hidden = !chosen;
      deleteButton.disabled = !chosen;
    }

    function setChosen(style, isReused) {
      chosen = style ? { id: style.id, name: style.name } : null;
      isChosenReused = Boolean(chosen) && isReused;
    }

    function showProblem(text, canRetry) {
      webui.setTextIfChanged(byId('image-style-problem-text'), text);
      byId('image-style-problem').hidden = text === '';
      byId('image-style-retry').hidden = !canRetry;
    }

    function refresh() {
      readSerial += 1;
      var serial = readSerial;
      return webui.api.get(STYLES_PATH).then(function (reply) {
        if (serial !== readSerial) {
          return;
        }
        styles = reply.styles;
        showProblem('', false);
        var gone = chosen && !find(chosen.id) ? chosen : null;
        var wasReused = isChosenReused;
        if (gone) {
          setChosen(null, false);
        }
        render();
        if (gone) {
          onChange(false);
          onGone(gone.name, wasReused);
        }
      }, function (error) {
        if (serial === readSerial) {
          showProblem('The styles could not be read. ' + error.message, true);
        }
      });
    }

    function refreshIfOffered() {
      if (isOffered) {
        refresh();
      }
    }

    // From the form's memory or an image; a style the list lacks is looked up again
    // before it counts as deleted.
    function choose(style, isReused) {
      setChosen(style, isReused);
      render();
      if (chosen && !find(chosen.id)) {
        refreshIfOffered();
      }
    }

    var addDialog = createAddDialog(function (style, isShown) {
      styles = (styles || []).concat(style);
      if (isShown) {
        setChosen(style, false);
      }
      render();
      onChange(isShown);
      webui.announce('The style ' + style.name + ' was added.');
      refresh();
    });

    function removeFromList(style) {
      styles = (styles || []).filter(function (other) {
        return other.id !== style.id;
      });
      if (chosen && chosen.id === style.id) {
        setChosen(null, false);
      }
      render();
      onChange(true);
      refresh();
    }

    async function deleteChosen() {
      var style = chosen;
      showProblem('', false);
      if (!await webui.confirm({ title: 'Delete this style?', text: 'Delete the style ' + style.name +
          '? Images made with it are kept.' })) {
        return;
      }
      deleteButton.disabled = true;
      try {
        await webui.api.del(STYLES_PATH + '/' + encodeURIComponent(style.id));
      } catch (error) {
        if (error.code !== 'style_unknown') {
          renderChoice();
          showProblem('The style was not deleted. ' + error.message, false);
          deleteButton.focus();
          return;
        }
      }
      removeFromList(style);
      select.focus();
      webui.announce('The style ' + style.name + ' was deleted.');
    }

    select.addEventListener('change', function () {
      setChosen(find(select.value) || (chosen && chosen.id === select.value ? chosen : null), false);
      renderChoice();
    });
    byId('image-style-add').addEventListener('click', addDialog.open);
    deleteButton.addEventListener('click', deleteChosen);
    byId('image-style-retry').addEventListener('click', function () {
      // The button goes away with the problem; the same reason again is a new alert.
      select.focus();
      showProblem('', false);
      refresh();
    });
    // Another tab may have added or deleted a style.
    document.addEventListener('visibilitychange', function () {
      if (!document.hidden) {
        refreshIfOffered();
      }
    });
    webui.connection.subscribe(function (isLost) {
      if (!isLost) {
        refreshIfOffered();
      }
    });

    return {
      // styleLimits: "limits.styles" of the shown model, undefined for one without styles.
      setLimits: function (styleLimits) {
        var wasOffered = isOffered;
        isOffered = Boolean(styleLimits);
        box.hidden = !isOffered;
        if (!isOffered) {
          return;
        }
        strengthSlider.min = styleLimits.strength_min;
        strengthSlider.max = styleLimits.strength_max;
        strengthDefault.setDefault(styleLimits.strength_default);
        showStrength();
        if (!wasOffered) {
          refresh();
        }
      },
      chosen: function () {
        return chosen;
      },
      strength: function () {
        return Number(strengthSlider.value);
      },
      choose: choose,
      setStrength: function (strength) {
        strengthDefault.setChosen(strength);
        showStrength();
      },
      // "style" of POST /api/image; null when none is sent.
      requestValue: function () {
        return isOffered && chosen ? { id: chosen.id, strength: Number(strengthSlider.value) } : null;
      },
      // The server does not know this style; true when it was still chosen, so None is chosen now.
      dropUnknown: function (id) {
        var isChosen = Boolean(chosen) && chosen.id === id;
        if (isChosen) {
          choose(null, false);
          onChange(false);
        }
        refresh();
        return isChosen;
      }
    };
  };
})();
