/*
 * describe.js -- the Describe Pictures screen on the shared picture screen (picture-screen.js):
 * POST /api/describe writes one English sentence about the chosen picture. The user can correct it in
 * the box of the result (POST /api/describe/<id>/description), copy it, send it to Image, or save the
 * sentences of all results as one CSV file. Results: GET /api/outputs/describe.
 * See docs/CLIENT.md "Describe Pictures".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var READ_LIMIT = 200; // GET /api/outputs/<kind> limit, and the most results the server holds
  var outputSource = webui.taskScreen.outputSource;
  var box = byId('describe-text');
  var restoreButton = byId('describe-restore');
  var saveStatus = byId('describe-save-status');
  var saveError = byId('describe-save-error');
  var csvButton = byId('describe-save-csv');
  var recentError = byId('describe-recent-error');
  var shownId = null;                 // the result whose text the box holds
  var writtenText = '';               // what this page last put in the box; another text there was typed
  var unsaved = {};                   // result id -> {text, error}: on its way to the server, or refused with error
  var lastSave = Promise.resolve();   // ends when every save asked for so far has its answer

  function modelText(output) {
    return (output.info || {}).description || '';
  }

  function descriptionOf(output) {
    return output.description_by_user || modelText(output);
  }

  function pictureName(output) {
    return outputSource(output).name || webui.taskScreen.shownName(output, 'Image');
  }

  function findOutput(id) {
    return id === null ? null : pictureScreen.taskScreen.findOutput(id);
  }

  // The text of the box as the server takes it: one line.
  function typedText() {
    return box.value.replace(/\s*[\r\n]+\s*/g, ' ').trim();
  }

  // ------------------------------------------------------------ the box

  function writeBox(text) {
    writtenText = text;
    // The same text again would move the caret.
    if (box.value !== text) {
      box.value = text;
    }
  }

  // The box follows the result, also after a change in another tab, but never replaces what the user types.
  function showDescription(output) {
    var waiting = unsaved[output.id];
    if (box.value === writtenText) {
      writeBox(waiting ? waiting.text : descriptionOf(output));
    }
    restoreButton.hidden = !output.description_by_user && !(waiting && waiting.error);
  }

  // Drawn for each result shown, and again when its name or its place changes.
  function renderAnswer(output) {
    if (output.id !== shownId) {
      saveTyped();
      shownId = output.id;
      writtenText = box.value;
      webui.setTextIfChanged(saveStatus, '');
      webui.setAlertText(saveError, unsaved[output.id] ? unsaved[output.id].error : '');
    }
    showDescription(output);
  }

  // ------------------------------------------------------------ saving

  // Sends the text of the box when the user changed it, or when its last save failed. An emptied box
  // brings the model's text back.
  function saveTyped() {
    var output = findOutput(shownId);
    var waiting = output && unsaved[output.id];
    if (!output || (box.value === writtenText && !(waiting && waiting.error))) {
      return;
    }
    var text = typedText();
    if (text === descriptionOf(output) && !waiting) {
      writeBox(text);
    } else {
      saveDescription(output, text);
    }
  }

  // text '' restores the model's text. One request at a time, so that the last text is the one that stays.
  function saveDescription(output, text) {
    var sent = { text: text || modelText(output), error: '' };
    unsaved[output.id] = sent;
    writeBox(sent.text);
    webui.setTextIfChanged(saveStatus, '');
    webui.setAlertText(saveError, '');
    webui.setAlertText(recentError, '');
    lastSave = lastSave.then(function () {
      return webui.api.post('/api/describe/' + encodeURIComponent(output.id) + '/description',
        { description: text || null });
    }).then(function (reply) {
      onSaved(sent, reply);
    }, function (error) {
      onNotSaved(sent, output, error);
    });
  }

  // A later text of the same result has its own answer.
  function onSaved(sent, reply) {
    var output = reply.output;
    if (unsaved[output.id] === sent) {
      delete unsaved[output.id];
      // Not while the box already holds a newer text.
      if (output.id === shownId && box.value === writtenText) {
        webui.setTextIfChanged(saveStatus, 'Saved.');
      }
    }
    var isShown = output.id === shownId;
    var keptText = pictureScreen.taskScreen.takeEditReply(reply,
      isShown ? 'The description' : 'The description of "' + pictureName(output) + '"');
    if (keptText) {
      webui.announce('The description was saved.' + keptText);
    }
  }

  // The typed text stays in the box; when another result shows meanwhile, the reason stands above the list.
  function onNotSaved(sent, output, error) {
    if (unsaved[output.id] !== sent) {
      return;
    }
    var isGone = error.status === 404;
    sent.error = isGone ? 'This result is no longer on the server.' : error.message;
    if (output.id === shownId && !isGone) {
      webui.setAlertText(saveError, sent.error, error.code);
      showDescription(output);
    } else {
      webui.setAlertText(recentError, 'The description of "' + pictureName(output) + '" was not saved. ' +
        sent.error, error.code);
    }
    if (isGone) {
      delete unsaved[output.id];
      pictureScreen.taskScreen.refreshRecent();
    }
  }

  function hasUnsavedText() {
    return Boolean(findOutput(shownId)) && box.value !== writtenText || Object.keys(unsaved).some(findOutput);
  }

  // ------------------------------------------------------------ files

  // "photo.jpg" -> "photo.txt"; without a name "description-<id>.txt".
  function saveText(output) {
    var name = outputSource(output).name;
    webui.taskScreen.saveBlob(new window.Blob([descriptionOf(output)], { type: 'text/plain;charset=utf-8' }),
      webui.taskScreen.savedBase(output, name ? webui.taskScreen.baseName(name) : 'description-' + output.id) + '.txt');
  }

  // Every result on the server, newest first, with the texts typed so far, also one the server refused.
  function saveCsv() {
    saveTyped();
    webui.setAlertText(recentError, '');
    webui.setDisabledReason(csvButton, 'reading', true);
    lastSave.then(function () {
      return webui.api.get('/api/outputs/describe?limit=' + READ_LIMIT);
    }).then(function (reply) {
      webui.csvFile.save(['File,Description'].concat(reply.outputs.map(function (output) {
        var text = unsaved[output.id] ? unsaved[output.id].text : descriptionOf(output);
        return webui.csvFile.quotedText(pictureName(output)) + ',' + webui.csvFile.quotedText(text);
      })), 'image-descriptions.csv');
    }).catch(function (error) {
      window.console.warn('Describe Pictures: the CSV file was not made', error);
      webui.setAlertText(recentError, 'The descriptions could not be read. Try again.');
    }).finally(function () {
      webui.setDisabledReason(csvButton, 'reading', null);
      // The button lost the focus while it was disabled.
      if (document.activeElement === document.body) {
        csvButton.focus({ preventScroll: true });
      }
    });
  }

  // ------------------------------------------------------------ the screen

  var pictureScreen = webui.createPictureScreen({
    prefix: 'describe',
    task: 'describe',
    kind: 'describe',
    endpoint: '/api/describe',
    takesSeveral: true,
    isFileTarget: true,
    isCardShowingInput: false,
    hasAgainAction: false,
    canMakeSmaller: true,
    canCrop: true,
    focusAfterDoneId: 'describe-copy',
    renderAnswer: renderAnswer,
    cardText: descriptionOf,
    saveFile: saveText,
    words: {
      taker: 'Describe Pictures',
      submitLabel: 'Describe',
      failureTitle: 'The image was not described.',
      doneAnnouncement: function (job) {
        return 'Description: ' + descriptionOf(job.result.output);
      },
      deleteTitle: 'Delete this description?',
      resultNoun: 'The stored copy',
      deletedFilesText: ' and its description are deleted from the server.',
      deletedAnnouncement: 'Description deleted.',
      deleteLabel: 'Delete this description',
      deleteFailureTitle: 'The description was not deleted.',
      keptNoun: 'descriptions',
      alt: 'Described image',
      openLabel: 'Show this image and its description',
      outputName: 'Described image'
    }
  });

  box.addEventListener('change', saveTyped);
  box.addEventListener('input', function () {
    webui.setTextIfChanged(saveStatus, '');
  });
  // The text is one line, so Enter saves it.
  box.addEventListener('keydown', function (event) {
    if (event.key === 'Enter' && !event.isComposing) {
      event.preventDefault();
      saveTyped();
    }
  });
  restoreButton.addEventListener('click', function () {
    saveDescription(findOutput(shownId), '');
    // The button goes away.
    box.focus();
  });
  byId('describe-copy').addEventListener('click', function (event) {
    webui.copyText(event.currentTarget, typedText());
  });
  byId('describe-use').addEventListener('click', function () {
    webui.imageScreen.takeText(typedText());
  });
  csvButton.addEventListener('click', saveCsv);

  document.addEventListener('webui:outputs', function (event) {
    var output = event.detail.kind === 'describe' && findOutput(shownId);
    if (output) {
      showDescription(output);
    }
  });
  // Back and Forward leave the box without a change event.
  document.addEventListener('webui:route', saveTyped);
  webui.askBeforeUnload(hasUnsavedText);
})();
