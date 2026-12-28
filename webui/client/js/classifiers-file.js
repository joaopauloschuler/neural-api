/*
 * classifiers-file.js -- a trained classifier as a file (webui.classifierFile): "Save to a file" of the
 * Trained models list and Training details (GET /api/classifiers/<id>/file), and the dialog "Add a
 * classifier from a file" (POST /api/uploads/classifier, then POST /api/classifiers).
 * See docs/CLIENT.md "Classifiers".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var store = webui.checkpoints;
  var FILE_SUFFIX = ' classifier.zip';
  // The server's csWebUIMaxUploadClassifierBytes. It can close the connection of a larger file unread.
  var FILE_MAX_BYTES = 64 * 1024 * 1024;
  var TOO_LARGE_TEXT = 'This file is larger than 64 MB. A classifier saved by this program is smaller. Choose another file.';
  var ONE_FILE_TEXT = 'Choose one file at a time.';
  var RETRY_MS = 1000;
  var RETRIES = 10;

  function quoted(name) {
    return webui.classifiers.quoted(name);
  }

  // send() again, a second later each time, while isPassing(error) says that the refusal ends by itself.
  function sendWithRetries(send, isPassing) {
    var retriesLeft = RETRIES;
    function attempt() {
      return send().catch(function (error) {
        if (retriesLeft === 0 || error.isAborted || !isPassing(error)) {
          throw error;
        }
        retriesLeft -= 1;
        return new Promise(function (resolve) {
          window.setTimeout(resolve, RETRY_MS);
        }).then(attempt);
      });
    }
    return attempt();
  }

  // The server packs or checks one classifier file at a time.
  function isOtherFileInWork(error) {
    return error.code === 'classifier_file_busy';
  }

  // ---------------------------------------------------------------- save to a file

  var savingId = null;      // the model whose file is on its way
  var saveButtons = [];     // {button, modelId()} of the buttons that can show

  function renderSaveButtons() {
    saveButtons = saveButtons.filter(function (item) {
      return item.button.isConnected;
    });
    saveButtons.forEach(function (item) {
      webui.setDisabledReason(item.button, 'saving', savingId === null ? null : savingId === item.modelId()
        ? 'Preparing the file. This takes a few seconds for a large model…' : 'Wait until the other file is ready.');
    });
  }

  // As the server names the attachment, without what file systems refuse.
  function fileName(name) {
    return name.replace(/[/\\:*?"<>|.]/g, '_') + FILE_SUFFIX;
  }

  function saveModel(id, button, showError) {
    var entry = store.find(id);
    if (savingId !== null || !entry) {
      return;
    }
    savingId = id;
    showError('');
    renderSaveButtons();
    webui.announce('Preparing the file of ' + quoted(entry.name) + '…');
    sendWithRetries(function () {
      return webui.api.getFile('/api/classifiers/' + encodeURIComponent(id) + '/file', { timeoutMs: 0 });
    }, isOtherFileInWork).then(function (blob) {
      webui.taskScreen.saveBlob(blob, fileName(entry.name));
      webui.announce('The file of ' + quoted(entry.name) + ' is ready.');
    }).catch(function (error) {
      showError('The file of ' + quoted(entry.name) + ' was not saved. ' + error.message);
    }).then(function () {
      savingId = null;
      renderSaveButtons();
      if (document.activeElement === document.body && button.isConnected) {
        button.focus({ preventScroll: true });
      }
    });
  }

  // button saves the model of modelId(); showError(text) shows a refusal and takes '' to clear it.
  function wireSaveButton(button, modelId, showError) {
    saveButtons.push({ button: button, modelId: modelId });
    button.addEventListener('click', function () {
      saveModel(modelId(), button, showError);
    });
  }

  // ---------------------------------------------------------------- add from a file

  var dialog = byId('add-classifier-dialog');
  var content = dialog.querySelector('.modal-content');
  var chooseButton = byId('add-classifier-choose');
  var fileInput = byId('add-classifier-file');
  var submitButton = byId('add-classifier-submit');
  var guard = webui.guardUpload(dialog);
  var chosenFile = null;
  var operation = null;     // {controller} of the request this dialog waits for
  var addedId = '';         // the added model while the dialog names it
  var nextHash = '';        // where the closed dialog leads

  function setError(text) {
    webui.setAlertText(byId('add-classifier-error'), text);
  }

  function setStatus(text) {
    webui.setTextIfChanged(byId('add-classifier-status'), text);
  }

  function renderDialog() {
    content.setAttribute('data-state', addedId ? 'done' : 'ask');
    byId('add-classifier-name').textContent = chosenFile
      ? chosenFile.name + ' · ' + webui.checkpointParts.diskBytesText(chosenFile.size) : '';
    byId('add-classifier-choose-label').textContent = chosenFile ? 'Choose another file' : 'Choose a file';
    chooseButton.disabled = Boolean(operation);
    webui.setDisabledReason(submitButton, 'file', chosenFile ? null : true);
    webui.setDisabledReason(submitButton, 'sending', operation ? true : null);
  }

  function reset() {
    chosenFile = null;
    operation = null;
    addedId = '';
    setError('');
    setStatus('');
    renderDialog();
  }

  function takeFiles(files) {
    if (operation || addedId || !files.length) {
      return;
    }
    var file = files[0];
    var problem = files.length > 1 ? ONE_FILE_TEXT : webui.uploadFileProblem(file, '.zip', 'ZIP file') ||
      (file.size > FILE_MAX_BYTES ? TOO_LARGE_TEXT : '');
    chosenFile = problem ? null : file;
    setError(problem);
    renderDialog();
    if (chosenFile) {
      webui.announce(file.name + ' is chosen.');
      submitButton.focus();
    } else {
      chooseButton.focus();
    }
  }

  function addedText(reply) {
    var name = reply.checkpoint.name;
    return quoted(name) + ' is now in Trained models.' + (reply.name_in_file === name ? '' : ' A model named ' +
      quoted(reply.name_in_file) + ' was already here, so the new one has another name. You can rename it in the list.');
  }

  function showAdded(reply) {
    addedId = reply.checkpoint.id;
    webui.setTextIfChanged(byId('add-classifier-done'), addedText(reply));
    setStatus('');
    renderDialog();
    byId('add-classifier-done').focus();
  }

  // Closing the dialog stops the sending. Once the server has the file it finishes, and the lists tell the end.
  async function addClassifier() {
    if (operation || !chosenFile) {
      return;
    }
    var ownOperation = { controller: new window.AbortController() };
    operation = ownOperation;
    setError('');
    renderDialog();
    setStatus('Sending the file…');
    guard.setSending(true);
    try {
      var sent = await sendWithRetries(function () {
        return webui.api.postFile('/api/uploads/classifier', chosenFile,
          { timeoutMs: 0, signal: ownOperation.controller.signal });
      }, webui.isUploadRetryable);
      if (operation !== ownOperation) {
        return;
      }
      guard.setSending(false);
      setStatus('Checking the file and adding the classifier…');
      var reply = await sendWithRetries(function () {
        return webui.api.post('/api/classifiers', { upload: sent.upload.id }, { timeoutMs: 0 });
      }, isOtherFileInWork);
      await store.applyListChange(reply);
      if (operation === ownOperation) {
        operation = null;
        showAdded(reply);
      } else {
        webui.announce(addedText(reply));
      }
    } catch (error) {
      if (operation === ownOperation) {
        operation = null;
        guard.setSending(false);
        setStatus('');
        renderDialog();
        setError(error.message);
        submitButton.focus();
      } else if (!error.isAborted) {
        webui.classifiers.showListAlert(byId('classifiers-models-error'), 'The classifier was not added. ' + error.message);
      }
    }
  }

  byId('classifiers-add-file').addEventListener('click', function () {
    nextHash = '';
    reset();
    webui.classifiers.showListAlert(byId('classifiers-models-error'), '');
    window.bootstrap.Modal.getOrCreateInstance(dialog).show();
  });
  chooseButton.addEventListener('click', function () {
    fileInput.click();
  });
  fileInput.addEventListener('change', function () {
    takeFiles(Array.from(fileInput.files));
    fileInput.value = '';
  });
  webui.fileChoice.wireFileDrop(dialog, byId('add-classifier-drop'), function () {
    return !operation && !addedId;
  }, function (event) {
    takeFiles(Array.from(event.dataTransfer.files));
  }, function () {});
  submitButton.addEventListener('click', addClassifier);
  byId('add-classifier-classify').addEventListener('click', function () {
    nextHash = webui.classifyView.hash(addedId);
    guard.hide();
  });
  dialog.addEventListener('shown.bs.modal', function () {
    chooseButton.focus();
  });
  dialog.addEventListener('hide.bs.modal', function (event) {
    if (!event.defaultPrevented && operation) {
      operation.controller.abort();
      operation = null;
    }
  });
  dialog.addEventListener('hidden.bs.modal', function () {
    if (nextHash) {
      window.location.hash = nextHash;
    } else {
      byId('classifiers-add-file').focus();
    }
  });
  document.addEventListener('webui:route', function () {
    guard.hide();
  });

  // ---------------------------------------------------------------- the Pascal example

  var example = byId('classifiers-details-example');
  byId('classifiers-details-copy').addEventListener('click', function (event) {
    webui.copyText(event.currentTarget, example.textContent);
  });
  if (window.hljs && window.hljs.getLanguage('delphi')) {
    window.hljs.highlightElement(example);
  }

  webui.classifierFile = { wireSaveButton: wireSaveButton, renderSaveButtons: renderSaveButtons };
})();
