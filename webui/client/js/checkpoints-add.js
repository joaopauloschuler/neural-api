// Add a model from a server folder, this computer or Hugging Face.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var store = webui.checkpoints;
  var parts = webui.checkpointParts;

  var ADD_HASH = '#checkpoints/add';
  // owner/name, or an address on huggingface.co or hf.co: the search text the field takes.
  var MODEL_NAME_TEXT = /^([A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*|(https?:\/\/)?(www\.)?(huggingface\.co|hf\.co)\/\S+)$/i;
  // Errors of POST /api/added-models shown under the field they concern; the others go under the result.
  var ERROR_FIELD_OF_CODE = { name_invalid: 'add-model-name-error', licence_not_accepted: 'add-model-accept-error' };
  var ACCEPT_LABEL = "I have read this model's licence on Hugging Face and I accept it.";
  var ACCEPT_LABEL_WITHOUT_LICENCE = 'No licence is stated on Hugging Face. I have looked at the model page and I accept' +
    ' the risk of using this model.';

  var folderOperation = null;
  var suggestedName = '';     // the model name taken from the chosen folder or file
  var guard = null;           // asks before an upload is thrown away
  var opener = null;          // the element that had the focus when the dialog opened
  var isOpenedByRoute = false; // the route came by a hash change, so closing goes Back
  var nextHash = null;        // where the page goes when the dialog has closed (the new model's pane)
  var requestSerial = 0;      // a reply of an older check is dropped
  var addSerial = 0;          // the dialog shows the reply of the last add only
  var isClosing = false;      // from the start of the fade-out until the next opening
  var requestController = null;
  var checkedText = '';       // the text the result belongs to, sent again as it was typed
  var found = null;           // the checkpoint of the last inspect reply
  var returnHash = '#checkpoints'; // the Models hash before the dialog's: its task chooses the pane's

  function content() {
    return byId('add-model-content');
  }

  // While a request runs, the status line ("Checking …", "Adding …") is the
  // buttons' reason, so they wait without a sentence of their own.
  function setStep(state) {
    content().setAttribute('data-state', state);
    var isBusy = state === 'checking' || state === 'adding';
    byId('add-model-fields').disabled = isBusy;
    byId('add-model-name').readOnly = state === 'adding';
    byId('add-model-accept').disabled = state === 'adding';
    ['add-model-check', 'add-model-back', 'add-model-add', 'add-model-add-download'].forEach(function (buttonId) {
      webui.setDisabledReason(byId(buttonId), 'busy', isBusy);
    });
    updateAcceptReason();
  }

  function setStatus(text) {
    webui.setTextIfChanged(byId('add-model-status'), text);
  }

  // The sentence under the field it concerns (its box gets a red border).
  function showError(elementId, text) {
    webui.setAlertText(byId(elementId), text);
    var field = { 'add-model-input-error': 'add-model-input', 'add-model-name-error': 'add-model-name' }[elementId];
    if (field) {
      byId(field).classList.toggle('is-invalid', Boolean(text));
      byId(field).setAttribute('aria-invalid', String(Boolean(text)));
    }
  }

  function clearErrors() {
    ['add-model-input-error', 'add-model-name-error', 'add-model-accept-error', 'add-model-error'].forEach(function (elementId) {
      showError(elementId, '');
    });
  }

  function abortRequest() {
    requestSerial += 1;
    if (requestController) {
      requestController.abort();
      requestController = null;
    }
  }

  // Runs send(signal) as the dialog's one check; a reply after Cancel, Back or a
  // newer check never settles, so its handlers do not run.
  function runRequest(send) {
    abortRequest();
    var serial = requestSerial;
    requestController = window.AbortController ? new window.AbortController() : null;
    return new Promise(function (resolve, reject) {
      send(requestController ? requestController.signal : undefined).then(function (reply) {
        if (serial === requestSerial) {
          requestController = null;
          resolve(reply);
        }
      }, function (error) {
        if (serial === requestSerial && !error.isAborted) {
          requestController = null;
          reject(error);
        }
      });
    });
  }

  // ---------------------------------------------------------------- step 1

  function source() {
    return byId('add-model-source').value;
  }

  function folderFiles() {
    return Array.from(byId('add-model-upload').files).filter(function (file) {
      return file.size && file.name.length <= 240 && file.webkitRelativePath.split('/').length === 2 &&
        /^[a-zA-Z0-9_-][a-zA-Z0-9._-]*\.(json|bin|safetensors|jinja)$/.test(file.name);
    });
  }

  // Fills the model name unless the user has typed one.
  function suggestName(name) {
    var field = byId('add-model-folder-name');
    if (!field.value || field.value === suggestedName) {
      suggestedName = Array.from(name).slice(0, 80).join('');
      field.value = suggestedName;
    }
  }

  // '' for a file with content whose name ends in .gguf, else the sentence that refuses it.
  function ggufFileProblem(file) {
    if (!file) {
      return 'Choose a GGUF file on this computer.';
    }
    if (!/\.gguf$/i.test(file.name)) {
      return '"' + file.name + '" is not a GGUF file. Choose a file whose name ends in .gguf.';
    }
    return file.size ? '' : '"' + file.name + '" is empty. Choose another GGUF file.';
  }

  // The chosen file under a name the server accepts: ASCII letters, digits, ".", "_"
  // and "-", and not a name Windows reserves, such as "con".
  function ggufUpload(file) {
    var baseName = file.name.slice(0, -5).replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^\.+/, '').slice(0, 200);
    var isReserved = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)/i.test(baseName);
    return new File([file], (isReserved ? 'model-' : '') + (baseName || 'model') + '.gguf');
  }

  function showSource() {
    var selected = source();
    clearErrors();
    showError('add-model-folder-error', '');
    byId('add-model-hub').hidden = selected !== 'hub';
    byId('add-model-folder').hidden = !selected || selected === 'hub';
    byId('add-model-server').hidden = selected !== 'server';
    byId('add-model-client').hidden = selected !== 'client';
    byId('add-model-gguf-box').hidden = selected !== 'gguf';
    var button = byId('add-model-check');
    button.hidden = !selected;
    button.textContent = selected === 'hub' ? 'Check' : selected === 'server' ? 'Add model' : 'Upload model';
  }

  function cancelFolder() {
    if (folderOperation) {
      folderOperation.cancelled = true;
      if (folderOperation.controller) {
        folderOperation.controller.abort();
      }
      folderOperation = null;
    }
  }

  async function addFolder() {
    var body = { name: parts.trimAddedName(byId('add-model-folder-name').value) };
    var ggufFile = byId('add-model-gguf').files[0];
    var files = source() === 'client' ? folderFiles() : null;
    var problem = parts.addedNameProblem(body.name);
    if (source() === 'gguf') {
      problem = ggufFileProblem(ggufFile) || problem;
      files = problem ? null : [ggufUpload(ggufFile)];
    } else if (!files) {
      body.path = byId('add-model-path').value.trim();
      if (!body.path) {
        problem = 'Enter a folder path on the server.';
      }
    } else if (!files.length) {
      problem = 'Choose a folder with model files on this computer.';
    }
    showError('add-model-folder-error', problem || '');
    if (problem) {
      return;
    }
    var operation = {};
    folderOperation = operation;
    function current() {
      return folderOperation === operation;
    }
    setStep('checking');
    setStatus(files ? 'Starting upload…' : 'Checking the server folder…');
    try {
      var reply = files ? await webui.uploadFolder('/api/model-imports', operation, body, files,
        byId('add-model-status'), current, guard) : await webui.api.post('/api/model-imports', body, { timeoutMs: 0 });
      if (reply) {
        webui.announce(reply.checkpoint.name + ' was added.');
        await store.refreshList();
        if (current()) {
          close(paneHashOf(reply.checkpoint.id));
        }
      }
    } catch (error) {
      if (current()) {
        showError('add-model-folder-error', reply ? 'Model added. Refresh the list to see it.' : error.message);
      }
    } finally {
      if (current()) {
        folderOperation = null;
        setStep('ask');
        setStatus('');
        byId('add-model-check').focus();
      }
    }
  }

  function check() {
    var text = byId('add-model-input').value.trim();
    if (content().getAttribute('data-state') !== 'ask') {
      return;
    }
    if (!source()) {
      return;
    }
    if (source() !== 'hub') {
      addFolder();
      return;
    }
    clearErrors();
    setStep('checking');
    setStatus('Checking ' + (text || 'the name') + ' on Hugging Face…');
    runRequest(function (signal) {
      return webui.api.post('/api/hub/inspect', { model: text }, { timeoutMs: 0, signal: signal });
    }).then(function (reply) {
      setStatus('');
      checkedText = text;
      showFound(reply.checkpoint);
    }, function (error) {
      setStatus('');
      setStep('ask');
      showError('add-model-input-error', error.message);
      byId('add-model-input').focus();
    });
  }

  // ---------------------------------------------------------------- step 2

  // "Download size 1.5 GB." ("at least" when the Hub gave no size for some files).
  function downloadSizeText(checkpoint) {
    var isPartlyKnown = checkpoint.files.some(function (file) {
      return file.size_bytes === null;
    });
    if (!checkpoint.size_bytes) {
      return 'Download size not known.';
    }
    return 'Download size ' + (isPartlyKnown ? 'at least ' : '') + parts.diskBytesText(checkpoint.size_bytes) + '.';
  }

  function fillFiles(checkpoint) {
    var list = byId('add-model-files');
    list.textContent = '';
    checkpoint.files.forEach(function (file) {
      var item = document.createElement('li');
      item.textContent = file.file + ' · ' + (file.size_bytes === null ? 'size not known' : parts.diskBytesText(file.size_bytes));
      list.appendChild(item);
    });
    byId('add-model-revision').textContent = 'Version: ' + checkpoint.revision;
  }

  function showFound(checkpoint) {
    var isListed = Boolean(checkpoint.already_listed);
    var link = byId('add-model-licence-link');
    found = checkpoint;
    byId('add-model-repo').textContent = checkpoint.repo + (checkpoint.revision !== 'main' ? ' (' + checkpoint.revision + ')' : '');
    byId('add-model-facts').textContent = 'Chat model (' + checkpoint.model_type + '). ' + downloadSizeText(checkpoint) +
      ' Memory use not known.';
    byId('add-model-listed').textContent = isListed ? checkpoint.already_listed.name + ' is already in the list.' : '';
    byId('add-model-gated').hidden = checkpoint.gated !== true;
    byId('add-model-name').value = checkpoint.suggested_name;
    byId('add-model-licence').textContent = checkpoint.licence;
    link.hidden = !parts.isRepoId(checkpoint.repo);
    link.href = 'https://huggingface.co/' + checkpoint.repo;
    link.textContent = checkpoint.licence_tag ? 'View the licence' : 'View the model page';
    byId('add-model-accept').checked = false;
    byId('add-model-accept-label').textContent = checkpoint.licence_tag ? ACCEPT_LABEL : ACCEPT_LABEL_WITHOUT_LICENCE;
    byId('add-model-accept-box').hidden = checkpoint.licence_is_open === true;
    byId('add-model-details').open = false;
    fillFiles(checkpoint);
    setStep(isListed ? 'listed' : 'found');
    byId('add-model-repo').focus();
  }

  // Only in step 2 with Add buttons: the box is not ticked yet.
  function updateAcceptReason() {
    var state = content().getAttribute('data-state');
    var isWaiting = (state === 'found' || state === 'adding') && found !== null && found.licence_is_open !== true &&
      !byId('add-model-accept').checked;
    var reason = !isWaiting ? '' : found.licence_tag ? 'Accept the licence first.' : 'Tick the box about the model page first.';
    webui.setDisabledReason(byId('add-model-add'), 'licence', reason);
    webui.setDisabledReason(byId('add-model-add-download'), 'licence', reason);
  }

  function back() {
    abortRequest();
    setStatus('');
    clearErrors();
    setStep('ask');
    byId('add-model-input').focus();
  }

  // Lists the model (isDownloading: and starts its download), then shows its pane.
  function add(isDownloading) {
    var name = byId('add-model-name').value;
    var problem = parts.addedNameProblem(name);
    if (content().getAttribute('data-state') !== 'found') {
      return;
    }
    clearErrors();
    if (problem) {
      showError('add-model-name-error', problem);
      byId('add-model-name').focus();
      return;
    }
    var body = { model: checkedText, name: parts.trimAddedName(name), download: isDownloading };
    if (found.licence_is_open !== true) {
      body.licence_accepted = byId('add-model-accept').checked;
    }
    var pressedButton = byId(isDownloading ? 'add-model-add-download' : 'add-model-add');
    addSerial += 1;
    var serial = addSerial;
    // The dialog still waits for this add (it may have been closed, or reopened since).
    function isShown() {
      return serial === addSerial && !isClosing && content().getAttribute('data-open') === 'true' &&
        content().getAttribute('data-state') === 'adding';
    }
    setStep('adding');
    setStatus('Adding ' + body.name + '…');
    // Never aborted: once sent, the server lists the model (and starts its download)
    // even when the dialog closes, so the page follows the download and announces it.
    store.addModel(body).then(function (reply) {
      var entry = reply.checkpoint;
      if (reply.job) {
        webui.modelsScreen.followDownload(reply.job, entry.id);
      }
      webui.announce(entry.name + ' was added.' + (reply.job ? ' ' + reply.job.title + ' started.' : ''));
      if (isShown()) {
        close(paneHashOf(entry.id));
      }
    }, function (error) {
      if (!isShown()) {
        webui.announce(body.name + ' was not added. ' + error.message);
        return;
      }
      setStatus('');
      setStep('found');
      var isAcceptShown = !byId('add-model-accept-box').hidden;
      var errorId = ERROR_FIELD_OF_CODE[error.code] || 'add-model-error';
      if (errorId === 'add-model-accept-error' && !isAcceptShown) {
        errorId = 'add-model-error';
      }
      showError(errorId, error.message);
      var target = error.code === 'name_invalid' ? byId('add-model-name')
        : errorId === 'add-model-accept-error' ? byId('add-model-accept') : pressedButton;
      (target.disabled ? byId('add-model-repo') : target).focus();
    });
  }

  // ---------------------------------------------------------------- opening and closing

  // The pane of the entry, with All chosen when the list showed All, else the entry's task.
  function paneHashOf(id) {
    var entry = store.find(id);
    var isAll = returnHash === '#checkpoints' || /^#checkpoints\/all(\/|$)/.test(returnHash);
    return parts.paneHash(isAll || !entry ? 'all' : entry.task, id);
  }

  // Below 576 px the example address does not fit the field: a shorter placeholder.
  function showPlaceholder() {
    var input = byId('add-model-input');
    if (!input.hasAttribute('data-wide-placeholder')) {
      input.setAttribute('data-wide-placeholder', input.placeholder);
    }
    input.placeholder = input.getAttribute(window.matchMedia('(min-width: 576px)').matches ? 'data-wide-placeholder' : 'data-narrow-placeholder');
  }

  // The field starts with the search text when that looks like a model name.
  function open(isByRoute) {
    var search = byId('checkpoints-search').value.trim();
    var dialogElement = byId('add-model-dialog');
    if (dialogElement.classList.contains('show') || content().getAttribute('data-open') === 'true') {
      return;
    }
    content().setAttribute('data-open', 'true');
    isClosing = false;
    opener = document.activeElement;
    isOpenedByRoute = isByRoute;
    nextHash = null;
    found = null;
    abortRequest();
    clearErrors();
    setStatus('');
    setStep('ask');
    byId('add-model-form').reset();
    byId('add-model-selection').textContent = '';
    byId('add-model-gguf-selection').textContent = '';
    suggestedName = '';
    byId('add-model-source').value = MODEL_NAME_TEXT.test(search) ? 'hub' : '';
    showSource();
    byId('add-model-input').value = MODEL_NAME_TEXT.test(search) ? search : '';
    showPlaceholder();
    window.bootstrap.Modal.getOrCreateInstance(dialogElement).show();
  }

  // hash: where to go once it has closed (null: back where the dialog was opened).
  function close(hash) {
    nextHash = hash || null;
    guard.hide();
  }

  // To the button or link that opened the dialog, else the Models heading, while they show.
  function focusOpener() {
    var target = opener && opener.isConnected && opener.offsetParent !== null ? opener : byId('checkpoints-heading');
    if (!byId('screen-checkpoints').hidden) {
      target.focus();
    }
  }

  // Closed by the user: Back takes the dialog's hash off the history; the focus
  // goes back to the button or link that opened it.
  function onHidden() {
    var hash = nextHash;
    content().setAttribute('data-open', 'false');
    abortRequest();
    setStatus('');
    nextHash = null;
    if (hash) {
      window.location.replace(hash);
    } else if (window.location.hash === ADD_HASH && isOpenedByRoute) {
      document.addEventListener('webui:route', focusOpener, { once: true });
      window.history.back();
    } else {
      if (window.location.hash === ADD_HASH) {
        window.history.replaceState(null, '', '#checkpoints');
      }
      focusOpener();
    }
  }

  function start() {
    var dialogElement = byId('add-model-dialog');
    byId('add-model-source').addEventListener('change', showSource);
    byId('add-model-upload').addEventListener('change', function () {
      var files = folderFiles();
      var bytes = files.reduce(function (sum, file) { return sum + file.size; }, 0);
      byId('add-model-selection').textContent = files.length + ' of ' + this.files.length +
        ' files · ' + webui.formatBytes(bytes) + '. WebUI uploads supported model files in the top folder only.';
      if (files.length) {
        suggestName(files[0].webkitRelativePath.split('/')[0]);
      }
    });
    byId('add-model-gguf').addEventListener('change', function () {
      var file = this.files[0];
      var problem = file ? ggufFileProblem(file) : '';
      byId('add-model-gguf-selection').textContent = file ? file.name + ' · ' + webui.formatBytes(file.size) : '';
      showError('add-model-folder-error', problem);
      if (file && !problem) {
        suggestName(file.name.slice(0, -5));
      }
    });
    dialogElement.addEventListener('shown.bs.modal', function () {
      byId(source() === 'hub' ? 'add-model-input' : 'add-model-source').focus();
    });
    guard = webui.guardUpload(dialogElement);
    dialogElement.addEventListener('hide.bs.modal', function (event) {
      if (event.defaultPrevented) {
        return;
      }
      isClosing = true;
      cancelFolder();
    });
    dialogElement.addEventListener('hidden.bs.modal', onHidden);
    byId('add-model-form').addEventListener('submit', function (event) {
      event.preventDefault();
      check();
    });
    byId('add-model-input').addEventListener('input', function () {
      if (byId('add-model-input-error').textContent !== '') {
        showError('add-model-input-error', '');
      }
    });
    byId('add-model-name').addEventListener('input', function () {
      if (byId('add-model-name-error').textContent !== '') {
        showError('add-model-name-error', '');
      }
    });
    byId('add-model-accept').addEventListener('change', function () {
      showError('add-model-accept-error', '');
      updateAcceptReason();
    });
    byId('add-model-back').addEventListener('click', back);
    byId('add-model-add').addEventListener('click', function () {
      add(false);
    });
    byId('add-model-add-download').addEventListener('click', function () {
      add(true);
    });
    byId('add-model-show').addEventListener('click', function () {
      var listed = found && found.already_listed;
      if (!listed) {
        return;
      }
      // A model another tab added is not in this page's list yet: read it first.
      var listRead = store.find(listed.id) ? Promise.resolve() : store.refreshList().catch(function () {});
      listRead.then(function () {
        close(paneHashOf(listed.id));
      });
    });
    // The route opens the dialog; another route (Back on a phone) closes it.
    document.addEventListener('webui:route', function (event) {
      var isAddRoute = event.detail.screenName === 'checkpoints' && event.detail.subPath[0] === 'add';
      if (isAddRoute) {
        open(true);
      } else if (content().getAttribute('data-open') === 'true') {
        isOpenedByRoute = false;
        close(null);
      } else {
        returnHash = window.location.hash;
      }
    });
    if (window.location.hash === ADD_HASH) {
      open(false);
    } else {
      returnHash = window.location.hash;
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
