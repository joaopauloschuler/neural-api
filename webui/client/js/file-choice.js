/*
 * file-choice.js -- the file a task starts from, shared by the picture choice
 * (image-choice.js: Image Enlarge, Image edit), the sound choice of
 * Transcribe and the video choice of Video Enlarge: one file chosen by button,
 * drop or paste (or an earlier result), read in the page, checked, converted
 * when needed and uploaded, with the guards against a second choice during an
 * upload and against late reads.
 * See docs/CLIENT.md "File choice".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // The program receives one upload of a kind at a time; another tab's may hold the place for a moment.
  var BUSY_RETRIES = 5;
  var BUSY_RETRY_MS = 1000;

  // Control characters and text-direction marks the server refuses in a name (IsWebUIDisplayText).
  var BAD_NAME_CHARS = /[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/;

  // The file name as the server takes it for display (1 to 255 characters), else ''.
  function displayName(fileName) {
    var name = Array.from((fileName || '').trim()).slice(0, 255).join('');
    return BAD_NAME_CHARS.test(name) ? '' : name;
  }

  // A file of the server as a promise of a File; rejected when it cannot be had or signal (optional) aborts.
  function fetchFile(url, name, signal) {
    return window.fetch(url, { signal: signal }).then(function (reply) {
      if (!reply.ok) {
        var error = new Error('HTTP ' + reply.status);
        error.status = reply.status;
        throw error;
      }
      return reply.blob();
    }).then(function (blob) {
      return new File([blob], name, { type: blob.type });
    });
  }

  // For the buttons of one screen that open another screen with a result. Gives fetchFor({url, name, player, errorLine,
  // failureText, open(file), target (optional: tells two buttons apart)}); a file is dropped when the user has gone on.
  function createResultFetch() {
    var pendingRead = null;       // the last one asked for
    return function (config) {
      var ownRead = { url: config.url, target: config.target };
      if (pendingRead && pendingRead.url === ownRead.url && pendingRead.target === ownRead.target) {
        return;
      }
      pendingRead = ownRead;
      webui.setAlertText(config.errorLine, '');
      function isDropped() {
        return pendingRead !== ownRead || config.errorLine.closest('.screen').hidden;
      }
      fetchFile(config.url, config.name).then(function (file) {
        if (!isDropped()) {
          config.player.pause();
          config.open(file);
        }
      }, function (error) {
        window.console.error('File choice: the result could not be read', error);
        if (!isDropped()) {
          webui.setAlertText(config.errorLine, config.failureText);
        }
      }).finally(function () {
        if (pendingRead === ownRead) {
          pendingRead = null;
        }
      });
    };
  }

  // POST of blob to uploadPath, tried again while the program is busy with another upload (retriesLeft: optional).
  function uploadBlob(uploadPath, blob, retriesLeft) {
    var retries = retriesLeft === undefined ? BUSY_RETRIES : retriesLeft;
    return webui.api.postFile(uploadPath, blob, { timeoutMs: 0 }).catch(function (error) {
      if (error.code !== 'busy' || retries === 0) {
        throw error;
      }
      return new Promise(function (resolve) {
        window.setTimeout(resolve, BUSY_RETRY_MS);
      }).then(function () {
        return uploadBlob(uploadPath, blob, retries - 1);
      });
    });
  }

  // Only a dragged file is taken; dragged text still goes into a text box.
  function isFileDrag(event) {
    return Boolean(event.dataTransfer) && Array.prototype.indexOf.call(event.dataTransfer.types || [], 'Files') >= 0;
  }

  // Files dragged over screen light up dropArea and a drop calls onDrop(event) while isAccepting();
  // with onRefusedDrop every file drag on the shown screen is kept from the browser, else only taken ones. Files that a
  // drop area inside screen took are left to it.
  function wireFileDrop(screen, dropArea, isAccepting, onDrop, onRefusedDrop) {
    ['dragenter', 'dragover'].forEach(function (eventName) {
      screen.addEventListener(eventName, function (event) {
        if (!isFileDrag(event)) {
          return;
        }
        if (event.defaultPrevented) {
          dropArea.removeAttribute('data-drop-over');
        } else if (isAccepting()) {
          event.preventDefault();
          dropArea.setAttribute('data-drop-over', 'true');
        } else if (onRefusedDrop) {
          event.preventDefault();
        }
      });
    });
    screen.addEventListener('dragleave', function (event) {
      if (!event.relatedTarget || !screen.contains(event.relatedTarget)) {
        dropArea.removeAttribute('data-drop-over');
      }
    });
    screen.addEventListener('drop', function (event) {
      dropArea.removeAttribute('data-drop-over');
      if (!isFileDrag(event) || event.defaultPrevented) {
        return;
      }
      if (isAccepting()) {
        event.preventDefault();
        onDrop(event);
      } else if (onRefusedDrop) {
        event.preventDefault();
        onRefusedDrop(event);
      }
    });
  }

  // Pasted files whose type matches pasteType go to onFiles(files) while isAccepting().
  function wireFilePaste(isAccepting, pasteType, onFiles) {
    document.addEventListener('paste', function (event) {
      if (!isAccepting() || !event.clipboardData) {
        return;
      }
      // Text pasted into a text box stays text, even when the clipboard also holds a file.
      var target = event.target;
      var isTextTarget = target && (target.isContentEditable || /^(INPUT|TEXTAREA)$/.test(target.tagName));
      if (isTextTarget && Array.prototype.indexOf.call(event.clipboardData.types || [], 'text/plain') >= 0) {
        return;
      }
      var files = Array.prototype.filter.call(event.clipboardData.files || [], function (item) {
        return pasteType.test(item.type);
      });
      if (files.length) {
        event.preventDefault();
        onFiles(files);
      }
    });
  }

  // Two or more cells copied in a spreadsheet and pasted on the shown screen, outside its text boxes, go to takeFiles([file])
  // as a .tsv file; while a job runs there, the error line of the file says to wait.
  function wireTablePaste(screen, takeFiles) {
    document.addEventListener('paste', function (event) {
      var target = event.target;
      var isTextTarget = target.isContentEditable || target.tagName === 'TEXTAREA' ||
        (target.tagName === 'INPUT' && !/^(checkbox|radio|button|file)$/.test(target.type));
      if (event.defaultPrevented || !event.clipboardData || screen.hidden || isTextTarget ||
          document.querySelector('.modal.show, .offcanvas.show, dialog[open]')) {
        return;
      }
      var text = event.clipboardData.getData('text/plain');
      // A spreadsheet also copies its cells as an HTML table, which tells one column from the lines of an ordinary text.
      var areCells = text.indexOf('\t') >= 0 || /<table[\s>]/i.test(event.clipboardData.getData('text/html'));
      var tsv = areCells ? webui.csvFile.tsvOfCopied(text) : null;
      if (tsv === null) {
        return;
      }
      event.preventDefault();
      if (screen.getAttribute('data-screen-state') === 'generating') {
        webui.setAlertText(screen.querySelector('[id$="-file-error"]'), 'Wait until the job has ended, then paste the cells again.');
      } else {
        var file = new File([tsv], 'Pasted table.tsv', { type: 'text/tab-separated-values' });
        file.shownName = 'Pasted table';
        takeFiles([file]);
      }
    });
  }

  // A copy of the template templateId, a "Use in…" menu, without the item of the result's own screen prefix.
  // useIn(targetPrefix) of the pressed item returns why not, '' when it went; then showRefusal(toggle, text) shows it.
  function createUseInMenu(templateId, prefix, useIn, showRefusal) {
    var dropdown = webui.cloneTemplate(templateId);
    var toggle = dropdown.querySelector('[data-bs-toggle="dropdown"]');
    toggle.id = prefix + '-use-in';
    dropdown.querySelector('.dropdown-menu').setAttribute('aria-labelledby', toggle.id);
    dropdown.querySelectorAll('[data-use-in]').forEach(function (item) {
      var targetPrefix = item.getAttribute('data-use-in');
      if (targetPrefix === prefix) {
        item.parentElement.remove();
        return;
      }
      item.addEventListener('click', function () {
        var refusal = useIn(targetPrefix);
        if (refusal) {
          // The menu closes over the focused item.
          toggle.focus();
          showRefusal(toggle, refusal);
        }
      });
    });
    return dropdown;
  }

  // Opens the table screen targetPrefix with rows, the heading first, of cells of webui.csvFile, as the file fileName that
  // the screen calls shownName; returns why not, or ''.
  function openTableIn(targetPrefix, rows, shownName, fileName) {
    var target = webui.fileTargets[targetPrefix];
    var refusal = rows.length < 2 ? 'This table has no rows to use.' : target.busyText();
    if (!refusal) {
      var file = new File([webui.csvFile.tsvOf(rows)], fileName, { type: 'text/tab-separated-values' });
      // The screens take the text after the last dot off the name of a file they save.
      file.shownName = shownName.indexOf('.') < 0 ? shownName : shownName + '.tsv';
      webui.openScreen(targetPrefix, function () { target.choose(file); });
    }
    return refusal;
  }

  // config: see docs/CLIENT.md "File choice"; ids are <prefix>-drop, -file, -choose,
  // -choose-other, -choose-reason, -choice-name, -choice-size, -send-status.
  function createFileChoice(config) {
    var prefix = config.prefix;
    var words = config.words;
    var drop = byId(prefix + '-drop');
    var fileInput = byId(prefix + '-file');
    var chooseButton = byId(prefix + '-choose');
    var chooseOtherButton = byId(prefix + '-choose-other');
    var sendStatus = byId(prefix + '-send-status');
    var waitingButtons = [chooseButton, chooseOtherButton].concat(config.waitingButtons || []);
    // {file, output ({kind, id} of an earlier result, no file) and result (that result as the
    // server listed it), name, isReading, problem,
    // turned (what reserve() was given)} plus the fields the kind's read() gives (take()).
    var chosen = null;
    var chooseSerial = 0;
    var isUploading = false;

    function isAccepting() {
      return !config.screen.hidden && (!config.isAccepting || config.isAccepting());
    }

    // While true, no other file takes the place of the chosen one.
    function isLocked() {
      return isUploading || Boolean(config.isLocked && config.isLocked());
    }

    // The refusal for the chosen file; '' when it can go or none is chosen.
    function reason() {
      if (!chosen) {
        return '';
      }
      if (chosen.isReading) {
        return words.waitRead;
      }
      return chosen.problem || config.problemText(chosen);
    }

    function render() {
      drop.setAttribute('data-state', chosen ? 'chosen' : 'empty');
      if (config.renderChosen) {
        config.renderChosen(chosen);
      }
      if (!chosen) {
        return;
      }
      webui.setTextIfChanged(byId(prefix + '-choice-name'), chosen.name);
      webui.setTextIfChanged(byId(prefix + '-choice-size'), chosen.isReading ? words.reading
        : chosen.problem ? '' : config.detailText(chosen));
    }

    function newItem(file, name, isReading) {
      return { file: file, output: null, name: name, isReading: isReading, problem: '' };
    }

    function setChosen(item) {
      if (chosen && config.forget) {
        config.forget(chosen);
      }
      chosen = item;
    }

    // While the chosen file is on its way, the choice stays: the Choose buttons wait.
    function setUploading(isOn) {
      isUploading = isOn;
      waitingButtons.forEach(function (button) {
        webui.setDisabledReason(button, 'uploading', isOn ? words.waitSent : null);
      });
    }

    // The choice is made: the screen checks its form, the sentence is spoken, the focus goes on.
    function settle(item, wasChooseFocused) {
      render();
      config.onChange();
      if (!isAccepting()) {
        return;
      }
      webui.announce(reason() || config.chosenText(item));
      if (wasChooseFocused || document.activeElement === document.body) {
        config.focusAfterChoice(item).focus();
      }
    }

    function isStale(reservedSerial) {
      return reservedSerial !== undefined && reservedSerial !== chooseSerial;
    }

    // reservedSerial: from reserve(); the file is dropped when another choice came meanwhile.
    function choose(file, reservedSerial) {
      if (!file || isLocked() || isStale(reservedSerial)) {
        return;
      }
      var serial = chooseSerial + 1;
      chooseSerial = serial;
      var turned = reservedSerial !== undefined && chosen ? chosen.turned : null;
      setChosen(newItem(file, displayName(file.name), true));
      chosen.turned = turned;
      var wasChooseFocused = document.activeElement === chooseButton || document.activeElement === chooseOtherButton;
      render();
      config.onChange();
      var item = chosen;
      // A read the browser refuses, or a take that throws, makes the file unreadable.
      config.read(file).then(function (details) {
        if (serial !== chooseSerial) {
          if (config.discard) {
            config.discard(details);
          }
          return;
        }
        config.take(item, details);
      }).catch(function (error) {
        if (serial === chooseSerial) {
          window.console.error('File choice: the file could not be read', error);
          item.problem = config.unreadableText(item);
        }
      }).then(function () {
        if (serial !== chooseSerial) {
          return;
        }
        item.isReading = false;
        if (config.onSettled && config.onSettled(item, reason())) {
          return;
        }
        settle(item, wasChooseFocused);
      });
    }

    // Shows a file on its way as being read; returns the serial for choose, chooseOutput or fail, 0 while an upload
    // runs. turned: optional, kept on the item and on the one that choose() puts in its place (image-choice.js).
    function reserve(name, turned) {
      if (isLocked()) {
        return 0;
      }
      chooseSerial += 1;
      setChosen(newItem(null, name, true));
      chosen.turned = turned || null;
      render();
      config.onChange();
      return chooseSerial;
    }

    // The reserved file could not be had: the sentence shows as its refusal and is spoken.
    function fail(reservedSerial, text) {
      if (isStale(reservedSerial) || !chosen) {
        return;
      }
      chosen.isReading = false;
      chosen.problem = text;
      render();
      config.onChange();
      webui.announce(text);
    }

    // An earlier result as the file: the server copies it, nothing is uploaded.
    function chooseOutput(kind, output, name, reservedSerial) {
      if (isLocked() || isStale(reservedSerial)) {
        return;
      }
      chooseSerial += 1;
      var item = newItem(null, name, false);
      item.output = { kind: kind, id: output.id };
      item.result = output;
      setChosen(item);
      config.takeOutput(item, output);
      render();
      config.onChange();
    }

    // Puts back an item chosen() gave earlier (null: none), as a new item, which it returns (null: none was put
    // back). A file is read again, since its details were freed. reservedSerial: from reserve().
    function restore(item, reservedSerial) {
      if (item === chosen || isLocked() || isStale(reservedSerial)) {
        return null;
      }
      if (!item) {
        clear();
      } else if (item.file) {
        choose(item.file, reservedSerial);
      } else if (item.output) {
        chooseOutput(item.output.kind, item.result, item.name, reservedSerial);
      } else {
        fail(reserve(item.name), item.problem);
      }
      if (item && config.onRestored) {
        config.onRestored(item, chosen);
      }
      return chosen;
    }

    // The files of one choice, drop or paste: config.takeFiles may take them all, else the first is chosen.
    function chooseFrom(files) {
      if (files.length && !(config.takeFiles && config.takeFiles(files))) {
        choose(files[0]);
      }
    }

    // A file chosen on Home, on the shown screen: as if chosen with the visible Choose button.
    function takeShown(file) {
      (chosen ? chooseOtherButton : chooseButton).focus();
      chooseFrom([file]);
    }

    function clear() {
      if (isLocked()) {
        return;
      }
      chooseSerial += 1;
      setChosen(null);
      render();
      config.onChange();
    }

    function showSendStatus(text) {
      webui.setTextIfChanged(sendStatus, text);
    }

    // The source fields of an item the server already holds; null for a file to upload.
    function heldBody(item) {
      if (item.output) {
        return { output: { kind: item.output.kind, id: item.output.id } };
      }
      // Video Enlarge uploads a file when it is chosen; it goes once by its id.
      var uploadId = config.takeUpload ? config.takeUpload(item) : '';
      if (uploadId) {
        return item.name ? { upload: uploadId, name: item.name } : { upload: uploadId };
      }
      return null;
    }

    // Uploads the item's file: a promise of its source fields.
    function uploadItem(item) {
      showSendStatus(config.isConverted(item) ? words.preparing : words.sending);
      // fileToSend runs inside the chain, so a throw still ends the upload state below.
      return Promise.resolve(item).then(config.fileToSend).then(function (blob) {
        var problem = config.sentProblemText ? config.sentProblemText(blob) : '';
        if (problem) {
          throw new Error(problem);
        }
        showSendStatus(words.sending);
        return webui.api.postFile(config.uploadPath, blob, { timeoutMs: 0 });
      }).then(function (reply) {
        if (config.onUploaded) {
          config.onUploaded(item, reply.upload, reply.now_ms);
        }
        var body = { upload: reply.upload.id };
        if (item.name) {
          body.name = item.name;
        }
        return body;
      });
    }

    // The source fields of the request: {output} of a result, else the upload of the file; with
    // config.secondUpload also its field. The choice waits until both are sent.
    function sourceBody() {
      var item = chosen;
      var held = heldBody(item);
      var second = config.secondUpload ? config.secondUpload(item) : null;
      if (held && !second) {
        return Promise.resolve(held);
      }
      setUploading(true);
      return (held ? Promise.resolve(held) : uploadItem(item)).then(function (body) {
        if (!second) {
          return body;
        }
        showSendStatus(second.sending);
        return webui.api.postFile(config.uploadPath, second.file, { timeoutMs: 0 }).then(function (reply) {
          body[second.field] = reply.upload.id;
          return body;
        });
      }).finally(function () {
        setUploading(false);
        showSendStatus('');
      });
    }

    chooseButton.addEventListener('click', function () {
      fileInput.click();
    });
    chooseOtherButton.addEventListener('click', function () {
      fileInput.click();
    });
    fileInput.addEventListener('change', function () {
      chooseFrom(Array.from(fileInput.files));
      fileInput.value = '';
    });
    // A file dropped anywhere on the screen is chosen; the drop area lights up meanwhile.
    wireFileDrop(config.screen, drop, isAccepting, function (event) {
      chooseFrom(Array.from(event.dataTransfer.files));
    }, config.onRefusedDrop);
    if (config.pasteType) {
      wireFilePaste(isAccepting, config.pasteType, chooseFrom);
    }

    return {
      choose: choose,
      chooseOutput: chooseOutput,
      reserve: reserve,
      fail: fail,
      clear: clear,
      takeShown: takeShown,
      restore: restore,
      render: render,
      reason: reason,
      sourceBody: sourceBody,
      chosen: function () {
        return chosen;
      },
      isUploading: isLocked
    };
  }

  webui.createFileChoice = createFileChoice;
  webui.fileChoice = { displayName: displayName, fetchFile: fetchFile, createResultFetch: createResultFetch,
    isFileDrag: isFileDrag, wireFileDrop: wireFileDrop,
    wireFilePaste: wireFilePaste, wireTablePaste: wireTablePaste, createUseInMenu: createUseInMenu,
    openTableIn: openTableIn, uploadBlob: uploadBlob };
  // The screens that take a file chosen on Home (home-file.js) or a table of another screen (openTableIn), by address without "#":
  // {busyText() (why not now, or ''), choose(file) (once the screen shows), isOffered() (optional)}.
  webui.fileTargets = {};

  if (/^(Mac|iPhone|iPad)/.test(window.navigator.platform)) {
    document.querySelectorAll('[data-paste-keys]').forEach(function (keys) { keys.textContent = '⌘V'; });
  }
})();
