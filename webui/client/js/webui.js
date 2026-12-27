// Shared layer of the screen scripts: JSON API helpers, the jobs store, the job
// indicator, the jobs panel, the status line, the connection banner and helpers.
(function () {
  'use strict';

  var webui = {};
  window.webui = webui;

  var JOB_POLL_ACTIVE_MS = 1000;
  var JOB_POLL_IDLE_MS = 4000;
  var JOB_POLL_OFFLINE_MS = 3000;
  var JOB_POLL_HIDDEN_MS = 5000;   // a minimum: browsers slow the timers of hidden tabs
  var SYSTEM_POLL_MS = 5000;
  var REQUEST_TIMEOUT_MS = 10000;
  var JOB_WATCH_MS = 300;
  // The sentence of a failed request whose reply names no reason.
  var INTERNAL_ERROR_TEXT = 'The program could not do this. Try again; if it keeps failing, restart the program.';
  var MB = 1024 * 1024;
  var GB = 1024 * MB;

  // ---------------------------------------------------------------- formatting

  // "<Subject> has 1,001 characters; the limit is 1,000. <Advice>" for a text
  // box over its limit; Advice defaults to "Shorten it."
  function tooLongReason(subject, charCount, limit, advice) {
    return subject + ' has ' + charCount.toLocaleString('en-US') + ' characters; the limit is ' +
      limit.toLocaleString('en-US') + '. ' + (advice || 'Shorten it.');
  }

  // The exact size of a small file, "390 bytes" or "12 KB"; from half a megabyte on as formatBytes.
  function formatFileBytes(bytes) {
    if (bytes >= MB / 2) {
      return formatBytes(bytes);
    }
    return bytes < 1000 ? bytes + (bytes === 1 ? ' byte' : ' bytes') : Math.round(bytes / 1024) + ' KB';
  }

  // Sizes as DESIGN.md asks: MB below 1 GB, GB with one decimal below 10 GB.
  function formatBytes(bytes) {
    if (bytes === null || bytes === undefined || bytes < 0) {
      return '';
    }
    if (bytes < GB) {
      return Math.round(bytes / MB) + ' MB';
    }
    if (bytes < 10 * GB) {
      return (bytes / GB).toFixed(1) + ' GB';
    }
    return Math.round(bytes / GB) + ' GB';
  }

  // "1.4 of 16 GB" when both are in GB, else "350 MB of 16 GB".
  function formatBytesOf(doneBytes, totalBytes) {
    if (totalBytes > 0 && totalBytes < MB / 2) {
      return formatFileBytes(doneBytes) + ' of ' + formatFileBytes(totalBytes);
    }
    if (doneBytes >= 0.1 * GB && totalBytes >= GB) {
      return (doneBytes / GB).toFixed(1) + ' of ' + formatBytes(totalBytes);
    }
    return formatBytes(doneBytes) + ' of ' + formatBytes(totalBytes);
  }

  // "0:06", "1:12", "1:02:03".
  function formatClock(milliseconds) {
    var totalSeconds = Math.max(0, Math.floor(milliseconds / 1000));
    var hours = Math.floor(totalSeconds / 3600);
    var minutes = Math.floor((totalSeconds % 3600) / 60);
    var seconds = totalSeconds % 60;
    var secondsText = (seconds < 10 ? '0' : '') + seconds;
    if (hours > 0) {
      return hours + ':' + (minutes < 10 ? '0' : '') + minutes + ':' + secondsText;
    }
    return minutes + ':' + secondsText;
  }

  // "0:02.5": a time in a video or sound, to a hundredth of a second.
  function videoTimeText(seconds) {
    var hundredths = Math.round(seconds * 100);
    return formatClock(hundredths * 10) + (hundredths % 100 / 100).toFixed(2).slice(1).replace(/\.?0+$/, '');
  }

  // "12 s", "1 min 12 s", "1 h 5 min".
  function formatDuration(milliseconds) {
    var totalSeconds = Math.max(0, Math.round(milliseconds / 1000));
    if (totalSeconds < 60) {
      return totalSeconds + ' s';
    }
    var totalMinutes = Math.floor(totalSeconds / 60);
    if (totalMinutes < 60) {
      return totalMinutes + ' min ' + (totalSeconds % 60) + ' s';
    }
    return Math.floor(totalMinutes / 60) + ' h ' + (totalMinutes % 60) + ' min';
  }

  // "about 40 s left", "about 2 min left", "about 3 h left"; '' when unknown.
  function formatEta(seconds) {
    if (seconds === null || seconds === undefined || !isFinite(seconds) || seconds < 0) {
      return '';
    }
    if (seconds < 60) {
      return 'about ' + Math.max(5, Math.round(seconds / 5) * 5) + ' s left';
    }
    if (seconds < 90 * 60) {
      return 'about ' + Math.round(seconds / 60) + ' min left';
    }
    return 'about ' + Math.round(seconds / 3600) + ' h left';
  }

  function formatPercent(fraction) {
    return Math.floor(Math.max(0, Math.min(1, fraction)) * 100) + '%';
  }

  // Seconds left from the elapsed time and the fraction done; null while too early to tell.
  function estimateSecondsLeft(elapsedMs, fraction) {
    if (fraction === null || fraction === undefined || fraction < 0.02 || fraction >= 1 || elapsedMs < 3000) {
      return null;
    }
    return (elapsedMs / 1000) * (1 - fraction) / fraction;
  }

  // A setting as a placeholder shows it: "0.7", "250", "0 (off)" when it equals offValue; a
  // non-zero value below 0.001 in plain decimals to about 3 significant digits, never "0" or "1e-7".
  function formatSettingValue(value, offValue) {
    if (value === null || value === undefined) {
      return '';
    }
    var text = Number.isInteger(value) ? String(value) : String(Math.round(value * 1000) / 1000);
    if (value !== 0 && Math.abs(value) < 0.001) {
      text = value.toFixed(Math.min(100, Math.ceil(-Math.log10(Math.abs(value))) + 2)).replace(/\.?0+$/, '');
    }
    return offValue === value ? text + ' (off)' : text;
  }

  // Optional sign and digits; a decimal number may hold one "." or one ","
  // as its decimal mark ("1,5" is 1.5).
  var WHOLE_NUMBER_TEXT = /^[+-]?\d+$/;
  var DECIMAL_NUMBER_TEXT = /^[+-]?(\d+([.,]\d*)?|[.,]\d+)$/;

  // An "empty means the model's default" box (data-min, data-max): {value, isValid};
  // value is null when empty or invalid, and an invalid box gets is-invalid.
  function readNumberBox(box, isInteger) {
    var text = box.value.trim();
    var value = Number(text.replace(',', '.'));
    var min = box.getAttribute('data-min');
    var max = box.getAttribute('data-max');
    var isEmpty = text === '';
    var isValid = isEmpty || ((isInteger ? WHOLE_NUMBER_TEXT : DECIMAL_NUMBER_TEXT).test(text) &&
      isFinite(value) && (min === null || value >= Number(min)) && (max === null || value <= Number(max)));
    box.classList.toggle('is-invalid', !isValid);
    return { value: isEmpty || !isValid ? null : value, isValid: isValid };
  }

  // The reason of an invalid number box from its label and range: "Top-k under
  // Advanced must be a whole number from 0 to 2048, or empty for the model's default."
  function numberBoxReason(box, isInteger, where, emptyMeaning) {
    var label = document.querySelector('label[for="' + box.id + '"]');
    var min = box.getAttribute('data-min');
    var max = box.getAttribute('data-max');
    var range = min !== null && max !== null ? ' from ' + min + ' to ' + max : '';
    return (label ? label.textContent.trim() : 'A box') + ' ' + where + ' must be a ' +
      (isInteger ? 'whole ' : '') + 'number' + range + ', or empty for ' +
      (emptyMeaning || 'the model\'s default') + '.';
  }

  // setDefault moves the slider until the user moves it or setChosen restores a value.
  // preservePrecision keeps values between steps until the user moves the slider.
  function defaultedSlider(slider, onInput, preservePrecision) {
    var isChosen = false;
    var step = slider.step;

    function setValue(value, keepPrecision) {
      if (slider.step !== step) {
        slider.step = step;
      }
      slider.value = String(value);
      if (keepPrecision && Number(slider.value) !== value) {
        slider.step = 'any';
        slider.value = String(value);
      }
    }

    slider.addEventListener('input', function () {
      isChosen = true;
      if (preservePrecision && slider.step !== step) {
        setValue(slider.value, false);
      }
      onInput();
    });
    return {
      setDefault: function (value) {
        if (!isChosen) {
          setValue(value, preservePrecision);
        }
      },
      setChosen: function (value) {
        setValue(value, preservePrecision);
        isChosen = true;
      }
    };
  }

  webui.formatSettingValue = formatSettingValue;
  webui.readNumberBox = readNumberBox;
  webui.numberBoxReason = numberBoxReason;
  webui.defaultedSlider = defaultedSlider;
  webui.formatBytes = formatBytes;
  webui.formatFileBytes = formatFileBytes;
  webui.GB = GB;
  webui.tooLongReason = tooLongReason;
  webui.formatBytesOf = formatBytesOf;
  webui.formatClock = formatClock;
  webui.videoTimeText = videoTimeText;
  webui.formatDuration = formatDuration;
  webui.formatEta = formatEta;
  webui.formatPercent = formatPercent;
  webui.estimateSecondsLeft = estimateSecondsLeft;

  // ---------------------------------------------------------------- DOM helpers

  function byId(id) {
    return document.getElementById(id);
  }

  // Sets data-screen-state on #screen-<name> (or on the element given).
  function setScreenState(screen, state) {
    var element = typeof screen === 'string' ? byId('screen-' + screen) : screen;
    element.setAttribute('data-screen-state', state);
  }

  // A fresh copy of the template's first element.
  function cloneTemplate(templateId) {
    return byId(templateId).content.firstElementChild.cloneNode(true);
  }

  // Fresh copies of all top-level elements of the template (tpl-image-size-option has two).
  function cloneTemplateElements(templateId) {
    return Array.prototype.map.call(byId(templateId).content.children, function (element) {
      return element.cloneNode(true);
    });
  }

  function field(root, name) {
    return root.querySelector('[data-field="' + name + '"]');
  }

  // An SVG element with attributes and, when given, a text.
  function svgElement(name, attributes, text) {
    var element = document.createElementNS('http://www.w3.org/2000/svg', name);
    Object.keys(attributes).forEach(function (attributeName) {
      element.setAttribute(attributeName, String(attributes[attributeName]));
    });
    if (text !== undefined) {
      element.textContent = text;
    }
    return element;
  }

  // Sets text only when it changed, so a role="alert" element is not read out again.
  function setTextIfChanged(element, text) {
    if (element.textContent !== text) {
      element.textContent = text;
    }
  }

  // Fills a <ul> or <ol> with one line for each text.
  function setListTexts(list, texts) {
    list.replaceChildren.apply(list, texts.map(function (text) {
      var line = document.createElement('li');
      line.textContent = text;
      return line;
    }));
  }

  // Jobs and saved downloads omit the code. Match the diagnosis after a sentence or prefix,
  // so a model or clip named "OpenSSL missing" does not turn a network error into a link.
  function isDependencyError(text, code) {
    return code === 'ffmpeg_missing' || code === 'mp3_encoder_missing' ||
      /(^|[.:] )(the server )?(could not|failed to|cannot) (initialize|load) (compatible )?OpenSSL( librar(y|ies)\b|[.,:]|$)/i.test(text) ||
      /(^|[.:] )(OpenSSL( librar(y|ies))?|ffmpeg|ffprobe) (is |are )?(missing|not installed|unavailable)\b/i.test(text) ||
      /(^|[.:] )(Install compatible OpenSSL libraries|Place libssl-1_1-x64\.dll and libcrypto-1_1-x64\.dll)\b/i.test(text) ||
      /(^|[.:] )(This needs the program ffmpeg|Videos need the program ffprobe|this server runs without ffmpeg)\b/i.test(text) ||
      /(^|[.:] )The ffmpeg on the server .* (did not list its encoders|was built without)\b/i.test(text) ||
      /(^|[.:] )the program .*\b(ffmpeg|ffprobe)(\.exe)? could not be started\b/i.test(text);
  }

  function setErrorText(element, text, code) {
    if (!text || !isDependencyError(text, code)) {
      setTextIfChanged(element, text);
      return;
    }
    // Keep a focused link when another poll repeats the same failure.
    if (element.lastElementChild && element.firstChild.nodeValue === text) {
      return;
    }
    var link = document.createElement('a');
    link.href = '#dependencies';
    link.textContent = 'Check system dependencies';
    element.replaceChildren(text, ' ', link);
  }

  function isTextField(element) {
    var tag = element && element.tagName;
    return tag === 'TEXTAREA' || tag === 'SELECT' || (element && element.isContentEditable) ||
      (tag === 'INPUT' && ['checkbox', 'radio', 'button', 'submit', 'reset', 'range'].indexOf(element.type) < 0);
  }

  // The lower-case words of a search box's text.
  function searchWords(text) {
    return text.toLowerCase().split(/\s+/).filter(Boolean);
  }

  // Whether searchText (lower case) holds every word.
  function matchesWords(searchText, words) {
    for (var wordPos = 0; wordPos < words.length; wordPos++) {
      if (searchText.indexOf(words[wordPos]) < 0) {
        return false;
      }
    }
    return true;
  }

  function bindSearchShortcut(screen, search) {
    // "/" focuses the search from anywhere but a text field or a dialog, while it shows.
    document.addEventListener('keydown', function (event) {
      if (event.key !== '/' || event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented ||
          screen.hidden || search.offsetParent === null ||
          window.getComputedStyle(search).visibility === 'hidden' || isTextField(event.target) ||
          (event.target.closest && event.target.closest('.modal, .offcanvas'))) {
        return;
      }
      event.preventDefault();
      search.focus();
      search.select();
    });
  }

  // Sets the text of every [data-field] named by a key of values; undefined keys are skipped.
  function fillFields(root, values) {
    Object.keys(values).forEach(function (name) {
      if (values[name] === undefined) {
        return;
      }
      var setText = name === 'error' ? setErrorText : setTextIfChanged;
      root.querySelectorAll('[data-field="' + name + '"]').forEach(function (element) {
        setText(element, values[name] === null ? '' : String(values[name]));
      });
    });
  }

  // Puts rows into list in this order with the fewest moves (a row in place keeps
  // its focus); rows after them are removed.
  function placeRows(list, rows) {
    rows.forEach(function (row, rowPos) {
      if (list.children[rowPos] !== row) {
        list.insertBefore(row, list.children[rowPos] || null);
      }
    });
    while (list.children.length > rows.length) {
      list.lastElementChild.remove();
    }
  }

  var disabledReasons = new WeakMap();

  // Disables a button while any caller (key) has a reason (text; null or '' clears, true = shown
  // elsewhere); the first sentence goes to its aria-describedby element.
  function setDisabledReason(button, key, text) {
    var reasons = disabledReasons.get(button);
    if (!reasons) {
      reasons = new Map();
      disabledReasons.set(button, reasons);
    }
    if (text) {
      reasons.set(key, text === true ? '' : String(text));
    } else {
      reasons.delete(key);
    }
    button.disabled = reasons.size > 0;
    var reasonId = button.getAttribute('aria-describedby');
    var reasonElement = reasonId ? byId(reasonId) : null;
    if (reasonElement) {
      var shownText = '';
      reasons.forEach(function (reasonText) {
        shownText = shownText || reasonText;
      });
      setErrorText(reasonElement, shownText, shownText === reasons.get('ffmpeg') ? 'ffmpeg_missing' : '');
    }
  }

  // Sets a .progress element: fraction 0..1, or null/undefined for indeterminate.
  function setProgress(progressElement, fraction) {
    var bar = progressElement.querySelector('.progress-bar') || progressElement;
    var isKnown = fraction !== null && fraction !== undefined && fraction >= 0;
    var percent = isKnown ? Math.round(Math.min(1, fraction) * 100) : 0;
    if (progressElement.getAttribute('role') === 'progressbar') {
      if (isKnown) {
        progressElement.setAttribute('aria-valuenow', String(percent));
      } else {
        progressElement.removeAttribute('aria-valuenow');
      }
    }
    bar.classList.toggle('is-indeterminate', !isKnown);
    bar.style.width = (isKnown ? percent : 100) + '%';
  }

  var pendingAnnouncement = '';  // sentences not yet put into #job-announcer
  var announcementTimer = null;

  // A new id. crypto.randomUUID is missing on plain HTTP.
  function newId(prefix) {
    return prefix + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  }

  // One sentence for screen readers through #job-announcer; sentences that come during the
  // wait are read together (a result and another task's end in one poll), none replaces another.
  function announce(text) {
    pendingAnnouncement += (pendingAnnouncement ? ' ' : '') + text;
    speakPending();
  }

  // Keeps the sentences while the tab is hidden, where a screen reader misses them.
  function speakPending() {
    if (document.hidden || announcementTimer !== null || !pendingAnnouncement) {
      return;
    }
    byId('job-announcer').textContent = '';
    announcementTimer = window.setTimeout(function () {
      announcementTimer = null;
      if (!document.hidden) {
        byId('job-announcer').textContent = pendingAnnouncement;
        pendingAnnouncement = '';
      }
    }, 50);
  }

  var unloadQuestions = [];

  // The browser asks before the page closes or reloads while any registered isNeeded() is true.
  function askBeforeUnload(isNeeded) {
    if (unloadQuestions.length === 0) {
      window.addEventListener('beforeunload', function (event) {
        if (unloadQuestions.some(function (isAsking) { return isAsking(); })) {
          event.preventDefault();
          event.returnValue = true;
        }
      });
    }
    unloadQuestions.push(isNeeded);
  }

  // Asks above the footer of the dialog before an upload is thrown away. The upload code calls
  // setSending as its transfer starts and ends; hide() closes the dialog without asking. questionText is optional.
  function guardUpload(dialogElement, questionText) {
    var modal = window.bootstrap.Modal.getOrCreateInstance(dialogElement);
    var question = cloneTemplate('tpl-upload-question');
    var keepButton = field(question, 'keep');
    var stopButton = field(question, 'stop');
    var isSending = false;
    var focusedBefore = null;
    var stopUpload = null;

    function closeQuestion() {
      if (question.contains(document.activeElement)) {
        focusedBefore.focus();
        if (document.activeElement !== focusedBefore) {
          dialogElement.querySelector('.btn-close').focus();
        }
      }
      question.hidden = true;
    }

    function setSending(value) {
      isSending = value;
      if (!value) {
        closeQuestion();
      } else if (!dialogElement.contains(document.activeElement) || document.activeElement.matches(':disabled')) {
        dialogElement.focus();   // the form that started the upload is disabled; Escape needs the focus inside
      }
    }

    // Calls onStop at once when nothing is being sent, else after the user chose to stop.
    function ask(stopLabel, onStop) {
      if (!isSending) {
        onStop();
        return;
      }
      if (question.hidden) {
        focusedBefore = document.activeElement;
      }
      stopUpload = onStop;
      stopButton.textContent = stopLabel;
      question.hidden = false;
      keepButton.focus();
    }

    function hide() {
      setSending(false);
      modal.hide();
    }

    if (questionText) {
      field(question, 'question').textContent = questionText;
    }
    var footer = dialogElement.querySelector('.modal-footer');
    if (footer) {
      footer.before(question);
    } else {
      dialogElement.querySelector('.modal-content').appendChild(question);
    }
    keepButton.addEventListener('click', closeQuestion);
    stopButton.addEventListener('click', function () { stopUpload(); });
    dialogElement.addEventListener('hide.bs.modal', function (event) {
      if (isSending) {
        event.preventDefault();
        ask('Stop and close', hide);
      }
    });
    // An upload whose first reply came while the dialog faded out.
    dialogElement.addEventListener('hidden.bs.modal', function () { setSending(false); });
    askBeforeUnload(function () { return isSending; });
    return { setSending: setSending, ask: ask, hide: hide };
  }

  var COPIED_LABEL_MS = 1500;

  // On refusal a caller can offer a visible selection instead of the hidden text box.
  function copyText(button, text, manualCopy, feedbackSignal) {
    function hiddenCopy() {
      var helper = document.createElement('textarea');
      helper.value = text;
      helper.setAttribute('readonly', '');
      helper.style.position = 'fixed';
      helper.style.opacity = '0';
      document.body.appendChild(helper);
      helper.select();
      document.execCommand('copy');
      helper.remove();
    }
    function showCopied() {
      if (feedbackSignal && feedbackSignal.aborted) return;
      var label = Array.prototype.filter.call(button.childNodes, function (node) {
        return node.nodeType === window.Node.TEXT_NODE && node.textContent.trim();
      })[0];
      if (label) {
        if (!button.hasAttribute('data-copy-label')) {
          button.setAttribute('data-copy-label', label.textContent);
        }
        label.textContent = ' Copied';
        var restoreLabel = function () {
          window.clearTimeout(timer);
          if (feedbackSignal) feedbackSignal.removeEventListener('abort', restoreLabel);
          label.textContent = button.getAttribute('data-copy-label');
        };
        var timer = window.setTimeout(restoreLabel, COPIED_LABEL_MS);
        if (feedbackSignal) feedbackSignal.addEventListener('abort', restoreLabel);
      }
      announce('Copied.');
    }
    var copied = window.navigator.clipboard && window.navigator.clipboard.writeText
      ? window.navigator.clipboard.writeText(text)
      : Promise.reject(new Error('no clipboard'));
    return manualCopy ? copied.then(showCopied, manualCopy) : copied.catch(hiddenCopy).then(showCopied);
  }

  var alertTimers = new WeakMap();

  // Text of a role="alert" element, spoken on every call: emptied first, the
  // sentence comes a moment later (a newer call or '' cancels the one on its way).
  function setAlertText(element, text, code) {
    window.clearTimeout(alertTimers.get(element));
    element.textContent = '';
    if (text) {
      alertTimers.set(element, window.setTimeout(function () {
        setErrorText(element, text, code);
      }, 50));
    }
  }

  // An inline name box. el: box (data-state idle / renaming), form, input, error, save, cancel, renameButton.
  // options: save(id, text) promises the sentence to announce; optional problem(text), onLateError(id, error).
  function wireNameBox(el, options) {
    var renaming = null;          // {id} from start to stop, a new object each time

    function showError(text) {
      el.input.classList.toggle('is-invalid', text !== '');
      el.input.setAttribute('aria-invalid', String(text !== ''));
      setAlertText(el.error, text);
    }

    function start(entry) {
      renaming = { id: entry.id };
      el.input.value = entry.name;
      showError('');
      el.box.setAttribute('data-state', 'renaming');
      el.input.focus();
      el.input.select();
    }

    // isFocusBack: the user ended it, so the focus goes to Rename.
    function stop(isFocusBack) {
      renaming = null;
      el.box.setAttribute('data-state', 'idle');
      if (isFocusBack) {
        el.renameButton.focus();
      }
    }

    function save() {
      var saved = renaming;
      if (saved === null || el.save.disabled) {
        return;
      }
      var problem = options.problem ? options.problem(el.input.value) : '';
      showError(problem);
      if (problem) {
        el.input.focus();
        return;
      }
      setDisabledReason(el.save, 'running', 'Saving the name…');
      options.save(saved.id, el.input.value).then(function (doneText) {
        if (renaming === saved) {
          // A user who went on elsewhere while it was saved stays there.
          stop(document.activeElement === document.body || el.form.contains(document.activeElement));
        }
        webui.announce(doneText);
      }, function (error) {
        if (renaming === saved) {
          showError(error.message);
          // Save lost the focus while it was disabled.
          if (document.activeElement === document.body || document.activeElement === el.save) {
            el.input.focus();
          }
        } else if (options.onLateError) {
          options.onLateError(saved.id, error);
        }
      }).then(function () {
        setDisabledReason(el.save, 'running', null);
      });
    }

    el.form.addEventListener('submit', function (event) {
      event.preventDefault();
      save();
    });
    el.cancel.addEventListener('click', function () {
      stop(true);
    });
    // Escape ends the renaming, not what holds the box.
    el.form.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && !event.isComposing) {
        event.preventDefault();
        stop(true);
      }
    });
    return {
      start: start,
      stop: stop,
      renamingId: function () {
        return renaming && renaming.id;
      }
    };
  }

  // The shared confirm dialog: resolves true when the user presses the accept button,
  // 'other' for the button options.otherLabel adds. A change of the screen answers false.
  function confirmAction(options) {
    var openerElement = document.activeElement || document.body;
    var dialogElement = byId('confirm-dialog');
    var acceptButton = byId('confirm-dialog-accept');
    var otherButton = byId('confirm-dialog-other');
    var dialog = window.bootstrap.Modal.getOrCreateInstance(dialogElement);
    byId('confirm-dialog-title').textContent = options.title || '';
    byId('confirm-dialog-text').textContent = options.text || '';
    acceptButton.textContent = options.acceptLabel || 'Delete';
    byId('confirm-dialog-cancel').textContent = options.cancelLabel || 'Keep';
    otherButton.textContent = options.otherLabel || '';
    otherButton.hidden = !options.otherLabel;
    return new Promise(function (resolve) {
      var answer = false;
      var isShown = false;
      var isScreenChanged = false;
      var isWithdrawn = false;    // by a change of the screen before an answer
      // Bootstrap ignores hide() while the dialog still fades in.
      function onShown() {
        isShown = true;
        // The focus trap of an open side panel takes the focus while the dialog opens.
        if (!dialogElement.contains(document.activeElement)) {
          dialogElement.focus();
        }
        if (answer || isWithdrawn) {
          dialog.hide();
        }
      }
      function onRoute(event) {
        if (event.detail.isScreenChange) {
          isScreenChanged = true;
          isWithdrawn = !answer;
          if (isShown) {
            dialog.hide();
          }
        }
      }
      // Gives the focus back unless the caller moved it.
      function restoreFocus() {
        var focused = document.activeElement;
        if (focused && focused !== document.body && !dialogElement.contains(focused) && focused !== openerElement) {
          return;
        }
        if (openerElement !== document.body && openerElement.getClientRects().length > 0) {
          // Nothing happens while it is disabled: the caller, at work, gives it the focus later.
          openerElement.focus();
        } else if ((isScreenChanged || openerElement !== document.body) &&
            !document.querySelector('[aria-modal="true"]:not([hidden] *), dialog[open]:not([hidden] *)')) {
          document.querySelector('[data-screen]:not([hidden]) h1').focus({ preventScroll: true });
        }
      }
      function answerWith(value) {
        return function () {
          if (isWithdrawn) {
            return;
          }
          answer = value;
          if (isShown) {
            dialog.hide();
          }
        };
      }
      var onAccept = answerWith(true);
      var onOther = answerWith('other');
      function onHidden() {
        acceptButton.removeEventListener('click', onAccept);
        otherButton.removeEventListener('click', onOther);
        dialogElement.removeEventListener('shown.bs.modal', onShown);
        dialogElement.removeEventListener('hidden.bs.modal', onHidden);
        document.removeEventListener('webui:route', onRoute);
        resolve(answer);
        // After the callers' then-handlers, which may focus something else.
        window.setTimeout(restoreFocus, 0);
      }
      acceptButton.addEventListener('click', onAccept);
      otherButton.addEventListener('click', onOther);
      dialogElement.addEventListener('shown.bs.modal', onShown);
      dialogElement.addEventListener('hidden.bs.modal', onHidden);
      document.addEventListener('webui:route', onRoute);
      dialog.show();
    });
  }

  // Opens a screen and calls onShown after webui-shell.js has focused its heading, so onShown may move the focus.
  function openScreen(screenName, onShown) {
    var hash = '#' + screenName;
    if (window.location.hash === hash) {
      onShown();
      return;
    }
    document.addEventListener('webui:route', onShown, { once: true });
    window.location.hash = hash;
  }

  // ---------------------------------------------------------------- phase lines

  // Phase lines every load job writes (uwebuijobs, uwebuioutputs, uwebuichat);
  // a screen puts its own rules before these.
  var DEFAULT_PHASE_LINES = 4;
  var COMMON_PHASE_RULES = [
    // The servers' own plain lines ("Reading the word list") show as they are.
    { pattern: /^((Reading|Preparing) .+)$/, text: '$1' },
    { pattern: /^Unloaded (.+)$/, text: 'Taking $1 out of memory' },
    { pattern: /^Loaded (.+)$/, text: '$1 is ready' },
    { pattern: /^Loading (.+)$/, text: 'Starting' }
  ];

  // The plain lines of a job's phases, one per step, without repeats; lines no
  // rule matches are left out (they show only under Details).
  function plainPhaseLines(phases, screenRules) {
    var rules = (screenRules || []).concat(COMMON_PHASE_RULES);
    var lines = [];
    phases.forEach(function (phase) {
      var plain = rules.filter(function (rule) {
        return rule.pattern.test(phase);
      })[0];
      var text = plain ? phase.replace(plain.pattern, plain.text) : null;
      if (plain && plain.text.indexOf('$1') < 0) {
        text = plain.text;
      }
      if (text && lines[lines.length - 1] !== text) {
        lines.push(text);
      }
    });
    return lines;
  }

  // The last maxLines (default 4) plain lines in phaseLog (done, then running
  // or failed), and every raw line in detailsElement.
  function renderPhaseLog(phaseLog, detailsElement, job, screenRules, maxLines) {
    var phases = job.phases || [];
    var lines = plainPhaseLines(phases, screenRules);
    var lineCount = maxLines || DEFAULT_PHASE_LINES;
    var shownLines = lines.slice(Math.max(0, lines.length - lineCount));
    // The line naming the checkpoint taken out of memory stays first (DESIGN.md).
    if (lines.length > lineCount && /^Unloaded /.test(phases[0] || '')) {
      shownLines = [lines[0]].concat(lines.slice(lines.length - lineCount + 1));
    }
    var isFinished = FINISHED_STATES[job.state] === true;
    while (phaseLog.children.length > shownLines.length) {
      phaseLog.lastElementChild.remove();
    }
    shownLines.forEach(function (line, linePos) {
      var item = phaseLog.children[linePos];
      if (!item) {
        item = document.createElement('li');
        phaseLog.appendChild(item);
      }
      setTextIfChanged(item, line);
      var isLast = linePos === shownLines.length - 1;
      var state = !isLast ? 'done' : (job.state === 'failed' ? 'failed' : (isFinished ? 'done' : 'running'));
      item.setAttribute('data-state', state);
    });
    if (detailsElement) {
      setTextIfChanged(detailsElement, phases.join('\n'));
    }
  }

  webui.renderPhaseLog = renderPhaseLog;

  // localStorage that never throws: private windows may refuse it, and then a
  // choice lasts until reload; getJSON gives null for an absent or broken value.
  webui.storage = {
    get: function (key) {
      try {
        return window.localStorage.getItem(key);
      } catch (storageError) {
        return null;
      }
    },
    getJSON: function (key) {
      try {
        return JSON.parse(window.localStorage.getItem(key) || 'null');
      } catch (storageError) {
        return null;
      }
    },
    set: function (key, text) {
      try {
        window.localStorage.setItem(key, text);
      } catch (storageError) {
        return;
      }
    }
  };

  webui.byId = byId;
  webui.setScreenState = setScreenState;
  webui.cloneTemplate = cloneTemplate;
  webui.cloneTemplateElements = cloneTemplateElements;
  webui.field = field;
  webui.searchWords = searchWords;
  webui.matchesWords = matchesWords;
  webui.bindSearchShortcut = bindSearchShortcut;
  webui.fillFields = fillFields;
  webui.placeRows = placeRows;
  webui.setTextIfChanged = setTextIfChanged;
  webui.setListTexts = setListTexts;
  webui.svgElement = svgElement;
  webui.setErrorText = setErrorText;
  webui.setDisabledReason = setDisabledReason;
  webui.setProgress = setProgress;
  webui.newId = newId;
  webui.announce = announce;
  webui.askBeforeUnload = askBeforeUnload;
  webui.guardUpload = guardUpload;
  webui.copyText = copyText;
  webui.setAlertText = setAlertText;
  webui.wireNameBox = wireNameBox;
  webui.confirm = confirmAction;
  webui.openScreen = openScreen;

  // ---------------------------------------------------------------- connection

  // One failing listener must not stop the others or the polling.
  function callListener(what, listener, args) {
    try {
      listener.apply(null, args);
    } catch (error) {
      window.console.error('webui: a ' + what + ' listener failed', error);
    }
  }

  var LOST_BANNER_TEXT = 'This page lost contact with the program. If the program stopped, start it again. ' +
    'This page reconnects by itself.';
  var RETURN_TEXT = 'Contact is back.';
  var RESTART_TEXT = 'The program was restarted; tasks that were running have ended.';
  var RETURN_LINE_MS = 6000;
  var RETRY_MIN_MS = 400;

  var connection = {
    isLost: false,
    isReturning: false,        // contact is back, GET /api/system has not answered yet
    isRestartUntold: false,    // the return line has not told a restart yet
    retry: null,               // the "Try now" attempt that runs
    listeners: []
  };

  // Hides a connection line; a focus inside it moves to the page's main part.
  function hideConnectionLine(line) {
    var hadFocus = line.contains(document.activeElement);
    line.hidden = true;
    if (hadFocus) {
      // Focusable only now: otherwise every click on an empty spot would focus it.
      var main = byId('app-main');
      main.setAttribute('tabindex', '-1');
      main.addEventListener('blur', function () { main.removeAttribute('tabindex'); }, { once: true });
      main.focus({ preventScroll: true });
    }
  }

  function setRetryStatus(text, isTrying) {
    byId('connection-retry-status').textContent = text;
    // Not the disabled attribute, which would drop the keyboard focus.
    byId('connection-retry').setAttribute('aria-disabled', String(isTrying));
  }

  function tryConnection() {
    if (connection.retry) {
      return;
    }
    var retry = {};
    connection.retry = retry;
    setRetryStatus('Trying…', true);
    var shownLongEnough = new Promise(function (resolve) { window.setTimeout(resolve, RETRY_MIN_MS); });
    refreshSystem().catch(function () {}).then(function () {
      return shownLongEnough;
    }).then(function () {
      // Contact that came back meanwhile has ended this attempt.
      if (connection.retry === retry) {
        connection.retry = null;
        setRetryStatus('Still no answer.', false);
      }
    });
  }

  var returnLine = { isSpoken: false, leftMs: 0, shownAt: 0, timer: null };

  function showReturnLine(isRestart) {
    window.clearTimeout(returnLine.timer);
    returnLine = { isSpoken: false, leftMs: isRestart ? Infinity : RETURN_LINE_MS, shownAt: 0, timer: null };
    byId('connection-return-text').textContent = isRestart ? RESTART_TEXT : RETURN_TEXT;
    byId('connection-return-actions').hidden = !isRestart;
    byId('connection-return').hidden = false;
    updateReturnLine();
  }

  function hideReturnLine() {
    window.clearTimeout(returnLine.timer);
    hideConnectionLine(byId('connection-return'));
  }

  // The line is spoken, and its time runs, only while the tab shows.
  function updateReturnLine() {
    if (byId('connection-return').hidden) {
      return;
    }
    window.clearTimeout(returnLine.timer);
    if (document.hidden) {
      if (returnLine.shownAt) {
        returnLine.leftMs -= Date.now() - returnLine.shownAt;
        returnLine.shownAt = 0;
      }
      return;
    }
    if (!returnLine.isSpoken) {
      returnLine.isSpoken = true;
      // Only now: contact lost again in a hidden tab hides a line nobody has seen.
      connection.isRestartUntold = false;
      announce(byId('connection-return-text').textContent);
    }
    returnLine.shownAt = Date.now();
    if (returnLine.leftMs !== Infinity) {
      returnLine.timer = window.setTimeout(hideReturnLine, returnLine.leftMs);
    }
  }

  // After each GET /api/system, which alone tells a restart from a short break.
  function noteSystemAnswer(isRestart) {
    connection.isRestartUntold = connection.isRestartUntold || isRestart;
    if (connection.isLost) {
      return;
    }
    if (connection.isRestartUntold || connection.isReturning) {
      showReturnLine(connection.isRestartUntold);
    }
    connection.isReturning = false;
  }

  function setConnectionLost(isLost) {
    if (connection.isLost === isLost) {
      return;
    }
    connection.isLost = isLost;
    connection.isReturning = !isLost;
    connection.retry = null;
    setRetryStatus('', false);
    if (isLost) {
      hideReturnLine();
      byId('connection-lost').hidden = false;
      setAlertText(byId('connection-lost-text'), LOST_BANNER_TEXT);
    } else {
      hideConnectionLine(byId('connection-lost'));
    }
    connection.listeners.forEach(function (listener) {
      callListener('connection', listener, [isLost]);
    });
    if (!isLost) {
      jobsStore.refresh();
      refreshSystem();
    }
  }

  webui.callListener = callListener;
  // Screen states that a running load or generation owns; other code leaves them.
  webui.JOB_OWNED_SCREEN_STATES = { loading: true, generating: true };

  webui.connection = {
    isLost: function () {
      return connection.isLost;
    },
    // listener(isLost) runs when the server stops or starts answering again.
    subscribe: function (listener) {
      connection.listeners.push(listener);
    }
  };

  // ---------------------------------------------------------------- API

  // Every failed request rejects with this: status 0 = no answer from the server
  // (isTimeout: none within the time limit, which alone does not mean lost contact);
  // code: the reply's error.code, '' when it has none.
  // details: the reply's whole error object (a feature's own fields, such as Synth's "problems"), or null.
  function ApiError(status, message, isTimeout, code, details) {
    this.name = 'ApiError';
    this.status = status;
    this.message = message;
    this.code = code || '';
    this.details = details || null;
    this.isConnectionError = status === 0;
    this.isTimeout = isTimeout === true;
  }
  ApiError.prototype = Object.create(Error.prototype);
  ApiError.prototype.constructor = ApiError;

  var LOST_CONTACT_MESSAGE = 'This page lost contact with the program. If the program stopped, start it again, then try again.';

  // A server sentence without the exception class some error frames start with.
  function plainServerMessage(text) {
    return String(text || '').replace(/^E[A-Za-z0-9_]*: /, '');
  }

  // options.timeoutMs: abort after it (default 10 s; 0 = never, for a job wait);
  // options.isFile: a good answer resolves as a Blob, not as JSON;
  // options.cache: fetch cache mode (default no-store); options.signal: an
  // AbortSignal of the caller (its abort rejects with isAborted). POST/DELETE send
  // JSON, or a Blob body as its raw bytes (application/octet-stream).
  function request(method, path, body, options) {
    var timeoutMs = options && options.timeoutMs !== undefined ? options.timeoutMs : REQUEST_TIMEOUT_MS;
    var callerSignal = options && options.signal;
    var init = { method: method, headers: { Accept: 'application/json' }, cache: (options && options.cache) || 'no-store' };
    var controller = window.AbortController ? new window.AbortController() : null;
    var timeoutTimer = null;
    var isFileBody = body instanceof window.Blob;
    if (method !== 'GET' && method !== 'HEAD') {
      init.headers['Content-Type'] = isFileBody ? 'application/octet-stream' : 'application/json';
    }
    if (body !== undefined) {
      init.body = isFileBody ? body : JSON.stringify(body);
    }
    if (controller && timeoutMs > 0) {
      init.signal = controller.signal;
      timeoutTimer = window.setTimeout(function () {
        controller.abort();
      }, timeoutMs);
    }
    function onCallerAbort() {
      controller.abort();
    }
    if (controller && callerSignal) {
      init.signal = controller.signal;
      callerSignal.addEventListener('abort', onCallerAbort);
    }
    // The caller's abort is neither lost contact nor a slow answer.
    function abortedError() {
      if (!callerSignal || !callerSignal.aborted) {
        return null;
      }
      var error = new ApiError(0, 'Cancelled.');
      error.isAborted = true;
      return error;
    }
    // A signal aborted already sends nothing.
    var fetched = abortedError() ? Promise.reject(abortedError()) : window.fetch(path, init);
    return fetched.then(function (response) {
      setConnectionLost(false);
      var isFile = response.ok && Boolean(options && options.isFile);
      return (isFile ? response.blob() : response.text()).then(function (text) {
        if (isFile) {
          return text;
        }
        var data = null;
        if (text) {
          try {
            data = JSON.parse(text);
          } catch (parseError) {
            data = null;
          }
        }
        if (!response.ok) {
          var message = data && data.error && data.error.message ? plainServerMessage(data.error.message) : '';
          if (!message) {
            window.console.error('webui: ' + method + ' ' + path + ' answered ' + response.status + ' ' +
              response.statusText, text);
          }
          throw new ApiError(response.status, message || INTERNAL_ERROR_TEXT, false,
            data && data.error && typeof data.error.code === 'string' ? data.error.code : '',
            data && data.error && typeof data.error === 'object' ? data.error : null);
        }
        return data;
      }, function () {
        throw abortedError() || new ApiError(0, 'The answer of the program was cut off. Try again.');
      });
    }, function () {
      if (abortedError()) {
        throw abortedError();
      }
      // A slow answer is not lost contact: the next request that fails to
      // connect shows the banner, the next one that succeeds clears it.
      if (controller && controller.signal.aborted) {
        throw new ApiError(0, 'The program did not answer within ' + Math.round(timeoutMs / 1000) +
          ' seconds. It may be busy; wait a moment, then try again.', true);
      }
      setConnectionLost(true);
      throw new ApiError(0, LOST_CONTACT_MESSAGE);
    }).finally(function () {
      window.clearTimeout(timeoutTimer);
      if (callerSignal) {
        callerSignal.removeEventListener('abort', onCallerAbort);
      }
    });
  }

  webui.ApiError = ApiError;
  webui.api = {
    get: function (path, options) {
      return request('GET', path, undefined, options);
    },
    // A promise of the file as a Blob.
    getFile: function (path, options) {
      return request('GET', path, undefined, Object.assign({ isFile: true }, options));
    },
    post: function (path, body, options) {
      return request('POST', path, body === undefined ? {} : body, options);
    },
    // The file's bytes as the body; the type is always application/octet-stream.
    postFile: function (path, file, options) {
      return request('POST', path, file, options);
    },
    // body: optional JSON body.
    del: function (path, body, options) {
      return request('DELETE', path, body, options);
    },
    plainMessage: plainServerMessage,
    INTERNAL_ERROR_TEXT: INTERNAL_ERROR_TEXT
  };

  // ------------------------------------------------------------ folder uploads

  var CHUNK_TIMEOUT_MS = 150000;   // above the 120 s the server gives one chunk
  // Together longer than the 120 s a dropped chunk can hold the server's one body slot.
  var UPLOAD_RETRY_WAITS_MS = [1000, 2000, 4000, 8000, 15000, 30000, 30000, 30000, 30000, 30000];
  var CANCEL_TRIES_MAX = 4;

  // No answer, or one a proxy, a slow transfer or a busy server gives: the outcome may be unknown.
  // 520 to 524 are Cloudflare's.
  function isUploadRetryable(problem) {
    return [0, 408, 502, 503, 504, 520, 521, 522, 523, 524].indexOf(problem.status) >= 0 || problem.code === 'upload_position' ||
      (problem.status === 429 && problem.code === 'busy');
  }

  webui.isUploadRetryable = isUploadRetryable;
  webui.waitOrAbort = waitOrAbort;

  // Resolves after the time, or at once when the signal aborts.
  function waitOrAbort(milliseconds, signal) {
    return new Promise(function (resolve) {
      function finish() {
        window.clearTimeout(timer);
        signal.removeEventListener('abort', finish);
        resolve();
      }
      var timer = window.setTimeout(finish, milliseconds);
      signal.addEventListener('abort', finish);
      if (signal.aborted) {
        finish();
      }
    });
  }

  // A file changed or removed since it was chosen also fails as lost contact; sending it again cannot help.
  async function requireReadable(file) {
    try {
      await file.slice(0, 1).arrayBuffer();
    } catch (problem) {
      throw new Error('The browser cannot read "' + file.name + '" any more. Choose it again.');
    }
  }

  // Tells the retry, then waits before it.
  function waitForRetry(retryCount, signal, showStatus) {
    showStatus('Lost contact. Trying again (' + retryCount + ' of ' + UPLOAD_RETRY_WAITS_MS.length + ')…');
    return waitOrAbort(UPLOAD_RETRY_WAITS_MS[retryCount - 1], signal);
  }

  // A GUID; window.crypto.randomUUID is missing on a plain-HTTP page of another computer.
  function newUploadId() {
    var digits = Array.from(window.crypto.getRandomValues(new Uint8Array(16)), function (value) {
      return value.toString(16).padStart(2, '0');
    }).join('');
    return digits.replace(/^(.{8})(.{4})(.{4})(.{4})/, '$1-$2-$3-$4-');
  }

  // upload: the unfinished one that error.upload of the server names.
  function confirmDiscard(upload) {
    var minutes = Math.floor(upload.idle_seconds / 60);
    return webui.confirm({
      title: 'Discard the unfinished upload?',
      text: 'The upload of "' + upload.name + '" has not finished: last data ' +
        (minutes < 1 ? 'less than a minute' : minutes + ' min') + ' ago. It may be running in another tab.',
      acceptLabel: 'Discard'
    });
  }

  // Resolves the upload the server opened for body.upload_id, or null once isStopped(). A repeated
  // request gets the same upload. Another unfinished one is discarded if the user agrees.
  async function startFolder(imports, body, signal, isStopped, showStatus) {
    var retryCount = 0;
    var isDiscardAsked = false;
    while (!isStopped()) {
      try {
        return (await webui.api.post(imports, body, { signal: signal, timeoutMs: CHUNK_TIMEOUT_MS })).upload;
      } catch (problem) {
        if (isStopped()) {
          break;
        }
        if (problem.code === 'upload_in_progress' && !isDiscardAsked) {
          isDiscardAsked = true;
          var isAccepted = await confirmDiscard(problem.details.upload);
          if (isStopped()) {
            break;
          }
          if (!isAccepted) {
            throw problem;
          }
          await cancelFolderUpload(imports + '/' + encodeURIComponent(problem.details.upload.id)).catch(function (cancelProblem) {
            // Finished during the question: the server is free, also when the saved entry cannot be read.
            if (cancelProblem.code !== 'upload_finished') {
              throw cancelProblem;
            }
          });
          continue;
        }
        if (!isUploadRetryable(problem) || retryCount === UPLOAD_RETRY_WAITS_MS.length) {
          throw problem;
        }
        retryCount += 1;
        await waitForRetry(retryCount, signal, showStatus);
      }
    }
    return null;
  }

  // Resolves the server's last reply, or null once isStopped(). After a failed chunk it
  // continues from the position the server gives.
  async function sendFolder(target, folder, chunkBytes, signal, isStopped, showStatus) {
    var index = 0;
    var offset = 0;
    var retryCount = 0;
    var isPositionKnown = true;
    while (!isStopped()) {
      try {
        if (!isPositionKnown) {
          var state = await webui.api.get(target, { signal: signal });
          if (state.upload.state === 'finished') {
            return state;
          }
          if (state.upload.index > index || (state.upload.index === index && state.upload.offset > offset)) {
            retryCount = 0;   // the server had accepted the chunk; only its reply was lost
          }
          index = state.upload.index;
          offset = state.upload.offset;
          isPositionKnown = true;
        }
        var file = folder[index];
        if (!retryCount) {
          showStatus('Uploading file ' + (index + 1) + ' of ' + folder.length + ' · ' +
            webui.formatBytes(offset) + ' of ' + webui.formatBytes(file.size));
        }
        var chunk = file.slice(offset, offset + chunkBytes);
        var reply = await webui.api.postFile(target + '?index=' + index + '&offset=' + offset, chunk,
          { signal: signal, timeoutMs: CHUNK_TIMEOUT_MS });
        if (reply.dataset || reply.checkpoint || reply.style) {
          return reply;
        }
        retryCount = 0;
        offset += chunk.size;
        if (offset >= file.size) {
          index += 1;
          offset = 0;
        }
      } catch (problem) {
        if (isStopped()) {
          break;
        }
        if (!isUploadRetryable(problem) || retryCount === UPLOAD_RETRY_WAITS_MS.length) {
          throw problem;
        }
        if (problem.status === 0) {
          await requireReadable(folder[index]);
        }
        if (isStopped()) {
          break;
        }
        isPositionKnown = false;
        retryCount += 1;
        await waitForRetry(retryCount, signal, showStatus);
      }
    }
    return null;
  }

  // A plain DELETE would also remove an upload that has finished.
  function unfinishedOnly(target) {
    return target + '?unfinished=1';
  }

  // Resolves null, or the saved dataset, model or style when the upload had already finished.
  async function cancelFolderUpload(target) {
    for (var tryCount = 1; ; tryCount += 1) {
      try {
        await webui.api.del(unfinishedOnly(target));
        return null;
      } catch (problem) {
        if (problem.code === 'upload_finished') {
          return webui.api.get(target).catch(function () { throw problem; });
        }
        if (problem.code === 'upload_unknown') {
          return null;
        }
        if (!isUploadRetryable(problem) || tryCount === CANCEL_TRIES_MAX) {
          throw problem;
        }
      }
      await new Promise(function (resolve) { window.setTimeout(resolve, UPLOAD_RETRY_WAITS_MS[tryCount - 1]); });
    }
  }

  // Resolves the reply with the new dataset, checkpoint or style, also when Stop came too late; null when stopped.
  webui.uploadFolder = async function (imports, operation, body, folder, status, isCurrent, guard) {
    body.files = folder.map(function (file) { return { name: file.name, size: file.size }; });
    // Known before the first reply, so an upload whose reply is lost can be asked for again and cancelled.
    body.upload_id = newUploadId();
    var target = imports + '/' + body.upload_id;
    operation.controller = new AbortController();
    // A stale upload blocks every other folder upload until the server expires it.
    function cancelOnLeave() {
      operation.cancelled = true;
      operation.controller.abort();
      operation.cleanup = window.fetch(unfinishedOnly(target), {
        method: 'DELETE', keepalive: true, headers: { 'Content-Type': 'application/json' }
      }).catch(function () {});
    }
    function setSending(isSending) {
      if (isCurrent()) {
        guard.setSending(isSending);
      }
    }
    function isStopped() {
      return operation.cancelled || !isCurrent();
    }
    function showStatus(text) {
      status.textContent = text;
    }
    window.addEventListener('pagehide', cancelOnLeave);
    setSending(true);
    var reply = null;
    var failure = null;
    try {
      var upload = await startFolder(imports, body, operation.controller.signal, isStopped, showStatus);
      if (upload) {
        reply = await sendFolder(target, folder, upload.chunk_bytes, operation.controller.signal, isStopped, showStatus);
      }
    } catch (problem) {
      failure = problem;
    }
    window.removeEventListener('pagehide', cancelOnLeave);
    setSending(false);
    if (reply) {
      return reply;
    }
    await operation.cleanup;
    try {
      reply = await cancelFolderUpload(target);
    } catch (cleanupError) {
      // The reason of the failed upload matters more, unless the upload is saved after all.
      if (!failure || cleanupError.code === 'upload_finished') {
        failure = cleanupError;
      }
      if (cleanupError.code !== 'upload_finished') {
        failure.message += ' The server may still hold the unfinished upload; the next upload offers to discard it.';
      }
    }
    if (!reply && failure) {
      throw failure;
    }
    return reply;
  };

  // Stops the upload that webui.uploadFolder runs with this operation.
  webui.cancelUpload = function (operation) {
    operation.cancelled = true;
    if (operation.controller) {
      operation.controller.abort();
    }
  };

  // '' for a file with content whose name ends in extension, else the sentence that refuses it.
  webui.uploadFileProblem = function (file, extension, noun) {
    if (!file) {
      return 'Choose a ' + noun + ' on this computer.';
    }
    if (!file.name.toLowerCase().endsWith(extension)) {
      return '"' + file.name + '" is not a ' + noun + '. Choose a file whose name ends in ' + extension + '.';
    }
    return file.size ? '' : '"' + file.name + '" is empty. Choose another ' + noun + '.';
  };

  // suggest(name) fills a name field with at most 80 characters unless the user has typed one.
  webui.nameSuggestion = function (field) {
    var suggestedName = '';
    return {
      suggest: function (name) {
        if (!field.value || field.value === suggestedName) {
          suggestedName = Array.from(name).slice(0, 80).join('');
          field.value = suggestedName;
        }
      },
      forget: function () {
        suggestedName = '';
      }
    };
  };

  // ---------------------------------------------------------------- jobs store

  var FINISHED_STATES = { done: true, failed: true, cancelled: true };

  function isActiveJob(job) {
    return !FINISHED_STATES[job.state];
  }

  // The design's three row kinds: download, load (freeing memory too), generation.
  function jobDisplayKind(job) {
    if (job.kind === 'dataset_download') {
      return 'download';
    }
    if (job.kind === 'download' || job.kind === 'load') {
      return job.kind;
    }
    return job.kind === 'unload' ? 'load' : 'generation';
  }

  // The screen hash a job belongs to: downloads and freeing memory to Models.
  var SCREEN_HASH_OF_KIND = {
    download: '#checkpoints', unload: '#checkpoints', load: '#chat', chat: '#chat', coder: '#coder',
    speech: '#speak', music: '#music', image: '#image', upscale: '#enlarge', transcript: '#transcribe', translation: '#translate',
    cutout: '#cutout', colorize: '#colorize', blur: '#blur', moving_photo: '#moving-photo', detect: '#detect', erase: '#erase', describe: '#describe', classify: '#classifiers/classify', classify_explanation: '#classifiers/classify',
    video_upscale: '#enlarge/video', video_cutout: '#cutout/video', video_detect: '#detect/video', synth: '#synth-music', synth_sound: '#synth-sound',
    synth_render: '#synth-music', sound_check: '#sound-check', sound_loudness: '#sound-loudness', sound_noise: '#sound-noise', sound_cut: '#sound-cut', sound_effect: '#sound-effect', sound_mix: '#sound-mix', video_subtitle: '#subtitle-video',
    sort_texts: '#sort-texts', text_table: '#text-table', column_prediction: '#predict-column', forecast: '#forecast',
    find_duplicates: '#find-duplicates', match_tables: '#match-tables', stack_tables: '#stack-tables', text_labels: '#label-texts', group_rows: '#group-rows',
    unusual_rows: '#unusual-rows', table_totals: '#table-totals', photo_search: '#find-photos', similar_photos: '#similar-photos', text_search: '#search-texts', animated_gif: '#animated-gif'
  };

  function datasetHash(kind, id) {
    return '#datasets' + (kind === 'all' && !id ? '' : '/' + kind) + (id ? '/' + encodeURIComponent(id) : '');
  }

  function jobDatasetId(job) {
    var result = job.result || {};
    return (result.dataset && result.dataset.id) || result.import_id || result.catalogue_id;
  }

  // The dataset a job left: a stopped or failed download may have kept its pictures.
  function savedDatasetId(job) {
    return (job.state === 'done' || (job.result && job.result.kept)) && jobDatasetId(job);
  }

  webui.datasetHash = datasetHash;
  webui.savedDatasetId = savedDatasetId;
  webui.datasetTransformHash = function (id, width, height) {
    return datasetHash('image', id) + '/transform' + (width && height ? '/' + width + '/' + height : '');
  };
  webui.jobDatasetId = jobDatasetId;

  // Dataset jobs that left a dataset open its row. A transform also knows its source, a check its dataset.
  function jobScreenHash(job) {
    var downloadHash = job.kind === 'download' && webui.checkpoints ? webui.checkpoints.downloadJobHash(job) : null;
    if (job.kind === 'training' && job.result && job.result.dataset) {
      return '#classifiers/train/' + encodeURIComponent(job.result.dataset.id) + '/' + job.id;
    }
    if ((job.kind === 'classify' || job.kind === 'classify_explanation') && job.result && job.result.checkpoint) {
      return '#classifiers/classify/' + encodeURIComponent(job.result.checkpoint.id);
    }
    if (job.kind === 'dataset_download') {
      var isImage = job.result && (job.result.source || job.result.dataset);
      return datasetHash(isImage ? 'image' : 'all', savedDatasetId(job));
    }
    if (job.kind === 'dataset_transform') {
      return datasetHash('image', jobDatasetId(job) || (job.result && job.result.source_id));
    }
    if (job.kind === 'classifier_check') {
      return datasetHash('image', job.result && job.result.dataset_id);
    }
    return downloadHash || SCREEN_HASH_OF_KIND[job.kind] || '#home';
  }

  // Kinds whose screen opens one result by its address, "#image/<output id>". Not classify:
  // #classifiers/classify/<id> names a model.
  var RESULT_ADDRESS_KINDS = {
    speech: true, music: true, synth_sound: true, image: true, upscale: true, cutout: true,
    colorize: true, blur: true, moving_photo: true, detect: true, erase: true, describe: true, video_upscale: true, video_cutout: true,
    video_detect: true, transcript: true, translation: true, sound_check: true, sound_loudness: true, sound_noise: true, sound_cut: true, sound_effect: true, sound_mix: true, video_subtitle: true,
    sort_texts: true, text_table: true, column_prediction: true, forecast: true, find_duplicates: true, match_tables: true,
    stack_tables: true, text_labels: true, group_rows: true, unusual_rows: true, table_totals: true, photo_search: true, similar_photos: true, text_search: true,
    animated_gif: true
  };

  // The address of an output on its screen; without outputId the screen's own. Ids need no encoding.
  function outputHash(kind, outputId) {
    return SCREEN_HASH_OF_KIND[kind] + (outputId ? '/' + outputId : '');
  }

  // The output id in the page's address when it opens a result of this kind, else ''.
  function outputIdOfHash(kind) {
    var shownHash = window.location.hash;
    var isResultAddress = RESULT_ADDRESS_KINDS[kind] && isAtOrBelowHash(shownHash, outputHash(kind)) &&
      !isOnScreenBelow(shownHash, outputHash(kind));
    return isResultAddress ? shownHash.slice(outputHash(kind).length + 1) : '';
  }

  // Where a job's Activity title leads: its result once there is one, else its screen. A stopped or failed job may have one.
  function jobLinkHash(job) {
    var output = !isActiveJob(job) && job.result && job.result.output;
    return output && RESULT_ADDRESS_KINDS[job.kind] ? outputHash(job.kind, output.id) : jobScreenHash(job);
  }

  // "Stop" for generation and load, "Cancel download" for downloads.
  function jobStopLabel(job) {
    return jobDisplayKind(job) === 'download' ? 'Cancel download' : 'Stop';
  }

  // Why a pressed Stop did not end the task; job may be null.
  function jobStopErrorText(job, reason) {
    return (job && jobDisplayKind(job) === 'download' ? 'The download was not cancelled. '
      : 'The task was not stopped. ') + reason;
  }

  // Kinds whose tasks keep their Activity row but are never announced or counted:
  // the studio renders at every edit, so one sentence per render would be noise.
  var SILENT_JOB_KINDS = { synth_render: true };

  // An end worth telling: a failure or a result. A model load or unload that
  // worked is only a step, and a cancelled job is no news.
  function isCountedEnd(job) {
    var isMemoryStep = job.kind === 'load' || job.kind === 'unload';
    return !SILENT_JOB_KINDS[job.kind] && (job.state === 'failed' || (job.state === 'done' && !isMemoryStep));
  }

  function isAtOrBelowHash(hash, parentHash) {
    return hash === parentHash || hash.indexOf(parentHash + '/') === 0;
  }

  // True when shownHash is on another screen whose address lies below screenHash: #enlarge/video, below #enlarge.
  function isOnScreenBelow(shownHash, screenHash) {
    return Object.keys(SCREEN_HASH_OF_KIND).some(function (kind) {
      var otherHash = SCREEN_HASH_OF_KIND[kind];
      return otherHash.indexOf(screenHash + '/') === 0 && isAtOrBelowHash(shownHash, otherHash);
    });
  }

  // True while the open screen is the job's own; Home only stands in for kinds without a screen.
  function isJobScreenShown(job) {
    var shownHash = window.location.hash;
    var jobHash = jobScreenHash(job);
    var isModelListRead = !webui.checkpoints || webui.checkpoints.reply !== null;
    if (jobHash === '#home' || !isAtOrBelowHash(shownHash, jobHash) || (job.kind === 'download' && !isModelListRead)) {
      return false;
    }
    return !isOnScreenBelow(shownHash, jobHash);
  }

  // {started_ms, seen: [job ids], cleared: [job ids]} of one run of the server.
  var ACTIVITY_KEY = 'webui.activity.v1';
  var serverStartedMs = null;   // of the last GET /api/system

  var jobsStore = {
    jobs: [],                 // newest first, as GET /api/jobs sends them
    clockOffsetMs: 0,         // server time minus browser time
    hasLoaded: false,
    clearedIds: {},
    seenIds: {},              // finished jobs the user has seen
    newIds: {},               // seen in the open jobs panel: marked "New" until it closes
    hasActivity: false,       // seenIds and clearedIds hold what this browser stored
    followedIds: {},          // jobs a screen follows and announces itself
    stopErrors: {},           // job id -> why its last Stop failed, while the job goes on
    listeners: [],
    pollTimer: null,
    isFetching: false,

    serverNow: function () {
      return Date.now() + this.clockOffsetMs;
    },

    find: function (jobId) {
      for (var jobPos = 0; jobPos < this.jobs.length; jobPos++) {
        if (this.jobs[jobPos].id === jobId) {
          return this.jobs[jobPos];
        }
      }
      return null;
    },

    // Running jobs (compute lane first), then queued jobs in the order they will start.
    active: function () {
      var activeJobs = this.jobs.filter(isActiveJob);
      return activeJobs.filter(function (job) {
        return job.state === 'running';
      }).sort(function (jobA, jobB) {
        return (jobA.lane === 'compute' ? 0 : 1) - (jobB.lane === 'compute' ? 0 : 1);
      }).concat(activeJobs.filter(function (job) {
        return job.state === 'queued';
      }).reverse());
    },

    // Finished jobs the user has not cleared from the panel, last finished first.
    recent: function () {
      var store = this;
      return this.jobs.filter(function (job) {
        return !isActiveJob(job) && !store.clearedIds[job.id];
      }).sort(function (jobA, jobB) {
        return (jobB.finished_ms || 0) - (jobA.finished_ms || 0);
      });
    },

    clearRecent: function () {
      var store = this;
      this.jobs.forEach(function (job) {
        if (!isActiveJob(job)) {
          store.clearedIds[job.id] = true;
        }
      });
      this.saveActivity();
      this.notify([]);
    },

    // Finished jobs that count and that the user has not seen.
    unseen: function () {
      var store = this;
      return !this.hasActivity ? [] : this.recent().filter(function (job) {
        return isCountedEnd(job) && !store.seenIds[job.id];
      });
    },

    markSeen: function (jobs) {
      var store = this;
      if (jobs.length === 0) {
        return;
      }
      jobs.forEach(function (job) {
        store.seenIds[job.id] = true;
      });
      this.saveActivity();
    },

    // Adds the stored ids of this server run; false when none are stored.
    mergeStoredActivity: function () {
      var stored = webui.storage.getJSON(ACTIVITY_KEY);
      if (!stored || stored.started_ms !== serverStartedMs ||
          !Array.isArray(stored.seen) || !Array.isArray(stored.cleared)) {
        return false;
      }
      var store = this;
      stored.seen.forEach(function (jobId) { store.seenIds[jobId] = true; });
      stored.cleared.forEach(function (jobId) { store.clearedIds[jobId] = true; });
      return true;
    },

    // Once both the server's start time and its jobs are known. A browser new to
    // this server run takes the jobs already finished as seen.
    loadActivity: function () {
      var store = this;
      if (this.hasActivity || serverStartedMs === null || !this.hasLoaded) {
        return;
      }
      this.hasActivity = true;
      if (!this.mergeStoredActivity()) {
        this.jobs.forEach(function (job) {
          if (!isActiveJob(job)) {
            store.seenIds[job.id] = true;
          }
        });
        this.writeActivity();
      }
    },

    // Keeps what other tabs stored; a tab that missed a server restart writes nothing.
    saveActivity: function () {
      var stored = webui.storage.getJSON(ACTIVITY_KEY);
      if (!this.hasActivity || (stored && stored.started_ms > serverStartedMs)) {
        return;
      }
      this.mergeStoredActivity();
      this.writeActivity();
    },

    // Leaves out ids the server no longer lists; newer ids come from a tab with a newer list.
    writeActivity: function () {
      var store = this;
      var newestId = this.jobs.length > 0 ? this.jobs[0].id : 0;
      function keptIds(ids) {
        return Object.keys(ids).map(Number).filter(function (jobId) {
          return jobId > newestId || store.find(jobId) !== null;
        });
      }
      webui.storage.set(ACTIVITY_KEY, JSON.stringify({
        started_ms: serverStartedMs, seen: keptIds(this.seenIds), cleared: keptIds(this.clearedIds)
      }));
    },

    // listener(store, changes) after every update; changes lists {job, from} state changes.
    subscribe: function (listener) {
      var store = this;
      this.listeners.push(listener);
      if (this.hasLoaded) {
        callListener('jobs', listener, [this, []]);
      }
      return function () {
        store.listeners = store.listeners.filter(function (other) {
          return other !== listener;
        });
      };
    },

    notify: function (changes) {
      var store = this;
      this.listeners.forEach(function (listener) {
        callListener('jobs', listener, [store, changes]);
      });
    },

    update: function (reply) {
      var store = this;
      var previous = {};
      var changes = [];
      this.jobs.forEach(function (job) {
        previous[job.id] = job.state;
      });
      this.clockOffsetMs = reply.now_ms - Date.now();
      this.jobs = reply.jobs;
      if (this.hasLoaded) {
        this.jobs.forEach(function (job) {
          if (previous[job.id] !== job.state) {
            changes.push({ job: job, from: previous[job.id] || null });
          }
        });
      }
      this.jobs.forEach(function (job) {
        if (!isActiveJob(job) || job.cancel_requested) {
          delete store.stopErrors[job.id];
        }
      });
      this.hasLoaded = true;
      this.loadActivity();
      store.notify(changes);
    },

    refresh: function () {
      var store = this;
      if (this.isFetching) {
        return Promise.resolve(this);
      }
      this.isFetching = true;
      return webui.api.get('/api/jobs').then(function (reply) {
        store.update(reply);
        return store;
      }).finally(function () {
        store.isFetching = false;
        store.schedulePoll();
      });
    },

    // About once a second while a job is queued or running, every few seconds otherwise.
    // While the tab is hidden: slowly, and only while a job is queued or running.
    schedulePoll: function () {
      var store = this;
      var delay = connection.isLost ? JOB_POLL_OFFLINE_MS
        : (this.active().length > 0 ? JOB_POLL_ACTIVE_MS : JOB_POLL_IDLE_MS);
      window.clearTimeout(this.pollTimer);
      if (document.hidden) {
        if (this.active().length > 0) {
          this.pollTimer = window.setTimeout(function () { store.refreshHidden(); }, JOB_POLL_HIDDEN_MS);
        }
        return;
      }
      this.pollTimer = window.setTimeout(function () {
        store.refresh().catch(function () {});
      }, delay);
    },

    // The regular GET /api/system is off in a hidden tab, so read it first: a
    // restarted program is noticed before its jobs are read.
    refreshHidden: function () {
      var store = this;
      refreshSystem().then(function () {
        return store.refresh();
      }).catch(function () {
        store.schedulePoll();
      });
    },

    // A screen that shows this job and announces its end: the jobs panel's
    // announcement leaves it out.
    follow: function (jobId) {
      this.followedIds[jobId] = true;
    },

    // The screen no longer shows the job: the jobs panel announces it again.
    unfollow: function (jobId) {
      delete this.followedIds[jobId];
    },

    // Forgets every job: the program restarted and does not know them.
    reset: function () {
      this.jobs = [];
      this.clearedIds = {};
      this.seenIds = {};
      this.newIds = {};
      this.hasActivity = false;
      this.followedIds = {};
      this.stopErrors = {};
      changesWhileHidden = [];
      this.hasLoaded = false;
      this.notify([]);
    },

    // Rejects only when the server did not take the Stop; a job that already ended counts as stopped.
    cancel: function (jobId) {
      var store = this;
      var startedMs = serverStartedMs;
      this.setStopError(jobId, '');
      return webui.api.post('/api/jobs/' + jobId + '/cancel').catch(function (error) {
        if (error.status !== 409) {
          // A restarted program does not know the job; its screens say so.
          if (serverStartedMs === startedMs) {
            store.setStopError(jobId, error.message);
          }
          throw error;
        }
      }).then(function () {
        return store.refresh().catch(function () {
          return store;
        });
      });
    },

    // An empty reason removes the last one. A job that ended or is stopping takes none.
    setStopError: function (jobId, reason) {
      var job = this.find(jobId);
      if (reason && !(job && (!isActiveJob(job) || job.cancel_requested))) {
        this.stopErrors[jobId] = reason;
        this.notify([]);
      } else if (this.stopErrors[jobId]) {
        delete this.stopErrors[jobId];
        this.notify([]);
      }
    }
  };

  // Polls GET /api/jobs/<id>: handlers.onUpdate(job) while active, onFinish(job) once,
  // onError(error) on a real failure (404; RESTART_TEXT after a restart); lost contact keeps polling. options.isPolledWhileHidden. {stop, pollNow}.
  function watchJob(jobId, handlers, options) {
    var isPolledWhileHidden = Boolean(options && options.isPolledWhileHidden);
    var timer = null;
    var isStopped = false;
    var isPolling = false;
    var wasOffline = false;
    var startedMs = serverStartedMs;

    function schedule(delayMs) {
      window.clearTimeout(timer);
      timer = isStopped || (document.hidden && !isPolledWhileHidden) ? null : window.setTimeout(poll, delayMs);
    }

    // Back from lost contact: GET /api/system first, so a restarted program
    // is noticed before the id is asked.
    function poll() {
      timer = null;
      if (isStopped || isPolling) {
        return;
      }
      isPolling = true;
      var ready = wasOffline ? refreshSystem().catch(function () {}) : Promise.resolve();
      wasOffline = false;
      ready.then(function () {
        if (isStopped) {
          isPolling = false;
          return null;
        }
        return webui.api.get('/api/jobs/' + jobId).then(onReply, onFailure);
      });
    }

    function onReply(reply) {
      isPolling = false;
      if (isStopped) {
        return;
      }
      if (isActiveJob(reply.job)) {
        handlers.onUpdate(reply.job);
        schedule(JOB_WATCH_MS);
      } else {
        isStopped = true;
        handlers.onFinish(reply.job);
      }
    }

    function onFailure(error) {
      if (error.status === 404 && !isStopped) {
        refreshSystem({ afterPending: true }).catch(function () {}).then(function () {
          var isRestarted = startedMs !== null && startedMs !== serverStartedMs;
          fail(isRestarted ? new ApiError(404, RESTART_TEXT) : error);
        });
        return;
      }
      isPolling = false;
      if (isStopped) {
        return;
      }
      if (error.isConnectionError) {
        wasOffline = !error.isTimeout;
        schedule(JOB_POLL_OFFLINE_MS);
      } else {
        fail(error);
      }
    }

    // Silent when a screen's webui:server-restart handler stopped the watch.
    function fail(error) {
      isPolling = false;
      if (!isStopped) {
        isStopped = true;
        handlers.onError(error);
      }
    }

    function onVisibility() {
      if (!document.hidden && timer === null) {
        poll();
      }
    }

    document.addEventListener('visibilitychange', onVisibility);
    poll();
    return {
      stop: function () {
        isStopped = true;
        window.clearTimeout(timer);
        document.removeEventListener('visibilitychange', onVisibility);
      },
      pollNow: function () {
        if (!isStopped) {
          window.clearTimeout(timer);
          poll();
        }
      }
    };
  }

  webui.jobs = jobsStore;
  webui.watchJob = watchJob;
  webui.RESTART_TEXT = RESTART_TEXT;
  webui.jobDisplayKind = jobDisplayKind;
  webui.jobStopErrorText = jobStopErrorText;
  webui.jobScreenHash = jobScreenHash;
  webui.jobLinkHash = jobLinkHash;
  webui.outputHash = outputHash;
  webui.outputIdOfHash = outputIdOfHash;
  webui.isActiveJob = isActiveJob;

  // "42%", "Step 12 of 28", the job's detail ("96 tokens"), or for a queued job what it waits for.
  function jobProgressText(job) {
    if (job.state === 'queued') {
      var runningJob = jobsStore.jobs.filter(function (other) {
        return other.state === 'running' && other.lane === job.lane;
      })[0];
      if (!runningJob) {
        return 'Starts soon';
      }
      var etaText = jobEtaText(runningJob);
      return 'Starts after ' + runningJob.title + (etaText ? ' (' + etaText + ')' : '');
    }
    if (job.kind === 'dataset_transform' && job.result) {
      var result = job.result;
      if (job.state === 'running' && job.detail) {
        return [job.detail, result.backend].filter(Boolean).join(' · ');
      }
      var pictures = result.pictures_saved + ' of ' + result.pictures_planned + ' pictures';
      return [pictures, result.checkpoint && result.checkpoint.name, result.backend].filter(Boolean).join(' · ');
    }
    if (job.state === 'running' || job.state === 'failed') {
      // Their steps are pictures, frames, texts or training rounds: "Picture 12 of 340".
      if ((job.kind === 'classifier_check' || job.kind === 'sort_texts' || job.kind === 'text_table' ||
          job.kind === 'column_prediction' || job.kind === 'forecast' || job.kind === 'find_duplicates' || job.kind === 'match_tables' ||
          job.kind === 'stack_tables' || job.kind === 'text_labels' || job.kind === 'group_rows' || job.kind === 'unusual_rows' || job.kind === 'table_totals' ||
          job.kind === 'similar_photos' || job.kind === 'text_search' || job.kind === 'photo_search' || job.kind === 'animated_gif' ||
          job.kind === 'moving_photo') && job.detail) {
        return job.detail;
      }
      // A training's steps are the batches of the epoch its detail names ("Epoch 2 of 5").
      if (job.kind === 'training' && job.step_count > 0 && job.detail) {
        return job.detail + ', batch ' + job.step + ' of ' + job.step_count;
      }
      if (job.step_count > 0) {
        return 'Step ' + job.step + ' of ' + job.step_count;
      }
      if (job.fraction !== null) {
        return formatPercent(job.fraction);
      }
      return job.detail || '';
    }
    return '';
  }

  function jobElapsedMs(job) {
    if (!job.started_ms) {
      return 0;
    }
    return (job.finished_ms || jobsStore.serverNow()) - job.started_ms;
  }

  function jobElapsedText(job) {
    if (!job.started_ms) {
      return '';
    }
    if (job.state === 'running') {
      return formatClock(jobElapsedMs(job));
    }
    if (job.state === 'done') {
      return 'took ' + formatClock(jobElapsedMs(job));
    }
    return 'after ' + formatClock(jobElapsedMs(job));
  }

  // The server's estimate when it sends one (downloads), else from the elapsed time.
  function jobEtaText(job) {
    // These trainings mostly end long before their last round.
    if (job.state !== 'running' || job.kind === 'column_prediction' || job.kind === 'forecast' || job.kind === 'text_labels') {
      return '';
    }
    if (job.eta_seconds !== null && job.eta_seconds !== undefined) {
      return formatEta(job.eta_seconds);
    }
    // A generation job counts from its generating stage, not from its load.
    var generatingStartMs = job.result && job.result.generating_started_ms;
    var elapsedMs = generatingStartMs
      ? jobsStore.serverNow() - generatingStartMs
      : jobElapsedMs(job);
    return formatEta(estimateSecondsLeft(elapsedMs, job.fraction));
  }

  webui.jobProgressText = jobProgressText;
  webui.jobElapsedText = jobElapsedText;
  webui.jobEtaText = jobEtaText;

  // ---------------------------------------------------------------- job indicator

  // The running generation or load job, otherwise a running download, otherwise the next queued job.
  function indicatorJob(activeJobs) {
    var computeJob = activeJobs.filter(function (job) {
      return job.state === 'running' && job.lane === 'compute';
    })[0];
    return computeJob || activeJobs[0] || null;
  }

  var shownIndicatorJobId = null;

  // "1 failed, 2 finished"; '' without unseen jobs.
  function unseenText(failedCount, finishedCount) {
    return [failedCount > 0 ? failedCount + ' failed' : '', finishedCount > 0 ? finishedCount + ' finished' : '']
      .filter(Boolean).join(', ');
  }

  // The aria-label says it all ("Activity: Download MusicGen Small, 42%"); the
  // visible text is shortened by the CSS on narrow screens.
  function renderJobIndicator(store) {
    var activeJobs = store.active();
    var shownJob = indicatorJob(activeJobs);
    var indicator = byId('job-indicator');
    var countElement = byId('job-indicator-count');
    var cancelButton = byId('job-indicator-cancel');
    indicator.setAttribute('data-state', shownJob ? 'running' : 'idle');
    shownIndicatorJobId = shownJob ? shownJob.id : null;
    countElement.textContent = activeJobs.length >= 2 ? String(activeJobs.length) : '';
    var unseenJobs = store.unseen();
    var failedCount = unseenJobs.filter(function (job) { return job.state === 'failed'; }).length;
    var idleText = unseenText(failedCount, unseenJobs.length - failedCount);
    indicator.setAttribute('data-unseen', failedCount > 0 ? 'failed' : (idleText ? 'finished' : 'none'));
    setTextIfChanged(byId('job-indicator-idle'), idleText || 'Activity');
    if (!shownJob) {
      byId('job-indicator-title').textContent = '';
      byId('job-indicator-progress').textContent = '';
      indicator.setAttribute('aria-label', 'Activity: nothing is running' +
        (idleText ? '; ' + idleText + ' since you last looked' : ''));
      cancelButton.setAttribute('aria-label', 'Stop');
      cancelButton.title = 'Stop';
      return;
    }
    var progressText = shownJob.state === 'queued' ? 'Waiting' : jobProgressText(shownJob);
    byId('job-indicator-title').textContent = shownJob.title;
    byId('job-indicator-progress').textContent = progressText;
    indicator.setAttribute('aria-label', 'Activity: ' + shownJob.title + (progressText ? ', ' + progressText : '') +
      (activeJobs.length >= 2 ? '; ' + activeJobs.length + ' tasks running or waiting' : ''));
    setProgress(byId('job-indicator-bar'), shownJob.state === 'queued' ? null : shownJob.fraction);
    var stopLabel = jobStopLabel(shownJob) + ' ' + shownJob.title;
    cancelButton.setAttribute('aria-label', stopLabel);
    cancelButton.title = stopLabel;
  }

  // ---------------------------------------------------------------- tab title

  var APP_TITLE = 'CAI Neural API';
  // The last {job, from} change of each job since the tab was hidden, for its
  // title and for the announcement made once the tab shows.
  var changesWhileHidden = [];

  function holdChanges(changes) {
    changesWhileHidden = changesWhileHidden.filter(function (held) {
      return !changes.some(function (change) { return change.job.id === held.job.id; });
    }).concat(changes);
  }

  // The job that ended while the tab was hidden: the last failed one, else the last done one.
  function endedWhileHidden() {
    var endedJobs = changesWhileHidden.map(function (change) {
      return change.job;
    }).filter(isCountedEnd).sort(function (jobA, jobB) {
      return (jobB.finished_ms || 0) - (jobA.finished_ms || 0);
    });
    return endedJobs.filter(function (job) { return job.state === 'failed'; })[0] || endedJobs[0] || null;
  }

  function jobTitleWord(job) {
    if (!isActiveJob(job)) {
      return job.state === 'failed' ? 'Failed' : 'Done';
    }
    if (job.state === 'queued') {
      return 'Waiting';
    }
    return job.fraction === null || job.fraction === undefined ? 'Working' : formatPercent(job.fraction);
  }

  // The only writer of document.title: "42% · Image · CAI Neural API" names the
  // job's screen; without a job to tell about, "Chat · CAI Neural API" the open one.
  function renderTitle() {
    var job = indicatorJob(jobsStore.active().filter(function (activeJob) {
      return !SILENT_JOB_KINDS[activeJob.kind];
    })) || endedWhileHidden();
    var screen = document.querySelector(job
      ? '[data-screen="' + jobScreenHash(job).slice(1).split('/')[0] + '"]'
      : '[data-screen]:not([hidden])');
    document.title = (job ? [jobTitleWord(job)] : []).concat(screen.dataset.screenTitle, APP_TITLE).join(' · ');
  }

  // ---------------------------------------------------------------- jobs panel

  var jobRows = {};
  var isJobsPanelOpen = false;

  // Bootstrap gives the focus back to the opener once the panel is hidden; this keeps
  // the focus the link's screen gave meanwhile (its heading or a detail pane).
  function keepFocusAfterHide(panelElement) {
    var focused = null;
    function remember(event) {
      if (!panelElement.contains(event.target)) {
        focused = event.target;
      }
    }
    document.addEventListener('focusin', remember);
    document.addEventListener('hidden.bs.offcanvas', function () {
      document.removeEventListener('focusin', remember);
    }, { capture: true, once: true });
    panelElement.addEventListener('hidden.bs.offcanvas', function () {
      if (focused && focused.isConnected && document.activeElement !== focused) {
        focused.focus({ preventScroll: true });
      }
    }, { once: true });
  }

  // A side panel closed while it opens (a double click, Escape) closes once it is open: Bootstrap would
  // otherwise leave its focus trap on, and the panel would not take the focus the next time.
  function guardOpeningPanel(panel) {
    var opener = null;
    function hide() {
      window.bootstrap.Offcanvas.getOrCreateInstance(panel).hide();
    }
    function onOpenerKey(event) {
      if (event.key === 'Escape') {
        hide();
      }
    }
    panel.addEventListener('hide.bs.offcanvas', function (event) {
      if (panel.classList.contains('showing')) {
        event.preventDefault();
        // A link that also changes the screen: the open panel takes the focus from the new heading.
        keepFocusAfterHide(panel);
        panel.addEventListener('shown.bs.offcanvas', hide, { once: true });
      }
    });
    // The opener keeps the focus until the panel is open, so the panel misses an early Escape.
    panel.addEventListener('show.bs.offcanvas', function (event) {
      opener = event.relatedTarget;
      if (opener) {
        opener.addEventListener('keydown', onOpenerKey);
      }
    });
    panel.addEventListener('shown.bs.offcanvas', function () {
      if (opener) {
        opener.removeEventListener('keydown', onOpenerKey);
      }
    });
  }

  webui.guardOpeningPanel = guardOpeningPanel;

  // Before an address is opened from Activity or a notification.
  function closeActivity() {
    if (isJobsPanelOpen) {
      keepFocusAfterHide(byId('jobs-panel'));
      window.bootstrap.Offcanvas.getInstance(byId('jobs-panel')).hide();
    }
  }

  webui.closeActivity = closeActivity;

  // ---------------------------------------------------------------- "All screens" panel

  var isScreensPanelClosing = false;

  // Closes the panel and gives the focus to the shown screen's h1. An opening panel is
  // closed once it is open: Bootstrap would otherwise turn its focus trap on afterwards.
  function closeScreensPanel() {
    var panel = byId('screens-panel');
    function close() {
      keepFocusAfterHide(panel);
      window.bootstrap.Offcanvas.getInstance(panel).hide();
      document.querySelector('[data-screen]:not([hidden]) h1').focus({ preventScroll: true });
    }
    if (isScreensPanelClosing) {
      return;
    }
    if (panel.classList.contains('showing')) {
      isScreensPanelClosing = true;
      panel.addEventListener('shown.bs.offcanvas', close, { once: true });
    } else if (panel.classList.contains('show')) {
      isScreensPanelClosing = true;
      close();
    }
  }

  function startScreensPanel() {
    var panel = byId('screens-panel');
    guardOpeningPanel(panel);
    panel.addEventListener('hidden.bs.offcanvas', function () {
      isScreensPanelClosing = false;
    });
    document.addEventListener('webui:route', closeScreensPanel);
    // The address already open changes nothing, so no webui:route follows.
    byId('screens-list').addEventListener('click', function (event) {
      var link = event.target.closest('a');
      if (link && link.hash === window.location.hash) {
        closeScreensPanel();
      }
    });
    window.matchMedia('(min-width: 992px)').addEventListener('change', closeScreensPanel);
  }

  // Announces why the Stop of a job failed; false when the job ended or is stopping after all.
  function announceStopError(jobId) {
    if (!jobsStore.stopErrors[jobId]) {
      return false;
    }
    announce(jobStopErrorText(jobsStore.find(jobId), jobsStore.stopErrors[jobId]));
    return true;
  }

  // Stop in the top bar has no room for a reason: Activity opens and shows it, unless a dialog is open.
  function stopIndicatorJob() {
    var jobId = shownIndicatorJobId;
    if (jobId === null) {
      return;
    }
    jobsStore.cancel(jobId).catch(function () {
      if (announceStopError(jobId) && !document.querySelector('.modal.show, .offcanvas.show, dialog[open]')) {
        byId('job-indicator').click();
      }
    });
  }

  function createJobRow(job) {
    var row = cloneTemplate('tpl-job-row');
    row.setAttribute('data-job-id', String(job.id));
    row.setAttribute('data-kind', jobDisplayKind(job));
    row.addEventListener('click', function (event) {
      if (event.target.closest('a')) {
        closeActivity();
      }
    });
    var cancelButton = row.querySelector('[data-action="cancel"]');
    cancelButton.textContent = jobStopLabel(job);
    cancelButton.setAttribute('aria-label', jobStopLabel(job) + ' ' + job.title);
    cancelButton.addEventListener('click', function () {
      var hadFocus = document.activeElement === cancelButton;
      cancelButton.disabled = true;
      jobsStore.cancel(job.id).then(function () {
        cancelButton.disabled = false;
      }, function () {
        cancelButton.disabled = false;
        if (hadFocus && [document.body, byId('jobs-panel')].indexOf(document.activeElement) >= 0) {
          cancelButton.focus({ preventScroll: true });
        }
        announceStopError(job.id);
      });
    });
    return row;
  }

  function updateJobRow(row, job) {
    row.setAttribute('data-state', job.state);
    var titleLink = field(row, 'title');
    if (titleLink.getAttribute('href') !== jobLinkHash(job)) {
      titleLink.setAttribute('href', jobLinkHash(job));
    }
    fillFields(row, {
      title: job.title,
      'new-mark': jobsStore.newIds[job.id] ? 'New' : '',
      'progress-text': jobProgressText(job),
      elapsed: jobElapsedText(job),
      eta: jobEtaText(job),
      error: job.state === 'failed' ? job.error : '',
      'stop-error': jobsStore.stopErrors[job.id] ? jobStopErrorText(job, jobsStore.stopErrors[job.id]) : '',
      'cancelled-text': jobCancelledText(job)
    });
    setProgress(field(row, 'progress'), job.fraction);
  }

  // Puts the rows of jobs into list in the given order, creating and updating them.
  function placeJobRows(list, jobs, keptIds) {
    placeRows(list, jobs.map(function (job) {
      var row = jobRows[job.id];
      if (!row) {
        row = createJobRow(job);
        jobRows[job.id] = row;
      }
      updateJobRow(row, job);
      keptIds[job.id] = true;
      return row;
    }));
  }

  function renderJobsPanel(store) {
    var keptIds = {};
    var activeJobs = store.active();
    placeJobRows(byId('jobs-active-list'), activeJobs, keptIds);
    placeJobRows(byId('jobs-recent-list'), store.recent(), keptIds);
    Object.keys(jobRows).forEach(function (jobId) {
      if (!keptIds[jobId]) {
        jobRows[jobId].remove();
        delete jobRows[jobId];
      }
    });
    byId('jobs-active-empty').hidden = activeJobs.length > 0;
    byId('jobs-clear-recent').hidden = store.recent().length === 0;
  }

  // Marks the jobs in view as seen (nobody looks at a hidden tab), then draws, the tab title too.
  function renderActivity() {
    if (!document.hidden) {
      var jobsInView = jobsStore.unseen().filter(function (job) {
        var isOnItsScreen = isJobScreenShown(job);
        if (isJobsPanelOpen && !isOnItsScreen) {
          jobsStore.newIds[job.id] = true;
        }
        return isJobsPanelOpen || isOnItsScreen;
      });
      jobsStore.markSeen(jobsInView);
    }
    renderJobIndicator(jobsStore);
    renderJobsPanel(jobsStore);
    renderTitle();
  }

  // A row's word for a cancelled task: a studio render dropped because a newer
  // request of its session came (result.superseded) was not stopped by anyone.
  function jobCancelledText(job) {
    if (job.result && job.result.superseded === true) {
      return 'Replaced by a newer request';
    }
    return jobDisplayKind(job) === 'download' ? 'Cancelled' : 'Stopped';
  }

  // One announcement for all state changes of one poll.
  function announceJobChanges(store, changes) {
    var sentences = [];
    changes.forEach(function (change) {
      var job = change.job;
      if (store.followedIds[job.id] || SILENT_JOB_KINDS[job.kind]) {
        return;
      }
      if (job.state === 'running') {
        sentences.push(job.title + ' started.');
      } else if (job.state === 'done') {
        sentences.push(job.title + ' finished.');
      } else if (job.state === 'failed') {
        sentences.push(job.title + ' failed. ' + job.error);
      } else if (job.state === 'cancelled') {
        sentences.push(job.title + (jobDisplayKind(job) === 'download' ? ' was cancelled.' : ' was stopped.'));
      }
    });
    if (sentences.length > 0) {
      announce(sentences.join(' '));
    }
  }

  // ---------------------------------------------------------------- status line

  var systemListeners = [];
  var systemTimer = null;
  var systemRequest = null;   // the GET /api/system in flight, or null

  function renderStatusLine(system) {
    var slot = system.loaded_checkpoint || { state: 'empty' };
    var loadedText = 'nothing';
    // While it loads the slot may know only the id; the model list has the name.
    var entry = !slot.name && slot.id && webui.checkpoints ? webui.checkpoints.find(slot.id) : null;
    var slotName = slot.name || (entry ? entry.name : slot.id);
    if (slot.state === 'loaded') {
      loadedText = slotName;
    } else if (slot.state === 'loading') {
      loadedText = 'loading ' + slotName;
    }
    byId('status-loaded-checkpoint').textContent = loadedText;
    if (system.process_rss_bytes === null || system.total_ram_bytes === null) {
      byId('status-ram').textContent = system.process_rss_bytes === null ? 'unknown' : formatBytes(system.process_rss_bytes);
    } else {
      byId('status-ram').textContent = formatBytesOf(system.process_rss_bytes, system.total_ram_bytes);
    }
  }

  // A restarted program does not know the jobs of before: forget every job, tell
  // the screens (webui:server-restart), then read the new list. Returns whether it restarted.
  function noteServerStart(startedMs) {
    var isFirstReply = serverStartedMs === null;
    var isRestart = !isFirstReply && startedMs !== serverStartedMs;
    serverStartedMs = startedMs;
    if (isFirstReply) {
      jobsStore.loadActivity();
      renderActivity();
    }
    if (isRestart) {
      jobsStore.reset();
      document.dispatchEvent(new CustomEvent('webui:server-restart'));
      jobsStore.refresh().catch(function () {});
    }
    return isRestart;
  }

  function scheduleSystemRefresh() {
    window.clearTimeout(systemTimer);
    if (document.hidden) {
      return;
    }
    systemTimer = window.setTimeout(function () {
      refreshSystem().catch(function () {});
    }, SYSTEM_POLL_MS);
  }

  // After a change on the server, a request already in flight can predate it.
  function refreshSystem(options) {
    if (systemRequest) {
      if (options && options.afterPending) {
        return systemRequest.catch(function () {}).then(function () { return refreshSystem(); });
      }
      return systemRequest;
    }
    window.clearTimeout(systemTimer);
    systemRequest = webui.api.get('/api/system').then(function (system) {
      webui.system = system;
      noteSystemAnswer(noteServerStart(system.started_ms));
      renderStatusLine(system);
      systemListeners.forEach(function (listener) {
        callListener('system', listener, [system]);
      });
      return system;
    }).finally(function () {
      systemRequest = null;
      scheduleSystemRefresh();
    });
    return systemRequest;
  }

  webui.system = null;
  webui.refreshSystem = refreshSystem;
  // listener(system) after every GET /api/system.
  webui.onSystem = function (listener) {
    systemListeners.push(listener);
    if (webui.system) {
      callListener('system', listener, [webui.system]);
    }
  };

  // ---------------------------------------------------------------- start

  function start() {
    jobsStore.subscribe(function (store, changes) {
      if (document.hidden) {
        holdChanges(changes);
        renderActivity();
        return;
      }
      renderActivity();
      // After the other listeners, so a screen that follows a job it just
      // found (Chat's reply) keeps it out of the announcement.
      window.setTimeout(function () {
        announceJobChanges(store, changes);
      }, 0);
      // A finished load or generation changes what is in memory.
      if (changes.some(function (change) {
        return !isActiveJob(change.job);
      })) {
        refreshSystem().catch(function () {});
      }
    });
    byId('job-indicator-cancel').addEventListener('click', stopIndicatorJob);
    byId('jobs-clear-recent').addEventListener('click', function () {
      jobsStore.clearRecent();
    });
    guardOpeningPanel(byId('jobs-panel'));
    byId('jobs-panel').addEventListener('show.bs.offcanvas', function () {
      isJobsPanelOpen = true;
      renderActivity();
    });
    byId('jobs-panel').addEventListener('hidden.bs.offcanvas', function () {
      isJobsPanelOpen = false;
      jobsStore.newIds = {};
      renderActivity();
    });
    document.addEventListener('webui:route', renderActivity);
    startScreensPanel();
    // Another tab marked jobs as seen or cleared its list.
    window.addEventListener('storage', function (event) {
      if (event.key === ACTIVITY_KEY && jobsStore.hasActivity && jobsStore.mergeStoredActivity()) {
        renderActivity();
      }
    });
    byId('connection-retry').addEventListener('click', tryConnection);
    byId('connection-reload').addEventListener('click', function () {
      window.location.reload();
    });
    byId('connection-return-close').addEventListener('click', hideReturnLine);
    // Poll slowly or not at all while the tab is hidden; catch up at once when it
    // shows, and only then announce: a screen reader misses what a hidden tab says.
    document.addEventListener('visibilitychange', function () {
      updateReturnLine();
      if (document.hidden) {
        jobsStore.schedulePoll();
        window.clearTimeout(systemTimer);
      } else {
        var heldChanges = changesWhileHidden;
        changesWhileHidden = [];
        renderActivity();
        announceJobChanges(jobsStore, heldChanges);
        speakPending();
        jobsStore.refresh().catch(function () {});
        refreshSystem().catch(function () {});
      }
    });
    renderTitle();
    jobsStore.refresh().catch(function () {});
    refreshSystem().catch(function () {});
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
