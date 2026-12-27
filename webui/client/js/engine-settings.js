// Speed and memory: the engine settings of GET/POST /api/settings (precision,
// graphics card, prefill windows) in the settings panel. Chat opens the panel
// whole; the Music and Image links (data-settings-scope="engine",
// data-settings-task) open only this section.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var WHERE = 'under Advanced in Speed and memory';
  var EMPTY_MEANING = 'the default';
  var RELOAD_TEXT = {
    chat: 'The model loads again with the next message.',
    music: 'The model loads again with the next clip.',
    image: 'The model loads again with the next image.'
  };
  var PANEL_TITLE = { chat: 'Chat settings', engine: 'Speed and memory' };

  var panel = byId('chat-settings');
  var panelTitle = byId('chat-settings-heading');
  var precisionRadios = Array.prototype.slice.call(document.querySelectorAll('input[name="engine-precision"]'));
  var graphicsCardSwitch = byId('engine-use-graphics-card');
  var graphicsCardState = byId('engine-graphics-card-state');
  var windowBox = byId('engine-prefill-window');
  var tailBox = byId('engine-prefill-tail-window');
  var invalidText = byId('engine-settings-invalid');
  var flagNote = byId('engine-flag-note');
  var reloadNote = byId('engine-reload-note');
  var errorText = byId('engine-settings-error');
  var scope = 'chat';
  // The screen the panel was opened from: chat, music or image.
  var task = 'chat';
  var isOpen = false;
  // The last answer of /api/settings; null until the first one.
  var current = null;
  // POSTs go one after the other, so the last choice is the one that stays.
  var sendQueue = Promise.resolve();
  var pendingSendCount = 0;
  var isRefreshing = false;

  function settingValue(name) {
    return current.settings[name].value;
  }

  function graphicsCardText() {
    var card = current.graphics_card;
    if (card.state === 'not_built') {
      return 'This copy of the program was built without graphics card support; the CPU is used.';
    }
    if (card.state === 'unusable') {
      return 'The last model loaded could not use the graphics card; it runs on the CPU.';
    }
    if (card.state === 'in_use') {
      return 'In use: ' + card.detail + '.';
    }
    return '';
  }

  // The settings a start-up flag gave: "--cpu --fp32", or ''.
  function flagText() {
    return Object.keys(current.settings).map(function (name) {
      return current.settings[name].flag;
    }).filter(function (flag) {
      return flag;
    }).join(' ');
  }

  // A box keeps what the person is typing, and text that is not a number until fixed.
  function showNumber(box, value) {
    if (document.activeElement !== box && !box.classList.contains('is-invalid')) {
      box.value = String(value);
    }
  }

  function render(reply) {
    var flags;
    current = reply;
    precisionRadios.forEach(function (radio) {
      radio.checked = radio.value === settingValue('precision');
    });
    // Without OpenCL in the program the CPU is used whatever the setting says.
    graphicsCardSwitch.checked = current.graphics_card.built_with_opencl && settingValue('use_graphics_card');
    graphicsCardSwitch.disabled = !current.graphics_card.built_with_opencl;
    webui.setTextIfChanged(graphicsCardState, graphicsCardText());
    windowBox.setAttribute('data-max', String(current.settings.prefill_window.max));
    tailBox.setAttribute('data-max', String(current.settings.prefill_tail_window.max));
    windowBox.placeholder = String(current.settings.prefill_window['default']);
    tailBox.placeholder = String(current.settings.prefill_tail_window['default']);
    showNumber(windowBox, settingValue('prefill_window'));
    showNumber(tailBox, settingValue('prefill_tail_window'));
    flags = flagText();
    flagNote.hidden = flags === '';
    webui.setTextIfChanged(flagNote, flags === '' ? '' : 'The program was started with ' + flags +
      '; a change here lasts until the program stops.');
    webui.setTextIfChanged(reloadNote, RELOAD_TEXT[task]);
    reloadNote.hidden = !isReloadForThisScreen();
  }

  // Only a model of this screen's task loads again for its settings: a model
  // of another task is replaced anyway.
  function isReloadForThisScreen() {
    var entry = current.reload_pending && current.loaded_checkpoint && webui.checkpoints
      ? webui.checkpoints.find(current.loaded_checkpoint) : null;
    return !!entry && entry.task === task;
  }

  // keepError: leave a refused change's sentence on screen.
  function load(keepError) {
    return webui.api.get('/api/settings').then(function (reply) {
      if (!keepError) {
        webui.setTextIfChanged(errorText, '');
      }
      render(reply);
    }, function (error) {
      webui.setTextIfChanged(errorText, error.message);
    });
  }

  // While the panel is open: the reload note goes once the model loaded again.
  function refresh() {
    if (!isOpen || isRefreshing || pendingSendCount > 0) {
      return;
    }
    isRefreshing = true;
    load(true).then(function () {
      isRefreshing = false;
    });
  }

  function send(changes) {
    pendingSendCount++;
    sendQueue = sendQueue.then(function () {
      return webui.api.post('/api/settings', changes).then(function (reply) {
        webui.setTextIfChanged(errorText, '');
        render(reply);
        // The memory warnings follow the precision and the graphics card state in GET /api/system.
        webui.refreshSystem({ afterPending: true }).catch(function () {});
      }, function (error) {
        webui.setTextIfChanged(errorText, error.message);
        // Back to what the program holds; the sentence stays.
        if (current) {
          render(current);
        }
        return load(true);
      });
    }).then(function () {
      pendingSendCount--;
    });
    return sendQueue;
  }

  // The prefill box value, or undefined with the reason shown when it is not usable.
  function readPrefillBox(box, name) {
    var read = webui.readNumberBox(box, true);
    var value = read.value === null && read.isValid ? current.settings[name]['default'] : read.value;
    var reason = '';
    var windowValue;
    if (!read.isValid) {
      reason = webui.numberBoxReason(box, true, WHERE, EMPTY_MEANING);
    } else if (name === 'prefill_window' && value === 1) {
      reason = 'Prefill window (tokens) ' + WHERE + ' cannot be 1: use 0 to read one token at a time.';
    } else if (name === 'prefill_tail_window' && value >= 2) {
      windowValue = settingValue('prefill_window');
      if (value >= windowValue) {
        reason = 'Prefill tail window (tokens) ' + WHERE + ' must be below the prefill window (' +
          windowValue + '), or 0 or 1.';
      }
    }
    box.classList.toggle('is-invalid', reason !== '');
    webui.setTextIfChanged(invalidText, reason);
    return reason === '' ? value : undefined;
  }

  function onPrefillChange(box, name) {
    var value;
    var changes = {};
    if (!current) {
      return;
    }
    value = readPrefillBox(box, name);
    if (value === undefined || value === settingValue(name)) {
      if (value !== undefined) {
        showNumber(box, value);
      }
      return;
    }
    changes[name] = value;
    // A smaller window can leave the tail window too large: the tail chooses again.
    if (name === 'prefill_window' && settingValue('prefill_tail_window') >= 2 &&
        settingValue('prefill_tail_window') >= value) {
      changes.prefill_tail_window = 0;
    }
    send(changes);
  }

  function wire() {
    precisionRadios.forEach(function (radio) {
      radio.addEventListener('change', function () {
        if (radio.checked) {
          send({ precision: radio.value });
        }
      });
    });
    graphicsCardSwitch.addEventListener('change', function () {
      send({ use_graphics_card: graphicsCardSwitch.checked });
    });
    [[windowBox, 'prefill_window'], [tailBox, 'prefill_tail_window']].forEach(function (pair) {
      pair[0].addEventListener('input', function () {
        if (current) {
          readPrefillBox(pair[0], pair[1]);
        }
      });
      pair[0].addEventListener('change', function () {
        onPrefillChange(pair[0], pair[1]);
      });
    });
    byId('engine-settings-reset').addEventListener('click', function () {
      var defaults = {};
      if (!current) {
        return;
      }
      Object.keys(current.settings).forEach(function (name) {
        defaults[name] = current.settings[name]['default'];
      });
      windowBox.classList.remove('is-invalid');
      tailBox.classList.remove('is-invalid');
      webui.setTextIfChanged(invalidText, '');
      send(defaults);
    });
    webui.guardOpeningPanel(panel);
    // The trigger names the scope: Chat's button the whole panel, Music's and
    // Image's link only this section.
    panel.addEventListener('show.bs.offcanvas', function (event) {
      var trigger = event.relatedTarget;
      scope = trigger && trigger.getAttribute('data-settings-scope') === 'engine' ? 'engine' : 'chat';
      task = scope === 'engine' ? trigger.getAttribute('data-settings-task') : 'chat';
      panel.setAttribute('data-scope', scope);
      panelTitle.textContent = PANEL_TITLE[scope];
      isOpen = true;
      load(false);
    });
    panel.addEventListener('hidden.bs.offcanvas', function () {
      isOpen = false;
    });
    webui.onSystem(refresh);
    webui.jobs.subscribe(function (store, changes) {
      if (changes.length > 0) {
        refresh();
      }
    });
  }

  wire();
})();
