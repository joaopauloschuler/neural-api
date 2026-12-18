/*
 * classifiers-network.js -- step 2 "Network" of the Classifiers screen (#classifiers/network/<dataset id>):
 * "Ready-made" or "My own"; for "My own" a palette of layer kinds and a stack of layer cards from
 * GET /api/networks, each card's output size and weight count from POST /api/networks/check after
 * every change. Step 3 (classifiers-train.js) takes a snapshot of the choice for fresh training.
 * See docs/CLIENT.md "Classifiers" and DESIGN.md "Classifiers".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var STORAGE_KEY = 'webui.classifiers.network';
  var READY_MADE = 'ready_made';
  var OWN = 'own';
  var TYPING_DELAY_MS = 300;
  var BUSY_RETRY_MS = 1000;
  var BUSY_RETRIES_MAX = 3;
  // A kept setting text longer than this is not one the page wrote.
  var KEPT_TEXT_CHARS_MAX = 40;
  var WHOLE_OR_DECIMAL = /^[+-]?\d+(\.\d+)?$/;
  // What each kind does, in plain words; a kind the server adds later shows its name alone.
  var KIND_TEXTS = {
    convolution: 'Looks for small patterns, such as edges and spots, all over the picture.',
    max_pool: 'Makes the picture smaller, keeping the strongest value of each patch.',
    average_pool: 'Makes the picture smaller, keeping the average of each patch.',
    normalisation: 'Keeps the numbers in a steady range, which steadies training.',
    dropout: 'Turns off a share of the values at random while training, so the network does not learn the pictures by heart.',
    fully_connected: 'Joins every value to each of its units; used near the end.'
  };
  var NO_DATASET_TEXT = 'There is no such dataset; it may have been deleted.';
  var CHOICE_WORDS = { relu: 'ReLU', linear: 'linear', whole: 'whole layer', per_channel: 'per channel' };

  var isStarted = false;
  var vocabulary = null;    // GET /api/networks
  var vocabularyRequest = null;
  var mode = READY_MADE;
  var layers = [];          // [{kind, values: {setting name: text}, uid, card}]
  var nextUid = 1;
  var view = null;          // {datasetId, dataset}
  var openSerial = 0;
  var check = { serial: 0, timer: 0, isPending: false, answer: null, failure: '' };

  function parts() {
    return webui.classifiers;
  }

  // ---------------------------------------------------------------- the vocabulary

  function kindInfo(kind) {
    return vocabulary ? vocabulary.kinds.filter(function (candidate) {
      return candidate.kind === kind;
    })[0] || null : null;
  }

  function kindName(kind) {
    var info = kindInfo(kind);
    return info ? info.name : kind;
  }

  // "the number of filters" as a label: "Number of filters".
  function settingLabel(setting) {
    var text = String(setting.caption || setting.name).replace(/^the /, '');
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  function choiceWords(value) {
    return typeof value === 'number' ? value + '%' : CHOICE_WORDS[value] || String(value);
  }

  // A rule of GET /api/networks ("size - 1", "size div 2") over the layer's other settings; null when unknown.
  function ruleValue(rule, layer) {
    var match = /^([a-z_]+) (-|div) (\d+)$/.exec(rule || '');
    if (!match) {
      return null;
    }
    var base = settingValue(layer, match[1]);
    if (base === null) {
      return null;
    }
    return match[2] === '-' ? base - Number(match[3]) : Math.floor(base / Number(match[3]));
  }

  // The whole-number value a setting has: its box's, else its default; null when neither is a number.
  function settingValue(layer, name) {
    var info = kindInfo(layer.kind);
    var setting = info ? info.settings.filter(function (candidate) {
      return candidate.name === name;
    })[0] : null;
    var text = (layer.values[name] || '').trim();
    if (/^\d+$/.test(text)) {
      return Number(text);
    }
    return setting ? defaultOf(setting, layer) : null;
  }

  function defaultOf(setting, layer) {
    if (setting.default !== undefined) {
      return setting.default;
    }
    return setting.default_rule ? ruleValue(setting.default_rule, layer) : null;
  }

  function maxOf(setting, layer) {
    var ruled = setting.max_rule ? ruleValue(setting.max_rule, layer) : null;
    return ruled === null ? setting.max : Math.min(setting.max, ruled);
  }

  // ---------------------------------------------------------------- the stack and what is kept

  function newLayer(kind, values) {
    var layer = { kind: kind, values: values || {}, uid: nextUid, card: null };
    nextUid += 1;
    return layer;
  }

  // A layer as the server takes it: an empty box is left out (its default), a number is sent as a
  // number, any other text as it is, so the server's sentence names what is wrong with it.
  function layerRequest(layer) {
    var request = { kind: layer.kind };
    Object.keys(layer.values).forEach(function (name) {
      var text = String(layer.values[name]).trim();
      if (text !== '') {
        request[name] = WHOLE_OR_DECIMAL.test(text) ? Number(text) : text;
      }
    });
    return request;
  }

  // The values of a server layer (a starting stack, a training's network) as box texts: a value
  // equal to its default stays empty, so a padding follows its filter size.
  function valuesOf(serverLayer) {
    var info = kindInfo(serverLayer.kind);
    var values = {};
    var layer = { kind: serverLayer.kind, values: values };
    (info ? info.settings : []).forEach(function (setting) {
      if (serverLayer[setting.name] !== undefined && serverLayer[setting.name] !== null) {
        values[setting.name] = String(serverLayer[setting.name]);
      }
    });
    (info ? info.settings : []).forEach(function (setting) {
      if (!setting.choices && values[setting.name] !== undefined &&
          Number(values[setting.name]) === defaultOf(setting, layer)) {
        values[setting.name] = '';
      }
    });
    return values;
  }

  function editorState() {
    return { mode: mode, layers: layers.map(function (layer) {
      return { kind: layer.kind, values: layer.values };
    }) };
  }

  function save() {
    webui.storage.set(STORAGE_KEY, JSON.stringify(editorState()));
  }

  function rememberChoice() {
    var choice = editorState();
    window.history.replaceState({ trainingNetwork: choice }, '');
    return choice;
  }

  // The kept choice when each part has its type (and, once the vocabulary is known, its kinds and
  // settings are the server's); null otherwise, so a bad kept value is dropped, not shown.
  function readKept(kept) {
    if (!kept || typeof kept !== 'object' || (kept.mode !== READY_MADE && kept.mode !== OWN) ||
        !Array.isArray(kept.layers)) {
      return null;
    }
    var isShape = kept.layers.every(function (layer) {
      if (!layer || typeof layer !== 'object' || typeof layer.kind !== 'string' || !layer.values ||
          typeof layer.values !== 'object' || Array.isArray(layer.values)) {
        return false;
      }
      var info = vocabulary ? kindInfo(layer.kind) : null;
      if (vocabulary && !info) {
        return false;
      }
      return Object.keys(layer.values).every(function (name) {
        var text = layer.values[name];
        return typeof text === 'string' && text.length <= KEPT_TEXT_CHARS_MAX && (!info ||
          info.settings.some(function (setting) {
            return setting.name === name && (!setting.choices || setting.choices.map(String).indexOf(text) >= 0);
          }));
      });
    });
    if (!isShape || (vocabulary && kept.layers.length > vocabulary.limits.layers_max)) {
      return null;
    }
    return kept;
  }

  function restore() {
    var kept = readKept(webui.storage.getJSON(STORAGE_KEY));
    if (!kept) {
      if (webui.storage.get(STORAGE_KEY) !== null) {
        window.console.warn('Classifiers: the kept network was dropped: it is not one this page wrote.');
        webui.storage.set(STORAGE_KEY, JSON.stringify({ mode: READY_MADE, layers: [] }));
      }
      mode = READY_MADE;
      layers = [];
      return;
    }
    restoreEditor(kept);
  }

  function restoreEditor(kept) {
    mode = kept.mode;
    layers = kept.layers.map(function (layer) {
      var values = {};
      Object.keys(layer.values).forEach(function (name) {
        values[name] = layer.values[name];
      });
      return newLayer(layer.kind, values);
    });
  }

  function restoreHistoryChoice() {
    var state = window.history.state;
    var choice = state && readKept(state.trainingNetwork);
    if (choice) {
      restoreEditor(choice);
    }
  }

  // ---------------------------------------------------------------- render

  function setState(state) {
    byId('classifiers-network').setAttribute('data-state', state);
  }

  function sizeText(output) {
    return output.width + ' × ' + output.height + ' × ' + output.depth;
  }

  // The figures of each card from the last answer that belongs to the stack shown; "-" where
  // there is none (after an error, while waiting, after a failed check).
  function renderFigures() {
    var answer = check.answer;
    var byPosition = {};
    if (answer) {
      answer.layers.forEach(function (answerLayer) {
        byPosition[answerLayer.position] = answerLayer;
      });
    }
    var cards = byId('classifiers-network-stack').children;
    var errorPosition = answer && answer.error ? answer.error.position : null;
    Array.prototype.forEach.call(cards, function (card, position) {
      var answerLayer = byPosition[position];
      webui.fillFields(card, {
        output: 'Output ' + (answerLayer ? sizeText(answerLayer.output) : '-'),
        weights: (answerLayer ? answerLayer.weights.toLocaleString('en-US') : '-') + ' weights',
        error: errorPosition === position ? answer.error.message : ''
      });
      if (errorPosition === position) {
        card.setAttribute('data-error', '');
      } else {
        card.removeAttribute('data-error');
      }
    });
    var totalText = 'Total: ' + parts().count(layers.length, 'layer') + ', ';
    totalText += answer && answer.is_valid ? parts().count(answer.total_weights, 'weight') : '- weights';
    webui.setTextIfChanged(byId('classifiers-network-total'), totalText);
    if (check.isPending) {
      byId('classifiers-network-stack').setAttribute('data-pending', '');
    } else {
      byId('classifiers-network-stack').removeAttribute('data-pending');
    }
    var errorBox = byId('classifiers-network-check-error');
    errorBox.hidden = !check.failure;
    webui.setTextIfChanged(byId('classifiers-network-check-error-text'), check.failure);
    renderNext();
  }

  // The reason "Next: train" waits; '' when the network can be trained.
  function nextReason() {
    if (mode === READY_MADE) {
      return '';
    }
    if (check.failure) {
      return 'The network could not be checked. ' + check.failure;
    }
    if (check.isPending || !check.answer) {
      return 'Checking the network…';
    }
    if (check.answer.error) {
      return check.answer.error.message;
    }
    return '';
  }

  function renderNext() {
    webui.setDisabledReason(byId('classifiers-network-next'), 'network', view && view.dataset ? nextReason() : true);
  }

  function renderAddReason() {
    var layersMax = vocabulary ? vocabulary.limits.layers_max : 0;
    var reason = layers.length >= layersMax ? 'The network has ' + layersMax + ' layers, the most this program' +
      ' builds. Remove a layer to add another.' : '';
    byId('classifiers-network-kinds').querySelectorAll('button').forEach(function (button) {
      webui.setDisabledReason(button, 'limit', reason);
    });
  }

  function settingControl(layer, setting) {
    var box = webui.cloneTemplate('tpl-network-setting');
    var label = webui.field(box, 'label');
    var controlId = 'classifiers-network-' + layer.uid + '-' + setting.name;
    var control;
    label.setAttribute('for', controlId);
    label.textContent = settingLabel(setting);
    if (setting.choices) {
      control = document.createElement('select');
      control.className = 'form-select form-select-sm';
      setting.choices.forEach(function (choice) {
        var option = document.createElement('option');
        option.value = String(choice);
        option.textContent = choiceWords(choice) + (choice === setting.default ? ' (default)' : '');
        control.appendChild(option);
      });
      control.value = layer.values[setting.name] || String(setting.default);
    } else {
      control = document.createElement('input');
      control.type = 'text';
      control.inputMode = 'numeric';
      control.autocomplete = 'off';
      control.className = 'form-control form-control-sm';
      control.value = layer.values[setting.name] || '';
    }
    control.id = controlId;
    control.setAttribute('data-setting', setting.name);
    box.appendChild(control);
    return box;
  }

  // The placeholders (defaults) and titles (ranges), which follow the layer's other settings.
  function renderHints(layer) {
    var info = kindInfo(layer.kind);
    (info ? info.settings : []).forEach(function (setting) {
      var control = layer.card.querySelector('[data-setting="' + setting.name + '"]');
      if (!control || setting.choices) {
        return;
      }
      var defaultValue = defaultOf(setting, layer);
      var max = maxOf(setting, layer);
      control.placeholder = defaultValue === null ? '' : String(defaultValue);
      control.title = 'A whole number from ' + setting.min + ' to ' + max + '; empty for the default';
    });
  }

  function createLayerCard(layer) {
    var card = webui.cloneTemplate('tpl-network-layer');
    var info = kindInfo(layer.kind);
    var name = kindName(layer.kind);
    card.setAttribute('data-uid', String(layer.uid));
    webui.fillFields(card, { name: name.charAt(0).toUpperCase() + name.slice(1) });
    var settingsBox = webui.field(card, 'settings');
    (info ? info.settings : []).forEach(function (setting) {
      settingsBox.appendChild(settingControl(layer, setting));
    });
    // A list fires input before change: it is checked at once by its change.
    settingsBox.addEventListener('input', function (event) {
      if (event.target.tagName !== 'SELECT') {
        onSettingChange(layer, event, TYPING_DELAY_MS);
      }
    });
    settingsBox.addEventListener('change', function (event) {
      onSettingChange(layer, event, event.target.tagName === 'SELECT' ? 0 : TYPING_DELAY_MS);
    });
    card.querySelector('[data-action="up"]').addEventListener('click', function () {
      moveLayer(layer, -1);
    });
    card.querySelector('[data-action="down"]').addEventListener('click', function () {
      moveLayer(layer, 1);
    });
    card.querySelector('[data-action="remove"]').addEventListener('click', function () {
      removeLayer(layer);
    });
    layer.card = card;
    renderHints(layer);
    return card;
  }

  function fixedCard(fixedCardName, note) {
    var card = webui.cloneTemplate('tpl-network-layer');
    card.setAttribute('data-fixed', '');
    webui.fillFields(card, { name: fixedCardName, note: note });
    webui.field(card, 'actions').remove();
    return card;
  }

  var fixedCards = null;  // {input, categories}: made once the vocabulary and the dataset are known

  // Puts the cards in stack order (a card in place keeps its focus), numbers them and shows the
  // move buttons a card can use.
  function renderStack() {
    var input = vocabulary.input;
    var categoryCount = (view.dataset.categories || []).length;
    if (!fixedCards) {
      fixedCards = { input: fixedCard('Picture', ''), categories: fixedCard('Classes', '') };
    }
    webui.fillFields(fixedCards.input, { number: '', note: 'Every picture enters as ' + input.width + ' × ' +
      input.height + ' pixels with ' + input.depth + ' colour values each. This card is always first.' });
    webui.fillFields(fixedCards.categories, { number: '', note: 'One output per class (' +
      parts().count(categoryCount, 'class', 'classes') + '): how sure the network is of each. This card is always last.' });
    var cards = [fixedCards.input].concat(layers.map(function (layer) {
      return layer.card || createLayerCard(layer);
    }), [fixedCards.categories]);
    webui.placeRows(byId('classifiers-network-stack'), cards);
    layers.forEach(function (layer, layerPos) {
      var words = ' layer ' + (layerPos + 1) + ', ' + kindName(layer.kind);
      webui.fillFields(layer.card, { number: (layerPos + 1) + '.', 'action-name': words });
      layer.card.querySelector('[data-action="up"]').hidden = layerPos === 0;
      layer.card.querySelector('[data-action="down"]').hidden = layerPos === layers.length - 1;
    });
    renderAddReason();
    renderFigures();
  }

  function renderMode() {
    byId(mode === OWN ? 'classifiers-network-own' : 'classifiers-network-ready-made').checked = true;
    byId('classifiers-network-own-part').hidden = mode !== OWN;
    var readyMade = startingStack(READY_MADE);
    webui.setTextIfChanged(byId('classifiers-network-ready-made-note'), mode === READY_MADE
      ? 'The network this program trains when you do not build one' + (readyMade ? ': ' +
        parts().count(readyMade.layers.length, 'layer') : '') + ' made for ' + vocabulary.input.width + ' × ' +
        vocabulary.input.height + ' pictures. Press "Next: train" to use it.'
      : 'Build the network from the layers below, or start from one of the program\'s networks and change it.');
    renderNext();
  }

  function startingStack(stackId) {
    return vocabulary ? vocabulary.starting_stacks.filter(function (stack) {
      return stack.id === stackId;
    })[0] || null : null;
  }

  function renderPalette() {
    var kindsBox = byId('classifiers-network-kinds');
    var startsBox = byId('classifiers-network-starts');
    if (kindsBox.children.length) {
      return;
    }
    vocabulary.kinds.forEach(function (info) {
      var button = webui.cloneTemplate('tpl-network-kind');
      webui.fillFields(button, { name: info.name.charAt(0).toUpperCase() + info.name.slice(1),
        text: KIND_TEXTS[info.kind] || '' });
      button.addEventListener('click', function () {
        addLayer(info.kind);
      });
      kindsBox.appendChild(button);
    });
    vocabulary.starting_stacks.forEach(function (stack) {
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'btn btn-sm btn-outline-secondary';
      button.textContent = stack.name;
      button.addEventListener('click', function () {
        startFrom(stack);
      });
      startsBox.appendChild(button);
    });
  }

  // ---------------------------------------------------------------- the check

  // Asks the check of the stack after delayMs (typing); a newer change or answer replaces an older one.
  // While a setting is typed the last figures stay, dimmed as old; a layer added, moved or removed
  // shows "-" until the answer, since the old figures belong to other positions.
  function scheduleCheck(delayMs) {
    check.serial += 1;
    check.isPending = true;
    if (delayMs === 0) {
      check.answer = null;
    }
    check.failure = '';
    window.clearTimeout(check.timer);
    var serial = check.serial;
    if (!view || !view.dataset || mode !== OWN) {
      check.isPending = false;
      renderFigures();
      return;
    }
    renderFigures();
    check.timer = window.setTimeout(function () {
      sendCheck(serial, 0);
    }, delayMs);
  }

  function sendCheck(serial, retryCount) {
    var body = { layers: layers.map(layerRequest), dataset: view.datasetId };
    webui.api.post('/api/networks/check', body).then(function (reply) {
      if (serial !== check.serial) {
        return;
      }
      check.isPending = false;
      check.answer = reply.network;
      renderFigures();
    }, function (error) {
      if (serial !== check.serial) {
        return;
      }
      // 2 checks build at once on the server: asked again a moment later.
      if (error.code === 'network_check_busy' && retryCount < BUSY_RETRIES_MAX) {
        window.setTimeout(function () {
          if (serial === check.serial) {
            sendCheck(serial, retryCount + 1);
          }
        }, BUSY_RETRY_MS);
        return;
      }
      check.isPending = false;
      check.answer = null;
      // The dataset was deleted meanwhile: asking again cannot help.
      if (error.status === 404 && error.code === 'dataset_not_found') {
        view.dataset = null;
        renderNext();
        showUnavailable(NO_DATASET_TEXT);
        return;
      }
      check.failure = parts().failureText(error);
      renderFigures();
    });
  }

  // ---------------------------------------------------------------- changes

  function changed(delayMs) {
    // The last Next on this editor entry no longer represents the draft.
    if (window.history.state && window.history.state.trainingNetwork) {
      window.history.replaceState(null, '');
    }
    save();
    scheduleCheck(delayMs);
  }

  function onSettingChange(layer, event, delayMs) {
    var name = event.target.getAttribute('data-setting');
    if (!name || layer.values[name] === event.target.value) {
      return;
    }
    layer.values[name] = event.target.value;
    renderHints(layer);
    changed(delayMs);
  }

  function addLayer(kind) {
    if (layers.length >= vocabulary.limits.layers_max) {
      return;
    }
    layers.push(newLayer(kind, {}));
    renderStack();
    changed(0);
    webui.announce('Added a ' + kindName(kind) + ' as layer ' + layers.length + '.');
  }

  function moveLayer(layer, step) {
    var layerPos = layers.indexOf(layer);
    var targetPos = layerPos + step;
    if (layerPos < 0 || targetPos < 0 || targetPos >= layers.length) {
      return;
    }
    layers.splice(layerPos, 1);
    layers.splice(targetPos, 0, layer);
    renderStack();
    changed(0);
    var sameButton = layer.card.querySelector('[data-action="' + (step < 0 ? 'up' : 'down') + '"]');
    var otherButton = layer.card.querySelector('[data-action="' + (step < 0 ? 'down' : 'up') + '"]');
    (sameButton.hidden ? otherButton : sameButton).focus();
    webui.announce('The ' + kindName(layer.kind) + ' is now layer ' + (targetPos + 1) + '.');
  }

  function removeLayer(layer) {
    var layerPos = layers.indexOf(layer);
    if (layerPos < 0) {
      return;
    }
    layers.splice(layerPos, 1);
    layer.card = null;
    renderStack();
    changed(0);
    var nextLayer = layers[layerPos] || layers[layerPos - 1];
    (nextLayer ? nextLayer.card.querySelector('[data-action="remove"]') : byId('classifiers-network-palette-heading'))
      .focus();
    webui.announce('Removed layer ' + (layerPos + 1) + ', the ' + kindName(layer.kind) + '.');
  }

  function replaceLayers(serverLayers) {
    layers.forEach(function (layer) {
      layer.card = null;
    });
    layers = serverLayers.map(function (serverLayer) {
      return newLayer(serverLayer.kind, valuesOf(serverLayer));
    });
  }

  function startFrom(stack) {
    var isAsked = layers.length > 0;
    var answer = isAsked ? webui.confirm({
      title: 'Replace your layers?',
      text: 'The ' + parts().count(layers.length, 'layer') + ' of your network ' + (layers.length === 1 ? 'is' : 'are') + ' replaced by the ' +
        parts().count(stack.layers.length, 'layer') + ' of "' + stack.name + '".',
      acceptLabel: 'Replace'
    }) : Promise.resolve(true);
    answer.then(function (isAccepted) {
      if (!isAccepted) {
        return;
      }
      replaceLayers(stack.layers);
      renderStack();
      changed(0);
      webui.announce('Started from "' + stack.name + '": ' + parts().count(layers.length, 'layer') + '.');
    });
  }

  function chooseMode(chosenMode) {
    mode = chosenMode === OWN ? OWN : READY_MADE;
    renderMode();
    changed(0);
  }

  // ---------------------------------------------------------------- open / close

  function loadVocabulary() {
    if (!vocabularyRequest) {
      vocabularyRequest = webui.api.get('/api/networks').then(function (reply) {
        var isFirst = !vocabulary;
        vocabulary = reply;
        if (isFirst) {
          // The kinds are known now: a kept stack with another kind or setting is dropped.
          restore();
        }
        return reply;
      }, function (error) {
        vocabularyRequest = null;
        throw error;
      });
    }
    return vocabularyRequest;
  }

  function showUnavailable(text) {
    setState('unusable');
    webui.setTextIfChanged(byId('classifiers-network-unavailable-text'), text);
  }

  function renderHeader(dataset) {
    var trainingCount = 0;
    var heldOutCount = 0;
    (dataset.categories || []).forEach(function (category) {
      trainingCount += category.training;
      heldOutCount += category.held_out;
    });
    webui.setTextIfChanged(byId('classifiers-network-heading'), 'Dataset ' + parts().quoted(dataset.name));
    byId('classifiers-network-start-link').href = parts().startHash(dataset.id);
    webui.setTextIfChanged(byId('classifiers-network-dataset-summary'),
      parts().count((dataset.categories || []).length, 'class', 'classes') + ' · ' +
      parts().count(trainingCount, 'picture') + ' for training · ' + heldOutCount.toLocaleString('en-US') + ' held out');
  }

  // Shows step 2 for the dataset datasetId.
  function open(datasetId) {
    ensureStarted();
    if (view && view.datasetId === datasetId && view.dataset) {
      return;
    }
    openSerial += 1;
    var serial = openSerial;
    view = { datasetId: datasetId, dataset: null };
    setState('loading');
    webui.setTextIfChanged(byId('classifiers-network-status'), 'Reading the dataset…');
    var datasetAnswer = webui.api.get(parts().datasetPath(datasetId)).then(function (reply) {
      return reply.dataset;
    }, function (error) {
      return { error: error };
    });
    Promise.all([loadVocabulary(), datasetAnswer]).then(function (answers) {
      if (serial !== openSerial) {
        return;
      }
      var dataset = answers[1];
      if (dataset.error) {
        showUnavailable(dataset.error.status === 404 ? NO_DATASET_TEXT
          : parts().failureText(dataset.error));
        return;
      }
      if (dataset.state !== 'ready') {
        showUnavailable('The dataset ' + parts().quoted(dataset.name) + ' is not finished, so it cannot train a model.');
        return;
      }
      view.dataset = dataset;
      restoreHistoryChoice();
      renderHeader(dataset);
      renderPalette();
      renderMode();
      renderStack();
      setState('ready');
      scheduleCheck(0);
    }, function (error) {
      if (serial === openSerial) {
        showUnavailable('The layer kinds could not be read: ' + parts().failureText(error));
      }
    });
  }

  function close() {
    if (!view) {
      return;
    }
    openSerial += 1;
    check.serial += 1;
    window.clearTimeout(check.timer);
    view = null;
  }

  // ---------------------------------------------------------------- for step 3

  // Reading an older form must leave a newer edit available on Forward.
  function captureChoice() {
    var state = window.history.state;
    var choice = state && state.trainingNetwork ? readKept(state.trainingNetwork) : rememberChoice();
    return choice && { kind: choice.mode, layers: choice.mode === OWN ? choice.layers.map(layerRequest) : null };
  }

  // "the ready-made network", "your own network of 4 layers", for a choice or a training's network.
  // network: a training's {kind, layers}, or a trained model's facts {kind, layer_count}.
  function networkWords(network) {
    if (!network || network.kind !== OWN) {
      return 'the ready-made network';
    }
    return 'your own network of ' + parts().count(network.layers ? network.layers.length : network.layer_count || 0,
      'layer');
  }

  // A layer with every setting written out as text (an absent one as its default), to compare stacks.
  function fullValues(serverLayer) {
    var info = kindInfo(serverLayer.kind);
    var layer = { kind: serverLayer.kind, values: {} };
    var full = { kind: serverLayer.kind };
    (info ? info.settings : []).forEach(function (setting) {
      if (serverLayer[setting.name] !== undefined && serverLayer[setting.name] !== null) {
        layer.values[setting.name] = String(serverLayer[setting.name]);
      }
    });
    (info ? info.settings : []).forEach(function (setting) {
      var value = layer.values[setting.name];
      full[setting.name] = value !== undefined ? value : String(defaultOf(setting, layer));
    });
    return full;
  }

  function isSameStack(serverLayers) {
    return JSON.stringify(layers.map(layerRequest).map(fullValues)) === JSON.stringify(serverLayers.map(fullValues));
  }

  // Train again takes the previous network unless the user chooses to keep a different stack.
  function takeNetwork(network) {
    return loadVocabulary().then(function () {
      if (network && network.kind === READY_MADE) {
        mode = READY_MADE;
        save();
        return true;
      }
      if (!network || network.kind !== OWN || !Array.isArray(network.layers) ||
          network.layers.some(function (layer) { return !layer || !kindInfo(layer.kind); })) {
        throw new Error('The program cannot restore the network from this training.');
      }
      var serverLayers = network.layers;
      var isAsked = mode === OWN && layers.length > 0 && !isSameStack(serverLayers);
      var answer = isAsked ? webui.confirm({
        title: 'Replace your layers?',
        text: 'The ' + parts().count(layers.length, 'layer') + ' of your network in step 2 ' + (layers.length === 1 ? 'is' : 'are') + ' replaced by the ' +
          parts().count(serverLayers.length, 'layer') + ' this training used.',
        acceptLabel: 'Replace'
      }) : Promise.resolve(true);
      return answer.then(function (isAccepted) {
        if (isAccepted) {
          replaceLayers(serverLayers);
          mode = OWN;
          save();
        }
        return isAccepted;
      });
    }, function (error) {
      throw new Error('The network of that training was not taken, because the layer kinds could not be read: ' +
        parts().failureText(error));
    });
  }

  function ensureStarted() {
    if (isStarted) {
      return;
    }
    isStarted = true;
    ['classifiers-network-ready-made', 'classifiers-network-own'].forEach(function (radioId) {
      byId(radioId).addEventListener('change', function () {
        if (byId(radioId).checked) {
          chooseMode(byId(radioId).value);
        }
      });
    });
    byId('classifiers-network-check-again').addEventListener('click', function () {
      scheduleCheck(0);
    });
    byId('classifiers-train-network-link').addEventListener('click', function (event) {
      if (!event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
        restoreHistoryChoice();
      }
    });
    byId('classifiers-network-next').addEventListener('click', function () {
      if (view && view.dataset && !nextReason()) {
        rememberChoice();
        window.location.hash = parts().trainHash(view.datasetId);
      }
    });
    document.addEventListener('webui:server-restart', function () {
      vocabularyRequest = null;
    });
    // Before the vocabulary is known (a reload on step 3) the kept choice is read by its types only.
    restore();
    loadVocabulary().catch(function () {});
  }

  webui.classifierNetwork = {
    open: open,
    close: close,
    captureChoice: captureChoice,
    networkWords: networkWords,
    takeNetwork: takeNetwork,
    // Resolves once the kept choice is checked against the server's layer kinds (also when they cannot be read).
    ready: function () {
      return loadVocabulary().catch(function () {
        return null;
      });
    }
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', ensureStarted);
  } else {
    ensureStarted();
  }
})();
