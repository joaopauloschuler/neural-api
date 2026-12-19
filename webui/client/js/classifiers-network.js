/*
 * classifiers-network.js -- step 2 "Network" of the Classifiers screen (#classifiers/network/<dataset id>):
 * "Ready-made" or "My own" with the layer kinds and stacks from GET /api/networks.
 * Each card's output size and parameter count come from POST /api/networks/check after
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
  var view = null;          // dataset and the current input dimensions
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

  // The stack is reusable across datasets. The input size belongs to this wizard entry only.
  function editorChoice(datasetId, input) {
    return Object.assign(editorState(), { datasetId: datasetId,
      input_width: input.input_width, input_height: input.input_height });
  }

  function rememberChoice(datasetId, input) {
    var choice = editorChoice(datasetId, input);
    window.history.replaceState({ trainingNetwork: choice }, '');
    return choice;
  }

  function goTo(hash, choice) {
    if (choice === undefined && window.history.state) {
      choice = window.history.state.trainingNetwork;
    }
    window.location.hash = hash;
    if (choice) {
      window.history.replaceState({ trainingNetwork: choice }, '');
    }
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

  function datasetInput(dataset) {
    return { input_width: dataset.resolution.width, input_height: dataset.resolution.height };
  }

  function historyChoice(dataset) {
    var state = window.history.state;
    var choice = state && state.trainingNetwork;
    if (!choice || (choice.datasetId && choice.datasetId !== dataset.id)) {
      return rememberChoice(dataset.id, datasetInput(dataset));
    }
    // Older entries held only the layer choice.
    if (choice.input_width === undefined && choice.input_height === undefined) {
      Object.assign(choice, datasetInput(dataset));
    }
    return readKept(choice);
  }

  function inputText(input) {
    return webui.imageChoice.sizeText(input.input_width, input.input_height);
  }

  function mismatchReason(dataset, input) {
    if (dataset.resolution.width === input.input_width && dataset.resolution.height === input.input_height) {
      return '';
    }
    return 'The network input is ' + inputText(input) + ' px. The dataset uses ' +
      parts().datasetResolutionText(dataset) + ' px. Both dimensions must match the network input before training.';
  }

  function setTransformLink(link, dataset, input) {
    link.hidden = !dataset || dataset.state !== 'ready';
    if (link.hidden) {
      link.removeAttribute('href');
      return;
    }
    link.href = webui.datasetTransformHash(dataset.id, input && input.input_width, input && input.input_height);
    link.textContent = 'Transform a copy' + (input ? ' to ' + inputText(input) : '');
  }

  function sizeProblem(input) {
    var limits = vocabulary.limits;
    var width = input.input_width;
    var height = input.input_height;
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
        width > limits.input_side_max || height > limits.input_side_max) {
      return 'Enter a whole number from 1 to ' + limits.input_side_max + ' for both width and height.';
    }
    return webui.imageChoice.tooLargeText(width, height, {
      side_max: limits.input_side_max, pixels_max: limits.input_pixels_max, taker: 'WebUI'
    });
  }

  function writeInput(input) {
    byId('classifiers-network-width').value = Number.isFinite(input.input_width) ? input.input_width : '';
    byId('classifiers-network-height').value = Number.isFinite(input.input_height) ? input.input_height : '';
    view.input = { input_width: input.input_width, input_height: input.input_height };
  }

  function renderInput() {
    var problem = sizeProblem(view.input);
    var mismatch = problem ? '' : mismatchReason(view.dataset, view.input);
    view.canPreview = !problem;
    view.inputProblem = problem || mismatch;
    var note = byId('classifiers-network-size-note');
    note.textContent = view.inputProblem || 'The input matches the dataset.';
    note.classList.toggle('text-danger-emphasis', Boolean(view.inputProblem));
    setTransformLink(byId('classifiers-network-transform'), mismatch && view.dataset, view.input);
    ['classifiers-network-width', 'classifiers-network-height'].forEach(function (id) {
      var box = byId(id);
      box.max = vocabulary.limits.input_side_max;
      box.setAttribute('aria-invalid', String(!box.validity.valid));
    });
  }

  // ---------------------------------------------------------------- render

  function setState(state) {
    byId('classifiers-network').setAttribute('data-state', state);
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
        output: 'Output ' + (answerLayer ? webui.imageChoice.sizeText(answerLayer.output.width,
          answerLayer.output.height) + ' × ' + answerLayer.output.depth : '-'),
        parameters: answerLayer ? parts().count(answerLayer.parameters, 'parameter') : '- parameters',
        error: errorPosition === position ? answer.error.message : ''
      });
      if (errorPosition === position) {
        card.setAttribute('data-error', '');
      } else {
        card.removeAttribute('data-error');
      }
    });
    var totalText = check.isPending ? 'Checking the network…' : '';
    if (answer && answer.is_valid) {
      totalText = parts().count(answer.layers.length - 2, 'layer') + ' · ' +
        parts().count(answer.total_parameters, 'parameter') + ' · Estimated memory per network copy ' +
        webui.checkpointParts.diskBytesText(answer.estimated_bytes) +
        ' (' + parts().count(answer.estimated_bytes, 'byte') + ')';
    } else if (answer && answer.error) {
      totalText = answer.error.message;
    }
    webui.setTextIfChanged(byId('classifiers-network-total'), totalText);
    var errorBox = byId('classifiers-network-check-error');
    errorBox.hidden = !check.failure;
    webui.setTextIfChanged(byId('classifiers-network-check-error-text'), check.failure);
    renderNext();
  }

  // The reason "Next: train" waits; '' when the network can be trained.
  function nextReason() {
    if (view.inputProblem) {
      return view.inputProblem;
    }
    if (check.failure) {
      return 'The network could not be checked. ' + check.failure;
    }
    if (check.isPending || !check.answer) {
      return 'Checking the network…';
    }
    return check.answer.is_valid ? '' : check.answer.error.message;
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
    var categoryCount = (view.dataset.categories || []).length;
    if (!fixedCards) {
      fixedCards = { input: fixedCard('Picture', ''), categories: fixedCard('Classes', '') };
    }
    webui.fillFields(fixedCards.input, { number: '', note: 'Each pixel has ' + vocabulary.input.depth +
      ' colour values.' });
    webui.fillFields(fixedCards.categories, { number: '', note: 'One output per class (' +
      parts().count(categoryCount, 'class', 'classes') + '): how sure the network is of each. This card is always last.' });
    var layerCards = mode === OWN ? layers.map(function (layer) {
      return layer.card || createLayerCard(layer);
    }) : startingStack(READY_MADE).layers.map(function (layer, position) {
      var name = kindName(layer.kind);
      var card = fixedCard(name.charAt(0).toUpperCase() + name.slice(1), '');
      webui.fillFields(card, { number: (position + 1) + '.' });
      return card;
    });
    var cards = [fixedCards.input].concat(layerCards, [fixedCards.categories]);
    webui.placeRows(byId('classifiers-network-stack'), cards);
    if (mode !== OWN) {
      return;
    }
    layers.forEach(function (layer, layerPos) {
      var words = ' layer ' + (layerPos + 1) + ', ' + kindName(layer.kind);
      webui.fillFields(layer.card, { number: (layerPos + 1) + '.', 'action-name': words });
      layer.card.querySelector('[data-action="up"]').hidden = layerPos === 0;
      layer.card.querySelector('[data-action="down"]').hidden = layerPos === layers.length - 1;
    });
    renderAddReason();
  }

  function renderMode() {
    byId(mode === OWN ? 'classifiers-network-own' : 'classifiers-network-ready-made').checked = true;
    byId('classifiers-network-own-part').hidden = mode !== OWN;
    byId('classifiers-network-palette').hidden = mode !== OWN;
    webui.setTextIfChanged(byId('classifiers-network-ready-made-note'), mode === READY_MADE
      ? 'To edit these layers, choose “My own” and start from “Ready-made network”.'
      : 'Build your network or start from a stack below. An empty box uses the default shown in grey.');
    renderStack();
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

  // Both preview and fresh training use this request. A missing layers field selects Ready-made.
  function networkRequest(datasetId, network) {
    var body = { dataset: datasetId, input_width: network.input_width, input_height: network.input_height };
    if (network.layers) {
      body.layers = network.layers;
    }
    return body;
  }

  function checkNetwork(datasetId, network, isCurrent) {
    var body = networkRequest(datasetId, network);
    function send(retryCount) {
      return webui.api.post('/api/networks/check', body).then(function (reply) {
        if (reply.network.input_width !== body.input_width || reply.network.input_height !== body.input_height) {
          throw new Error('The server checked a different input resolution. Check the network again.');
        }
        return reply.network;
      }, function (error) {
        if (error.code !== 'network_check_busy' || retryCount >= BUSY_RETRIES_MAX || !isCurrent()) {
          throw error;
        }
        return new Promise(function (resolve) {
          window.setTimeout(function () {
            resolve(isCurrent() ? send(retryCount + 1) : null);
          }, BUSY_RETRY_MS);
        });
      });
    }
    return send(0);
  }

  function scheduleCheck(delayMs) {
    check.serial += 1;
    check.answer = null;
    check.failure = '';
    window.clearTimeout(check.timer);
    var serial = check.serial;
    check.isPending = Boolean(view && view.dataset && view.canPreview);
    renderFigures();
    if (!check.isPending) {
      return;
    }
    check.timer = window.setTimeout(function () {
      sendCheck(serial);
    }, delayMs);
  }

  function sendCheck(serial) {
    function isCurrent() {
      return serial === check.serial;
    }
    var network = Object.assign({}, view.input, { layers: mode === OWN ? layers.map(layerRequest) : null });
    checkNetwork(view.datasetId, network, isCurrent).then(function (answer) {
      if (!isCurrent()) {
        return;
      }
      check.isPending = false;
      check.answer = answer;
      renderFigures();
    }, function (error) {
      if (!isCurrent()) {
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
    save();
    scheduleCheck(delayMs);
    rememberChoice(view.datasetId, view.input);
  }

  function onInputChange() {
    if (!view || !view.input) {
      return;
    }
    var width = byId('classifiers-network-width').valueAsNumber;
    var height = byId('classifiers-network-height').valueAsNumber;
    if (Object.is(view.input.input_width, width) && Object.is(view.input.input_height, height)) {
      return;
    }
    view.input = { input_width: width, input_height: height };
    renderInput();
    changed(TYPING_DELAY_MS);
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
    var current = view;
    var isAsked = layers.length > 0;
    var answer = isAsked ? webui.confirm({
      title: 'Replace your layers?',
      text: 'The ' + parts().count(layers.length, 'layer') + ' of your network ' + (layers.length === 1 ? 'is' : 'are') + ' replaced by the ' +
        parts().count(stack.layers.length, 'layer') + ' of "' + stack.name + '".',
      acceptLabel: 'Replace'
    }) : Promise.resolve(true);
    answer.then(function (isAccepted) {
      if (!isAccepted || view !== current) {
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

  function showUnavailable(text, dataset) {
    setState('unusable');
    webui.setTextIfChanged(byId('classifiers-network-unavailable-text'), text);
    setTransformLink(byId('classifiers-network-unavailable-transform'), dataset);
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
      parts().datasetResolutionText(dataset) + ' · ' +
      parts().count((dataset.categories || []).length, 'class', 'classes') + ' · ' +
      parts().count(trainingCount, 'picture') + ' for training · ' + heldOutCount.toLocaleString('en-US') + ' held out');
  }

  // Shows step 2 for the dataset datasetId.
  function open(datasetId) {
    ensureStarted();
    close();
    view = { datasetId: datasetId, dataset: null };
    var current = view;
    setState('loading');
    webui.setTextIfChanged(byId('classifiers-network-status'), 'Reading the dataset…');
    var datasetAnswer = webui.api.get(parts().datasetPath(datasetId)).then(function (reply) {
      return reply.dataset;
    }, function (error) {
      return { error: error };
    });
    Promise.all([loadVocabulary(), datasetAnswer]).then(function (answers) {
      if (view !== current) {
        return;
      }
      var dataset = answers[1];
      if (dataset.error) {
        showUnavailable(dataset.error.status === 404 ? NO_DATASET_TEXT
          : parts().failureText(dataset.error));
        return;
      }
      if (dataset.id !== datasetId) {
        showUnavailable(NO_DATASET_TEXT);
        return;
      }
      if (!parts().canTrainDataset(dataset)) {
        showUnavailable(parts().datasetTrainingReason(dataset), dataset);
        return;
      }
      var choice = historyChoice(dataset);
      if (!choice) {
        showUnavailable('The program cannot restore this network. Choose the network again.');
        return;
      }
      view.dataset = dataset;
      restoreEditor(choice);
      writeInput(choice);
      renderInput();
      renderHeader(dataset);
      renderPalette();
      renderMode();
      setState('ready');
      scheduleCheck(0);
    }, function (error) {
      if (view === current) {
        showUnavailable('The layer kinds could not be read: ' + parts().failureText(error));
      }
    });
  }

  function close() {
    if (!view) {
      return;
    }
    view = null;
    scheduleCheck(0);
    setTransformLink(byId('classifiers-network-transform'));
    setTransformLink(byId('classifiers-network-unavailable-transform'));
  }

  // ---------------------------------------------------------------- for step 3

  // Reading an older form must leave a newer edit available on Forward.
  function captureChoice(dataset) {
    var choice = historyChoice(dataset);
    return choice && vocabulary && !sizeProblem(choice) ? { kind: choice.mode,
      input_width: choice.input_width, input_height: choice.input_height,
      layers: choice.mode === OWN ? choice.layers.map(layerRequest) : null } : null;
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

  // Train from scratch takes the previous network unless the user chooses to keep a different stack.
  function takeNetwork(result, isCurrent) {
    var network = result.network;
    return loadVocabulary().then(function () {
      if (!isCurrent()) {
        return null;
      }
      if (sizeProblem(result)) {
        throw new Error('The program cannot restore the input resolution from this training.');
      }
      if (network && network.kind === READY_MADE) {
        mode = READY_MADE;
        save();
        return editorChoice(result.dataset.id, result);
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
        if (!isAccepted || !isCurrent()) {
          return null;
        }
        replaceLayers(serverLayers);
        mode = OWN;
        save();
        return editorChoice(result.dataset.id, result);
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
    renderNext();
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
    ['classifiers-network-width', 'classifiers-network-height'].forEach(function (id) {
      byId(id).addEventListener('input', onInputChange);
      byId(id).addEventListener('change', onInputChange);
    });
    byId('classifiers-network-reset').addEventListener('click', function () {
      writeInput(datasetInput(view.dataset));
      renderInput();
      changed(0);
    });
    var stepLinks = ['classifiers-train-network-link', 'classifiers-train-start-link', 'classifiers-network-start-link'];
    stepLinks.forEach(function (id) {
      byId(id).addEventListener('click', function (event) {
        if (!event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
          event.preventDefault();
          goTo(event.currentTarget.hash);
        }
      });
    });
    byId('classifiers-network-next').addEventListener('click', function () {
      if (view && view.dataset && !nextReason()) {
        goTo(parts().trainHash(view.datasetId), editorChoice(view.datasetId, view.input));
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
    goTo: goTo,
    inputText: inputText,
    mismatchReason: mismatchReason,
    setTransformLink: setTransformLink,
    checkNetwork: checkNetwork,
    networkRequest: networkRequest,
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
