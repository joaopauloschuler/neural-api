/*
 * music.js -- the Music screen: the description, the length slider and the
 * Advanced settings (empty box = the model's default), and
 * webui.createTaskScreen for POST /api/music and the clips of
 * GET /api/outputs/music. Ranges and defaults come from the music model's
 * "limits" and "defaults" in GET /api/checkpoints.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // TWebUIMusicJob's load phases.
  var PHASE_RULES = [
    { pattern: /^Reading the settings$/, text: 'Reading the settings' },
    { pattern: /^Reading the word list$/, text: 'Reading the word list' },
    { pattern: /^Reading the EnCodec decoder$/, text: 'Reading the sound decoder' },
    { pattern: /^Reading the T5 text encoder$/, text: 'Reading the text encoder' },
    { pattern: /^Reading the MusicGen decoder$/, text: 'Reading the music decoder' }
  ];

  // The Advanced boxes; the range comes from limits.<key>_min / _max.
  var ADVANCED_FIELDS = [
    { key: 'guidance', inputId: 'music-guidance', isInteger: false },
    { key: 'top_k', inputId: 'music-top-k', isInteger: true },
    { key: 'temperature', inputId: 'music-temperature', isInteger: false }
  ];

  var promptBox = byId('music-prompt');
  var lengthSlider = byId('music-length');
  // The model's default length until the user or the remembered form sets one.
  var lengthDefault = webui.defaultedSlider(lengthSlider, function () {
    showLength();
  });
  var lengthValue = byId('music-length-value');
  var seedRandom = byId('music-seed-random');
  var seedFixed = byId('music-seed-fixed');
  var seedBox = byId('music-seed');
  var limits = null;            // "limits" of the music model in GET /api/checkpoints
  var taskScreen = null;

  function secondsText(seconds) {
    return seconds + (seconds === 1 ? ' second' : ' seconds');
  }

  // Empty until the range is known: the slider's own range is not the model's.
  function showLength() {
    lengthValue.textContent = limits ? secondsText(Number(lengthSlider.value)) : '';
  }

  function showSeedMode() {
    seedBox.disabled = !seedFixed.checked;
  }

  // Slider range, box ranges, the default length and the placeholders.
  function applyLimits(entry) {
    if (!entry || !entry.limits) {
      return;
    }
    limits = entry.limits;
    var defaults = entry.defaults || {};
    lengthSlider.min = String(limits.seconds_min);
    lengthSlider.max = String(limits.seconds_max);
    byId('music-length-min').textContent = limits.seconds_min + ' s';
    byId('music-length-max').textContent = limits.seconds_max + ' s';
    if (typeof defaults.seconds === 'number') {
      lengthDefault.setDefault(defaults.seconds);
    }
    showLength();
    ADVANCED_FIELDS.forEach(function (fieldInfo) {
      var box = byId(fieldInfo.inputId);
      box.min = String(limits[fieldInfo.key + '_min']);
      box.max = String(limits[fieldInfo.key + '_max']);
      box.placeholder = typeof defaults[fieldInfo.key] === 'number'
        ? webui.formatSettingValue(defaults[fieldInfo.key]) : 'Model default';
    });
    seedBox.max = String(limits.seed_max);
  }

  function readForm() {
    var values = {
      prompt: promptBox.value,
      seconds: Number(lengthSlider.value),
      seedMode: seedFixed.checked ? 'fixed' : 'random',
      seed: seedBox.value.trim()
    };
    ADVANCED_FIELDS.forEach(function (fieldInfo) {
      values[fieldInfo.key] = byId(fieldInfo.inputId).value.trim();
    });
    return values;
  }

  function writeForm(values) {
    if (typeof values.prompt === 'string') {
      promptBox.value = values.prompt;
    }
    if (typeof values.seconds === 'number' && values.seconds > 0) {
      lengthDefault.setChosen(values.seconds);
    }
    ADVANCED_FIELDS.forEach(function (fieldInfo) {
      var value = values[fieldInfo.key];
      if (typeof value === 'string' || typeof value === 'number') {
        byId(fieldInfo.inputId).value = String(value);
      }
    });
    if (values.seedMode === 'fixed' || values.seedMode === 'random') {
      seedFixed.checked = values.seedMode === 'fixed';
      seedRandom.checked = !seedFixed.checked;
    }
    if (typeof values.seed === 'string' || typeof values.seed === 'number') {
      seedBox.value = String(values.seed);
    }
    showLength();
    showSeedMode();
    // Values the user set under Advanced stay in sight after a reload.
    if (seedFixed.checked || ADVANCED_FIELDS.some(function (fieldInfo) {
      return byId(fieldInfo.inputId).value !== '';
    })) {
      byId('music-advanced').open = true;
    }
  }

  function validate(values) {
    if (values.prompt.trim() === '') {
      return 'Describe the music first.';
    }
    var charCount = Array.from(values.prompt).length;
    if (limits && charCount > limits.max_prompt_chars) {
      return 'The description has ' + charCount.toLocaleString('en-US') + ' characters; the limit is ' +
        limits.max_prompt_chars.toLocaleString('en-US') + '. Shorten it.';
    }
    var badField = ADVANCED_FIELDS.filter(function (fieldInfo) {
      return !webui.readNumberBox(byId(fieldInfo.inputId), fieldInfo.isInteger).isValid;
    })[0];
    if (badField) {
      return webui.numberBoxReason(byId(badField.inputId), badField.isInteger, 'under Advanced');
    }
    seedBox.classList.remove('is-invalid');
    if (values.seedMode === 'fixed' && webui.readNumberBox(seedBox, true).value === null) {
      seedBox.classList.add('is-invalid');
      return 'Type a whole number as the seed under Advanced, or choose Random.';
    }
    return '';
  }

  // Only the Advanced values the user typed are sent; a Random seed is left out.
  function requestBody(values) {
    var body = { prompt: values.prompt, seconds: values.seconds };
    ADVANCED_FIELDS.forEach(function (fieldInfo) {
      if (values[fieldInfo.key] !== '') {
        body[fieldInfo.key] = Number(values[fieldInfo.key]);
      }
    });
    if (values.seedMode === 'fixed' && values.seed !== '') {
      body.seed = Number(values.seed);
    }
    return body;
  }

  // "Use this seed": Fixed, with the seed of the clip shown, under Advanced.
  function useSeed(seed) {
    byId('music-advanced').open = true;
    seedFixed.checked = true;
    seedRandom.checked = false;
    seedBox.value = String(seed);
    showSeedMode();
    return seedBox;
  }

  function renderResult(output) {
    webui.setTextIfChanged(byId('music-result-text'), (output.settings && output.settings.prompt) || '');
  }

  function renderItem(output) {
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(output.settings && output.settings.prompt),
      detail: (output.checkpoint && output.checkpoint.name) || '',
      duration: webui.taskScreen.clipDuration(output.info && output.info.duration_seconds)
    });
  }

  seedRandom.addEventListener('change', showSeedMode);
  seedFixed.addEventListener('change', function () {
    showSeedMode();
    if (seedFixed.checked) {
      seedBox.focus();
    }
  });
  showSeedMode();

  taskScreen = webui.createTaskScreen({
    screen: 'music',
    task: 'music',
    kind: 'music',
    endpoint: '/api/music',
    submitLabel: 'Generate',
    failureTitle: 'The music was not made.',
    doneAnnouncement: 'The music is ready.',
    deleteTitle: 'Delete this clip?',
    deleteText: function (output) {
      return '"' + webui.taskScreen.excerpt(output.settings && output.settings.prompt) + '" is deleted from this computer.';
    },
    deletedAnnouncement: 'Clip deleted.',
    deleteFailureTitle: 'The clip was not deleted.',
    stoppingText: 'Stopping…',
    keptText: function (maxKept) {
      return 'This computer keeps your newest ' + maxKept + ' music clips; older ones are deleted automatically.';
    },
    fileName: function (output) {
      return 'music-' + output.id + '.wav';
    },
    phaseRules: PHASE_RULES,
    // The server words each step ("Generated 6 of 10 seconds"), a rebuild for
    // another token count or length ("Preparing the model for this request")
    // and the end ("Finishing the clip").
    progressText: function (job) {
      return job.state === 'running' ? job.detail || '' : '';
    },
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    playerId: 'music-player',
    seedLineId: 'music-result-seed',
    useSeed: useSeed,
    renderResult: renderResult,
    renderItem: renderItem
  });

  byId('screen-music').addEventListener('webui:checkpoint', function (event) {
    applyLimits(event.detail.entry);
    taskScreen.validate();
  });
})();
