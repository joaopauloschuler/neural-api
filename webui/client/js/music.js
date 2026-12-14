/*
 * music.js -- the Music screen: the description, the length slider and the
 * Advanced settings (empty box = the model's default), and
 * webui.createTaskScreen for POST /api/music and the clips of
 * GET /api/outputs/music. Ranges and defaults come from the music model's
 * "limits" and "defaults" in GET /api/checkpoints/<id>.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // TWebUIMusicJob's three model parts, in the order a load reads them.
  var PHASE_RULES = [
    { pattern: /^Reading the EnCodec decoder$/, text: 'Reading the model (part 1 of 3)' },
    { pattern: /^Reading the T5 text encoder$/, text: 'Reading the model (part 2 of 3)' },
    { pattern: /^Reading the MusicGen decoder$/, text: 'Reading the model (part 3 of 3)' }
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
  var advanced = webui.taskScreen.advancedSettings('music', ADVANCED_FIELDS);
  var limits = null;            // "limits" of the music model in GET /api/checkpoints/<id>
  var taskScreen = null;

  function secondsText(seconds) {
    return seconds + (seconds === 1 ? ' second' : ' seconds');
  }

  // Empty until the range is known: the slider's own range is not the model's.
  function showLength() {
    lengthValue.textContent = limits ? secondsText(Number(lengthSlider.value)) : '';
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
    advanced.applyLimits(limits, defaults);
  }

  function readForm() {
    return advanced.read({
      prompt: promptBox.value,
      seconds: Number(lengthSlider.value)
    });
  }

  function writeForm(values) {
    if (typeof values.prompt === 'string') {
      promptBox.value = values.prompt;
    }
    if (typeof values.seconds === 'number' && values.seconds > 0) {
      lengthDefault.setChosen(values.seconds);
    }
    advanced.write(values, false);
    showLength();
  }

  function validate(values) {
    if (values.prompt.trim() === '') {
      return 'Describe the music first.';
    }
    var charCount = Array.from(values.prompt).length;
    if (limits && charCount > limits.max_prompt_chars) {
      return webui.tooLongReason('The description', charCount, limits.max_prompt_chars);
    }
    return advanced.reason(values);
  }

  function requestBody(values) {
    return advanced.addToBody(values, { prompt: values.prompt, seconds: values.seconds });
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
    // The server's words: each step ("6 of 10 seconds of music made"), a rebuild
    // ("Preparing the model for this request") and the end ("Finishing the clip").
    progressText: function (job) {
      return job.state === 'running' ? job.detail || '' : '';
    },
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    playerId: 'music-player',
    resultActionIds: { remove: 'music-delete' },
    seedLineId: 'music-result-seed',
    useSeed: advanced.useSeed,
    renderResult: renderResult,
    renderItem: renderItem
  });

  byId('screen-music').addEventListener('webui:checkpoint', function (event) {
    applyLimits(event.detail.entry);
    taskScreen.validate();
  });
})();
