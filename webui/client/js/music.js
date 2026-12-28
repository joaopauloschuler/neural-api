/*
 * music.js -- the Music screen: the description, the length slider, the number
 * of clips, the Advanced settings (empty box = the model's default), and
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
  var agentButton = byId('music-agent');
  var reuseNote = byId('music-reuse-note');
  var behindVoiceError = byId('music-behind-voice-error');
  var lengthSlider = byId('music-length');
  // The model's default length until the user or the remembered form sets one.
  var lengthDefault = webui.defaultedSlider(lengthSlider, showLength, true);
  var lengthValue = byId('music-length-value');
  var clipCount = webui.taskScreen.countChoice('music', 'clips');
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
    agentButton.disabled = !limits.max_prompt_chars;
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
      seconds: Number(lengthSlider.value),
      count: clipCount.count()
    });
  }

  function writeForm(values) {
    if (typeof values.prompt === 'string') {
      promptBox.value = values.prompt;
    }
    if (typeof values.seconds === 'number' && values.seconds > 0) {
      lengthDefault.setChosen(values.seconds);
    }
    clipCount.write(values.count);
    if (values.seedMode || values.seed !== undefined || ADVANCED_FIELDS.some(function (field) {
      return values[field.key] !== undefined;
    })) {
      advanced.write(values, false);
    }
    showLength();
  }

  function descriptionProblem(description) {
    if (description.trim() === '') {
      return 'Describe the music first.';
    }
    var charCount = Array.from(description).length;
    if (limits && charCount > limits.max_prompt_chars) {
      return webui.tooLongReason('The description', charCount, limits.max_prompt_chars);
    }
    return '';
  }

  function validate(values) {
    return descriptionProblem(values.prompt) || advanced.reason(values) || clipCount.seedReason(values, limits);
  }

  function descriptionPrompt(request) {
    var current = promptBox.value.trim();
    if (!current && !request) {
      return '';
    }
    return [
      'Write a clear instrumental music description for a ' + lengthSlider.value + '-second clip.',
      'Keep the original intent. Describe the instruments, mood and rhythm in concrete words.',
      'Return only the revised description as plain text, at most ' + limits.max_prompt_chars + ' characters.',
      current && 'Current description: ' + JSON.stringify(current),
      request && 'Requested changes: ' + JSON.stringify(request)
    ].filter(Boolean).join('\n');
  }

  function reviewDescription(text) {
    var error = descriptionProblem(text);
    return error ? { error: error } : {
      current: promptBox.value || 'No description yet',
      proposed: text,
      settings: { prompt: text }
    };
  }

  function hideReuseNote() {
    reuseNote.hidden = true;
  }

  function requestBody(values) {
    hideReuseNote();
    return advanced.addToBody(values, { prompt: values.prompt, seconds: values.seconds });
  }

  // info has the actual seed and model defaults, but rounds guidance and temperature.
  function recordedNumber(output, key) {
    var requested = (output.settings || {})[key];
    var resolved = (output.info || {})[key];
    if (key === 'seed' && Number.isInteger(resolved)) {
      return resolved;
    }
    if (Number.isFinite(requested)) {
      return requested;
    }
    return Number.isFinite(resolved) ? resolved : '';
  }

  function settingsFromOutput(output) {
    var seed = recordedNumber(output, 'seed');
    var hasSeed = Number.isInteger(seed) && seed >= 0;
    var values = {
      prompt: (output.settings || {}).prompt || '',
      seedMode: hasSeed ? 'fixed' : 'random',
      seed: hasSeed ? seed : ''
    };
    var checkpoint = output.checkpoint || {};
    var isOnDisk = webui.checkpoints.onDisk('music').some(function (entry) {
      return entry.id === checkpoint.id;
    });
    reuseNote.hidden = isOnDisk;
    if (!isOnDisk) {
      reuseNote.textContent = 'The original model is unavailable. Only the description and seed settings changed.';
      webui.announce(reuseNote.textContent);
      return values;
    }
    webui.checkpoints.select('music', checkpoint.id);
    values.seconds = recordedNumber(output, 'seconds');
    ADVANCED_FIELDS.forEach(function (field) {
      values[field.key] = recordedNumber(output, field.key);
    });
    return values;
  }

  function fileName(output) {
    return webui.taskScreen.savedBase(output, 'music-' + output.id) + '.wav';
  }

  function renderResult(output) {
    webui.setAlertText(behindVoiceError, '');
    webui.setTextIfChanged(byId('music-result-text'), (output.settings && output.settings.prompt) || '');
    var parts = [(output.checkpoint || {}).name];
    var seconds = recordedNumber(output, 'seconds');
    if (seconds !== '') {
      parts.push(secondsText(seconds));
    }
    ADVANCED_FIELDS.forEach(function (field) {
      var value = recordedNumber(output, field.key);
      if (value !== '') {
        parts.push(byId(field.inputId).labels[0].textContent + ' ' + value);
      }
    });
    webui.setTextIfChanged(byId('music-result-detail'), parts.filter(Boolean).join(' · '));
  }

  function renderItem(output) {
    var prompt = webui.taskScreen.excerpt(output.settings && output.settings.prompt);
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.shownName(output, prompt),
      detail: webui.taskScreen.namedDetail(output, prompt, (output.checkpoint && output.checkpoint.name) || ''),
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
      return '"' + webui.taskScreen.excerpt(output.settings && output.settings.prompt) + '" is deleted from the server.';
    },
    deletedAnnouncement: 'Clip deleted.',
    deleteFailureTitle: 'The clip was not deleted.',
    stoppingText: 'Stopping…',
    keptNoun: 'music clips',
    fileName: fileName,
    phaseRules: PHASE_RULES,
    // The server's words: each step ("6 of 10 seconds of music made"), a rebuild
    // ("Preparing the model for this request") and the end ("Finishing the clip").
    progressText: webui.taskScreen.jobDetailText,
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    batchBodies: clipCount.bodies,
    batchPartName: 'Clip',
    settingsFromOutput: settingsFromOutput,
    hideReuseNote: hideReuseNote,
    hasMp3: true,
    playerId: 'music-player',
    compareClips: true,
    resultActionIds: { reuse: 'music-reuse', remove: 'music-delete' },
    nameLineId: 'music-result-name',
    seedLineId: 'music-result-seed',
    useSeed: advanced.useSeed,
    renderResult: renderResult,
    renderItem: renderItem
  });

  agentButton.addEventListener('click', function () {
    webui.openAgentDialog(agentButton, {
      title: 'Improve description with an AI agent',
      requestLabel: promptBox.value.trim() ? 'What would you like to change? (optional)' : 'Describe the music',
      requestHint: 'Add a slow beat and bring out the piano',
      prompt: descriptionPrompt,
      replyHint: 'The new description only, up to ' + limits.max_prompt_chars + ' characters',
      review: reviewDescription,
      applyLabel: 'Use description',
      apply: taskScreen.applySettings
    });
  });
  byId('music-behind-voice').addEventListener('click', function () {
    var output = taskScreen.currentOutput();
    webui.soundMixScreen.openClip('music', output, fileName(output), byId('music-player'), behindVoiceError);
  });
  byId('screen-music').addEventListener('webui:checkpoint', function (event) {
    applyLimits(event.detail.entry);
    taskScreen.validate();
  });
})();
