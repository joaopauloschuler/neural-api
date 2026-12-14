/*
 * speak.js -- the Speak screen: the voice list of the chosen voice model, the
 * speed slider, and webui.createTaskScreen for POST /api/speech and the
 * clips of GET /api/outputs/speech.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var EXCERPT_CHARS = 80;

  // TWebUISpeechJob's load phases.
  var PHASE_RULES = [
    { pattern: /^Reading the voice model$/, text: 'Reading the voice model' },
    { pattern: /^Reading the pronunciation dictionaries$/, text: 'Reading the pronunciation dictionaries' }
  ];

  var textBox = byId('speak-text');
  var voiceSelect = byId('speak-voice');
  var speedSlider = byId('speak-speed');
  var speedValue = byId('speak-speed-value');
  var player = byId('speak-player');
  var resultNote = byId('speak-result-note');
  var wantedVoice = null;       // from the remembered form until the voice list arrives
  var hasSavedSpeed = false;    // the remembered form set the speed
  var shownVoicesKey = '';
  var limits = null;            // "limits" of the voice model in GET /api/checkpoints
  var taskScreen = null;

  function codePointCount(text) {
    return Array.from(text).length;
  }

  function showSpeed() {
    speedValue.textContent = Number(speedSlider.value).toFixed(1) + '×';
  }

  function voiceLabel(voice) {
    var parts = [voice.accent, voice.gender].filter(Boolean).join(', ');
    return voice.name + (parts ? ' · ' + parts : '');
  }

  // The voices of the voice model, its default voice first: once it is on
  // disk only the voices on disk (a missing optional voice file is skipped).
  function fillVoices(entry, isReady) {
    applyLimits(entry);
    var voices = ((entry && entry.voices) || []).filter(function (voice) {
      return voice.on_disk || !isReady;
    });
    voices.sort(function (voiceA, voiceB) {
      return (voiceB.id === entry.default_voice) - (voiceA.id === entry.default_voice);
    });
    var key = (isReady ? 'ready:' : 'all:') + voices.map(function (voice) {
      return voice.id;
    }).join(',');
    if (key === shownVoicesKey) {
      return;
    }
    shownVoicesKey = key;
    var keepVoice = wantedVoice || voiceSelect.value;
    voiceSelect.textContent = '';
    voices.forEach(function (voice) {
      var option = document.createElement('option');
      option.value = voice.id;
      option.textContent = voiceLabel(voice);
      voiceSelect.appendChild(option);
    });
    if (voices.some(function (voice) {
      return voice.id === keepVoice;
    })) {
      voiceSelect.value = keepVoice;
      wantedVoice = null;
    } else if (voices.length > 0) {
      // A remembered voice that is not on disk: the default voice instead.
      wantedVoice = null;
      voiceSelect.value = voices[0].id;
      taskScreen.rememberForm();
    }
  }

  // The slider range, its default and the text limit come from the server.
  function applyLimits(entry) {
    if (!entry || !entry.limits) {
      return;
    }
    limits = entry.limits;
    speedSlider.min = String(limits.speed_min);
    speedSlider.max = String(limits.speed_max);
    if (!hasSavedSpeed && entry.defaults && typeof entry.defaults.speed === 'number') {
      speedSlider.value = String(entry.defaults.speed);
    }
    showSpeed();
  }

  function readForm() {
    return {
      text: textBox.value,
      voice: wantedVoice || voiceSelect.value,
      speed: Number(speedSlider.value)
    };
  }

  function writeForm(values) {
    if (typeof values.text === 'string') {
      textBox.value = values.text;
    }
    if (typeof values.voice === 'string' && values.voice) {
      wantedVoice = values.voice;
      if (Array.prototype.some.call(voiceSelect.options, function (option) {
        return option.value === values.voice;
      })) {
        voiceSelect.value = values.voice;
        wantedVoice = null;
      }
    }
    if (typeof values.speed === 'number' && values.speed > 0) {
      speedSlider.value = String(values.speed);
      hasSavedSpeed = true;
    }
    showSpeed();
  }

  function validate(values) {
    if (values.text.trim() === '') {
      return 'Type the text to speak first.';
    }
    var charCount = codePointCount(values.text);
    if (limits && charCount > limits.max_text_chars) {
      return 'The text has ' + charCount.toLocaleString('en-US') + ' characters; the limit is ' +
        limits.max_text_chars.toLocaleString('en-US') + '. Shorten the text.';
    }
    if (!voiceSelect.value && webui.checkpoints.availability('speech').state === 'ready') {
      return 'No voice of this voice model is on this computer. Download the voice model again on the Models screen.';
    }
    return '';
  }

  function excerpt(text) {
    var characters = Array.from((text || '').replace(/\s+/g, ' ').trim());
    return characters.length > EXCERPT_CHARS
      ? characters.slice(0, EXCERPT_CHARS - 1).join('') + '…'
      : characters.join('');
  }

  function fileName(output) {
    return 'speech-' + output.id + '.wav';
  }

  function voiceName(output) {
    return (output.info && output.info.voice_name) || (output.settings && output.settings.voice) || '';
  }

  // True when the G2P cut, skipped or could not read part of the text.
  function hasSkippedText(info) {
    return !!(info && (info.truncated || info.skipped_symbols || info.unknown_word_count > 0));
  }

  function renderResult(output, isNew) {
    var settings = output.settings || {};
    webui.setTextIfChanged(byId('speak-result-text'), settings.text || '');
    resultNote.hidden = !hasSkippedText(output.info);
    if (player.getAttribute('src') !== output.url) {
      player.src = output.url;
    }
    if (isNew) {
      webui.taskScreen.playQuietly(player);
    }
  }

  // A row's play button: that clip goes into the result area and plays.
  function playOutput(output) {
    taskScreen.showResult(output, false);
    webui.taskScreen.playQuietly(player);
  }

  function renderItem(output) {
    return webui.taskScreen.audioClipRow(output, {
      excerpt: excerpt(output.settings && output.settings.text),
      detail: voiceName(output),
      duration: webui.taskScreen.clipDuration(output.info && output.info.duration_seconds)
    }, playOutput);
  }

  // The player keeps a deleted clip's URL; take it out before the server
  // answers 404 for it.
  function onDelete(output) {
    if (player.getAttribute('src') === output.url) {
      player.pause();
      player.removeAttribute('src');
      player.load();
    }
  }

  voiceSelect.textContent = '';
  showSpeed();
  speedSlider.addEventListener('input', showSpeed);
  voiceSelect.addEventListener('change', function () {
    wantedVoice = null;
  });

  taskScreen = webui.createTaskScreen({
    screen: 'speak',
    task: 'speech',
    kind: 'speech',
    endpoint: '/api/speech',
    submitLabel: 'Speak',
    failureTitle: 'The clip was not made.',
    doneAnnouncement: 'The clip is ready.',
    deleteTitle: 'Delete this clip?',
    deleteText: function (output) {
      return '"' + excerpt(output.settings && output.settings.text) + '" is deleted from this computer.';
    },
    deletedAnnouncement: 'Clip deleted.',
    deleteFailureTitle: 'The clip was not deleted.',
    stoppingText: 'Stopping…',
    keptText: function (maxKept) {
      return 'This computer keeps your newest ' + maxKept + ' clips; older ones are deleted automatically.';
    },
    fileName: fileName,
    phaseRules: PHASE_RULES,
    progressText: function (job) {
      if (job.state === 'running' && job.step_count > 0) {
        return 'Speaking part ' + job.step + ' of ' + job.step_count;
      }
      return '';
    },
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: function (values) {
      return { text: values.text, voice: values.voice, speed: values.speed };
    },
    renderResult: renderResult,
    renderItem: renderItem,
    onDelete: onDelete
  });

  byId('screen-speak').addEventListener('webui:checkpoint', function (event) {
    fillVoices(event.detail.entry, event.detail.state === 'ready');
    taskScreen.validate();
  });
})();
