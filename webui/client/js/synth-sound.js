/*
 * synth-sound.js -- the Synth Sound screen (no model): one sound effect with its
 * duration, pitch and intensity, rendered by POST /api/synth through
 * webui.createTaskScreen (kind "synth_sound", config.task null).
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var soundSelect = byId('synth-sound-select');
  var soundDescription = byId('synth-sound-description');
  var seedBox = byId('synth-sound-seed');
  var catalogueProblem = byId('synth-sound-catalogue-problem');
  var catalogueProblemText = byId('synth-sound-catalogue-problem-text');
  var catalogueRetry = byId('synth-sound-catalogue-retry');
  var SLIDERS = ['duration', 'pitch', 'intensity'];

  var catalogue = null;          // GET /api/synth/catalogue
  var isCatalogueFailed = false; // the last load of the catalogue failed
  var pendingSound = null;       // remembered sound values, until the catalogue lists the sounds
  var taskScreen = null;

  function sliderOf(name) {
    return byId('synth-sound-' + name);
  }

  function soundOf(name) {
    return ((catalogue && catalogue.sounds) || []).filter(function (sound) {
      return sound.name === name;
    })[0] || null;
  }

  function settingOf(sound, name) {
    return sound.settings.filter(function (setting) {
      return setting.name === name;
    })[0];
  }

  function valueText(name, value) {
    if (name === 'duration') {
      return value + ' s';
    }
    if (name === 'pitch') {
      return (value > 0 ? '+' : '') + value + (Math.abs(value) === 1 ? ' semitone' : ' semitones');
    }
    return String(value);
  }

  function showSliderValues() {
    SLIDERS.forEach(function (name) {
      byId('synth-sound-' + name + '-value').textContent = valueText(name, Number(sliderOf(name).value));
    });
  }

  // The sound's ranges on the sliders and its seed as the placeholder; ResetValues: its defaults too.
  function applySound(isResetValues) {
    var sound = soundOf(soundSelect.value);
    seedBox.placeholder = String((sound && sound.seed.default) || 1);
    if (!sound) {
      soundDescription.textContent = '';
      return;
    }
    soundDescription.textContent = sound.description + (sound.use ? ' Use: ' + sound.use + '.' : '');
    SLIDERS.forEach(function (name) {
      var setting = settingOf(sound, name);
      var slider = sliderOf(name);
      slider.min = String(setting.low);
      slider.max = String(setting.high);
      byId('synth-sound-' + name + '-min').textContent = valueText(name, setting.low);
      byId('synth-sound-' + name + '-max').textContent = valueText(name, setting.high);
      if (isResetValues) {
        slider.value = String(setting.default);
      }
    });
    showSliderValues();
  }

  // ------------------------------------------------------------ form

  function readForm() {
    var values = {
      seed: seedBox.value.trim(),
      sound: soundSelect.value || (pendingSound && pendingSound.sound) || ''
    };
    SLIDERS.forEach(function (name) {
      values[name] = Number(sliderOf(name).value);
    });
    return values;
  }

  function writeForm(values) {
    if (typeof values.seed === 'string' || typeof values.seed === 'number') {
      seedBox.value = String(values.seed);
    }
    if (typeof values.sound === 'string' && values.sound !== '') {
      pendingSound = values;
      applyPendingSound();
    }
    if (seedBox.value !== '') {
      byId('synth-sound-advanced').open = true;
    }
  }

  function applyPendingSound() {
    if (!pendingSound || !soundOf(pendingSound.sound)) {
      return;
    }
    soundSelect.value = pendingSound.sound;
    applySound(true);
    SLIDERS.forEach(function (name) {
      if (typeof pendingSound[name] === 'number') {
        sliderOf(name).value = String(pendingSound[name]);
      }
    });
    pendingSound = null;
    showSliderValues();
  }

  function validate(values) {
    if (!catalogue) {
      return isCatalogueFailed ? 'The list of sounds could not be loaded; press Try again in the warning above.' :
        'The list of sounds is loading.';
    }
    if (!values.sound) {
      return 'Choose a sound first.';
    }
    if (!webui.readNumberBox(seedBox, true).isValid) {
      return webui.numberBoxReason(seedBox, true, 'under Advanced', 'the sound\'s default');
    }
    return '';
  }

  function requestBody(values) {
    var body = { sound: values.sound, duration: values.duration, pitch: values.pitch, intensity: values.intensity };
    var seed = webui.readNumberBox(seedBox, true).value;
    if (seed !== null) {
      body.seed = seed;
    }
    return body;
  }

  // ------------------------------------------------------------ outputs

  function outputName(output) {
    return (output.settings || {}).sound || 'sound';
  }

  function outputDetail(output) {
    var pitch = (output.settings || {}).pitch;
    return typeof pitch === 'number' ? valueText('pitch', pitch) : '';
  }

  function renderResult(output) {
    var info = output.info || {};
    var parts = [outputName(output), outputDetail(output)];
    if (typeof info.duration_seconds === 'number') {
      parts.push(info.duration_seconds.toFixed(1) + ' s');
    }
    if (typeof (output.settings || {}).seed === 'number') {
      parts.push('seed ' + output.settings.seed);
    }
    webui.setTextIfChanged(byId('synth-sound-result-text'), parts.filter(Boolean).join(' · '));
  }

  function renderItem(output) {
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(outputName(output)),
      detail: outputDetail(output),
      duration: webui.taskScreen.clipDuration(output.info && output.info.duration_seconds)
    });
  }

  // ------------------------------------------------------------ sounds

  function fillCatalogue(reply) {
    catalogue = reply;
    soundSelect.textContent = '';
    reply.sounds.forEach(function (sound) {
      var option = document.createElement('option');
      option.value = sound.name;
      option.textContent = sound.name.replace(/_/g, ' ');
      soundSelect.appendChild(option);
    });
    applySound(true);
    applyPendingSound();
    taskScreen.validate();
  }

  function loadCatalogue() {
    var hadFocus = document.activeElement === catalogueRetry;
    isCatalogueFailed = false;
    catalogueProblem.hidden = true;
    if (hadFocus) {
      soundSelect.focus();
    }
    webui.api.get('/api/synth/catalogue').then(function (reply) {
      fillCatalogue(reply);
    }, function (error) {
      isCatalogueFailed = true;
      catalogueProblemText.textContent = 'The list of sounds could not be loaded: ' + error.message;
      catalogueProblem.hidden = false;
      taskScreen.validate();
    });
  }

  // ------------------------------------------------------------ start

  taskScreen = webui.createTaskScreen({
    screen: 'synth-sound',
    task: null,
    kind: 'synth_sound',
    endpoint: '/api/synth',
    submitLabel: 'Render',
    failureTitle: 'The sound was not made.',
    doneAnnouncement: 'The sound is ready.',
    deleteTitle: 'Delete this sound?',
    deleteText: function (output) {
      return '"' + outputName(output) + '" is deleted from this computer.';
    },
    deletedAnnouncement: 'Sound deleted.',
    deleteFailureTitle: 'The sound was not deleted.',
    stoppingText: 'Stopping…',
    keptText: function (maxKept) {
      return 'This computer keeps your newest ' + maxKept + ' sounds; older ones are deleted automatically.';
    },
    fileName: function (output) {
      return 'sound-' + output.id + '.wav';
    },
    phaseRules: [],
    progressText: webui.taskScreen.jobDetailText,
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    reuseFocus: function () {
      return soundSelect;
    },
    hasMp3: true,
    playerId: 'synth-sound-player',
    resultActionIds: { reuse: 'synth-sound-reuse', remove: 'synth-sound-delete' },
    renderResult: renderResult,
    renderItem: renderItem
  });

  soundSelect.addEventListener('change', function () {
    applySound(true);
  });
  SLIDERS.forEach(function (name) {
    sliderOf(name).addEventListener('input', showSliderValues);
  });
  catalogueRetry.addEventListener('click', loadCatalogue);
  showSliderValues();
  loadCatalogue();
})();
