/*
 * synth-sound.js -- the Synth Sound screen (no model): one sound effect with its
 * duration, pitch and intensity, rendered by POST /api/synth through
 * webui.createTaskScreen (kind "synth_sound", config.task null).
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var soundSearch = byId('synth-sound-search');
  var soundMatches = byId('synth-sound-matches');
  var soundSelect = byId('synth-sound-select');
  var soundDescription = byId('synth-sound-description');
  var resetButton = byId('synth-sound-reset');
  var seedBox = byId('synth-sound-seed');
  var catalogueProblem = byId('synth-sound-catalogue-problem');
  var catalogueProblemText = byId('synth-sound-catalogue-problem-text');
  var catalogueRetry = byId('synth-sound-catalogue-retry');
  var SLIDERS = ['duration', 'pitch', 'intensity'];
  var sliderControls = {};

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
      return webui.taskScreen.clipDuration(value, true);
    }
    if (name === 'pitch') {
      return (value > 0 ? '+' : '') + value + (Math.abs(value) === 1 ? ' semitone' : ' semitones');
    }
    return String(value);
  }

  function showSliderValues() {
    SLIDERS.forEach(function (name) {
      var slider = sliderOf(name);
      var text = valueText(name, Number(slider.value));
      byId('synth-sound-' + name + '-value').textContent = text;
      slider.setAttribute('aria-valuetext', text);
    });
  }

  // Apply the catalogue ranges before assigning the requested values or their defaults.
  function applySound(sound, values) {
    soundSelect.value = sound.name;
    soundDescription.textContent = sound.description + (sound.use ? ' Try it for ' + sound.use + '.' : '');
    seedBox.placeholder = String(sound.seed.default);
    seedBox.dataset.min = String(sound.seed.low);
    seedBox.dataset.max = String(sound.seed.high);
    seedBox.value = typeof values.seed === 'string' || typeof values.seed === 'number' ? String(values.seed) : '';
    if (seedBox.value !== '') {
      byId('synth-sound-advanced').open = true;
    }
    SLIDERS.forEach(function (name) {
      var setting = settingOf(sound, name);
      var slider = sliderOf(name);
      slider.min = String(setting.low);
      slider.max = String(setting.high);
      byId('synth-sound-' + name + '-min').textContent = valueText(name, setting.low);
      byId('synth-sound-' + name + '-max').textContent = valueText(name, setting.high);
      sliderControls[name].setChosen(Number.isFinite(values[name]) ? values[name] : setting.default);
    });
    showSliderValues();
  }

  // ------------------------------------------------------------ form

  function readForm() {
    if (pendingSound) {
      return pendingSound;
    }
    var values = {
      seed: seedBox.value.trim(),
      sound: soundSelect.value
    };
    SLIDERS.forEach(function (name) {
      values[name] = Number(sliderOf(name).value);
    });
    return values;
  }

  function writeForm(values) {
    if (!catalogue) {
      pendingSound = values;
      return;
    }
    var sound = soundOf(values.sound);
    if (sound) {
      clearSearch();
      applySound(sound, values);
    }
  }

  function validate(values) {
    if (!catalogue) {
      return isCatalogueFailed ? 'The list of sounds could not be loaded; press Try again in the warning above.' :
        'The list of sounds is loading.';
    }
    if (!values.sound) {
      return 'Choose a sound first.';
    }
    var seed = webui.readNumberBox(seedBox, true);
    webui.setTextIfChanged(byId('synth-sound-seed-value'), !seed.isValid ? 'Invalid seed' :
      'Seed ' + (seed.value === null ? seedBox.placeholder + ' (default)' : seed.value));
    if (!seed.isValid) {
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
    return soundName((output.settings || {}).sound || 'sound');
  }

  function outputDetail(output) {
    var settings = output.settings || {};
    return [
      Number.isFinite(settings.pitch) && valueText('pitch', settings.pitch),
      Number.isFinite(settings.intensity) && 'intensity ' + settings.intensity,
      Number.isInteger(settings.seed) && 'seed ' + settings.seed
    ].filter(Boolean).join(' · ');
  }

  function outputDuration(output) {
    var seconds = output.info && output.info.duration_seconds;
    return valueText('duration', Number.isFinite(seconds) ? seconds : (output.settings || {}).duration);
  }

  function renderResult(output) {
    var parts = [outputName(output), outputDuration(output), outputDetail(output)];
    webui.setTextIfChanged(byId('synth-sound-result-text'), parts.filter(Boolean).join(' · '));
  }

  function renderItem(output) {
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(outputName(output)),
      detail: outputDetail(output),
      duration: outputDuration(output)
    });
  }

  // ------------------------------------------------------------ sounds

  function soundName(name) {
    return name.replace(/_/g, ' ');
  }

  function clearSearch() {
    soundSearch.value = '';
    soundMatches.textContent = '';
    byId('synth-sound-match-count').textContent = '';
  }

  // Searching leaves the selected sound and all its settings alone until a choice.
  function searchSounds() {
    soundMatches.textContent = '';
    var count = byId('synth-sound-match-count');
    var words = soundName(soundSearch.value.toLowerCase()).split(/\s+/).filter(Boolean);
    if (!words.length) {
      count.textContent = '';
      return;
    }
    var matches = catalogue.sounds.filter(function (sound) {
      var text = [soundName(sound.name), sound.description, sound.use].join(' ').toLowerCase();
      return words.every(function (word) {
        return text.includes(word);
      });
    });
    count.textContent = matches.length === 0 ? 'No matching sounds. Try another word.' :
      matches.length + (matches.length === 1 ? ' match' : ' matches');
    matches.forEach(function (sound) {
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'btn btn-sm btn-outline-secondary';
      button.textContent = soundName(sound.name);
      button.title = sound.use || sound.description;
      button.addEventListener('click', function () {
        if (soundSelect.value !== sound.name) {
          taskScreen.applySettings({ sound: sound.name });
        } else {
          clearSearch();
          soundSelect.focus();
        }
      });
      soundMatches.appendChild(button);
    });
  }

  function fillCatalogue(reply) {
    catalogue = reply;
    soundSelect.textContent = '';
    reply.sounds.forEach(function (sound) {
      var option = document.createElement('option');
      option.value = sound.name;
      option.textContent = soundName(sound.name);
      soundSelect.appendChild(option);
    });
    var saved = pendingSound;
    pendingSound = null;
    soundSearch.disabled = !reply.sounds.length;
    resetButton.disabled = !reply.sounds.length;
    seedBox.disabled = !reply.sounds.length;
    SLIDERS.forEach(function (name) {
      sliderOf(name).disabled = !reply.sounds.length;
    });
    if (reply.sounds.length) {
      writeForm(saved && soundOf(saved.sound) ? saved : { sound: soundSelect.value });
    }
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
      return '"' + outputName(output) + '" is deleted from the server.';
    },
    deletedAnnouncement: 'Sound deleted.',
    deleteFailureTitle: 'The sound was not deleted.',
    stoppingText: 'Stopping…',
    keptText: function (maxKept) {
      return 'The server keeps your newest ' + maxKept + ' sounds; older ones are deleted automatically.';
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
    writeForm({ sound: soundSelect.value });
  });
  resetButton.addEventListener('click', function () {
    taskScreen.applySettings({ sound: soundSelect.value });
    webui.announce('Restored the defaults for ' + soundName(soundSelect.value) + '.');
  });
  webui.bindSearchShortcut(byId('screen-synth-sound'), soundSearch);
  soundSearch.addEventListener('input', searchSounds);
  soundSearch.addEventListener('keydown', function (event) {
    if (event.key === 'Enter' && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      if (soundMatches.childElementCount === 1) {
        soundMatches.firstElementChild.click();
      } else if (soundMatches.firstElementChild) {
        soundMatches.firstElementChild.focus();
      }
    } else if (event.key === 'Escape') {
      clearSearch();
    }
  });
  SLIDERS.forEach(function (name) {
    sliderControls[name] = webui.defaultedSlider(sliderOf(name), showSliderValues, true);
  });
  catalogueRetry.addEventListener('click', loadCatalogue);
  loadCatalogue();
})();
