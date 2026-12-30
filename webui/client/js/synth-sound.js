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
  var agentButton = byId('synth-sound-agent');
  var seedBox = byId('synth-sound-seed');
  var catalogueProblem = byId('synth-sound-catalogue-problem');
  var catalogueProblemText = byId('synth-sound-catalogue-problem-text');
  var catalogueRetry = byId('synth-sound-catalogue-retry');
  var SLIDERS = ['duration', 'pitch', 'intensity'];
  var SOUND_NUMBERS = SLIDERS.concat('seed');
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
    if (name === 'seed') {
      return sound.seed;
    }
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

  // ------------------------------------------------------------ ask an agent

  function catalogueLine(sound) {
    var columns = SOUND_NUMBERS.map(function (name) {
      var setting = settingOf(sound, name);
      return setting.default + ' [' + setting.low + ', ' + setting.high + ']';
    });
    return [sound.name, sound.use || sound.description].concat(columns).join(' | ');
  }

  function soundPrompt(request) {
    if (!request) {
      return '';
    }
    var current = readForm();
    if (seedBox.classList.contains('is-invalid')) {
      delete current.seed;
    } else {
      current.seed = current.seed === '' ? soundOf(current.sound).seed.default : Number(current.seed);
    }
    return [
      'Choose one sound effect from the catalogue for this request: ' + JSON.stringify(request),
      'Current settings: ' + JSON.stringify(current),
      'Return only one flat JSON object. Use "sound" with an exact catalogue name and numbers for ' +
        '"duration" (seconds), "pitch" (semitones), "intensity" (higher is brighter) and "seed" (integer).',
      'Keep each number in range. Omitted numbers use that sound’s defaults. Include no other fields.',
      'Each number below shows the default followed by [minimum, maximum].',
      'sound | use | ' + SOUND_NUMBERS.join(' | '),
      catalogue.sounds.map(catalogueLine).join('\n')
    ].join('\n');
  }

  function soundSummary(values) {
    var sound = soundOf(values.sound);
    var lines = [soundName(sound.name)];
    SOUND_NUMBERS.forEach(function (name) {
      var useDefault = values[name] === undefined || values[name] === '';
      var value = useDefault ? settingOf(sound, name).default : values[name];
      var text = name === 'duration' ? value + ' s' : valueText(name, value);
      lines.push(name.charAt(0).toUpperCase() + name.slice(1) + ' ' + text + (useDefault ? ' (default)' : ''));
    });
    return lines.join('\n');
  }

  function reviewSound(text) {
    var fenced = /^```(?:json)?([\s\S]*)```$/i.exec(text);
    var json = fenced ? fenced[1].trim() : text;
    var values;
    try {
      values = JSON.parse(json);
    } catch (error) {
      return { error: 'Paste one JSON object with the sound settings, without any explanation.' };
    }
    if (!values || typeof values !== 'object' || Array.isArray(values)) {
      return { error: 'Paste one JSON object with the sound settings.' };
    }
    var sound = soundOf(values.sound);
    if (!sound) {
      return { error: 'Set “sound” to an exact sound name from the catalogue.' };
    }
    var keys = Object.keys(values);
    for (var index = 0; index < keys.length; index += 1) {
      var name = keys[index];
      if (name === 'sound') {
        continue;
      }
      if (!SOUND_NUMBERS.includes(name)) {
        return { error: 'Remove “' + name + '”. Use only sound, ' + SOUND_NUMBERS.join(', ') + '.' };
      }
      var setting = settingOf(sound, name);
      var value = values[name];
      if (!Number.isFinite(value) || value < setting.low || value > setting.high ||
          (name === 'seed' && !Number.isInteger(value))) {
        return { error: 'For ' + soundName(sound.name) + ', set ' + name + ' to a ' +
          (name === 'seed' ? 'whole ' : '') + 'number from ' + setting.low + ' to ' + setting.high + '.' };
      }
    }
    // JSON.parse keeps just the last duplicate. Only field separators can contain a colon here.
    if (json.split(':').length !== keys.length + 1) {
      return { error: 'Use each setting only once.' };
    }
    return { current: soundSummary(readForm()), proposed: soundSummary(values), settings: values };
  }

  // ------------------------------------------------------------ outputs

  function outputName(output) {
    return soundName((output.settings || {}).sound || 'sound');
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, outputName(output));
  }

  function outputDetail(output) {
    var settings = output.settings || {};
    return webui.taskScreen.namedDetail(output, outputName(output), [
      Number.isFinite(settings.pitch) && valueText('pitch', settings.pitch),
      Number.isFinite(settings.intensity) && 'intensity ' + settings.intensity,
      Number.isInteger(settings.seed) && 'seed ' + settings.seed
    ].filter(Boolean).join(' · '));
  }

  function outputDuration(output) {
    var seconds = output.info && output.info.duration_seconds;
    return valueText('duration', Number.isFinite(seconds) ? seconds : (output.settings || {}).duration);
  }

  function renderResult(output) {
    var parts = [resultName(output), outputDuration(output), outputDetail(output)];
    webui.setTextIfChanged(byId('synth-sound-result-text'), parts.filter(Boolean).join(' · '));
  }

  function renderItem(output) {
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(resultName(output)),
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
    agentButton.disabled = !reply.sounds.length;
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
    keptNoun: 'sounds',
    fileName: function (output) {
      return webui.taskScreen.savedBase(output, 'sound-' + output.id) + '.wav';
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
    compareClips: true,
    resultActionIds: { reuse: 'synth-sound-reuse', remove: 'synth-sound-delete' },
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });

  soundSelect.addEventListener('change', function () {
    writeForm({ sound: soundSelect.value });
  });
  resetButton.addEventListener('click', function () {
    taskScreen.applySettings({ sound: soundSelect.value });
    webui.announce('Restored the defaults for ' + soundName(soundSelect.value) + '.');
  });
  agentButton.addEventListener('click', function () {
    webui.openAgentDialog(agentButton, {
      title: 'Ask an AI agent for a sound',
      localChat: true,
      requestLabel: 'Describe the sound or what you want to change',
      requestHint: 'A short, soft click when a menu closes',
      prompt: soundPrompt,
      replyHint: 'One JSON object with the sound settings',
      review: reviewSound,
      applyLabel: 'Use settings',
      apply: taskScreen.applySettings
    });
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
