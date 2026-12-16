/*
 * synth.js -- the Synth screen (no model). Two modes: "Music from a score" is
 * the studio (webui/client/studio/, ES modules: it fills #synth-studio itself);
 * "Sound effect" renders one sound with its duration, pitch and intensity by
 * POST /api/synth through webui.createTaskScreen (kind "synth", config.task
 * null). The recent list keeps every render of kind "synth", also the scores
 * rendered there before the studio: "Edit this score" opens one in the studio.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var modeScore = byId('synth-mode-score');
  var modeSound = byId('synth-mode-sound');
  var screen = byId('screen-synth');
  var studio = byId('synth-studio');
  var soundLayout = byId('synth-sound-layout');
  var soundSelect = byId('synth-sound');
  var soundDescription = byId('synth-sound-description');
  var seedBox = byId('synth-seed');
  var reuseButton = byId('synth-reuse');
  var catalogueProblem = byId('synth-catalogue-problem');
  var catalogueProblemText = byId('synth-catalogue-problem-text');
  var catalogueRetry = byId('synth-catalogue-retry');
  var SLIDERS = ['duration', 'pitch', 'intensity'];
  var MODE_KEY = 'webui.synth.mode'; // the mode shown last: score or sound

  var catalogue = null;          // GET /api/synth/catalogue
  var isCatalogueFailed = false; // the last load of the catalogue failed
  var pendingSound = null;       // remembered sound values, until the catalogue lists the sounds
  var taskScreen = null;

  function isSoundMode() {
    return modeSound.checked;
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
      var slider = byId('synth-' + name);
      byId('synth-' + name + '-value').textContent = valueText(name, Number(slider.value));
    });
  }

  // Score: the studio; sound: the form and its renders. The studio leaves the screen wider.
  function showMode() {
    var isSound = isSoundMode();
    studio.hidden = isSound;
    soundLayout.hidden = !isSound;
    screen.setAttribute('data-synth-mode', isSound ? 'sound' : 'score');
    var sound = soundOf(soundSelect.value);
    seedBox.placeholder = String((sound && sound.seed.default) || 1);
  }

  function onModeChange() {
    webui.storage.set(MODE_KEY, isSoundMode() ? 'sound' : 'score');
    showMode();
  }

  // The sound's ranges on the sliders; ResetValues: its defaults too.
  function applySound(isResetValues) {
    var sound = soundOf(soundSelect.value);
    if (!sound) {
      soundDescription.textContent = '';
      return;
    }
    soundDescription.textContent = sound.description + (sound.use ? ' Use: ' + sound.use + '.' : '');
    SLIDERS.forEach(function (name) {
      var setting = settingOf(sound, name);
      var slider = byId('synth-' + name);
      slider.min = String(setting.low);
      slider.max = String(setting.high);
      byId('synth-' + name + '-min').textContent = valueText(name, setting.low);
      byId('synth-' + name + '-max').textContent = valueText(name, setting.high);
      if (isResetValues) {
        slider.value = String(setting.default);
      }
    });
    showSliderValues();
  }

  // ------------------------------------------------------------ form

  function readForm() {
    var values = {
      mode: 'sound',
      seed: seedBox.value.trim(),
      sound: soundSelect.value || (pendingSound && pendingSound.sound) || ''
    };
    SLIDERS.forEach(function (name) {
      values[name] = Number(byId('synth-' + name).value);
    });
    return values;
  }

  // The form holds a sound's settings only (a score's are the studio's).
  function writeForm(values) {
    if (values.mode !== 'sound') {
      return;
    }
    if (typeof values.seed === 'string' || typeof values.seed === 'number') {
      seedBox.value = String(values.seed);
    }
    if (typeof values.sound === 'string' && values.sound !== '') {
      pendingSound = values;
      applyPendingSound();
    }
    if (seedBox.value !== '') {
      byId('synth-advanced').open = true;
    }
    showMode();
  }

  function applyPendingSound() {
    if (!pendingSound || !soundOf(pendingSound.sound)) {
      return;
    }
    soundSelect.value = pendingSound.sound;
    applySound(true);
    SLIDERS.forEach(function (name) {
      if (typeof pendingSound[name] === 'number') {
        byId('synth-' + name).value = String(pendingSound[name]);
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

  function isSoundOutput(output) {
    return (output.settings && output.settings.mode) === 'sound';
  }

  function outputName(output) {
    var settings = output.settings || {};
    return isSoundOutput(output) ? settings.sound || 'sound' : settings.title || 'Untitled score';
  }

  function outputDetail(output) {
    var settings = output.settings || {};
    if (isSoundOutput(output)) {
      return 'Sound effect';
    }
    return settings.bars ? 'Music · bars ' + settings.bars : 'Music';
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
    webui.setTextIfChanged(byId('synth-result-text'), parts.join(' · '));
    var warnings = byId('synth-result-warnings');
    warnings.textContent = '';
    (info.warnings || []).forEach(function (sentence) {
      var item = document.createElement('li');
      item.textContent = sentence;
      warnings.appendChild(item);
    });
    warnings.hidden = !info.warnings || info.warnings.length === 0;
    renderReport(info.check);
    webui.setTextIfChanged(reuseButton.querySelector('[data-field="label"]'),
      isSoundOutput(output) ? 'Use these settings' : 'Edit this score');
  }

  var LEVEL_WORDS = { ok: 'OK', note: 'Note', fix: 'Fix' };

  // Sentence into Parent, its `quoted` parts (the score's keys and values) as code.
  function appendSentence(parent, sentence) {
    String(sentence).split('`').forEach(function (part, index) {
      if (index % 2 === 1) {
        var code = document.createElement('code');
        code.textContent = part;
        parent.appendChild(code);
      } else if (part !== '') {
        parent.appendChild(document.createTextNode(part));
      }
    });
  }

  // The check's verdict on the closed line; open, each finding and the advice under it.
  function renderReport(check) {
    var box = byId('synth-report');
    var list = byId('synth-report-list');
    list.textContent = '';
    box.hidden = !check || !Array.isArray(check.findings);
    if (box.hidden) {
      return;
    }
    webui.setTextIfChanged(byId('synth-report-verdict'), check.verdict || '');
    check.findings.forEach(function (finding) {
      var item = document.createElement('li');
      var level = document.createElement('span');
      level.className = 'synth-report-level';
      level.dataset.level = finding.level;
      level.textContent = LEVEL_WORDS[finding.level] || finding.level;
      var topic = document.createElement('span');
      topic.className = 'synth-report-topic';
      topic.textContent = finding.topic;
      item.appendChild(level);
      item.appendChild(topic);
      appendSentence(item, ': ' + finding.text);
      if (finding.fixes && finding.fixes.length > 0) {
        var fixes = document.createElement('ul');
        fixes.className = 'synth-report-fixes';
        finding.fixes.forEach(function (fix) {
          var line = document.createElement('li');
          appendSentence(line, fix);
          fixes.appendChild(line);
        });
        item.appendChild(fixes);
      }
      list.appendChild(item);
    });
  }

  function renderItem(output) {
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(outputName(output)),
      detail: outputDetail(output),
      duration: webui.taskScreen.clipDuration(output.info && output.info.duration_seconds)
    });
  }

  // A sound's settings back in the form; a score's text (its score_url) opens in the studio.
  function reuseOutput() {
    var output = taskScreen.currentOutput();
    if (!output) {
      return;
    }
    var settings = output.settings || {};
    if (isSoundOutput(output)) {
      taskScreen.reuseSettings({ settings: { mode: 'sound', sound: settings.sound, duration: settings.duration,
        pitch: settings.pitch, intensity: settings.intensity, seed: settings.seed } });
      return;
    }
    if (!output.score_url) {
      return;
    }
    // The text as written (webui.api would parse it).
    window.fetch(output.score_url, { cache: 'no-store' }).then(function (response) {
      if (!response.ok) {
        throw new Error('The program answered ' + response.status + '; the render may have been deleted.');
      }
      return response.text();
    }).then(function (text) {
      modeScore.checked = true;
      onModeChange();
      studio.dispatchEvent(new CustomEvent('studio-load-text', { detail: text }));
      webui.byId('synth-heading').focus();
    }, function (error) {
      taskScreen.showError('The score was not opened.', error.message);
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
    showMode();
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
    screen: 'synth',
    task: null,
    kind: 'synth',
    endpoint: '/api/synth',
    submitLabel: 'Render',
    failureTitle: 'The audio was not made.',
    doneAnnouncement: 'The audio is ready.',
    deleteTitle: 'Delete this render?',
    deleteText: function (output) {
      return '"' + outputName(output) + '" is deleted from this computer.';
    },
    deletedAnnouncement: 'Render deleted.',
    deleteFailureTitle: 'The render was not deleted.',
    stoppingText: 'Stopping…',
    keptText: function (maxKept) {
      return 'This computer keeps your newest ' + maxKept + ' renders; older ones are deleted automatically.';
    },
    fileName: function (output) {
      return (isSoundOutput(output) ? 'sound-' : 'synth-') + output.id + '.wav';
    },
    phaseRules: [],
    progressText: webui.taskScreen.jobDetailText,
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    // Using a sound's settings again: its picker, not the mode buttons.
    reuseFocus: function () {
      return soundSelect;
    },
    hasMp3: true,
    playerId: 'synth-player',
    resultActionIds: { remove: 'synth-delete' },
    renderResult: renderResult,
    renderItem: renderItem
  });

  [modeScore, modeSound].forEach(function (radio) {
    radio.addEventListener('change', onModeChange);
  });
  modeSound.checked = webui.storage.get(MODE_KEY) === 'sound';
  modeScore.checked = !modeSound.checked;
  soundSelect.addEventListener('change', function () {
    applySound(true);
    showMode();
  });
  SLIDERS.forEach(function (name) {
    byId('synth-' + name).addEventListener('input', showSliderValues);
  });
  reuseButton.addEventListener('click', reuseOutput);
  catalogueRetry.addEventListener('click', loadCatalogue);
  showMode();
  showSliderValues();
  loadCatalogue();
})();
