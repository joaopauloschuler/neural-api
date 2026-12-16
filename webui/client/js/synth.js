/*
 * synth.js -- the Synth screen (no model): music from a JSON score (a template
 * picked from GET /api/synth/catalogue fills the box) or one sound effect with
 * its duration, pitch and intensity, rendered by POST /api/synth through
 * webui.createTaskScreen (kind "synth", config.task null). A refused score
 * lists its problems ({place, sentence}) under the score box.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var modeScore = byId('synth-mode-score');
  var modeSound = byId('synth-mode-sound');
  var scoreFields = byId('synth-score-fields');
  var soundFields = byId('synth-sound-fields');
  var templateSelect = byId('synth-template');
  var templateHelp = byId('synth-template-help');
  var scoreBox = byId('synth-score');
  var problemsBox = byId('synth-problems');
  var problemsTitle = byId('synth-problems-title');
  var problemList = byId('synth-problem-list');
  var soundSelect = byId('synth-sound');
  var soundDescription = byId('synth-sound-description');
  var barsField = byId('synth-bars-field');
  var barsBox = byId('synth-bars');
  var seedBox = byId('synth-seed');
  var checkBox = byId('synth-check');
  var reuseButton = byId('synth-reuse');
  var catalogueProblem = byId('synth-catalogue-problem');
  var catalogueProblemText = byId('synth-catalogue-problem-text');
  var catalogueRetry = byId('synth-catalogue-retry');
  var SLIDERS = ['duration', 'pitch', 'intensity'];
  var FIRST_TEMPLATE = 'calm';   // what the box holds on the first open

  var catalogue = null;          // GET /api/synth/catalogue
  var isCatalogueFailed = false; // the last load of the catalogue failed
  var pendingTemplate = '';      // the template to show in the picker once the catalogue lists it
  var templateRequest = 0;       // counts template choices: only the last one fills the box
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

  function showMode() {
    var isSound = isSoundMode();
    scoreFields.hidden = isSound;
    soundFields.hidden = !isSound;
    barsField.hidden = isSound;
    var sound = soundOf(soundSelect.value);
    seedBox.placeholder = isSound ? String((sound && sound.seed.default) || 1) : 'The score\'s own';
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

  function showProblems(problems, title) {
    problemList.textContent = '';
    (problems || []).forEach(function (problem) {
      var item = document.createElement('li');
      var place = document.createElement('code');
      place.textContent = problem.place;
      item.appendChild(place);
      item.appendChild(document.createTextNode(': ' + problem.sentence));
      problemList.appendChild(item);
    });
    problemsTitle.textContent = title || 'The score has problems:';
    problemsBox.hidden = !problems || problems.length === 0;
  }

  // ------------------------------------------------------------ form

  function readForm() {
    var values = {
      mode: isSoundMode() ? 'sound' : 'score',
      score: scoreBox.value,
      template: boxTemplate(),
      isTemplateText: boxTemplate() !== '',
      bars: barsBox.value.trim(),
      seed: seedBox.value.trim(),
      check: checkBox.checked,
      sound: soundSelect.value || (pendingSound && pendingSound.sound) || ''
    };
    SLIDERS.forEach(function (name) {
      values[name] = Number(byId('synth-' + name).value);
    });
    return values;
  }

  function writeForm(values) {
    if (values.mode === 'sound' || values.mode === 'score') {
      modeSound.checked = values.mode === 'sound';
      modeScore.checked = !modeSound.checked;
    }
    if (typeof values.score === 'string') {
      scoreBox.value = values.score;
      // A template's text as it came stays the template's (not the user's own) after a reload.
      setBoxTemplate(values.isTemplateText === true && typeof values.template === 'string' ? values.template : '');
      pendingTemplate = boxTemplate();
      showPickedTemplate(pendingTemplate);
    }
    if (typeof values.bars === 'string') {
      barsBox.value = values.bars;
    }
    if (typeof values.seed === 'string' || typeof values.seed === 'number') {
      seedBox.value = String(values.seed);
    }
    if (typeof values.check === 'boolean') {
      checkBox.checked = values.check;
    }
    if (typeof values.sound === 'string' && values.sound !== '') {
      pendingSound = values;
      applyPendingSound();
    }
    if (barsBox.value !== '' || seedBox.value !== '') {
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
    if (values.mode === 'sound') {
      if (!catalogue) {
        return isCatalogueFailed ? 'The list of sounds could not be loaded; press Try again in the warning above.' :
          'The list of sounds is loading.';
      }
      if (!values.sound) {
        return 'Choose a sound first.';
      }
    } else if (values.score.trim() === '') {
      return 'Write a score or choose a template first.';
    }
    if (!webui.readNumberBox(seedBox, true).isValid) {
      return webui.numberBoxReason(seedBox, true, 'under Advanced',
        values.mode === 'sound' ? 'the sound\'s default' : 'the score\'s own seed');
    }
    return '';
  }

  function requestBody(values) {
    var body;
    if (values.mode === 'sound') {
      body = { sound: values.sound, duration: values.duration, pitch: values.pitch, intensity: values.intensity };
    } else {
      body = { score: values.score, check: values.check };
      if (values.bars !== '') {
        body.bars = values.bars;
      }
    }
    var seed = webui.readNumberBox(seedBox, true).value;
    if (seed !== null) {
      body.seed = seed;
    }
    showProblems(null);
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

  // The output's settings back in the form; a score's text comes from its score_url.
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
      taskScreen.reuseSettings({ settings: { mode: 'score', score: text, bars: settings.bars || '',
        seed: settings.seed, check: settings.check !== false } });
    }, function (error) {
      taskScreen.showError('The score was not opened.', error.message);
    });
  }

  // ------------------------------------------------------------ templates

  function fillCatalogue(reply) {
    catalogue = reply;
    templateSelect.querySelectorAll('option[value]:not([value=""])').forEach(function (option) {
      option.remove();
    });
    reply.templates.forEach(function (template) {
      if (template.problems) {
        return;
      }
      var option = document.createElement('option');
      option.value = template.name;
      option.textContent = (template.title || template.name).replace(/ \(template\)$/, '') + ' · ' +
        template.key + ', ' + template.tempo + ' BPM, ' + Math.round(template.seconds) + ' s';
      templateSelect.appendChild(option);
    });
    soundSelect.textContent = '';
    reply.sounds.forEach(function (sound) {
      var option = document.createElement('option');
      option.value = sound.name;
      option.textContent = sound.name.replace(/_/g, ' ');
      soundSelect.appendChild(option);
    });
    templateSelect.disabled = reply.templates.length === 0;
    applySound(true);
    applyPendingSound();
    showPickedTemplate(pendingTemplate);
    showMode();
    taskScreen.validate();
    // The first open (nothing saved): a template in the box to start from.
    if (!taskScreen.wasFormRestored() && scoreBox.value === '' && templateOf(FIRST_TEMPLATE)) {
      templateSelect.value = FIRST_TEMPLATE;
      onTemplateChange();
    }
  }

  function loadCatalogue() {
    var hadFocus = document.activeElement === catalogueRetry;
    isCatalogueFailed = false;
    catalogueProblem.hidden = true;
    if (hadFocus) {
      (isSoundMode() ? soundSelect : templateSelect).focus();
    }
    webui.api.get('/api/synth/catalogue').then(function (reply) {
      fillCatalogue(reply);
    }, function (error) {
      isCatalogueFailed = true;
      catalogueProblemText.textContent = 'The lists of templates and sounds could not be loaded: ' + error.message;
      catalogueProblem.hidden = false;
      taskScreen.validate();
    });
  }

  function templateOf(name) {
    return ((catalogue && catalogue.templates) || []).filter(function (template) {
      return template.name === name;
    })[0] || null;
  }

  // The template whose text the box holds unchanged; '' when the box holds the user's own text.
  function boxTemplate() {
    var name = scoreBox.getAttribute('data-template-name') || '';
    return name !== '' && scoreBox.getAttribute('data-template-text') === scoreBox.value ? name : '';
  }

  function setBoxTemplate(name) {
    if (name) {
      scoreBox.setAttribute('data-template-name', name);
      scoreBox.setAttribute('data-template-text', scoreBox.value);
    } else {
      scoreBox.removeAttribute('data-template-name');
      scoreBox.removeAttribute('data-template-text');
    }
  }

  // The picker and its help line on Name ('' the "Choose a template" line); without a folder of
  // templates the help line says where the program looked.
  function showPickedTemplate(name) {
    var template = templateOf(name);
    templateSelect.value = template ? name : '';
    templateHelp.textContent = template ? template.description || '' : (catalogue && catalogue.templates_problem) || '';
  }

  function onTemplateChange() {
    var name = templateSelect.value;
    var request = ++templateRequest;
    var isLast = function () {
      return request === templateRequest;
    };
    showPickedTemplate(name);
    if (!name) {
      return;
    }
    var hasOwnText = scoreBox.value.trim() !== '' && boxTemplate() === '';
    (hasOwnText ? webui.confirm({
      title: 'Replace the score in the box?',
      text: 'The template "' + name + '" takes the place of the score you wrote.',
      acceptLabel: 'Replace',
      cancelLabel: 'Keep mine'
    }) : Promise.resolve(true)).then(function (isAccepted) {
      if (!isAccepted) {
        // Keep mine: the picker shows again what the box holds.
        if (isLast()) {
          showPickedTemplate(boxTemplate());
        }
        return null;
      }
      return webui.api.get('/api/synth/templates/' + encodeURIComponent(name)).then(function (reply) {
        if (!isLast()) {
          return;
        }
        scoreBox.value = reply.text;
        setBoxTemplate(name);
        barsBox.value = '';
        showProblems(null);
        taskScreen.rememberForm();
        taskScreen.validate();
      });
    }).catch(function (error) {
      if (isLast()) {
        showPickedTemplate(boxTemplate());
        taskScreen.showError('The template was not opened.', error.message);
      }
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
    // Using a render's settings again: the field of its mode, not the mode buttons.
    reuseFocus: function () {
      return isSoundMode() ? soundSelect : scoreBox;
    },
    onRefused: function (body, error) {
      var details = error && error.details;
      if (details && Array.isArray(details.problems)) {
        showProblems(details.problems);
        if (body.score !== undefined) {
          scoreBox.focus();
        }
      }
    },
    hasMp3: true,
    playerId: 'synth-player',
    resultActionIds: { remove: 'synth-delete' },
    renderResult: renderResult,
    renderItem: renderItem
  });

  [modeScore, modeSound].forEach(function (radio) {
    radio.addEventListener('change', showMode);
  });
  soundSelect.addEventListener('change', function () {
    applySound(true);
    showMode();
  });
  SLIDERS.forEach(function (name) {
    byId('synth-' + name).addEventListener('input', showSliderValues);
  });
  templateSelect.addEventListener('change', onTemplateChange);
  reuseButton.addEventListener('click', reuseOutput);
  catalogueRetry.addEventListener('click', loadCatalogue);
  showMode();
  showSliderValues();
  loadCatalogue();
})();
