/*
 * sound-noise.js -- the Reduce Background Noise screen (no model): one sound file chosen and sent (sound-choice.js), then
 * POST /api/sound-noise with a strength. The result is a WAV file, GET /api/outputs/sound_noise, heard before and after
 * (sound-compare.js), and can go to Transcribe, Add Echo or Room Sound or Set the loudness. See docs/CLIENT.md "Reduce Background Noise".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var soundFile = webui.soundFile;
  var outputSource = webui.taskScreen.outputSource;

  var SCREEN_NAME = 'sound-noise';
  var STRENGTH_NAMES = { light: 'Light', medium: 'Medium', strong: 'Strong' };
  var NO_PAUSE_TEXT = 'This recording has no quiet pause, so parts of it may be removed too. Listen before you use it.';

  var strengthRadios = Array.from(document.querySelectorAll('input[name="sound-noise-strength"]'));
  var taskScreen = null;

  var choice = webui.createSoundChoice({
    screen: SCREEN_NAME,
    onChange: function () {
      taskScreen.validate();
    },
    // The chosen file and the result never play at once.
    onPlayerRender: function (isPlaying) {
      if (isPlaying) {
        compare.pause();
      }
    }
  });

  webui.fileTargets[SCREEN_NAME] = {
    busyText: function () {
      return choice.isUploading() ? 'Wait until the sound has been sent.' : '';
    },
    choose: choice.takeShown
  };

  var compare = webui.createSoundCompare({
    screen: SCREEN_NAME,
    choice: choice,
    taskScreen: function () {
      return taskScreen;
    },
    onOtherResult: function () {
      nextSteps.clearError();
    }
  });

  var nextSteps = webui.createSoundNextSteps({
    prefix: SCREEN_NAME,
    currentOutput: function () {
      return taskScreen.currentOutput();
    },
    fileName: fileName,
    player: compare
  });

  // ------------------------------------------------------------ results

  // "−48.2 → −62.0 dBFS"; a level is null for digital silence.
  function noiseText(info) {
    return [info.noise_before_db, info.noise_after_db].map(function (level) {
      return typeof level === 'number' ? soundFile.decibelText(level) : 'silence';
    }).join(' → ') + (typeof info.noise_after_db === 'number' ? ' dBFS' : '');
  }

  // Without a pause the quietest moments hold the sound itself.
  function figureText(info) {
    return (info.has_quiet_part ? 'Background noise: ' : 'Quietest moments: ') + noiseText(info) + '.';
  }

  function strengthText(output) {
    return STRENGTH_NAMES[output.settings.strength] || '';
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, outputSource(output).name || 'Sound file');
  }

  // "talk.wav" -> "talk-less-noise.wav".
  function fileName(output) {
    var name = outputSource(output).name;
    return webui.taskScreen.savedBase(output,
      (name ? webui.taskScreen.baseName(name) : 'sound-' + output.id) + '-less-noise') + '.wav';
  }

  function detailText(output, details) {
    return webui.taskScreen.namedDetail(output, outputSource(output).name, details.join(' · '));
  }

  function renderResult(output, isNew) {
    var info = output.info;
    compare.show(output, isNew);
    webui.setTextIfChanged(byId('sound-noise-result-name'), resultName(output));
    webui.setTextIfChanged(byId('sound-noise-result-detail'), detailText(output, [strengthText(output),
      webui.taskScreen.clipDuration(info.duration_seconds), info.channels === 1 ? 'mono' : 'stereo']));
    webui.setListTexts(byId('sound-noise-result-figures'), [figureText(info)]);
    var warning = byId('sound-noise-warning');
    warning.hidden = info.has_quiet_part;
    webui.setTextIfChanged(warning, info.has_quiet_part ? '' : NO_PAUSE_TEXT);
  }

  function renderItem(output) {
    var row = webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(resultName(output)),
      detail: detailText(output, [strengthText(output), output.info.has_quiet_part ? noiseText(output.info) : 'no quiet pause']),
      duration: webui.taskScreen.clipDuration(output.info.duration_seconds)
    });
    compare.wireRow(row, output);
    return row;
  }

  taskScreen = webui.createTaskScreen({
    screen: SCREEN_NAME,
    task: null,
    kind: 'sound_noise',
    endpoint: '/api/sound-noise',
    submitLabel: 'Reduce the noise',
    failureTitle: 'The noise was not reduced.',
    doneAnnouncement: function (job) {
      var info = job.result.output.info;
      return 'The sound is ready. ' + (info.has_quiet_part ? figureText(info) : NO_PAUSE_TEXT);
    },
    deleteTitle: 'Delete this sound?',
    deleteText: function (output) {
      var name = outputSource(output).name;
      return (name ? 'The sound made from "' + webui.taskScreen.excerpt(name) + '"' : 'This sound') + ' is deleted from the server.';
    },
    deletedAnnouncement: 'Sound deleted.',
    deleteFailureTitle: 'The sound was not deleted.',
    keptNoun: 'sounds',
    keptNote: 'The sound files you choose are not kept.',
    fileName: fileName,
    // "Listening for the noise", "Removing the noise".
    progressText: webui.taskScreen.jobDetailText,
    readForm: function () {
      return { strength: strengthRadios.find(function (radio) {
        return radio.checked;
      }).value };
    },
    writeForm: function (values) {
      strengthRadios.forEach(function (radio) {
        radio.checked = radio.checked || radio.value === values.strength;
      });
    },
    validate: function () {
      compare.dropUnusedSound();
      return choice.validate();
    },
    requestBody: function (values) {
      return compare.requestBody().then(function (body) {
        return Object.assign(body, { strength: values.strength });
      });
    },
    onStarted: compare.onStarted,
    onDone: compare.onDone,
    onDelete: compare.onDelete,
    formFocus: choice.formFocus,
    hasMp3: true,
    resultBodyId: 'sound-noise-result-body',
    recentListId: 'sound-noise-list',
    resultActionIds: { remove: 'sound-noise-delete' },
    focusAfterDoneId: 'sound-noise-download',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });
})();
