/*
 * sound-loudness.js -- the screen Set the loudness (no model), opened with "Set the loudness…" on Check a Sound: one
 * sound file chosen and sent (sound-choice.js), then POST /api/sound-loudness with a target. The result is a WAV file:
 * GET /api/outputs/sound_loudness. See docs/CLIENT.md "Set the loudness".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var decibels = webui.soundFile.decibelText;
  var outputSource = webui.taskScreen.outputSource;

  var SCREEN_NAME = 'sound-loudness';
  var SUBMIT_LABEL = 'Set the loudness';

  var targetRadios = Array.from(document.querySelectorAll('input[name="sound-loudness-target"]'));
  var resultPlayer = byId('sound-loudness-result-player');
  var taskScreen = null;
  var waitingFile = null;         // opened while another sound is being sent

  var choice = webui.createSoundChoice({
    screen: SCREEN_NAME,
    onChange: function () {
      taskScreen.validate();
    },
    // The chosen file and the result never play at once.
    onPlayerRender: function (isPlaying) {
      if (isPlaying) {
        resultPlayer.pause();
      }
    }
  });

  resultPlayer.addEventListener('play', choice.pausePlayer);

  document.addEventListener('webui:route', function (event) {
    if (event.detail.screenName !== SCREEN_NAME) {
      resultPlayer.pause();
    }
  });

  // A file the screen has already is not read again; one that comes during an upload waits for its end.
  function takeFile(file) {
    var chosen = choice.chosen();
    waitingFile = choice.isUploading() ? file : null;
    if (!waitingFile && (!chosen || chosen.file !== file)) {
      choice.choose(file);
    }
  }

  // Opens the screen with the file chosen on Check a Sound.
  function openFile(file) {
    webui.openScreen(SCREEN_NAME, function () {
      takeFile(file);
    });
  }

  // ------------------------------------------------------------ results

  // −14, as the radios write it.
  function targetText(output) {
    return String(output.settings.target_lufs).replace('-', '−');
  }

  function loudnessText(info) {
    return decibels(info.loudness_before_lufs) + ' → ' + decibels(info.loudness_after_lufs) + ' LUFS';
  }

  function limitedText(output) {
    return output.info.peak_limited ? 'It stays quieter than ' + targetText(output) +
      ' LUFS: louder, its highest peak would go over −1 dBTP.' : '';
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, outputSource(output).name || 'Sound file');
  }

  // "talk.wav" -> "talk-14LUFS.wav".
  function fileName(output) {
    var name = outputSource(output).name;
    return webui.taskScreen.savedBase(output, (name ? webui.taskScreen.baseName(name) : 'sound-' + output.id) +
      '-' + Math.abs(output.settings.target_lufs) + 'LUFS') + '.wav';
  }

  function renderResult(output) {
    var info = output.info;
    webui.setTextIfChanged(byId('sound-loudness-result-name'), resultName(output));
    webui.setTextIfChanged(byId('sound-loudness-result-detail'), webui.taskScreen.namedDetail(output, outputSource(output).name,
      webui.taskScreen.clipDuration(info.duration_seconds) + ' · ' + (info.channels === 1 ? 'mono' : 'stereo')));
    webui.setListTexts(byId('sound-loudness-result-figures'), ['Loudness: ' + loudnessText(info) + '.',
      'Highest peak: ' + decibels(info.true_peak_after_dbtp) + ' dBTP.', limitedText(output)].filter(Boolean));
  }

  function renderItem(output) {
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(resultName(output)),
      detail: webui.taskScreen.namedDetail(output, outputSource(output).name, loudnessText(output.info)),
      duration: webui.taskScreen.clipDuration(output.info.duration_seconds)
    });
  }

  taskScreen = webui.createTaskScreen({
    screen: SCREEN_NAME,
    task: null,
    kind: 'sound_loudness',
    endpoint: '/api/sound-loudness',
    submitLabel: SUBMIT_LABEL,
    failureTitle: 'The loudness was not set.',
    doneAnnouncement: function (job) {
      var output = job.result.output;
      return ['The sound is ready. Loudness: ' + loudnessText(output.info) + '.', limitedText(output)].filter(Boolean).join(' ');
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
    // "Reading the sound", "Measuring the sound", "Writing the sound".
    progressText: webui.taskScreen.jobDetailText,
    readForm: function () {
      return { target: targetRadios.find(function (radio) {
        return radio.checked;
      }).value };
    },
    writeForm: function (values) {
      targetRadios.forEach(function (radio) {
        radio.checked = radio.checked || radio.value === values.target;
      });
    },
    validate: choice.validate,
    requestBody: function (values) {
      return choice.requestBody().then(function (body) {
        return Object.assign(body, { target_lufs: Number(values.target) });
      }).finally(function () {
        if (waitingFile) {
          takeFile(waitingFile);
        }
      });
    },
    formFocus: choice.formFocus,
    hasMp3: true,
    playerId: 'sound-loudness-result-player',
    isNewResultSilent: true,
    resultBodyId: 'sound-loudness-result-body',
    recentListId: 'sound-loudness-list',
    resultActionIds: { remove: 'sound-loudness-delete' },
    focusAfterDoneId: 'sound-loudness-download',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });

  webui.soundLoudnessScreen = { openFile: openFile };
})();
