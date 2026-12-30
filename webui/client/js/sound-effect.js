/*
 * sound-effect.js -- the Add Echo or Room Sound screen (no model): one sound file chosen and sent (sound-choice.js), then
 * POST /api/sound-effect with an effect and a strength. The result is a WAV file, GET /api/outputs/sound_effect, heard
 * before and after (sound-compare.js), and can go to Set the loudness. See docs/CLIENT.md "Add Echo or Room Sound".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var outputSource = webui.taskScreen.outputSource;

  var SCREEN_NAME = 'sound-effect';
  var EFFECT_NAMES = { room: 'Room', echo: 'Echo', telephone: 'Telephone' };
  var STRENGTH_NAMES = { light: 'light', medium: 'medium', strong: 'strong' };

  var effectRadios = Array.from(document.querySelectorAll('input[name="sound-effect-effect"]'));
  var strengthRadios = Array.from(document.querySelectorAll('input[name="sound-effect-strength"]'));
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

  // ------------------------------------------------------------ the form

  function checkedValue(radios) {
    return radios.find(function (radio) {
      return radio.checked;
    }).value;
  }

  function checkValue(radios, value) {
    radios.forEach(function (radio) {
      radio.checked = radio.checked || radio.value === value;
    });
  }

  // ------------------------------------------------------------ results

  // "Room, medium".
  function effectText(output) {
    return [EFFECT_NAMES[output.settings.effect], STRENGTH_NAMES[output.settings.strength]].filter(Boolean).join(', ');
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, outputSource(output).name || 'Sound file');
  }

  // "talk.wav" -> "talk-room.wav".
  function fileName(output) {
    var name = outputSource(output).name;
    return webui.taskScreen.savedBase(output,
      (name ? webui.taskScreen.baseName(name) : 'sound-' + output.id) + '-' + output.settings.effect) + '.wav';
  }

  function detailText(output, details) {
    return webui.taskScreen.namedDetail(output, outputSource(output).name, details.join(' · '));
  }

  function renderResult(output, isNew) {
    var info = output.info;
    var turnedDownLine = byId('sound-effect-turned-down');
    var turnedDownText = webui.soundFile.turnedDownText(info);
    compare.show(output, isNew);
    webui.setTextIfChanged(byId('sound-effect-result-name'), resultName(output));
    webui.setTextIfChanged(byId('sound-effect-result-detail'), detailText(output, [effectText(output),
      webui.taskScreen.clipDuration(info.duration_seconds), info.channels === 1 ? 'mono' : 'stereo']));
    webui.setTextIfChanged(turnedDownLine, turnedDownText);
    turnedDownLine.hidden = !turnedDownText;
  }

  function renderItem(output) {
    var row = webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(resultName(output)),
      detail: detailText(output, [effectText(output)]),
      duration: webui.taskScreen.clipDuration(output.info.duration_seconds)
    });
    compare.wireRow(row, output);
    return row;
  }

  taskScreen = webui.createTaskScreen({
    screen: SCREEN_NAME,
    task: null,
    kind: 'sound_effect',
    endpoint: '/api/sound-effect',
    submitLabel: 'Add the effect',
    failureTitle: 'The effect was not added.',
    doneAnnouncement: function (job) {
      return ['The sound is ready.', webui.soundFile.turnedDownText(job.result.output.info)].filter(Boolean).join(' ');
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
    // "Reading the sound", "Adding the effect", "Writing the sound".
    progressText: webui.taskScreen.jobDetailText,
    readForm: function () {
      return { effect: checkedValue(effectRadios), strength: checkedValue(strengthRadios) };
    },
    writeForm: function (values) {
      checkValue(effectRadios, values.effect);
      checkValue(strengthRadios, values.strength);
    },
    validate: function () {
      compare.dropUnusedSound();
      return choice.validate();
    },
    requestBody: function (values) {
      return compare.requestBody().then(function (body) {
        return Object.assign(body, { effect: values.effect, strength: values.strength });
      });
    },
    onStarted: compare.onStarted,
    onDone: compare.onDone,
    onDelete: compare.onDelete,
    formFocus: choice.formFocus,
    hasMp3: true,
    resultBodyId: 'sound-effect-result-body',
    recentListId: 'sound-effect-list',
    resultActionIds: { remove: 'sound-effect-delete' },
    focusAfterDoneId: 'sound-effect-download',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });
})();
