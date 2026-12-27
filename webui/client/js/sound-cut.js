/*
 * sound-cut.js -- the Cut a Sound screen (no model): of one sound file (sound-choice.js) the page keeps a part, or takes
 * the part out and joins the rest, and sends the finished WAV with POST /api/sound-cut. The result is that WAV file:
 * GET /api/outputs/sound_cut. See docs/CLIENT.md "Cut a Sound".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var soundFile = webui.soundFile;
  var lengthText = soundFile.lengthText;
  var outputSource = webui.taskScreen.outputSource;

  var SCREEN_NAME = 'sound-cut';
  // The decoded sound is held in memory: 30 minutes of stereo take about 690 MB.
  var CHOSEN_SECONDS_MAX = 1800;
  // Estimates up to 45 minutes are decoded to learn the real length.
  var ESTIMATE_FACTOR = 1.5;
  // The limit of the server for the result (uwebuiuploads.pas); no route reports it.
  var RESULT_SECONDS_MAX = 600;
  // On each side of a new edge, so that it does not click.
  var FADE_SECONDS = 0.005;

  var partFieldset = byId('sound-cut-part');
  var keepRadio = byId('sound-cut-action-keep');
  var removeRadio = byId('sound-cut-action-remove');
  var resultPlayer = byId('sound-cut-result-player');
  var taskScreen = null;
  var shownId = '';               // of the shown result
  var presetItem = null;          // the chosen sound that From and To were last set for

  var choice = webui.createSoundChoice({
    screen: SCREEN_NAME,
    secondsMax: CHOSEN_SECONDS_MAX,
    estimateFactor: ESTIMATE_FACTOR,
    waitingButtons: [partFieldset],
    makeWav: cutWav,
    onChange: function () {
      renderPart();
      taskScreen.validate();
    },
    // The chosen file and the result never play at once.
    onPlayerRender: function (isPlaying) {
      if (isPlaying) {
        resultPlayer.pause();
      }
    }
  });

  var partBoxes = webui.createSoundPart({
    prefix: 'sound-cut-part',
    soundWord: 'sound',
    position: function () {
      return Math.min(choice.playerPosition(), choice.chosen().seconds);
    },
    onChange: onPartChange
  });

  webui.fileTargets[SCREEN_NAME] = {
    busyText: function () {
      return choice.isUploading() ? 'Wait until the sound has been sent.' : '';
    },
    choose: choice.takeShown
  };

  resultPlayer.addEventListener('play', choice.pausePlayer);

  document.addEventListener('webui:route', function (event) {
    if (event.detail.screenName !== SCREEN_NAME) {
      resultPlayer.pause();
    }
  });

  // Opens the screen with a file that is too long for another screen.
  function openFile(file) {
    webui.openScreen(SCREEN_NAME, function () {
      choice.takeFile(file);
    });
  }

  // ------------------------------------------------------------ the part

  // The cut the form asks for, in whole frames: {pieces ([{start, end}] of the chosen sound, joined in this order),
  // start, end (of the part), reason (why it cannot be made, or ''), invalidBox (the box the reason is about, or null)}.
  function chosenCut(item) {
    var rate = item.audio.sampleRate;
    var frameCount = item.audio.length;
    var isKeep = keepRadio.checked;
    var times = partBoxes.range(item.seconds);
    var cut = { pieces: [], start: 0, end: 0, reason: times.reason, invalidBox: times.invalidBox };
    function refuse(box, reason) {
      cut.invalidBox = box;
      cut.reason = reason;
      return cut;
    }
    if (cut.reason) {
      return cut;
    }
    cut.start = Math.round(times.start * rate);
    cut.end = Math.min(frameCount, Math.round(times.end * rate));
    if (cut.end <= cut.start) {
      return refuse(partBoxes.endBox, 'Choose a To time later than From.');
    }
    cut.pieces = (isKeep ? [{ start: cut.start, end: cut.end }]
      : [{ start: 0, end: cut.start }, { start: cut.end, end: frameCount }]).filter(function (piece) {
      return piece.end > piece.start;
    });
    var resultSeconds = resultFrames(cut.pieces) / rate;
    if (resultSeconds < soundFile.SHORTEST_SECONDS) {
      return refuse(partBoxes.endBox, isKeep ? 'The part must be at least a tenth of a second long.'
        : resultSeconds === 0 ? 'This removes the whole sound. Choose a shorter part.'
          : 'Less than a tenth of a second would be left. Choose a shorter part.');
    }
    if (resultSeconds > RESULT_SECONDS_MAX) {
      return refuse(partBoxes.endBox, isKeep
        ? 'The part is ' + lengthText(resultSeconds) + ' long; at most ' + lengthText(RESULT_SECONDS_MAX) +
          ' can be saved. Choose a shorter part.'
        : lengthText(resultSeconds) + ' would be left; at most ' + lengthText(RESULT_SECONDS_MAX) +
          ' can be saved. Choose a longer part.');
    }
    return isKeep && cut.end - cut.start === frameCount
      ? refuse(null, 'This keeps the whole sound. Change From or To.') : cut;
  }

  function resultFrames(pieces) {
    return pieces.reduce(function (sum, piece) {
      return sum + piece.end - piece.start;
    }, 0);
  }

  // The pieces of one channel joined, faded at each new edge; the channel stays as it is.
  function cutSamples(samples, pieces, fadeFrames) {
    var result = new Float32Array(resultFrames(pieces));
    var resultStart = 0;
    pieces.forEach(function (piece) {
      var kept = result.subarray(resultStart, resultStart + piece.end - piece.start);
      kept.set(samples.subarray(piece.start, piece.end));
      var fadeCount = Math.min(fadeFrames, kept.length);
      for (var fadePos = 0; fadePos < fadeCount; fadePos += 1) {
        var gain = 0.5 - 0.5 * Math.cos(Math.PI * fadePos / fadeFrames);
        if (piece.start > 0) {
          kept[fadePos] *= gain;
        }
        if (piece.end < samples.length) {
          kept[kept.length - 1 - fadePos] *= gain;
        }
      }
      resultStart += kept.length;
    });
    return result;
  }

  // The finished WAV, turned down when it is above full scale. The form is locked, so this is the cut of requestBody.
  function cutWav(item) {
    var audio = item.audio;
    var pieces = chosenCut(item).pieces;
    var channels = Array.from({ length: audio.numberOfChannels }, function (unused, channelPos) {
      return cutSamples(audio.getChannelData(channelPos), pieces, Math.round(FADE_SECONDS * audio.sampleRate));
    });
    return soundFile.wavFileBelow(channels, audio.sampleRate, soundFile.levelAboveFullScaleDb(channels));
  }

  // The part's controls, for a sound that can be cut; a new sound starts with its first 10 minutes.
  function renderPart() {
    var item = choice.validate() ? null : choice.chosen();
    partFieldset.hidden = !item;
    if (item && item !== presetItem) {
      partBoxes.preset(item.seconds, RESULT_SECONDS_MAX);
    }
    presetItem = item;
    partBoxes.markInvalid(item && chosenCut(item).invalidBox);
  }

  function onPartChange() {
    renderPart();
    taskScreen.validate();
  }

  partFieldset.addEventListener('input', onPartChange);
  partFieldset.addEventListener('change', onPartChange);

  // ------------------------------------------------------------ results

  // "Kept 0:10–1:10" or "Removed 0:10–1:10".
  function cutText(output) {
    var settings = output.settings;
    return (settings.action === 'keep' ? 'Kept ' : 'Removed ') + webui.videoTimeText(settings.from_seconds) + '–' +
      webui.videoTimeText(settings.to_seconds);
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, outputSource(output).name || 'Sound file');
  }

  // "talk.wav" -> "talk-cut.wav".
  function fileName(output) {
    var name = outputSource(output).name;
    return webui.taskScreen.savedBase(output, (name ? webui.taskScreen.baseName(name) : 'sound-' + output.id) + '-cut') + '.wav';
  }

  var nextSteps = webui.createSoundNextSteps({
    prefix: SCREEN_NAME,
    currentOutput: function () {
      return taskScreen.currentOutput();
    },
    fileName: fileName,
    player: resultPlayer
  });

  function renderResult(output) {
    var info = output.info;
    if (shownId !== output.id) {
      shownId = output.id;
      nextSteps.clearError();
    }
    webui.setTextIfChanged(byId('sound-cut-result-name'), resultName(output));
    webui.setTextIfChanged(byId('sound-cut-result-detail'), webui.taskScreen.namedDetail(output, outputSource(output).name,
      [cutText(output), webui.taskScreen.clipDuration(info.duration_seconds), info.channels === 1 ? 'mono' : 'stereo'].join(' · ')));
  }

  function renderItem(output) {
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(resultName(output)),
      detail: webui.taskScreen.namedDetail(output, outputSource(output).name, cutText(output)),
      duration: webui.taskScreen.clipDuration(output.info.duration_seconds)
    });
  }

  taskScreen = webui.createTaskScreen({
    screen: SCREEN_NAME,
    task: null,
    kind: 'sound_cut',
    endpoint: '/api/sound-cut',
    submitLabel: 'Cut the sound',
    failureTitle: 'The sound was not cut.',
    doneAnnouncement: function (job) {
      return 'The sound is ready. It is ' + webui.formatDuration(job.result.output.info.duration_seconds * 1000) + ' long.';
    },
    deleteTitle: 'Delete this sound?',
    deleteText: function (output) {
      var name = outputSource(output).name;
      return (name ? 'The sound cut from "' + webui.taskScreen.excerpt(name) + '"' : 'This sound') + ' is deleted from the server.';
    },
    deletedAnnouncement: 'Sound deleted.',
    deleteFailureTitle: 'The sound was not deleted.',
    keptNoun: 'sounds',
    keptNote: 'The sound files you choose are not kept.',
    fileName: fileName,
    // "Writing the sound".
    progressText: webui.taskScreen.jobDetailText,
    // From and To belong to the chosen file, which is lost at a reload.
    readForm: function () {
      return { action: keepRadio.checked ? 'keep' : 'remove' };
    },
    writeForm: function (values) {
      removeRadio.checked = values.action === 'remove';
      keepRadio.checked = !removeRadio.checked;
    },
    validate: function () {
      return choice.validate() || chosenCut(choice.chosen()).reason;
    },
    requestBody: function (values) {
      var item = choice.chosen();
      var cut = chosenCut(item);
      var rate = item.audio.sampleRate;
      return choice.sourceBody().then(function (body) {
        return Object.assign(body, { action: values.action, from_seconds: cut.start / rate, to_seconds: cut.end / rate });
      }).finally(choice.takeWaitingFile);
    },
    formFocus: choice.formFocus,
    hasMp3: true,
    playerId: 'sound-cut-result-player',
    isNewResultSilent: true,
    resultBodyId: 'sound-cut-result-body',
    recentListId: 'sound-cut-list',
    resultActionIds: { remove: 'sound-cut-delete' },
    focusAfterDoneId: 'sound-cut-download',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });

  webui.soundCutScreen = { openFile: openFile, secondsMax: CHOSEN_SECONDS_MAX };
})();
