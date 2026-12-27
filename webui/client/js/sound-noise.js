/*
 * sound-noise.js -- the Reduce Background Noise screen (no model): one sound file chosen and sent (sound-choice.js), then
 * POST /api/sound-noise with a strength. The result is a WAV file, GET /api/outputs/sound_noise, heard before and after,
 * and can go to Transcribe or Set the loudness. See docs/CLIENT.md "Reduce Background Noise".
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

  var screen = byId('screen-sound-noise');
  var strengthRadios = Array.from(document.querySelectorAll('input[name="sound-noise-strength"]'));
  var beforeRadio = byId('sound-noise-side-before');
  var afterRadio = byId('sound-noise-side-after');
  var playError = byId('sound-noise-play-error');
  var nextError = byId('sound-noise-next-error');
  var fetchResult = webui.fileChoice.createResultFetch();
  var taskScreen = null;
  var sentSound = null;           // {item, audio, jobId}: the chosen sound of the last request, as it was sent
  var original = null;            // {item, audio, outputIds}: the sound before, and the results made from it in this page
  var shown = null;               // {output, before, after, reading}: the result; before and after are AudioBuffers or null
  var isResultPlaying = false;
  var isPlayWanted = false;       // the player starts when the result has been read

  var choice = webui.createSoundChoice({
    screen: SCREEN_NAME,
    onChange: function () {
      taskScreen.validate();
    },
    // The chosen file and the result never play at once.
    onPlayerRender: function (isPlaying) {
      if (isPlaying) {
        pauseResult();
      }
    }
  });

  webui.fileTargets[SCREEN_NAME] = {
    busyText: function () {
      return choice.isUploading() ? 'Wait until the sound has been sent.' : '';
    },
    choose: choice.takeShown
  };

  // ------------------------------------------------------------ the player: before and after

  var resultPlayer = webui.createSoundPlayer({
    prefix: 'sound-noise-result',
    seconds: function () {
      return shown ? shown.output.info.duration_seconds : 0;
    },
    makeBuffer: soundToPlay,
    onPlayPressed: function () {
      if (!soundToPlay()) {
        playWhenRead();
      }
      return soundToPlay() !== null;
    },
    onRender: function (isPlaying) {
      isResultPlaying = isPlaying;
      if (isPlaying) {
        choice.pausePlayer();
      }
    }
  });

  function soundToPlay() {
    return shown && (beforeRadio.checked ? shown.before : shown.after);
  }

  function setPlayWanted(isWanted) {
    isPlayWanted = isWanted;
    webui.setTextIfChanged(byId('sound-noise-play-status'), isWanted ? 'Reading the sound…' : '');
  }

  function pauseResult() {
    setPlayWanted(false);
    resultPlayer.pause();
  }

  // Reads the result's WAV file once: a promise; after a failure the next call tries again.
  function readAfter(sound) {
    sound.reading = sound.reading || webui.fileChoice.fetchFile(sound.output.url, '').then(function (file) {
      return soundFile.decode(file, sound.output.info.sample_rate);
    }).then(function (audio) {
      sound.after = audio;
    }).catch(function (error) {
      sound.reading = null;
      throw error;
    });
    return sound.reading;
  }

  function playWhenRead() {
    var sound = shown;
    // Its next tick would take the wish back.
    choice.pausePlayer();
    webui.setAlertText(playError, '');
    setPlayWanted(true);
    readAfter(sound).then(function () {
      if (shown === sound && isPlayWanted) {
        setPlayWanted(false);
        resultPlayer.play(resultPlayer.position());
      }
    }, function (error) {
      window.console.error('Reduce Background Noise: the result could not be read', error);
      if (shown === sound && isPlayWanted) {
        setPlayWanted(false);
        webui.setAlertText(playError, 'The sound could not be read. Press Play to try again.');
      }
    });
  }

  function playShown() {
    if (soundToPlay()) {
      resultPlayer.play(resultPlayer.position());
    } else {
      playWhenRead();
    }
  }

  // Goes on with the other sound at the same position.
  function onSideChange() {
    var isToPlay = isResultPlaying || isPlayWanted;
    setPlayWanted(false);
    webui.setAlertText(playError, '');
    if (!soundToPlay()) {
      resultPlayer.pause();
    }
    resultPlayer.replaceSound();
    if (isToPlay && !isResultPlaying) {
      playShown();
    }
  }

  beforeRadio.addEventListener('change', onSideChange);
  afterRadio.addEventListener('change', onSideChange);

  // Another result, or null for none: its player starts at the beginning, with After.
  function setShown(output) {
    setPlayWanted(false);
    webui.setAlertText(playError, '');
    webui.setAlertText(nextError, '');
    afterRadio.checked = true;
    shown = output && {
      output: output,
      before: original && original.outputIds.indexOf(output.id) >= 0 ? original.audio : null,
      after: null,
      reading: null
    };
    resultPlayer.forget();
    byId('sound-noise-sides').hidden = !shown || !shown.before;
    byId('sound-noise-before-note').hidden = !shown || shown.before !== null;
  }

  // The shown result was deleted and no other one is left.
  document.addEventListener('webui:outputs', function () {
    if (shown && !taskScreen.currentOutput()) {
      setShown(null);
    }
  });

  document.addEventListener('webui:route', function (event) {
    if (event.detail.screenName !== SCREEN_NAME) {
      pauseResult();
    }
  });

  // ------------------------------------------------------------ next steps

  // open(file) for the WAV file of the shown result; target names the screen it is for.
  function openResultIn(target, open) {
    var output = taskScreen.currentOutput();
    if (output) {
      fetchResult({
        url: output.url,
        name: fileName(output),
        target: target,
        player: { pause: pauseResult },
        errorLine: nextError,
        failureText: 'The sound could not be read. Try again.',
        open: open
      });
    }
  }

  byId('sound-noise-transcribe').addEventListener('click', function () {
    openResultIn('transcribe', function (file) {
      var target = webui.fileTargets.transcribe;
      var busyText = target.busyText();
      webui.setAlertText(nextError, busyText && 'Transcribe is busy. ' + busyText);
      if (!busyText) {
        webui.openScreen('transcribe', function () {
          target.choose(file);
        });
      }
    });
  });

  byId('sound-noise-set-loudness').addEventListener('click', function () {
    openResultIn('sound-loudness', webui.soundLoudnessScreen.openFile);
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
    if (!shown || shown.output.id !== output.id) {
      setShown(output);
    }
    if (isNew && !screen.hidden) {
      // Ready for the switch; a failure shows at Play.
      readAfter(shown).catch(function () {});
    }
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
    row.querySelector('[data-action="play"]').addEventListener('click', function () {
      taskScreen.showResult(output, false);
      if (beforeRadio.checked) {
        afterRadio.checked = true;
        onSideChange();
      }
      if (!isResultPlaying) {
        playShown();
      }
    });
    return row;
  }

  // The chosen sound as it is sent: turned down when it was above full scale, so that both sides are equally loud.
  function audioAsSent(item) {
    return item.levelDb > 0 ? soundFile.decode(item.wav, item.audio.sampleRate) : Promise.resolve(item.audio);
  }

  // The last request was refused, or its job failed or was stopped: its sound is freed.
  function dropUnusedSound() {
    if (sentSound && !taskScreen.isBusy() && !taskScreen.isSending()) {
      sentSound = null;
    }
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
      dropUnusedSound();
      return choice.validate();
    },
    requestBody: function (values) {
      var item = choice.chosen();
      return Promise.all([choice.requestBody(), audioAsSent(item)]).then(function (sent) {
        sentSound = { item: item, audio: sent[1], jobId: '' };
        return Object.assign(sent[0], { strength: values.strength });
      });
    },
    onStarted: function (body, job) {
      sentSound.jobId = job.id;
    },
    onDone: function (job) {
      if (sentSound && sentSound.jobId === job.id) {
        if (!original || original.item !== sentSound.item) {
          original = { item: sentSound.item, audio: sentSound.audio, outputIds: [] };
        }
        original.outputIds.push(job.result.output.id);
        sentSound = null;
        if (shown && shown.output.id === job.result.output.id) {
          // A list read just before the job's end showed it already, without Before.
          setShown(null);
        }
      }
    },
    // Before is freed with the last result made from it.
    onDelete: function (output) {
      if (original) {
        original.outputIds = original.outputIds.filter(function (id) {
          return id !== output.id;
        });
        original = original.outputIds.length > 0 ? original : null;
      }
    },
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
