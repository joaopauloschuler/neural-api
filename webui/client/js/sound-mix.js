/*
 * sound-mix.js -- the Put Music behind a Voice screen (no model): two sound files chosen and sent (sound-choice.js), then
 * POST /api/sound-mix. "Add music…" on Speak and "Put behind a voice…" on Music open it with their clip. The result is a
 * WAV file: GET /api/outputs/sound_mix. See docs/CLIENT.md "Put Music behind a Voice".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var outputSource = webui.taskScreen.outputSource;

  var SCREEN_NAME = 'sound-mix';

  var screen = byId('screen-sound-mix');
  var belowRadios = Array.from(document.querySelectorAll('input[name="sound-mix-below"]'));
  var resultPlayer = byId('sound-mix-result-player');
  var taskScreen = null;
  var isSendingSounds = false;    // from the start of the voice's upload to the end of the music's
  var clipRead = null;            // {id}: the clip of Speak or Music being read, the last one asked for

  // The picker of one of the two sounds; otherSide() gives the other one.
  function createSide(side, otherSide, chooseFirstText) {
    var prefix = SCREEN_NAME + '-' + side;
    var otherPrefix = SCREEN_NAME + '-' + (side === 'voice' ? 'music' : 'voice');
    return webui.createSoundChoice({
      screen: SCREEN_NAME,
      prefix: prefix,
      dropArea: byId(prefix + '-drop'),
      isAccepting: function () {
        return !isSendingSounds;
      },
      isLocked: function () {
        return isSendingSounds;
      },
      waitingButtons: [byId(otherPrefix + '-choose'), byId(otherPrefix + '-choose-other')],
      chooseFirstText: chooseFirstText,
      onChange: function () {
        taskScreen.validate();
      },
      // The two sounds and the result never play at once.
      onPlayerRender: function (isPlaying) {
        if (isPlaying) {
          otherSide().pausePlayer();
          resultPlayer.pause();
        }
      }
    });
  }

  var sides = {};
  sides.voice = createSide('voice', function () {
    return sides.music;
  }, 'Choose the voice first.');
  sides.music = createSide('music', function () {
    return sides.voice;
  }, 'Choose the music first.');

  // A file dropped beside the two boxes does not open in place of the page.
  webui.fileChoice.wireFileDrop(screen, screen, function () { return false; }, null, function () {});

  resultPlayer.addEventListener('play', function () {
    sides.voice.pausePlayer();
    sides.music.pausePlayer();
  });

  document.addEventListener('webui:route', function (event) {
    if (event.detail.screenName !== SCREEN_NAME) {
      resultPlayer.pause();
    }
  });

  // Why the sound cannot go, with the name of its box in front as in the server's sentences; '' when it can.
  function sideReason(side, label) {
    var reason = sides[side].validate();
    return reason && sides[side].chosen() ? label + ': ' + reason : reason;
  }

  // Uploads the voice, then the music: the server receives one sound at a time. Without the music the voice goes again.
  function sendSounds() {
    isSendingSounds = true;
    return sides.voice.requestBody().then(function (voice) {
      return sides.music.requestBody().then(function (music) {
        return { voice: voice, music: music };
      }, function (error) {
        webui.api.del('/api/uploads/' + encodeURIComponent(voice.upload)).catch(function () {});
        throw error;
      });
    }).finally(function () {
      isSendingSounds = false;
      sides.voice.takeWaitingFile();
      sides.music.takeWaitingFile();
    });
  }

  // Opens the screen with a clip of Speak or Music as its voice or music; the other sound stays. The shown clip's
  // player is paused; errorLine, beside the pressed button, tells when the clip cannot be read.
  function openClip(side, output, fileName, player, errorLine) {
    var ownRead = { id: output.id };
    if (clipRead && clipRead.id === ownRead.id) {
      return;
    }
    clipRead = ownRead;
    webui.setAlertText(errorLine, '');
    // Another clip was asked for, or the user went to another screen.
    function isDropped() {
      return clipRead !== ownRead || errorLine.closest('.screen').hidden;
    }
    webui.fileChoice.fetchFile(output.url, fileName).then(function (file) {
      if (!isDropped()) {
        player.pause();
        webui.openScreen(SCREEN_NAME, function () {
          sides[side].takeFile(file);
        });
      }
    }, function (error) {
      window.console.error('Put Music behind a Voice: the clip could not be read', error);
      if (!isDropped()) {
        webui.setAlertText(errorLine, 'The clip could not be read. Try again.');
      }
    }).finally(function () {
      if (clipRead === ownRead) {
        clipRead = null;
      }
    });
  }

  // ------------------------------------------------------------ results

  // "talk.wav with song.wav", as far as the names are known.
  function resultName(output) {
    var music = output.settings.music || {};
    return webui.taskScreen.shownName(output, (outputSource(output).name || 'Voice') + ' with ' +
      ((music.source || {}).name || 'music'));
  }

  function belowText(output) {
    return output.settings.music_below_db + ' dB below the voice';
  }

  function figureTexts(output) {
    var info = output.info;
    var turnedDown = webui.soundFile.decibelText(info.turned_down_db);
    return ['The music is ' + belowText(output) + '.',
      info.music_fit === 'repeated' ? 'The music was repeated.' : info.music_fit === 'cut' ? 'The music was cut.' : '',
      Number(turnedDown) > 0 ? 'Everything was made ' + turnedDown + ' dB quieter, so that no peak goes over −1 dBTP.' : ''
    ].filter(Boolean);
  }

  // "talk.wav" -> "talk-with-music.wav".
  function fileName(output) {
    var name = outputSource(output).name;
    return webui.taskScreen.savedBase(output,
      (name ? webui.taskScreen.baseName(name) : 'voice-' + output.id) + '-with-music') + '.wav';
  }

  function detailText(output, detail) {
    return webui.taskScreen.namedDetail(output, outputSource(output).name, detail);
  }

  function renderResult(output) {
    webui.setTextIfChanged(byId('sound-mix-result-name'), resultName(output));
    webui.setTextIfChanged(byId('sound-mix-result-detail'), detailText(output,
      webui.taskScreen.clipDuration(output.info.duration_seconds) + ' · ' + (output.info.channels === 1 ? 'mono' : 'stereo')));
    webui.setListTexts(byId('sound-mix-result-figures'), figureTexts(output));
  }

  function renderItem(output) {
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.excerpt(resultName(output)),
      detail: detailText(output, 'Music ' + belowText(output)),
      duration: webui.taskScreen.clipDuration(output.info.duration_seconds)
    });
  }

  taskScreen = webui.createTaskScreen({
    screen: SCREEN_NAME,
    task: null,
    kind: 'sound_mix',
    endpoint: '/api/sound-mix',
    submitLabel: 'Put music behind the voice',
    failureTitle: 'The sounds were not mixed.',
    doneAnnouncement: function (job) {
      return ['The sound is ready.'].concat(figureTexts(job.result.output)).join(' ');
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
    // "Reading the sounds", "Measuring the sounds", "Mixing the sounds", "Writing the sound".
    progressText: webui.taskScreen.jobDetailText,
    readForm: function () {
      return { below: belowRadios.find(function (radio) {
        return radio.checked;
      }).value };
    },
    writeForm: function (values) {
      belowRadios.forEach(function (radio) {
        radio.checked = radio.checked || radio.value === values.below;
      });
    },
    validate: function () {
      return sideReason('voice', 'Voice') || sideReason('music', 'Music');
    },
    requestBody: function (values) {
      return sendSounds().then(function (body) {
        return Object.assign(body, { music_below_db: Number(values.below) });
      });
    },
    formFocus: function () {
      return (sides.voice.chosen() && !sides.music.chosen() ? sides.music : sides.voice).formFocus();
    },
    hasMp3: true,
    playerId: 'sound-mix-result-player',
    isNewResultSilent: true,
    resultBodyId: 'sound-mix-result-body',
    recentListId: 'sound-mix-list',
    resultActionIds: { remove: 'sound-mix-delete' },
    focusAfterDoneId: 'sound-mix-download',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });

  webui.soundMixScreen = { openClip: openClip };
})();
