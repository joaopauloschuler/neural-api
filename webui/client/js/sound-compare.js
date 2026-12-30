/*
 * sound-compare.js -- the player of a result that is heard before and after, for Reduce Background Noise and Add Echo or
 * Room Sound (webui.createSoundCompare): the chosen sound as it was sent, the result's WAV file, and the switch between them.
 * See docs/CLIENT.md "Sound compare".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var soundFile = webui.soundFile;

  // config: see docs/CLIENT.md "Sound compare"; ids are <screen>-side-before, -side-after, -sides, -before-note,
  // -play-status, -play-error and those of the sound player "<screen>-result".
  function createSoundCompare(config) {
    var screenName = config.screen;
    var screen = byId('screen-' + screenName);
    var choice = config.choice;
    var beforeRadio = byId(screenName + '-side-before');
    var afterRadio = byId(screenName + '-side-after');
    var playError = byId(screenName + '-play-error');
    var sentSound = null;         // {item, audio, jobId}: the chosen sound of the last request, as it was sent
    var original = null;          // {item, audio, outputIds}: the sound before, and the results made from it in this page
    var shown = null;             // {output, before, after, reading}: the result; before and after are AudioBuffers or null
    var isResultPlaying = false;
    var isPlayWanted = false;     // the player starts when the result has been read

    var player = webui.createSoundPlayer({
      prefix: screenName + '-result',
      // An effect can make the result longer than the sound before.
      seconds: function () {
        if (!shown) {
          return 0;
        }
        return isBeforeChosen() ? shown.before.duration : shown.output.info.duration_seconds;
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

    function isBeforeChosen() {
      return beforeRadio.checked && shown.before !== null;
    }

    function soundToPlay() {
      return shown && (isBeforeChosen() ? shown.before : shown.after);
    }

    function setPlayWanted(isWanted) {
      isPlayWanted = isWanted;
      webui.setTextIfChanged(byId(screenName + '-play-status'), isWanted ? 'Reading the sound…' : '');
    }

    function pause() {
      setPlayWanted(false);
      player.pause();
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
          player.play(player.position());
        }
      }, function (error) {
        window.console.error(screenName + ': the result could not be read', error);
        if (shown === sound && isPlayWanted) {
          setPlayWanted(false);
          webui.setAlertText(playError, 'The sound could not be read. Press Play to try again.');
        }
      });
    }

    function playShown() {
      if (soundToPlay()) {
        player.play(player.position());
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
        player.pause();
      }
      player.replaceSound();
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
      config.onOtherResult();
      afterRadio.checked = true;
      shown = output && {
        output: output,
        before: original && original.outputIds.indexOf(output.id) >= 0 ? original.audio : null,
        after: null,
        reading: null
      };
      player.forget();
      byId(screenName + '-sides').hidden = !shown || !shown.before;
      byId(screenName + '-before-note').hidden = !shown || shown.before !== null;
    }

    // The shown result was deleted and no other one is left.
    document.addEventListener('webui:outputs', function () {
      if (shown && !config.taskScreen().currentOutput()) {
        setShown(null);
      }
    });

    document.addEventListener('webui:route', function (event) {
      if (event.detail.screenName !== screenName) {
        pause();
      }
    });

    // The chosen sound as it is sent: turned down when it was above full scale, so that both sides are equally loud.
    function audioAsSent(item) {
      return item.levelDb > 0 ? soundFile.decode(item.wav, item.audio.sampleRate) : Promise.resolve(item.audio);
    }

    return {
      pause: pause,
      // For the task screen's validate(). The last request was refused, or its job failed or was stopped: its sound is freed.
      dropUnusedSound: function () {
        var taskScreen = config.taskScreen();
        if (sentSound && !taskScreen.isBusy() && !taskScreen.isSending()) {
          sentSound = null;
        }
      },
      // The choice's requestBody(); keeps the sound for Before.
      requestBody: function () {
        var item = choice.chosen();
        return Promise.all([choice.requestBody(), audioAsSent(item)]).then(function (sent) {
          sentSound = { item: item, audio: sent[1], jobId: '' };
          return sent[0];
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
      // For the task screen's renderResult().
      show: function (output, isNew) {
        if (!shown || shown.output.id !== output.id) {
          setShown(output);
        }
        if (isNew && !screen.hidden) {
          // Ready for the switch; a failure shows at Play.
          readAfter(shown).catch(function () {});
        }
      },
      // The Play button of a row of the list shows its result and plays After.
      wireRow: function (row, output) {
        row.querySelector('[data-action="play"]').addEventListener('click', function () {
          config.taskScreen().showResult(output, false);
          if (beforeRadio.checked) {
            afterRadio.checked = true;
            onSideChange();
          }
          if (!isResultPlaying) {
            playShown();
          }
        });
      }
    };
  }

  webui.createSoundCompare = createSoundCompare;
})();
