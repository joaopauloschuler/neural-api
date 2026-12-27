/*
 * sound-player.js -- plays a sound decoded in the page with Web Audio, for Transcribe, the sound choice and the sound
 * compare (webui.createSoundPlayer): the page's CSP lets no media element open a chosen file.
 * See docs/CLIENT.md "Sound player".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var PLAYER_TICK_MS = 100;
  var ARROW_KEY_SECONDS = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 };

  // config: see docs/CLIENT.md "Sound player"; ids are <prefix>-player, -play, -seek, -play-time.
  function createSoundPlayer(config) {
    var panel = byId(config.prefix + '-player');
    var playButton = byId(config.prefix + '-play');
    var seekSlider = byId(config.prefix + '-seek');
    var timeLine = byId(config.prefix + '-play-time');
    var audioContext = null;        // made at the first Play
    var playedBuffer = null;        // the sound as an AudioBuffer, from its first Play until forget()
    var playedSource = null;        // the node that sounds; null while paused
    var playedFromSeconds = 0;      // the position, as of playedSource's start
    var playedSinceTime = 0;        // audioContext.currentTime at that start
    var playerTimer = null;

    function position() {
      return playedFromSeconds + (playedSource ? audioContext.currentTime - playedSinceTime : 0);
    }

    function render() {
      var seconds = config.seconds();
      if (config.onRender) {
        config.onRender(playedSource !== null);
      }
      panel.hidden = seconds === 0;
      if (seconds === 0) {
        return;
      }
      var label = playedSource ? 'Pause' : 'Play';
      if (playButton.title !== label) {
        playButton.title = label;
        playButton.setAttribute('aria-label', label);
        playButton.querySelector('use').setAttribute('href', playedSource ? '#icon-pause' : '#icon-play');
      }
      var shownPosition = Math.min(position(), seconds);
      var positionText = webui.formatClock(shownPosition * 1000);
      var secondsText = webui.soundFile.lengthText(seconds);
      seekSlider.max = seconds;
      seekSlider.value = shownPosition;
      seekSlider.setAttribute('aria-valuetext', positionText + ' of ' + secondsText);
      webui.setTextIfChanged(timeLine, positionText + ' / ' + secondsText);
    }

    // Silences the player; it stays at seconds.
    function stopSource(seconds) {
      window.clearInterval(playerTimer);
      playedFromSeconds = seconds;
      if (playedSource) {
        playedSource.onended = null;
        playedSource.stop();
        playedSource = null;
      }
    }

    function pauseAt(seconds) {
      if (playedSource) {
        audioContext.suspend(); // releases the sound device
      }
      stopSource(seconds);
      render();
    }

    function rewind() {
      pauseAt(0);
    }

    // onRefused (optional) is called when the browser refuses to play; the player is paused at seconds then.
    function play(seconds, onRefused) {
      stopSource(seconds);
      audioContext = audioContext || new window.AudioContext();
      var resumed = audioContext.resume();
      playedBuffer = playedBuffer || config.makeBuffer(audioContext);
      playedSource = audioContext.createBufferSource();
      playedSource.buffer = playedBuffer;
      playedSource.connect(audioContext.destination);
      playedSource.onended = rewind;
      playedSinceTime = audioContext.currentTime;
      playedSource.start(0, seconds);
      playerTimer = window.setInterval(render, PLAYER_TICK_MS);
      render();
      var startedSource = playedSource;
      resumed.then(function () {
        // Chromium ignores a suspend() that comes before the context runs, so a quick Pause repeats it.
        if (!playedSource) {
          audioContext.suspend();
        }
      }, function (error) {
        window.console.error('Sound player: the sound could not be played', error);
        if (playedSource === startedSource) {
          pauseAt(seconds);
          if (onRefused) {
            onRefused();
          }
        }
      });
    }

    function seekTo(seconds) {
      if (playedSource) {
        play(seconds);
      } else {
        pauseAt(seconds);
      }
    }

    playButton.addEventListener('click', function () {
      if (playedSource) {
        pauseAt(position());
      } else if (!config.onPlayPressed || config.onPlayPressed()) {
        play(playedFromSeconds);
      }
    });
    seekSlider.addEventListener('input', function () {
      seekTo(Number(seekSlider.value));
    });
    // The slider's own arrow step, 0.1 s, suits the pointer but is too small for the keys.
    seekSlider.addEventListener('keydown', function (event) {
      var step = ARROW_KEY_SECONDS[event.key];
      if (step && !event.altKey && !event.ctrlKey && !event.metaKey) {
        event.preventDefault();
        seekTo(Math.max(0, Math.min(Number(seekSlider.max), position() + step)));
      }
    });

    return {
      render: render,
      play: play,
      pause: function () {
        pauseAt(position());
      },
      rewind: rewind,
      position: position,
      // makeBuffer and seconds() now give another sound: the player goes on at its position, playing or paused, or from
      // the start when the other sound has ended there.
      replaceSound: function () {
        var seconds = position() < config.seconds() ? position() : 0;
        playedBuffer = null;
        if (playedSource) {
          play(seconds);
        } else {
          pauseAt(seconds);
        }
      },
      // The sound is gone: its buffer is freed.
      forget: function () {
        playedBuffer = null;
        rewind();
      }
    };
  }

  webui.createSoundPlayer = createSoundPlayer;
})();
