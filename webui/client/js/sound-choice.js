/*
 * sound-choice.js -- the sound file of Check a Sound, Set the loudness, Cut a Sound and Reduce Background Noise, and both of
 * Put Music behind a Voice: a file choice (file-choice.js) with a player (sound-player.js). The file is decoded at its own rate
 * and written as a 16-bit WAV (sound-file.js) when it is chosen, by Cut a Sound when it is sent, with POST /api/uploads/audio.
 * See docs/CLIENT.md "Sound choice".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var soundFile = webui.soundFile;
  var lengthText = soundFile.lengthText;

  // The limits of the server for the routes of these screens (uwebuiuploads.pas, uwebuisoundcheck.pas); no route reports them.
  var SECONDS_MAX = 600;
  var RATE_MIN = 8000;
  var RATE_MAX = 48000;
  var LEVEL_DB_MAX = 40;
  var CHANNELS_MAX = 2;
  // An estimate refuses a file only from this many times the most seconds on: the start of a file can be its quietest part.
  var ESTIMATE_FACTOR = 3;

  // The item's fields: {isFileTooLarge, seconds, isEstimated, channelCount, levelDb, wav (the Blob to send), audio (the
  // AudioBuffer to play)}; both are null for a sound that cannot go. A long file is refused before it is decoded.
  // isWavLater: wav stays null and levelDb 0, because the screen makes the WAV when it sends.
  async function readSound(file, secondsMax, estimateFactor, isWavLater) {
    var sound = { isFileTooLarge: file.size > soundFile.FILE_BYTES_MAX, seconds: 0, isEstimated: false, channelCount: 0, levelDb: 0,
      wav: null, audio: null };
    if (sound.isFileTooLarge) {
      return sound;
    }
    var header = await soundFile.headerFields(file);
    sound.isEstimated = Number.isNaN(header.seconds);
    sound.seconds = (sound.isEstimated ? await soundFile.estimatedSeconds(file) : header.seconds) || 0;
    if (sound.seconds > (sound.isEstimated ? estimateFactor : 1) * secondsMax) {
      return sound;
    }
    // Resampling would round off the flat tops of a clipped sound.
    var rate = header.sampleRate;
    var audio = await soundFile.decode(file, rate >= RATE_MIN && rate <= RATE_MAX ? rate : RATE_MAX);
    sound.seconds = audio.duration;
    sound.isEstimated = false;
    sound.channelCount = audio.numberOfChannels;
    if (soundProblem(sound, secondsMax)) {
      return sound;
    }
    if (isWavLater) {
      sound.audio = audio;
      return sound;
    }
    var channels = Array.from({ length: audio.numberOfChannels }, function (unused, channelPos) {
      return audio.getChannelData(channelPos);
    });
    sound.levelDb = soundFile.levelAboveFullScaleDb(channels);
    if (sound.levelDb <= LEVEL_DB_MAX) {
      sound.wav = soundFile.wavFileBelow(channels, audio.sampleRate, sound.levelDb);
      sound.audio = audio;
    }
    return sound;
  }

  // "3:12", or "about 2:00:01" for an estimate.
  function soundLengthText(sound) {
    return (sound.isEstimated ? 'about ' : '') + lengthText(sound.seconds);
  }

  // Why a sound of these fields cannot be sent, or ''.
  function soundProblem(sound, secondsMax) {
    if (sound.isFileTooLarge) {
      return 'This file is larger than ' + webui.formatBytes(soundFile.FILE_BYTES_MAX) +
        '; sounds up to ' + lengthText(secondsMax) + ' can be read here. Choose a shorter sound.';
    }
    if (sound.seconds > secondsMax) {
      return 'This sound is ' + soundLengthText(sound) + ' long; at most ' + lengthText(secondsMax) +
        ' can be read here. Choose a shorter sound, or cut this one first.';
    }
    if (sound.channelCount > CHANNELS_MAX) {
      return 'This sound has ' + sound.channelCount + ' channels; only one or two can be read here. Choose another file.';
    }
    if (sound.seconds < soundFile.SHORTEST_SECONDS) {
      return soundFile.tooShortText;
    }
    return sound.levelDb > LEVEL_DB_MAX
      ? 'This sound is far above full scale. Save it again at a lower level, then choose it here.' : '';
  }

  // config: see docs/CLIENT.md "Sound choice"; ids are those of the file choice and of the sound player.
  function createSoundChoice(config) {
    var prefix = config.prefix || config.screen;
    var secondsMax = config.secondsMax || SECONDS_MAX;
    var screen = byId('screen-' + config.screen);
    var submitButton = byId(config.screen + '-submit');
    var waitingFile = null;       // came while the chosen sound was being sent
    var chooseButton = byId(prefix + '-choose');
    var chooseOtherButton = byId(prefix + '-choose-other');

    // The decoded sound, before it is turned down for the copy to send; null while there is none.
    function chosenAudio() {
      var item = choice && choice.chosen();
      return item && item.audio || null;
    }

    var player = webui.createSoundPlayer({
      prefix: prefix,
      seconds: function () {
        var audio = chosenAudio();
        return audio ? audio.duration : 0;
      },
      makeBuffer: chosenAudio,
      onRender: config.onPlayerRender
    });

    var choice = webui.createFileChoice({
      prefix: prefix,
      screen: config.dropArea || screen,
      isAccepting: function () {
        return !screen.hidden && (!config.isAccepting || config.isAccepting());
      },
      isLocked: config.isLocked,
      waitingButtons: config.waitingButtons,
      uploadPath: '/api/uploads/audio',
      words: {
        waitRead: 'Wait until the sound has been read.',
        reading: 'Reading the sound…',
        waitSent: 'Wait until the sound has been sent.',
        preparing: 'Preparing the sound…',
        sending: 'Sending the sound…'
      },
      read: function (file) {
        return readSound(file, secondsMax, config.estimateFactor || ESTIMATE_FACTOR, Boolean(config.makeWav));
      },
      take: Object.assign,
      renderChosen: function () {
        player.render();
      },
      forget: function (item) {
        item.audio = null;
        player.forget();
      },
      unreadableText: function () {
        return soundFile.unreadableText;
      },
      problemText: function (item) {
        return soundProblem(item, secondsMax);
      },
      detailText: function (item) {
        return item.seconds > 0 ? soundLengthText(item) : '';
      },
      chosenText: function (item) {
        return (item.name ? item.name + ': ' : '') + webui.formatDuration(item.seconds * 1000) + ' of sound.';
      },
      isConverted: function () {
        return Boolean(config.makeWav);
      },
      fileToSend: config.makeWav || function (item) {
        return item.wav;
      },
      onChange: config.onChange,
      // The Choose button went away with the choice: the focus goes on.
      focusAfterChoice: function () {
        return submitButton.disabled ? chooseOtherButton : submitButton;
      }
    });

    document.addEventListener('webui:route', function (event) {
      if (event.detail.screenName !== config.screen) {
        player.rewind();
      }
    });

    // A file the screen has already is not read again; one that comes during an upload waits for takeWaitingFile().
    function takeFile(file) {
      var chosen = choice.chosen();
      waitingFile = choice.isUploading() ? file : null;
      if (!waitingFile && (!chosen || chosen.file !== file)) {
        choice.choose(file);
      }
    }

    return Object.assign({}, choice, {
      takeFile: takeFile,
      takeWaitingFile: function () {
        if (waitingFile) {
          takeFile(waitingFile);
        }
      },
      pausePlayer: player.pause,
      playerPosition: player.position,
      // The sentence that blocks the submit button, or ''.
      validate: function () {
        return choice.chosen() ? choice.reason() : config.chooseFirstText || 'Choose a sound file first.';
      },
      // Uploads the sound: a promise of {upload, name, level_db}; the server undoes level_db before it measures.
      requestBody: function () {
        var levelDb = choice.chosen().levelDb;
        return choice.sourceBody().then(function (body) {
          return Object.assign(body, levelDb > 0 ? { level_db: levelDb } : {});
        });
      },
      formFocus: function () {
        return choice.chosen() ? chooseOtherButton : chooseButton;
      }
    });
  }

  webui.createSoundChoice = createSoundChoice;
})();
