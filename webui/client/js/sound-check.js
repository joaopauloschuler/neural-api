/*
 * sound-check.js -- the Check a Sound screen (no model): one sound file chosen (file-choice.js), decoded at its own
 * rate and written as a 16-bit WAV when it is chosen (sound-file.js), sent with POST /api/uploads/audio and measured by
 * POST /api/sound-check. The result is a picture and its figures, told in sentences: GET /api/outputs/sound_check.
 * See docs/CLIENT.md "Check a Sound".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var soundFile = webui.soundFile;
  var lengthText = soundFile.lengthText;
  var outputSource = webui.taskScreen.outputSource;

  // The limits of the server for this route (uwebuiuploads.pas, uwebuisoundcheck.pas); no route reports them.
  var SECONDS_MAX = 600;
  var RATE_MIN = 8000;
  var RATE_MAX = 48000;
  var LEVEL_DB_MAX = 40;
  var CHANNELS_MAX = 2;
  var SHOWN_RANGES = 5;
  // An estimate refuses a file only from this many times SECONDS_MAX on: the start of a file can be its quietest part.
  var ESTIMATE_FACTOR = 3;
  // Files that keep every sample; the others may hide clipping from before they were compressed.
  var UNCOMPRESSED_NAME = /\.(wave?|flac)$/i;

  var submitButton = byId('sound-check-submit');
  var chooseButton = byId('sound-check-choose');
  var chooseOtherButton = byId('sound-check-choose-other');
  var resultImage = byId('sound-check-result-image');
  var taskScreen = null;

  // ------------------------------------------------------------ the sound

  // How far, in dB, the sound must be turned down so that no sample is above full scale; 0 when it fits.
  function levelAboveFullScaleDb(channels) {
    var peak = 1;
    channels.forEach(function (channel) {
      for (var samplePos = 0; samplePos < channel.length; samplePos += 1) {
        peak = Math.max(peak, Math.abs(channel[samplePos]) || 0);
      }
    });
    return 20 * Math.log10(peak);
  }

  // The item's fields: {isFileTooLarge, seconds, isEstimated, channelCount, levelDb, wav (the Blob to send), audio (the
  // AudioBuffer to play)}; both are null for a sound that cannot go. A long file is refused before it is decoded.
  async function readSound(file) {
    var sound = { isFileTooLarge: file.size > soundFile.FILE_BYTES_MAX, seconds: 0, isEstimated: false, channelCount: 0, levelDb: 0,
      wav: null, audio: null };
    if (sound.isFileTooLarge) {
      return sound;
    }
    var header = await soundFile.headerFields(file);
    sound.isEstimated = Number.isNaN(header.seconds);
    sound.seconds = (sound.isEstimated ? await soundFile.estimatedSeconds(file) : header.seconds) || 0;
    if (sound.seconds > (sound.isEstimated ? ESTIMATE_FACTOR : 1) * SECONDS_MAX) {
      return sound;
    }
    // Resampling would round off the flat tops of a clipped sound.
    var rate = header.sampleRate;
    var audio = await soundFile.decode(file, rate >= RATE_MIN && rate <= RATE_MAX ? rate : RATE_MAX);
    sound.seconds = audio.duration;
    sound.isEstimated = false;
    sound.channelCount = audio.numberOfChannels;
    if (soundProblem(sound)) {
      return sound;
    }
    var channels = Array.from({ length: audio.numberOfChannels }, function (unused, channelPos) {
      return audio.getChannelData(channelPos);
    });
    sound.levelDb = levelAboveFullScaleDb(channels);
    if (sound.levelDb <= LEVEL_DB_MAX) {
      sound.wav = soundFile.wavFile(channels, audio.sampleRate, Math.pow(10, -sound.levelDb / 20));
      sound.audio = audio;
    }
    return sound;
  }

  // "3:12", or "about 2:00:01" for an estimate.
  function soundLengthText(sound) {
    return (sound.isEstimated ? 'about ' : '') + lengthText(sound.seconds);
  }

  // Why a sound of these fields cannot be checked, or ''.
  function soundProblem(sound) {
    if (sound.isFileTooLarge) {
      return 'This file is larger than ' + webui.formatBytes(soundFile.FILE_BYTES_MAX) +
        '; the check reads sounds up to ' + lengthText(SECONDS_MAX) + '. Choose a shorter sound.';
    }
    if (sound.seconds > SECONDS_MAX) {
      return 'This sound is ' + soundLengthText(sound) + ' long; the check reads at most ' + lengthText(SECONDS_MAX) +
        '. Choose a shorter sound, or cut this one first.';
    }
    if (sound.channelCount > CHANNELS_MAX) {
      return 'This sound has ' + sound.channelCount + ' channels; the check reads one or two. Choose another file.';
    }
    if (sound.seconds < soundFile.SHORTEST_SECONDS) {
      return soundFile.tooShortText;
    }
    return sound.levelDb > LEVEL_DB_MAX
      ? 'This sound is far above full scale. Save it again at a lower level, then choose it here.' : '';
  }

  // The decoded sound, before it is turned down for the copy to send; null while there is none.
  function chosenAudio() {
    var item = choice && choice.chosen();
    return item && item.audio || null;
  }

  var player = webui.createSoundPlayer({
    prefix: 'sound-check',
    seconds: function () {
      var audio = chosenAudio();
      return audio ? audio.duration : 0;
    },
    makeBuffer: chosenAudio
  });

  var choice = webui.createFileChoice({
    prefix: 'sound-check',
    screen: byId('screen-sound-check'),
    uploadPath: '/api/uploads/audio',
    words: {
      waitRead: 'Wait until the sound has been read.',
      reading: 'Reading the sound…',
      waitSent: 'Wait until the sound has been sent.',
      preparing: 'Preparing the sound…',
      sending: 'Sending the sound…'
    },
    read: readSound,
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
    problemText: soundProblem,
    detailText: function (item) {
      return item.seconds > 0 ? soundLengthText(item) : '';
    },
    chosenText: function (item) {
      return (item.name ? item.name + ': ' : '') + webui.formatDuration(item.seconds * 1000) + ' of sound.';
    },
    isConverted: function () {
      return false;
    },
    fileToSend: function (item) {
      return item.wav;
    },
    onChange: function () {
      taskScreen.validate();
    },
    // The Choose button went away with the choice: the focus goes on.
    focusAfterChoice: function () {
      return submitButton.disabled ? chooseOtherButton : submitButton;
    }
  });

  webui.fileTargets['sound-check'] = {
    busyText: function () {
      return choice.isUploading() ? 'Wait until the sound has been sent.' : '';
    },
    choose: choice.takeShown
  };

  document.addEventListener('webui:route', function (event) {
    if (event.detail.screenName !== 'sound-check') {
      player.rewind();
    }
  });

  // The upload, then POST /api/sound-check; the server undoes levelDb before it measures.
  function requestBody() {
    var levelDb = choice.chosen().levelDb;
    return choice.sourceBody().then(function (body) {
      return Object.assign(body, levelDb > 0 ? { level_db: levelDb } : {});
    });
  }

  // ------------------------------------------------------------ results

  // "−18.3", never "−0.0".
  function decibels(value) {
    return value.toFixed(1).replace(/^-0\.0$/, '0.0').replace('-', '−');
  }

  function placesText(count) {
    return count === 1 ? '1 place' : count + ' places';
  }

  function loudnessText(info) {
    return typeof info.loudness_lufs === 'number' ? 'Loudness: ' + decibels(info.loudness_lufs) +
      ' LUFS. Many streaming services play at about −14 LUFS.' : 'Too short or too quiet to measure the loudness.';
  }

  function peakText(info) {
    return 'Highest peak: ' + decibels(info.true_peak_dbtp) + ' dBTP.' +
      (Number(info.true_peak_dbtp.toFixed(1)) > 0 ? ' The peaks go over full scale, so some players may distort.' : '');
  }

  // name: of the checked file, '' when it is not known.
  function clippingText(info, name) {
    if (info.clipped_runs > 0) {
      return 'Clipped in ' + placesText(info.clipped_runs) + ': the tops of the sound were cut off. ' +
        'Record or export it again at a lower level.';
    }
    return 'No clipping found.' + (name && !UNCOMPRESSED_NAME.test(name)
      ? ' Clipping from before the file was compressed may not show.' : '');
  }

  // "0:10 to 0:24, 1:02 to 1:08 and 3 more"; the end is rounded up.
  function rangesText(ranges) {
    var texts = ranges.slice(0, SHOWN_RANGES).map(function (range) {
      return webui.formatClock(range.start_seconds * 1000) + ' to ' + lengthText(range.end_seconds);
    });
    return texts.join(', ') + (ranges.length > SHOWN_RANGES ? ' and ' + (ranges.length - SHOWN_RANGES) + ' more' : '');
  }

  function voiceTexts(info) {
    var texts = [];
    if (typeof info.voice_share === 'number') {
      texts.push(Math.round(info.voice_share * 100) + '% of the sound lies where speech is (300 Hz to 3 kHz).');
    }
    if (info.loud_voice_ranges) {
      texts.push('If you play it quietly under a voice, it ' + (info.loud_voice_ranges.length > 0
        ? 'may cover the voice at ' + rangesText(info.loud_voice_ranges) + '.' : 'leaves room for the voice.'));
    }
    return texts;
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, outputSource(output).name || 'Sound file');
  }

  // "song.wav" -> "song-check.png".
  function fileName(output) {
    var name = outputSource(output).name;
    return webui.taskScreen.savedBase(output,
      name ? webui.taskScreen.baseName(name) + '-check' : 'sound-check-' + output.id) + '.png';
  }

  // The figures in short, for a row and as the picture's text.
  function figuresText(info) {
    return [typeof info.loudness_lufs === 'number' ? decibels(info.loudness_lufs) + ' LUFS' : 'loudness not measured',
      'peak ' + decibels(info.true_peak_dbtp) + ' dBTP',
      info.clipped_runs > 0 ? 'clipped in ' + placesText(info.clipped_runs) : 'no clipping found'].join(' · ');
  }

  function renderResult(output) {
    var info = output.info;
    var name = outputSource(output).name;
    webui.setTextIfChanged(byId('sound-check-result-name'), resultName(output));
    webui.setTextIfChanged(byId('sound-check-result-detail'), webui.taskScreen.namedDetail(output, name,
      webui.taskScreen.clipDuration(info.duration_seconds) + ' · ' +
      (info.channels === 1 ? 'mono, measured as played on both speakers' : 'stereo')));
    byId('sound-check-result-figures').replaceChildren.apply(byId('sound-check-result-figures'),
      [loudnessText(info), peakText(info), clippingText(info, name)].concat(voiceTexts(info)).map(function (text) {
        var line = document.createElement('li');
        line.textContent = text;
        return line;
      }));
    if (resultImage.getAttribute('src') !== output.url) {
      resultImage.width = info.width;
      resultImage.height = info.height;
      resultImage.src = output.url;
    }
    resultImage.alt = 'Picture of ' + resultName(output) + ': ' + figuresText(info);
    webui.setTextIfChanged(byId('sound-check-result-picture-note'), 'Time runs from left to right, low sounds are at the ' +
      'bottom.' + ((info.loud_voice_ranges || []).length > 0 ? ' Red bars mark where the sound may cover a voice.' : ''));
  }

  function renderItem(output) {
    var row = webui.cloneTemplate('tpl-transcript-row');
    var saveLink = row.querySelector('[data-action="download"]');
    var deleteButton = row.querySelector('[data-action="delete"]');
    row.removeAttribute('data-transcript-id');
    webui.fillFields(row, {
      name: resultName(output),
      preview: figuresText(output.info),
      duration: webui.taskScreen.namedDetail(output, outputSource(output).name,
        webui.taskScreen.clipDuration(output.info.duration_seconds))
    });
    saveLink.setAttribute('aria-label', 'Save picture');
    saveLink.title = 'Save picture';
    deleteButton.setAttribute('aria-label', 'Delete check');
    return row;
  }

  taskScreen = webui.createTaskScreen({
    screen: 'sound-check',
    task: null,
    kind: 'sound_check',
    endpoint: '/api/sound-check',
    submitLabel: 'Check',
    failureTitle: 'The sound was not checked.',
    doneAnnouncement: function (job) {
      return 'The check is ready. ' + loudnessText(job.result.output.info);
    },
    deleteTitle: 'Delete this check?',
    deleteText: function (output) {
      var name = outputSource(output).name;
      return (name ? 'The check of "' + webui.taskScreen.excerpt(name) + '"' : 'This check') + ' is deleted from the server.';
    },
    deletedAnnouncement: 'Check deleted.',
    deleteFailureTitle: 'The check was not deleted.',
    keptNoun: 'checks',
    keptNote: 'The sound files are not kept.',
    fileName: fileName,
    // "Reading the sound", "Measuring the sound".
    progressText: webui.taskScreen.jobDetailText,
    readForm: function () {
      return {};
    },
    writeForm: function () {},
    validate: function () {
      return choice.chosen() ? choice.reason() : 'Choose a sound file first.';
    },
    requestBody: requestBody,
    formFocus: function () {
      return choice.chosen() ? chooseOtherButton : chooseButton;
    },
    resultBodyId: 'sound-check-result-body',
    recentListId: 'sound-check-list',
    resultActionIds: { remove: 'sound-check-delete' },
    focusAfterDoneId: 'sound-check-download',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });
})();
