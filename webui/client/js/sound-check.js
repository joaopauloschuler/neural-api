/*
 * sound-check.js -- the Check a Sound screen (no model): one sound file chosen and sent (sound-choice.js) and
 * measured by POST /api/sound-check. The result is a picture and its figures, told in sentences:
 * GET /api/outputs/sound_check. "Set the loudness…" opens the screen of sound-loudness.js with the same file.
 * See docs/CLIENT.md "Check a Sound".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var lengthText = webui.soundFile.lengthText;
  var decibels = webui.soundFile.decibelText;
  var outputSource = webui.taskScreen.outputSource;

  var SHOWN_RANGES = 5;
  // Files that keep every sample; the others may hide clipping from before they were compressed.
  var UNCOMPRESSED_NAME = /\.(wave?|flac)$/i;

  var loudnessButton = byId('sound-check-set-loudness');
  var resultImage = byId('sound-check-result-image');
  var taskScreen = null;

  var choice = webui.createSoundChoice({
    screen: 'sound-check',
    onChange: function () {
      loudnessButton.hidden = choice.validate() !== '';
      taskScreen.validate();
    }
  });

  loudnessButton.addEventListener('click', function () {
    webui.soundLoudnessScreen.openFile(choice.chosen().file);
  });

  webui.fileTargets['sound-check'] = {
    busyText: function () {
      return choice.isUploading() ? 'Wait until the sound has been sent.' : '';
    },
    choose: choice.takeShown
  };

  // ------------------------------------------------------------ results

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
    webui.setListTexts(byId('sound-check-result-figures'),
      [loudnessText(info), peakText(info), clippingText(info, name)].concat(voiceTexts(info)));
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
    validate: choice.validate,
    requestBody: choice.requestBody,
    formFocus: choice.formFocus,
    resultBodyId: 'sound-check-result-body',
    recentListId: 'sound-check-list',
    resultActionIds: { remove: 'sound-check-delete' },
    focusAfterDoneId: 'sound-check-download',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });
})();
