/*
 * transcribe.js -- the Transcribe screen: one sound file chosen (button or drop;
 * file-choice.js) or recorded from the microphone (sound-record.js), decoded and resampled to 16 kHz and mixed to mono when it is
 * chosen (sound-file.js); Transcribe builds a 16-bit WAV of it or of the chosen part, sends it with
 * POST /api/uploads/audio, then POST /api/transcribe; a whole recording over the limit goes as sections, one job each,
 * whose texts can be saved as one (transcript-join.js); 2 to 20 files chosen at once go one after another (file-several.js);
 * texts from GET /api/outputs/transcript, corrected in the dialog of transcript-edit.js, their times from
 * the .vtt file beside each (subtitle-cues.js). The limits and the languages come from "limits" of the chosen model in GET /api/checkpoints/<id>.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var soundFile = webui.soundFile;
  var subtitleCues = webui.subtitleCues;
  var lengthText = soundFile.lengthText;

  var screen = byId('screen-transcribe');
  var chooseButton = byId('transcribe-choose');
  var chooseOtherButton = byId('transcribe-choose-other');
  var recordButton = byId('transcribe-record');
  var recordOtherButton = byId('transcribe-record-other');
  var recordPanel = byId('transcribe-record-panel');
  var stopRecordingButton = byId('transcribe-record-stop');
  var cancelRecordingButton = byId('transcribe-record-cancel');
  var recordNote = byId('transcribe-record-note');
  var saveRecordingButton = byId('transcribe-record-save');
  var playButton = byId('transcribe-play');
  var partFieldset = byId('transcribe-part');
  var partWhole = byId('transcribe-part-whole');
  var partRange = byId('transcribe-part-range');
  var partStart = byId('transcribe-part-start');
  var partEnd = byId('transcribe-part-end');
  var languageSelect = byId('transcribe-language');
  var spokenRadio = byId('transcribe-task-transcribe');
  var translateRadio = byId('transcribe-task-translate');
  var reuseNote = byId('transcribe-reuse-note');
  var textBox = byId('transcribe-result-text');
  var copyButton = byId('transcribe-copy');
  var speakButton = byId('transcribe-speak');
  var chatButton = byId('transcribe-chat');
  var translateButton = byId('transcribe-translate');
  var correctButton = byId('transcribe-correct');
  var timesButton = byId('transcribe-times');
  var timesError = byId('transcribe-times-error');
  var wholeError = byId('transcribe-whole-error');
  var wholeNote = byId('transcribe-whole-note');
  var keepNote = byId('transcribe-keep-note');
  var missingBox = byId('transcribe-missing');
  var missingButton = byId('transcribe-missing-send');
  var limits = null;              // "limits" of the chosen model
  var wantedLanguage = '';        // remembered or reused, until the model's languages are here
  var languagesKey = null;        // the language list the select holds
  var shownText = null;           // {url, text} of the output in the result area, once read
  var shownOutput = null;         // the output in the result area
  var unprotectedId = null;       // the corrected output that keepNote tells about
  var isTimesWanted = false;      // Show times was pressed; an output without subtitles shows its text
  var shownTimes = null;          // {url, cues} of the output whose times are shown; cues null until read
  var drawnTimes = null;          // {cues, isPlayable} as the result area holds them, null for a text
  var sentItem = null;            // the chosen sound of the last Transcribe
  var sentPart = null;            // the samples its first upload holds, as chosenPart() gives them
  var sentEntries = null;         // the sections of the last Transcribe as a named run; null: one job
  var sectionedRun = null;        // {sound, settings, model, item, missing, missingText} of the last Transcribe of a recording in sections
  var isResending = false;        // from a press on its button for the missing sections until they are on their way
  var isListRun = false;          // the last named run came from the list of several sound files
  var startedSound = null;        // {jobId, item} of the last job this page started
  var itemsByOutput = {};         // the sound of each text made from the sound still chosen, by output or recording id
  var taskScreen = null;
  var recorder = null;
  var recordedFile = null;        // the file of the last recording
  var isRecordingSaved = false;   // whether Save recording was pressed for recordedFile
  var heldRecordings = [];        // unsaved recordings kept until the sound that replaced them is accepted
  var keptNote = '';              // why the last held recording came back
  var isAskingToReplace = false;  // while "Replace the unsaved recording?" is open
  var isAskingToDiscard = false;  // while "Discard this recording?" is open and its recording runs
  var shownRecorderState = 'idle';

  var KEPT_SECONDS = 7200;        // a sound up to this length, or the model's longer limit, can give a part
  var CUT_SPAN_SECONDS = 60;      // a section ends in this span before the limit
  var RUN_TEXTS_MAX = 100;        // of a list: the server holds 200 texts and deletes the oldest
  var DISCARD_UNASKED_MS = 5000;  // Cancel asks from this length on
  var STOP_FIRST_TEXT = 'Stop the recording first.';
  var WAIT_SENT_TEXT = 'Wait until the sound has been sent.';

  var textEdit = webui.createTranscriptEdit({
    pathOf: function (output) {
      return '/api/transcribe/' + encodeURIComponent(output.id) + '/lines';
    },
    staleCode: 'transcript_changed',
    noun: 'transcript',
    restoredText: 'The original text is back.',
    refresh: function () {
      return taskScreen.refreshRecent();
    },
    isPlayable: isSoundPlayable,
    play: function (seconds, onRefused) {
      player.play(seconds, onRefused);
    },
    pause: function () {
      player.pause();
    },
    onKeepLimit: function (reply) {
      unprotectedId = reply.output.id;
      keepNote.textContent = 'The corrections were saved, but this transcript is not protected: too few of the ' +
        taskScreen.maxKeptByUser() + ' places for kept transcripts are free. Turn off Keep on others, then press Keep here.';
      renderKeepNote();
      webui.announce(keepNote.textContent);
    }
  });

  // Hidden while a job that ended meanwhile shows its own text; gone once Keep is set or the original is back.
  function renderKeepNote() {
    var output = unprotectedId && taskScreen.findOutput(unprotectedId);
    if (output && (output.kept_by_user || (output.correction && !output.correction.original))) {
      unprotectedId = null;
    }
    keepNote.hidden = !unprotectedId || !shownOutput || shownOutput.id !== unprotectedId;
  }

  document.addEventListener('webui:outputs', function (event) {
    if (event.detail.kind === 'transcript' && taskScreen) {
      renderKeepNote();
      updateMissing();
    }
  });

  function isRecorderBusy() {
    return recorder !== null && recorder.state() !== 'idle';
  }

  // ------------------------------------------------------------ the player

  // The samples the player can play, null while there are none.
  function playableSamples() {
    var item = choice && choice.chosen();
    return item && !item.isReading && item.samples && item.samples.length > 0 ? item.samples : null;
  }

  var player = webui.createSoundPlayer({
    prefix: 'transcribe',
    seconds: function () {
      var samples = playableSamples();
      return samples ? samples.length / soundFile.SAMPLE_RATE : 0;
    },
    makeBuffer: function (audioContext) {
      var samples = playableSamples();
      var buffer = audioContext.createBuffer(1, samples.length, soundFile.SAMPLE_RATE);
      buffer.copyToChannel(samples, 0);
      return buffer;
    },
    onRender: textEdit.showPlaying
  });

  // ------------------------------------------------------------ the sound

  function isOverLimit(seconds) {
    return limits !== null && seconds > limits.seconds_max;
  }

  function keptSecondsMax() {
    return Math.max(limits ? limits.seconds_max : 0, KEPT_SECONDS);
  }

  // The seconds of "90", "1:30", "1:02:03" or "1:30.5" ("," works as "."); NaN for other text.
  function parseClock(text) {
    var match = /^(?:(?:(\d+):)?(\d+):)?(\d+(?:[.,]\d*)?|[.,]\d+)$/.exec(text);
    if (!match) {
      return NaN;
    }
    var minutes = Number(match[2] || 0);
    var seconds = Number(match[3].replace(',', '.'));
    return (match[2] && seconds >= 60) || (match[1] && minutes >= 60) ? NaN
      : Number(match[1] || 0) * 3600 + minutes * 60 + seconds;
  }

  // A new sound starts as Whole; Part starts as the longest part from its start.
  function presetPart(item) {
    partWhole.checked = true;
    partStart.value = '0:00';
    partEnd.value = isOverLimit(item.seconds) ? webui.videoTimeText(limits.seconds_max) : lengthText(item.seconds);
  }

  // The centre of the quietest half second (the latest of equals) of stepCount tenths of a second from firstSample.
  function quietestSample(samples, firstSample, stepCount) {
    var stepSamples = soundFile.SAMPLE_RATE / 10;
    var windowSteps = 5;
    var energies = [];
    var quietest = firstSample + stepCount * stepSamples;
    var leastEnergy = Infinity;
    for (var stepPos = 0; stepPos < stepCount; stepPos += 1) {
      var stepStart = firstSample + stepPos * stepSamples;
      energies.push(samples.subarray(stepStart, stepStart + stepSamples).reduce(function (sum, sample) {
        return sum + sample * sample;
      }, 0));
      var windowEnergy = energies.slice(-windowSteps).reduce(function (sum, energy) {
        return sum + energy;
      }, 0);
      if (stepPos >= windowSteps - 1 && windowEnergy <= leastEnergy) {
        leastEnergy = windowEnergy;
        quietest = stepStart + stepSamples - windowSteps * stepSamples / 2;
      }
    }
    return quietest;
  }

  // A section ends in this many seconds before the limit.
  function cutSpanSeconds(secondsMax) {
    return Math.min(CUT_SPAN_SECONDS, secondsMax / 6);
  }

  // The parts, as chosenPart gives one, in which a whole recording longer than secondsMax is sent.
  function sectionsOf(item, secondsMax) {
    if (item.sections && item.sectionSecondsMax === secondsMax) {
      return item.sections;
    }
    var sectionSamplesMax = Math.floor(secondsMax * soundFile.SAMPLE_RATE);
    var spanSteps = Math.floor(cutSpanSeconds(secondsMax) * 10);
    var spanSamples = spanSteps * soundFile.SAMPLE_RATE / 10;
    var sections = [];
    var firstSample = 0;
    while (item.samples.length - firstSample > sectionSamplesMax) {
      var endSample = quietestSample(item.samples, firstSample + sectionSamplesMax - spanSamples, spanSteps);
      sections.push({ isWhole: false, firstSample: firstSample, endSample: endSample });
      firstSample = endSample;
    }
    sections.push({ isWhole: false, firstSample: firstSample, endSample: item.samples.length });
    item.sections = sections;
    item.sectionSecondsMax = secondsMax;
    return sections;
  }

  // "Sent as 13 sections of at most 10:00."; '' for a part and for a sound within the limit.
  function sectionsText(item) {
    return partRange.checked || !isOverLimit(item.seconds) ? ''
      : 'Sent as ' + sectionsOf(item, limits.seconds_max).length + ' sections of at most ' + lengthText(limits.seconds_max) + '.';
  }

  // The samples to send: {isWhole, firstSample, endSample, reason (why they cannot go, or ''),
  // invalidBox (the From or To box the reason is about, or null)}.
  function chosenPart(item) {
    var part = { isWhole: !partRange.checked, firstSample: 0, endSample: item.samples ? item.samples.length : 0,
      reason: '', invalidBox: null };
    if (part.isWhole) {
      return part;
    }
    function refuse(box, reason) {
      part.invalidBox = box;
      part.reason = reason;
      return part;
    }
    var startText = partStart.value.trim();
    var endText = partEnd.value.trim();
    var start = startText ? parseClock(startText) : 0;
    var end = endText ? parseClock(endText) : item.seconds;
    if (isNaN(start)) {
      return refuse(partStart, 'From must be a time such as 90, 1:30 or 1:02:03, or empty for the recording\'s start.');
    }
    if (isNaN(end)) {
      return refuse(partEnd, 'To must be a time such as 90, 1:30 or 1:02:03, or empty for the recording\'s end.');
    }
    if (start >= item.seconds) {
      return refuse(partStart, 'From must be before the end of the recording (' + webui.videoTimeText(item.seconds) + ').');
    }
    // The shown length is rounded up, so it is taken as the end.
    if (end > Math.ceil(item.seconds)) {
      return refuse(partEnd, 'To is past the end of the recording (' + lengthText(item.seconds) + ').');
    }
    if (end <= start) {
      return refuse(partEnd, 'Choose a To time later than From.');
    }
    part.firstSample = Math.round(start * soundFile.SAMPLE_RATE);
    part.endSample = Math.min(part.endSample, Math.round(end * soundFile.SAMPLE_RATE));
    var partSeconds = (part.endSample - part.firstSample) / soundFile.SAMPLE_RATE;
    if (partSeconds < soundFile.SHORTEST_SECONDS) {
      return refuse(partEnd, 'The part must be at least a tenth of a second long.');
    }
    if (isOverLimit(partSeconds)) {
      return refuse(partEnd, 'The part is ' + lengthText(partSeconds) + ' long; this program takes at most ' +
        lengthText(limits.seconds_max) + ' at a time. Choose a shorter part.');
    }
    return part;
  }

  // The part's controls, for a sound that can be sent once the limits are known.
  function renderPart() {
    var item = playableSamples() && choice.chosen();
    var isShown = Boolean(item) && limits !== null && item.seconds >= soundFile.SHORTEST_SECONDS;
    var invalidBox = isShown ? chosenPart(item).invalidBox : null;
    var noteText = isShown ? sectionsText(item) : '';
    partFieldset.hidden = !isShown;
    webui.setTextIfChanged(byId('transcribe-part-note'), noteText);
    byId('transcribe-part-note').hidden = noteText === '';
    byId('transcribe-part-boxes').hidden = !partRange.checked;
    [partStart, partEnd].forEach(function (box) {
      box.classList.toggle('is-invalid', box === invalidBox);
      box.setAttribute('aria-invalid', String(box === invalidBox));
    });
  }

  function onPartChange() {
    choice.chosen().isPartChosen = true;
    renderPart();
    taskScreen.validate();
  }

  // "interview.m4a" -> "interview (10m00s-20m00s).m4a", at most the server's 255 characters.
  function partName(name, part) {
    function timeText(seconds) {
      return webui.formatClock(seconds * 1000).replace(/^(\d+):(\d\d):/, '$1h$2m').replace(':', 'm') + 's';
    }
    var base = webui.taskScreen.baseName(name);
    var extension = name.slice(base.length);
    var rangeText = ' (' + timeText(Math.floor(part.firstSample / soundFile.SAMPLE_RATE)) + '-' +
      timeText(Math.ceil(part.endSample / soundFile.SAMPLE_RATE)) + ')';
    var baseCharsMax = Math.max(0, 255 - rangeText.length - Array.from(extension).length);
    return webui.fileChoice.displayName(Array.from(base).slice(0, baseCharsMax).join('') + rangeText + extension);
  }

  partFieldset.addEventListener('input', onPartChange);
  partFieldset.addEventListener('change', onPartChange);
  [partStart, partEnd].forEach(function (box) {
    byId(box.id + '-player').addEventListener('click', function () {
      var seconds = Math.min(player.position(), choice.chosen().seconds);
      box.value = webui.videoTimeText(Math.round(seconds * 10) / 10);
      onPartChange();
    });
  });

  // Why a sound of these fields cannot be taken, whatever its part; '' when it can.
  function soundProblem(sound) {
    if (sound.isFileTooLarge) {
      return 'This file is larger than ' + webui.formatBytes(soundFile.FILE_BYTES_MAX) + '; this program takes recordings up to ' +
        lengthText(keptSecondsMax()) + '. Choose a shorter recording, or save only its sound.';
    }
    if (sound.seconds < soundFile.SHORTEST_SECONDS) {
      return soundFile.tooShortText;
    }
    if (sound.seconds > keptSecondsMax()) {
      return 'This recording is ' + lengthText(sound.seconds) + ' long; this program takes at most ' +
        lengthText(keptSecondsMax()) + '. Choose a shorter recording, or cut this one first.';
    }
    return '';
  }

  // The item's sound fields: seconds, samples (mono 16 kHz floats; null for a sound too long
  // to keep) and isFileTooLarge; isPartChosen once the user has changed the part.
  var choice = webui.createFileChoice({
    prefix: 'transcribe',
    screen: screen,
    uploadPath: '/api/uploads/audio',
    waitingButtons: [recordButton, recordOtherButton, partFieldset],
    isAccepting: function () {
      return !isRecorderBusy();
    },
    takeFiles: function (files) {
      if (isAskingToReplace || several.refuses(files)) {
        return true;
      }
      if (!isRecordingUnsaved()) {
        return several.takeFiles(files);
      }
      askToReplace(chooseOtherButton, function () {
        if (!several.takeFiles(files)) {
          holdUnsavedRecording();
          choice.choose(files[0]);
        }
      });
      return true;
    },
    onSettled: takeBackRecording,
    // Without it the browser would open the dropped file and end the recording.
    onRefusedDrop: function () {
      webui.announce(STOP_FIRST_TEXT);
    },
    words: {
      waitRead: 'Wait until the sound has been read.',
      reading: 'Reading the sound…',
      waitSent: WAIT_SENT_TEXT,
      preparing: 'Preparing the sound…',
      sending: 'Sending the sound…'
    },
    read: soundFile.decode,
    take: function (item, decoded) {
      Object.assign(item, soundFile.soundFields(decoded, keptSecondsMax()));
      presetPart(item);
    },
    forget: function (item) {
      item.samples = null;
      itemsByOutput = {};
      setSectionedRun(null);
      player.forget();
    },
    unreadableText: function () {
      return soundFile.unreadableText;
    },
    problemText: function (item) {
      return soundProblem(item) || chosenPart(item).reason;
    },
    detailText: function (item) {
      return item.isFileTooLarge ? '' : lengthText(item.seconds);
    },
    chosenText: function (item) {
      return ((item.name ? item.name + ': ' : '') + webui.formatDuration(item.seconds * 1000) + ' of sound. ' +
        sectionsText(item)).trim();
    },
    isConverted: function () {
      return true;
    },
    fileToSend: function (item) {
      if (!item.samples) {
        throw new Error('Choose the sound file again, then press Transcribe.');
      }
      return soundFile.wavBlob(sentPart.isWhole ? item.samples : item.samples.subarray(sentPart.firstSample, sentPart.endSample));
    },
    onChange: function () {
      if (choice && choice.chosen()) {
        reuseNote.hidden = true;
        // The note is about the recording, not about a file chosen after it.
        if ((recorder.note() || keptNote) && choice.chosen().file !== recordedFile) {
          keptNote = '';
          recorder.clearNote();
        }
      }
      player.render();
      renderPart();
      renderTimes();
      saveRecordingButton.hidden = !isRecordingChosen();
      // The browser takes the focus off a hidden button only later; focusAfterChoice needs it gone now.
      if (document.activeElement.closest('#transcribe-drop [hidden]')) {
        document.activeElement.blur();
      }
      taskScreen.validate();
    },
    // The Choose button went away with the choice: the focus goes on.
    focusAfterChoice: function () {
      return byId('transcribe-submit').disabled ? chooseOtherButton : byId('transcribe-submit');
    }
  });

  // Why no file can be taken now, or ''. Sections of one recording may still be on their way: they keep its samples.
  function sendingText() {
    return isListRun && taskScreen.isBatchPosting() ? 'Wait until the sound files have been sent, or press Stop.'
      : choice.isUploading() || (several.isOpen() && taskScreen.isSending()) ? WAIT_SENT_TEXT : '';
  }

  webui.fileTargets.transcribe = {
    busyText: function () {
      return isRecorderBusy() ? STOP_FIRST_TEXT : sendingText();
    },
    choose: choice.takeShown
  };

  // ------------------------------------------------------------ several sound files

  // About how many texts a sound of this length gives; exact only once its sections are cut.
  function textCountOf(seconds) {
    return isOverLimit(seconds)
      ? Math.max(2, Math.ceil(seconds / (limits.seconds_max - cutSpanSeconds(limits.seconds_max) / 2))) : 1;
  }

  function decodeForList(file) {
    return soundFile.decode(file).catch(function (error) {
      window.console.error('Transcribe: the file could not be read', error);
      throw new Error(soundFile.unreadableText);
    });
  }

  // The first body of a file, decoded again at its turn. run, of one submit: {language, task, secondsMax, textCount
  // (texts of the files accepted so far), sound (the one decoded sound, kept until its last section is made)}.
  async function listBody(row, run) {
    run.sound = null;
    var fields = soundFile.soundFields(await decodeForList(row.file), keptSecondsMax());
    var problem = soundProblem(fields);
    if (problem) {
      throw new Error(problem);
    }
    var sound = newSound(row.sentName, fields, run.secondsMax);
    sound.shownName = row.name;
    sound.row = row;
    var newCount = sound.sections ? sound.sections.length : 1;
    if (run.textCount + newCount > RUN_TEXTS_MAX) {
      var error = new Error('This recording gives ' + newCount + ' texts, more than fit in one run of at most ' +
        RUN_TEXTS_MAX + '. Press Transcribe again for the files left in the list.');
      error.isAboutRun = true;
      throw error;
    }
    run.sound = sound;
    return partBody(sound, sound.sections ? sound.sections[0] : wholePart(sound.samples), run);
  }

  // The first job of the file was accepted: its other sections.
  function listFollowers(row, run) {
    var sound = run.sound;
    var sections = sound.sections || [];
    run.textCount += Math.max(1, sections.length);
    row.firstJobName = sections.length > 0 ? sectionName(sound, sections[0]) : '';
    if (sections.length === 0) {
      releaseSound(row, run);
    }
    return sections.slice(1).map(function (section, sectionPos) {
      return { name: sectionName(sound, section), makeBody: function () {
        var body = partBody(sound, section, run); // it takes the samples before it returns
        if (sectionPos === sections.length - 2) {
          releaseSound(row, run);
        }
        return body;
      } };
    });
  }

  // The task screen keeps the entries of a run, so the samples must leave the sound itself.
  function releaseSound(row, run) {
    if (run.sound && run.sound.row === row) {
      run.sound.samples = null;
      run.sound = null;
    }
  }

  var several = webui.createFileSeveral({
    prefix: 'transcribe',
    noun: 'sound file',
    nouns: 'sound files',
    words: { submitLabel: 'Transcribe' },
    busyText: sendingText,
    focusAfterClear: formFocus,
    onOpen: function () {
      heldRecordings = [];
      keptNote = '';
      recorder.clearNote();
      reuseNote.hidden = true;
      choice.clear();
    },
    onChange: function () {
      taskScreen.validate();
    },
    // The length comes from a decode: the page's CSP lets no media element open a chosen file.
    readRow: async function (row) {
      var decoded = await decodeForList(row.file);
      row.isFileTooLarge = decoded.isFileTooLarge === true;
      row.seconds = row.isFileTooLarge ? 0 : decoded.duration;
    },
    problemText: soundProblem,
    detailText: function (row) {
      var textCount = textCountOf(row.seconds);
      return lengthText(row.seconds) + (textCount > 1 ? ' · about ' + textCount + ' sections' : '');
    },
    listProblem: function (sendableRows) {
      var textCount = sendableRows.reduce(function (sum, row) {
        return sum + textCountOf(row.seconds);
      }, 0);
      return textCount <= RUN_TEXTS_MAX ? '' : 'These sound files give about ' + textCount +
        ' texts; this program makes at most ' + RUN_TEXTS_MAX + ' at once. Choose fewer files.';
    },
    makeBody: listBody,
    followers: listFollowers,
    release: releaseSound
  });

  // ------------------------------------------------------------ the recording

  function isRecordingChosen() {
    var item = choice && choice.chosen();
    return Boolean(item) && item.file !== null && item.file === recordedFile;
  }

  function isRecordingUnsaved() {
    return isRecordingChosen() && !isRecordingSaved;
  }

  function holdUnsavedRecording() {
    if (isRecordingUnsaved()) {
      heldRecordings.push(recordedFile);
    }
  }

  // An accepted sound releases the held recordings; after a refused one the newest of them is
  // chosen again (true). Each leaves the hold first, so a refused recording cannot loop.
  function takeBackRecording(item, refusal) {
    var heldFile = refusal ? heldRecordings.pop() : null;
    if (!heldFile) {
      heldRecordings = [];
      return false;
    }
    recordedFile = heldFile;
    isRecordingSaved = false;
    keptNote = (item.name ? item.name + ': ' : '') + refusal + ' Your recording was kept.';
    recorder.clearNote();
    choice.choose(heldFile);
    return true;
  }

  // Replace focuses button and calls onReplace, unless the user has left the screen meanwhile.
  function askToReplace(button, onReplace) {
    isAskingToReplace = true;
    webui.confirm({
      title: 'Replace the unsaved recording?',
      text: 'The recording has not been saved to a file yet.',
      acceptLabel: 'Replace'
    }).then(function (isAccepted) {
      isAskingToReplace = false;
      if (isAccepted && !screen.hidden) {
        button.focus();
        onReplace();
      }
    });
  }

  // Moves the focus on when the button that had it went away.
  function renderRecorder() {
    var state = recorder.state();
    var isBusy = state !== 'idle';
    var isAsking = state === 'asking';
    var focused = document.activeElement;
    var hadFocus = recordPanel.contains(focused) || focused === recordButton || focused === recordOtherButton;
    webui.setTextIfChanged(byId('transcribe-record-text'), isAsking ? 'Allow the microphone when the browser asks.'
      : isBusy ? 'Recording ' + webui.formatClock(recorder.elapsedMs()) : '');
    var note = keptNote || recorder.note();
    if (note && note !== recordNote.textContent && !screen.hidden) {
      webui.announce(note);
    }
    webui.setTextIfChanged(recordNote, note);
    recordNote.hidden = note === '';
    if (state === shownRecorderState) {
      return;
    }
    shownRecorderState = state;
    if (!isBusy) {
      isAskingToDiscard = false; // the answer must not discard a later recording
    }
    recordPanel.hidden = !isBusy;
    stopRecordingButton.hidden = isAsking;
    recordButton.hidden = isBusy;
    recordOtherButton.hidden = isBusy;
    renderMissing();
    [chooseButton, chooseOtherButton, playButton].forEach(function (button) {
      webui.setDisabledReason(button, 'recording', isBusy ? true : null);
    });
    taskScreen.validate();
    renderTimes();
    if (hadFocus) {
      (isAsking ? cancelRecordingButton : isBusy ? stopRecordingButton
        : choice.chosen() ? recordOtherButton : recordButton).focus();
    }
    if (isAsking) {
      webui.announce('Allow the microphone when the browser asks.');
    } else if (state === 'recording') {
      webui.announce('Recording.');
    }
  }

  recorder = webui.createSoundRecorder({
    secondsMax: function () {
      return limits ? limits.seconds_max : null;
    },
    onChange: renderRecorder,
    // A Choose button that has the focus passes it on after the choice, as for a chosen file.
    onFile: function (file) {
      if (document.activeElement === recordButton || document.activeElement === recordOtherButton) {
        (choice.chosen() ? chooseOtherButton : chooseButton).focus();
      }
      holdUnsavedRecording();
      recordedFile = file;
      isRecordingSaved = false;
      keptNote = '';
      renderRecorder();
      if (several.isOpen()) {
        several.takeFiles([file]); // one file closes the list
      }
      choice.choose(file);
    }
  });

  function startRecording() {
    player.rewind();
    keptNote = '';
    recorder.start();
  }

  // The recording goes on during the question; one that ends meanwhile is kept, whatever the answer.
  function cancelRecording() {
    if (isAskingToDiscard) {
      return;
    }
    if (recorder.elapsedMs() < DISCARD_UNASKED_MS) {
      recorder.cancel();
      return;
    }
    isAskingToDiscard = true;
    webui.confirm({
      title: 'Discard this recording?',
      text: 'It continues until you answer. A discarded recording cannot be brought back.',
      acceptLabel: 'Discard',
      cancelLabel: 'Keep recording'
    }).then(function (isAccepted) {
      var isStillAsked = isAskingToDiscard;
      isAskingToDiscard = false;
      if (isAccepted && isStillAsked && recorder.state() === 'recording') {
        cancelRecordingButton.focus();
        recorder.cancel();
      } else if (!isRecorderBusy() && !screen.hidden) {
        // Cancel, which had the focus, is hidden now.
        (choice.chosen() ? chooseOtherButton : chooseButton).focus();
      }
    });
  }

  [recordButton, recordOtherButton].forEach(function (button) {
    button.addEventListener('click', function () {
      if (isAskingToReplace || several.refuses([])) {
        return;
      }
      if (isRecordingUnsaved()) {
        askToReplace(button, startRecording);
      } else {
        startRecording();
      }
    });
  });
  saveRecordingButton.addEventListener('click', function () {
    webui.taskScreen.saveBlob(recordedFile, recordedFile.name);
    isRecordingSaved = true;
    webui.announce('Recording saved.');
  });
  webui.askBeforeUnload(function () {
    return recorder.state() === 'recording' || recorder.state() === 'stopping' ||
      isRecordingUnsaved() || heldRecordings.length > 0;
  });
  stopRecordingButton.addEventListener('click', recorder.stop);
  cancelRecordingButton.addEventListener('click', cancelRecording);
  document.addEventListener('webui:route', function (event) {
    if (event.detail.screenName !== 'transcribe') {
      player.rewind();
      recorder.stop();
    }
  });

  // ------------------------------------------------------------ the form

  function isLanguageListed(code) {
    return Array.prototype.some.call(languageSelect.options, function (option) {
      return option.value === code;
    });
  }

  // "Detect" first, then the model's languages by name.
  function fillLanguages(languages) {
    var sorted = languages.slice().sort(function (languageA, languageB) {
      return languageA.name.localeCompare(languageB.name, 'en');
    });
    var key = sorted.map(function (language) {
      return language.code;
    }).join(' ');
    if (key !== languagesKey) {
      languagesKey = key;
      languageSelect.length = 1;
      sorted.forEach(function (language) {
        var option = document.createElement('option');
        option.value = language.code;
        option.textContent = language.name;
        languageSelect.appendChild(option);
      });
      languageSelect.value = isLanguageListed(wantedLanguage) ? wantedLanguage : '';
    }
  }

  function readForm() {
    return { language: languagesKey === null ? wantedLanguage : languageSelect.value,
      task: translateRadio.checked ? 'translate' : 'transcribe' };
  }

  // values.model comes only from Reuse settings; the sound is not kept, so the note says so.
  function writeForm(values) {
    if (typeof values.language === 'string') {
      wantedLanguage = values.language;
      if (languagesKey !== null) {
        languageSelect.value = isLanguageListed(wantedLanguage) ? wantedLanguage : '';
      }
    }
    (values.task === 'translate' ? translateRadio : spokenRadio).checked = true;
    if (typeof values.model !== 'string') {
      return;
    }
    var isModelHere = webui.checkpoints.onDisk('transcribe').some(function (entry) {
      return entry.id === values.model;
    });
    if (isModelHere) {
      webui.checkpoints.select('transcribe', values.model);
    }
    var noteText = (isModelHere ? '' : 'The model of this text is not on the server; the model was left as it is. ') +
      (choice.chosen() || several.isOpen() ? '' : 'The sound itself is not kept: choose the sound file again.');
    webui.setTextIfChanged(reuseNote, noteText);
    reuseNote.hidden = noteText === '';
    if (noteText) {
      webui.announce(noteText);
    }
  }

  // The control of the sound choice that takes the focus; the Choose buttons are disabled during a recording.
  function formFocus() {
    if (isRecorderBusy()) {
      return recorder.state() === 'asking' ? cancelRecordingButton : stopRecordingButton;
    }
    return choice.chosen() ? chooseOtherButton : chooseButton;
  }

  function validate() {
    if (isRecorderBusy()) {
      return STOP_FIRST_TEXT;
    }
    if (several.isOpen()) {
      return several.reason();
    }
    return choice.chosen() ? choice.reason() : 'Choose a sound file first.';
  }

  // A decoded item {samples, seconds} as the requests need it: name ('' for none), recordingId (new for each
  // attempt) and sections (null within secondsMax).
  function newSound(name, item, secondsMax) {
    return { name: name, samples: item.samples, seconds: item.samples.length / soundFile.SAMPLE_RATE,
      recordingId: webui.newId('rec-'), sections: item.seconds > secondsMax ? sectionsOf(item, secondsMax) : null };
  }

  function wholePart(samples) {
    return { isWhole: true, firstSample: 0, endSample: samples.length };
  }

  // sound.shownName is what a list shows for a file without a usable name.
  function sectionName(sound, section) {
    return sound.name ? partName(sound.name, section)
      : (sound.shownName ? sound.shownName + ', section ' : 'Section ') + (sound.sections.indexOf(section) + 1);
  }

  // Adds the fields of part to body, which holds the upload. settings: {language ('' for Detect), task (null for a
  // model that cannot translate)}.
  function completeBody(body, sound, part, settings) {
    if (sound.name) {
      body.name = part.isWhole ? sound.name : partName(sound.name, part);
    }
    if (!part.isWhole) {
      body.part_start_seconds = part.firstSample / soundFile.SAMPLE_RATE;
    }
    if (settings.language) {
      body.language = settings.language;
    }
    if (settings.task) {
      body.task = settings.task;
    }
    if (sound.sections) {
      body.recording = { id: sound.recordingId, part: sound.sections.indexOf(part) + 1, part_count: sound.sections.length,
        seconds: sound.seconds };
    }
    return body;
  }

  // Uploads the part and gives its request body.
  async function partBody(sound, part, settings) {
    var wav = soundFile.wavBlob(sound.samples.subarray(part.firstSample, part.endSample));
    var reply = await webui.fileChoice.uploadBlob('/api/uploads/audio', wav);
    return completeBody({ upload: reply.upload.id }, sound, part, settings);
  }

  // The entries of a named run that sends these sections of the sound.
  function sectionEntries(sound, sections, settings) {
    return sections.map(function (section) {
      return { name: sectionName(sound, section), makeBody: function () {
        return partBody(sound, section, settings);
      }, onEnd: function () {}, onStopped: function () {} };
    });
  }

  // The upload, then POST /api/transcribe. Of several sections or files only the first is sent here: the task
  // screen sends the others from the entries, also when another sound is chosen by then.
  function requestBody(values) {
    var settings = { language: values.language, task: limits.can_translate ? values.task : null };
    sentEntries = null;
    setSectionedRun(null);
    if (several.isOpen()) {
      sentItem = null;
      return several.firstBody(Object.assign(settings, { secondsMax: limits.seconds_max, textCount: 0, sound: null }));
    }
    var item = choice.chosen();
    sentItem = item;
    sentPart = chosenPart(item);
    var sound = newSound(item.name, item, sentPart.isWhole ? limits.seconds_max : Infinity);
    if (sound.sections) {
      sentPart = sound.sections[0];
      setSectionedRun({ sound: sound, settings: settings, model: webui.checkpoints.selected('transcribe'), item: item,
        missing: [], missingText: '' });
    }
    return choice.sourceBody().then(function (body) {
      reuseNote.hidden = true;
      itemsByOutput[sound.recordingId] = item;
      sentEntries = sound.sections && sectionEntries(sound, sound.sections, settings);
      return completeBody(body, sound, sentPart, settings);
    });
  }

  // ------------------------------------------------------------ the missing sections

  function setSectionedRun(run) {
    sectionedRun = run;
    renderMissing();
  }

  // Why the missing sections cannot be sent now, or ''.
  function missingReason() {
    var selected = webui.checkpoints.selected('transcribe');
    return isRecorderBusy() ? STOP_FIRST_TEXT : selected && selected.id === sectionedRun.model.id ? ''
      : 'This recording was started with ' + sectionedRun.model.name + '. Choose that model to add its missing sections.';
  }

  function renderMissing() {
    var count = sectionedRun ? sectionedRun.missing.length : 0;
    missingBox.hidden = count === 0;
    if (count > 0) {
      webui.setTextIfChanged(byId('transcribe-missing-text'), sectionedRun.missingText);
      webui.setTextIfChanged(byId('transcribe-missing-label'),
        count === 1 ? 'Transcribe the missing section' : 'Transcribe the ' + count + ' missing sections');
      webui.setDisabledReason(missingButton, 'missing', isResending ? true : missingReason());
    }
  }

  // Reads which parts of the run have no text and shows them; null when another run or a later read took its place.
  // The list of the task screen can be too short for it.
  async function readMissing(run) {
    var request = {};
    run.request = request;
    var outputs = (await webui.api.get('/api/outputs/transcript?limit=200')).outputs;
    if (run !== sectionedRun || run.request !== request) {
      return null;
    }
    var partCount = run.sound.sections.length;
    var missing = webui.transcriptJoin.missingParts(outputs, run.sound.recordingId, partCount);
    // Without any text a new Transcribe does the same.
    run.missing = missing.length < partCount ? missing : [];
    run.missingText = webui.transcriptJoin.missingText(webui.transcriptJoin.entriesOf(outputs, run.sound.recordingId));
    renderMissing();
    return missing;
  }

  function updateMissing() {
    if (sectionedRun && !isResending && !taskScreen.isBusy()) {
      readMissing(sectionedRun).catch(function (error) {
        window.console.error('Transcribe: the missing sections could not be read', error);
      });
    }
  }

  // The body of the first missing section; the others follow through batchBodies.
  async function missingBody(run) {
    var sendStatus = byId('transcribe-send-status');
    var entries = sectionEntries(run.sound, run.missing.map(function (part) {
      return run.sound.sections[part - 1];
    }), run.settings);
    webui.setTextIfChanged(sendStatus, 'Sending the sound…');
    try {
      var body = await entries[0].makeBody();
      // The next press uploads it again.
      entries[0].onUnsent = function () {
        webui.api.del('/api/uploads/' + encodeURIComponent(body.upload)).catch(function () {});
      };
      sentItem = run.item;
      sentEntries = entries;
      return body;
    } finally {
      webui.setTextIfChanged(sendStatus, '');
    }
  }

  // Reads the list again first: another page may have changed it.
  async function sendMissing() {
    var run = sectionedRun;
    if (isResending || taskScreen.isBusy() || taskScreen.isSending()) {
      return;
    }
    isResending = true;
    renderMissing();
    try {
      var missing = await readMissing(run);
      if (!missing) {
        return;
      }
      if (missing.length === 0) {
        if (screen.getAttribute('data-screen-state') === 'failed') {
          webui.setScreenState(screen, 'ready'); // the alert named the sections that were missing
        }
        webui.announce('Every section has its text now.');
        taskScreen.refreshRecent();
        textBox.focus({ preventScroll: true });
      } else if (run.missing.length === 0) {
        taskScreen.showError('The sound was not transcribed.', 'The texts of this recording are no longer on the server. ' +
          'Press Transcribe to send the whole recording again.');
      } else if (!taskScreen.isBusy() && !missingReason()) {
        await taskScreen.sendBody(function () {
          return missingBody(run);
        });
      }
    } catch (error) {
      window.console.error('Transcribe: the missing sections could not be read', error);
      if (run === sectionedRun) {
        taskScreen.showError('The sound was not transcribed.', 'The texts of this recording could not be read. Try again.');
      }
    } finally {
      isResending = false;
      renderMissing();
      // The button lost the focus while it was disabled.
      if (!screen.hidden && (document.activeElement === document.body || document.activeElement === missingButton)) {
        missingButton.focus();
      }
    }
  }

  missingButton.addEventListener('click', sendMissing);
  webui.checkpoints.subscribe(renderMissing);

  // ------------------------------------------------------------ results

  var outputSource = webui.taskScreen.outputSource;
  var recordingOf = webui.taskScreen.recordingOf;

  function sourceName(output) {
    return outputSource(output).name || 'Sound file';
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, sourceName(output));
  }

  // Whether the text is an English translation; a text without a task is in the spoken language.
  function isTranslated(output) {
    return (output.settings || {}).task === 'translate';
  }

  // "interview.m4a" -> "interview".
  function sourceBase(output) {
    var source = outputSource(output);
    return (source.name && webui.taskScreen.baseName(source.name)) || 'transcript-' + output.id;
  }

  // "interview.m4a" -> "interview.txt", translated "interview (English).txt"; "Interview Ana, section 2 of 3.txt".
  function fileName(output) {
    return webui.taskScreen.savedBase(output, sourceBase(output)) + (isTranslated(output) ? ' (English)' : '') + '.txt';
  }

  // "Portuguese, detected, translated to English · 3:12 · Whisper Base · took 1 min 2 s".
  function resultDetailText(output) {
    var info = output.info || {};
    var parts = [];
    if (info.language_name) {
      parts.push(info.language_name + (info.is_language_detected ? ', detected' : '') +
        (isTranslated(output) ? ', translated to English' : ''));
    }
    if (typeof info.duration_seconds === 'number') {
      parts.push(webui.taskScreen.clipDuration(info.duration_seconds));
    }
    if (output.checkpoint && output.checkpoint.name) {
      parts.push(output.checkpoint.name);
    }
    if (typeof info.elapsed_seconds === 'number') {
      parts.push(webui.taskScreen.tookText(info.elapsed_seconds));
    }
    return webui.taskScreen.namedDetail(output, outputSource(output).name, parts.join(' · '));
  }

  // Why the shown text cannot be copied or sent to another screen; null when it can.
  function setTextReason(reason) {
    [copyButton, speakButton, chatButton].forEach(function (button) {
      webui.setDisabledReason(button, 'text', reason);
    });
  }

  // The times, when they are shown, stay.
  function fillTextBox(text, isNote) {
    if (!areTimesShown()) {
      drawnTimes = null;
      textBox.setAttribute('data-empty', String(isNote));
      textBox.textContent = text;
    }
  }

  // text: the file's text, null while it is read, '' when nothing was heard.
  function showText(text) {
    var isEmpty = !text;
    fillTextBox(text === null ? 'Reading the text…' : text || 'No speech was found in this sound.', isEmpty);
    setTextReason(text === null ? 'Wait until the text has been read.'
      : isEmpty ? 'There is no text to copy.' : null);
  }

  // Says what the text does not show; an older result has only cut_part_count.
  function renderResultNote(info) {
    var sentences = [];
    if (info.cut_part_count > 0) {
      sentences.push('Part of the speech may be missing from this text.');
    }
    if (info.left_out_part_count > 0) {
      sentences.push(info.left_out_part_count === 1 ? '1 part without speech was left out.'
        : info.left_out_part_count + ' parts without speech were left out.');
    }
    if (info.repeated_part_count > 0) {
      sentences.push('Text that repeated many times is shown once.');
    }
    webui.setTextIfChanged(byId('transcribe-result-note'), sentences.join(' '));
    byId('transcribe-result-note').hidden = sentences.length === 0;
  }

  // The focus goes to the text when the control or line that had it went away.
  function renderResult(output) {
    var focused = document.activeElement;
    var hadFocus = byId('transcribe-result-body').contains(focused);
    if (!shownOutput || shownOutput.id !== output.id) {
      showWholeResult('', '');
      if (shownOutput && shownOutput.id === unprotectedId) {
        unprotectedId = null;
      }
    }
    shownOutput = output;
    renderKeepNote();
    byId('transcribe-whole').hidden = !recordingOf(output);
    webui.setTextIfChanged(byId('transcribe-result-name'), resultName(output));
    webui.setTextIfChanged(byId('transcribe-result-detail'), resultDetailText(output));
    renderResultNote(output.info || {});
    renderSubtitleControls(output);
    readText(output);
    if (areTimesShown()) {
      readTimes(output);
    }
    if (hadFocus && (!focused.isConnected || focused.closest('[hidden]'))) {
      textBox.focus({ preventScroll: true });
    }
  }

  // A correction from another page deletes the files of the one before: the list then gives the new addresses.
  function fetchText(url) {
    return window.fetch(url, { cache: 'no-store' }).then(function (reply) {
      if (reply.status === 404) {
        taskScreen.refreshRecent();
      }
      if (!reply.ok) {
        throw new Error('HTTP ' + reply.status);
      }
      return reply.text();
    });
  }

  // The whole text comes from the output's .txt file; a reply for another output is dropped.
  function readText(output) {
    if (shownText && shownText.url === output.url) {
      showText(shownText.text);
      return;
    }
    shownText = { url: output.url, text: null };
    showText(null);
    var request = shownText;
    fetchText(output.url).then(function (text) {
      if (shownText === request) {
        request.text = text.replace(/\s+$/, '');
        showText(request.text);
      }
    }, function (error) {
      window.console.error('Transcribe: the text file could not be read', error);
      if (shownText === request) {
        fillTextBox('The text could not be read. Press Save text to save the file.', true);
        setTextReason('The text could not be read.');
        shownText = null;
      }
    });
  }

  // ------------------------------------------------------------ the times

  function areTimesShown() {
    return isTimesWanted && Boolean(shownOutput.vtt_url);
  }

  // Where the sent part began in the chosen sound; null for a whole sound.
  function partStartSeconds(output) {
    var seconds = (output.settings || {}).part_start_seconds;
    return typeof seconds === 'number' ? seconds : null;
  }

  // Translate has no model for some languages; the reads this needs wait until the screen shows.
  function renderTranslateButton() {
    if (shownOutput && !screen.hidden) {
      webui.setDisabledReason(translateButton, 'language', webui.translateScreen.languageReason(shownOutput));
    }
  }

  function renderSubtitleControls(output) {
    var hasSubtitles = Boolean(output.vtt_url);
    webui.setAlertText(timesError, '');
    timesButton.hidden = !hasSubtitles;
    correctButton.hidden = !hasSubtitles;
    byId('transcribe-result-part-note').hidden = !hasSubtitles || partStartSeconds(output) === null;
    byId('transcribe-subtitles').hidden = !hasSubtitles;
    byId('transcribe-add-to-video').hidden = !hasSubtitles;
    translateButton.hidden = !hasSubtitles;
    byId('transcribe-translate-reason').hidden = !hasSubtitles;
    webui.setAlertText(byId('transcribe-translate-error'), '');
    renderTranslateButton();
    webui.setTextIfChanged(byId('transcribe-times-label'), areTimesShown() ? 'Show text' : 'Show times');
    if (hasSubtitles) {
      subtitleCues.setSaveLinks('transcribe', output, webui.taskScreen.baseName(fileName(output)));
    }
  }

  // A reply for another output is dropped; after a failure the text shows again.
  function readTimes(output) {
    if (!shownTimes || shownTimes.url !== output.vtt_url) {
      var request = { url: output.vtt_url, cues: null };
      shownTimes = request;
      fetchText(output.vtt_url).then(function (vtt) {
        return subtitleCues.parseCues(vtt, partStartSeconds(output) || 0);
      }).then(function (cues) {
        request.cues = cues;
        renderTimes();
      }, function (error) {
        window.console.error('Transcribe: the subtitle file could not be read', error);
        if (shownTimes !== request) {
          return;
        }
        shownTimes = null;
        if (areTimesShown() && shownOutput.vtt_url === request.url) {
          isTimesWanted = false;
          renderResult(shownOutput);
          webui.setAlertText(timesError, 'The times could not be read. Press Show times to try again.');
        }
      });
    }
    renderTimes();
  }

  // Whether the player holds the sound of the text and can play.
  function isSoundPlayable(output) {
    var recording = recordingOf(output);
    return playableSamples() !== null && !isRecorderBusy() &&
      itemsByOutput[recording ? recording.id : output.id] === choice.chosen();
  }

  function playCue(cue) {
    webui.setAlertText(timesError, '');
    player.play(cue.startSeconds, function () {
      webui.setAlertText(timesError, 'The sound could not be played. Press the line again.');
    });
  }

  // Draws the shown times again only when the lines change or start or stop to be buttons.
  function renderTimes() {
    if (!shownOutput || !areTimesShown() || !shownTimes || shownTimes.url !== shownOutput.vtt_url) {
      return;
    }
    var cues = shownTimes.cues;
    var isPlayable = isSoundPlayable(shownOutput);
    if (drawnTimes && drawnTimes.cues === cues && drawnTimes.isPlayable === isPlayable) {
      return;
    }
    var hadFocus = textBox.contains(document.activeElement);
    drawnTimes = { cues: cues, isPlayable: isPlayable };
    textBox.setAttribute('data-empty', String(!cues));
    if (cues) {
      textBox.replaceChildren.apply(textBox, cues.map(function (cue) {
        return subtitleCues.cueLine(cue, isPlayable ? playCue : null);
      }));
    } else {
      textBox.textContent = 'Reading the times…';
    }
    if (hadFocus) {
      textBox.focus({ preventScroll: true });
    }
  }

  correctButton.addEventListener('click', function () {
    textEdit.open(correctButton, shownOutput);
  });

  timesButton.addEventListener('click', function () {
    isTimesWanted = !isTimesWanted;
    renderResult(shownOutput);
  });

  byId('transcribe-add-to-video').addEventListener('click', function () {
    webui.subtitleVideoScreen.openText(shownOutput);
  });

  // ------------------------------------------------------------ the whole recording

  var WHOLE_TYPES = { txt: 'text/plain', srt: 'application/x-subrip', vtt: 'text/vtt' };

  // Both name the saved file, so they stay true when another text is shown meanwhile.
  function showWholeResult(note, error) {
    wholeNote.textContent = note;
    wholeNote.hidden = note === '';
    webui.setAlertText(wholeError, error);
  }

  // Joins the files of all sections of the output's recording and saves them as one; saves nothing when one cannot be read.
  async function saveWhole(output, format) {
    var join = webui.transcriptJoin;
    // "interview (10m00s-20m00s)" -> "interview (whole).txt", translated "interview (whole, English).txt"; see partName.
    var name = webui.taskScreen.savedBase(output, sourceBase(output).replace(/ \([\dhms]+-[\dhms]+\)$/, ''), true) +
      (isTranslated(output) ? ' (whole, English).' : ' (whole).') + format;

    function refuse(reason) {
      showWholeResult('', '"' + name + '" was not saved. ' + reason);
    }

    showWholeResult('', '');
    try {
      var entries = join.entriesOf((await webui.api.get('/api/outputs/transcript?limit=200')).outputs, recordingOf(output).id);
      if (entries.length === 0) {
        refuse('The texts of this recording are no longer on the server.');
        return;
      }
      var missingText = join.missingText(entries);
      missingText = missingText && ' ' + missingText;
      var spoken = entries.filter(function (entry) {
        return entry.output && entry.output.info.preview;
      });
      var urlField = format === 'txt' ? 'url' : format + '_url';
      if (spoken.length === 0) {
        refuse('No speech was found in this recording.' + missingText);
        return;
      }
      var withoutFile = spoken.find(function (entry) {
        return !entry.output[urlField];
      });
      if (withoutFile) {
        refuse('The text of ' + join.rangeText(withoutFile) + ' has no subtitles. Save the text instead.');
        return;
      }
      var files = await Promise.all(entries.map(function (entry) {
        return spoken.includes(entry) ? fetchText(entry.output[urlField]) : '';
      }));
      webui.taskScreen.saveBlob(new window.Blob([format === 'txt' ? join.joinTexts(entries, files)
        : join.joinSubtitles(entries, files, format)], { type: WHOLE_TYPES[format] + ';charset=utf-8' }), name);
      var savedText = '"' + name + '" was saved.' + missingText;
      showWholeResult(missingText && savedText, '');
      webui.announce(savedText);
    } catch (error) {
      window.console.error('Transcribe: the whole recording could not be read', error);
      refuse('The texts of this recording could not be read. Try again.');
    }
  }

  byId('transcribe-whole').addEventListener('click', function (event) {
    var item = event.target.closest('[data-whole-format]');
    if (item) {
      byId('transcribe-save-whole').focus(); // the menu, which had the focus, closes
      saveWhole(shownOutput, item.getAttribute('data-whole-format'));
    }
  });

  var PREVIEW_VISIBLE_CHARS = 60; // of a row's preview, on a phone too

  function previewText(output) {
    return (output.info || {}).preview || 'No speech was found in this sound.';
  }

  // During a search the text around a found word replaces a preview that does not show it.
  function renderSearchedRow(row, output, words) {
    var visibleText = [webui.field(row, 'name').textContent, webui.field(row, 'duration').textContent,
      previewText(output).slice(0, PREVIEW_VISIBLE_CHARS)].join('\n');
    var excerpt = webui.transcriptTexts.excerpt(output, words, visibleText);
    webui.fillFields(row, { preview: excerpt || previewText(output) });
    webui.field(row, 'preview').classList.toggle('is-excerpt', excerpt !== '');
  }

  function renderItem(output) {
    var row = webui.cloneTemplate('tpl-transcript-row');
    var info = output.info || {};
    row.setAttribute('data-transcript-id', output.id);
    webui.fillFields(row, {
      name: resultName(output),
      preview: previewText(output),
      duration: webui.taskScreen.namedDetail(output, outputSource(output).name,
        [typeof info.duration_seconds === 'number' ? webui.taskScreen.clipDuration(info.duration_seconds) : '',
          isTranslated(output) ? 'in English' : ''].filter(Boolean).join(' · '))
    });
    return row;
  }

  copyButton.addEventListener('click', function () {
    if (shownText && shownText.text) {
      webui.copyText(copyButton, shownText.text);
    }
  });
  speakButton.addEventListener('click', function () {
    webui.speakScreen.takeText(shownText.text);
  });
  chatButton.addEventListener('click', function () {
    webui.chatScreen.startWithText(shownText.text);
  });

  translateButton.addEventListener('click', function () {
    webui.setAlertText(byId('transcribe-translate-error'),
      webui.translateScreen.takeTranscript(shownOutput, shownText && shownText.text));
  });
  webui.checkpoints.subscribe(renderTranslateButton);
  document.addEventListener('webui:route', renderTranslateButton);

  taskScreen = webui.createTaskScreen({
    screen: 'transcribe',
    task: 'transcribe',
    kind: 'transcript',
    endpoint: '/api/transcribe',
    submitLabel: 'Transcribe',
    failureTitle: 'The sound was not transcribed.',
    doneAnnouncement: 'The text is ready.',
    deleteTitle: 'Delete this text?',
    deleteText: function (output) {
      var source = outputSource(output);
      return source.name ? 'The text of "' + webui.taskScreen.excerpt(source.name) + '" is deleted from the server.'
        : 'This text is deleted from the server.';
    },
    deletedAnnouncement: 'Text deleted.',
    deleteFailureTitle: 'The text was not deleted.',
    keptNoun: 'texts',
    keptNote: 'Each section of a long recording counts as one text. The sound files are not kept.',
    fileName: fileName,
    // "Reading the sound", "Part 2 of 7", "Saving the text".
    progressText: webui.taskScreen.jobDetailText,
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    batchBodies: function (body) {
      var entries = several.batchBodies(body);
      isListRun = entries[0] !== body;
      entries = isListRun ? entries : sentEntries || [body];
      sentEntries = null; // it holds the samples of the whole recording
      return entries;
    },
    // The job itself already says "Part 2 of 20".
    batchPartName: function () {
      return isListRun ? 'Text' : 'Section';
    },
    batchSendingText: 'Sending the sound',
    showsFirstOfBatch: true,
    isRefusalForAll: webui.pictureScreens.isRefusalForAll,
    unsentText: function (unsentCount, unsentNames, partName) {
      if (partName === 'Text') {
        return 'The page was reloaded before these sounds were sent: "' + unsentNames.join('", "') +
          '". Choose their files again.';
      }
      return 'The page was reloaded before ' + (unsentCount === 1 ? '1 section was' : unsentCount + ' sections were') +
        ' sent. Choose the recording again and transcribe the missing part.';
    },
    onStarted: function (body, job) {
      startedSound = { jobId: job.id, item: sentItem };
    },
    onDone: function (job) {
      if (startedSound && startedSound.jobId === job.id && startedSound.item === choice.chosen()) {
        itemsByOutput[job.result.output.id] = startedSound.item;
      }
    },
    settingsFromOutput: function (output) {
      return { language: (output.settings && output.settings.language) || '',
        task: isTranslated(output) ? 'translate' : 'transcribe', model: output.checkpoint && output.checkpoint.id };
    },
    formFocus: formFocus,
    resultBodyId: 'transcribe-result-body',
    recentListId: 'transcribe-list',
    fullTexts: webui.transcriptTexts,
    renderSearchedRow: renderSearchedRow,
    resultActionIds: { reuse: 'transcribe-reuse-settings', remove: 'transcribe-delete' },
    focusAfterDoneId: 'transcribe-result-text',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });

  screen.addEventListener('webui:checkpoint', function (event) {
    var entry = event.detail.entry;
    if (entry && entry.limits) {
      limits = entry.limits;
      fillLanguages(limits.languages || []);
      byId('transcribe-task').hidden = !limits.can_translate;
      var item = choice.chosen();
      if (item && !item.isReading && !item.isPartChosen) {
        presetPart(item);
      }
      choice.render();
      several.render(); // the sections and the refusals follow the limits
      renderPart();
      taskScreen.validate();
    }
  });

  languageSelect.addEventListener('change', function () {
    wantedLanguage = languageSelect.value;
  });
})();
