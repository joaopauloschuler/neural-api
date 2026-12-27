/*
 * speak.js -- the Speak screen: the voice list of the chosen voice model, the
 * speed slider, webui.createTaskScreen for POST /api/speech and the clips of
 * GET /api/outputs/speech, "Make one file" (POST /api/speech/join), and the times of a clip's
 * lines from the .vtt file beside it (subtitle-cues.js). A Word or text file can fill the text box.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var MAX_CLIPS = 10; // that one press of Speak makes
  var FILE_MAX_MEGABYTES = 2; // of a text file
  var JOIN_TIMEOUT_MS = 60 * 1000;
  var CUE_START_TOLERANCE = 0.01; // seconds: a player may land just before the time it was set to
  var SENTENCE_ENDS = '.!?…';
  var SENTENCE_CLOSERS = '"\'”’»)]'; // may stand between the end of a sentence and the space

  var screen = byId('screen-speak');
  var textBox = byId('speak-text');
  var fileInput = byId('speak-file');
  var fileError = byId('speak-file-error');
  var voiceSelect = byId('speak-voice');
  var speedSlider = byId('speak-speed');
  // The server's default speed until the user or the remembered form sets one.
  var speedDefault = webui.defaultedSlider(speedSlider, function () {
    showSpeed();
  }, true);
  var speedValue = byId('speak-speed-value');
  var resultNote = byId('speak-result-note');
  var reuseNote = byId('speak-reuse-note');
  var clipCountNote = byId('speak-clip-count');
  var joinButton = byId('speak-join');
  var joinError = byId('speak-join-error');
  var player = byId('speak-player');
  var resultText = byId('speak-result-text');
  var timesButton = byId('speak-times');
  var timesError = byId('speak-times-error');
  var addMusicError = byId('speak-add-music-error');
  var noteModelId = null;       // the model the last reuse chose or kept; its note is about no other
  var wantedVoice = null;       // of the remembered form or a clip, until a voice list on disk is checked
  var clipVoiceName = '';       // the name of wantedVoice while the note may still have to name it
  var shownVoicesKey = '';
  var limits = null;            // "limits" of the voice model in GET /api/checkpoints/<id>
  var taskScreen = null;
  var submittedText = '';       // the text of the last request
  var shownClipText = '';       // of the clip last shown, which may be deleted since
  var seriesIds = [];           // the clips of the last long text, played one after another; empty without a series
  var joiningIds = {};          // the texts (settings.series.id) whose clips the server is joining
  var joinErrorId = '';         // the one whose failure joinError tells about
  var isTimesWanted = false;    // Show times was pressed; a clip without subtitles shows its text
  var shownTimes = null;        // {url, cues} while times are shown, cues null until read; null while the text is
  var isScreenShown = !screen.hidden;
  var fileSerial = 0;           // a file read before the last choice, or before the user left, is dropped

  function codePointCount(text) {
    return Array.from(text).length;
  }

  function isSpace(character) {
    return /\s/.test(character);
  }

  // Where the text before the space at pos ends: 'paragraph' (a line break follows, as the
  // server's reader takes it), 'sentence' or 'word'.
  function endingAt(characters, pos) {
    for (var spacePos = pos; spacePos < characters.length && isSpace(characters[spacePos]); spacePos += 1) {
      if (characters[spacePos] === '\n' || characters[spacePos] === '\r') {
        return 'paragraph';
      }
    }
    var lastPos = pos - 1;
    while (lastPos > 0 && SENTENCE_CLOSERS.indexOf(characters[lastPos]) >= 0) {
      lastPos -= 1;
    }
    return SENTENCE_ENDS.indexOf(characters[lastPos]) >= 0 ? 'sentence' : 'word';
  }

  // The end of the piece of at most limit characters that starts at startPos: the last paragraph
  // end, else sentence end, that leaves it at least half full, else white space, else the limit.
  function pieceEnd(characters, startPos, limit) {
    var lastSentenceEnd = 0;
    var lastWordEnd = 0;
    for (var pos = startPos + limit; pos > startPos; pos -= 1) {
      if (isSpace(characters[pos]) && !isSpace(characters[pos - 1])) {
        lastWordEnd = lastWordEnd || pos;
        var ending = pos - startPos >= limit / 2 ? endingAt(characters, pos) : 'word';
        if (ending === 'paragraph') {
          return pos;
        }
        if (ending === 'sentence') {
          lastSentenceEnd = lastSentenceEnd || pos;
        }
      }
    }
    return lastSentenceEnd || lastWordEnd || startPos + limit;
  }

  // The pieces of text of at most limit characters (code points, as the server counts them);
  // a text within the limit is one unchanged piece. Only white space at a cut and around the text goes.
  function splitText(text, limit) {
    if (codePointCount(text) <= limit) {
      return [text];
    }
    var characters = Array.from(text.trim());
    var pieces = [];
    var startPos = 0;
    while (characters.length - startPos > limit) {
      var endPos = pieceEnd(characters, startPos, limit);
      pieces.push(characters.slice(startPos, endPos).join(''));
      startPos = endPos;
      while (isSpace(characters[startPos])) {
        startPos += 1;
      }
    }
    return pieces.concat(characters.slice(startPos).join(''));
  }

  // One text per clip; the whole text until the limits are here.
  function clipTexts(text) {
    return limits ? splitText(text, limits.max_text_chars) : [text];
  }

  // "1.0×", "1.3×", "1.25×"; '' without a speed.
  function speedText(speed) {
    var text = webui.formatSettingValue(speed);
    return text && (text.indexOf('.') < 0 ? text + '.0' : text) + '×';
  }

  function showSpeed() {
    speedValue.textContent = speedText(Number(speedSlider.value));
  }

  // Also keeps a clip's voice that still waits for its list from adding a note later.
  function hideReuseNote() {
    clipVoiceName = '';
    reuseNote.textContent = '';
    reuseNote.hidden = true;
  }

  // Adds the sentence to the reuse note and announces it.
  function addReuseNote(sentence) {
    reuseNote.textContent += (reuseNote.textContent ? ' ' : '') + sentence;
    reuseNote.hidden = false;
    webui.announce(sentence);
  }

  function isVoiceListed(voiceId) {
    return Array.prototype.some.call(voiceSelect.options, function (option) {
      return option.value === voiceId;
    });
  }

  // Shows wantedVoice when it is listed. A list on disk without it settles the choice:
  // the shown voice stays, and the note names a voice that came from a clip.
  function chooseWantedVoice(isReady) {
    if (!wantedVoice) {
      return;
    }
    var isListed = isVoiceListed(wantedVoice);
    if (isListed) {
      voiceSelect.value = wantedVoice;
    }
    if (!isReady || voiceSelect.options.length === 0) {
      return;
    }
    var missingName = isListed ? '' : clipVoiceName;
    wantedVoice = null;
    clipVoiceName = '';
    if (missingName) {
      addReuseNote('The voice "' + missingName + '" is not available in this voice model. Check the voice before you press Speak.');
    }
    if (!isListed) {
      taskScreen.rememberForm();
    }
  }

  function voiceLabel(voice) {
    var parts = [voice.accent, voice.gender].filter(Boolean).join(', ');
    return voice.name + (parts ? ' · ' + parts : '');
  }

  // The voices of the voice model, its default voice first: once it is on
  // disk only the voices on disk (a missing optional voice file is skipped).
  function fillVoices(entry, isReady) {
    applyLimits(entry);
    if (entry && entry.id !== noteModelId) {
      hideReuseNote();
    }
    var voices = ((entry && entry.voices) || []).filter(function (voice) {
      return voice.on_disk || !isReady;
    });
    voices.sort(function (voiceA, voiceB) {
      return (voiceB.id === entry.default_voice) - (voiceA.id === entry.default_voice);
    });
    var key = (isReady ? 'ready:' : 'all:') + voices.map(function (voice) {
      return voice.id;
    }).join(',');
    if (key !== shownVoicesKey) {
      shownVoicesKey = key;
      listVoices(voices);
    }
    chooseWantedVoice(isReady);
  }

  // Keeps the shown voice when it is listed, else shows the first, the default voice.
  function listVoices(voices) {
    var shownVoice = voiceSelect.value;
    voiceSelect.textContent = '';
    voices.forEach(function (voice) {
      var option = document.createElement('option');
      option.value = voice.id;
      option.textContent = voiceLabel(voice);
      voiceSelect.appendChild(option);
    });
    if (isVoiceListed(shownVoice)) {
      voiceSelect.value = shownVoice;
    } else if (voices.length > 0) {
      voiceSelect.value = voices[0].id;
      taskScreen.rememberForm();
    }
  }

  // The slider range, its default and the text limit come from the server.
  function applyLimits(entry) {
    if (!entry || !entry.limits) {
      return;
    }
    limits = entry.limits;
    speedSlider.min = String(limits.speed_min);
    speedSlider.max = String(limits.speed_max);
    if (entry.defaults && typeof entry.defaults.speed === 'number') {
      speedDefault.setDefault(entry.defaults.speed);
    }
    showSpeed();
  }

  function readForm() {
    return {
      text: textBox.value,
      voice: wantedVoice || voiceSelect.value,
      speed: Number(speedSlider.value)
    };
  }

  function writeForm(values) {
    if (typeof values.text === 'string') {
      textBox.value = values.text;
    }
    if (typeof values.voice === 'string' && values.voice) {
      wantedVoice = values.voice;
    }
    if (typeof values.speed === 'number' && values.speed > 0) {
      speedDefault.setChosen(values.speed);
    }
    showSpeed();
  }

  function validate(values) {
    var clipCount = clipTexts(values.text).length;
    webui.setTextIfChanged(clipCountNote,
      clipCount > 1 && clipCount <= MAX_CLIPS ? 'This text is read in ' + clipCount + ' clips.' : '');
    if (values.text.trim() === '') {
      return 'Type the text to speak first.';
    }
    if (clipCount > MAX_CLIPS) {
      return 'This text needs ' + clipCount + ' clips; Speak makes at most ' + MAX_CLIPS +
        ' at once. Shorten the text.';
    }
    // The voice list of a voice model on disk is shown and holds none.
    if (!voiceSelect.value && shownVoicesKey === 'ready:') {
      return 'No voice of this voice model is on the server. Download the voice model again on the Models screen.';
    }
    return '';
  }

  function fileName(output) {
    return webui.taskScreen.savedBase(output, 'speech-' + output.id) + '.wav';
  }

  function voiceName(output) {
    return (output.info && output.info.voice_name) || (output.settings && output.settings.voice) || '';
  }

  // Text and speed for the form. The voice goes through wantedVoice, set before select()
  // because that may list the clip's voices at once or when their details arrive.
  function settingsFromOutput(output) {
    var settings = output.settings || {};
    var checkpointId = (output.checkpoint || {}).id;
    var checkpoints = webui.checkpoints;
    hideReuseNote();
    wantedVoice = settings.voice || null;
    clipVoiceName = wantedVoice ? voiceName(output) : '';
    if (checkpoints.onDisk('speech').some(function (entry) {
      return entry.id === checkpointId;
    })) {
      noteModelId = checkpointId;
      checkpoints.select('speech', checkpointId);
    } else {
      var availability = checkpoints.availability('speech');
      noteModelId = (availability.entry || {}).id;
      addReuseNote('The voice model of this clip is not on the server; the voice model was left as it is.');
      if (availability.entry && checkpoints.hasDetails(availability.entry)) {
        fillVoices(availability.entry, availability.state === 'ready');
      }
    }
    return { text: settings.text, speed: settings.speed };
  }

  function requestBody(values) {
    hideReuseNote();
    submittedText = values.text;
    return { text: values.text, voice: values.voice, speed: values.speed };
  }

  // The clips of a text of several pieces carry series, by which the server can join them.
  function batchBodies(body) {
    var texts = clipTexts(body.text);
    var id = webui.newId('series-');
    return texts.map(function (text, pos) {
      return Object.assign({}, body, { text: text },
        texts.length > 1 ? { series: { id: id, part: pos + 1, part_count: texts.length } } : null);
    });
  }

  // True when the G2P cut, skipped or could not read part of the text.
  function hasSkippedText(info) {
    return !!(info && (info.truncated || info.skipped_symbols || info.unknown_word_count > 0));
  }

  // "4 clips in one file" for a clip that "Make one file" made, else ''.
  function joinedText(output) {
    var joined = (output.settings || {}).joined;
    return joined ? joined.part_count + ' clips in one file' : '';
  }

  // "Clip 2 of 4 · Emma · 1.3× · Kokoro 82M"; the first part only in a series or for a joined clip.
  function showDetail(output) {
    var settings = output.settings || {};
    var series = settings.series;
    webui.setTextIfChanged(byId('speak-result-detail'), [
      seriesIds.length > 0 && series ? 'Clip ' + series.part + ' of ' + series.part_count : '',
      joinedText(output), voiceName(output), speedText(settings.speed), (output.checkpoint || {}).name
    ].filter(Boolean).join(' · '));
  }

  // The clip that plays goes on to its end; no further one starts.
  function endSeries() {
    var output = taskScreen.currentOutput();
    seriesIds = [];
    if (output) {
      showDetail(output);
    }
  }

  function playNextOfSeries() {
    var shown = taskScreen.currentOutput();
    var nextId = shown && seriesIds[seriesIds.indexOf(shown.id) + 1];
    if (!nextId) {
      return;
    }
    if (taskScreen.isBusy()) {
      endSeries(); // a job of another tab, which the screen follows
      return;
    }
    taskScreen.showResult(findClip(nextId), true);
  }

  function findClip(outputId) {
    return taskScreen.outputs().filter(function (output) {
      return output.id === outputId;
    })[0];
  }

  // ------------------------------------------------------------ one file of several clips

  // Which text of several clips this clip is a part of; '' for any other clip and without one.
  function seriesIdOf(output) {
    var series = output && output.settings && output.settings.series;
    return (series && series.id) || '';
  }

  // The button and its error line belong to the text of the shown clip.
  function renderJoin(output) {
    var seriesId = seriesIdOf(output);
    var isJoining = joiningIds[seriesId] === true;
    joinButton.hidden = !seriesId;
    webui.setTextIfChanged(joinButton, isJoining ? 'Making one file…' : 'Make one file');
    webui.setDisabledReason(joinButton, 'joining', isJoining || null);
    if (seriesId !== joinErrorId) {
      showJoinError('', '');
    }
  }

  function showJoinError(seriesId, text, code) {
    joinErrorId = seriesId;
    webui.setAlertText(joinError, text, code);
  }

  // Whether a new clip is asked for or made; the result panel is then hidden or about to be.
  function isMakingClips() {
    return taskScreen.isBusy() || taskScreen.isSending();
  }

  // Shows and plays the joined clip, unless the user went on to another text or a new clip.
  function showJoined(output, seriesId) {
    var shown = taskScreen.currentOutput();
    webui.announce('The file is ready.');
    // The new file can push the shown clip off the server; the list then shows the new one.
    if (isMakingClips() || !shown || (seriesIdOf(shown) !== seriesId && shown.id !== output.id)) {
      return;
    }
    var hasFreeFocus = document.activeElement === document.body || document.activeElement === joinButton;
    var listed = findClip(output.id);
    if (listed) {
      taskScreen.showResult(listed, isScreenShown);
    } else if (isScreenShown) {
      window.location.hash = webui.outputHash('speech', output.id); // made earlier, below the listed rows
    }
    if (hasFreeFocus && isScreenShown) {
      player.focus({ preventScroll: true });
    }
  }

  function makeOneFile() {
    var seriesId = seriesIdOf(taskScreen.currentOutput());
    if (!seriesId || joiningIds[seriesId]) {
      return;
    }
    joiningIds[seriesId] = true;
    showJoinError('', '');
    renderJoin(taskScreen.currentOutput());
    webui.api.post('/api/speech/join', { series_id: seriesId }, { timeoutMs: JOIN_TIMEOUT_MS }).then(function (reply) {
      return taskScreen.refreshRecent().then(function () {
        showJoined(reply.output, seriesId);
      });
    }, function (error) {
      var isShown = seriesIdOf(taskScreen.currentOutput()) === seriesId;
      if (isShown) {
        showJoinError(seriesId, error.message, error.code);
      }
      if (!isShown || !isScreenShown || isMakingClips()) { // the error line is not in view
        webui.announce('The file was not made. ' + error.message);
      }
    }).finally(function () {
      delete joiningIds[seriesId];
      var shown = taskScreen.currentOutput();
      renderJoin(shown);
      // The button lost the focus while it was disabled.
      if (document.activeElement === document.body && seriesIdOf(shown) === seriesId && isScreenShown) {
        joinButton.focus({ preventScroll: true });
      }
    });
  }

  // ------------------------------------------------------------ the times

  function renderSubtitleControls(output) {
    var hasSubtitles = Boolean(output.vtt_url);
    timesButton.hidden = !hasSubtitles;
    byId('speak-subtitles').hidden = !hasSubtitles;
    webui.setTextIfChanged(byId('speak-times-label'), isTimesWanted ? 'Show text' : 'Show times');
    if (hasSubtitles) {
      webui.subtitleCues.setSaveLinks('speak', output, webui.taskScreen.baseName(fileName(output)));
    }
  }

  function showText() {
    if (shownTimes || resultText.textContent !== shownClipText) {
      shownTimes = null;
      resultText.textContent = shownClipText;
      resultText.scrollTop = 0;
    }
  }

  // Reads the lines once per clip; a reply for a clip no longer shown is dropped.
  function showTimes(output) {
    if (shownTimes && shownTimes.url === output.vtt_url) {
      return;
    }
    var request = { url: output.vtt_url, cues: null };
    shownTimes = request;
    resultText.textContent = 'Reading the times…';
    window.fetch(request.url, { cache: 'no-store' }).then(function (reply) {
      if (!reply.ok) {
        throw new Error('HTTP ' + reply.status);
      }
      return reply.text();
    }).then(function (vtt) {
      var cues = webui.subtitleCues.parseCues(vtt, 0);
      if (shownTimes === request) {
        request.cues = cues;
        resultText.replaceChildren.apply(resultText, cues.map(function (cue) {
          return webui.subtitleCues.cueLine(cue, playCue);
        }));
        resultText.scrollTop = 0;
        markSpokenLine();
      }
    }).catch(function (error) {
      window.console.error('Speak: the subtitle file could not be read', error);
      if (shownTimes === request) {
        isTimesWanted = false;
        renderSubtitleControls(output);
        showText();
        webui.setAlertText(timesError, 'The times could not be read. Press Show times to try again.');
      }
    });
  }

  function playCue(cue) {
    webui.setAlertText(timesError, '');
    player.currentTime = cue.startSeconds;
    player.play().catch(function (error) {
      if (error.name !== 'AbortError') { // Pause or another clip came first
        webui.setAlertText(timesError, 'The sound could not be played. Press the line again.');
      }
    });
  }

  // Marks the last line that has begun, also in the pause after it, and keeps it in view.
  function markSpokenLine() {
    if (!shownTimes || !shownTimes.cues) {
      return;
    }
    var spokenPos = shownTimes.cues.filter(function (cue) {
      return cue.startSeconds <= player.currentTime + CUE_START_TOLERANCE;
    }).length - 1;
    var line = resultText.children[spokenPos];
    var markedLine = resultText.querySelector('[aria-current]');
    if (line === (markedLine || undefined)) {
      return;
    }
    if (markedLine) {
      markedLine.removeAttribute('aria-current');
    }
    if (line) {
      line.setAttribute('aria-current', 'true');
      scrollToLine(line);
    }
  }

  // Scrolls the text box only, and not away from a line that the keyboard is on.
  function scrollToLine(line) {
    var boxArea = resultText.getBoundingClientRect();
    var lineArea = line.getBoundingClientRect();
    if ((lineArea.top < boxArea.top || lineArea.bottom > boxArea.bottom) &&
        !resultText.querySelector('.transcript-cue:focus-visible')) {
      resultText.scrollTop += lineArea.top - boxArea.top;
    }
  }

  // The player itself is filled by createTaskScreen (config.playerId). The focus goes to the
  // text when the control or line that had it went away.
  function renderResult(output) {
    var settings = output.settings || {};
    var focused = document.activeElement;
    var hadFocus = byId('speak-result-clip').contains(focused);
    shownClipText = settings.text || '';
    webui.setAlertText(timesError, '');
    webui.setAlertText(addMusicError, '');
    renderSubtitleControls(output);
    if (isTimesWanted && output.vtt_url) {
      showTimes(output);
    } else {
      showText();
    }
    if (seriesIds.indexOf(output.id) < 0) {
      seriesIds = [];
    }
    showDetail(output);
    renderJoin(output);
    resultNote.hidden = !hasSkippedText(output.info);
    if (hadFocus && (!focused.isConnected || focused.closest('[hidden]'))) {
      resultText.focus({ preventScroll: true });
    }
  }

  function renderItem(output) {
    var speed = (output.settings || {}).speed;
    var text = webui.taskScreen.excerpt(output.settings && output.settings.text);
    return webui.taskScreen.audioClipRow(output, {
      excerpt: webui.taskScreen.shownName(output, text),
      detail: webui.taskScreen.namedDetail(output, text,
        [joinedText(output), voiceName(output), speed === 1 ? '' : speedText(speed)].filter(Boolean).join(' · ')),
      duration: webui.taskScreen.clipDuration(output.info && output.info.duration_seconds)
    });
  }

  // ------------------------------------------------------------ text from another screen or a file

  // Whether replacing the text of the box loses text that no clip and no running request has.
  // A long text is spoken when each of its pieces is.
  function isTextUnspoken() {
    var text = textBox.value.trim();
    var spokenTexts = taskScreen.outputs().map(function (output) {
      return (output.settings && output.settings.text) || '';
    }).concat(shownClipText, taskScreen.isBusy() || taskScreen.isSending() ? submittedText : '');
    function isSpoken(wantedText) {
      return spokenTexts.some(function (spokenText) {
        return spokenText.trim() === wantedText.trim();
      });
    }
    return text !== '' && !isSpoken(text) && !clipTexts(text).every(isSpoken);
  }

  // Opens Speak with text in the box, the voice and the speed as they were; starts nothing.
  function takeText(text) {
    var isAsked = isTextUnspoken() && textBox.value.trim() !== text.trim();
    (isAsked ? webui.confirm({
      title: 'Replace the text in Speak?',
      text: 'The text there has not been spoken yet.',
      acceptLabel: 'Replace',
      cancelLabel: 'Cancel'
    }) : Promise.resolve(true)).then(function (isAccepted) {
      if (!isAccepted) {
        return;
      }
      if (isScreenShown) {
        fillText(text); // the address may name a clip, which stays
      } else {
        webui.openScreen('speak', function () {
          fillText(text);
        });
      }
    });
  }

  function fillText(text) {
    hideReuseNote();
    taskScreen.applySettings({ text: text });
    textBox.setSelectionRange(0, 0);
    textBox.scrollTop = 0;
  }

  // Puts the text of a Word or text file in the box, also while a clip is made.
  function takeFiles(files) {
    var serial = ++fileSerial;
    webui.setAlertText(fileError, '');
    if (files.length === 0) {
      return;
    }
    if (files.length > 1) {
      webui.setAlertText(fileError, 'Choose one file at a time.');
      return;
    }
    var name = files[0].name;
    var refusal = webui.textList.documentRefusal(name) || (webui.textList.isWordFile(name) || /\.(txt|md)$/i.test(name) ? ''
      : 'This file cannot be used here. Choose a Word or TXT file.');
    if (refusal) {
      webui.setAlertText(fileError, refusal);
      return;
    }
    webui.textList.readDocument(files[0], FILE_MAX_MEGABYTES).then(function (text) {
      if (serial === fileSerial) {
        takeText(text.replace(/\r\n?/g, '\n')); // as a text box gives it back
      }
    }).catch(function (error) {
      if (serial === fileSerial) {
        webui.setAlertText(fileError, error.message);
      }
    });
  }

  byId('speak-file-choose').addEventListener('click', function () {
    fileInput.click();
  });
  fileInput.addEventListener('change', function () {
    takeFiles(Array.from(fileInput.files));
    // The same file can be chosen again after a correction.
    fileInput.value = '';
  });
  webui.fileChoice.wireFileDrop(screen, byId('speak-input'), function () { return true; }, function (event) {
    takeFiles(Array.from(event.dataTransfer.files));
  });
  byId('speak-form').addEventListener('submit', function () {
    webui.setAlertText(fileError, '');
  });

  webui.speakScreen = { takeText: takeText };
  webui.fileTargets.speak = {
    busyText: function () { return ''; },
    choose: function (file) { takeFiles([file]); }
  };

  voiceSelect.textContent = '';
  showSpeed();
  voiceSelect.addEventListener('change', function () {
    wantedVoice = null;
    hideReuseNote();
  });
  // At once: fillVoices sees the new model only when its details are here.
  byId('speak-checkpoint-choice').addEventListener('change', hideReuseNote);

  taskScreen = webui.createTaskScreen({
    screen: 'speak',
    task: 'speech',
    kind: 'speech',
    endpoint: '/api/speech',
    submitLabel: 'Speak',
    failureTitle: 'The clip was not made.',
    doneAnnouncement: 'The clip is ready.',
    deleteTitle: 'Delete this clip?',
    deleteText: function (output) {
      return '"' + webui.taskScreen.excerpt(output.settings && output.settings.text) + '" is deleted from the server.';
    },
    deletedAnnouncement: 'Clip deleted.',
    deleteFailureTitle: 'The clip was not deleted.',
    stoppingText: 'Stopping…',
    keptNoun: 'clips',
    fileName: fileName,
    progressText: function (job) {
      if (job.state === 'running' && job.step_count > 0) {
        return 'Speaking part ' + job.step + ' of ' + job.step_count;
      }
      return '';
    },
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    batchBodies: batchBodies,
    batchPartName: 'Clip',
    showsFirstOfBatch: true,
    onBatchEnd: function (outputIds) {
      seriesIds = outputIds.length > 1 ? outputIds : [];
    },
    onStarted: endSeries,
    settingsFromOutput: settingsFromOutput,
    hideReuseNote: hideReuseNote,
    hasMp3: true,
    playerId: 'speak-player',
    resultActionIds: { reuse: 'speak-reuse', remove: 'speak-delete' },
    nameLineId: 'speak-result-name',
    renderResult: renderResult,
    renderItem: renderItem
  });

  screen.addEventListener('webui:checkpoint', function (event) {
    fillVoices(event.detail.entry, event.detail.state === 'ready');
    taskScreen.validate();
  });
  joinButton.addEventListener('click', makeOneFile);
  byId('speak-add-music').addEventListener('click', function () {
    var output = taskScreen.currentOutput();
    webui.soundMixScreen.openClip('voice', output, fileName(output), player, addMusicError);
  });
  player.addEventListener('ended', playNextOfSeries);
  player.addEventListener('timeupdate', markSpokenLine);
  player.addEventListener('seeked', markSpokenLine);
  timesButton.addEventListener('click', function () {
    isTimesWanted = !isTimesWanted;
    renderResult(taskScreen.currentOutput());
  });
  // One of the clips was deleted, here or in another tab.
  document.addEventListener('webui:outputs', function (event) {
    if (event.detail.kind === 'speech' && !seriesIds.every(findClip)) {
      endSeries();
    }
  });
  document.addEventListener('webui:route', function () {
    var wasShown = isScreenShown;
    isScreenShown = !screen.hidden;
    if (wasShown && !isScreenShown) {
      endSeries();
      fileSerial++;
    }
  });
})();
