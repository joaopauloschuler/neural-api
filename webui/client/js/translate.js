/*
 * translate.js -- the Translate screen on webui.createTaskScreen (taskscreen.js): POST /api/translate
 * translates the typed text, that of a Word or text file, or a text of Transcribe or a subtitle file with its times, with the model of the chosen
 * languages; the original and the translation show side by side. Results: GET /api/outputs/translation.
 * See docs/CLIENT.md "Translate".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var ANNOUNCE_EVERY_MS = 60 * 1000;
  var PREVIEW_CHARS = 200; // of a row; CSS cuts it to two lines
  var FILE_MAX_MEGABYTES = 2; // of a text or subtitle file
  var MAX_CUE_CHARS = 500; // of the server; no route reports it
  var languageNames = new Intl.DisplayNames(['en'], { type: 'language' });
  var store = webui.checkpoints;
  var outputSource = webui.taskScreen.outputSource;
  var TASK = 'translate';
  var screen = byId('screen-translate');
  var textBox = byId('translate-text');
  var typeButton = byId('translate-type-text');
  var fileInput = byId('translate-file');
  var fileError = byId('translate-file-error');
  var fileWait = byId('translate-file-wait');
  var taskScreen = null;
  var limits = null;                     // "limits" of the model in GET /api/checkpoints/<id>
  var modelLanguage = '';                // the language that model translates from
  var languageByModel = {};              // that language by model id, for the models whose details were read
  // The text of Transcribe to translate in place of the typed one, or null: {id, url, name, preview, language
  // ('' when unknown), charCount (0 when unknown)}.
  var transcript = null;
  // The subtitle file to translate in place of the typed text, or null: {name, cues, leftOutCount}. Never with a
  // transcript, and not in the saved form: after a reload the typed text is back.
  var subtitles = null;
  var fileSerial = 0;                    // a file read before the last choice is dropped
  var mustFitModel = false;              // a transcript was taken and its model is not chosen yet
  var announced = { jobId: null, ms: 0 }; // the progress last read out

  // "German" for "de".
  function languageName(code) {
    return code ? languageNames.of(code) : '';
  }

  function sourceText(output) {
    return output.settings.text;
  }

  function translationOf(output) {
    return output.info.translation;
  }

  function directionText(output) {
    return languageName(output.settings.source_language) + ' to ' + languageName(output.settings.target_language);
  }

  function countText(count, singular) {
    return count.toLocaleString('en-US') + ' ' + singular + (count === 1 ? '' : 's');
  }

  function cutText(count) {
    return !count ? '' : count === 1 ? '1 sentence was cut because its translation became too long.'
      : count + ' sentences were cut because their translation became too long.';
  }

  // ------------------------------------------------------------ the text of Transcribe

  // The language of a transcript's text: English when Whisper translated the speech; '' when unknown.
  function textLanguage(output) {
    return output.settings.task === 'translate' ? 'en' : (output.info || {}).language || '';
  }

  // The translation models once the language of each is known, else null; reads the details it lacks.
  function modelsWithLanguage() {
    var unread = store.byTask(TASK).filter(function (entry) {
      if (store.hasDetails(entry)) {
        languageByModel[entry.id] = (entry.defaults || {}).source_language || '';
      }
      return languageByModel[entry.id] === undefined;
    });
    unread.forEach(function (entry) {
      store.fetchDetails(entry.id).catch(function () {}); // the store tries again
    });
    return unread.length === 0 ? store.byTask(TASK) : null;
  }

  // Why no model can translate the text of a transcript, or ''.
  function languageReason(output) {
    var language = textLanguage(output);
    var models = language ? modelsWithLanguage() : null;
    var known = models && models.map(function (entry) {
      return languageByModel[entry.id];
    }).filter(function (code, codePos, codes) {
      return code && codes.indexOf(code) === codePos;
    });
    if (!known || known.length === 0 || known.includes(language)) {
      return '';
    }
    var names = known.map(languageName);
    return 'Translate knows ' + [names.slice(0, -1).join(', '), names[names.length - 1]].filter(Boolean).join(' and ') + '.';
  }

  // Chooses a model that translates from the transcript's language: the current one, else one on disk. While
  // none is on disk and the screen shows, store.pin makes the checkpoint panel offer one.
  function fitModel() {
    var models = transcript && transcript.language && !screen.hidden ? modelsWithLanguage() : null;
    var fitting = (models || []).filter(function (entry) {
      return languageByModel[entry.id] === transcript.language;
    });
    var onDisk = fitting.filter(function (entry) {
      return entry.disk_state === 'on_disk';
    });
    var pin = store.pins[TASK];
    var offered = onDisk.length > 0 ? null : fitting.find(function (entry) {
      return entry.state === 'downloading';
    }) || fitting.find(function (entry) {
      return pin && entry.id === pin.id;
    }) || store.preferred(TASK, fitting);
    if (onDisk.length > 0 && (mustFitModel || pin)) {
      var current = store.preferred(TASK, store.onDisk(TASK));
      mustFitModel = false;
      if (!onDisk.includes(current)) {
        store.select(TASK, store.preferred(TASK, onDisk).id);
      }
    }
    if ((pin ? pin.id : null) !== (offered ? offered.id : null)) {
      store.pin(TASK, offered && offered.id);
    }
  }

  function linesText(count) {
    return countText(count, 'line') + ' of subtitles';
  }

  function subtitlesPreview() {
    return webui.taskScreen.excerpt(subtitles.cues.slice(0, PREVIEW_CHARS).map(function (cue) {
      return cue.text;
    }).join(' '));
  }

  function renderSource() {
    var source = transcript || subtitles;
    byId('translate-source').hidden = !source;
    byId('translate-text-field').hidden = Boolean(source);
    byId('translate-source-link').hidden = !transcript;
    byId('translate-file-hint').hidden = Boolean(source); // the source says it itself
    byId('translate-source-lines').hidden = !subtitles;
    byId('translate-source-language').hidden = !subtitles;
    if (source) {
      webui.setTextIfChanged(byId('translate-source-heading'), transcript ? 'Text from Transcribe' : 'Subtitle file');
      webui.setTextIfChanged(byId('translate-source-name'), source.name || 'Your file');
      webui.setTextIfChanged(byId('translate-source-preview'), transcript ? transcript.preview : subtitlesPreview());
      byId('translate-source-preview').lang = transcript ? transcript.language : '';
    }
    if (transcript) {
      byId('translate-source-link').href = webui.outputHash('transcript', transcript.id);
    }
    if (subtitles) {
      var left = subtitles.leftOutCount;
      webui.setTextIfChanged(byId('translate-source-lines'), linesText(subtitles.cues.length) + (!left ? '' : '. ' +
        countText(left, 'line') + ' without text or time ' + (left === 1 ? 'was' : 'were') + ' left out.'));
    }
  }

  function setTranscript(output, charCount) {
    transcript = output && { id: output.id, url: output.url, language: textLanguage(output), charCount: charCount,
      name: webui.taskScreen.shownName(output, outputSource(output).name || 'Sound file'),
      preview: webui.taskScreen.excerpt(output.info.preview) };
    renderSource();
    taskScreen.rememberForm();
    taskScreen.validate();
  }

  // Another text takes the place of the file, also of one still being read.
  function dropFile() {
    fileSerial++;
    subtitles = null;
    webui.setAlertText(fileError, '');
  }

  // Why the screen takes no other text now, for another screen; '' when it does.
  function busyText() {
    return taskScreen.isBusy() || taskScreen.isSending() ? 'Wait until Translate has finished, or press Stop on its screen.' : '';
  }

  // Opens the screen with this text of Transcribe (text: the whole text, null while unread) and starts nothing.
  // Returns why it cannot, or ''.
  function takeTranscript(output, text) {
    var refusal = busyText();
    if (refusal) {
      return refusal;
    }
    dropFile();
    setTranscript(output, Array.from(text || '').length);
    mustFitModel = true;
    webui.openScreen(TASK, function () {});
    return '';
  }

  // Transcribe drew its list again: the chosen text may be corrected or have another name.
  document.addEventListener('webui:outputs', function (event) {
    var list = transcript && event.detail.kind === 'transcript' && webui.taskScreen.resultLists.find(function (other) {
      return other.kind === 'transcript';
    });
    var output = list && list.outputs().find(function (other) {
      return other.id === transcript.id;
    });
    if (output) {
      setTranscript(output, output.url === transcript.url ? transcript.charCount : 0);
    }
  });

  // Back to the text box: no transcript, no file.
  function showTextBox() {
    dropFile();
    setTranscript(null);
    mustFitModel = false;
    fitModel();
  }

  typeButton.addEventListener('click', function () {
    showTextBox();
    textBox.focus();
  });

  // ------------------------------------------------------------ a file

  function isAccepting() {
    return !screen.hidden && !taskScreen.isBusy() && !taskScreen.isSending();
  }

  // The sentence goes with the job.
  function refuseFile() {
    webui.setAlertText(fileWait, 'Wait until the translation has finished, or press Stop. Then choose the file.');
  }

  function takeSubtitles(name, text) {
    var parsed = webui.subtitleCues.parseFile(text);
    if (parsed.cues.length === 0) {
      throw new Error('This file has no subtitles that can be read. Choose an SRT or VTT file.');
    }
    var wasTyping = document.activeElement === textBox; // which is hidden below
    showTextBox(); // also lets the model of a transcript go
    subtitles = { name: name, cues: parsed.cues, leftOutCount: parsed.leftOutCount };
    renderSource();
    if (wasTyping) {
      typeButton.focus();
    }
    taskScreen.validate();
    webui.announce([name || 'Your file', byId('translate-source-lines').textContent].join(': '));
  }

  // The text of a file in the text box, after a question when that has other text.
  async function takeText(text, serial) {
    var typed = textBox.value;
    var fileText = text.replace(/\r\n?/g, '\n'); // as a text box gives it back
    var isAccepted = typed.trim() === '' || typed === fileText || await webui.confirm({
      title: 'Replace the text you typed?',
      text: 'The text of the file takes its place in the text box.',
      acceptLabel: 'Replace'
    });
    if (isAccepted && serial === fileSerial) {
      textBox.value = fileText;
      showTextBox();
      textBox.scrollTop = 0;
      textBox.focus();
    }
  }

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
    if (!isAccepting()) {
      refuseFile();
      return;
    }
    var name = files[0].name;
    var isSubtitles = /\.(srt|vtt)$/i.test(name);
    var refusal = webui.textList.documentRefusal(name) || (isSubtitles || webui.textList.isWordFile(name) || /\.(txt|md)$/i.test(name) ? ''
      : 'This file cannot be used here. Choose a Word, TXT, SRT or VTT file.');
    if (refusal) {
      webui.setAlertText(fileError, refusal);
      return;
    }
    webui.textList.readDocument(files[0], FILE_MAX_MEGABYTES).then(function (text) {
      if (serial !== fileSerial) {
        return null;
      }
      if (!isAccepting()) {
        return refuseFile();
      }
      return isSubtitles ? takeSubtitles(webui.fileChoice.displayName(name), text) : takeText(text, serial);
    }).catch(function (error) {
      if (serial === fileSerial) {
        webui.setAlertText(fileError, error.message);
      }
    });
  }

  byId('translate-file-choose').addEventListener('click', function () {
    fileInput.click();
  });
  fileInput.addEventListener('change', function () {
    takeFiles(Array.from(fileInput.files));
    // The same file can be chosen again after a correction.
    fileInput.value = '';
  });
  webui.fileChoice.wireFileDrop(screen, byId('translate-input'), isAccepting, function (event) {
    takeFiles(Array.from(event.dataTransfer.files));
  }, refuseFile);
  byId('translate-form').addEventListener('submit', function () {
    webui.setAlertText(fileError, '');
    webui.setAlertText(fileWait, '');
  });

  // The limits of the server, whose own refusal would count the lines it got, not those of the file.
  function subtitlesReason() {
    var charCount = webui.textList.charCount;
    var longCue = subtitles.cues.find(function (cue) {
      return charCount(cue.text) > MAX_CUE_CHARS;
    });
    // The line break after each line counts, also after the last.
    var totalChars = subtitles.cues.reduce(function (sum, cue) {
      return sum + charCount(cue.text) + 1;
    }, 0);
    if (limits && totalChars > limits.max_transcript_chars) {
      return 'The subtitles have ' + totalChars.toLocaleString('en-US') + ' characters; the limit is ' +
        limits.max_transcript_chars.toLocaleString('en-US') + '. Split the file into smaller parts.';
    }
    return longCue ? webui.tooLongReason('The subtitle at ' + webui.formatClock(longCue.start_ms), charCount(longCue.text),
      MAX_CUE_CHARS, 'Split it into shorter ones.') : '';
  }

  function transcriptReason() {
    if (transcript.language && modelLanguage && transcript.language !== modelLanguage) {
      var name = languageName(transcript.language);
      return 'This text is in ' + name + '. Choose a model that translates from ' + name + '.';
    }
    return limits && transcript.charCount > limits.max_transcript_chars
      ? webui.tooLongReason('The text', transcript.charCount, limits.max_transcript_chars,
        'Transcribe a shorter part of the sound.') : '';
  }

  function validate(values) {
    if (transcript) {
      return transcriptReason();
    }
    if (subtitles) {
      return subtitlesReason();
    }
    var charCount = Array.from(values.text).length; // code points, as the server counts them
    if (values.text.trim() === '') {
      return 'Type the text to translate first.';
    }
    return limits && charCount > limits.max_text_chars
      ? webui.tooLongReason('The text', charCount, limits.max_text_chars) : '';
  }

  // "Sentence 3 of 12"; read out at the first sentence seen, then at most once a minute.
  function progressText(job) {
    var text = webui.taskScreen.jobDetailText(job);
    var now = Date.now();
    if (/^Sentence /.test(text) && !job.cancel_requested &&
        (announced.jobId !== job.id || now - announced.ms >= ANNOUNCE_EVERY_MS)) {
      webui.announce(announced.jobId === job.id ? text : 'Translating the text: ' + text + '.');
      announced = { jobId: job.id, ms: now };
    }
    return text;
  }

  // One side of the result: its language as heading, and the text.
  function renderText(id, language, text) {
    var box = byId(id);
    webui.setTextIfChanged(byId(id + '-language'), languageName(language));
    box.lang = language;
    if (box.textContent !== text) {
      box.textContent = text;
      box.scrollTop = 0;
    }
  }

  // What a result is called without a user's name: its transcript's name, else the start of the text.
  function automaticName(output) {
    return outputSource(output).name || webui.taskScreen.excerpt(sourceText(output));
  }

  // "interview.m4a" -> "interview (German).txt"; typed text "translation-<id>.txt".
  function fileName(output) {
    // A name the user gave the transcript has no extension, but can hold a slash or a point ("Ana v1.25").
    var name = (outputSource(output).name || '').replace(/\.(?!\d+$)\w{2,5}$/, '');
    return webui.taskScreen.savedBase(output, webui.taskScreen.savedBase({ name_by_user: name }, 'translation-' + output.id)) +
      (output.settings.source ? ' (' + languageName(output.settings.target_language) + ')' : '') + '.txt';
  }

  function renderSubtitleControls(output) {
    var hasSubtitles = Boolean(output.vtt_url);
    byId('translate-subtitles').hidden = !hasSubtitles;
    byId('translate-add-to-video').hidden = !hasSubtitles;
    byId('translate-result-part-note').hidden = !hasSubtitles || typeof output.settings.part_start_seconds !== 'number';
    if (hasSubtitles) {
      webui.subtitleCues.setSaveLinks('translate', output, webui.taskScreen.baseName(fileName(output)));
    }
  }

  function renderResult(output) {
    var info = output.info;
    var note = byId('translate-result-note');
    renderText('translate-result-original', output.settings.source_language, sourceText(output));
    renderText('translate-result-translation', output.settings.target_language, translationOf(output));
    webui.setTextIfChanged(byId('translate-result-detail'), [
      outputSource(output).name, countText(info.sentence_count, 'sentence'),
      output.vtt_url && linesText(info.cue_count), (output.checkpoint || {}).name,
      webui.taskScreen.tookText(info.elapsed_seconds)
    ].filter(Boolean).join(' · '));
    webui.setTextIfChanged(note, cutText(info.cut_sentence_count));
    // It is about the model's text, not the corrected one.
    note.hidden = !note.textContent || Boolean((output.correction || {}).original);
    renderSubtitleControls(output);
  }

  function renderItem(output) {
    var row = webui.cloneTemplate('tpl-transcript-row');
    var name = automaticName(output);
    row.removeAttribute('data-transcript-id');
    webui.fillFields(row, {
      name: webui.taskScreen.shownName(output, name),
      preview: webui.taskScreen.excerpt(translationOf(output), PREVIEW_CHARS),
      duration: webui.taskScreen.namedDetail(output, name, directionText(output))
    });
    if (!output.name_by_user && !outputSource(output).name) {
      webui.field(row, 'name').lang = output.settings.source_language;
    }
    webui.field(row, 'preview').lang = output.settings.target_language;
    return row;
  }

  taskScreen = webui.createTaskScreen({
    screen: 'translate',
    task: TASK,
    kind: 'translation',
    endpoint: '/api/translate',
    submitLabel: 'Translate',
    failureTitle: 'The text was not translated.',
    doneAnnouncement: 'The translation is ready.',
    deleteTitle: 'Delete this translation?',
    deleteText: function (output) {
      return 'The translation of "' + webui.taskScreen.excerpt(automaticName(output)) + '" is deleted from the server.';
    },
    deletedAnnouncement: 'Translation deleted.',
    deleteFailureTitle: 'The translation was not deleted.',
    stoppingText: 'Stopping… nothing of this translation is kept.',
    keptNoun: 'translations',
    fileName: fileName,
    progressText: progressText,
    readForm: function () {
      return { text: textBox.value, transcript: transcript };
    },
    writeForm: function (values) {
      if (typeof values.text === 'string') {
        textBox.value = values.text;
      }
      transcript = values.transcript && typeof values.transcript.id === 'string' ? values.transcript : null;
      subtitles = null;
      renderSource();
    },
    validate: validate,
    requestBody: function (values) {
      if (subtitles) {
        return { subtitles: Object.assign({ cues: subtitles.cues }, subtitles.name && { name: subtitles.name }) };
      }
      return values.transcript ? { transcript: values.transcript.id } : { text: values.text };
    },
    onRefused: function (body, error) {
      return error.code === 'unknown_output'
        ? 'The text is no longer on the server. Open another text in Transcribe, or type a text.' : '';
    },
    formFocus: function () {
      return transcript || subtitles ? typeButton : textBox;
    },
    resultBodyId: 'translate-result-body',
    recentListId: 'translate-list',
    nameLineId: 'translate-result-name',
    resultActionIds: { remove: 'translate-delete' },
    focusAfterDoneId: 'translate-result-translation',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: function (output) {
      return webui.taskScreen.shownName(output, automaticName(output));
    }
  });

  screen.addEventListener('webui:checkpoint', function (event) {
    var entry = event.detail.entry;
    if (entry) {
      limits = entry.limits || null;
      modelLanguage = (entry.defaults || {}).source_language || '';
      textBox.lang = modelLanguage; // for the browser's spelling check
      taskScreen.validate();
    }
  });
  byId('translate-copy').addEventListener('click', function (event) {
    webui.copyText(event.currentTarget, translationOf(taskScreen.currentOutput()));
  });
  var textEdit = webui.createTranscriptEdit({
    pathOf: function (output) {
      return '/api/translate/' + encodeURIComponent(output.id) + '/text';
    },
    staleCode: 'translation_changed',
    noun: 'translation',
    restoredText: 'The original translation is back.',
    refresh: function () {
      return taskScreen.refreshRecent();
    },
    onKeepLimit: function (reply) {
      taskScreen.takeEditReply(reply, 'The correction');
    },
    languagesOf: function (output) {
      var settings = output.settings;
      return { original: settings.source_language, originalName: languageName(settings.source_language),
        text: settings.target_language, textName: languageName(settings.target_language) };
    }
  });
  byId('translate-edit').addEventListener('click', function (event) {
    textEdit.open(event.currentTarget, taskScreen.currentOutput());
  });
  byId('translate-add-to-video').addEventListener('click', function () {
    webui.subtitleVideoScreen.openText(taskScreen.currentOutput());
  });

  webui.fileTargets.translate = {
    busyText: busyText,
    choose: function (file) { takeFiles([file]); }
  };
  webui.translateScreen = { takeTranscript: takeTranscript, languageReason: languageReason };
  document.addEventListener('webui:route', fitModel);
  store.subscribe(fitModel);
})();
