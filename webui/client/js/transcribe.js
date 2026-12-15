/*
 * transcribe.js -- the Transcribe screen: one sound file chosen (button or drop;
 * file-choice.js), decoded and resampled to 16 kHz and mixed to mono when it is
 * chosen (sound-file.js); Transcribe builds a 16-bit WAV of it, sends it with
 * POST /api/uploads/audio, then POST /api/transcribe;
 * texts from GET /api/outputs/transcript. The limits and the languages come from
 * "limits" of the chosen model in GET /api/checkpoints/<id>.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var soundFile = webui.soundFile;

  var screen = byId('screen-transcribe');
  var chooseButton = byId('transcribe-choose');
  var chooseOtherButton = byId('transcribe-choose-other');
  var languageSelect = byId('transcribe-language');
  var reuseNote = byId('transcribe-reuse-note');
  var textBox = byId('transcribe-result-text');
  var copyButton = byId('transcribe-copy');
  var limits = null;              // "limits" of the chosen model
  var wantedLanguage = '';        // remembered or reused, until the model's languages are here
  var languagesKey = null;        // the language list the select holds
  var shownText = null;           // {id, text} of the output in the result area, once read
  var taskScreen = null;

  // ------------------------------------------------------------ the sound

  var lengthText = soundFile.lengthText;

  function isOverLimit(seconds) {
    return limits !== null && seconds > limits.seconds_max;
  }

  // The item's sound fields: seconds, samples (mono 16 kHz floats; null for a sound
  // over the limit) and isFileTooLarge.
  var choice = webui.createFileChoice({
    prefix: 'transcribe',
    screen: screen,
    uploadPath: '/api/uploads/audio',
    words: {
      waitRead: 'Wait until the sound has been read.',
      reading: 'Reading the sound…',
      waitSent: 'Wait until the sound has been sent.',
      preparing: 'Preparing the sound…',
      sending: 'Sending the sound…'
    },
    read: soundFile.decode,
    take: function (item, decoded) {
      Object.assign(item, soundFile.soundFields(decoded, limits ? limits.seconds_max : null));
    },
    forget: function (item) {
      item.samples = null;
    },
    unreadableText: function () {
      return soundFile.unreadableText;
    },
    problemText: function (item) {
      if (item.isFileTooLarge) {
        return 'This file is larger than ' + webui.formatBytes(soundFile.FILE_BYTES_MAX) + '; this program takes recordings up to ' +
          (limits ? lengthText(limits.seconds_max) : '10:00') + '. Choose a shorter recording, or save only its sound.';
      }
      if (item.seconds < soundFile.SHORTEST_SECONDS) {
        return soundFile.tooShortText;
      }
      if (isOverLimit(item.seconds)) {
        return 'This recording is ' + lengthText(item.seconds) + ' long; this program takes at most ' +
          lengthText(limits.seconds_max) + '. Choose a shorter recording, or cut this one first.';
      }
      return '';
    },
    detailText: function (item) {
      return item.isFileTooLarge ? '' : lengthText(item.seconds);
    },
    chosenText: function (item) {
      return (item.name ? item.name + ': ' : '') + webui.formatDuration(item.seconds * 1000) + ' of sound.';
    },
    isConverted: function () {
      return true;
    },
    fileToSend: function (item) {
      if (!item.samples) {
        throw new Error('Choose the sound file again, then press Transcribe.');
      }
      return soundFile.wavBlob(item.samples);
    },
    onChange: function () {
      if (choice && choice.chosen()) {
        reuseNote.hidden = true;
      }
      taskScreen.validate();
    },
    // The Choose button went away with the choice: the focus goes on.
    focusAfterChoice: function () {
      return byId('transcribe-submit').disabled ? chooseOtherButton : byId('transcribe-submit');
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
    return { language: languagesKey === null ? wantedLanguage : languageSelect.value };
  }

  // values.model comes only from Reuse settings; the sound is not kept, so the note says so.
  function writeForm(values) {
    if (typeof values.language === 'string') {
      wantedLanguage = values.language;
      if (languagesKey !== null) {
        languageSelect.value = isLanguageListed(wantedLanguage) ? wantedLanguage : '';
      }
    }
    if (typeof values.model !== 'string') {
      return;
    }
    var isModelHere = webui.checkpoints.onDisk('transcribe').some(function (entry) {
      return entry.id === values.model;
    });
    if (isModelHere) {
      webui.checkpoints.select('transcribe', values.model);
    }
    var noteText = (isModelHere ? '' : 'The model of this text is not on this computer; the model was left as it is. ') +
      (choice.chosen() ? '' : 'The sound itself is not kept: choose the sound file again.');
    webui.setTextIfChanged(reuseNote, noteText);
    reuseNote.hidden = noteText === '';
    if (noteText) {
      webui.announce(noteText);
    }
  }

  function validate() {
    return choice.chosen() ? choice.reason() : 'Choose a sound file first.';
  }

  // The upload, then POST /api/transcribe; no language means Detect.
  function requestBody(values) {
    return choice.sourceBody().then(function (body) {
      if (values.language) {
        body.language = values.language;
      }
      reuseNote.hidden = true;
      return body;
    });
  }

  // ------------------------------------------------------------ results

  var outputSource = webui.taskScreen.outputSource;

  function sourceName(output) {
    return outputSource(output).name || 'Sound file';
  }

  // "interview.m4a" -> "interview.txt".
  function fileName(output) {
    var source = outputSource(output);
    var base = source.name ? webui.taskScreen.baseName(source.name) : '';
    return (base || 'transcript-' + output.id) + '.txt';
  }

  // "English, detected · 3:12 · Whisper Base · took 1 min 2 s".
  function resultDetailText(output) {
    var info = output.info || {};
    var parts = [];
    if (info.language_name) {
      parts.push(info.language_name + (info.is_language_detected ? ', detected' : ''));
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
    return parts.join(' · ');
  }

  // text: the file's text, null while it is read, '' when nothing was heard.
  function showText(text) {
    var isEmpty = !text;
    textBox.setAttribute('data-empty', String(isEmpty));
    textBox.textContent = text === null ? 'Reading the text…' : text || 'No speech was found in this sound.';
    webui.setDisabledReason(copyButton, 'text', text === null ? 'Wait until the text has been read.'
      : isEmpty ? 'There is no text to copy.' : null);
  }

  // The whole text comes from the output's .txt file; a reply for another output is dropped.
  function renderResult(output) {
    webui.setTextIfChanged(byId('transcribe-result-name'), sourceName(output));
    webui.setTextIfChanged(byId('transcribe-result-detail'), resultDetailText(output));
    byId('transcribe-result-note').hidden = !((output.info || {}).cut_part_count > 0);
    if (shownText && shownText.id === output.id) {
      showText(shownText.text);
      return;
    }
    shownText = { id: output.id, text: null };
    showText(null);
    var request = shownText;
    window.fetch(output.url, { cache: 'no-store' }).then(function (reply) {
      if (!reply.ok) {
        throw new Error('HTTP ' + reply.status);
      }
      return reply.text();
    }).then(function (text) {
      if (shownText === request) {
        request.text = text.replace(/\s+$/, '');
        showText(request.text);
      }
    }, function (error) {
      window.console.error('Transcribe: the text file could not be read', error);
      if (shownText === request) {
        textBox.setAttribute('data-empty', 'true');
        textBox.textContent = 'The text could not be read. Press Save text to save the file.';
        webui.setDisabledReason(copyButton, 'text', 'The text could not be read.');
        shownText = null;
      }
    });
  }

  function renderItem(output) {
    var row = webui.cloneTemplate('tpl-transcript-row');
    var info = output.info || {};
    row.setAttribute('data-transcript-id', output.id);
    webui.fillFields(row, {
      name: sourceName(output),
      preview: info.preview || 'No speech was found in this sound.',
      duration: typeof info.duration_seconds === 'number' ? webui.taskScreen.clipDuration(info.duration_seconds) : ''
    });
    return row;
  }

  copyButton.addEventListener('click', function () {
    if (shownText && shownText.text) {
      webui.copyText(copyButton, shownText.text);
    }
  });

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
      return source.name ? 'The text of "' + webui.taskScreen.excerpt(source.name) + '" is deleted from this computer.'
        : 'This text is deleted from this computer.';
    },
    deletedAnnouncement: 'Text deleted.',
    deleteFailureTitle: 'The text was not deleted.',
    keptText: function (maxKept) {
      return 'This computer keeps your newest ' + maxKept + ' texts; older ones are deleted automatically.' +
        ' The sound files are not kept.';
    },
    fileName: fileName,
    // "Reading the sound", "Part 2 of 7", "Saving the text".
    progressText: webui.taskScreen.jobDetailText,
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    settingsFromOutput: function (output) {
      return { language: (output.settings && output.settings.language) || '',
        model: output.checkpoint && output.checkpoint.id };
    },
    formFocus: function () {
      return choice.chosen() ? chooseOtherButton : chooseButton;
    },
    resultBodyId: 'transcribe-result-body',
    recentListId: 'transcribe-list',
    resultActionIds: { reuse: 'transcribe-reuse-settings', remove: 'transcribe-delete' },
    focusAfterDoneId: 'transcribe-result-text',
    renderResult: renderResult,
    renderItem: renderItem
  });

  screen.addEventListener('webui:checkpoint', function (event) {
    var entry = event.detail.entry;
    if (entry && entry.limits) {
      limits = entry.limits;
      fillLanguages(limits.languages || []);
      choice.render();
      taskScreen.validate();
    }
  });

  languageSelect.addEventListener('change', function () {
    wantedLanguage = languageSelect.value;
  });
})();
