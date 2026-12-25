/*
 * translate.js -- the Translate screen on webui.createTaskScreen (taskscreen.js): POST /api/translate
 * translates the typed text with the model of the chosen languages; the original and the translation
 * show side by side. Results: GET /api/outputs/translation. See docs/CLIENT.md "Translate".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var ANNOUNCE_EVERY_MS = 60 * 1000;
  var PREVIEW_CHARS = 200; // of a row; CSS cuts it to two lines
  var languageNames = new Intl.DisplayNames(['en'], { type: 'language' });
  var textBox = byId('translate-text');
  var limits = null;                     // "limits" of the model in GET /api/checkpoints/<id>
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
    return count + ' ' + singular + (count === 1 ? '' : 's');
  }

  function cutText(count) {
    return !count ? '' : count === 1 ? '1 sentence was cut because its translation became too long.'
      : count + ' sentences were cut because their translation became too long.';
  }

  function validate(values) {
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

  function renderResult(output) {
    var info = output.info;
    var note = byId('translate-result-note');
    renderText('translate-result-original', output.settings.source_language, sourceText(output));
    renderText('translate-result-translation', output.settings.target_language, translationOf(output));
    webui.setTextIfChanged(byId('translate-result-detail'), [
      countText(info.sentence_count, 'sentence'), (output.checkpoint || {}).name,
      webui.taskScreen.tookText(info.elapsed_seconds)
    ].filter(Boolean).join(' · '));
    webui.setTextIfChanged(note, cutText(info.cut_sentence_count));
    note.hidden = !note.textContent;
  }

  function renderItem(output) {
    var row = webui.cloneTemplate('tpl-transcript-row');
    var text = webui.taskScreen.excerpt(sourceText(output));
    row.removeAttribute('data-transcript-id');
    webui.fillFields(row, {
      name: webui.taskScreen.shownName(output, text),
      preview: webui.taskScreen.excerpt(translationOf(output), PREVIEW_CHARS),
      duration: webui.taskScreen.namedDetail(output, text, directionText(output))
    });
    if (!output.name_by_user) {
      webui.field(row, 'name').lang = output.settings.source_language;
    }
    webui.field(row, 'preview').lang = output.settings.target_language;
    return row;
  }

  var taskScreen = webui.createTaskScreen({
    screen: 'translate',
    task: 'translate',
    kind: 'translation',
    endpoint: '/api/translate',
    submitLabel: 'Translate',
    failureTitle: 'The text was not translated.',
    doneAnnouncement: 'The translation is ready.',
    deleteTitle: 'Delete this translation?',
    deleteText: function (output) {
      return 'The translation of "' + webui.taskScreen.excerpt(sourceText(output)) + '" is deleted from the server.';
    },
    deletedAnnouncement: 'Translation deleted.',
    deleteFailureTitle: 'The translation was not deleted.',
    stoppingText: 'Stopping… nothing of this translation is kept.',
    keptNoun: 'translations',
    fileName: function (output) {
      return webui.taskScreen.savedBase(output, 'translation-' + output.id) + '.txt';
    },
    progressText: progressText,
    readForm: function () {
      return { text: textBox.value };
    },
    writeForm: function (values) {
      if (typeof values.text === 'string') {
        textBox.value = values.text;
      }
    },
    validate: validate,
    requestBody: function (values) {
      return { text: values.text };
    },
    resultBodyId: 'translate-result-body',
    recentListId: 'translate-list',
    nameLineId: 'translate-result-name',
    resultActionIds: { remove: 'translate-delete' },
    focusAfterDoneId: 'translate-result-translation',
    renderResult: renderResult,
    renderItem: renderItem
  });

  byId('screen-translate').addEventListener('webui:checkpoint', function (event) {
    var entry = event.detail.entry;
    if (entry) {
      limits = entry.limits || null;
      textBox.lang = (entry.defaults || {}).source_language || ''; // for the browser's spelling check
      taskScreen.validate();
    }
  });
  byId('translate-copy').addEventListener('click', function (event) {
    webui.copyText(event.currentTarget, translationOf(taskScreen.currentOutput()));
  });
})();
