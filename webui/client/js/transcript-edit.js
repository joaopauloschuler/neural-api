/*
 * transcript-edit.js -- the dialog "Correct text" of Transcribe and Translate: the lines of a text with subtitles, one
 * box each, beside their originals for a translation, or a text without times in one box; saved together with POST.
 * Each screen gets its opener from webui.createTranscriptEdit(config):
 *   pathOf(output)                        the address to read and save the text of the output
 *   staleCode                             error.code when it was corrected since it was read
 *   noun                                  "transcript" or "translation"
 *   restoredText                          announced after Restore original
 *   refresh()                             reads the list of texts again; a promise
 *   onKeepLimit(reply)                    a correction was saved without the Keep mark: too few places for it
 *   languagesOf(output)                   optional: {original, text, originalName, textName}, two codes and their names;
 *                                         with it the originals show
 *   isPlayable(output)                    optional, with play and pause: whether the player holds the output's sound
 *   play(startSeconds, onRefused)         plays it from a place in the chosen sound
 *   pause()
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var element = byId('transcript-edit-dialog');
  var fields = byId('transcript-edit-fields');
  var list = byId('transcript-edit-lines');
  var textBox = byId('transcript-edit-text');      // of a text without times
  var originalText = byId('transcript-edit-original');
  var status = byId('transcript-edit-status');
  var errorLine = byId('transcript-edit-error');
  var saveButton = byId('transcript-edit-save');
  var restoreButton = byId('transcript-edit-restore');
  var openerButton = null;
  var config = null;            // of the screen that opened the dialog last
  // {output, path, unit, revision, isRead, lines, text}: lines, or text without times; null while closed.
  var edit = null;
  var isSaving = false;
  var isAsking = false;         // while a question of this dialog is open; a second one would share its answer
  var playedButton = null;      // the Play button whose line sounds

  var modal = webui.imageChoice.createPictureModal(element, function () {
    return openerButton;
  });

  // As the server stores it: a control character (a pasted tab or line break) is a space, none at the ends.
  function boxTexts() {
    return Array.from(list.querySelectorAll('textarea'), function (box) {
      return box.value.replace(/[\x00-\x1f\x7f]+/g, ' ').replace(/^ +| +$/g, '');
    });
  }

  function isChanged() {
    if (!edit || !edit.isRead) {
      return false;
    }
    return edit.lines ? boxTexts().some(function (text, linePos) {
      return text !== edit.lines[linePos].text;
    }) : textBox.value !== edit.text;
  }

  function renderSave() {
    webui.setDisabledReason(saveButton, 'unchanged', isChanged() ? null
      : !edit.isRead || 'Change ' + (edit.lines ? 'a line' : 'the text') + ' first.');
  }

  // ------------------------------------------------------------ the lines

  function renderPlayButton(button, isPlaying) {
    var label = isPlaying ? 'Pause' : 'Play from ' + button.parentElement.querySelector('[data-field="time"]').textContent;
    button.title = label;
    button.setAttribute('aria-label', label);
    button.querySelector('use').setAttribute('href', isPlaying ? '#icon-pause' : '#icon-play');
  }

  // The player calls it whenever its state may have changed.
  function showPlaying(isPlaying) {
    if (playedButton && !isPlaying) {
      renderPlayButton(playedButton, false);
      playedButton = null;
    }
  }

  function onPlay(button, startSeconds) {
    var wasPlaying = button === playedButton;
    showPlaying(false);
    if (wasPlaying) {
      config.pause();
      return;
    }
    webui.setAlertText(errorLine, '');
    config.play(startSeconds, function () {
      webui.setAlertText(errorLine, 'The sound could not be played. Press Play again.');
    });
    playedButton = button;
    renderPlayButton(button, true);
  }

  // original: null when no line has one, '' when this line has none.
  function renderOriginal(row, original, languages) {
    var cell = webui.field(row, 'original');
    cell.hidden = original === null;
    if (original) {
      cell.textContent = original;
      cell.lang = languages.original;
      cell.id = webui.newId('original');
      webui.field(row, 'text').setAttribute('aria-describedby', cell.id);
    }
  }

  function lineRow(line, isPlayable, languages) {
    var row = webui.cloneTemplate('tpl-transcript-line');
    var button = row.querySelector('[data-action="play"]');
    var box = webui.field(row, 'text');
    var startSeconds = ((edit.output.settings || {}).part_start_seconds || 0) + line.start_seconds;
    var time = webui.formatClock(startSeconds * 1000);
    webui.field(row, 'time').textContent = time;
    box.value = line.text;
    box.setAttribute('aria-label', 'Text at ' + time);
    if (languages) {
      box.lang = languages.text;
      renderOriginal(row, line.original, languages);
    }
    button.hidden = !isPlayable;
    renderPlayButton(button, false);
    button.addEventListener('click', function () {
      onPlay(button, startSeconds);
    });
    return row;
  }

  // Shows what was read: the lines, or the whole text below its original.
  function renderTexts(reply) {
    var languages = config.languagesOf ? config.languagesOf(edit.output) : null;
    var isPlayable = Boolean(config.isPlayable) && config.isPlayable(edit.output);
    var hasLineOriginals = Boolean(reply.lines) && reply.lines.some(function (line) {
      return line.original !== null;
    });
    byId('transcript-edit-whole-original').hidden = !languages || hasLineOriginals;
    byId('transcript-edit-original-note').hidden = !languages || hasLineOriginals || !reply.lines;
    byId('transcript-edit-plain').hidden = Boolean(reply.lines);
    list.replaceChildren.apply(list, (reply.lines || []).map(function (line) {
      return lineRow(line, isPlayable, languages);
    }));
    if (languages) {
      byId('transcript-edit-original-language').textContent = languages.originalName;
      byId('transcript-edit-text-language').textContent = languages.textName;
      originalText.textContent = reply.original_text;
      originalText.lang = languages.original;
      originalText.scrollTop = 0;
      textBox.lang = languages.text;
    }
    textBox.value = reply.lines ? '' : reply.text;
    textBox.scrollTop = 0;
  }

  function open(ownConfig, opener, output) {
    var ownEdit = { output: output, path: ownConfig.pathOf(output), unit: output.vtt_url ? 'lines' : 'text',
      revision: 0, isRead: false, lines: null, text: '' };
    config = ownConfig;
    openerButton = opener;
    edit = ownEdit;
    list.replaceChildren();
    byId('transcript-edit-lines-hint').hidden = !output.vtt_url;
    ['whole-original', 'original-note', 'plain'].forEach(function (part) {
      byId('transcript-edit-' + part).hidden = true;
    });
    restoreButton.hidden = true;
    status.textContent = 'Reading the ' + ownEdit.unit + '…';
    webui.setAlertText(errorLine, '');
    webui.setDisabledReason(saveButton, 'stale', null);
    renderSave();
    modal.show();
    webui.api.get(edit.path).then(function (reply) {
      // Another page corrected it: the screen still shows the text before.
      if (reply.revision !== ((output.correction || {}).revision || 0)) {
        ownConfig.refresh();
      }
      if (edit !== ownEdit) {
        return;
      }
      renderTexts(reply);
      edit.revision = reply.revision;
      edit.lines = reply.lines || null;
      edit.text = textBox.value; // its line breaks as the box gives them back
      edit.isRead = true;
      restoreButton.hidden = !reply.is_corrected;
      status.textContent = '';
      renderSave();
    }, function (error) {
      if (error.status === 404) {
        ownConfig.refresh();
      }
      if (edit === ownEdit) {
        status.textContent = '';
        webui.setAlertText(errorLine, 'The ' + ownEdit.unit + ' could not be read. ' + error.message);
      }
    });
  }

  // ------------------------------------------------------------ saving

  function setSaving(value) {
    isSaving = value;
    fields.disabled = value;
    restoreButton.disabled = value;
    webui.setDisabledReason(saveButton, 'saving', value ? true : null);
    status.textContent = value ? 'Saving…' : '';
  }

  // Why the request of body was not carried out, '' when the text on the server shows that it was.
  async function failureText(error, body, isCarriedOut) {
    if (error.code !== config.staleCode && !webui.isUploadRetryable(error)) {
      return error.message;
    }
    try {
      var reply = await webui.api.get(edit.path);
    } catch (readError) {
      return 'It is not known whether this was saved. ' + readError.message;
    }
    if (isCarriedOut(reply)) {
      return '';
    }
    if (reply.revision === body.revision) {
      return 'This was not saved. ' + error.message;
    }
    webui.setDisabledReason(saveButton, 'stale', true);
    return 'This text was corrected somewhere else meanwhile, so your corrections were not saved. ' +
      'Copy what you want to keep, then close this dialog and open it again.';
  }

  // The dialog stays open until the screen shows the new text.
  async function send(body, isCarriedOut, button, doneText) {
    var problem = '';
    var reply = null;   // stays null when it was lost but the request was carried out
    webui.setAlertText(errorLine, '');
    setSaving(true);
    element.focus();   // the pressed button is disabled; Escape needs the focus inside
    try {
      reply = await webui.api.post(edit.path, body);
    } catch (error) {
      problem = await failureText(error, body, isCarriedOut);
    }
    await config.refresh();
    setSaving(false);
    if (problem) {
      webui.setAlertText(errorLine, problem);
      button.focus();
      return;
    }
    var wasKept = edit.output.kept_by_user;
    edit = null;
    modal.hide();
    if (reply && reply.keep_limit_reached) {
      config.onKeepLimit(reply);
      return;
    }
    var isNowKept = reply && !wasKept && reply.output.kept_by_user;
    if (isNowKept) {
      doneText += webui.taskScreen.recordingOf(reply.output) ? ' All sections of this recording are now marked Keep.'
        : ' This ' + config.noun + ' is now marked Keep.';
    }
    webui.announce(doneText);
  }

  byId('transcript-edit-form').addEventListener('submit', function (event) {
    event.preventDefault();
    if (saveButton.disabled) {
      return;
    }
    var texts = edit.lines ? boxTexts() : null;
    var text = textBox.value;
    send(Object.assign({ revision: edit.revision }, texts ? { lines: texts } : { text: text }), function (reply) {
      if (!texts) {
        return reply.text === text;
      }
      return JSON.stringify(texts.filter(Boolean)) === JSON.stringify(reply.lines.map(function (line) {
        return line.text;
      }));
    }, saveButton, 'The corrections were saved.');
  });

  restoreButton.addEventListener('click', function () {
    isAsking = true;
    webui.confirm({
      title: 'Restore the original text?',
      text: 'All corrections of this text are removed.',
      acceptLabel: 'Restore',
      cancelLabel: 'Cancel'
    }).then(function (isAccepted) {
      isAsking = false;
      if (isAccepted) {
        send({ revision: edit.revision, restore: true }, function (reply) {
          return !reply.is_corrected;
        }, restoreButton, config.restoredText);
      }
    });
  });

  fields.addEventListener('input', renderSave);
  // A line has no line break; Enter that ends the input of a word (Japanese) stays.
  list.addEventListener('keydown', function (event) {
    if (event.key === 'Enter' && !event.isComposing && event.target.tagName === 'TEXTAREA') {
      event.preventDefault();
    }
  });

  // ------------------------------------------------------------ closing

  // Also a change of the screen comes here; the dialog then stays above the new one until the answer.
  element.addEventListener('hide.bs.modal', function (event) {
    if (isSaving || isAsking) {
      event.preventDefault();
    } else if (isChanged()) {
      event.preventDefault();
      isAsking = true;
      webui.confirm({
        title: 'Discard your corrections?',
        text: 'The changes made in this dialog are not saved.',
        acceptLabel: 'Discard',
        cancelLabel: 'Keep editing'
      }).then(function (isAccepted) {
        isAsking = false;
        if (isAccepted) {
          edit = null;
          modal.hide();
        }
      });
    }
  });
  element.addEventListener('hidden.bs.modal', function () {
    if (playedButton) {
      config.pause();
    }
    edit = null;
  });
  webui.askBeforeUnload(function () {
    return isSaving || isChanged();
  });

  webui.createTranscriptEdit = function (ownConfig) {
    return {
      open: function (opener, output) {
        open(ownConfig, opener, output);
      },
      showPlaying: showPlaying
    };
  };
})();
