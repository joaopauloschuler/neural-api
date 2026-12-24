/*
 * transcript-edit.js -- the dialog "Correct text" of the Transcribe screen: the lines of a
 * transcript (GET /api/transcribe/<id>/lines), one box each, saved together with POST.
 * transcribe.js creates the one dialog with webui.createTranscriptEdit(config):
 *   refresh()                             reads the list of texts again; a promise
 *   isPlayable(output)                    whether the player holds the output's sound
 *   play(startSeconds, onRefused)         plays it from a place in the chosen sound
 *   pause()
 *   onKeepLimit(output)                   a first correction was saved without the Keep mark: too few places for it
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  webui.createTranscriptEdit = function (config) {
    var element = byId('transcript-edit-dialog');
    var fields = byId('transcript-edit-fields');
    var list = byId('transcript-edit-lines');
    var status = byId('transcript-edit-status');
    var errorLine = byId('transcript-edit-error');
    var saveButton = byId('transcript-edit-save');
    var restoreButton = byId('transcript-edit-restore');
    var openerButton = null;
    var edit = null;              // {output, path, revision, lines}; lines null until read; null while closed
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
      return Boolean(edit && edit.lines) && boxTexts().some(function (text, linePos) {
        return text !== edit.lines[linePos].text;
      });
    }

    function renderSave() {
      webui.setDisabledReason(saveButton, 'unchanged', isChanged() ? null : edit.lines ? 'Change a line first.' : true);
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

    function lineRow(line, isPlayable) {
      var row = webui.cloneTemplate('tpl-transcript-line');
      var button = row.querySelector('[data-action="play"]');
      var box = webui.field(row, 'text');
      var startSeconds = ((edit.output.settings || {}).part_start_seconds || 0) + line.start_seconds;
      var time = webui.formatClock(startSeconds * 1000);
      webui.field(row, 'time').textContent = time;
      box.value = line.text;
      box.setAttribute('aria-label', 'Text at ' + time);
      button.hidden = !isPlayable;
      renderPlayButton(button, false);
      button.addEventListener('click', function () {
        onPlay(button, startSeconds);
      });
      return row;
    }

    function open(opener, output) {
      var ownEdit = { output: output, path: '/api/transcribe/' + encodeURIComponent(output.id) + '/lines',
        revision: 0, lines: null };
      openerButton = opener;
      edit = ownEdit;
      list.replaceChildren();
      restoreButton.hidden = true;
      status.textContent = 'Reading the lines…';
      webui.setAlertText(errorLine, '');
      webui.setDisabledReason(saveButton, 'stale', null);
      renderSave();
      modal.show();
      webui.api.get(edit.path).then(function (reply) {
        // Another page corrected it: the screen still shows the text before.
        if (reply.revision !== ((output.correction || {}).revision || 0)) {
          config.refresh();
        }
        if (edit !== ownEdit) {
          return;
        }
        var isPlayable = config.isPlayable(output);
        edit.revision = reply.revision;
        edit.lines = reply.lines;
        list.replaceChildren.apply(list, reply.lines.map(function (line) {
          return lineRow(line, isPlayable);
        }));
        restoreButton.hidden = !reply.is_corrected;
        status.textContent = '';
        renderSave();
      }, function (error) {
        if (error.status === 404) {
          config.refresh();
        }
        if (edit === ownEdit) {
          status.textContent = '';
          webui.setAlertText(errorLine, 'The lines could not be read. ' + error.message);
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

    // Why the request of body was not carried out, '' when the lines on the server show that it was.
    async function failureText(error, body, isCarriedOut) {
      if (error.code !== 'transcript_changed' && !webui.isUploadRetryable(error)) {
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
        config.onKeepLimit(reply.output);
        return;
      }
      // Only the first correction marks a transcript Keep.
      var isNowKept = reply && body.revision === 0 && !wasKept && reply.output.kept_by_user;
      if (isNowKept) {
        doneText += webui.taskScreen.recordingOf(reply.output) ? ' All sections of this recording are now marked Keep.'
          : ' This transcript is now marked Keep.';
      }
      webui.announce(doneText);
    }

    byId('transcript-edit-form').addEventListener('submit', function (event) {
      event.preventDefault();
      if (saveButton.disabled) {
        return;
      }
      var texts = boxTexts();
      send({ revision: edit.revision, lines: texts }, function (reply) {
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
          }, restoreButton, 'The original text is back.');
        }
      });
    });

    list.addEventListener('input', renderSave);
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

    return { open: open, showPlaying: showPlaying };
  };
})();
