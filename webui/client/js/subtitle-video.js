/*
 * subtitle-video.js -- the screen Add subtitles to a video (no model), opened with "Add to a video…"
 * on a text of Transcribe or a translation with subtitles: one video chosen and sent (video-choice.js), then
 * POST /api/subtitle-video with that text, or all texts of its recording. Results: GET /api/outputs/video_subtitle.
 * See docs/CLIENT.md "Subtitles into a video".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var join = webui.transcriptJoin;
  var outputSource = webui.taskScreen.outputSource;
  var recordingOf = webui.taskScreen.recordingOf;

  // The limit of the server for this route (uwebuiuploads.pas); no route reports it.
  var UPLOAD_BYTES_MAX = 512 * 1024 * 1024;
  var SCREEN_NAME = 'subtitle-video';
  var SUBMIT_LABEL = 'Add subtitles';
  var OTHER_VIDEO_NAME = /\.(webm|mkv)$/i;
  var CHOOSE_TEXT = 'Open a text in Transcribe or Translate, then press "Add to a video…".';

  var screen = byId('screen-subtitle-video');
  var chooseButton = byId('subtitle-video-choose');
  var chooseOtherButton = byId('subtitle-video-choose-other');
  var scopeFieldset = byId('subtitle-video-scope');
  var wholeRadio = byId('subtitle-video-scope-whole');
  var sectionRadio = byId('subtitle-video-scope-section');
  var player = byId('subtitle-video-player');
  var taskScreen = null;
  var textKind = 'transcript';  // the kind of output of the text: transcript or translation
  var textId = '';              // the text to add, '' for none
  // What the server has of it: {output, entries (of transcriptJoin.entriesOf; [] without a recording)};
  // null until read, output null when it is no longer there.
  var text = null;
  var hasReadFailed = false;
  // The chosen video of another recording, cleared once its request was answered: {video, text (its text)}, or null.
  var leaving = null;

  // ------------------------------------------------------------ the text

  function isTranslation() {
    return textKind === 'translation';
  }

  function isWhole() {
    return text.entries.length > 0 && wholeRadio.checked;
  }

  // The texts to send. A section without speech has no lines, and the server refuses it.
  function chosenTexts() {
    return !isWhole() ? [text.output] : text.entries.filter(function (entry) {
      return entry.output && entry.output.info.preview;
    }).map(function (entry) {
      return entry.output;
    });
  }

  // Why the text cannot be added, or ''.
  function textReason() {
    if (!textId || (text && !text.output)) {
      return 'Choose a text first.';
    }
    if (hasReadFailed) {
      return 'The text could not be read. Open it again in ' + (isTranslation() ? 'Translate' : 'Transcribe') + '.';
    }
    if (!text) {
      return 'Wait until the text has been read.';
    }
    var withoutFile = chosenTexts().find(function (output) {
      return !output.vtt_url;
    });
    return !withoutFile ? ''
      : isTranslation() ? 'This translation has no subtitles. Translate a text of Transcribe or a subtitle file instead.'
      : (isWhole() ? 'The text of ' + join.rangeText(text.entries.find(function (entry) {
        return entry.output === withoutFile;
      })) : 'This text') + ' has no subtitles. Transcribe the sound again.';
  }

  function renderText() {
    var output = text && text.output;
    var missing = output && isWhole() ? text.entries.filter(function (entry) {
      return !entry.output;
    }).map(join.rangeText).join(', ') : '';
    byId('subtitle-video-text').hidden = !output;
    byId('subtitle-video-no-text').hidden = Boolean(output) || (textId !== '' && !text && !hasReadFailed);
    webui.setTextIfChanged(byId('subtitle-video-no-text-reason'), !textId ? CHOOSE_TEXT
      : hasReadFailed ? textReason() : 'The text is no longer on the server. ' + CHOOSE_TEXT);
    scopeFieldset.hidden = !output || text.entries.length === 0;
    byId('subtitle-video-missing-note').hidden = missing === '';
    webui.setTextIfChanged(byId('subtitle-video-missing-note'), missing && 'No text for ' + missing + '.');
    if (output) {
      var source = outputSource(output);
      webui.setTextIfChanged(byId('subtitle-video-text-name'), webui.taskScreen.shownName(output, source.name || 'Sound file'));
      webui.setTextIfChanged(byId('subtitle-video-text-preview'), webui.taskScreen.excerpt(isTranslation() ? output.info.translation : output.info.preview));
      byId('subtitle-video-text-link').href = webui.outputHash(textKind, output.id);
    }
    if (!scopeFieldset.hidden) {
      webui.setTextIfChanged(byId('subtitle-video-scope-section-label'), 'This section (' +
        join.rangeText(text.entries.find(function (entry) {
          return entry.output && entry.output.id === output.id;
        })) + ')');
    }
  }

  // Reads the text and the others of its recording again: they may be corrected, deleted or new. A promise.
  function readText() {
    var askedId = textId;
    var askedKind = textKind;
    function isStillAsked() {
      return askedId === textId && askedKind === textKind;
    }
    if (!askedId) {
      renderText();
      return Promise.resolve();
    }
    return webui.api.get('/api/outputs/' + askedKind + '?limit=200').then(function (reply) {
      if (!isStillAsked()) {
        return;
      }
      var output = reply.outputs.find(function (item) {
        return item.id === askedId;
      }) || null;
      var recording = output && recordingOf(output);
      hasReadFailed = false;
      text = { output: output, entries: recording ? join.entriesOf(reply.outputs, recording.id) : [] };
    }, function (error) {
      if (isStillAsked()) {
        window.console.error('Add subtitles: the texts could not be read', error);
        hasReadFailed = true;
        text = null;
      }
    }).then(function () {
      renderText();
      taskScreen.validate();
    });
  }

  function setText(kind, id) {
    if (id !== textId || kind !== textKind) {
      textKind = kind;
      textId = id;
      text = null;
      hasReadFailed = false;
    }
  }

  // What a text is or was translated from: the id of a transcript, or the name of a subtitle file, which has no id.
  function originOf(output) {
    var source = outputSource(output);
    return output.kind !== 'translation' ? output.id
      : source.kind !== 'upload' ? source.id : source.name ? 'upload:' + source.name : output.id;
  }

  // Whether output comes from the same recording as knownText, a text as in the variable text.
  function isSameSound(output, knownText) {
    var recording = recordingOf(output);
    var known = knownText && knownText.output && recordingOf(knownText.output);
    return Boolean(knownText && knownText.output) && ((recording && known && recording.id === known.id) ||
      [knownText].concat(knownText.entries).some(function (entry) {
        return entry.output && originOf(entry.output) === originOf(output);
      }));
  }

  // The video goes unless another one took its place.
  function clearLeavingVideo() {
    var hadFocus = document.activeElement === chooseOtherButton;
    if (leaving && choice.chosen() === leaving.video) {
      choice.clear();
      if (hadFocus) {
        chooseButton.focus();
      }
    }
    leaving = null;
  }

  // Opens the screen with this text of Transcribe or Translate. A video chosen for another recording goes,
  // after the answer to the request that is sending it; it stays when its own recording is opened again before that.
  function openText(output) {
    if (output.id !== textId || output.kind !== textKind) {
      wholeRadio.checked = true;
      var video = choice.chosen();
      var videoText = leaving && leaving.video === video ? leaving.text : text;
      leaving = video && !isSameSound(output, videoText) ? { video: video, text: videoText } : null;
      if (!taskScreen.isSending()) {
        clearLeavingVideo();
      }
    }
    setText(output.kind, output.id);
    taskScreen.rememberForm();
    webui.openScreen(SCREEN_NAME, function () {});
  }

  // ------------------------------------------------------------ the video

  // "640 × 360 · 0:45 · with sound".
  function factsText(upload) {
    return [upload.width + ' × ' + upload.height, webui.taskScreen.clipDuration(upload.duration_seconds),
      upload.has_audio ? 'with sound' : 'no sound'].join(' · ');
  }

  var choice = webui.createVideoChoice({
    prefix: 'subtitle-video',
    screen: screen,
    uploadPath: '/api/uploads/subtitle-video',
    uploadBytesMax: function () {
      return UPLOAD_BYTES_MAX;
    },
    fileProblem: function (file) {
      return OTHER_VIDEO_NAME.test(file.name) ? 'WebM and MKV videos cannot be used here. Save the video as MP4 first.' : '';
    },
    submitLabel: SUBMIT_LABEL,
    waitingButtons: [scopeFieldset],
    factsText: factsText,
    onChange: function () {
      if (taskScreen) {
        taskScreen.validate();
      }
    }
  });

  scopeFieldset.addEventListener('change', renderText);

  document.addEventListener('webui:route', function (event) {
    if (event.detail.screenName === SCREEN_NAME) {
      readText();
      return;
    }
    player.pause();
    if (!taskScreen.isBusy() && !taskScreen.isSending()) {
      choice.leave();
    }
  });

  // The screen of the text drew its list again: a section of a running recording is ready, or a text was corrected or deleted.
  document.addEventListener('webui:outputs', function (event) {
    if (event.detail.kind === textKind && !screen.hidden) {
      readText();
    }
  });

  function validate() {
    return textReason() || (choice.chosen() ? choice.reason() : 'Choose a video first.');
  }

  // The texts are read again first, so that the request names those the server has now. Another text can be opened
  // while the video is sent: the request keeps the text it started with.
  function requestBody() {
    var askedId = textId;
    var askedKind = textKind;
    return readText().then(function () {
      var reason = askedId !== textId || askedKind !== textKind
        ? 'Another text was opened meanwhile. Check what is chosen, then press ' + SUBMIT_LABEL + ' again.' : validate();
      if (reason) {
        throw new Error(reason);
      }
      var ids = chosenTexts().map(function (output) {
        return output.id;
      });
      var textFields = isTranslation() ? { translation: ids[0] } : { transcripts: ids };
      return choice.sourceBody().then(function (source) {
        return Object.assign(source, textFields);
      });
    });
  }

  // ------------------------------------------------------------ results

  function sourceName(output) {
    return outputSource(output).name || 'Video';
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, sourceName(output));
  }

  // "clip.mp4" -> "clip-subtitled.mp4".
  function fileName(output) {
    var name = outputSource(output).name;
    return webui.taskScreen.savedBase(output,
      name ? webui.taskScreen.baseName(name) + '-subtitled' : 'subtitled-video-' + output.id) + '.mp4';
  }

  function linesText(count) {
    return count === 1 ? '1 line' : count + ' lines';
  }

  function leftOutText(info) {
    return info.left_out_cue_count > 0 ? linesText(info.left_out_cue_count) + ' after the end of the video ' +
      (info.left_out_cue_count === 1 ? 'was' : 'were') + ' left out.' : '';
  }

  // "640 × 360 · 0:45 · 12 lines · sound kept".
  function resultDetailText(output) {
    var info = output.info;
    return webui.taskScreen.namedDetail(output, outputSource(output).name, [info.width + ' × ' + info.height,
      webui.taskScreen.clipDuration(info.duration_seconds), linesText(info.cue_count),
      info.sound === 'none' ? 'no sound' : info.sound === 'copied' ? 'sound kept' : 'sound kept (as AAC)'].join(' · '));
  }

  function renderResult(output) {
    var leftOut = leftOutText(output.info);
    webui.setTextIfChanged(byId('subtitle-video-result-name'), resultName(output));
    webui.setTextIfChanged(byId('subtitle-video-result-detail'), resultDetailText(output));
    webui.setTextIfChanged(byId('subtitle-video-left-out-note'), leftOut);
    byId('subtitle-video-left-out-note').hidden = leftOut === '';
    if (player.getAttribute('data-output-id') !== output.id) {
      player.setAttribute('data-output-id', output.id);
      player.src = output.url;
    }
  }

  function renderItem(output) {
    var row = webui.cloneTemplate('tpl-transcript-row');
    var saveLink = row.querySelector('[data-action="download"]');
    row.removeAttribute('data-transcript-id');
    webui.fillFields(row, {
      name: resultName(output),
      preview: linesText(output.info.cue_count) + ' of subtitles',
      duration: webui.taskScreen.namedDetail(output, outputSource(output).name,
        webui.taskScreen.clipDuration(output.info.duration_seconds))
    });
    saveLink.setAttribute('aria-label', 'Save video');
    saveLink.title = 'Save video';
    row.querySelector('[data-action="delete"]').setAttribute('aria-label', 'Delete video');
    return row;
  }

  taskScreen = webui.createTaskScreen({
    screen: 'subtitle-video',
    task: null,
    kind: 'video_subtitle',
    endpoint: '/api/subtitle-video',
    submitLabel: SUBMIT_LABEL,
    failureTitle: 'The subtitles were not added.',
    doneAnnouncement: function (job) {
      return ['The video with subtitles is ready.', leftOutText(job.result.output.info)].filter(Boolean).join(' ');
    },
    deleteTitle: 'Delete this video with subtitles?',
    deleteText: function (output) {
      var name = outputSource(output).name;
      return (name ? 'The video with subtitles made from "' + webui.taskScreen.excerpt(name) + '"'
        : 'This video with subtitles') + ' is deleted from the server.';
    },
    deletedAnnouncement: 'Video deleted.',
    deleteFailureTitle: 'The video was not deleted.',
    keptNoun: 'videos with subtitles',
    keptNote: 'The videos you choose are not kept.',
    fileName: fileName,
    // "Adding the subtitles".
    progressText: webui.taskScreen.jobDetailText,
    stoppingText: 'Stopping… nothing of this video is kept.',
    readForm: function () {
      return { textKind: textKind, textId: textId, isWhole: wholeRadio.checked };
    },
    writeForm: function (values) {
      setText(values.textKind === 'translation' ? 'translation' : 'transcript', typeof values.textId === 'string' ? values.textId : '');
      (values.isWhole === false ? sectionRadio : wholeRadio).checked = true;
    },
    validate: validate,
    requestBody: requestBody,
    onStarted: choice.onStarted,
    // A text can go between the last reading and the request.
    onRefused: function (body, error) {
      var sentence = choice.onRefused(body, error);
      if (error.code === 'unknown_output') {
        readText();
        return 'A text was deleted meanwhile. Check what is chosen, then press ' + SUBMIT_LABEL + ' again.';
      }
      return sentence;
    },
    onSendingEnd: clearLeavingVideo,
    formFocus: function () {
      return choice.chosen() ? chooseOtherButton : chooseButton;
    },
    // The player lets go of a deleted video.
    onDelete: function (output) {
      if (player.getAttribute('data-output-id') === output.id) {
        player.removeAttribute('data-output-id');
        player.removeAttribute('src');
        player.load();
      }
    },
    resultBodyId: 'subtitle-video-result-body',
    recentListId: 'subtitle-video-list',
    resultActionIds: { remove: 'subtitle-video-delete' },
    focusAfterDoneId: 'subtitle-video-download',
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName
  });

  webui.subtitleVideoScreen = { openText: openText };
  // The first webui:route came before this script.
  if (!screen.hidden) {
    readText();
  } else {
    renderText();
  }
})();
