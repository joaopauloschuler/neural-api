/*
 * video-mode.js -- the Video mode of a screen with a Picture / Video switch
 * (#enlarge/video, #cutout/video, #detect/video): webui.createVideoMode(config). One MP4 or
 * MOV video is sent with POST /api/uploads/video as soon as it is chosen (the
 * server's facts come back: size, length, frames, sound), then config.endpoint
 * runs the screen's model on every frame. Results: GET /api/outputs/<kind>.
 * The limits come from "limits.video" of the screen's model in
 * GET /api/checkpoints/<id>; the picture mode is the screen's other script.
 * This script also shows the mode the route asks for. See docs/CLIENT.md.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var VIDEO_ROUTE = 'video';
  var UPLOAD_PATH = '/api/uploads/video';
  var WAIT_SENT_TEXT = 'Wait until the video has been sent.';
  // A replaced video's request may still hold the server's one video slot for a moment.
  var BUSY_RETRIES = 5;
  var BUSY_RETRY_MS = 1000;
  var ANNOUNCE_EVERY_MS = 60 * 1000;
  // fcl-web's Content-Length is 32 bits: /files/ cannot send a larger file whole.
  var LARGEST_SAVED_BYTES = 2147483647;

  function sizeText(width, height) {
    return width + ' × ' + height;
  }

  // The upload's length in seconds by its frames, which a part is cut from.
  function framesSeconds(upload) {
    return Math.round(upload.frame_count / frameRate(upload) * 1000) / 1000;
  }

  // The exact rate of "30000/1001"; frame_rate_value is rounded.
  function frameRate(upload) {
    var parts = upload.frame_rate.split('/');
    return Number(parts[0]) / Number(parts[1]);
  }

  function framesText(count) {
    return count + (count === 1 ? ' frame' : ' frames');
  }

  function frameRateText(value) {
    return (Math.round(value * 100) / 100) + ' frames a second';
  }

  // H.264 and VP9 take even sides: the server drops an odd last column or row. null: the size stays.
  function evenSize(upload) {
    var width = upload.width - upload.width % 2;
    var height = upload.height - upload.height % 2;
    return width !== upload.width || height !== upload.height ? { width: width, height: height } : null;
  }

  // config: screenName, prefix, task, kind, endpoint, resultSize(upload, limits) (default evenSize),
  // hasBackgrounds (Cut Out's colours and WebM), extraFields, resultNote(output), namesFramePhase,
  // panelId (moved in from the picture mode) and words (docs/CLIENT.md).
  function createVideoMode(config) {
    var words = config.words;
    var resultSizeOf = config.resultSize || evenSize;
    // The form values of the screen itself: {read(), write(values)}; the request sends them too.
    var extraFields = config.extraFields || { read: function () { return {}; }, write: function () {} };
    var prefix = config.prefix;
    var outerScreen = byId(config.screenName + '-screen');
    var pictureScreen = byId('screen-' + config.screenName);
    var screen = byId('screen-' + prefix);
    var submitButton = byId(prefix + '-submit');
    var chooseButton = byId(prefix + '-choose');
    var chooseOtherButton = byId(prefix + '-choose-other');
    var timeNote = byId(prefix + '-time-note');
    var partFieldset = byId(prefix + '-part');
    var partRange = byId(prefix + '-part-range');
    var partStart = byId(prefix + '-part-start');
    var partEnd = byId(prefix + '-part-end');
    var player = byId(prefix + '-player');
    var panel = config.panelId ? byId(config.panelId) : null;
    var panelHome = panel ? panel.parentNode : null;
    var panelNext = panel ? panel.nextSibling : null;
    var limits = null;              // "limits.video" of the model
    var entryLimits = null;         // "limits" of the model
    var unavailableText = '';       // ffmpeg.video_unavailable_text of GET /api/system
    var seeThroughUnavailableText = '';  // ffmpeg.transparent_video_unavailable_text
    var taskScreen = null;
    var sending = null;             // the AbortController of the video being sent
    var announced = { jobId: null, phase: '', ms: 0 };

    // ------------------------------------------------------------ the mode

    // While the Video mode shows, the task's model is one that takes videos (store.pin); the model
    // chosen for pictures stays remembered.
    function pinVideoModel() {
      var store = webui.checkpoints;
      var entry = screen.hidden ? null : store.videoEntry(config.task);
      var pin = store.pins[config.task];
      if ((pin ? pin.id : null) !== (entry ? entry.id : null)) {
        store.pin(config.task, entry && entry.id);
      }
    }

    // The route's mode shows; both modes are hidden with the screen, so neither takes drops or pastes then.
    function applyRoute(subPath) {
      var isShown = !outerScreen.hidden;
      var isVideo = subPath[0] === VIDEO_ROUTE;
      pictureScreen.hidden = !isShown || isVideo;
      screen.hidden = !isShown || !isVideo;
      pinVideoModel();
      byId(config.screenName + '-mode-picture').setAttribute('aria-current', isVideo ? 'false' : 'page');
      byId(config.screenName + '-mode-video').setAttribute('aria-current', isVideo ? 'page' : 'false');
      if (panel) {
        // A moved control loses the focus: it gets it back.
        var focused = panel.contains(document.activeElement) ? document.activeElement : null;
        if (isVideo) {
          byId(prefix + '-checkpoint-place').appendChild(panel);
        } else if (panel.parentNode !== panelHome) {
          panelHome.insertBefore(panel, panelNext);
        }
        if (focused && document.activeElement !== focused) {
          focused.focus({ preventScroll: true });
        }
      }
      if (screen.hidden) {
        player.pause();
        // A video left behind is not kept on the server; a later Start sends the file again.
        var item = choice.chosen();
        if (item && !item.isReading && !(taskScreen && taskScreen.isBusy())) {
          dropUpload(item);
        }
      }
    }

    // ------------------------------------------------------------ uploads

    function deleteUpload(id, isLeaving) {
      var path = '/api/uploads/' + encodeURIComponent(id);
      if (isLeaving) {
        window.fetch(path, { method: 'DELETE', keepalive: true }).catch(function () {});
      } else {
        webui.api.del(path).catch(function () {});
      }
    }

    // The item's upload, unless a started job took it, is deleted on the server (best effort).
    function dropUpload(item, isLeaving) {
      if (item && item.upload && !item.isUploadUsed && !item.isUploadDropped) {
        item.isUploadDropped = true;
        deleteUpload(item.upload.id, isLeaving);
      }
    }

    // POST /api/uploads/video, again while the server still receives a replaced video.
    function sendVideo(file, signal, retriesLeft) {
      return webui.api.postFile(UPLOAD_PATH, file, { timeoutMs: 0, signal: signal }).catch(function (error) {
        if (error && error.status === 429 && retriesLeft > 0 && !signal.aborted) {
          return new Promise(function (resolve) {
            window.setTimeout(resolve, BUSY_RETRY_MS);
          }).then(function () {
            return sendVideo(file, signal, retriesLeft - 1);
          });
        }
        throw error;
      });
    }

    // ------------------------------------------------------------ the video

    // "320 × 240 · 0:03 · 72 frames at 24 frames a second · with sound · becomes 640 × 480".
    function factsText(upload) {
      var parts = [sizeText(upload.width, upload.height), webui.taskScreen.clipDuration(upload.duration_seconds),
        framesText(upload.frame_count) + ' at ' + frameRateText(upload.frame_rate_value),
        upload.has_audio ? 'with sound' : 'no sound'];
      var resultSize = resultSizeOf(upload, entryLimits);
      if (resultSize) {
        parts.push('becomes ' + sizeText(resultSize.width, resultSize.height));
      }
      return parts.join(' · ');
    }

    // A new video starts as the whole video, the boxes at its start and its end.
    function resetPart(upload) {
      byId(prefix + '-part-whole').checked = true;
      partStart.value = '0';
      partEnd.value = String(framesSeconds(upload));
      [partStart, partEnd].forEach(function (box) {
        box.setAttribute('data-max', String(framesSeconds(upload)));
      });
    }

    // The frames to make of the upload: {fields (of the request), frameCount, reason};
    // frames are rounded as the server's VideoPartFrames does.
    function chosenPart(upload) {
      var start = webui.readNumberBox(partStart, false);
      var end = webui.readNumberBox(partEnd, false);
      if (!partRange.checked) {
        return { fields: {}, frameCount: upload.frame_count, reason: '' };
      }
      var frameCount = (end.value === null ? upload.frame_count
        : Math.min(upload.frame_count, Math.round(end.value * frameRate(upload)))) -
        Math.round((start.value || 0) * frameRate(upload));
      var fields = {};
      if (start.value !== null) {
        fields.start_seconds = start.value;
      }
      if (end.value !== null) {
        fields.end_seconds = end.value;
      }
      return {
        fields: fields,
        frameCount: frameCount,
        reason: !start.isValid ? webui.numberBoxReason(partStart, false, 'of the part', 'the video\'s start')
          : !end.isValid ? webui.numberBoxReason(partEnd, false, 'of the part', 'the video\'s end')
            : frameCount < 1 ? 'The part must hold at least one frame. Choose a To time later than From.' : ''
      };
    }

    // The part's boxes and the time note, for the chosen video once its facts are known.
    function showPart(item) {
      var upload = item && !item.problem && item.upload;
      var part = upload && chosenPart(upload);
      partFieldset.hidden = !upload;
      byId(prefix + '-part-boxes').hidden = !partRange.checked;
      timeNote.hidden = !upload || Boolean(part.reason);
      if (!timeNote.hidden) {
        var isOneFrame = part.frameCount === 1;
        var picture = 'one picture of ' + sizeText(upload.width, upload.height);
        webui.setTextIfChanged(timeNote, (isOneFrame ? 'The one frame of ' + (partRange.checked ? 'the part' : 'this video')
          : 'A video takes long: each of ' + (partRange.checked ? 'the part\'s ' : 'its ') + framesText(part.frameCount)) +
          ' is ' + (words.frameWork || words.done + ' as ' + picture) + ', so it takes about ' +
          (isOneFrame ? '' : part.frameCount + ' times ') + 'as long as ' + words.taker + ' takes for ' +
          (words.frameWork ? picture : 'one such picture') + '.');
      }
    }

    // The item's fields: upload (the server's facts, sent once by its id) and uploadedMs (server clock), or problem.
    var choice = webui.createFileChoice({
      prefix: prefix,
      screen: screen,
      uploadPath: UPLOAD_PATH,
      // Locked with the Choose buttons while the start sends the file again.
      waitingButtons: [partFieldset],
      words: {
        waitRead: WAIT_SENT_TEXT,
        reading: 'Sending the video…',
        waitSent: WAIT_SENT_TEXT,
        preparing: 'Sending the video…',
        sending: 'Sending the video…'
      },
      isAccepting: function () {
        return !unavailableText;
      },
      // The server reads the video: a refusal comes back as the file's problem.
      // A new choice ends the sending of the one before.
      read: function (file) {
        if (sending) {
          sending.abort();
        }
        if (limits && file.size > limits.upload_bytes_max) {
          sending = null;
          return Promise.resolve({ problem: 'This file is larger than ' + webui.formatBytes(limits.upload_bytes_max) +
            '. Choose a shorter video, or cut this one first.' });
        }
        var controller = new window.AbortController();
        sending = controller;
        return sendVideo(file, controller.signal, BUSY_RETRIES).then(function (reply) {
          return { upload: reply.upload, uploadedMs: reply.now_ms };
        }, function (error) {
          return { problem: (error && error.message) || 'This video could not be sent. Try again.' };
        }).finally(function () {
          if (sending === controller) {
            sending = null;
          }
        });
      },
      take: function (item, details) {
        item.upload = details.upload || null;
        item.uploadedMs = details.uploadedMs;
        item.problem = details.problem || '';
        item.isUploadUsed = false;
        item.isUploadDropped = false;
        if (item.upload) {
          resetPart(item.upload);
        }
      },
      // A video that arrived after another choice, or a replaced one, goes from the server.
      discard: function (details) {
        if (details && details.upload) {
          deleteUpload(details.upload.id, false);
        }
      },
      forget: function (item) {
        dropUpload(item);
      },
      renderChosen: function (item) {
        byId(prefix + '-cancel-send').hidden = !(item && item.isReading);
      },
      unreadableText: function () {
        return 'This video could not be sent. Try again.';
      },
      problemText: function () {
        return '';
      },
      detailText: function (item) {
        return item.upload ? factsText(item.upload) : '';
      },
      chosenText: function (item) {
        return (item.name ? item.name + ': ' : '') + factsText(item.upload) + '.';
      },
      // The upload of the choice, until a started job took it (onStarted); then the file is sent again.
      takeUpload: function (item) {
        return item.upload && !item.isUploadUsed && !item.isUploadDropped ? item.upload.id : '';
      },
      // A file sent again becomes the choice's upload, deleted as the first one was
      // and also when its start is refused (onRefused).
      onUploaded: function (item, upload, uploadedMs) {
        if (choice.chosen() !== item) {
          deleteUpload(upload.id, false);
          return;
        }
        item.upload = upload;
        item.uploadedMs = uploadedMs;
        item.isUploadUsed = false;
        item.isUploadDropped = false;
        item.isResent = true;
      },
      isConverted: function () {
        return false;
      },
      fileToSend: function (item) {
        return item.file;
      },
      onChange: function () {
        showPart(choice && choice.chosen());
        if (taskScreen) {
          taskScreen.validate();
        }
      },
      focusAfterChoice: function () {
        return submitButton.disabled ? chooseOtherButton : submitButton;
      }
    });

    // The task screen checks the form after each change.
    ['input', 'change'].forEach(function (eventName) {
      partFieldset.addEventListener(eventName, function () {
        showPart(choice.chosen());
      });
    });

    // ------------------------------------------------------------ background colour (Cut Out)

    var backgroundChoice = config.hasBackgrounds ? webui.createBackgroundChoice({ prefix: prefix }) : null;

    // ------------------------------------------------------------ results

    var outputSource = webui.taskScreen.outputSource;

    function sourceName(output) {
      return outputSource(output).name || 'Video';
    }

    function resultName(output) {
      return webui.taskScreen.shownName(output, sourceName(output));
    }

    // "clip.mp4" -> "clip-enlarged.mp4", a user's name alone; Extension: '.mp4' or '.webm'.
    function fileName(output, extension) {
      var source = outputSource(output);
      var base = source.name ? webui.taskScreen.baseName(source.name) : '';
      return webui.taskScreen.savedBase(output, base ? base + '-' + words.fileSuffix : words.fileSuffix + '-video-' + output.id) +
        (extension || '.mp4');
    }

    // "640 × 480 from 320 × 240 · 0:03 · part 0:02.5 to 0:05.5 · 72 frames at 24 frames a second · over green · sound kept · took 2 min (1.7 s a frame)".
    function resultDetailText(output) {
      var info = output.info || {};
      var parts = [];
      if (info.width) {
        parts.push(sizeText(info.width, info.height) + (info.input_width !== info.width ||
          info.input_height !== info.height ? ' from ' + sizeText(info.input_width, info.input_height) : ''));
      }
      if (typeof info.duration_seconds === 'number') {
        parts.push(webui.taskScreen.clipDuration(info.duration_seconds));
      }
      if (typeof info.end_seconds === 'number') {
        parts.push('part ' + webui.videoTimeText(info.start_seconds) + ' to ' + webui.videoTimeText(info.end_seconds));
      }
      if (info.frames) {
        parts.push(framesText(info.frames) + ' at ' + frameRateText(info.frame_rate_value));
      }
      if (info.background) {
        parts.push('over ' + info.background);
      }
      if (info.sound) {
        parts.push(info.sound === 'none' ? 'no sound' : info.sound === 'copied' ? 'sound kept' : 'sound kept (as AAC)');
      }
      if (typeof info.elapsed_seconds === 'number') {
        parts.push(webui.taskScreen.tookText(info.elapsed_seconds) +
          (info.seconds_per_frame ? ' (' + (Math.round(info.seconds_per_frame * 10) / 10) + ' s a frame)' : ''));
      }
      return webui.taskScreen.namedDetail(output, outputSource(output).name, parts.join(' · '));
    }

    // The MP4 always plays: no browser says whether it shows VP9's alpha (Safari does not, from
    // its documentation, not tested). The WebM is offered to save, if not above 2 GB.
    function renderResult(output) {
      var info = output.info || {};
      var isTooLargeToSave = (output.bytes || 0) > LARGEST_SAVED_BYTES;
      var isSeeThroughTooLarge = (info.transparent_bytes || 0) > LARGEST_SAVED_BYTES;
      var seeThroughLink = byId(prefix + '-download-transparent');
      var seeThroughNote = byId(prefix + '-transparent-note');
      var largeNames = [];
      if (isTooLargeToSave) {
        largeNames.push(output.file);
      }
      if (output.transparent_url && isSeeThroughTooLarge) {
        largeNames.push(output.transparent_url.split('/').pop());
      }
      byId(prefix + '-download').hidden = isTooLargeToSave;
      byId(prefix + '-large-note').hidden = !largeNames.length;
      webui.setTextIfChanged(byId(prefix + '-large-note'), largeNames.length ? 'Larger than 2 GB,' +
        ' which this program cannot send to the browser as one file to save; it is in the data folder' +
        ' of this program: ' + largeNames.map(function (name) {
          return 'outputs/' + config.kind + '/' + name;
        }).join(' and ') : '');
      if (seeThroughLink) {
        seeThroughLink.hidden = !output.transparent_url || isSeeThroughTooLarge;
        if (output.transparent_url) {
          seeThroughLink.href = output.transparent_url;
          seeThroughLink.setAttribute('download', fileName(output, '.webm'));
        }
        var noteText = output.transparent_url ? '"Save video" (MP4) has the ' + (info.background || '') +
          ' background. "Save see-through video" (WebM) has no background, for video editors and web' +
          ' pages; Chrome, Edge and Firefox show it see-through, Safari does not.'
          : seeThroughUnavailableText ? 'No see-through video was made. ' + seeThroughUnavailableText : '';
        seeThroughNote.hidden = !noteText;
        webui.setErrorText(seeThroughNote, noteText, output.transparent_url ? '' : 'ffmpeg_missing');
      }
      if (player.getAttribute('data-output-id') !== output.id) {
        player.setAttribute('data-output-id', output.id);
        player.poster = output.poster_url || '';
        player.src = output.url;
      }
      if (config.resultNote) {
        webui.setTextIfChanged(byId(prefix + '-result-note'), config.resultNote(output));
      }
      webui.setTextIfChanged(byId(prefix + '-result-name'), resultName(output));
      webui.setTextIfChanged(byId(prefix + '-result-detail'), resultDetailText(output));
    }

    function thumbnailUrl(output) {
      return output.poster_url || '';
    }

    function renderItem(output) {
      var card = webui.cloneTemplate('tpl-video-card');
      var info = output.info || {};
      card.setAttribute('data-video-id', output.id);
      webui.field(card, 'thumbnail').src = thumbnailUrl(output);
      webui.fillFields(card, {
        name: resultName(output),
        size: [info.width ? sizeText(info.width, info.height) : '',
          typeof info.duration_seconds === 'number' ? webui.taskScreen.clipDuration(info.duration_seconds) : '']
          .filter(Boolean).join(' · ')
      });
      return card;
    }

    // The player lets go of a deleted video.
    function onDelete(output) {
      if (player.getAttribute('data-output-id') === output.id) {
        player.removeAttribute('data-output-id');
        player.removeAttribute('src');
        player.removeAttribute('poster');
        player.load();
      }
    }

    taskScreen = webui.createTaskScreen({
      screen: prefix,
      task: config.task,
      kind: config.kind,
      endpoint: config.endpoint,
      submitLabel: words.submitLabel,
      failureTitle: words.failureTitle || 'The video was not ' + words.done + '.',
      doneAnnouncement: words.doneAnnouncement || 'The ' + words.noun + ' is ready.',
      deleteTitle: 'Delete this ' + words.noun + '?',
      deleteText: function (output) {
        var source = outputSource(output);
        return source.name ? 'The ' + words.noun + ' of "' + webui.taskScreen.excerpt(source.name) +
          '" is deleted from the server.' : 'This ' + words.noun + ' is deleted from the server.';
      },
      deletedAnnouncement: 'Video deleted.',
      deleteFailureTitle: 'The video was not deleted.',
      keptNoun: words.nouns,
      keptNote: 'The videos you choose are not kept.',
      fileName: fileName,
      // "Reading the video", "Frame 12 of 72" (with namesFramePhase "Finding faces, frame 12 of 72"),
      // "Finishing the video"; read out at the first frame seen of each phase, then at most once a minute.
      progressText: function (job) {
        var text = webui.taskScreen.jobDetailText(job);
        var now = Date.now();
        var isFrame = /^Frame /.test(text);
        var phase = isFrame && config.namesFramePhase ? (job.phases || []).slice(-1)[0] || '' : '';
        if (phase) {
          text = phase + ', ' + text.charAt(0).toLowerCase() + text.slice(1);
        }
        if (isFrame && !job.cancel_requested && (announced.jobId !== job.id || announced.phase !== phase ||
            now - announced.ms >= ANNOUNCE_EVERY_MS)) {
          webui.announce(announced.jobId === job.id || phase ? text : words.doing + ': ' + text + '.');
          announced = { jobId: job.id, phase: phase, ms: now };
        }
        return text;
      },
      // The chosen video went to this job: it is no longer the choice's to delete or send again.
      onStarted: function (body) {
        var item = choice.chosen();
        if (item && item.upload && body && body.upload === item.upload.id) {
          item.isUploadUsed = true;
        }
      },
      // An upload the server lost is not named again: the next Start sends the file again.
      onRefused: function (body, error) {
        var item = choice.chosen();
        if (!item || !item.upload || body.upload !== item.upload.id) {
          return '';
        }
        var isLost = error.code === 'upload_unknown';
        if (isLost || item.isResent) {
          dropUpload(item);
        }
        return isLost ? 'The server no longer has this video. Press ' + words.submitLabel +
          ' to send it again.' : '';
      },
      stoppingText: 'Stopping… nothing of this video is kept.',
      readForm: function () {
        var background = backgroundChoice ? backgroundChoice.chosen().name : '';
        return Object.assign(background ? { background: background } : {}, extraFields.read());
      },
      writeForm: function (settings) {
        if (backgroundChoice && settings && settings.background) {
          backgroundChoice.select(settings.background);
        }
        extraFields.write(settings || {});
      },
      validate: function () {
        var item = choice.chosen();
        return item ? choice.reason() || chosenPart(item.upload).reason : 'Choose a video first.';
      },
      requestBody: function (settings) {
        // Read before the file is sent again; not part of the saved form, as it belongs to one video.
        var fields = Object.assign(chosenPart(choice.chosen().upload).fields, extraFields.read());
        if (config.hasBackgrounds && settings && settings.background) {
          fields.background = settings.background;
        }
        return choice.sourceBody().then(function (source) {
          return Object.assign(source, fields);
        });
      },
      settingsFromOutput: function (output) {
        var settings = output.settings || {};
        return config.hasBackgrounds && settings.background ? { background: settings.background } : {};
      },
      formFocus: function () {
        return choice.chosen() ? chooseOtherButton : chooseButton;
      },
      onDelete: onDelete,
      resultBodyId: prefix + '-result-body',
      recentListId: prefix + '-gallery',
      resultActionIds: { remove: prefix + '-delete' },
      focusAfterDoneId: prefix + '-player',
      renderResult: renderResult,
      renderItem: renderItem,
      resultName: resultName,
      thumbnailUrl: thumbnailUrl
    });

    // ------------------------------------------------------------ model and ffmpeg

    // The model's state reaches the picture mode (checkpoints.js); the video mode follows it.
    pictureScreen.addEventListener('webui:checkpoint', function (event) {
      var availability = event.detail;
      var entry = availability.entry;
      var state = screen.getAttribute('data-screen-state');
      if (entry && entry.limits) {
        entryLimits = entry.limits;
        limits = entry.limits.video || null;
        if (backgroundChoice) {
          backgroundChoice.renderColours(entry.limits.backgrounds);
        }
        choice.render();
      }
      var text = availability.state === 'ready' ? '' : availability.state === 'unusable' ? webui.checkpoints.unusableText(entry)
        : availability.state === 'downloading' ? words.submitLabel + ' turns on when the download finishes.'
          : 'Download the model first.';
      webui.setDisabledReason(submitButton, 'checkpoint', text || null);
      if (availability.state === 'unusable') {
        webui.setTextIfChanged(byId(prefix + '-error-title'), words.unusableTitle);
        webui.setTextIfChanged(byId(prefix + '-error-text'), text);
      }
      // missing and downloading show the moved checkpoint panel; a job's own states stay.
      if (!webui.JOB_OWNED_SCREEN_STATES[state] && state !== availability.state &&
          (availability.state !== 'ready' || state === 'missing' || state === 'downloading' || state === 'unusable')) {
        webui.setScreenState(screen, availability.state);
      }
      taskScreen.validate();
    });

    // Without ffmpeg, ffprobe or the H.264 encoder no video can be chosen; the sentence says why.
    webui.onSystem(function (system) {
      unavailableText = (system.ffmpeg && system.ffmpeg.video_unavailable_text) || '';
      seeThroughUnavailableText = (system.ffmpeg && system.ffmpeg.transparent_video_unavailable_text) || '';
      [chooseButton, chooseOtherButton].forEach(function (button) {
        webui.setDisabledReason(button, 'ffmpeg', unavailableText || null);
      });
    });

    webui.fileTargets[config.screenName + '/' + VIDEO_ROUTE] = {
      // A new choice would end the sending of the video before it.
      busyText: function () {
        var item = choice.chosen();
        return unavailableText || ((item && item.isReading) || choice.isUploading() ? WAIT_SENT_TEXT : '');
      },
      choose: choice.takeShown
    };

    byId(prefix + '-cancel-send').addEventListener('click', function () {
      if (sending) {
        sending.abort();
      }
      choice.clear();
      webui.announce('Sending stopped.');
      chooseButton.focus();
    });

    // A restarted server holds no upload of before: the next Start sends the file again.
    // One it received before this page noticed the restart stays.
    document.addEventListener('webui:server-restart', function () {
      var item = choice.chosen();
      if (item && item.uploadedMs < webui.system.started_ms) {
        item.isUploadDropped = true;
      }
    });

    // Leaving the page: the chosen video's upload goes too.
    window.addEventListener('pagehide', function () {
      dropUpload(choice.chosen(), true);
    });

    document.addEventListener('webui:route', function (event) {
      applyRoute(event.detail.screenName === config.screenName ? event.detail.subPath : []);
    });
    // The route may be here before the list of models, and a download or deletion can change the model.
    webui.checkpoints.subscribe(pinVideoModel);
    applyRoute(outerScreen.dataset.route ? outerScreen.dataset.route.split('/') : []);
  }

  webui.createVideoMode = createVideoMode;
})();
