/*
 * video-mode.js -- the Video mode of a screen with a Picture / Video switch
 * (#enlarge/video, #cutout/video): webui.createVideoMode(config). One MP4 or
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
  // A replaced video's request may still hold the server's one video slot for a moment.
  var BUSY_RETRIES = 5;
  var BUSY_RETRY_MS = 1000;
  var ANNOUNCE_EVERY_MS = 60 * 1000;
  // fcl-web's Content-Length is 32 bits: /files/ cannot send a larger file whole.
  var LARGEST_SAVED_BYTES = 2147483647;

  function sizeText(width, height) {
    return width + ' × ' + height;
  }

  function frameRateText(value) {
    return (Math.round(value * 100) / 100) + ' frames a second';
  }

  // "Green" for "green".
  function capitalized(text) {
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  // config: screenName, prefix, task, kind, endpoint, resultSize(upload, limits), hasBackgrounds
  // (Cut Out's colours and WebM), panelId (moved in from the picture mode) and words (docs/CLIENT.md).
  function createVideoMode(config) {
    var words = config.words;
    var prefix = config.prefix;
    var outerScreen = byId(config.screenName + '-screen');
    var pictureScreen = byId('screen-' + config.screenName);
    var screen = byId('screen-' + prefix);
    var submitButton = byId(prefix + '-submit');
    var chooseButton = byId(prefix + '-choose');
    var chooseOtherButton = byId(prefix + '-choose-other');
    var timeNote = byId(prefix + '-time-note');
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
    var announced = { jobId: null, ms: 0 };
    var background = '';            // the chosen background colour's name

    // ------------------------------------------------------------ the mode

    // The route's mode shows; both modes are hidden with the screen, so neither takes drops or pastes then.
    function applyRoute(subPath) {
      var isShown = !outerScreen.hidden;
      var isVideo = subPath[0] === VIDEO_ROUTE;
      pictureScreen.hidden = !isShown || isVideo;
      screen.hidden = !isShown || !isVideo;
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
        upload.frame_count + ' frames at ' + frameRateText(upload.frame_rate_value),
        upload.has_audio ? 'with sound' : 'no sound'];
      var resultSize = config.resultSize(upload, entryLimits);
      if (resultSize) {
        parts.push('becomes ' + sizeText(resultSize.width, resultSize.height));
      }
      return parts.join(' · ');
    }

    function showTimeNote(item) {
      var upload = item && !item.problem && item.upload;
      timeNote.hidden = !upload;
      if (upload) {
        webui.setTextIfChanged(timeNote, 'A video takes long: each of its ' + upload.frame_count +
          ' frames is ' + words.done + ' as one picture of ' + sizeText(upload.width, upload.height) +
          ', so it takes about ' + upload.frame_count + ' times as long as ' + words.taker +
          ' takes for one such picture.');
      }
    }

    // The item's fields: upload (the server's facts, sent once by its id) or problem.
    var choice = webui.createFileChoice({
      prefix: prefix,
      screen: screen,
      uploadPath: UPLOAD_PATH,
      words: {
        waitRead: 'Wait until the video has been sent.',
        reading: 'Sending the video…',
        waitSent: 'Wait until the video has been sent.',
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
          return { upload: reply.upload };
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
        item.problem = details.problem || '';
        item.isUploadUsed = false;
        item.isUploadDropped = false;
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
      onUploaded: function (item, upload) {
        if (choice.chosen() !== item) {
          deleteUpload(upload.id, false);
          return;
        }
        item.upload = upload;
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
        showTimeNote(choice && choice.chosen());
        if (taskScreen) {
          taskScreen.validate();
        }
      },
      focusAfterChoice: function () {
        return submitButton.disabled ? chooseOtherButton : submitButton;
      }
    });

    // ------------------------------------------------------------ background colour (Cut Out)

    // One radio button with its swatch per colour of "limits.backgrounds"; the one saved
    // before (writeForm), else the first, is chosen.
    function renderBackgrounds(backgrounds) {
      var list = byId(prefix + '-background-list');
      if (!config.hasBackgrounds || !backgrounds || !backgrounds.length || list.childElementCount) {
        return;
      }
      var isKnown = backgrounds.some(function (item) {
        return item.name === background;
      });
      if (!isKnown) {
        background = backgrounds[0].name;
      }
      backgrounds.forEach(function (item) {
        var label = document.createElement('label');
        var input = document.createElement('input');
        var swatch = document.createElement('span');
        label.className = 'background-choice-item';
        input.type = 'radio';
        input.name = prefix + '-background';
        input.value = item.name;
        input.checked = item.name === background;
        swatch.className = 'background-swatch';
        swatch.setAttribute('aria-hidden', 'true');
        swatch.style.backgroundColor = item.color;
        label.appendChild(input);
        label.appendChild(swatch);
        label.appendChild(document.createTextNode(capitalized(item.name)));
        list.appendChild(label);
      });
      byId(prefix + '-backgrounds').hidden = false;
    }

    // Before the colours arrive, the name waits for renderBackgrounds.
    function selectBackground(name) {
      var inputs = byId(prefix + '-background-list').querySelectorAll('input');
      var isKnown = !inputs.length;
      Array.prototype.forEach.call(inputs, function (input) {
        input.checked = input.value === name;
        isKnown = isKnown || input.checked;
      });
      if (isKnown) {
        background = name;
      }
    }

    // ------------------------------------------------------------ results

    var outputSource = webui.taskScreen.outputSource;

    function sourceName(output) {
      return outputSource(output).name || 'Video';
    }

    // "clip.mp4" -> "clip-enlarged.mp4"; Extension: '.mp4' or '.webm'.
    function fileName(output, extension) {
      var source = outputSource(output);
      var base = source.name ? webui.taskScreen.baseName(source.name) : '';
      return (base ? base + '-' + words.fileSuffix : words.fileSuffix + '-video-' + output.id) + (extension || '.mp4');
    }

    // "640 × 480 from 320 × 240 · 0:03 · 72 frames at 24 frames a second · over green · sound kept · took 2 min (1.7 s a frame)".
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
      if (info.frames) {
        parts.push(info.frames + ' frames at ' + frameRateText(info.frame_rate_value));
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
      return parts.join(' · ');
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
      webui.setTextIfChanged(byId(prefix + '-result-name'), sourceName(output));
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
        name: sourceName(output),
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
      failureTitle: 'The video was not ' + words.done + '.',
      doneAnnouncement: 'The ' + words.noun + ' is ready.',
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
      // "Reading the video", "Frame 12 of 72", "Finishing the video"; read out at the
      // first frame, then at most once a minute (the end has its own announcement).
      progressText: function (job) {
        var text = webui.taskScreen.jobDetailText(job);
        var now = Date.now();
        if (/^Frame /.test(text) && !job.cancel_requested &&
            (announced.jobId !== job.id || now - announced.ms >= ANNOUNCE_EVERY_MS)) {
          webui.announce(announced.jobId === job.id ? text : words.doing + ': ' + text + '.');
          announced = { jobId: job.id, ms: now };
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
      onRefused: function (body) {
        var item = choice.chosen();
        if (item && item.isResent && item.upload && body.upload === item.upload.id) {
          dropUpload(item);
        }
      },
      stoppingText: 'Stopping… nothing of this video is kept.',
      readForm: function () {
        return config.hasBackgrounds && background ? { background: background } : {};
      },
      writeForm: function (settings) {
        if (config.hasBackgrounds && settings && settings.background) {
          selectBackground(settings.background);
        }
      },
      validate: function () {
        return choice.chosen() ? choice.reason() : 'Choose a video first.';
      },
      requestBody: function (settings) {
        var body = choice.sourceBody();
        return config.hasBackgrounds && settings && settings.background ? body.then(function (source) {
          source.background = settings.background;
          return source;
        }) : body;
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
      resultName: sourceName,
      thumbnailUrl: thumbnailUrl
    });

    if (config.hasBackgrounds) {
      byId(prefix + '-background-list').addEventListener('change', function (event) {
        if (event.target.name === prefix + '-background') {
          background = event.target.value;
        }
      });
    }

    // ------------------------------------------------------------ model and ffmpeg

    // The model's state reaches the picture mode (checkpoints.js); the video mode follows it.
    pictureScreen.addEventListener('webui:checkpoint', function (event) {
      var availability = event.detail;
      var entry = availability.entry;
      var state = screen.getAttribute('data-screen-state');
      if (entry && entry.limits) {
        entryLimits = entry.limits;
        limits = entry.limits.video || null;
        renderBackgrounds(entry.limits.backgrounds);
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

    byId(prefix + '-cancel-send').addEventListener('click', function () {
      if (sending) {
        sending.abort();
      }
      choice.clear();
      webui.announce('Sending stopped.');
      chooseButton.focus();
    });

    // Leaving the page: the chosen video's upload goes too.
    window.addEventListener('pagehide', function () {
      dropUpload(choice.chosen(), true);
    });

    document.addEventListener('webui:route', function (event) {
      applyRoute(event.detail.screenName === config.screenName ? event.detail.subPath : []);
    });
    applyRoute(outerScreen.dataset.route ? outerScreen.dataset.route.split('/') : []);
  }

  webui.createVideoMode = createVideoMode;
})();
