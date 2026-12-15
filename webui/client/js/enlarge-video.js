/*
 * enlarge-video.js -- the Video mode of the Image Enlarge screen (#enlarge/video):
 * one MP4 or MOV video, sent with POST /api/uploads/video as soon as it is chosen
 * (the server's facts come back: size, length, frames, sound), then
 * POST /api/upscale/video enlarges every frame with the Image Enlarge model.
 * Results: GET /api/outputs/video_upscale. The limits come from "limits.video"
 * of the upscale model in GET /api/checkpoints/<id>; the picture mode is
 * enlarge.js. This script also shows the mode the route asks for.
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

  var outerScreen = byId('enlarge-screen');
  var pictureScreen = byId('screen-enlarge');
  var screen = byId('screen-enlarge-video');
  var submitButton = byId('enlarge-video-submit');
  var chooseButton = byId('enlarge-video-choose');
  var chooseOtherButton = byId('enlarge-video-choose-other');
  var timeNote = byId('enlarge-video-time-note');
  var player = byId('enlarge-video-player');
  var limits = null;              // "limits.video" of the model
  var scale = 2;                  // "limits.scale" of the model
  var unavailableText = '';       // ffmpeg.video_unavailable_text of GET /api/system
  var taskScreen = null;
  var sending = null;             // the AbortController of the video being sent
  var announced = { jobId: null, ms: 0 };

  // ------------------------------------------------------------ the mode

  // The route's mode shows; both modes are hidden with the screen, so neither takes drops or pastes then.
  function applyRoute(subPath) {
    var isShown = !outerScreen.hidden;
    var isVideo = subPath[0] === VIDEO_ROUTE;
    pictureScreen.hidden = !isShown || isVideo;
    screen.hidden = !isShown || !isVideo;
    byId('enlarge-mode-picture').setAttribute('aria-current', isVideo ? 'false' : 'page');
    byId('enlarge-mode-video').setAttribute('aria-current', isVideo ? 'page' : 'false');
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

  function sizeText(width, height) {
    return width + ' × ' + height;
  }

  function frameRateText(value) {
    return (Math.round(value * 100) / 100) + ' frames a second';
  }

  // "320 × 240 · 0:03 · 72 frames at 24 frames a second · with sound · becomes 640 × 480".
  function factsText(upload) {
    return [sizeText(upload.width, upload.height), webui.taskScreen.clipDuration(upload.duration_seconds),
      upload.frame_count + ' frames at ' + frameRateText(upload.frame_rate_value),
      upload.has_audio ? 'with sound' : 'no sound',
      'becomes ' + sizeText(upload.width * scale, upload.height * scale)].join(' · ');
  }

  function showTimeNote(item) {
    var upload = item && !item.problem && item.upload;
    timeNote.hidden = !upload;
    if (upload) {
      webui.setTextIfChanged(timeNote, 'A video takes long: each of its ' + upload.frame_count +
        ' frames is enlarged as one picture of ' + sizeText(upload.width, upload.height) + ', so it takes about ' +
        upload.frame_count + ' times as long as Image Enlarge takes for one such picture.');
    }
  }

  // The item's fields: upload (the server's facts, sent once by its id) or problem.
  var choice = webui.createFileChoice({
    prefix: 'enlarge-video',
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
      byId('enlarge-video-cancel-send').hidden = !(item && item.isReading);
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

  // ------------------------------------------------------------ results

  var outputSource = webui.taskScreen.outputSource;

  function sourceName(output) {
    return outputSource(output).name || 'Video';
  }

  // "clip.mp4" -> "clip-enlarged.mp4".
  function fileName(output) {
    var source = outputSource(output);
    var base = source.name ? webui.taskScreen.baseName(source.name) : '';
    return (base ? base + '-enlarged' : 'enlarged-video-' + output.id) + '.mp4';
  }

  // "640 × 480 from 320 × 240 · 0:03 · 72 frames at 24 frames a second · sound kept · took 2 min (1.7 s a frame)".
  function resultDetailText(output) {
    var info = output.info || {};
    var parts = [];
    if (info.width) {
      parts.push(sizeText(info.width, info.height) + ' from ' + sizeText(info.input_width, info.input_height));
    }
    if (typeof info.duration_seconds === 'number') {
      parts.push(webui.taskScreen.clipDuration(info.duration_seconds));
    }
    if (info.frames) {
      parts.push(info.frames + ' frames at ' + frameRateText(info.frame_rate_value));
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

  function renderResult(output) {
    var isTooLargeToSave = (output.bytes || 0) > LARGEST_SAVED_BYTES;
    byId('enlarge-video-download').hidden = isTooLargeToSave;
    byId('enlarge-video-large-note').hidden = !isTooLargeToSave;
    webui.setTextIfChanged(byId('enlarge-video-large-note'), isTooLargeToSave ? 'This video is larger than 2 GB,' +
      ' which this program cannot send to the browser as one file to save. It plays here, and the file is in the' +
      ' data folder of this program: outputs/video_upscale/' + output.file : '');
    if (player.getAttribute('data-output-id') !== output.id) {
      player.setAttribute('data-output-id', output.id);
      player.poster = output.poster_url || '';
      player.src = output.url;
    }
    webui.setTextIfChanged(byId('enlarge-video-result-name'), sourceName(output));
    webui.setTextIfChanged(byId('enlarge-video-result-detail'), resultDetailText(output));
  }

  function renderItem(output) {
    var card = webui.cloneTemplate('tpl-video-card');
    var info = output.info || {};
    card.setAttribute('data-video-id', output.id);
    webui.field(card, 'thumbnail').src = output.poster_url || '';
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
    screen: 'enlarge-video',
    task: 'upscale',
    kind: 'video_upscale',
    endpoint: '/api/upscale/video',
    submitLabel: 'Enlarge video',
    failureTitle: 'The video was not enlarged.',
    doneAnnouncement: 'The enlarged video is ready.',
    deleteTitle: 'Delete this enlarged video?',
    deleteText: function (output) {
      var source = outputSource(output);
      return source.name ? 'The enlarged video of "' + webui.taskScreen.excerpt(source.name) +
        '" is deleted from this computer.' : 'This enlarged video is deleted from this computer.';
    },
    deletedAnnouncement: 'Video deleted.',
    deleteFailureTitle: 'The video was not deleted.',
    keptText: function (maxKept) {
      return 'This computer keeps your newest ' + maxKept + ' enlarged videos; older ones are deleted automatically.' +
        ' The videos you choose are not kept.';
    },
    fileName: fileName,
    // "Reading the video", "Frame 12 of 72", "Finishing the video"; read out at the
    // first frame, then at most once a minute (the end has its own announcement).
    progressText: function (job) {
      var text = webui.taskScreen.jobDetailText(job);
      var now = Date.now();
      if (/^Frame /.test(text) && !job.cancel_requested &&
          (announced.jobId !== job.id || now - announced.ms >= ANNOUNCE_EVERY_MS)) {
        webui.announce(announced.jobId === job.id ? text : 'Enlarging the video: ' + text + '.');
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
    stoppingText: 'Stopping… nothing of this video is kept.',
    readForm: function () {
      return {};
    },
    writeForm: function () {},
    validate: function () {
      return choice.chosen() ? choice.reason() : 'Choose a video first.';
    },
    requestBody: function () {
      return choice.sourceBody();
    },
    settingsFromOutput: function () {
      return {};
    },
    formFocus: function () {
      return choice.chosen() ? chooseOtherButton : chooseButton;
    },
    onDelete: onDelete,
    resultBodyId: 'enlarge-video-result-body',
    recentListId: 'enlarge-video-gallery',
    resultActionIds: { remove: 'enlarge-video-delete' },
    focusAfterDoneId: 'enlarge-video-player',
    renderResult: renderResult,
    renderItem: renderItem
  });

  // ------------------------------------------------------------ model and ffmpeg

  // The model's state reaches the picture mode (checkpoints.js); the video mode follows it.
  pictureScreen.addEventListener('webui:checkpoint', function (event) {
    var availability = event.detail;
    var entry = availability.entry;
    var state = screen.getAttribute('data-screen-state');
    if (entry && entry.limits) {
      limits = entry.limits.video || null;
      scale = entry.limits.scale || 2;
      choice.render();
    }
    var text = availability.state === 'ready' ? '' : availability.state === 'unusable' ? webui.checkpoints.unusableText(entry)
      : availability.state === 'downloading' ? 'Enlarge video turns on when the download finishes.'
        : 'Download the model first.';
    webui.setDisabledReason(submitButton, 'checkpoint', text || null);
    if (availability.state === 'unusable') {
      webui.setTextIfChanged(byId('enlarge-video-error-title'), 'Video Enlarge cannot run.');
      webui.setTextIfChanged(byId('enlarge-video-error-text'), text);
      if (!webui.JOB_OWNED_SCREEN_STATES[state]) {
        webui.setScreenState(screen, 'unusable');
      }
    } else if (state === 'unusable') {
      webui.setScreenState(screen, 'ready');
    }
    taskScreen.validate();
  });

  // Without ffmpeg, ffprobe or the H.264 encoder no video can be chosen; the sentence says why.
  webui.onSystem(function (system) {
    unavailableText = (system.ffmpeg && system.ffmpeg.video_unavailable_text) || '';
    [chooseButton, chooseOtherButton].forEach(function (button) {
      webui.setDisabledReason(button, 'ffmpeg', unavailableText || null);
    });
  });

  byId('enlarge-video-cancel-send').addEventListener('click', function () {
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
    applyRoute(event.detail.screenName === 'enlarge' ? event.detail.subPath : []);
  });
  applyRoute(outerScreen.dataset.route ? outerScreen.dataset.route.split('/') : []);
})();
