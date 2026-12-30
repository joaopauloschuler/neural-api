/*
 * video-choice.js -- the video of a screen that sends it as soon as it is chosen, shared by the
 * Video modes (video-mode.js) and Add subtitles to a video (subtitle-video.js):
 * webui.createVideoChoice(config), a file choice (file-choice.js) that sends one MP4 or MOV video to
 * config.uploadPath, keeps the server's facts, and deletes an upload that no job took.
 * See docs/CLIENT.md "Video choice".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var WAIT_SENT_TEXT = 'Wait until the video has been sent.';
  // A replaced video's request may still hold the server's one video slot for a moment.
  var BUSY_RETRIES = 5;
  var BUSY_RETRY_MS = 1000;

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

  // POST of the video, again while the server still receives a replaced one.
  function sendVideo(uploadPath, file, signal, retriesLeft) {
    return webui.api.postFile(uploadPath, file, { timeoutMs: 0, signal: signal }).catch(function (error) {
      if (error && error.status === 429 && retriesLeft > 0 && !signal.aborted) {
        return new Promise(function (resolve) {
          window.setTimeout(resolve, BUSY_RETRY_MS);
        }).then(function () {
          return sendVideo(uploadPath, file, signal, retriesLeft - 1);
        });
      }
      throw error;
    });
  }

  // config: see docs/CLIENT.md "Video choice"; the ids are those of the file choice and <prefix>-cancel-send.
  function createVideoChoice(config) {
    var prefix = config.prefix;
    var chooseButton = byId(prefix + '-choose');
    var chooseOtherButton = byId(prefix + '-choose-other');
    var unavailableText = '';       // ffmpeg.video_unavailable_text of GET /api/system
    var sending = null;             // the AbortController of the video being sent

    // The item's fields: upload (the server's facts, sent once by its id) and uploadedMs (server clock), or problem.
    var choice = webui.createFileChoice({
      prefix: prefix,
      screen: config.screen,
      uploadPath: config.uploadPath,
      waitingButtons: config.waitingButtons,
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
        var bytesMax = config.uploadBytesMax();
        var problem = bytesMax && file.size > bytesMax ? 'This file is larger than ' + webui.formatBytes(bytesMax) +
          '. Choose a shorter video, or cut this one first.' : config.fileProblem ? config.fileProblem(file) : '';
        if (problem) {
          sending = null;
          return Promise.resolve({ problem: problem });
        }
        var controller = new window.AbortController();
        sending = controller;
        return sendVideo(config.uploadPath, file, controller.signal, BUSY_RETRIES).then(function (reply) {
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
        if (item.upload && config.onSent) {
          config.onSent(item.upload);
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
        return item.upload ? config.factsText(item.upload) : '';
      },
      chosenText: function (item) {
        return (item.name ? item.name + ': ' : '') + config.factsText(item.upload) + '.';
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
      onChange: config.onChange,
      focusAfterChoice: function () {
        var submitButton = byId(prefix + '-submit');
        return submitButton.disabled ? chooseOtherButton : submitButton;
      }
    });

    // Without ffmpeg, ffprobe or the H.264 encoder no video can be chosen; the sentence says why.
    webui.onSystem(function (system) {
      unavailableText = (system.ffmpeg && system.ffmpeg.video_unavailable_text) || '';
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

    return Object.assign(choice, {
      // Why another video cannot be chosen now, or ''; a new choice would end the sending of the video before it.
      busyText: function () {
        var item = choice.chosen();
        return unavailableText || ((item && item.isReading) || choice.isUploading() ? WAIT_SENT_TEXT : '');
      },
      // A video left behind is not kept on the server; a later Start sends the file again.
      leave: function () {
        var item = choice.chosen();
        if (item && !item.isReading) {
          dropUpload(item);
        }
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
        return isLost ? 'The server no longer has this video. Press ' + config.submitLabel +
          ' to send it again.' : '';
      }
    });
  }

  webui.createVideoChoice = createVideoChoice;
})();
