/*
 * sound-record.js -- one recording from the microphone at a time, handed over
 * as a File (webui.createSoundRecorder); it draws nothing. Every way out
 * releases the microphone. See docs/CLIENT.md "Sound recorder".
 */
(function () {
  'use strict';

  var webui = window.webui;

  var CHUNK_MS = 1000;
  var TICK_MS = 250;
  // The automatic stop comes this long before the limit, so the recording always fits.
  var STOP_EARLY_MS = 2000;

  var TEXTS = {
    insecure: 'The browser allows recording only over HTTPS or at http://127.0.0.1 on the server\'s own computer.',
    unsupported: 'This browser cannot record sound.',
    noLimit: 'Choose a transcription model first.',
    refused: 'The browser did not allow the microphone. Allow it in the site settings, then try again.',
    noDevice: 'No microphone was found. Connect one, then try again.',
    busy: 'The microphone could not be used. Another program may be using it.',
    limitReached: 'The recording reached the longest length and was stopped.',
    interrupted: 'The microphone stopped. The recording holds the sound up to then.'
  };

  var TEXT_OF_ERROR = {
    NotAllowedError: TEXTS.refused,
    SecurityError: TEXTS.refused,
    NotFoundError: TEXTS.noDevice,
    NotSupportedError: TEXTS.unsupported
  };

  function stopTracks(stream) {
    stream.getTracks().forEach(function (track) {
      track.stop();
    });
  }

  // "Recording 2026-12-23 14.05.webm", in local time; no colon, which Windows refuses in a name.
  function recordingName(date, mimeType) {
    function twoDigits(value) {
      return String(value).padStart(2, '0');
    }
    var extension = /mp4/.test(mimeType) ? 'm4a' : /ogg/.test(mimeType) ? 'ogg' : 'webm';
    return 'Recording ' + [date.getFullYear(), twoDigits(date.getMonth() + 1), twoDigits(date.getDate())].join('-') +
      ' ' + twoDigits(date.getHours()) + '.' + twoDigits(date.getMinutes()) + '.' + extension;
  }

  // config: secondsMax() (null while unknown), onChange() after each change of state(),
  // elapsedMs() or note(), onFile(file) once a recording ended and state() is idle again.
  function createSoundRecorder(config) {
    // {state, stream, recorder, chunks, startDate, startedMs, timer, note}; a late event of
    // an attempt that is no longer the current one is dropped.
    var current = null;
    var note = '';

    function release(attempt) {
      window.clearInterval(attempt.timer);
      if (attempt.stream) {
        stopTracks(attempt.stream);
      }
    }

    // Ends the attempt without a file; text: the sentence to show, '' for a Cancel.
    function drop(attempt, text) {
      current = null;
      release(attempt);
      note = text;
      config.onChange();
    }

    // The recorder's "stop" event hands the file over.
    function finish(attempt, text) {
      if (attempt.state !== 'recording') {
        return;
      }
      attempt.state = 'stopping';
      attempt.note = text;
      if (attempt.recorder.state !== 'inactive') {
        attempt.recorder.stop();
      }
      release(attempt);
    }

    function handOver(attempt) {
      var mimeType = attempt.recorder.mimeType || (attempt.chunks[0] && attempt.chunks[0].type) || 'audio/webm';
      var file = new window.File(attempt.chunks, recordingName(attempt.startDate, mimeType), { type: mimeType });
      if (file.size === 0) {
        drop(attempt, attempt.note === TEXTS.interrupted ? TEXTS.busy : webui.soundFile.tooShortText);
        return;
      }
      drop(attempt, attempt.note);
      config.onFile(file);
    }

    function elapsedMs() {
      return current && current.startedMs ? window.performance.now() - current.startedMs : 0;
    }

    function checkLength(attempt) {
      if (attempt === current && attempt.state === 'recording' &&
          elapsedMs() >= config.secondsMax() * 1000 - STOP_EARLY_MS) {
        finish(attempt, TEXTS.limitReached);
      }
    }

    function record(attempt, stream) {
      attempt.stream = stream;
      var recorder = new window.MediaRecorder(stream);
      attempt.recorder = recorder;
      // Checked here too: the timer of a background tab can come late.
      recorder.addEventListener('dataavailable', function (event) {
        if (event.data.size > 0) {
          attempt.chunks.push(event.data);
        }
        checkLength(attempt);
      });
      recorder.addEventListener('error', function (event) {
        window.console.error('Sound recorder: the recording failed', event.error);
        finish(attempt, TEXTS.interrupted);
      });
      recorder.addEventListener('stop', function () {
        if (attempt === current) {
          finish(attempt, TEXTS.interrupted);
          handOver(attempt);
        }
      });
      stream.getTracks().forEach(function (track) {
        track.addEventListener('ended', function () {
          finish(attempt, TEXTS.interrupted);
        });
      });
      recorder.start(CHUNK_MS);
      attempt.state = 'recording';
      attempt.startDate = new Date();
      attempt.startedMs = window.performance.now();
      attempt.timer = window.setInterval(function () {
        checkLength(attempt);
        config.onChange();
      }, TICK_MS);
      config.onChange();
    }

    function blockedText() {
      if (!window.isSecureContext) {
        return TEXTS.insecure;
      }
      if (!window.navigator.mediaDevices || !window.navigator.mediaDevices.getUserMedia || !window.MediaRecorder) {
        return TEXTS.unsupported;
      }
      return config.secondsMax() === null ? TEXTS.noLimit : '';
    }

    function start() {
      if (current) {
        return;
      }
      note = blockedText();
      if (note) {
        config.onChange();
        return;
      }
      var attempt = { state: 'asking', stream: null, recorder: null, chunks: [], startedMs: 0, timer: null, note: '' };
      current = attempt;
      config.onChange();
      window.navigator.mediaDevices.getUserMedia({ audio: true }).then(function (stream) {
        // Allowed only after Cancel or after leaving: nobody records, so the microphone goes off.
        if (attempt !== current) {
          stopTracks(stream);
          return;
        }
        record(attempt, stream);
      }).catch(function (error) {
        window.console.error('Sound recorder: the microphone could not be used', error);
        if (attempt === current) {
          drop(attempt, TEXT_OF_ERROR[error.name] || TEXTS.busy);
        }
      });
    }

    function cancel() {
      var attempt = current;
      if (!attempt) {
        return;
      }
      drop(attempt, '');
      if (attempt.recorder && attempt.recorder.state !== 'inactive') {
        attempt.recorder.stop();
      }
    }

    // Keeps what was recorded; while the browser still asks there is nothing to keep.
    function stop() {
      if (current && current.state === 'asking') {
        cancel();
      } else if (current) {
        finish(current, '');
      }
    }

    window.addEventListener('pagehide', stop);

    return {
      start: start,
      stop: stop,
      cancel: cancel,
      elapsedMs: elapsedMs,
      // 'idle', 'asking', 'recording' or 'stopping' (until the browser hands over the last sound).
      state: function () {
        return current ? current.state : 'idle';
      },
      note: function () {
        return note;
      },
      clearNote: function () {
        note = '';
        config.onChange();
      }
    };
  }

  webui.createSoundRecorder = createSoundRecorder;
})();
