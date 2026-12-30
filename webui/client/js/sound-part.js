/*
 * sound-part.js -- the From and To boxes that mark a part of a sound, with their "Use player position" buttons
 * (webui.createSoundPart), shared by Transcribe and Cut a Sound. See docs/CLIENT.md "Sound part".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var lengthText = webui.soundFile.lengthText;

  // The seconds of "90", "1:30", "1:02:03" or "1:30.5" ("," works as "."); NaN for other text.
  function parseClock(text) {
    var match = /^(?:(?:(\d+):)?(\d+):)?(\d+(?:[.,]\d*)?|[.,]\d+)$/.exec(text);
    if (!match) {
      return NaN;
    }
    var minutes = Number(match[2] || 0);
    var seconds = Number(match[3].replace(',', '.'));
    return (match[2] && seconds >= 60) || (match[1] && minutes >= 60) ? NaN
      : Number(match[1] || 0) * 3600 + minutes * 60 + seconds;
  }

  // config: see docs/CLIENT.md "Sound part"; ids are <prefix>-start, -end, -start-player, -end-player.
  function createSoundPart(config) {
    var startBox = byId(config.prefix + '-start');
    var endBox = byId(config.prefix + '-end');
    var soundWord = config.soundWord;

    // The part from the start of a sound, at most secondsMax long.
    function preset(seconds, secondsMax) {
      startBox.value = '0:00';
      endBox.value = seconds > secondsMax ? webui.videoTimeText(secondsMax) : lengthText(seconds);
    }

    // The boxes' times in a sound of these seconds: {start, end, reason (why they mark no part, or ''),
    // invalidBox (the box the reason is about, or null)}.
    function range(seconds) {
      var startText = startBox.value.trim();
      var endText = endBox.value.trim();
      var times = { start: startText ? parseClock(startText) : 0, end: endText ? parseClock(endText) : seconds,
        reason: '', invalidBox: null };
      function refuse(box, reason) {
        times.invalidBox = box;
        times.reason = reason;
        return times;
      }
      if (isNaN(times.start)) {
        return refuse(startBox, 'From must be a time such as 90, 1:30 or 1:02:03, or empty for the ' + soundWord + '\'s start.');
      }
      if (isNaN(times.end)) {
        return refuse(endBox, 'To must be a time such as 90, 1:30 or 1:02:03, or empty for the ' + soundWord + '\'s end.');
      }
      if (times.start >= seconds) {
        return refuse(startBox, 'From must be before the end of the ' + soundWord + ' (' + webui.videoTimeText(seconds) + ').');
      }
      // The shown length is rounded up, so it is taken as the end.
      if (times.end > Math.ceil(seconds)) {
        return refuse(endBox, 'To is past the end of the ' + soundWord + ' (' + lengthText(seconds) + ').');
      }
      if (times.end <= times.start) {
        return refuse(endBox, 'Choose a To time later than From.');
      }
      times.end = Math.min(times.end, seconds);
      return times;
    }

    function markInvalid(invalidBox) {
      [startBox, endBox].forEach(function (box) {
        box.classList.toggle('is-invalid', box === invalidBox);
        box.setAttribute('aria-invalid', String(box === invalidBox));
      });
    }

    [startBox, endBox].forEach(function (box) {
      byId(box.id + '-player').addEventListener('click', function () {
        box.value = webui.videoTimeText(Math.round(config.position() * 10) / 10);
        config.onChange();
      });
    });

    return { startBox: startBox, endBox: endBox, preset: preset, range: range, markInvalid: markInvalid };
  }

  webui.createSoundPart = createSoundPart;
})();
