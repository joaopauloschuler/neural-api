/*
 * sound-file.js -- a sound file read in the page, shared by Transcribe and
 * Chat (webui.soundFile): decoded and resampled to 16 kHz, its channels
 * averaged, and written as the 16-bit mono WAV that POST /api/uploads/audio
 * takes. See docs/CLIENT.md "Sound file".
 */
(function () {
  'use strict';

  var webui = window.webui;

  var SAMPLE_RATE = 16000;
  var WAV_HEADER_BYTES = 44;
  var SHORTEST_SECONDS = 0.1;
  // A larger file is refused before it is decoded (the decode holds it all in memory).
  var FILE_BYTES_MAX = 1024 * 1024 * 1024;

  // Decodes a sound file to 16 kHz floats (decodeAudioData resamples to its context's rate);
  // a file above FILE_BYTES_MAX gives {isFileTooLarge: true} without being read.
  function decode(file) {
    if (file.size > FILE_BYTES_MAX) {
      return Promise.resolve({ isFileTooLarge: true });
    }
    return file.arrayBuffer().then(function (bytes) {
      return new window.OfflineAudioContext(1, 1, SAMPLE_RATE).decodeAudioData(bytes);
    });
  }

  // One channel: per sample the average of all channels.
  function monoSamples(audio) {
    var channelCount = audio.numberOfChannels;
    if (channelCount === 1) {
      return audio.getChannelData(0).slice();
    }
    var mono = new Float32Array(audio.length);
    for (var channelPos = 0; channelPos < channelCount; channelPos += 1) {
      var channel = audio.getChannelData(channelPos);
      for (var samplePos = 0; samplePos < mono.length; samplePos += 1) {
        mono[samplePos] += channel[samplePos];
      }
    }
    for (var meanPos = 0; meanPos < mono.length; meanPos += 1) {
      mono[meanPos] /= channelCount;
    }
    return mono;
  }

  // {isFileTooLarge, seconds, samples} of what decode gave; samples (mono floats) is null
  // for a sound longer than secondsMax (null: no limit known yet) or too large to read.
  function soundFields(decoded, secondsMax) {
    var isFileTooLarge = decoded.isFileTooLarge === true;
    var seconds = isFileTooLarge ? 0 : decoded.duration;
    var isOverLimit = secondsMax !== null && seconds > secondsMax;
    return {
      isFileTooLarge: isFileTooLarge,
      seconds: seconds,
      samples: isFileTooLarge || isOverLimit ? null : monoSamples(decoded)
    };
  }

  // A mono 16-bit PCM WAV file of 16 kHz samples, with the 44-byte header the server reads.
  function wavBlob(samples) {
    var dataBytes = samples.length * 2;
    var buffer = new ArrayBuffer(WAV_HEADER_BYTES + dataBytes);
    var view = new DataView(buffer);
    function writeAscii(bytePos, text) {
      for (var charPos = 0; charPos < text.length; charPos += 1) {
        view.setUint8(bytePos + charPos, text.charCodeAt(charPos));
      }
    }
    writeAscii(0, 'RIFF');
    view.setUint32(4, WAV_HEADER_BYTES - 8 + dataBytes, true);
    writeAscii(8, 'WAVE');
    writeAscii(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, SAMPLE_RATE, true);
    view.setUint32(28, SAMPLE_RATE * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeAscii(36, 'data');
    view.setUint32(40, dataBytes, true);
    for (var samplePos = 0; samplePos < samples.length; samplePos += 1) {
      var sample = Math.max(-1, Math.min(1, samples[samplePos]));
      view.setInt16(WAV_HEADER_BYTES + samplePos * 2, Math.round(sample * 32767), true);
    }
    return new Blob([buffer], { type: 'audio/wav' });
  }

  // "12:05", rounded up, so a length the limit refuses never reads as the limit.
  function lengthText(seconds) {
    return webui.formatClock(Math.ceil(seconds) * 1000);
  }

  webui.soundFile = {
    FILE_BYTES_MAX: FILE_BYTES_MAX,
    SHORTEST_SECONDS: SHORTEST_SECONDS,
    SAMPLE_RATE: SAMPLE_RATE,
    decode: decode,
    soundFields: soundFields,
    wavBlob: wavBlob,
    lengthText: lengthText,
    unreadableText: 'This sound file cannot be read by this browser. Choose another file.',
    tooShortText: 'This sound file holds no sound, or less than a tenth of a second. Choose another file.'
  };
})();
