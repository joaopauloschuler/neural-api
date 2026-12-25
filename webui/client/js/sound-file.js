/*
 * sound-file.js -- a sound file read in the page, shared by Transcribe, Chat and
 * Check a Sound (webui.soundFile): decoded and written as the 16-bit WAV that
 * POST /api/uploads/audio takes; for Transcribe and Chat at 16 kHz, its channels
 * averaged. See docs/CLIENT.md "Sound file".
 */
(function () {
  'use strict';

  var webui = window.webui;

  var SAMPLE_RATE = 16000;
  var WAV_HEADER_BYTES = 44;
  var SHORTEST_SECONDS = 0.1;
  // A larger file is refused before it is decoded (the decode holds it all in memory).
  var FILE_BYTES_MAX = 1024 * 1024 * 1024;

  // A file whose header the browser does not read in this time is decoded without its length.
  var HEADER_WAIT_MS = 5000;
  // Where the sample rate of a WAV or FLAC file is looked for.
  var HEADER_BYTES = 64 * 1024;

  // Decodes a sound file to floats at sampleRate, default 16 kHz (decodeAudioData resamples to its context's
  // rate); a file above FILE_BYTES_MAX gives {isFileTooLarge: true} without being read.
  function decode(file, sampleRate) {
    if (file.size > FILE_BYTES_MAX) {
      return Promise.resolve({ isFileTooLarge: true });
    }
    return file.arrayBuffer().then(function (bytes) {
      return new window.OfflineAudioContext(1, 1, sampleRate || SAMPLE_RATE).decodeAudioData(bytes);
    });
  }

  // A promise of the length the file's header tells, without decoding the sound; NaN when it tells none.
  function headerSeconds(file) {
    var url = window.URL.createObjectURL(file);
    var audio = new window.Audio();
    return new Promise(function (resolve) {
      audio.addEventListener('loadedmetadata', function () {
        resolve(Number.isFinite(audio.duration) ? audio.duration : NaN);
      });
      audio.addEventListener('error', function () {
        resolve(NaN);
      });
      window.setTimeout(resolve, HEADER_WAIT_MS, NaN);
      audio.preload = 'metadata';
      audio.src = url;
    }).finally(function () {
      audio.removeAttribute('src');
      audio.load();
      window.URL.revokeObjectURL(url);
    });
  }

  // A promise of the samples per second in the header of a WAV or FLAC file; 0 for another file.
  function headerRate(file) {
    return file.slice(0, HEADER_BYTES).arrayBuffer().then(function (bytes) {
      var view = new DataView(bytes);
      function hasAscii(bytePos, text) {
        return Array.from(text).every(function (character, charPos) {
          return view.getUint8(bytePos + charPos) === character.charCodeAt(0);
        });
      }
      if (bytes.byteLength < WAV_HEADER_BYTES) {
        return 0;
      }
      if (hasAscii(0, 'fLaC')) {
        return view.getUint32(18) >>> 12; // STREAMINFO, always the first block
      }
      if (hasAscii(8, 'WAVE')) {
        for (var chunkPos = 12; chunkPos + 16 <= bytes.byteLength;) {
          if (hasAscii(chunkPos, 'fmt ')) {
            return view.getUint32(chunkPos + 12, true);
          }
          var chunkBytes = view.getUint32(chunkPos + 4, true);
          chunkPos += 8 + chunkBytes + chunkBytes % 2;
        }
      }
      return 0;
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

  // A 16-bit PCM WAV file with the 44-byte header the server reads. channels: one Float32Array each, of equal
  // length; gain multiplies every sample.
  function wavFile(channels, sampleRate, gain) {
    var frameBytes = channels.length * 2;
    var dataBytes = channels[0].length * frameBytes;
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
    view.setUint16(22, channels.length, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * frameBytes, true);
    view.setUint16(32, frameBytes, true);
    view.setUint16(34, 16, true);
    writeAscii(36, 'data');
    view.setUint32(40, dataBytes, true);
    channels.forEach(function (samples, channelPos) {
      for (var samplePos = 0; samplePos < samples.length; samplePos += 1) {
        var sample = Math.max(-1, Math.min(1, samples[samplePos] * gain));
        view.setInt16(WAV_HEADER_BYTES + samplePos * frameBytes + channelPos * 2, Math.round(sample * 32767), true);
      }
    });
    return new Blob([buffer], { type: 'audio/wav' });
  }

  // The WAV file of Transcribe and Chat: mono 16 kHz samples.
  function wavBlob(samples) {
    return wavFile([samples], SAMPLE_RATE, 1);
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
    headerSeconds: headerSeconds,
    headerRate: headerRate,
    wavFile: wavFile,
    soundFields: soundFields,
    wavBlob: wavBlob,
    lengthText: lengthText,
    unreadableText: 'This sound file cannot be read by this browser. Choose another file.',
    tooShortText: 'This sound file holds no sound, or less than a tenth of a second. Choose another file.'
  };
})();
