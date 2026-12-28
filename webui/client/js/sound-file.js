/*
 * sound-file.js -- a sound file read in the page, shared by Transcribe, Chat and
 * the sound choice (webui.soundFile): decoded and written as the 16-bit WAV that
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

  // Where the header fields of a WAV or FLAC file are looked for.
  var HEADER_BYTES = 64 * 1024;
  // Of a file whose header tells no length: decoded for an estimate.
  var ESTIMATE_BYTES = 1024 * 1024;
  var ESTIMATE_RATE = 8000;
  // An MP4 file has its few top-level boxes before the one with the length.
  var MP4_BOXES_MAX = 100;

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

  function viewOf(file, firstByte, byteCount) {
    return file.slice(firstByte, firstByte + byteCount).arrayBuffer().then(function (bytes) {
      return new DataView(bytes);
    });
  }

  function hasAscii(view, bytePos, text) {
    return bytePos + text.length <= view.byteLength && Array.from(text).every(function (character, charPos) {
      return view.getUint8(bytePos + charPos) === character.charCodeAt(0);
    });
  }

  // NaN when the header leaves one of the two out.
  function secondsOf(units, unitsPerSecond) {
    return units > 0 && unitsPerSecond > 0 ? units / unitsPerSecond : NaN;
  }

  // {sampleRate, seconds} of the chunks of a WAV file (view: its start), 0 and NaN for what they do not tell.
  function wavFields(view, fileBytes) {
    var fields = { sampleRate: 0, seconds: NaN };
    var bytesPerSecond = 0;
    for (var chunkPos = 12; chunkPos + 8 <= view.byteLength;) {
      var chunkBytes = view.getUint32(chunkPos + 4, true);
      if (hasAscii(view, chunkPos, 'fmt ') && chunkPos + 20 <= view.byteLength) {
        fields.sampleRate = view.getUint32(chunkPos + 12, true);
        bytesPerSecond = view.getUint32(chunkPos + 16, true);
      } else if (hasAscii(view, chunkPos, 'data')) {
        // RF64 files and unfinished recordings give a size beyond the file, or 0.
        fields.seconds = secondsOf(Math.min(chunkBytes, fileBytes - chunkPos - 8), bytesPerSecond);
        break;
      }
      chunkPos += 8 + chunkBytes + chunkBytes % 2;
    }
    return fields;
  }

  // The length in the "mvhd" box of an MP4 or M4A file, NaN when it tells none (a fragmented file).
  async function mp4Seconds(file) {
    var boxPos = 0;
    for (var boxCount = 0; boxCount < MP4_BOXES_MAX; boxCount += 1) {
      var view = await viewOf(file, boxPos, 64);
      if (view.byteLength < 64) {
        break;
      }
      var hasLongSize = view.getUint32(0) === 1;
      var boxBytes = hasLongSize ? Number(view.getBigUint64(8)) : view.getUint32(0);
      var innerPos = hasLongSize ? 16 : 8;
      if (hasAscii(view, 4, 'moov')) {
        var isLongForm = view.getUint8(innerPos + 8) === 1;
        var units = isLongForm ? view.getUint32(innerPos + 36) : view.getUint32(innerPos + 24);
        return hasAscii(view, innerPos + 4, 'mvhd') && units !== 0xFFFFFFFF
          ? secondsOf(units, view.getUint32(innerPos + (isLongForm ? 28 : 20))) : NaN;
      }
      if (boxBytes < innerPos) {
        break;
      }
      boxPos += boxBytes;
    }
    return NaN;
  }

  // A promise of {sampleRate, seconds} as the file's header tells them, without decoding: sampleRate for WAV and
  // FLAC, else 0; seconds for WAV, FLAC and MP4, else NaN.
  async function headerFields(file) {
    var view = await viewOf(file, 0, HEADER_BYTES);
    if (hasAscii(view, 8, 'WAVE')) {
      return wavFields(view, file.size);
    }
    if (hasAscii(view, 0, 'fLaC') && view.byteLength >= 26) {
      // STREAMINFO, always the first block: 20 bits of rate, 8 of format, 36 of sample count.
      var sampleRate = view.getUint32(18) >>> 12;
      var sampleCount = (view.getUint8(21) & 15) * 0x100000000 + view.getUint32(22);
      return { sampleRate: sampleRate, seconds: secondsOf(sampleCount, sampleRate) };
    }
    return { sampleRate: 0, seconds: hasAscii(view, 4, 'ftyp') ? await mp4Seconds(file) : NaN };
  }

  // A promise of the file's length as its first ESTIMATE_BYTES suggest it (after the ID3 tag of an MP3 file);
  // NaN for a file not longer than that, or one whose start the browser cannot decode alone.
  async function estimatedSeconds(file) {
    var tag = await viewOf(file, 0, 10);
    var soundPos = hasAscii(tag, 0, 'ID3') && tag.byteLength === 10 ? 10 + tag.getUint8(6) * 0x200000 +
      tag.getUint8(7) * 0x4000 + tag.getUint8(8) * 0x80 + tag.getUint8(9) : 0;
    var soundBytes = file.size - soundPos;
    if (soundBytes <= ESTIMATE_BYTES) {
      return NaN;
    }
    return decode(file.slice(soundPos, soundPos + ESTIMATE_BYTES), ESTIMATE_RATE).then(function (audio) {
      return audio.duration * soundBytes / ESTIMATE_BYTES;
    }, function () {
      return NaN;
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

  // How far, in dB, the sound must be turned down so that no sample is above full scale; 0 when it fits.
  function levelAboveFullScaleDb(channels) {
    var peak = 1;
    channels.forEach(function (channel) {
      for (var samplePos = 0; samplePos < channel.length; samplePos += 1) {
        peak = Math.max(peak, Math.abs(channel[samplePos]) || 0);
      }
    });
    return 20 * Math.log10(peak);
  }

  // wavFile of channels turned down by levelDb.
  function wavFileBelow(channels, sampleRate, levelDb) {
    return wavFile(channels, sampleRate, Math.pow(10, -levelDb / 20));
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

  // "−18.3", never "−0.0".
  function decibelText(value) {
    return value.toFixed(1).replace(/^-0\.0$/, '0.0').replace('-', '−');
  }

  // For the info of a result that the server turned down; '' when it did not.
  function turnedDownText(info) {
    var turnedDown = decibelText(info.turned_down_db);
    return Number(turnedDown) > 0 ? 'Everything was made ' + turnedDown + ' dB quieter, so that no peak goes over −1 dBTP.' : '';
  }

  webui.soundFile = {
    FILE_BYTES_MAX: FILE_BYTES_MAX,
    SHORTEST_SECONDS: SHORTEST_SECONDS,
    SAMPLE_RATE: SAMPLE_RATE,
    decode: decode,
    headerFields: headerFields,
    estimatedSeconds: estimatedSeconds,
    wavFile: wavFile,
    wavFileBelow: wavFileBelow,
    levelAboveFullScaleDb: levelAboveFullScaleDb,
    soundFields: soundFields,
    wavBlob: wavBlob,
    lengthText: lengthText,
    decibelText: decibelText,
    turnedDownText: turnedDownText,
    unreadableText: 'This sound file cannot be read by this browser. Choose another file.',
    tooShortText: 'This sound file holds no sound, or less than a tenth of a second. Choose another file.'
  };
})();
