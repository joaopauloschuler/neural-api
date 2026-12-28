/*
 * subtitle-cues.js -- the lines and times of a subtitle file, the server's or the user's, and the links that
 * save it (webui.subtitleCues), shared by Speak, Transcribe and Translate. See docs/CLIENT.md "Subtitle cues".
 */
(function () {
  'use strict';

  var webui = window.webui;

  // The cues {startSeconds, text} of a VTT file as this server writes it (docs/API.md "Subtitles"),
  // offsetSeconds later than in the file.
  function parseCues(vtt, offsetSeconds) {
    var cues = [];
    vtt.split(/\n{2,}/).forEach(function (block) {
      var match = /^(\d+):(\d\d):(\d\d\.\d{3}) --> .*\n([^]+)$/.exec(block);
      if (match) {
        cues.push({
          startSeconds: offsetSeconds + Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]),
          text: match[4].trimEnd().replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&')
        });
      }
    });
    if (cues.length === 0) {
      throw new Error('The subtitle file holds no cues.');
    }
    return cues;
  }

  // "00:01:02,500 --> 00:01:04,000" with the hours and milliseconds optional and settings after it.
  var TIMES_LINE = /^\s*(?:(\d+):)?(\d+):(\d+)(?:[.,](\d+))?\s*-->\s*(?:(\d+):)?(\d+):(\d+)(?:[.,](\d+))?(?:\s.*)?$/;
  // A times line that TIMES_LINE cannot read: its cue is left out, not added to the text above.
  var BROKEN_TIMES_LINE = /^\s*-?\d+:.*-->/;
  var VTT_BLOCK = /^(?:NOTE|STYLE|REGION)(?:\s|$)/;
  var MAX_MS = 100 * 3600 * 1000 - 1; // the server takes no later time
  // The tags of SRT and VTT with their classes, names and attributes, times inside a line, and "{\an8}".
  var MARKUP = /<\/?(?:[bisu]|em|strong|ruby|rt)(?:\.[^\s<>]*)?\s*\/?>|<\/?(?:[cv]|lang|font|span)(?:[.\s][^<>]*)?>|<(?:\d+:)+\d+[.,]\d+>|\{\\[^{}]*\}/gi;
  var ENTITIES = new Map([['amp', '&'], ['lt', '<'], ['gt', '>'], ['quot', '"'], ['apos', "'"],
    ['nbsp', '\u00a0'], ['lrm', '\u200e'], ['rlm', '\u200f']]);

  // The time of the four groups of a times line, ".5" being half a second; NaN when the server would refuse it.
  function millisecondsOf(hours, minutes, seconds, fraction) {
    var ms = ((Number(hours || 0) * 60 + Number(minutes)) * 60 + Number(seconds)) * 1000 +
      Number((fraction || '').padEnd(3, '0').slice(0, 3));
    return ms <= MAX_MS ? ms : NaN;
  }

  function decodeEntity(entity, name) {
    var code = !name.startsWith('#') ? NaN : /^#x/i.test(name) ? parseInt(name.slice(2), 16) : Number(name.slice(1));
    if (code > 0 && code <= 0x10FFFF && !(code >= 0xD800 && code <= 0xDFFF)) {
      return String.fromCodePoint(code);
    }
    return ENTITIES.get(name) || entity;
  }

  // The lines of a cue as one line of plain text; '' when nothing of it can be seen.
  function plainText(lines) {
    var text = lines.join(' ').replace(/<br\s*\/?>/gi, ' ').replace(MARKUP, '')
      .replace(/&(#\d+|#x[\da-f]+|\w+);/gi, decodeEntity)
      .replace(/[\x00-\x20\x7f\x85\u2028\u2029]+/g, ' ').trim();
    return /[^\s\p{Cc}\p{Cf}]/u.test(text) ? text : '';
  }

  // The lines of the text between two times lines, without the number or name of the next cue. number: that of the
  // cue of this text, NaN without one. Returns {textLines, nextNumber}.
  function splitText(between, isVtt, number) {
    var lines = between.slice();
    var nextNumber = NaN;
    var lastPos = lines.length - 1;
    while (lastPos >= 0 && lines[lastPos].trim() === '') {
      lastPos--;
    }
    var last = lastPos >= 0 ? lines[lastPos].trim() : '';
    var isAdjacent = lastPos >= 0 && lastPos === lines.length - 1;
    var isAfterGap = lastPos > 0 && lines[lastPos - 1].trim() === '';
    // A line of digits can also be the text of a cue without a number.
    if (/^\d+$/.test(last) && (isAdjacent ? isAfterGap || !isNaN(number) : isAfterGap && Number(last) === number + 1)) {
      nextNumber = Number(last);
      lines.length = lastPos;
    } else if (isVtt && isAdjacent && isAfterGap) {
      lines.length = lastPos;
    }
    if (isVtt) {
      lines = firstVttBlock(lines);
    }
    return { textLines: lines, nextNumber: nextNumber };
  }

  // In VTT an empty line ends the text, one of spaces does not; notes and styles are skipped when it has not begun.
  function firstVttBlock(lines) {
    var isSkipping = false;
    var block = [];
    for (var linePos = 0; linePos < lines.length; linePos++) {
      if (lines[linePos] === '') {
        if (block.length > 0) {
          break;
        }
        isSkipping = false;
      } else if (isSkipping || (linePos > 0 && block.length === 0 && VTT_BLOCK.test(lines[linePos]))) {
        isSkipping = true;
      } else {
        block.push(lines[linePos]);
      }
    }
    return block;
  }

  // The cues of the text of an SRT or VTT file of any program: {cues: [{start_ms, end_ms, text}] sorted by start,
  // leftOutCount: those without text or duration}. Each cue starts at its times line, whatever the empty lines say.
  function parseFile(text) {
    var isVtt = /^\uFEFF?WEBVTT(?:\s|$)/.test(text);
    // The empty line at the end keeps a last text of digits from being a number.
    var lines = text.replace(/^\uFEFF/, '').split(/\r\n|\r|\n/).concat('');
    var cues = [];
    var leftOutCount = 0;
    var timesPos = [];
    lines.forEach(function (line, linePos) {
      if (TIMES_LINE.test(line) || BROKEN_TIMES_LINE.test(line)) {
        timesPos.push(linePos);
      }
    });
    // The number of the first cue is the last line before its times.
    var lastHeadLine = lines.slice(0, timesPos[0]).join('\n').trim().split('\n').pop();
    var number = /^\d+$/.test(lastHeadLine) ? Number(lastHeadLine) : NaN;
    timesPos.forEach(function (linePos, cuePos) {
      var split = splitText(lines.slice(linePos + 1, timesPos[cuePos + 1]), isVtt, number);
      var match = TIMES_LINE.exec(lines[linePos]) || [];
      var cue = { start_ms: millisecondsOf(match[1], match[2], match[3], match[4]),
        end_ms: millisecondsOf(match[5], match[6], match[7], match[8]), text: plainText(split.textLines) };
      number = split.nextNumber;
      if (cue.text && cue.end_ms > cue.start_ms) {
        cues.push(cue);
      } else {
        leftOutCount++;
      }
    });
    cues.sort(function (cue, other) { return cue.start_ms - other.start_ms; });
    return { cues: cues, leftOutCount: leftOutCount };
  }

  // The line "0:12 text" of a cue: a button that calls onPlay(cue), plain without onPlay.
  function cueLine(cue, onPlay) {
    var line = document.createElement(onPlay ? 'button' : 'div');
    var time = document.createElement('span');
    var text = document.createElement('span');
    line.className = 'transcript-cue';
    time.className = 'transcript-cue-time';
    time.textContent = webui.formatClock(cue.startSeconds * 1000);
    text.textContent = cue.text;
    line.append(time, ' ', text);
    if (onPlay) {
      line.type = 'button';
      line.title = 'Play from ' + time.textContent;
      line.addEventListener('click', function () {
        onPlay(cue);
      });
    }
    return line;
  }

  // Sets the links #<screen>-save-srt and -vtt to the subtitle files of output, saved as <baseName>.srt / .vtt.
  function setSaveLinks(screen, output, baseName) {
    ['srt', 'vtt'].forEach(function (format) {
      var link = webui.byId(screen + '-save-' + format);
      link.href = output[format + '_url'];
      link.setAttribute('download', baseName + '.' + format);
    });
  }

  webui.subtitleCues = { parseCues: parseCues, parseFile: parseFile, cueLine: cueLine, setSaveLinks: setSaveLinks };
})();
