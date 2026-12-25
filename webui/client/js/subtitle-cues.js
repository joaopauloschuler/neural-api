/*
 * subtitle-cues.js -- the lines and times of a subtitle file of the server, and the links that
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

  webui.subtitleCues = { parseCues: parseCues, cueLine: cueLine, setSaveLinks: setSaveLinks };
})();
