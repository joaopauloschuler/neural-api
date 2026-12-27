/*
 * transcript-join.js -- the texts and subtitle files of a recording that was sent in sections
 * (settings.recording of its transcripts), joined into one; for transcribe.js.
 */
(function () {
  'use strict';

  var webui = window.webui;

  // The recording in time order, [{output, startSeconds, endSeconds}]: a section, or with output null a time
  // whose sections are missing. outputs: newest first; [] when none is of the recording.
  function entriesOf(outputs, recordingId) {
    var sections = outputs.filter(function (output) {
      return ((output.settings || {}).recording || {}).id === recordingId;
    });
    var entries = [];
    var partCount = sections.length > 0 ? sections[0].settings.recording.part_count : 0;
    for (var part = 1; part <= partCount; part += 1) {
      var output = sections.find(function (section) {
        return section.settings.recording.part === part;
      });
      var last = entries[entries.length - 1];
      if (output) {
        var startSeconds = output.settings.part_start_seconds || 0;
        if (last && !last.output) {
          last.endSeconds = startSeconds;
        }
        entries.push({ output: output, startSeconds: startSeconds, endSeconds: startSeconds + output.info.duration_seconds });
      } else if (!last || last.output) {
        entries.push({ output: null, startSeconds: last ? last.endSeconds : 0,
          endSeconds: sections[0].settings.recording.seconds });
      }
    }
    return entries;
  }

  // The numbers of the parts of the recording, 1 to partCount, without a text.
  function missingParts(outputs, recordingId, partCount) {
    var madeParts = outputs.map(function (output) {
      return (output.settings || {}).recording || {};
    }).filter(function (recording) {
      return recording.id === recordingId;
    }).map(function (recording) {
      return recording.part;
    });
    return Array.from({ length: partCount }, function (unused, partPos) {
      return partPos + 1;
    }).filter(function (part) {
      return madeParts.indexOf(part) < 0;
    });
  }

  // "20:00 to 29:41", the end rounded up.
  function rangeText(entry) {
    return webui.formatClock(Math.round(entry.startSeconds * 1000)) + ' to ' +
      webui.soundFile.lengthText(Math.round(entry.endSeconds * 1000) / 1000);
  }

  // "No text for 10:00 to 20:00, 40:00 to 50:00."; '' when no section is missing.
  function missingText(entries) {
    var ranges = entries.filter(function (entry) {
      return !entry.output;
    }).map(rangeText).join(', ');
    return ranges && 'No text for ' + ranges + '.';
  }

  // files[i] is the .txt of entries[i], '' without speech or without an output.
  function joinTexts(entries, files) {
    return entries.map(function (entry, entryPos) {
      return entry.output ? files[entryPos].trimEnd() : '[No text: ' + rangeText(entry) + ']';
    }).filter(Boolean).join('\n\n') + '\n';
  }

  // files[i] is the .srt or .vtt of entries[i], as this server writes it (docs/API.md "Subtitles"), or ''. Its
  // times count from the section's start. Only a times line holds "-->", in SRT after the line of the cue's number.
  function joinSubtitles(entries, files, format) {
    var cueCount = 0;
    return (format === 'vtt' ? 'WEBVTT\n\n' : '') + entries.map(function (entry, entryPos) {
      var offsetMs = Math.round(entry.startSeconds * 1000);
      var endMs = Math.round(entry.endSeconds * 1000);

      function timeText(time, latestMs) {
        var digits = time.split(/[:,.]/).map(Number);
        var milliseconds = Math.min(latestMs,
          offsetMs + ((digits[0] * 60 + digits[1]) * 60 + digits[2]) * 1000 + digits[3]);
        return [Math.floor(milliseconds / 3600000), Math.floor(milliseconds / 60000) % 60,
          Math.floor(milliseconds / 1000) % 60].map(function (number) {
          return String(number).padStart(2, '0');
        }).join(':') + (format === 'srt' ? ',' : '.') + String(milliseconds % 1000).padStart(3, '0');
      }

      return files[entryPos].replace(/^WEBVTT\n\n/, '').replace(/^(?:\d+\n)?([\d:.,]+) --> ([\d:.,]+)$/gm,
        function (match, start, end) {
          cueCount += 1;
          return (format === 'srt' ? cueCount + '\n' : '') + timeText(start, endMs - 1) + ' --> ' + timeText(end, endMs);
        });
    }).join('');
  }

  webui.transcriptJoin = { entriesOf: entriesOf, missingParts: missingParts, rangeText: rangeText,
    missingText: missingText, joinTexts: joinTexts, joinSubtitles: joinSubtitles };
})();
