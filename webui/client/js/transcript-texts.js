/*
 * transcript-texts.js -- the whole texts of the transcripts, for the search of Results and
 * Transcribe (webui.transcriptTexts). Loaded before taskscreen.js. See docs/CLIENT.md
 * "Transcript texts".
 */
(function () {
  'use strict';

  var webui = window.webui;

  var TEXTS_ADDRESS = '/api/outputs/transcript?texts=1&limit=200';
  var READ_TIMEOUT_MS = 60000; // up to 4 MiB of text, over a slow connection too
  var CONTEXT_CHARS = 40; // of an excerpt, on either side of the match

  // By the output's url, which holds its id and changes with every correction:
  // {text, lowerText, isLeftOut}; text is null when the server sent none.
  var entries = new Map();
  var isReading = false;
  var hasFailed = false;
  var urlsAskedMeanwhile = new Set();

  function isUnknown(output) {
    return !entries.has(output.url);
  }

  function applyReply(reply, askedUrls) {
    entries = new Map(reply.outputs.map(function (output) {
      var hasText = typeof output.text === 'string';
      return [output.url, { text: hasText ? output.text : null, lowerText: hasText ? output.text.toLowerCase() : '',
        isLeftOut: !hasText }];
    }));
    // Deleted or corrected meanwhile: asking again would give the same answer.
    askedUrls.forEach(function (url) {
      if (!entries.has(url)) {
        entries.set(url, { text: null, lowerText: '', isLeftOut: false });
      }
    });
  }

  function read(askedUrls) {
    isReading = true;
    hasFailed = false;
    urlsAskedMeanwhile = new Set();
    webui.api.get(TEXTS_ADDRESS, { timeoutMs: READ_TIMEOUT_MS }).then(function (reply) {
      applyReply(reply, askedUrls);
    }).catch(function () {
      hasFailed = true;
    }).then(function () {
      var missingUrls = Array.from(urlsAskedMeanwhile).filter(function (url) {
        return !entries.has(url);
      });
      isReading = false;
      if (!hasFailed && missingUrls.length > 0) {
        read(missingUrls);
      }
      document.dispatchEvent(new CustomEvent('webui:transcript-texts'));
    });
  }

  // Reads the texts unless those of all outputs are known; webui:transcript-texts tells the end.
  function load(outputs) {
    var missingUrls = outputs.filter(isUnknown).map(function (output) {
      return output.url;
    });
    if (isReading) {
      missingUrls.forEach(function (url) {
        urlsAskedMeanwhile.add(url);
      });
    } else if (missingUrls.length > 0) {
      read(missingUrls);
    }
  }

  // What a search over outputs does not cover, or ''.
  function hintText(outputs) {
    var unknownCount = outputs.filter(isUnknown).length;
    if (unknownCount > 0 && !hasFailed) {
      return isReading ? 'Reading the transcripts…' : '';
    }
    if (unknownCount > 0 && unknownCount === outputs.length) {
      return 'The transcripts could not be read; only the start of each was searched.';
    }
    var leftOutCount = unknownCount + outputs.filter(function (output) {
      return !isUnknown(output) && entries.get(output.url).isLeftOut;
    }).length;
    return leftOutCount === 0 ? ''
      : leftOutCount === 1 ? '1 transcript could not be searched completely; only its start was searched.'
        : leftOutCount + ' transcripts could not be searched completely; only their start was searched.';
  }

  // The whole text in lower case; '' while it is not known, and for other outputs.
  function lowerText(output) {
    var entry = entries.get(output.url);
    return entry ? entry.lowerText : '';
  }

  // The position in text of position lowerPos of its lower-case form, which can be longer (İ).
  function originalPos(text, lowerPos) {
    var pos = 0;
    var lowerLength = 0;
    while (pos < text.length) {
      var character = String.fromCodePoint(text.codePointAt(pos));
      lowerLength += character.toLowerCase().length;
      if (lowerLength > lowerPos) {
        break;
      }
      pos += character.length;
    }
    return pos;
  }

  function isInsideCharacter(text, pos) {
    return /[\uDC00-\uDFFF]/.test(text.charAt(pos));
  }

  // The part of text around matchStart to matchEnd, on one line, cut at spaces.
  function excerptAround(text, matchStart, matchEnd) {
    var start = Math.max(0, matchStart - CONTEXT_CHARS);
    var end = Math.min(text.length, matchEnd + CONTEXT_CHARS);
    if (start > 0) {
      start += Math.max(0, text.slice(start - 1, matchStart).search(/\s/));
    }
    if (end < text.length) {
      var spacePos = text.slice(matchEnd, end + 1).search(/\s\S*$/);
      end = spacePos >= 0 ? matchEnd + spacePos : end;
    }
    start += isInsideCharacter(text, start) ? 1 : 0;
    end -= isInsideCharacter(text, end) ? 1 : 0;
    return (start > 0 ? '…' : '') + text.slice(start, end).replace(/\s+/g, ' ').trim() + (end < text.length ? '…' : '');
  }

  // The text around the first of words that visibleText (what the row shows) lacks and the
  // transcript has; '' without one. Searches info.preview while the whole text is not known.
  function excerpt(output, words, visibleText) {
    var entry = entries.get(output.url);
    var text = entry && entry.text !== null ? entry.text : (output.info || {}).preview || '';
    var lower = entry && entry.text !== null ? entry.lowerText : text.toLowerCase();
    var visible = visibleText.toLowerCase();
    var word = words.find(function (searchedWord) {
      return visible.indexOf(searchedWord) < 0 && lower.indexOf(searchedWord) >= 0;
    });
    if (!word) {
      return '';
    }
    var start = lower.indexOf(word);
    var end = start + word.length;
    return lower.length === text.length ? excerptAround(text, start, end)
      : excerptAround(text, originalPos(text, start), originalPos(text, end));
  }

  webui.transcriptTexts = { load: load, hintText: hintText, lowerText: lowerText, excerpt: excerpt };
})();
