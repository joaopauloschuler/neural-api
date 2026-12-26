/*
 * xlsx-file.js -- the cells of an Excel file (.xlsx, .xlsm) as texts (webui.xlsxFile), read in the page without a library;
 * webui.textList.readFile uses it. The file is not trusted: nothing is unpacked or kept past the limits below. See
 * docs/CLIENT.md "Excel files".
 */
(function () {
  'use strict';

  var webui = window.webui;

  // Of unpacked bytes: one part of the file, and the shared parts with one sheet.
  var MAX_PART_BYTES = 64 * 1024 * 1024;
  var MAX_TOGETHER_BYTES = 100 * 1024 * 1024;
  var MAX_FILLED_CELLS = 1000000;
  // Of all cells of a sheet together: a million of them can share one long text.
  var MAX_SHEET_CHARS = 100 * 1024 * 1024;
  // Filled rows times the width of the sheet: a few cells far to the right must not make long rows by the thousand.
  var MAX_GRID_CELLS = 20000000;
  var MAX_ROWS = 1048576;
  var MAX_COLUMNS = 16384;
  var MAX_ATTRIBUTES_CHARS = 8192;
  // The page can react after so long.
  var MAX_BLOCK_MS = 40;
  var TAGS_PER_CLOCK = 500;

  var OLD_FILE_TEXT = 'This is an old Excel file (.xls). In your spreadsheet program, save it as .xlsx or CSV UTF-8, then choose that file.';
  var PASSWORD_TEXT = 'This Excel file is protected with a password. Remove the password in your spreadsheet program, then choose it again.';
  var DAMAGED_TEXT = 'This Excel file could not be read. It may be damaged. Save it again in your spreadsheet program.';
  var TOO_LARGE_TEXT = 'This Excel file is too large when unpacked. Save the sheet you need as CSV UTF-8.';
  var NO_RESULTS_TEXT = 'This sheet has formulas without results. Open the file in your spreadsheet program, save it, then choose it again.';
  var NO_UNPACK_TEXT = 'This browser cannot open Excel files. Update it, or save the table as CSV UTF-8.';

  // An error whose message is for the user; every other one means a damaged file.
  function refusal(text) {
    return Object.assign(new Error(text), { isRefusal: true });
  }

  function refusalOf(error) {
    return error.isRefusal ? error : refusal(DAMAGED_TEXT);
  }

  function check(isRight) {
    if (!isRight) {
      throw refusal(DAMAGED_TEXT);
    }
  }

  // ---------------------------------------------------------------- the ZIP file

  // A Map from the name of each part, in small letters, to {method, start, size (packed)}, by the central directory.
  function partsOf(bytes) {
    var view = new DataView(bytes);
    var endPos = view.byteLength - 22;
    while (endPos >= 0 && view.getUint32(endPos, true) !== 0x06054b50) {
      endPos--;
      // The comment behind it has at most 65,535 bytes.
      check(endPos >= view.byteLength - 22 - 65535);
    }
    var partCount = view.getUint16(endPos + 10, true);
    var entryPos = view.getUint32(endPos + 16, true);
    // Zip64 has these marks.
    check(partCount !== 0xffff && entryPos !== 0xffffffff);
    var parts = new Map();
    for (var partPos = 0; partPos < partCount; partPos++) {
      check(view.getUint32(entryPos, true) === 0x02014b50);
      var size = view.getUint32(entryPos + 20, true);
      var nameSize = view.getUint16(entryPos + 28, true);
      var headerPos = view.getUint32(entryPos + 42, true);
      var name = new window.TextDecoder().decode(new Uint8Array(bytes, entryPos + 46, nameSize));
      check(size !== 0xffffffff && headerPos !== 0xffffffff);
      parts.set(name.replace(/\\/g, '/').replace(/^\//, '').toLowerCase(),
        { method: view.getUint16(entryPos + 10, true), headerPos: headerPos, size: size });
      entryPos += 46 + nameSize + view.getUint16(entryPos + 30, true) + view.getUint16(entryPos + 32, true);
    }
    return parts;
  }

  // Resolves {text, byteCount} of a part; stops as soon as it has more than maxBytes, whatever size the file states.
  async function unpack(bytes, part, maxBytes) {
    check(part);
    var view = new DataView(bytes);
    check(view.getUint32(part.headerPos, true) === 0x04034b50);
    var start = part.headerPos + 30 + view.getUint16(part.headerPos + 26, true) + view.getUint16(part.headerPos + 28, true);
    var stream = new window.Blob([new Uint8Array(bytes, start, part.size)]).stream();
    check(part.method === 0 || part.method === 8);
    if (part.method === 8) {
      var unpacker;
      try {
        unpacker = new window.DecompressionStream('deflate-raw');
      } catch (missingError) {
        throw refusal(NO_UNPACK_TEXT);
      }
      stream = stream.pipeThrough(unpacker);
    }
    var reader = stream.getReader();
    var decoder = new window.TextDecoder('utf-8', { fatal: true });
    var texts = [];
    var byteCount = 0;
    for (;;) {
      var chunk = await reader.read();
      if (chunk.done) {
        break;
      }
      byteCount += chunk.value.length;
      if (byteCount > maxBytes) {
        reader.cancel().catch(function () {});
        throw refusal(TOO_LARGE_TEXT);
      }
      texts.push(decoder.decode(chunk.value, { stream: true }));
    }
    return { text: texts.join('') + decoder.decode(), byteCount: byteCount };
  }

  // ---------------------------------------------------------------- XML

  // Unlike a timer it is not slowed down while the user looks at another tab.
  function nextTask() {
    return new Promise(function (resolve) {
      var channel = new window.MessageChannel();
      channel.port1.onmessage = function () {
        channel.port1.close();
        resolve();
      };
      channel.port2.postMessage(null);
    });
  }

  var ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: '\'' };

  function plainText(text) {
    return text.indexOf('&') < 0 ? text : text.replace(/&([^;&]*);?/g, function (unused, name) {
      if (name[0] === '#') {
        return String.fromCodePoint(name[1] === 'x' ? parseInt(name.slice(2), 16) : Number(name.slice(1)));
      }
      check(Object.prototype.hasOwnProperty.call(ENTITIES, name));
      return ENTITIES[name];
    });
  }

  // The attributes of a tag by their names without prefix.
  function attributesOf(text) {
    check(text.length <= MAX_ATTRIBUTES_CHARS);
    var attributes = {};
    text.replace(/(?:^|\s)([^\s=]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g, function (unused, name, doubleQuoted, singleQuoted) {
      if (!/^xmlns(:|$)/.test(name)) {
        attributes[name.replace(/^.*:/, '')] = plainText(doubleQuoted === undefined ? singleQuoted : doubleQuoted);
      }
    });
    return attributes;
  }

  // The place of the ">" that ends the tag at tagPos; one in quotes does not.
  function tagEnd(text, tagPos) {
    var quote = 0;
    for (var charPos = tagPos; charPos < text.length; charPos++) {
      var code = text.charCodeAt(charPos);
      if (quote) {
        quote = code === quote ? 0 : quote;
      } else if (code === 62) {
        return charPos;
      } else if (code === 34 || code === 39) {
        quote = code;
      }
    }
    return check(false);
  }

  // Calls onStart(name, name of the parent, text for attributesOf), onText(text) and onEnd(name) for the elements of text, by
  // their names without prefix, because a strict file has other namespaces. Lets the page react now and then.
  async function scan(text, onStart, onText, onEnd) {
    var names = [];
    var pos = 0;
    var tagCount = 0;
    var blockStart = performance.now();

    function skipTo(mark) {
      var markPos = text.indexOf(mark, pos);
      check(markPos >= 0);
      pos = markPos + mark.length;
      return markPos;
    }

    for (var tagPos = text.indexOf('<'); tagPos >= 0; tagPos = text.indexOf('<', pos)) {
      if (tagPos > pos) {
        onText(plainText(text.slice(pos, tagPos)));
      }
      pos = tagPos;
      var second = text[tagPos + 1];
      if (second === '?') {
        skipTo('?>');
      } else if (second === '!') {
        if (text.startsWith('<!--', tagPos)) {
          skipTo('-->');
        } else {
          // Also refuses <!DOCTYPE, which could define entities.
          check(text.startsWith('<![CDATA[', tagPos));
          onText(text.slice(tagPos + 9, skipTo(']]>')));
        }
      } else {
        pos = tagEnd(text, tagPos) + 1;
        var tag = text.slice(tagPos + (second === '/' ? 2 : 1), pos - 1);
        var name = /^(?:[^\s:\/]*:)?([^\s:\/]+)/.exec(tag);
        check(name);
        if (second === '/') {
          check(names.pop() === name[1]);
          onEnd(name[1]);
        } else {
          onStart(name[1], names[names.length - 1], tag.slice(name[0].length));
          if (tag[tag.length - 1] === '/') {
            onEnd(name[1]);
          } else {
            names.push(name[1]);
          }
        }
      }
      if (++tagCount % TAGS_PER_CLOCK === 0 && performance.now() - blockStart > MAX_BLOCK_MS) {
        await nextTask();
        blockStart = performance.now();
      }
    }
    check(tagCount > 0 && names.length === 0);
  }

  function nothing() {}

  // ---------------------------------------------------------------- numbers and dates

  // The number formats every file has: dates and times, the second row those of East Asia. 46 is elapsed time.
  var BUILT_IN_KINDS = { 14: 'date', 15: 'date', 16: 'date', 17: 'date', 18: 'time', 19: 'time', 20: 'time', 21: 'time', 22: 'both', 45: 'time', 47: 'time',
    27: 'date', 28: 'date', 29: 'date', 30: 'date', 31: 'date', 32: 'time', 33: 'time', 34: 'date', 35: 'date', 36: 'date',
    50: 'date', 51: 'date', 52: 'date', 53: 'date', 54: 'date', 55: 'date', 56: 'date', 57: 'date', 58: 'date' };
  var PLAIN_FORMAT = { dateKind: '', leastDigits: 0 };
  // 9999-12-31, the last day Excel can show.
  var MAX_DATE_NUMBER = 2958465;
  var DAYS_1904 = 1462;
  var DAY_SECONDS = 86400;

  // 'date', 'time' or 'both' for a number format that shows one, else ''; elapsed time such as [h]:mm is a number.
  function dateKindOf(format) {
    // Quoted, escaped and bracketed parts and those that only take room.
    var code = format.replace(/"[^"]*"?|\\.|_.|\*.|\[[^\]]*\]/g, function (part) {
      return /^\[(h+|m+|s+)\]$/i.test(part) ? part : '';
    }).split(';')[0].toLowerCase();
    if (code.indexOf('[') >= 0) {
      return '';
    }
    code = code.replace(/am\/pm|a\/p/g, '');
    var hasTime = /[hs]/.test(code);
    // Without hours or seconds, "m" is a month.
    var hasDate = /[yd]|mmm/.test(code) || (!hasTime && code.indexOf('m') >= 0);
    return hasDate && hasTime ? 'both' : hasDate ? 'date' : hasTime ? 'time' : '';
  }

  function dateText(number, kind, is1904) {
    // Excel counts a 29 February 1900 as day 60.
    var days = is1904 ? number + DAYS_1904 : number < 60 ? number + 1 : number;
    var seconds = Math.round(days * DAY_SECONDS);
    var iso = new Date((seconds - 25569 * DAY_SECONDS) * 1000).toISOString();
    return kind === 'date' ? iso.slice(0, 10) : kind === 'time' ? iso.slice(11, 19) : iso.slice(0, 19).replace('T', ' ');
  }

  // format: one of readFormats. A code such as 01234 shows its first zeros only through its format.
  function numberText(text, format, is1904) {
    var written = plainNumberText(text, format.dateKind, is1904);
    return format.leastDigits && /^-?\d+$/.test(written)
      ? written.replace(/\d+/, function (digits) { return digits.padStart(format.leastDigits, '0'); }) : written;
  }

  function plainNumberText(text, kind, is1904) {
    var number = Number(text);
    if (!text.trim() || !isFinite(number)) {
      return text.trim();
    }
    if (!kind && /^-?[1-9]\d*$/.test(text)) {
      // A long id, written by a program, keeps every digit.
      return text;
    }
    return kind && number >= (is1904 ? -DAYS_1904 : 0) && number < MAX_DATE_NUMBER + 1 - (is1904 ? DAYS_1904 : 0)
      ? dateText(number, kind, is1904) : String(Number(number.toPrecision(15)));
  }

  // A cell of the type "d" holds 2024-01-31T14:05:00 or a part of it instead of a number.
  function isoDateText(text, kind) {
    var match = /^(\d{4}-\d{2}-\d{2})?(?:T?(\d{2}:\d{2}(?::\d{2})?)(?:\.\d+)?Z?)?$/.exec(text.trim());
    if (!match || !match[0]) {
      return text;
    }
    var time = match[2] ? (match[2] + ':00').slice(0, 8) : '00:00:00';
    kind = kind || (!match[1] ? 'time' : match[2] ? 'both' : 'date');
    return !match[1] || kind === 'time' ? time : kind === 'date' ? match[1] : match[1] + ' ' + time;
  }

  // Excel writes a character that XML does not allow as _x000D_. NUL is left out: the server takes none.
  function excelText(text) {
    return text.indexOf('_x') < 0 ? text : text.replace(/_x([0-9A-Fa-f]{4})_/g, function (unused, code) {
      return String.fromCharCode(parseInt(code, 16));
    }).replace(/\u0000/g, '');
  }

  // ---------------------------------------------------------------- the workbook

  // The place of a column from 0, by the letters of a cell such as AB12.
  function columnPosOf(reference) {
    var letters = /^\$?([A-Z]{1,3})\$?\d+$/i.exec(reference);
    check(letters);
    return Array.from(letters[1].toUpperCase()).reduce(function (sum, letter) {
      return sum * 26 + letter.charCodeAt(0) - 64;
    }, 0) - 1;
  }

  // Resolves {sheets: [{name, isHidden}], the worksheets in their order, rowsOf(sheetPos)} of the bytes of a file; rejects with
  // the sentence to show. rowsOf promises the rows from the first one of the sheet to its last with a cell, as arrays of
  // texts up to the last cell of each row.
  async function read(bytes) {
    var parts = null;
    var sharedByteCount = 0;    // unpacked, apart from the sheets
    var is1904 = false;
    var sharedParts = null;     // the promise of {strings, formats, those of readFormats}

    async function scanPart(name, isSheet, onStart, onText, onEnd) {
      var part = await unpack(bytes, parts.get(name), Math.min(MAX_PART_BYTES, MAX_TOGETHER_BYTES - sharedByteCount));
      sharedByteCount += isSheet ? 0 : part.byteCount;
      await scan(part.text, onStart, onText, onEnd);
    }

    // [{id, type, the last word of its address, name of the part}] of the parts that a part ('' for the file) uses.
    async function relationsOf(partName) {
      var relations = [];
      await scanPart(partName.replace(/[^\/]*$/, '_rels/$&.rels'), false, function (name, parent, text) {
        if (name === 'Relationship') {
          var attributes = attributesOf(text);
          if (attributes.TargetMode !== 'External') {
            relations.push({ id: attributes.Id, type: attributes.Type.replace(/^.*\//, ''),
              name: decodeURIComponent(new URL(attributes.Target, 'http://file/' + partName).pathname).slice(1).toLowerCase() });
          }
        }
      }, nothing, nothing);
      return relations;
    }

    function nameByType(relations, type) {
      return (relations.find(function (relation) { return relation.type === type; }) || { name: '' }).name;
    }

    async function readStrings(partName) {
      var strings = [];
      var text = '';
      var isText = false;
      await scanPart(partName, false, function (name, parent) {
        text = name === 'si' ? '' : text;
        // A "t" in rPh tells how to pronounce the text.
        isText = name === 't' && parent !== 'rPh';
      }, function (part) {
        text += isText ? part : '';
      }, function (name) {
        isText = false;
        if (name === 'si') {
          strings.push(excelText(text));
        }
      });
      return strings;
    }

    // {dateKind, leastDigits} of each cell style; leastDigits is 5 for the number format 00000, 0 for every other kind.
    async function readFormats(partName) {
      var kindById = Object.assign({}, BUILT_IN_KINDS);
      var leastDigitsById = {};
      var formatIds = [];
      await scanPart(partName, false, function (name, parent, text) {
        if (name === 'numFmt' && parent === 'numFmts') {
          var format = attributesOf(text);
          var code = format.formatCode || '';
          kindById[format.numFmtId] = dateKindOf(code);
          leastDigitsById[format.numFmtId] = /^00+$/.test(code) ? code.length : 0;
        } else if (name === 'xf' && parent === 'cellXfs') {
          formatIds.push(attributesOf(text).numFmtId);
        }
      }, nothing, nothing);
      return formatIds.map(function (id) {
        return { dateKind: kindById[id] || '', leastDigits: leastDigitsById[id] || 0 };
      });
    }

    async function readShared(relations) {
      var stringsName = nameByType(relations, 'sharedStrings');
      var stylesName = nameByType(relations, 'styles');
      return { strings: stringsName ? await readStrings(stringsName) : [], formats: stylesName ? await readFormats(stylesName) : [] };
    }

    async function readRows(partName, shared) {
      var rows = [];            // by their place, without the empty ones
      var rowPos = -1;
      var columnPos = -1;
      var cell = null;          // the attributes of the open one
      var text = '';
      var isText = false;
      var isFormula = false;
      var filledRowCount = 0;
      var filledCellCount = 0;
      var charCount = 0;
      var width = 0;

      function cellText() {
        var format = shared.formats[cell.s || 0] || PLAIN_FORMAT;
        switch (cell.t) {
          case 's':
            check(text === '' || shared.strings[Number(text)] !== undefined);
            return text === '' ? '' : shared.strings[Number(text)];
          case 'str':
          case 'inlineStr':
            return excelText(text);
          case 'b':
            return text === '' ? '' : /^(1|true)$/.test(text.trim()) ? 'TRUE' : 'FALSE';
          case 'e':
            return text;
          case 'd':
            return isoDateText(text, format.dateKind);
          default:
            return numberText(text, format, is1904);
        }
      }

      function addCell(added) {
        var row = rows[rowPos];
        if (!row) {
          row = rows[rowPos] = [];
          filledRowCount++;
        }
        filledCellCount++;
        charCount += added.length;
        width = Math.max(width, columnPos + 1);
        if (filledCellCount > MAX_FILLED_CELLS || filledRowCount * width > MAX_GRID_CELLS || charCount > MAX_SHEET_CHARS) {
          throw refusal(TOO_LARGE_TEXT);
        }
        while (row.length < columnPos) {
          row.push('');
        }
        row[columnPos] = added;
      }

      await scanPart(partName, true, function (name, parent, attributesText) {
        if (name === 'c' && parent === 'row') {
          cell = attributesOf(attributesText);
          columnPos = cell.r ? columnPosOf(cell.r) : columnPos + 1;
          check(columnPos < MAX_COLUMNS);
          text = '';
          isFormula = false;
        } else if (name === 'row' && parent === 'sheetData') {
          var rowNumber = attributesOf(attributesText).r;
          rowPos = rowNumber ? Number(rowNumber) - 1 : rowPos + 1;
          columnPos = -1;
          check(Number.isInteger(rowPos) && rowPos >= 0 && rowPos < MAX_ROWS);
        }
        isFormula = isFormula || name === 'f';
        isText = Boolean(cell) && (cell.t === 'inlineStr' ? name === 't' && parent !== 'rPh' : name === 'v' && parent === 'c');
      }, function (part) {
        text += isText ? part : '';
      }, function (name) {
        isText = false;
        if (name === 'c' && cell) {
          var added = cellText();
          // The result "" has the type "str".
          if (isFormula && added === '' && (cell.t || 'n') === 'n') {
            throw refusal(NO_RESULTS_TEXT);
          }
          if (added !== '') {
            addCell(added);
          }
          cell = null;
        }
      });
      return Array.from({ length: rows.length }, function (unused, place) { return rows[place] || []; });
    }

    try {
      var start = new Uint8Array(bytes, 0, Math.min(8, bytes.byteLength));
      if (start.join() === '208,207,17,224,161,177,26,225') {
        // The container of old Excel files, and of new ones with a password.
        throw refusal(new window.TextDecoder('utf-16le').decode(bytes.slice(0, bytes.byteLength & ~1)).indexOf('EncryptedPackage') >= 0
          ? PASSWORD_TEXT : OLD_FILE_TEXT);
      }
      parts = partsOf(bytes);
      var workbookName = nameByType(await relationsOf(''), 'officeDocument');
      var relations = await relationsOf(workbookName);
      var sheets = [];
      var sheetPartNames = [];
      await scanPart(workbookName, false, function (name, parent, text) {
        if (name === 'workbookPr') {
          is1904 = /^(1|true)$/.test(attributesOf(text).date1904);
        } else if (name === 'sheet' && parent === 'sheets') {
          var sheet = attributesOf(text);
          var relation = relations.find(function (other) { return other.id === sheet.id; });
          check(relation);
          // Not a sheet that is a chart, a dialog or macros.
          if (relation.type === 'worksheet') {
            sheets.push({ name: sheet.name, isHidden: /hidden$/i.test(sheet.state) });
            sheetPartNames.push(relation.name);
          }
        }
      }, nothing, nothing);
      return {
        sheets: sheets,
        rowsOf: async function (sheetPos) {
          try {
            sharedParts = sharedParts || readShared(relations);
            return await readRows(sheetPartNames[sheetPos], await sharedParts);
          } catch (error) {
            throw refusalOf(error);
          }
        }
      };
    } catch (error) {
      throw refusalOf(error);
    }
  }

  webui.xlsxFile = { read: read, nextTask: nextTask, OLD_FILE_TEXT: OLD_FILE_TEXT };
})();
