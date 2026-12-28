/*
 * xlsx-file.js -- the cells of an Excel file (.xlsx, .xlsm) as texts (webui.xlsxFile), read in the page with zip-xml.js;
 * webui.textList.readFile uses it. The file is not trusted: nothing is kept past the limits below. See docs/CLIENT.md
 * "Excel files".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var zipXml = webui.zipXml;
  var check = zipXml.check;
  var attributesOf = zipXml.attributesOf;

  var MAX_FILLED_CELLS = 1000000;
  // Of all cells of a sheet together: a million of them can share one long text.
  var MAX_SHEET_CHARS = 100 * 1024 * 1024;
  // Filled rows times the width of the sheet: a few cells far to the right must not make long rows by the thousand.
  var MAX_GRID_CELLS = 20000000;
  var MAX_ROWS = 1048576;
  var MAX_COLUMNS = 16384;

  var OLD_FILE_TEXT = 'This is an old Excel file (.xls). In your spreadsheet program, save it as .xlsx or CSV UTF-8, then choose that file.';
  var PASSWORD_TEXT = 'This Excel file is protected with a password. Remove the password in your spreadsheet program, then choose it again.';
  var WORDS = {
    damaged: 'This Excel file could not be read. It may be damaged. Save it again in your spreadsheet program.',
    tooLarge: 'This Excel file is too large when unpacked. Save the sheet you need as CSV UTF-8.',
    noUnpack: 'This browser cannot open Excel files. Update it, or save the table as CSV UTF-8.'
  };
  var NO_RESULTS_TEXT = 'This sheet has formulas without results. Open the file in your spreadsheet program, save it, then choose it again.';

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
    var parts = null;           // of zipXml.open
    var is1904 = false;
    var sharedParts = null;     // the promise of {strings, formats, those of readFormats}

    async function readStrings(partName) {
      var strings = [];
      var text = '';
      var isText = false;
      await parts.scanPart(partName, false, function (name, parent) {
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
      await parts.scanPart(partName, false, function (name, parent, text) {
        if (name === 'numFmt' && parent === 'numFmts') {
          var format = attributesOf(text);
          var code = format.formatCode || '';
          kindById[format.numFmtId] = dateKindOf(code);
          leastDigitsById[format.numFmtId] = /^00+$/.test(code) ? code.length : 0;
        } else if (name === 'xf' && parent === 'cellXfs') {
          formatIds.push(attributesOf(text).numFmtId);
        }
      });
      return formatIds.map(function (id) {
        return { dateKind: kindById[id] || '', leastDigits: leastDigitsById[id] || 0 };
      });
    }

    async function readShared(relations) {
      var stringsName = zipXml.nameByType(relations, 'sharedStrings');
      var stylesName = zipXml.nameByType(relations, 'styles');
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
          throw zipXml.refusal(WORDS.tooLarge);
        }
        while (row.length < columnPos) {
          row.push('');
        }
        row[columnPos] = added;
      }

      await parts.scanPart(partName, true, function (name, parent, attributesText) {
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
            throw zipXml.refusal(NO_RESULTS_TEXT);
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
      var oldKind = zipXml.oldContainerKind(bytes);
      if (oldKind) {
        throw zipXml.refusal(oldKind === 'password' ? PASSWORD_TEXT : OLD_FILE_TEXT);
      }
      parts = zipXml.open(bytes, WORDS);
      var workbookName = zipXml.nameByType(await parts.relationsOf(''), 'officeDocument');
      var relations = await parts.relationsOf(workbookName);
      var sheets = [];
      var sheetPartNames = [];
      await parts.scanPart(workbookName, false, function (name, parent, text) {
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
      });
      return {
        sheets: sheets,
        rowsOf: async function (sheetPos) {
          try {
            sharedParts = sharedParts || readShared(relations);
            return await readRows(sheetPartNames[sheetPos], await sharedParts);
          } catch (error) {
            throw zipXml.refusalOf(error, WORDS);
          }
        }
      };
    } catch (error) {
      throw zipXml.refusalOf(error, WORDS);
    }
  }

  webui.xlsxFile = { read: read, nextTask: zipXml.nextTask, OLD_FILE_TEXT: OLD_FILE_TEXT };
})();
