/*
 * xlsx-write.js -- a table as an Excel file (webui.xlsxWrite), made in the page without a library. kept-table.js and chat.js use it
 * for "Save as Excel". See docs/CLIENT.md "Excel files written".
 */
(function () {
  'use strict';

  var webui = window.webui;

  var MAX_ROWS = 1048576;        // of a sheet, with the heading
  var MAX_CELL_CHARS = 32767;
  // The page can react after so long.
  var MAX_BLOCK_MS = 40;
  var CHUNK_CHARS = 250000;
  // What XML 1.0 forbids; with the flag "u" a surrogate matches only without its other half.
  var FORBIDDEN_CHARS = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\ufffe\uffff\ud800-\udfff]/gu;
  var MARKUP_CHARS = /[&<>]/g;
  var ENTITIES = { '&': '&amp;', '<': '&lt;', '>': '&gt;' };
  // Excel reads _x000D_ as a character; its first "_" is written as one too.
  var ESCAPE_START = /_(?=x[0-9A-Fa-f]{4}_)/g;

  var XML_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n';
  var SHEET_NAMESPACE = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main';
  var RELATIONS_NAMESPACE = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
  var CONTENT_TYPE = 'application/vnd.openxmlformats-officedocument.spreadsheetml.';
  var FILE_TYPE = CONTENT_TYPE + 'sheet';
  var SHEET_START = XML_HEAD + '<worksheet xmlns="' + SHEET_NAMESPACE + '"><sheetViews><sheetView workbookViewId="0">' +
    '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><sheetData>';
  var SHEET_END = '</sheetData></worksheet>';

  // [name, text] of the parts beside the sheet. Style 1 is bold, for the heading.
  var FIXED_PARTS = [
    ['[Content_Types].xml', '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' +
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' +
      '<Default Extension="xml" ContentType="application/xml"/>' +
      '<Override PartName="/xl/workbook.xml" ContentType="' + CONTENT_TYPE + 'sheet.main+xml"/>' +
      '<Override PartName="/xl/styles.xml" ContentType="' + CONTENT_TYPE + 'styles+xml"/>' +
      '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="' + CONTENT_TYPE + 'worksheet+xml"/></Types>'],
    ['_rels/.rels', relationsXml([['officeDocument', 'xl/workbook.xml']])],
    ['xl/workbook.xml', '<workbook xmlns="' + SHEET_NAMESPACE + '" xmlns:r="' + RELATIONS_NAMESPACE + '"><sheets>' +
      '<sheet name="Table" sheetId="1" r:id="rId1"/></sheets></workbook>'],
    ['xl/_rels/workbook.xml.rels', relationsXml([['worksheet', 'worksheets/sheet1.xml'], ['styles', 'styles.xml']])],
    ['xl/styles.xml', '<styleSheet xmlns="' + SHEET_NAMESPACE + '">' +
      '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>' +
      '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>' +
      '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>' +
      '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>' +
      '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>' +
      '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs>' +
      '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>']
  ];

  function relationsXml(targets) {
    return '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + targets.map(function (target, pos) {
      return '<Relationship Id="rId' + (pos + 1) + '" Type="' + RELATIONS_NAMESPACE + '/' + target[0] + '" Target="' + target[1] + '"/>';
    }).join('') + '</Relationships>';
  }

  // ---------------------------------------------------------------- the sheet

  // text without what a cell cannot hold.
  function cellText(text) {
    return text.replace(/\r\n?/g, '\n').replace(FORBIDDEN_CHARS, '');
  }

  function xmlText(text) {
    return text.replace(ESCAPE_START, '_x005F_').replace(MARKUP_CHARS, function (char) { return ENTITIES[char]; });
  }

  // The letters of the column columnPos, from 0: A, Z, AA.
  function columnLetters(columnPos) {
    return (columnPos < 26 ? '' : columnLetters(Math.floor(columnPos / 26) - 1)) + String.fromCharCode(65 + columnPos % 26);
  }

  // Throws the sentence for the user when the sheet cannot hold rows.
  function checkLimits(rows) {
    if (rows.length > MAX_ROWS) {
      throw new Error('This table has more rows than an Excel sheet can hold (1,048,576). Save CSV instead.');
    }
    rows.forEach(function (row, rowPos) {
      row.forEach(function (cell, columnPos) {
        if (cell.value.length > MAX_CELL_CHARS && cellText(cell.value).length > MAX_CELL_CHARS) {
          throw new Error((rowPos === 0 ? 'The name of column ' + (columnPos + 1)
            : 'Row ' + rowPos.toLocaleString('en-US') + ', column ' + (rows[0][columnPos].value ? '"' + rows[0][columnPos].value + '"' : columnPos + 1)) +
            ' has more than 32,767 characters, the most an Excel cell can hold. Save CSV instead.');
        }
      });
    });
  }

  // Empty cells are left out.
  function rowXml(row, rowPos, letters) {
    var rowNumber = rowPos + 1;
    return '<row r="' + rowNumber + '">' + row.map(function (cell, columnPos) {
      var start = '<c r="' + letters[columnPos] + rowNumber + (rowPos === 0 ? '" s="1"' : '"');
      if (typeof cell.value === 'number') {
        return start + '><v>' + cell.value + '</v></c>';
      }
      var text = cellText(cell.value);
      return text && start + ' t="inlineStr"><is><t xml:space="preserve">' + xmlText(text) + '</t></is></c>';
    }).join('') + '</row>';
  }

  // Calls addText with the parts of the sheet, one after another, and lets the page react between them.
  async function writeSheet(rows, addText) {
    var letters = rows[0].map(function (unused, columnPos) { return columnLetters(columnPos); });
    var blockStart = performance.now();
    var text = SHEET_START;
    for (var rowPos = 0; rowPos < rows.length; rowPos++) {
      text += rowXml(rows[rowPos], rowPos, letters);
      if (text.length > CHUNK_CHARS) {
        addText(text);
        text = '';
        if (performance.now() - blockStart > MAX_BLOCK_MS) {
          await webui.xlsxFile.nextTask();
          blockStart = performance.now();
        }
      }
    }
    addText(text + SHEET_END);
  }

  // ---------------------------------------------------------------- the ZIP file

  var CRC_TABLE = Uint32Array.from({ length: 256 }, function (unused, byte) {
    var crc = byte;
    for (var bit = 0; bit < 8; bit++) {
      crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
    }
    return crc;
  });

  // A part of the ZIP file: add(text) appends to it. crc is the inverted CRC-32 of chunks.
  function createPart(name) {
    var part = { name: new window.TextEncoder().encode(name), chunks: [], size: 0, crc: 0xffffffff, add: function (text) {
      var bytes = new window.TextEncoder().encode(text);
      var crc = part.crc;
      for (var bytePos = 0; bytePos < bytes.length; bytePos++) {
        crc = CRC_TABLE[(crc ^ bytes[bytePos]) & 0xff] ^ (crc >>> 8);
      }
      part.crc = crc;
      part.size += bytes.length;
      part.chunks.push(bytes);
    } };
    return part;
  }

  // numbers: [byte count, 2 or 4, value], one after another.
  function record(numbers) {
    var view = new DataView(new ArrayBuffer(numbers.reduce(function (sum, number) { return sum + number[0]; }, 0)));
    var bytePos = 0;
    numbers.forEach(function (number) {
      view[number[0] === 2 ? 'setUint16' : 'setUint32'](bytePos, number[1], true);
      bytePos += number[0];
    });
    return view;
  }

  // The parts, not packed, as one Blob.
  function zipBlob(parts) {
    var pieces = [];
    var entries = [];
    var filePos = 0;
    var entriesSize = 0;
    parts.forEach(function (part) {
      // Version 2.0, no flags, not packed, 1 January 1980, checksum, both sizes, lengths of the name and the extra field.
      var fields = [[2, 20], [2, 0], [2, 0], [2, 0], [2, 0x21], [4, ~part.crc >>> 0], [4, part.size], [4, part.size], [2, part.name.length], [2, 0]];
      pieces.push(record([[4, 0x04034b50]].concat(fields)), part.name);
      pieces = pieces.concat(part.chunks);
      // No comment, first disk, no attributes, place of the part.
      entries.push(record([[4, 0x02014b50], [2, 20]].concat(fields, [[2, 0], [2, 0], [2, 0], [4, 0], [4, filePos]])), part.name);
      filePos += 30 + part.name.length + part.size;
      entriesSize += 46 + part.name.length;
    });
    return new window.Blob(pieces.concat(entries, record([[4, 0x06054b50], [2, 0], [2, 0], [2, parts.length], [2, parts.length],
      [4, entriesSize], [4, filePos], [2, 0]])), { type: FILE_TYPE });
  }

  // The browser saves rows, the heading first, as fileName. A row has cells of webui.csvFile, of which value counts. Resolves
  // then; rejects with the sentence to show when an Excel sheet cannot hold them.
  async function save(rows, fileName) {
    checkLimits(rows);
    var parts = FIXED_PARTS.map(function (fixed) {
      var part = createPart(fixed[0]);
      part.add(XML_HEAD + fixed[1]);
      return part;
    });
    var sheet = createPart('xl/worksheets/sheet1.xml');
    await writeSheet(rows, sheet.add);
    webui.taskScreen.saveBlob(zipBlob(parts.concat(sheet)), fileName);
    webui.announce('Excel file saved.');
  }

  webui.xlsxWrite = { save: save };
})();
