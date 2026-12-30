/*
 * xlsx-maker.js -- makes small Excel files for the browser checks in this folder.
 */
'use strict';

const zlib = require('zlib');

// parts: {name: text or Buffer}. options: isStored, statedSize of the unpacked parts, isZip64.
function zip(parts, options = {}) {
  const files = [];
  const entries = [];
  let position = 0;
  for (const [name, content] of Object.entries(parts)) {
    const packed = options.isStored ? Buffer.from(content) : zlib.deflateRawSync(content);
    const fields = Buffer.alloc(26);
    fields.writeUInt16LE(20, 0);
    fields.writeUInt16LE(options.isStored ? 0 : 8, 4);
    fields.writeUInt32LE(options.isZip64 ? 0xffffffff : packed.length, 14);
    fields.writeUInt32LE(options.statedSize === undefined ? Buffer.byteLength(content) : options.statedSize, 18);
    fields.writeUInt16LE(name.length, 22);
    const place = Buffer.alloc(14);
    place.writeUInt32LE(position, 10);
    const file = Buffer.concat([Buffer.from('PK\x03\x04'), fields, Buffer.from(name), packed]);
    entries.push(Buffer.from('PK\x01\x02\x14\x00', 'latin1'), fields, place, Buffer.from(name));
    files.push(file);
    position += file.length;
  }
  const directory = Buffer.concat(entries);
  const end = Buffer.alloc(22);
  end.write('PK\x05\x06', 'latin1');
  end.writeUInt16LE(files.length, 8);
  end.writeUInt16LE(files.length, 10);
  end.writeUInt32LE(directory.length, 12);
  end.writeUInt32LE(position, 16);
  return Buffer.concat([...files, directory, end]);
}

const RELATIONS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
const HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n';

function relations(targets, base = RELATIONS) {
  return HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + targets.map(([type, target], pos) =>
    `<Relationship Id="rId${pos + 1}" Type="${base}/${type}" Target="${target}"/>`).join('') + '</Relationships>';
}

// sheets: [{name, xml (of sheetData), state, type, tail}]. options: strings (xml of the si elements), styles (xml), is1904.
function parts(sheets, options = {}) {
  const made = {
    '_rels/.rels': relations([['officeDocument', 'xl/workbook.xml']]),
    'xl/workbook.xml': HEAD + `<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="${RELATIONS}">` +
      (options.is1904 ? '<workbookPr date1904="1"/>' : '<workbookPr/>') + '<sheets>' + sheets.map((sheet, pos) =>
      `<sheet name="${sheet.name}" sheetId="${pos + 1}" ${sheet.state ? `state="${sheet.state}" ` : ''}r:id="rId${pos + 1}"/>`).join('') +
      '</sheets></workbook>',
    'xl/_rels/workbook.xml.rels': relations([...sheets.map((sheet, pos) => [sheet.type || 'worksheet', `worksheets/sheet${pos + 1}.xml`]),
      ...(options.strings ? [['sharedStrings', '/xl/sharedStrings.xml']] : []), ...(options.styles ? [['styles', 'styles.xml']] : [])])
  };
  sheets.forEach((sheet, pos) => {
    made[`xl/worksheets/sheet${pos + 1}.xml`] = HEAD + '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">' +
      `<sheetData>${sheet.xml}</sheetData>${sheet.tail || ''}</worksheet>`;
  });
  if (options.strings) {
    made['xl/sharedStrings.xml'] = HEAD + `<sst>${options.strings}</sst>`;
  }
  if (options.styles) {
    made['xl/styles.xml'] = HEAD + `<styleSheet>${options.styles}</styleSheet>`;
  }
  return made;
}

const book = (sheets, options) => zip(parts(sheets, options));
const inline = (text) => `<c t="inlineStr"><is><t>${text}</t></is></c>`;
const cellOf = (value) => value === '' ? '<c/>' : typeof value === 'number' ? `<c><v>${value}</v></c>` : inline(value);
const rowsXml = (rows) => rows.map((row) => `<row>${row.map(cellOf).join('')}</row>`).join('');
const oneSheet = (xml, options) => book([{ name: 'Sheet1', xml: xml }], options);

module.exports = { HEAD, book, inline, oneSheet, parts, relations, rowsXml, zip };
