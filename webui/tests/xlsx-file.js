/*
 * xlsx-file.js -- checks in a browser how webui.textList.readFile reads Excel files: cells, numbers, dates, sheets, limits
 * and refusals; then the four screens that take one, with a change of the sheet and "Fill another CSV or Excel file…". The
 * files are made here. It trains one small table and one forecast. Run: node webui/tests/xlsx-file.js http://127.0.0.1:PORT/
 * [FILE.xlsx]  (a server of its own with a throwaway --data-dir; the rows of FILE are printed)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const zlib = require('zlib');
const { chromium } = require('playwright');

const MAX_BLOCK_MS = 400;
const MAX_LARGE_MS = 15000;
const OLD = 'This is an old Excel file (.xls). In your spreadsheet program, save it as .xlsx or CSV UTF-8, then choose that file.';
const PASSWORD = 'This Excel file is protected with a password. Remove the password in your spreadsheet program, then choose it again.';
const DAMAGED = 'This Excel file could not be read. It may be damaged. Save it again in your spreadsheet program.';
const TOO_LARGE = 'This Excel file is too large when unpacked. Save the sheet you need as CSV UTF-8.';
const NO_RESULTS = 'This sheet has formulas without results. Open the file in your spreadsheet program, save it, then choose it again.';
const NO_UNPACK = 'This browser cannot open Excel files. Update it, or save the table as CSV UTF-8.';

// ---------------------------------------------------------------- making files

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
const oleFile = (text) => Buffer.concat([Buffer.from('d0cf11e0a1b11ae1', 'hex'), Buffer.alloc(504), Buffer.from(text, 'utf16le'), Buffer.alloc(100)]);

// ---------------------------------------------------------------- how a file is read

// What readFile gives in the page, or its error. sheetPos: also changes to that sheet.
function readIn(page, buffer, name = 'book.xlsx', sheetPos = null) {
  return page.evaluate(async ([base64, fileName, pos]) => {
    const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
    try {
      let file = await window.webui.textList.readFile(new File([bytes], fileName), true);
      file = pos === null ? file : await file.readSheet(pos);
      return JSON.parse(JSON.stringify(file));
    } catch (error) {
      return { error: error.message };
    }
  }, [buffer.toString('base64'), name, sheetPos]);
}

async function checkCells(page) {
  const rowsOf = async (...values) => {
    const file = await readIn(page, ...values);
    assert(file.rows, file.error);
    return file.rows;
  };

  // Texts, also with prefixes, comments and CDATA, and cells without "r".
  const strings = '<si><t>Name</t></si><si><r><rPr><b/></rPr><t>Rich </t></r><r><t xml:space="preserve">text</t></r><rPh sb="0" eb="1"><t>SKIP</t></rPh></si>' +
    '<si><t>a_x000D_b &amp; &#x20AC;&lt;_x005F_x000D_</t></si><si/>';
  const texts = await readIn(page, oneSheet('<row r="3"><c r="B3" t="s"><v>0</v></c><c t="s"><v>1</v></c></row><!-- <row> -->' +
    '<row r="5"><c r="A5" t="s"><v>2</v></c><c r="AA5" t="inlineStr"><is><r><t>in</t></r><r><t><![CDATA[<line>]]></t></r><rPh><t>SKIP</t></rPh></is></c></row>' +
    '<row><c t="b"><v>1</v></c><c t="b"><v>0</v></c><c t="e"><v>#N/A</v></c><c t="str"><f>A1</f><v>done</v></c><c t="str"><f>B1</f><v></v></c><c t="s"><v>3</v></c></row>' +
    '<row r="9"><c r="A9" s="0"/></row>', { strings: strings }));
  assert.strictEqual(texts.error, undefined);
  assert.strictEqual(texts.skippedLineCount, 2);
  assert.strictEqual(texts.columnCount, 27);
  assert.deepStrictEqual(texts.rows, [['', 'Name', 'Rich text'].concat(Array(24).fill('')), [],
    ['a\rb & €<_x000D_'].concat(Array(25).fill(''), 'in<line>'), ['TRUE', 'FALSE', '#N/A', 'done']]);
  assert.deepStrictEqual([texts.isTable, texts.separator, texts.decimalMark, texts.sheets, texts.sheetPos], [true, ',', '.', ['Sheet1'], 0]);

  // Numbers as a person typed them.
  assert.deepStrictEqual(await rowsOf(oneSheet('<row>' + ['0.30000000000000004', '1234567890123456', '12345678901234567890', '1E-7', '-1.5e+25', '100', '-0', '12.10'].map((number) =>
    `<c><v>${number}</v></c>`).join('') + '</row>')), [['0.3', '1234567890123456', '12345678901234567890', '1e-7', '-1.5e+25', '100', '0', '12.1']]);
  assert.deepStrictEqual(await page.evaluate(() => ['1e-7', '-1.5e+25'].map((text) => window.webui.csvTable.isNumber(text, '.'))), [true, true]);

  // A merged cell has its text once.
  assert.deepStrictEqual(await rowsOf(book([{ name: 'A', xml: '<row><c r="A1"><v>1</v></c><c r="B1"/><c r="C1"><v>2</v></c></row>',
    tail: '<mergeCells count="1"><mergeCell ref="A1:B1"/></mergeCells>' }])), [['1', '', '2']]);

  // Dates: [number, format or id of a built-in one, text].
  const dates = [[45322, 14, '2024-01-31'], [45322.586805555555, 22, '2024-01-31 14:05:00'], [0.586805555555556, 20, '14:05:00'],
    [45322, 22, '2024-01-31 00:00:00'], [45322.75, 14, '2024-01-31'], [1.5, 46, '1.5'], [0.5, 45, '12:00:00'], [45322, 0, '45322'], [45322, 31, '2024-01-31'],
    [45322, 'yyyy\\-mm\\-dd', '2024-01-31'], [45322, '[$-409]mmm\\ yy;@', '2024-01-31'], [45322.5, 'dd/mm/yyyy\\ hh:mm', '2024-01-31 12:00:00'],
    [0.25, 'h:mm AM/PM', '06:00:00'], [0.25, 'mm:ss.0', '06:00:00'], [1.25, '[h]:mm:ss', '1.25'], [1.25, '[mm]:ss', '1.25'], [5, '0 "days"', '5'],
    [5, '0\\ \\d', '5'], [5, '[Red]0.00', '5'], [5, '_-* #,##0.00_-;_-@_-', '5'], [5, '0.00E+00', '5'], [5, 'General', '5'], [45322, 'mmmm', '2024-01-31'],
    [1, 14, '1900-01-01'], [59, 14, '1900-02-28'], [61, 14, '1900-03-01'], [-1, 14, '-1'], [3000000, 14, '3000000'], [45321.999999, 22, '2024-01-31 00:00:00']];
  const custom = dates.filter((date) => typeof date[1] === 'string').map((date) => date[1]);
  const idOf = (format) => typeof format === 'number' ? format : 164 + custom.indexOf(format);
  const styles = '<numFmts>' + custom.map((format) => `<numFmt numFmtId="${idOf(format)}" formatCode="${format.replace(/"/g, '&quot;')}"/>`).join('') +
    '</numFmts><cellStyleXfs><xf numFmtId="14"/></cellStyleXfs><cellXfs>' + dates.map((date) => `<xf numFmtId="${idOf(date[1])}"/>`).join('') +
    '</cellXfs><dxfs><dxf><numFmt numFmtId="0" formatCode="yyyy"/></dxf></dxfs>';
  const dateCells = dates.map((date, pos) => `<c s="${pos}"><v>${date[0]}</v></c>`).join('');
  assert.deepStrictEqual((await rowsOf(oneSheet(`<row>${dateCells}</row>`, { styles: styles })))[0], dates.map((date) => date[2]));
  assert.deepStrictEqual((await rowsOf(oneSheet('<row><c s="0"><v>43860</v></c><c s="0"><v>0</v></c><c s="1"><v>43860.5</v></c></row>', { styles: styles, is1904: true })))[0],
    ['2024-01-31', '1904-01-01', '2024-01-31 12:00:00']);
  assert.deepStrictEqual((await rowsOf(oneSheet('<row><c s="7" t="d"><v>2024-01-31T14:05:00</v></c><c s="0" t="d"><v>2024-01-31T00:00:00.000</v></c>' +
    '<c s="1" t="d"><v>2024-01-31</v></c><c s="7" t="d"><v>14:05:00</v></c></row>', { styles: styles })))[0],
  ['2024-01-31 14:05:00', '2024-01-31', '2024-01-31 00:00:00', '14:05:00']);

  // Sheets: a chart is none, a hidden one shows only when there is no other, an empty one is passed over.
  const sheets = [{ name: 'Chart', xml: '', type: 'chartsheet' }, { name: 'Empty', xml: '' }, { name: 'A &amp; B', xml: rowsXml([['first']]) },
    { name: 'Secret', xml: rowsXml([['x']]), state: 'veryHidden' }, { name: 'Last', xml: rowsXml([['last']]) }];
  const several = await readIn(page, book(sheets), 'book.XLSM');
  assert.deepStrictEqual([several.sheets, several.sheetPos, several.rows], [['Empty', 'A & B', 'Last'], 1, [['first']]]);
  const other = await readIn(page, book(sheets), 'book.xlsx', 2);
  assert.deepStrictEqual([other.sheetPos, other.rows], [2, [['last']]]);
  assert.strictEqual((await readIn(page, book(sheets), 'book.xlsx', 0)).error, 'The sheet "Empty" is empty. Choose another sheet.');
  assert.deepStrictEqual((await readIn(page, book([sheets[3]]))).sheets, ['Secret']);

  // Stored parts, other prefixes and namespaces, and absolute addresses.
  assert.deepStrictEqual(await rowsOf(zip(parts([{ name: 'A', xml: rowsXml([['stored']]) }]), { isStored: true })), [['stored']]);
  const strict = 'http://purl.oclc.org/ooxml/officeDocument/relationships';
  assert.deepStrictEqual(await rowsOf(zip({
    '_rels/.rels': relations([['officeDocument', '/Book/w.xml']], strict),
    'book/w.xml': `<x:workbook xmlns:x="http://purl.oclc.org/ooxml/spreadsheetml/main" xmlns:q="${strict}"><x:sheets><x:sheet name='S' sheetId='1' q:id='rId1'/></x:sheets></x:workbook>`,
    'book/_rels/w.xml.rels': relations([['worksheet', '../data/s.xml']], strict),
    'data/s.xml': '<x:worksheet xmlns:x="a>b"><x:sheetData><x:row><x:c><x:v>7</x:v></x:c></x:row></x:sheetData></x:worksheet>'
  })), [['7']]);
}

async function checkRefusals(page) {
  const good = parts([{ name: 'A', xml: rowsXml([['text', 1]]) }]);
  const goodFile = zip(good);
  const broken = Buffer.from(goodFile);
  broken.fill(0x55, goodFile.indexOf('sheet1.xml') + 12, goodFile.indexOf('sheet1.xml') + 60);
  // 70 MB of spaces, and 40 MB in each of two shared parts and the sheet.
  const spaces = (megabytes) => Buffer.alloc(megabytes * 1024 * 1024, 0x20);
  const padded = (name, megabytes, from = good) => Object.assign({}, from, { [name]: Buffer.concat([Buffer.from(from[name]), spaces(megabytes)]) });
  const withShared = parts([{ name: 'A', xml: rowsXml([['text']]) }], { strings: '<si/>', styles: '<cellXfs/>' });
  const cases = [
    ['old name', Buffer.from('x'), OLD, 'book.xls'], ['old content', oleFile('Workbook'), OLD], ['password', oleFile('EncryptedPackage'), PASSWORD],
    ['no zip', Buffer.from('Name,Age\n'), DAMAGED], ['empty', Buffer.alloc(0), DAMAGED], ['cut', goodFile.subarray(0, goodFile.length - 30), DAMAGED],
    ['broken data', broken, DAMAGED], ['zip64', zip(good, { isZip64: true }), DAMAGED],
    ['doctype', zip(Object.assign({}, good, { 'xl/worksheets/sheet1.xml': '<!DOCTYPE a [<!ENTITY b "c">]>' + good['xl/worksheets/sheet1.xml'].slice(HEAD.length) })), DAMAGED],
    ['open tag', oneSheet('<row><c>'), DAMAGED], ['no such text', oneSheet('<row><c t="s"><v>4</v></c></row>'), DAMAGED],
    ['no sheet', zip(Object.fromEntries(Object.entries(good).slice(0, 3))), DAMAGED],
    ['large part', zip(padded('xl/worksheets/sheet1.xml', 70)), TOO_LARGE],
    ['false size', zip(padded('xl/worksheets/sheet1.xml', 70), { statedSize: 1000 }), TOO_LARGE],
    ['large together', zip(padded('xl/worksheets/sheet1.xml', 40, padded('xl/styles.xml', 40, padded('xl/sharedStrings.xml', 40, withShared)))), TOO_LARGE],
    ['many cells', oneSheet('<row>' + '<c><v>1</v></c>'.repeat(1000) + '</row>' + ('<row>' + '<c><v>1</v></c>'.repeat(1000) + '</row>').repeat(1000)), TOO_LARGE],
    ['far cells', oneSheet('<row><c r="XFD1"><v>1</v></c></row>' + '<row><c><v>1</v></c></row>'.repeat(5000)), TOO_LARGE],
    ['one long text in many cells', oneSheet('<row>' + '<c t="s"><v>0</v></c>'.repeat(200) + '</row>', { strings: `<si><t>${'x'.repeat(1048576)}</t></si>` }), TOO_LARGE],
    ['no result', oneSheet('<row><c><v>1</v></c><c><f>A1+1</f><v/></c></row>'), NO_RESULTS],
    ['no text', oneSheet('<row><c t="inlineStr"><is><t> </t></is></c></row>'), 'This file is empty. Choose another file.'],
    ['large file', Buffer.alloc(20 * 1024 * 1024 + 1), 'This file is larger than 20 MB. Split it into smaller files.']
  ];
  for (const [label, buffer, sentence, name] of cases) {
    assert.strictEqual((await readIn(page, buffer, name)).error, sentence, label);
  }
  // A false size alone does not matter.
  assert.deepStrictEqual((await readIn(page, zip(good, { statedSize: 5 }))).rows, [['text', '1']]);
  await page.evaluate(() => {
    window.keptStream = window.DecompressionStream;
    window.DecompressionStream = function () { throw new TypeError('no such format'); };
  });
  assert.strictEqual((await readIn(page, goodFile)).error, NO_UNPACK);
  await page.evaluate(() => { window.DecompressionStream = window.keptStream; });
}

// ---------------------------------------------------------------- the screens

const fileOf = (name, buffer) => ({ name: name, mimeType: 'application/octet-stream', buffer: buffer });
const person = (row) => [18 + (row * 7) % 50, ['Oslo', 'Bergen'][row % 2], row % 10 === 9 ? '' : row % 2 ? 'No' : 'Yes'];
const peopleRows = [['Age', 'City', 'Stays']].concat(Array.from({ length: 120 }, (unused, row) => person(row)));

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const textOf = async (id) => (await page.locator('#' + id).textContent()).trim();
    const waitText = (id, text) => page.waitForFunction(([elementId, expected]) =>
      document.getElementById(elementId).textContent.trim() === expected, [id, text], { timeout: 20000 });
    const open = async (screen) => {
      await page.goto(new URL('#' + screen, process.argv[2]).href);
      await page.locator('#screen-' + screen).waitFor();
    };

    await open('forecast');
    if (process.argv[3]) {
      const file = await readIn(page, fs.readFileSync(process.argv[3]), process.argv[3]);
      console.log(JSON.stringify([file.error, file.sheets, file.skippedLineCount, file.rows]));
    }
    await checkCells(page);
    await checkRefusals(page);
    console.log('cells and refusals: OK');

    // Forecast a Column: small numbers with an exponent, dates with midnight, two empty rows above; the first sheet is too wide.
    const styles = '<cellXfs><xf numFmtId="0"/><xf numFmtId="22"/></cellXfs>';
    const daily = (dayCount, factor) => '<row r="3">' + inline('Day') + inline('Amount') + '</row>' + Array.from({ length: dayCount }, (unused, day) =>
      `<row><c s="1"><v>${45292 + day}</v></c><c><v>${(5 + day % 7) * factor}</v></c></row>`).join('');
    const amounts = book([{ name: 'Wide', xml: '<row><c r="ALM1"><v>1</v></c></row>' }, { name: 'Small', xml: daily(140, 1e-7) }, { name: 'Notes', xml: rowsXml([['only a text']]) }, { name: 'Empty', xml: '' },
      { name: 'Large', xml: daily(150, 10) }], { styles: styles });
    await page.setInputFiles('#forecast-file', fileOf('amounts.xlsx', amounts));
    await waitText('forecast-file-size', '140 rows, 2 columns');
    assert.deepStrictEqual(await page.locator('#forecast-sheet option').allTextContents(), ['Wide', 'Small', 'Notes', 'Empty', 'Large']);
    assert.strictEqual(await page.locator('#forecast-sheet').inputValue(), '1');
    assert(await page.locator('#forecast-decimal-box').isHidden());
    assert.strictEqual(await textOf('forecast-file-note'), '');
    assert((await textOf('forecast-plan')).startsWith('Learns from 140 rows (2024-01-01 00:00:00 to 2024-05-19 00:00:00)'), await textOf('forecast-plan'));
    await page.locator('#forecast-sheet').selectOption('4');
    await waitText('forecast-file-size', '150 rows, 2 columns');
    await page.locator('#forecast-sheet').selectOption('0');
    await waitText('forecast-file-error', 'A file can have up to 1,000 columns here. This file has 1,001. Remove some in the file.');
    await page.locator('#forecast-sheet').selectOption('3');
    await waitText('forecast-file-error', 'The sheet "Empty" is empty. Choose another sheet.');
    assert.strictEqual(await page.locator('#forecast-sheet').inputValue(), '4', 'back to the sheet before');
    assert(await page.locator('#forecast-submit').isEnabled());
    // Of two changes in a row the last one counts, and nothing can be sent before it is read.
    assert(await page.evaluate(() => {
      const select = document.getElementById('forecast-sheet');
      ['2', '1'].forEach((value) => {
        select.value = value;
        select.dispatchEvent(new Event('change'));
      });
      return document.getElementById('forecast-submit').disabled;
    }));
    await waitText('forecast-file-size', '140 rows, 2 columns');
    assert.strictEqual(await textOf('forecast-file-error'), '');
    await page.locator('#forecast-submit').click();
    await page.locator('#forecast-rows tbody tr').first().waitFor({ timeout: 40000 });
    assert.strictEqual(await page.locator('#forecast-rows tbody td').first().textContent(), '2024-05-20 00:00:00');
    await page.setInputFiles('#forecast-file', fileOf('a.ods', Buffer.from('x')));
    await waitText('forecast-file-error', 'This is not a CSV or Excel file. In your spreadsheet program, save the table as "CSV UTF-8", then choose that file.');
    // A CSV file has no sheets.
    await page.setInputFiles('#forecast-file', fileOf('a.csv', Buffer.from('A,B\n1.5,2\n')));
    await waitText('forecast-file-size', '1 row, 2 columns');
    assert(await page.locator('#forecast-sheet-box').isHidden());
    assert(await page.locator('#forecast-decimal-box').isVisible());

    // Predict a Column, and the fill file with a change of its sheet.
    await open('predict-column');
    await page.setInputFiles('#predict-column-file', fileOf('people.xls', Buffer.from('x')));
    await waitText('predict-column-file-error', OLD);
    await page.setInputFiles('#predict-column-file', fileOf('people.xlsx', book([{ name: 'Notes', xml: rowsXml([['a text']]) }, { name: 'People', xml: rowsXml(peopleRows) }])));
    await waitText('predict-column-file-size', '1 row, 1 column');
    await page.locator('#predict-column-sheet').selectOption({ label: 'People' });
    await waitText('predict-column-file-size', '120 rows, 3 columns');
    await page.locator('#predict-column-submit').click();
    await page.locator('#predict-column-fill-choose').waitFor({ timeout: 40000 });
    const newPeople = [['City', 'Age']].concat(Array.from({ length: 6 }, (unused, row) => [row % 2 ? 'Oslo' : 'Bergen', 30.5 + row]));
    await page.setInputFiles('#predict-column-fill-file', fileOf('new.xlsx', book([{ name: 'Other', xml: rowsXml([['Price'], [3]]) },
      { name: 'Two', xml: rowsXml(newPeople.slice(0, 3)) }, { name: 'Six', xml: rowsXml(newPeople) }])));
    await waitText('predict-column-fill-detail', '2 rows · 2 cells of "Stays" to fill');
    assert(await page.locator('#predict-column-fill-decimal-box').isHidden());
    await page.locator('#predict-column-fill-sheet').selectOption('0');
    await waitText('predict-column-fill-error', 'This file has no column "Age", "City". The predictor needs them under the same name.');
    assert.strictEqual(await page.locator('#predict-column-fill-sheet').inputValue(), '1');
    await page.locator('#predict-column-fill-sheet').selectOption('2');
    await waitText('predict-column-fill-detail', '6 rows · 6 cells of "Stays" to fill');
    await page.locator('#predict-column-fill-submit').click();
    await page.waitForFunction(() => document.getElementById('predict-column-fill').hidden &&
      document.querySelectorAll('#predict-column-rows tbody tr').length === 6, null, { timeout: 20000 });

    // Sort Texts and Make a Table from Texts.
    const messages = book([{ name: 'Numbers', xml: rowsXml([['Id', 'Price'], [1, 2.5]]) },
      { name: 'Messages', xml: rowsXml([['Id', 'Text'], [1, 'A long text'], ['', ''], [2, 'Another text']]) }]);
    for (const screen of ['sort-texts', 'text-table']) {
      await open(screen);
      await page.setInputFiles(`#${screen}-file`, fileOf('messages.xlsx', messages));
      await waitText(screen + '-file-name', 'messages.xlsx');
      await page.locator(`#${screen}-sheet`).selectOption({ label: 'Messages' });
      await waitText(screen + '-count', '2 texts');
      assert.strictEqual(await page.locator(`#${screen}-column option:checked`).textContent(), 'Text');
      assert.deepStrictEqual(await page.locator(`#${screen}-preview li`).allTextContents(), ['A long text', 'Another text']);
      assert.strictEqual(await textOf(screen + '-file-note'), '1 row without a text gets no answer; it stays in the saved CSV file.');
      await page.locator(`#${screen}-type`).click();
      assert(await page.locator(`#${screen}-typed`).isVisible());
    }

    // A sheet near the limits, half of its texts shared. The longest block of the page counts until the file is read.
    const large = oneSheet(Array.from({ length: 20000 }, (unused, row) => `<row r="${row + 1}">` + Array.from({ length: 40 }, (alsoUnused, pos) =>
      `<c r="${String.fromCharCode(...(pos < 26 ? [65 + pos] : [65, 39 + pos]))}${row + 1}"` + (pos % 2 ? ` t="s"><v>${(row * 7 + pos) % 5000}</v></c>`
        : ` s="0"><v>${(row * (pos + 3)) % 977 + 0.25}</v></c>`)).join('') + '</row>').join(''),
    { strings: Array.from({ length: 5000 }, (unused, pos) => `<si><t>Text number ${pos}</t></si>`).join('') });
    const timed = await page.evaluate(async (base64) => {
      const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
      let longestMs = 0;
      let last = performance.now();
      const timer = setInterval(() => {
        longestMs = Math.max(longestMs, performance.now() - last);
        last = performance.now();
      }, 5);
      const start = performance.now();
      const file = await window.webui.textList.readFile(new File([bytes], 'large.xlsx'));
      clearInterval(timer);
      const readMs = performance.now() - start;
      window.webui.csvTable.create(file, true);
      return { readMs: readMs, longestMs: longestMs, tableMs: performance.now() - start - readMs, rows: file.rows.length, last: file.rows[19999][39] };
    }, large.toString('base64'));
    console.log('20,000 x 40 cells, ' + (large.length / 1048576).toFixed(1) + ' MB: ' + JSON.stringify(timed));
    assert.deepStrictEqual([timed.rows, timed.last], [20000, 'Text number 32']);
    assert(timed.longestMs < MAX_BLOCK_MS && timed.readMs < MAX_LARGE_MS);

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
