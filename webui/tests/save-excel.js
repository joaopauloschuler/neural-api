/*
 * save-excel.js -- checks "Save as Excel" in a browser: which cells become numbers, the texts that XML or Excel cannot hold,
 * the ZIP file, the heading, both refusals, then Find Duplicates with its ticks and 20,000 rows, and Forecast a Column. The
 * saved files are read back with webui.xlsxFile. Run: node webui/tests/save-excel.js http://127.0.0.1:PORT/ [FOLDER]  (a
 * server of its own with a throwaway --data-dir; FOLDER gets the saved files)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const { chromium } = require('playwright');

const MAX_BLOCK_MS = 700;
const MANY_ROWS = 20000;
const SCREENS = ['sort-texts', 'label-texts', 'text-table', 'predict-column', 'forecast', 'find-duplicates', 'match-tables', 'stack-tables',
  'group-rows', 'unusual-rows', 'table-totals'];

const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });

// {name: text} of the parts, which are not packed; checks the place, the size and the checksum of each.
function partsOf(file) {
  const end = file.length - 22;
  assert.strictEqual(file.readUInt32LE(end), 0x06054b50);
  const parts = {};
  let entry = file.readUInt32LE(end + 16);
  for (let left = file.readUInt16LE(end + 10); left > 0; left--) {
    assert.strictEqual(file.readUInt32LE(entry), 0x02014b50);
    const size = file.readUInt32LE(entry + 24);
    const nameSize = file.readUInt16LE(entry + 28);
    const place = file.readUInt32LE(entry + 42);
    assert.strictEqual(file.readUInt32LE(place), 0x04034b50);
    assert(file.subarray(place + 6, place + 30).equals(file.subarray(entry + 8, entry + 32)), 'both headers are the same');
    const content = file.subarray(place + 30 + nameSize, place + 30 + nameSize + size);
    assert.strictEqual(file.readUInt32LE(entry + 16), zlib.crc32(content));
    parts[file.toString('utf8', entry + 46, entry + 46 + nameSize)] = content.toString('utf8');
    entry += 46 + nameSize;
  }
  assert.strictEqual(entry, end);
  return parts;
}

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const waitText = (selector, text, timeout = 20000) => page.waitForFunction(([wanted, part]) =>
      document.querySelector(wanted).textContent.includes(part), [selector, text], { timeout: timeout });

    // {name, rows, sheet} of the file a click saves.
    async function saved(click) {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      const file = fs.readFileSync(await download.path());
      if (process.argv[3]) {
        fs.writeFileSync(path.join(process.argv[3], download.suggestedFilename()), file);
      }
      const rows = await page.evaluate(async (bytes) => {
        const binary = atob(bytes);
        const book = await window.webui.xlsxFile.read(Uint8Array.from(binary, (char) => char.charCodeAt(0)).buffer);
        return book.sheets.map((sheet) => sheet.name).join() === 'Table' ? book.rowsOf(0) : null;
      }, file.toString('base64'));
      return { name: download.suggestedFilename(), rows: rows, sheet: partsOf(file)['xl/worksheets/sheet1.xml'], parts: partsOf(file) };
    }
    const write = (rows) => saved(() => page.evaluate((values) => window.webui.xlsxWrite.save(values.map((row) =>
      row.map((value) => ({ csv: '', value: value }))), 'written.xlsx'), rows));
    const isNumberCell = (sheet, place) => new RegExp('<c r="' + place + '"><v>-?\\d').test(sheet);

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.waitForFunction(() => window.webui && window.webui.xlsxWrite);
    for (const prefix of SCREENS) {
      const [csv, excel] = await page.evaluate((name) => [name + '-save', name + '-save-excel'].map((id) => {
        const button = document.getElementById(id);
        return [button.textContent.trim(), button.getAttribute('aria-describedby'), button.nextElementSibling && button.nextElementSibling.id];
      }), prefix);
      assert.deepStrictEqual([csv[0], csv[2], excel[0], excel[1]], ['Save CSV', prefix + '-save-excel', 'Save as Excel', csv[1]]);
    }

    // Which cells become numbers. The field of the CSV file does not depend on it.
    const values = (mark, cells) => page.evaluate(([shownMark, texts]) => texts.map((text) =>
      window.webui.csvTable.fileCell(text, shownMark).value), [mark, cells]);
    const kept = ['', '007', '-007', '+5', '1234567890123456', '1000000000000000', '12E3', '12e+3', '1e31', '1e-320', '-0', 'x', '5 ', '1,234.5', '2024-01-31'];
    for (const mark of ['.', ',']) {
      assert.deepStrictEqual(await values(mark, kept), kept);
    }
    assert.deepStrictEqual(await values('.', ['-5', '0', '3.5', '0.050', '123456789012345', '1.5E3', '1e-5', '3,5']), [-5, 0, 3.5, 0.05, 123456789012345, 1500, 0.00001, '3,5']);
    assert.deepStrictEqual(await values(',', ['-5', '3,5', '1,234', '3.5']), [-5, 3.5, 1.234, '3.5']);
    const madeValues = (cells) => page.evaluate((texts) => {
      const cell = window.webui.csvTable.fileCellMaker(texts.map((text) => [text]));
      return texts.map((text) => cell(text).value);
    }, cells);
    assert.deepStrictEqual(await madeValues(['1,234', '1.234', '7']), ['1,234', '1.234', 7]);
    assert.deepStrictEqual(await madeValues(['3,5', '1,234', '7']), [3.5, 1.234, 7]);
    assert.deepStrictEqual(await madeValues(['3.5', '1,234', '7']), [3.5, '1,234', 7]);
    assert.deepStrictEqual(await madeValues([]), []);
    assert.deepStrictEqual(await page.evaluate(() => ['3,5', '-5', '=1', '007'].map((text) => window.webui.csvTable.fileCell(text, ',').csv)),
      ['"3,5"', '-5', '"\'=1"', '007']);

    // Texts come back as they were, but for what XML and Excel cannot hold.
    const heading = Array.from({ length: 28 }, (unused, pos) => 'Column ' + (pos + 1));
    const texts = ['=1+1', '-5', '007', '\u{1F600} é', ' two  spaces ', 'a\nb', 'a\r\nb\rc', 'a\u0000\u0001b\ud83d\uffffc', '_x000D_', '_x0041_x0042_', '_x00', '<b>&amp;"\'</b>', ']]>', '\t', '\u0002'];
    const written = await write([heading, texts, [], [1, -2.5, 1e-7, 1e21, '']]);
    const sheetTexts = texts.slice();
    sheetTexts[6] = 'a\nb\nc';
    sheetTexts[7] = 'abc';
    sheetTexts.pop();
    assert.deepStrictEqual(written.rows, [heading, sheetTexts, [], ['1', '-2.5', '1e-7', '1e+21']]);
    assert(written.sheet.includes('<c r="AB1" s="1" t="inlineStr">') && !written.sheet.includes('r="O2"') && !written.sheet.includes('r="E4"'));
    assert(written.sheet.includes('<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'));
    assert.strictEqual((written.sheet.match(/ s="1"/g) || []).length, heading.length);
    assert.strictEqual(/<cellXfs[^>]*>(?:<xf [^>]*>)<xf [^>]*fontId="(\d)"/.exec(written.parts['xl/styles.xml'])[1], '1');
    assert(/<fonts[^>]*><font>(?!<b\/>).*?<\/font><font><b\/>/.test(written.parts['xl/styles.xml']));
    await waitText('#job-announcer', 'Excel file saved.');

    // Both refusals; a cell just inside the limit is written.
    const refusal = (code) => page.evaluate(async (makeRows) => {
      const rows = new Function('return ' + makeRows)();
      return window.webui.xlsxWrite.save(rows, 'refused.xlsx').then(() => '', (error) => error.message);
    }, code);
    const cell = (text) => '{ value: ' + text + ' }';
    assert.strictEqual(await refusal(`[[${cell("'Id'")}, ${cell("'Notes'")}]].concat(Array.from({ length: 20 }, (unused, row) => [${cell('row')}, ${cell("'x'.repeat(row === 11 ? 32768 : 5)")}]))`),
      'Row 12, column "Notes" has more than 32,767 characters, the most an Excel cell can hold. Save CSV instead.');
    assert.strictEqual(await refusal(`[[${cell("'x'.repeat(32768)")}]]`), 'The name of column 1 has more than 32,767 characters, the most an Excel cell can hold. Save CSV instead.');
    assert.strictEqual(await refusal('Array(1048577).fill([])'), 'This table has more rows than an Excel sheet can hold (1,048,576). Save CSV instead.');
    assert.strictEqual((await write([['Notes'], ['x'.repeat(32766) + '\r\n']])).rows[1][0].length, 32767);

    async function run(prefix) {
      const before = await page.locator(prefix + 'saved').inputValue();
      await page.locator(prefix + 'submit').click();
      await page.waitForFunction(([selector, value]) => document.querySelector(selector + 'saved').value !== value &&
        !document.querySelector(selector + 'save-excel').disabled && document.querySelector(selector + 'result-body').offsetParent !== null,
      [prefix, before], { timeout: 90000 });
    }

    // Find Duplicates leaves out the ticked rows; a table that a sheet cannot hold is refused beside the buttons.
    const duplicates = '#find-duplicates-';
    const press = (prefix) => () => page.locator(prefix + 'save-excel').click();
    await page.goto(new URL('#find-duplicates', process.argv[2]).href);
    await page.setInputFiles(duplicates + 'file', csvFile('customers.csv', ['Id;Name;Price', '007;Maria Silva;3,5', '008;maria silva;1,234', '9;=1+1;-5']));
    await waitText(duplicates + 'file-name', 'customers.csv');
    await page.locator(duplicates + 'column').selectOption('1');
    await run(duplicates);
    assert((await page.locator(duplicates + 'save-note').textContent()).startsWith('The saved file has all 3 columns of your file. In the CSV file, a text that starts'));
    const everyRow = await saved(press(duplicates));
    assert.strictEqual(everyRow.name, 'customers.xlsx');
    assert.deepStrictEqual(everyRow.rows, [['Id', 'Name', 'Price'], ['007', 'Maria Silva', '3.5'], ['008', 'maria silva', '1.234'], ['9', '=1+1', '-5']]);
    assert.deepStrictEqual(['A2', 'C2', 'A4', 'B4', 'C4'].map((place) => isNumberCell(everyRow.sheet, place)), [false, true, true, false, true]);
    await page.locator(duplicates + 'row-1').check();
    const cleaned = await saved(press(duplicates));
    assert.strictEqual(cleaned.name, 'customers-cleaned.xlsx');
    assert.deepStrictEqual(cleaned.rows.map((row) => row[0]), ['Id', '007', '9']);
    await page.setInputFiles(duplicates + 'file', csvFile('long.csv', ['Name,Notes', 'Ann,short', 'ann,' + 'long '.repeat(7000)]));
    await waitText(duplicates + 'file-name', 'long.csv');
    await page.locator(duplicates + 'column').selectOption('0');
    await run(duplicates);
    await page.locator(duplicates + 'save-excel').click();
    await waitText(duplicates + 'action-error', 'Row 2, column "Notes" has more than 32,767 characters, the most an Excel cell can hold. Save CSV instead.');
    await page.locator(duplicates + 'row-1').check();
    assert.strictEqual((await saved(press(duplicates))).rows.length, 2);
    assert.strictEqual(await page.locator(duplicates + 'action-error').textContent(), '');
    // Save CSV, which the sentence asks for, takes it away.
    await page.locator(duplicates + 'row-1').uncheck();
    await page.locator(duplicates + 'save-excel').click();
    await waitText(duplicates + 'action-error', 'Save CSV instead.');
    await Promise.all([page.waitForEvent('download'), page.locator(duplicates + 'save').click()]);
    assert.strictEqual(await page.locator(duplicates + 'action-error').textContent(), '');

    // Many rows: the page keeps reacting.
    await page.setInputFiles(duplicates + 'file', csvFile('many.csv', ['Text,A,B,C,D,E,F,G,H,I'].concat(Array.from({ length: MANY_ROWS }, (unused, row) =>
      ['Item ' + row % 10000, row, row / 8, 'words and more ' + row, '0' + row, -row, 'x', 'a & b', row % 7, '2024-01-31'].join(',')))));
    await waitText(duplicates + 'file-name', 'many.csv');
    await page.locator(duplicates + 'column').selectOption('0');
    await run(duplicates);
    await page.evaluate(() => {
      let last = performance.now();
      window.longestMs = 0;
      setInterval(() => {
        window.longestMs = Math.max(window.longestMs, performance.now() - last);
        last = performance.now();
      }, 5);
    });
    // A second click while the file is made does nothing; the button keeps the focus.
    let downloadCount = 0;
    page.on('download', () => downloadCount++);
    const [download, whileSaving] = await Promise.all([page.waitForEvent('download'), page.locator(duplicates + 'save-excel').evaluate((button) => {
      button.focus();
      button.click();
      button.click();
      return [button.getAttribute('aria-disabled'), document.activeElement === button];
    })]);
    assert.deepStrictEqual(whileSaving, ['true', true]);
    await page.waitForFunction((selector) => document.querySelector(selector).getAttribute('aria-disabled') === 'false', duplicates + 'save-excel');
    assert.strictEqual(downloadCount, 1);
    const longestMs = await page.evaluate(() => window.longestMs);
    const many = fs.readFileSync(await download.path());
    console.log(MANY_ROWS.toLocaleString('en-US') + ' rows of 10 cells: longest block ' + Math.round(longestMs) + ' ms, ' + (many.length / 1e6).toFixed(1) + ' MB');
    assert.strictEqual(partsOf(many)['xl/worksheets/sheet1.xml'].match(/<row /g).length, MANY_ROWS + 1);
    assert(longestMs < MAX_BLOCK_MS);

    // Forecast a Column: numbers with a decimal comma; "+1" stays a text.
    const forecast = '#forecast-';
    await page.goto(new URL('#forecast', process.argv[2]).href);
    await page.setInputFiles(forecast + 'file', csvFile('sales.csv', ['Shop;Sales'].concat(Array.from({ length: 120 }, (unused, row) =>
      'S' + row + ';' + (100 + 10 * Math.sin(row / 3)).toFixed(2).replace('.', ',')))));
    await waitText(forecast + 'file-size', '120 rows');
    await page.locator(forecast + 'label').selectOption({ label: 'Shop' });
    await page.locator(forecast + 'order-last').check();
    await run(forecast);
    const table = await saved(press(forecast));
    assert.strictEqual(table.name, 'sales-forecast.xlsx');
    assert.deepStrictEqual(table.rows[0].slice(-4), ['Sales', 'Forecast', 'Lowest likely', 'Highest likely']);
    assert(isNumberCell(table.sheet, 'B2') && table.rows[2][1] === '103.27');
    assert.strictEqual(table.rows[121][0], '+1');
    assert(['C122', 'D122', 'E122'].every((place) => isNumberCell(table.sheet, place)) && !table.sheet.includes('r="B122"'));

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
