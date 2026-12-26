/*
 * wide-csv.js -- checks in a browser that Predict a Column (also "Fill another CSV or Excel file…") and Forecast a Column refuse a
 * CSV file with too many columns at once and keep the file chosen before, and that empty columns at the end do not count.
 * It trains one small table. Run: node webui/tests/wide-csv.js http://127.0.0.1:PORT/  (a server of its own with a throwaway
 * --data-dir)
 */
'use strict';

const assert = require('assert');
const { chromium } = require('playwright');

const WIDE = 16384;
const MAX_REFUSAL_MS = 1000;

function csvFile(name, lines) {
  return { name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\n') + '\n') };
}

// columnCount columns named by nameOf, numbers in the first filledCount.
function table(name, columnCount, rowCount, nameOf, filledCount = columnCount) {
  const columns = Array.from({ length: columnCount }, (unused, pos) => pos);
  return csvFile(name, [columns.map((pos) => pos < filledCount ? nameOf(pos) : '').join(',')].concat(
    Array.from({ length: rowCount }, (unused, row) => columns.map((pos) => pos < filledCount ? (row * (pos + 3)) % 17 + 0.5 : '').join(','))));
}

const numbered = (pos) => 'C' + pos;
const wideFiles = [
  table('equal.csv', WIDE, 20, () => 'Price'),
  table('empty.csv', WIDE, 20, () => ''),
  table('distinct.csv', WIDE, 20, numbered)
];
const tooWideFile = table('too-wide.csv', 20000, 2, numbered);
const TOO_WIDE_TEXT = 'This file has 20,000 columns; up to 16,384 can be read. Remove some in the file.';

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));

    const textOf = (id) => page.locator('#' + id).textContent();

    // The time in the page from the choice of the file to its error.
    async function checkRefused(inputId, errorId, file, sentence) {
      await page.evaluate(([input, error]) => {
        window.refusalMs = new Promise((resolve) => {
          let start = 0;
          document.getElementById(input).addEventListener('change', () => { start = performance.now(); }, { once: true, capture: true });
          const observer = new MutationObserver(() => {
            if (start && document.getElementById(error).textContent.trim()) {
              observer.disconnect();
              resolve(performance.now() - start);
            }
          });
          observer.observe(document.getElementById(error), { childList: true, subtree: true, characterData: true });
        });
      }, [inputId, errorId]);
      await page.setInputFiles('#' + inputId, file);
      const ms = await page.evaluate(() => window.refusalMs);
      console.log(inputId + ', ' + file.name + ': refused after ' + Math.round(ms) + ' ms');
      assert.strictEqual((await textOf(errorId)).trim(), sentence);
      assert(ms < MAX_REFUSAL_MS, 'refused after ' + ms + ' ms');
    }

    async function chooseTaken(prefix, file, sizeText) {
      await page.setInputFiles('#' + prefix + '-file', file);
      await page.waitForFunction(([id, name]) => document.getElementById(id).textContent === name, [prefix + '-file-name', file.name]);
      assert.strictEqual(await textOf(prefix + '-file-size'), sizeText);
      assert.strictEqual((await textOf(prefix + '-file-error')).trim(), '');
    }

    async function checkScreen(prefix, sentenceOf, slightlyWide) {
      for (const file of wideFiles) {
        await checkRefused(prefix + '-file', prefix + '-file-error', file, sentenceOf('16,384'));
      }
      assert(await page.locator('#' + prefix + '-table').isHidden(), 'no table after a refused first file');
      await chooseTaken(prefix, table('good.csv', 3, 120, numbered), '120 rows, 3 columns');
      for (const [file, sentence] of [[wideFiles[0], sentenceOf('16,384')], [slightlyWide.file, sentenceOf(slightlyWide.count)],
        [tooWideFile, TOO_WIDE_TEXT]]) {
        await checkRefused(prefix + '-file', prefix + '-file-error', file, sentence);
        assert.strictEqual(await textOf(prefix + '-file-name'), 'good.csv', 'the file before stays');
        assert.strictEqual((await textOf(prefix + '-submit-reason')).trim(), '', 'the file before can be used');
      }
    }

    await page.goto(new URL('#forecast', process.argv[2]).href);
    await page.locator('#forecast-drop').waitFor();
    await checkScreen('forecast', (columns) => 'A file can have up to 1,000 columns here. This file has ' + columns + '. Remove some in the file.',
      { file: table('1200.csv', 1200, 20, numbered), count: '1,200' });
    await chooseTaken('forecast', table('1000.csv', 1000, 20, numbered), '20 rows, 1,000 columns');

    const predictSentence = (columns) => 'A table can have up to 50 columns. This file has ' + columns + '. Remove some in the file.';
    await page.goto(new URL('#predict-column', process.argv[2]).href);
    await page.locator('#predict-column-drop').waitFor();
    await checkScreen('predict-column', predictSentence, { file: table('60.csv', 60, 60, numbered), count: '60' });
    await chooseTaken('predict-column', table('trailing.csv', 60, 60, numbered, 45), '60 rows, 45 columns');
    // A column with a name but no values counts.
    await chooseTaken('predict-column', csvFile('named.csv', ['A,B,Empty,,'].concat(Array(60).fill('1,2,,,'))), '60 rows, 3 columns');

    // The predictor of C0 knows its last column only by its place, "Column 3".
    await chooseTaken('predict-column', table('good.csv', 3, 120, (pos) => pos === 2 ? '' : 'C' + pos), '120 rows, 3 columns');
    await page.locator('#predict-column-target').selectOption('0');
    await page.locator('#predict-column-submit').click();
    await page.locator('#predict-column-fill-choose').waitFor({ timeout: 40000 });
    const fill = ['predict-column-fill-file', 'predict-column-fill-error'];
    await checkRefused(...fill, wideFiles[1], predictSentence('16,384'));
    assert(await page.locator('#predict-column-fill').isHidden());
    await page.setInputFiles('#predict-column-fill-file',
      csvFile('fill.csv', ['C0,C1' + ','.repeat(58)].concat(Array(5).fill(',1.5' + ','.repeat(58)))));
    await page.locator('#predict-column-fill').waitFor();
    assert.strictEqual((await textOf('predict-column-fill-error')).trim(), '');
    for (const file of [wideFiles[0], table('60.csv', 60, 60, numbered)]) {
      await checkRefused(...fill, file, predictSentence(file === wideFiles[0] ? '16,384' : '60'));
      assert.strictEqual(await textOf('predict-column-fill-name'), 'fill.csv', 'the fill file before stays');
      assert(await page.locator('#predict-column-fill-submit').isEnabled());
    }
    await page.locator('#predict-column-fill-submit').click();
    // The table of fill.csv, five rows, takes the place of the first one.
    await page.waitForFunction(() => document.getElementById('predict-column-fill').hidden &&
      (document.getElementById('predict-column-box').textContent.match(/Predicted/g) || []).length === 5, null, { timeout: 20000 });
    assert.deepStrictEqual(await page.locator('#predict-column-rows th').allTextContents(), ['Row', 'C0', 'C1', 'Column 3']);

    // Sort Texts reads files the same way: the longest text is found although the rows have more cells.
    await page.goto(new URL('#sort-texts', process.argv[2]).href);
    await page.setInputFiles('#sort-texts-file', csvFile('texts.csv', ['Id,Text,,', '1,A long text,,', '2,Another text,,']));
    await page.waitForFunction(() => document.getElementById('sort-texts-file-name').textContent === 'texts.csv');
    assert.strictEqual(await page.locator('#sort-texts-column').inputValue(), '1');
    assert.strictEqual(await page.locator('#sort-texts-column option').count(), 2);

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
