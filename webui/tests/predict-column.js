/*
 * predict-column.js -- checks the Predict a Column screen in a browser: a run on a CSV file, the sentence about its quality,
 * a value that is too rare, the saved CSV file, a table filled by an earlier predictor, a row to try, and a column that
 * nothing tells about. Run: node webui/tests/predict-column.js http://127.0.0.1:PORT/  (a server of its own with a throwaway
 * --data-dir)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const { chromium } = require('playwright');

const ROWS = 200;
const EMPTY_EVERY = 10;
const PREFIX = '#predict-column-';

const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const textOf = (id) => el(id).textContent();
    const waitText = (id, text) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: 20000 });

    // Drags a file over the screen, away from both drop areas, and drops it; returns which of the areas lit up.
    const dropBeside = (name, text) => page.evaluate(([fileName, fileText]) => {
      const data = new DataTransfer();
      data.items.add(new File([fileText], fileName, { type: 'text/csv' }));
      const target = document.querySelector('#screen-predict-column h1, #screen-predict-column h2');
      const drag = (type) => target.dispatchEvent(new DragEvent(type, { dataTransfer: data, bubbles: true, cancelable: true }));
      const litAreas = () => ['drop', 'fill'].filter((id) => document.getElementById('predict-column-' + id).hasAttribute('data-drop-over'));
      drag('dragover');
      const lit = litAreas();
      drag('drop');
      return { lit: lit, litAfter: litAreas() };
    }, [name, text]);

    // Presses a button that starts a job, and waits until its table shows.
    async function run(button) {
      const before = await el('saved').inputValue();
      await button.click();
      await page.waitForFunction((value) => document.getElementById('screen-predict-column').dataset.screenState === 'ready' &&
        document.getElementById('predict-column-saved').value !== value && !document.getElementById('predict-column-save').disabled,
      before, { timeout: 60000 });
      assert.strictEqual(await textOf('error-text'), '');
    }

    async function savedLines() {
      const [download] = await Promise.all([page.waitForEvent('download'), el('save').click()]);
      return { name: download.suggestedFilename(), lines: fs.readFileSync(await download.path(), 'utf8').replace('\uFEFF', '').trimEnd().split('\r\n') };
    }

    // The colour tells the size; two rows have a size of their own.
    const sizeOf = (row) => row < 2 ? 'odd' : row % 3 === 0 ? 'small' : 'large';
    const rows = Array.from({ length: ROWS }, (unused, row) =>
      [row % 3 === 0 ? 'red' : 'blue', String((row * 37) % 101), row % EMPTY_EVERY === 5 ? '' : sizeOf(row)]);
    await page.goto(new URL('#predict-column', process.argv[2]).href);
    await waitText('submit-reason', 'Choose a CSV or Excel file first.');
    await page.setInputFiles(PREFIX + 'file', csvFile('sizes.csv', ['Colour,Weight,Size'].concat(rows.map((row) => row.join(',')))));
    await waitText('plan', 'Learns from 178 rows and fills 20 empty cells.');
    await run(el('submit'));
    const quality = /^Right in (\d+)% of \d+ rows it had not seen\. Always answering “large” would be right in \d+%\.$/;
    assert.match(await textOf('quality-text'), quality);
    assert(Number((await textOf('quality-text')).match(quality)[1]) >= 95);
    assert.strictEqual(await textOf('left-out'), 'Never predicted, because fewer than 5 rows have it: odd.');
    assert(await el('predictor').isHidden() && await el('show').isHidden());
    assert.match(await el('rows').locator('tbody tr').first().locator('td').nth(2).textContent(), /^\d+%$/);
    const saved = await savedLines();
    assert.strictEqual(saved.name, 'sizes-filled.csv');
    assert.deepStrictEqual(saved.lines, ['"Colour","Weight","Size","Predicted"'].concat(rows.map((row, rowPos) =>
      '"' + row[0] + '",' + row[1] + ',"' + (row[2] || sizeOf(rowPos)) + '",' + (row[2] ? 'No' : 'Yes'))));

    // The predictor fills another file and answers for one row.
    await page.setInputFiles(PREFIX + 'fill-file', csvFile('more.csv', ['Colour,Weight', 'red,1', 'blue,2']));
    await waitText('fill-name', 'more.csv');
    // Cells pasted while the panel is open go to it, not to the file for the training.
    await page.evaluate((cells) => {
      const data = new DataTransfer();
      data.setData('text/plain', cells);
      document.body.dispatchEvent(new ClipboardEvent('paste', { clipboardData: data, bubbles: true, cancelable: true }));
    }, 'Colour\tWeight\nred\t1\n');
    await waitText('fill-name', 'Pasted table');
    assert.strictEqual(await textOf('file-name'), 'sizes.csv');
    // So does a file dropped anywhere on the screen; with the panel closed the training takes it.
    assert.deepStrictEqual(await dropBeside('dropped.csv', 'Colour,Weight\nred,1\n'), { lit: ['fill'], litAfter: [] });
    await waitText('fill-name', 'dropped.csv');
    assert.strictEqual(await textOf('file-name'), 'sizes.csv');
    // In a narrow window the panel is far below the place of the drop; the sentence of a refused file still shows.
    await page.setViewportSize({ width: 800, height: 700 });
    await page.locator('#screen-predict-column').getByRole('heading').first().scrollIntoViewIfNeeded();
    await dropBeside('refused.csv', 'Length\n1\n');
    await waitText('fill-error', 'This file has no column "Colour"');
    assert(await el('fill-error').evaluate((error) => {
      const box = error.getBoundingClientRect();
      return box.top >= 0 && box.bottom <= window.innerHeight;
    }));
    assert.strictEqual(await textOf('fill-name'), 'dropped.csv');
    await page.setViewportSize({ width: 1280, height: 1000 });
    await el('fill-cancel').click();
    assert.deepStrictEqual(await dropBeside('closed.csv', 'Colour,Weight\nred,1\n'), { lit: ['drop'], litAfter: [] });
    await waitText('file-name', 'closed.csv');
    assert(await el('fill').isHidden());
    await page.setInputFiles(PREFIX + 'fill-file', csvFile('more.csv', ['Colour,Weight', 'red,1', 'blue,2']));
    await waitText('fill-name', 'more.csv');
    await run(el('fill-submit'));
    assert.strictEqual(await textOf('predictor'), 'Filled with the predictor of sizes.csv. The figures are those of that predictor, ' +
      'measured when it was trained.');
    assert.match(await el('predictor').locator('a').getAttribute('href'), /^#predict-column\/./);
    assert.match(await textOf('quality-text'), quality);
    assert.deepStrictEqual((await savedLines()).lines, ['"Colour","Weight","Size","Predicted"', '"red",1,"small",Yes', '"blue",2,"large",Yes']);
    await el('predictor').locator('a').click();
    await el('try-open').click();
    await el('try-submit').click();
    await waitText('try-detail', 'Confidence ');
    assert.match(await textOf('try-detail'), /^Confidence \d+%\. Right in \d+% of \d+ rows it had not seen\./);

    // Nothing tells the answer.
    await page.setInputFiles(PREFIX + 'file', csvFile('coins.csv', ['Weight,Side'].concat(rows.map((row, rowPos) =>
      row[1] + ',' + (rowPos % EMPTY_EVERY === 5 ? '' : (rowPos * 7919 % 1009) % 2 ? 'heads' : 'tails')))));
    await waitText('plan', 'Learns from 180 rows');
    await run(el('submit'));
    assert.match(await textOf('quality-text'), /^This did not work: the predictions are no better than always answering “(heads|tails)”\. The other columns may not tell enough, or there are too few rows\.$/);
    assert.match(await textOf('quality-figures'), /^Right in \d+% of \d+ rows it had not seen\./);
    assert(await el('predictions').isHidden());
    await el('show').click();
    assert(await el('predictions').isVisible());

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
