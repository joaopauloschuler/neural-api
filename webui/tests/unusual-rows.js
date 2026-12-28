/*
 * unusual-rows.js -- checks the Find Unusual Rows screen in a browser: a CSV file with a wrong total and a sheet of an Excel
 * file, the suggested types, the reasons that keep "Find unusual rows" off, a run with its rounds, the ranked rows with their
 * marked cells also in a contrast theme, 10 or 50 rows, the saved CSV file and its return, a table without marks, few rows, Stop,
 * reload, Results, an old address, texts with HTML, only the keyboard, 400 px, dark and 20,000 rows. Run:
 * node webui/tests/unusual-rows.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir; FOLDER
 * gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { book, rowsXml } = require('./xlsx-maker.js');

const MAX_BLOCK_MS = 700;
const MANY_ROWS = 20000;
const ORDER_COUNT = 240;
const WRONG_ROW = 57;
const PREFIX = '#unusual-rows-';
const CITIES = ['Rome', 'Oslo', 'Lima <b>x</b>'];

const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });

// Id, price, quantity, total, city. The total of WRONG_ROW is that of another order, so no cell is strange by itself.
function order(row) {
  const price = 2 + row * 7 % 19 + 0.5;
  const quantity = 1 + row * 5 % 11;
  return [row + 1, price.toFixed(1), quantity, (row === WRONG_ROW ? 200 : price * quantity).toFixed(1), CITIES[row % 3]];
}

(async () => {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    context.on('page', (opened) => opened.on('pageerror', (error) => pageErrors.push(error.message)));
    const page = await context.newPage();
    const el = (id) => page.locator(PREFIX + id);
    const shownText = (id) => el(id).textContent();
    const waitText = (id, text, timeout = 20000) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: timeout });
    const cells = (rowPlace) => el('rows').locator('tr').nth(rowPlace).locator('td');
    const types = () => el('columns').locator('select').evaluateAll((selects) => selects.map((select) => select.value));
    const announced = (text) => page.waitForFunction((wanted) =>
      document.getElementById('job-announcer').textContent.includes(wanted), text, { timeout: 10000 });
    const hasFocus = (selector) => page.waitForFunction((wanted) => document.activeElement.matches(wanted), selector, { timeout: 5000 });

    async function choose(file) {
      await page.setInputFiles(PREFIX + 'file', file);
      await waitText('file-name', file.name);
      await page.waitForFunction(() => !document.getElementById('unusual-rows-submit-reason').textContent.includes('Reading'));
    }

    async function waitTable(before) {
      await page.waitForFunction((value) => document.getElementById('screen-unusual-rows').dataset.screenState === 'ready' &&
        document.getElementById('unusual-rows-saved').value !== value && !document.getElementById('unusual-rows-save').disabled,
      before, { timeout: 90000 });
      assert.strictEqual(await shownText('error-text'), '');
    }

    async function start() {
      const before = await el('saved').inputValue();
      await el('submit').click();
      await waitTable(before);
    }

    async function savedCsv(click = () => el('save').click()) {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      return { name: download.suggestedFilename(), lines: fs.readFileSync(await download.path(), 'utf8').replace('\uFEFF', '').trimEnd().split('\r\n') };
    }

    // The frame of the first marked cell, against the page behind it.
    const frame = () => page.locator('.unusual-rows-cell').first().evaluate((marked) => {
      const style = getComputedStyle(marked);
      return { width: style.borderTopWidth, isBold: Number(style.fontWeight) >= 600,
        isVisible: style.borderTopColor !== getComputedStyle(document.body).backgroundColor };
    });

    // Light and dark at both widths and a contrast theme; no sideways scroll of the page.
    async function takePictures() {
      const picture = (name) => process.argv[3] && page.screenshot({ path: path.join(process.argv[3], name + '.png') });
      for (const scheme of ['light', 'dark']) {
        if (await page.locator('html').getAttribute('data-bs-theme') !== scheme) {
          await page.locator('#theme-toggle').click();
        }
        for (const width of [1280, 400]) {
          await page.setViewportSize({ width: width, height: 1000 });
          assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits ' + width + ' px');
          assert.deepStrictEqual(await frame(), { width: '2px', isBold: true, isVisible: true });
          for (const [name, id] of [['form', 'heading'], ['result', 'saved-box'], ['actions', 'save-note']]) {
            await el(id).evaluate((element) => element.scrollIntoView());
            await picture(scheme + '-' + width + '-' + name);
          }
        }
      }
      await page.setViewportSize({ width: 1280, height: 1000 });
      await page.emulateMedia({ forcedColors: 'active' });
      assert.deepStrictEqual(await frame(), { width: '2px', isBold: true, isVisible: true });
      await el('saved-box').evaluate((element) => element.scrollIntoView());
      await picture('contrast');
      await page.emulateMedia({ forcedColors: 'none' });
    }

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-unusual-rows').click();
    await hasFocus('#unusual-rows-heading');
    assert.strictEqual(await page.locator('#screen-nav a[aria-current="page"]:visible').textContent(), 'Unusual');
    assert.strictEqual(await page.locator('#screens-list a[aria-current="page"]').textContent(), 'Find Unusual Rows');
    await waitText('submit-reason', 'Choose a CSV or Excel file first.');

    // A row number, a decimal comma, a column named as one that Save CSV adds, a formula, a row whose cells that count are empty.
    const orders = Array.from({ length: ORDER_COUNT }, (unused, row) => order(row));
    const lines = ['Id;Price;Quantity;Total;City;Stands out;Note'].concat(orders.map((one, row) =>
      one.join(';').replace(/(\d)\.(\d)/g, '$1,$2') + ';old;' + (row === 0 ? '=1+1' : '')), ORDER_COUNT + 1 + ';;;;;old;');
    await choose(csvFile('orders.csv', lines));
    assert.strictEqual(await shownText('file-size'), ORDER_COUNT + 1 + ' rows, 7 columns');
    assert.deepStrictEqual(await types(), ['ignore', 'number', 'number', 'number', 'category', 'ignore', 'ignore']);
    assert.strictEqual(await el('decimal').inputValue(), ',');

    // The reasons, each for what the server refuses.
    const setType = (columnPos, type) => el('columns').locator('select').nth(columnPos).selectOption(type);
    for (const columnPos of [1, 2, 3, 4]) {
      await setType(columnPos, 'ignore');
    }
    assert.strictEqual(await shownText('submit-reason'), 'Every column is left out. Choose Number or Category for at least one.');
    await setType(4, 'number');
    assert((await shownText('submit-reason')).includes('Row 1 of the column "City" is not a number: "Rome"'));
    assert(await el('submit').isDisabled());
    const refusals = [
      [['A,B'].concat(Array.from({ length: 19 }, (unused, row) => 'x' + row % 2 + ',' + row % 4), ',', ' , '), 'At least 20 rows with a filled cell in the columns that count are needed. This table has 19.'],
      [['A,B'].concat(Array.from({ length: 30 }, () => 'a,1')), 'All rows are the same in the columns that count, so none is unusual. Use more columns.'],
      [['A,B'].concat(Array.from({ length: MANY_ROWS + 1 }, () => 'a,1')), 'A table can have up to 20,000 rows.']
    ];
    for (const [pos, [refused, reason]] of refusals.entries()) {
      await choose(csvFile('refused' + pos + '.csv', refused));
      await el('header').check();
      if (pos === 1) {
        await setType(0, 'category');
      }
      assert((await shownText('submit-reason')).includes(reason), reason + ' -- ' + await shownText('submit-reason'));
    }

    // Only the keyboard: choose, start.
    await el('choose-other').focus();
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.keyboard.press('Enter')]);
    await chooser.setFiles(csvFile('orders.csv', lines));
    await waitText('file-size', ORDER_COUNT + 1 + ' rows');
    const watchRounds = page.waitForFunction(() => /^Training round \d+, at most \d+$/.test(document.getElementById('unusual-rows-progress-text').textContent),
      null, { polling: 5, timeout: 30000 });
    await el('submit').focus();
    await page.keyboard.press('Enter');
    await watchRounds;
    await hasFocus('#unusual-rows-stop');
    await waitTable('');
    await announced(ORDER_COUNT + ' of ' + (ORDER_COUNT + 1) + ' rows were compared.');
    await hasFocus('#unusual-rows-submit');

    // The wrong total comes first. The cells of its row do not fit together.
    assert.match(await shownText('found'), /^240 of 241 rows were compared\. 1 row has no score, because every cell that counts is empty\. In \d+ rows? at least one cell stands out\.$/);
    assert(await el('few').isHidden());
    assert.strictEqual(await shownText('result-detail'), 'Price, Quantity, Total, City · orders.csv');
    assert.deepStrictEqual(await el('list-head').locator('th[scope="col"]').allTextContents(),
      ['Rank', 'Row', 'Score', 'Stands out', 'Id', 'Price', 'Quantity', 'Total', 'City', 'Stands out', 'Note']);
    const top = await cells(0).allTextContents();
    assert.deepStrictEqual([top[0], top[1], top[4]], ['1', String(WRONG_ROW + 1), String(WRONG_ROW + 1)]);
    assert.match(top[2], /^\d+,\d\d$/);
    assert(top[3].split(', ').includes('Total'));
    assert.match(top[7], /^Stands out: 200,0expected -?\d+(,\d)?$/);
    assert.strictEqual(await page.locator('#screen-unusual-rows td b').count(), 0);
    assert((await el('rows').textContent()).includes('Lima <b>x</b>'));
    assert.strictEqual(await el('rows').locator('tr').count(), 10);
    await el('show').focus();
    await page.keyboard.press('ArrowDown');
    await page.waitForFunction(() => document.getElementById('unusual-rows-rows').children.length === 50);
    // A row without a marked cell says so.
    assert(await el('rows').locator('tr').filter({ hasText: 'No single cell' }).filter({ hasNot: page.locator('.unusual-rows-cell') }).count() > 0);
    await el('show').selectOption('10');

    // Every row in the order of the file, then the three columns under free names.
    const saved = await savedCsv();
    assert.strictEqual(saved.name, 'orders-unusual.csv');
    assert.strictEqual(saved.lines[0], '"Id","Price","Quantity","Total","City","Stands out","Note","Unusual rank","Unusual score","Stands out (2)"');
    assert.strictEqual(saved.lines.length, ORDER_COUNT + 2);
    assert.match(saved.lines[WRONG_ROW + 1], /^58,"\d+,5",\d+,"200,0","Rome","old","",1,"\d+,\d+","[^"]*Total \(expected -?\d+(,\d)?\)[^"]*"$/);
    assert(saved.lines[1].includes('"\'=1+1"'));
    assert(saved.lines[ORDER_COUNT + 1].endsWith(',"","",""'));
    assert((await shownText('save-note')).startsWith('The saved file has every row and column of orders.csv, then Unusual rank (1 is the most unusual row), ' +
      'Unusual score and Stands out (2) with the cells that stand out.'));
    // These columns do not count in the next run, unless the user says so.
    await choose(csvFile('orders-unusual.csv', saved.lines));
    assert.deepStrictEqual((await types()).slice(-3), ['ignore', 'ignore', 'ignore']);
    assert((await el('columns').locator('> li').nth(7).locator('[data-field="note"]').textContent())
      .startsWith('May be from an earlier run. If it should count, choose Number or Category'));
    await page.reload();
    await waitText('result-detail', 'orders.csv');
    assert.deepStrictEqual(await cells(0).allTextContents(), top);
    await choose(csvFile('orders.csv', lines));
    await takePictures();

    // A sheet of an Excel file with one column that counts and few rows.
    await choose({ name: 'sizes.xlsx', mimeType: '', buffer: book([{ name: 'Notes', xml: rowsXml([['Note'], ['Nothing here']]) },
      { name: 'Sizes', xml: rowsXml([['Size']].concat(Array.from({ length: 24 }, (unused, row) => [row === 11 ? 900 : 10 + row % 4]))) }]) });
    await el('sheet').selectOption({ label: 'Sizes' });
    await waitText('file-size', '24 rows, 1 column');
    await start();
    assert(await el('few').isVisible());
    assert.strictEqual(await cells(0).nth(1).textContent(), '12');
    assert.match(await cells(0).nth(4).textContent(), /^Stands out: 900expected 1\d$/);

    // A short ranking without any mark.
    const sizesId = await el('saved').inputValue();
    await page.route('**/' + sizesId + '.table.json*', async (route) => {
      const response = await route.fetch();
      const table = await response.json();
      await route.fulfill({ response: response, json: Object.assign(table, { order: table.order.slice(0, 4), standing_out: table.rows.map(() => []) }) });
    });
    await page.reload();
    await waitText('found', '24 rows were compared. No cell stands out.');
    assert.strictEqual(await el('rows').locator('tr').count(), 4);
    assert.strictEqual(await cells(0).nth(3).textContent(), 'No single cell');
    assert(await el('show-box').isHidden());
    await page.unroute('**/' + sizesId + '.table.json*');

    // Results saves, renames and opens the table.
    await page.goto(new URL('#results/unusual_rows', process.argv[2]).href);
    await page.locator('#results-days').getByText('orders.csv · 241 rows').first().waitFor();
    assert.deepStrictEqual(await savedCsv(async () => {
      await page.locator('#results-select').click();
      await page.locator('#results-days input[type="checkbox"]').last().check();
      await page.getByRole('button', { name: 'Save', exact: true }).click();
    }), saved);
    const link = page.locator('#results-days a[href^="#unusual-rows/"]').last();
    const address = await link.getAttribute('href');
    await link.click();
    await waitText('result-detail', 'orders.csv');
    await page.locator('#unusual-rows-rename').click();
    await page.locator('#unusual-rows-rename-input').fill('Spring');
    await page.keyboard.press('Enter');
    await waitText('result-heading', 'Spring');
    assert.deepStrictEqual(await cells(0).allTextContents(), top);
    await el('delete').click();
    await page.getByText('The table and its ranking are deleted from the server.').waitFor();
    await page.locator('#confirm-dialog-accept').click();
    await waitText('result-detail', 'Size · sizes.xlsx');
    await page.goto(new URL(address, process.argv[2]).href);
    await waitText('link-notice', 'This table is no longer on the server.');

    // Many rows; the longest block of the page counts. Stop keeps nothing.
    await page.evaluate(() => {
      let last = performance.now();
      window.longestMs = 0;
      setInterval(() => {
        window.longestMs = Math.max(window.longestMs, performance.now() - last);
        last = performance.now();
      }, 5);
    });
    await choose(csvFile('many.csv', ['Id,Price,Quantity,Total,City'].concat(Array.from({ length: MANY_ROWS }, (unused, row) => order(row).join(',')))));
    const detailBefore = await shownText('result-detail');
    await el('submit').click();
    await waitText('progress-text', 'Training round');
    await el('stop').click();
    await waitText('stopped', 'Stopped. Nothing was kept.');
    assert.strictEqual(await shownText('result-detail'), detailBefore);
    const startedMs = Date.now();
    await start();
    const runMs = Date.now() - startedMs;
    assert.strictEqual(await cells(0).nth(1).textContent(), String(WRONG_ROW + 1));
    assert.strictEqual((await savedCsv()).lines.length, MANY_ROWS + 1);
    const longestMs = await page.evaluate(() => window.longestMs);
    console.log('20,000 rows: ' + Math.round(runMs / 1000) + ' s, longest block ' + Math.round(longestMs) + ' ms');
    assert(longestMs < MAX_BLOCK_MS);

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
