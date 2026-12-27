/*
 * table-totals.js -- checks the Totals of a Table screen in a browser: the ways to read dates (webui.csvTable.dateReadingsOf),
 * the suggested columns, the question how dates are written, the reasons that keep "Make totals" off, count, sum and average by
 * category, day, month and year, cells that are no numbers, thousands separators, an Excel file, the saved CSV file, "Use in…" Forecast, reload,
 * Results, Stop, 400 px, dark and many rows. Run:
 * node webui/tests/table-totals.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir; FOLDER
 * gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { oneSheet, rowsXml } = require('./xlsx-maker.js');

const MAX_BLOCK_MS = 700;
const MANY_ROWS = 20000;
const PREFIX = '#table-totals-';
const ASKED = 'Choose how the dates are written.';

const range = (count) => Array.from({ length: count }, (unused, pos) => pos);
const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });
const isoDay = (pos) => new Date(Date.UTC(2025, 0, 1 + pos)).toISOString().slice(0, 10);

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const shownText = (id) => el(id).textContent();
    const waitText = (id, text, timeout = 20000) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: timeout });
    const chosenName = (id) => el(id).locator('option:checked').textContent();
    const answers = () => el('dates').locator('label').allTextContents();
    const checkedAnswers = () => el('dates').locator('input:checked').count();
    const disabledPeriods = () => el('by').locator('option:disabled').allTextContents();
    const tableRows = () => el('rows').locator('tr').evaluateAll((rows) => rows.map((row) => Array.from(row.cells, (cell) => cell.textContent)));
    const reason = () => shownText('submit-reason');

    async function choose(file) {
      await page.setInputFiles(PREFIX + 'file', file);
      await waitText('file-name', file.name);
      await page.waitForFunction(() => !document.getElementById('table-totals-submit-reason').textContent.includes('Reading'));
    }

    async function run() {
      const before = await el('saved').inputValue();
      assert.strictEqual(await reason(), '');
      const [request] = await Promise.all([page.waitForRequest((sent) => sent.method() === 'POST' && sent.url().endsWith('/api/table-totals')),
        el('submit').click()]);
      await page.waitForFunction((value) => document.getElementById('screen-table-totals').dataset.screenState === 'ready' &&
        document.getElementById('table-totals-saved').value !== value && !document.getElementById('table-totals-save').disabled,
      before, { timeout: 60000 });
      assert.strictEqual(await shownText('error-text'), '');
      return request.postDataJSON();
    }

    async function savedCsv(click = () => el('save').click()) {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      return { name: download.suggestedFilename(), lines: fs.readFileSync(await download.path(), 'utf8').replace('\uFEFF', '').trimEnd().split('\r\n') };
    }

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-table-totals').click();
    await page.waitForFunction(() => document.activeElement.id === 'table-totals-heading');
    assert.strictEqual(await page.locator('#screen-nav a[aria-current="page"]:visible').textContent(), 'Totals');
    await waitText('submit-reason', 'Choose a CSV or Excel file.');

    // The keys of each reading: [day, month, year] of every cell.
    const readings = (cells) => page.evaluate((column) => window.webui.csvTable.dateReadingsOf(column).map((reading) =>
      [reading.hasMonth, reading.hasDay].concat(column.map((unused, rowPos) =>
        ['day', 'month', 'year'].map((by) => reading.keyAt(rowPos, by)).join(' ')))), cells);
    assert.deepStrictEqual(await readings(['2025-01-01T00:30+02:00', '', '2024-12-31T23:30-05:00']),
      [[true, true, '2025-01-01 2025-01 2025', '  ', '2024-12-31 2024-12 2024']]);
    assert.deepStrictEqual(await readings(['03/04/2025']), [[true, true, '2025-04-03 2025-04 2025'], [true, true, '2025-03-04 2025-03 2025']]);
    assert.deepStrictEqual((await readings(['03/04/25'])).map((reading) => reading[2].slice(0, 10)), ['2025-04-03', '2025-03-04', '2003-04-25']);
    // One date, no order, short and long month names, other thousandths of a second: the user calls them dates.
    assert.strictEqual((await readings(['2025-12-31', '2025-12-31'])).length, 1);
    assert.strictEqual((await readings(['2025-01-02 10:00:00.125', '2025-01-01 10:00:00.5'])).length, 1);
    assert.deepStrictEqual(await readings(['Mar 2025', 'April 2024']), [[true, false, '2025-03-01 2025-03 2025', '2024-04-01 2024-04 2024']]);
    assert.deepStrictEqual((await readings(['2025', '2023'])).map((reading) => reading.slice(0, 2)), [[false, false]]);
    for (const cells of [[], ['', ''], ['2025-02-29'], ['2025-02-28', 'later'], ['2025-02-28', '28/02/2025'], ['0000-01-01']]) {
      assert.deepStrictEqual(await readings(cells), [], cells.join());
    }

    // Months of dates with a decimal comma, cells without a number and rows without a date.
    const sales = ['Id;Region;Date;Amount', '1;North;31.01.2025; 12,5 ', '2; South ;15.02.2025;n/a', '3;North;01.02.2025;7,25', '4;<b>West</b>;;100',
      '5;North;02.01.2025;-2', '6;South;28.12.2024;', '7;South;03.12.2024;€ 5'];
    await choose(csvFile('sales.csv', sales));
    assert.deepStrictEqual([await chosenName('column'), await el('by').inputValue(), await el('measure').inputValue(), await el('value-box').isHidden()],
      ['Date', 'month', 'count', true]);
    assert.deepStrictEqual([await disabledPeriods(), await shownText('by-note'), await el('dates').isHidden()], [[], '', true]);
    assert.deepStrictEqual(Object.keys(await run()), ['name', 'decimal', 'by', 'measure', 'group_column', 'rows']);
    assert.deepStrictEqual(await el('head').locator('th[scope="col"]').allTextContents(), ['Date', 'Rows']);
    assert.deepStrictEqual(await tableRows(), [['2024-12', '2'], ['2025-01', '2'], ['2025-02', '2']]);
    assert.strictEqual(await shownText('found'), '6 of 7 rows in 3 months. 1 row has no date and is left out.');
    await el('measure').selectOption('sum');
    assert.deepStrictEqual([await chosenName('value'), await el('decimal').inputValue()], ['Amount', ',']);
    const sent = await run();
    assert.deepStrictEqual([sent.decimal, sent.value_column, sent.rows[0], sent.rows[3]], [',', 'Amount', ['2025-01', '12,5'], ['', '100']]);
    assert.deepStrictEqual(await el('head').locator('th').allTextContents(), ['Date', 'Sum of Amount', 'Rows']);
    const sums = [['2024-12', '–', '2'], ['2025-01', '10,50', '2'], ['2025-02', '7,25', '2']];
    assert.deepStrictEqual(await tableRows(), sums);
    const sumText = '6 of 7 rows in 3 months. 1 row has no date and is left out. 1 cell of "Amount" is empty. ' +
      '2 cells of "Amount" are not numbers and are not counted, for example "n/a", "€ 5".';
    assert.strictEqual(await shownText('found'), sumText);
    await page.waitForFunction((text) => document.getElementById('job-announcer').textContent.includes(text), sumText);
    assert.strictEqual(await shownText('result-detail'), 'Sum of Amount by month · sales.csv');
    const saved = await savedCsv();
    assert.deepStrictEqual(saved, { name: 'sales-totals.csv', lines: ['"Date","Sum of Amount"', '"2024-12",', '"2025-01","10,50"', '"2025-02","7,25"'] });
    await el('by').selectOption('year');
    await el('measure').selectOption('average');
    await run();
    assert.deepStrictEqual(await tableRows(), [['2024', '–', '2'], ['2025', '5,9167', '4']]);

    // Categories: the largest sum first, spaces trimmed, a text with HTML; the columns are never the same.
    await el('column').selectOption({ label: 'Region' });
    assert.deepStrictEqual([await el('by').inputValue(), await disabledPeriods(), await shownText('by-note')],
      ['value', ['Day', 'Month', 'Year'], 'The cells of "Region" are not all dates written in the same way.']);
    await el('measure').selectOption('sum');
    await run();
    assert.deepStrictEqual(await tableRows(), [['<b>West</b>', '100,00', '1'], ['North', '17,75', '3'], ['South', '–', '3']]);
    assert((await shownText('found')).startsWith('7 rows in 3 groups. 1 cell of'));
    assert.strictEqual(await page.locator('#screen-table-totals td b').count(), 0);
    await el('value').selectOption({ label: 'Date' });
    assert.strictEqual(await reason(), 'No row with a cell in "Region" has a number in "Date". Choose another column with the numbers.');
    await el('column').selectOption({ label: 'Date' });
    assert.deepStrictEqual([await chosenName('value'), await el('value').locator('option:disabled').allTextContents()], ['Amount', ['Date']]);

    // A decimal mark counts for the column it was chosen for: 3.5 of another column stays a number.
    await choose(csvFile('marks.csv', ['City;Weight;Price;Size', 'Rome;1,234;3.5;1,5', 'Rome;2,345;4.25;2,5']));
    await el('value').selectOption({ label: 'Weight' });
    assert.deepStrictEqual([await el('decimal').inputValue(), await shownText('decimal-note')],
      [',', 'Numbers such as 1,234 are read as 1.234, not as 1234. If this is wrong, choose the other mark.']);
    await run();
    assert.deepStrictEqual(await tableRows(), [['Rome', '3,579', '2']]);
    await el('decimal').selectOption('.');
    assert.strictEqual(await shownText('decimal-note'), 'Numbers such as 1,234 are read as 1234, not as 1.234. If this is wrong, choose the other mark.');
    await run();
    assert.deepStrictEqual(await tableRows(), [['Rome', '3579', '2']]);
    await el('value').selectOption({ label: 'Size' });
    await el('decimal').selectOption('.');
    assert.strictEqual(await reason(), 'No row with a cell in "City" has a number in "Size". Choose another column with the numbers or the other decimal mark.');
    await el('decimal').selectOption(',');
    await el('value').selectOption({ label: 'Price' });
    assert.strictEqual(await el('decimal').inputValue(), '.');
    await run();
    assert.deepStrictEqual(await tableRows(), [['Rome', '7.75', '2']]);

    // Thousands separators: the file shows its decimal mark, and the request has the cells of the user.
    for (const [name, separator, amounts, mark, sum] of [
      ['grouped', ',', ['"1,234.50"', '500.00', '"2,100.00"'], '.', '3834.50'],
      ['german', ';', ['1.234,50', '500,00', '2.100,00'], ',', '3834,50'],
      ['spaces', ';', ['1 234,50', '500,00', '2\u202f100,00'], ',', '3834,50'],
      ['swiss', ',', ['1\'234.50', '500.00', '2\u2019100.00'], '.', '3834.50'],
      ['millions', ';', ['"1,234,567"', '"1,234"', '5'], '.', '1235806']
    ]) {
      await choose(csvFile(name + '.csv', ['Shop' + separator + 'Amount'].concat(amounts.map((amount) => 'North' + separator + amount))));
      await el('measure').selectOption('sum');
      assert.deepStrictEqual([await chosenName('value'), await el('decimal').inputValue(), await shownText('decimal-note'),
        await el('decimal-box').isVisible()], ['Amount', mark, '', true], name);
      assert.deepStrictEqual((await run()).rows, amounts.map((amount) => ['North', amount.replace(/"/g, '')]));
      assert.deepStrictEqual(await tableRows(), [['North', sum, '3']], name);
      assert(!(await shownText('found')).includes('not a number'), name);
    }

    // What is a number with thousands separators, for both marks, and what the page says about codes.
    const swapped = (text) => text.replace(/[.,]/g, (mark) => mark === '.' ? ',' : '.');
    const numbersOf = (mark, cells) => page.evaluate(([shownMark, texts]) => texts.map((text) =>
      window.webui.csvTable.isNumber(text, shownMark) ? window.webui.csvTable.numberOf(text, shownMark) : null), [mark, cells]);
    const grouped = ['1,234', '-12,345,678', '+123 456.7', '1\u00a0234.5', '1\u2009234', '1\u2019234\u2019567.25'];
    const wrong = ['1,23.5', '12,34,567', '1,234,56', '0,123.5', '1,234 567', '$1,234', '1,234 EUR', '(1,234)', '1,234%', '1,234.', '1,234e3'];
    for (const [mark, textOf] of [['.', (text) => text], [',', swapped]]) {
      assert.deepStrictEqual(await numbersOf(mark, grouped.map(textOf)), [1234, -12345678, 123456.7, 1234.5, 1234, 1234567.25]);
      assert.deepStrictEqual(await numbersOf(mark, wrong.map(textOf)), wrong.map(() => null));
    }
    // Part numbers and addresses do not outweigh 3.5 or decide about 1,234, also not in a saved file.
    const decide = (rows) => page.evaluate((cells) => {
      const decimal = window.webui.csvTable.decimalOf({ rows: cells }, [0, 1], { separator: ',' });
      return [decimal.mark, decimal.isCertain, window.webui.csvTable.fileCellMaker(cells)(cells[0][1]).value];
    }, rows);
    assert.deepStrictEqual(await decide([['555.123.456', '3.5'], ['555.123.457', '4']]), ['.', true, 3.5]);
    assert.deepStrictEqual(await decide([['192.168.1.1', '1,234'], ['192.168.100.200', '2,345']]), ['.', false, '1,234']);
    assert.deepStrictEqual(await decide([['1.234.567', '1,234'], ['7.654.321', '2,345']]), [',', true, '1,234']);
    const describe = (cells) => page.evaluate((texts) => {
      const column = window.webui.csvTable.describeColumn({ names: ['A'], rows: texts.map((text) => [text]) }, 0, '.', 20);
      return [column.type, column.note];
    }, cells);
    assert.deepStrictEqual(await describe(['555 123', '555 777', '555 124']), ['number', 'If these numbers are codes, choose Category']);
    assert.deepStrictEqual(await describe(['555 123', '555 777.5', '555 124']), ['number', '']);
    assert.deepStrictEqual(await describe(['1,001', '1,002', '1,003']), ['ignore', 'Looks like a row number or name']);

    // Dates that can be read in two ways; the answer stays for another period, and goes with another file.
    const unclear = ['Date,Amount', '01/01/2025,1', '03/04/2025,2', '05/04/2025,4'];
    await choose(csvFile('unclear.csv', unclear));
    assert.deepStrictEqual(await answers(), ['03/04/2025 is 3 April 2025', '03/04/2025 is 4 March 2025']);
    assert.deepStrictEqual([await checkedAnswers(), await reason(), await el('submit').isDisabled()], [0, ASKED, true]);
    await el('by').selectOption('year');
    assert.deepStrictEqual([await el('dates').isHidden(), await reason()], [true, '']);
    await el('by').selectOption('month');
    await el('dates').getByLabel('3 April 2025').check();
    await run();
    assert.deepStrictEqual(await tableRows(), [['2025-01', '1', '1'], ['2025-04', '6', '2']]);
    await el('dates').getByLabel('4 March 2025').check();
    await el('by').selectOption('day');
    assert.strictEqual(await checkedAnswers(), 1);
    await run();
    assert.deepStrictEqual(await tableRows(), [['2025-01-01', '1', '1'], ['2025-03-04', '2', '1'], ['2025-05-04', '4', '1']]);
    await choose(csvFile('unclear-again.csv', unclear));
    assert.deepStrictEqual([await checkedAnswers(), await reason()], [0, ASKED]);
    if (process.argv[3]) {
      await page.screenshot({ path: path.join(process.argv[3], 'question.png') });
    }
    // Three readings: the first cell leaves two of them open; the answer about the year tells only the year.
    await choose(csvFile('short.csv', ['Date,Amount', '05/05/25,1', '03/04/25,2']));
    assert.deepStrictEqual(await answers(), ['05/05/25 is 5 May 2025, and 03/04/25 is 3 April 2025', '05/05/25 is 5 May 2025, and 03/04/25 is 4 March 2025',
      '05/05/25 is 25 May 2005, and 03/04/25 is 25 April 2003']);
    await el('by').selectOption('year');
    assert.deepStrictEqual(await answers(), ['05/05/25 is in 2025', '05/05/25 is in 2005']);
    await el('dates').getByLabel('in 2025').check();
    await el('by').selectOption('month');
    assert.deepStrictEqual([await checkedAnswers(), await reason()], [0, ASKED]);
    // A day above 12 proves the parts; the day counts as it is written, whatever its time zone.
    await choose(csvFile('clear.csv', unclear.concat('13/04/2025,8')));
    assert.deepStrictEqual([await el('dates').isHidden(), await reason()], [true, '']);
    await choose(csvFile('zones.csv', ['Time,Amount', '2025-01-01T00:30+02:00,1', '2024-12-31T23:30-05:00,2']));
    await el('by').selectOption('day');
    await run();
    assert.deepStrictEqual(await tableRows(), [['2024-12-31', '2', '1'], ['2025-01-01', '1', '1']]);

    // Years are numbers too; one column can only be counted; an empty column.
    await choose(csvFile('years.csv', ['Year,Amount', '2024,1', '2023,2', '2024,4']));
    await el('column').selectOption({ label: 'Year' });
    assert.deepStrictEqual([await el('by').inputValue(), await disabledPeriods(), await shownText('by-note')],
      ['value', ['Day', 'Month'], 'The dates of "Year" have only a year.']);
    await choose(csvFile('one.csv', ['City', 'Rome', 'Oslo', 'Rome']));
    assert.strictEqual(await reason(), 'This file has only one column. Choose "Number of rows", or a file with a column of numbers.');
    await el('measure').selectOption('count');
    await run();
    assert.deepStrictEqual(await tableRows(), [['Rome', '2'], ['Oslo', '1']]);
    await choose(csvFile('empty.csv', ['City,Amount', ',1', ',2']));
    await el('column').selectOption({ label: 'City' });
    assert.strictEqual(await reason(), 'The column is empty. Choose another one.');

    // An Excel file has one decimal mark, so there is nothing to choose.
    await choose({ name: 'book.xlsx', mimeType: '', buffer: oneSheet(rowsXml([['Shop', 'Amount'], ['Nord', 1.5], ['Nord', 2], ['Süd', 1234.5]])) });
    await el('measure').selectOption('sum');
    assert(await el('decimal-box').isHidden());
    await run();
    assert.deepStrictEqual(await tableRows(), [['Süd', '1234.5', '1'], ['Nord', '3.5', '2']]);

    // The newest table shows after a reload; Results saves and opens the older ones.
    await page.reload();
    await waitText('result-detail', 'Sum of Amount by Shop · book.xlsx');
    await page.goto(new URL('#results/table_totals', process.argv[2]).href);
    const link = page.locator('#results-days a[href^="#table-totals/"]').filter({ hasText: 'Sum of Amount by month · sales.csv' }).first();
    await link.waitFor();
    await link.click();
    await waitText('result-detail', 'sales.csv');
    assert.deepStrictEqual(await tableRows(), sums);
    assert.deepStrictEqual(await savedCsv(), saved);

    // Every width and theme; no sideways scroll of the page.
    await choose(csvFile('sales.csv', sales));
    await el('measure').selectOption('sum');
    for (const scheme of ['light', 'dark']) {
      if (await page.locator('html').getAttribute('data-bs-theme') !== scheme) {
        await page.locator('#theme-toggle').click();
      }
      for (const width of [1280, 400]) {
        await page.setViewportSize({ width: width, height: 1000 });
        assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits ' + width + ' px');
        for (const id of process.argv[3] ? ['heading', 'submit', 'result-heading'] : []) {
          await el(id).evaluate((element) => element.scrollIntoView());
          await page.screenshot({ path: path.join(process.argv[3], [scheme, width, id].join('-') + '.png') });
        }
      }
    }
    await page.setViewportSize({ width: 1280, height: 1000 });

    // "Use in…" Forecast: the sums of enough days can be forecast, those of 24 months are too few.
    await choose(csvFile('days.csv', ['Day,Shop,Amount'].concat(range(260).map((pos) =>
      isoDay(pos >> 1) + ',' + 'AB'[pos % 2] + ',' + (50 + pos * 7 % 13 + pos % 2 / 2)))));
    await el('by').selectOption('day');
    await run();
    assert.strictEqual((await tableRows()).length, 100);
    assert.strictEqual(await shownText('more-note'), '100 of 130 rows are shown.');
    await el('more').click();
    assert.strictEqual((await tableRows()).length, 130);
    assert(await el('more').isHidden());
    assert(await el('rows').locator('tr').nth(100).evaluate((row) => row === document.activeElement));
    const useInForecast = async () => {
      await el('use-in').click();
      await page.locator('#screen-table-totals .dropdown-menu.show [data-use-in="forecast"]').click();
      await page.locator('#forecast-heading').waitFor();
      await page.waitForFunction(() => document.getElementById('forecast-file-name').textContent !== '' &&
        !/Reading/.test(document.getElementById('forecast-submit-reason').textContent));
      return page.evaluate(() => ['forecast-target', 'forecast-label'].map((id) => document.getElementById(id).selectedOptions[0].textContent)
        .concat(document.getElementById('forecast-plan').textContent.trim(), document.getElementById('forecast-submit-reason').textContent));
    };
    assert.deepStrictEqual(await useInForecast(), ['Sum of Amount', 'Day',
      'Learns from 130 rows (2025-01-01 to 2025-05-10) and forecasts 2025-05-11 to 2025-05-22.', '']);
    await page.goto(new URL('#table-totals', process.argv[2]).href);
    await choose(csvFile('months.csv', ['Day,Amount'].concat(range(730).map((pos) => isoDay(pos) + ',' + (1 + pos % 7)))));
    await run();
    assert.strictEqual(await shownText('found'), '730 rows in 24 months.');
    await page.locator('#forecast-file-name').evaluate((name) => { name.textContent = ''; });
    assert.strictEqual((await useInForecast())[3], 'A forecast needs at least 100 rows. "Sum of Amount" has 24.');

    // Many rows with unclear dates; the longest block of the page counts.
    await page.goto(new URL('#table-totals', process.argv[2]).href);
    await page.evaluate(() => {
      let last = performance.now();
      window.longestMs = 0;
      setInterval(() => {
        window.longestMs = Math.max(window.longestMs, performance.now() - last);
        last = performance.now();
      }, 5);
    });
    const many = (rowCount) => csvFile('many' + rowCount + '.csv', ['Id,Date,Amount'].concat(range(rowCount).map((pos) =>
      [pos, (1 + pos % 12) + '/' + (1 + pos % 11) + '/25', pos % 100 / 4].join(','))));
    for (const rowCount of [MANY_ROWS, 100000]) {
      await page.evaluate(() => { window.longestMs = 0; });
      await choose(many(rowCount));
      await el('dates').locator('input').first().check();
      await run();
      const longestMs = await page.evaluate(() => window.longestMs);
      console.log(rowCount.toLocaleString('en-US') + ' rows: longest block ' + Math.round(longestMs) + ' ms');
      assert(rowCount > MANY_ROWS || longestMs < MAX_BLOCK_MS);
    }

    // Stop keeps nothing. The job is over before a click, so another one stands in for it.
    await page.route('**/api/jobs', async (route) => {
      const response = await route.fetch();
      const reply = await response.json();
      reply.jobs.filter((job) => job.kind === 'table_totals').slice(0, 1).forEach((job) => {
        Object.assign(job, { state: isStopped ? 'cancelled' : 'running', detail: 'Row 2,000 of 20,000', step: 2000, step_count: 20000, result: {} });
      });
      await route.fulfill({ response: response, json: reply });
    });
    let isStopped = false;
    await page.route('**/api/jobs/*/cancel', async (route) => {
      isStopped = true;
      await route.fulfill({ json: { now_ms: Date.now(), job: null } });
    });
    await page.reload();
    await waitText('progress-text', 'Row 2,000 of 20,000');
    await el('stop').click();
    await waitText('stopped', 'Stopped. Nothing was kept.');

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
