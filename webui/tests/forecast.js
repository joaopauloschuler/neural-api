/*
 * forecast.js -- checks in a browser which cells Forecast a Column reads as dates (webui.csvTable.datesOf), how it writes the next
 * ones, that columns of numbers stay numbers, and that the screen asks which row is the newest when no dates tell it. It makes one
 * small forecast. Run: node webui/tests/forecast.js http://127.0.0.1:PORT/  (a server of its own
 * with a throwaway --data-dir)
 */
'use strict';

const assert = require('assert');
const { chromium } = require('playwright');

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const LONG_MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const two = (number) => String(number).padStart(2, '0');
const range = (count) => Array.from({ length: count }, (unused, pos) => pos);

// count texts of the days from 2025-10-20 on, every stepDays.
function days(count, textOf, stepDays = 1) {
  return range(count).map((pos) => {
    const date = new Date(Date.UTC(2025, 9, 20 + pos * stepDays));
    return textOf(date.getUTCDate(), date.getUTCMonth() + 1, date.getUTCFullYear(), date.getUTCDay());
  });
}
const months = (count, textOf) => range(count).map((pos) => textOf((pos + 2) % 12, 2023 + Math.floor((pos + 2) / 12)));
const workdays = (count, textOf) => days(2 * count, (day, month, year, weekday) => weekday % 6 ? textOf(day, month, year) : '')
  .filter(Boolean).slice(0, count);

// Each has 41 texts or more: the first 40 are the cells and the next one is the date to write.
const READ = {
  'day/month/two-digit year': days(41, (day, month, year) => two(day) + '/' + two(month) + '/' + year % 100),
  'month/day/two-digit year': days(41, (day, month, year) => month + '/' + day + '/' + year % 100),
  'day.month.two-digit year': days(41, (day, month, year) => two(day) + '.' + two(month) + '.' + year % 100),
  'two-digit year-month-day': days(41, (day, month, year) => year % 100 + '-' + two(month) + '-' + two(day)),
  '20251101': days(41, (day, month, year) => '' + year + two(month) + two(day)),
  '2025': range(41).map((pos) => String(1985 + pos)),
  'Mar 2025': months(41, (month, year) => MONTHS[month] + ' ' + year),
  'March 2025': months(41, (month, year) => LONG_MONTHS[month] + ' ' + year),
  'MAR-2025': months(41, (month, year) => MONTHS[month].toUpperCase() + '-' + year),
  'Mar-25': months(41, (month, year) => MONTHS[month] + '-' + year % 100),
  '31 Dec 2025': days(41, (day, month, year) => two(day) + ' ' + MONTHS[month - 1] + ' ' + year),
  '31-Dec-25': days(41, (day, month, year) => day + '-' + MONTHS[month - 1] + '-' + year % 100),
  'Dec 31, 2025': days(41, (day, month, year) => MONTHS[month - 1] + ' ' + day + ', ' + year),
  'december 31, 2025': days(41, (day, month, year) => LONG_MONTHS[month - 1].toLowerCase() + ' ' + day + ', ' + year),
  '1:05 PM': range(41).map((pos) => '12/' + (30 + Math.floor((pos + 9) / 24)) + '/2025 ' + ((pos + 8) % 12 + 1) + ':05 ' +
    (Math.floor((pos + 9) / 12) % 2 ? 'PM' : 'AM')).filter((text) => !text.startsWith('12/32')),
  'working days': workdays(41, (day, month, year) => year + '-' + two(month) + '-' + two(day)),
  'working days, two-digit year': workdays(41, (day, month, year) => two(day) + '/' + two(month) + '/' + year % 100),
  'every day, four-digit year': days(41, (day, month, year) => two(day) + '/' + two(month) + '/' + year)
};

const UNREAD = {
  'prices': ['12.50', '13.10', '12.90', '14.00'],
  'unordered numbers of eight digits': ['20251101', '20250312', '20251230', '20240101'],
  'a repeated number of eight digits': ['20251101', '20251101', '20251102', '20251103'],
  'eight digits that are no days': ['20251130', '20251131', '20251132'],
  'quantities near 2000': ['1998', '2003', '2001', '2010'],
  'years with a gap': ['2001', '2002', '', '2004'],
  'the same year': ['2025', '2025', '2025'],
  'two rows of years': ['2024', '2025'],
  'days called Mar-25': range(20).map((pos) => 'Mar-' + two(pos + 5)),
  'one date in every row': Array(5).fill('2025-12-31'),
  'other languages': ['31. Dez. 2025', '30. Dez. 2025', '29. Dez. 2025'],
  'short and long month names': ['Jan 2025', 'February 2025', 'Mar 2025'],
  'no such day': ['30 Feb 2025', '1 Mar 2025', '2 Mar 2025'],
  'no such hour': ['1/13/2025 12:05 PM', '1/13/2025 13:05 PM'],
  'readings with opposite orders': ['1/3/25', '2/2/25', '3/1/25'],
  'steps that fit two readings': ['3/4/25', '4/4/25', '5/4/25']
};

function csvFile(name, lines) {
  return { name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\n') + '\n') };
}

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const textOf = (id) => page.locator('#' + id).textContent();
    const targetName = () => page.locator('#forecast-target option:checked').textContent();
    const labelName = () => page.locator('#forecast-label option:checked').textContent();

    // {order, next} of cells, next: the row after the last, null when the step is not even; null for no dates.
    const datesOf = (cells) => page.evaluate((column) => {
      const dates = window.webui.csvTable.datesOf(column);
      return dates && { order: dates.order, next: dates.isEven ? dates.textAt(column.length) : null };
    }, cells);

    async function choose(name, lines) {
      await page.setInputFiles('#forecast-file', csvFile(name, lines));
      await page.waitForFunction((wanted) => document.getElementById('forecast-file-name').textContent === wanted, name);
    }

    await page.goto(new URL('#forecast', process.argv[2]).href);
    await page.locator('#forecast-drop').waitFor();

    for (const [name, texts] of Object.entries(READ)) {
      const count = texts.length - 1;
      assert.deepStrictEqual(await datesOf(texts.slice(0, count)), { order: 'oldest first', next: texts[count] }, name);
      assert.deepStrictEqual(await datesOf(texts.slice(1).reverse()), { order: 'newest first', next: texts[0] }, name + ', newest first');
    }
    for (const [name, cells] of Object.entries(UNREAD)) {
      assert.strictEqual(await datesOf(cells), null, name);
      assert.strictEqual(await datesOf(cells.slice().reverse()), null, name + ', upside down');
    }

    assert.deepStrictEqual(await datesOf(['2025-12-31', '2026-01-01', '2026-01-02']), { order: 'oldest first', next: '2026-01-03' });
    assert.deepStrictEqual(await datesOf(['2026-01-01', '2026-01-02', '2026-01-05']), { order: 'oldest first', next: '2026-01-06' });
    assert.deepStrictEqual(await datesOf(['2026-01-06', '', '2026-01-08', '2026-01-09', '2026-01-12']), { order: 'oldest first', next: '2026-01-13' });
    // Thursday 25 December is missing; and 3/4/25 with uneven steps tells the order only.
    assert.deepStrictEqual(await datesOf(['2025-12-23', '2025-12-24', '2025-12-26', '2025-12-29']), { order: 'oldest first', next: null });
    assert.deepStrictEqual(await datesOf(['3/4/25', '4/4/25', '6/5/25']), { order: 'oldest first', next: null });
    assert.deepStrictEqual(await datesOf(['69-12-30', '69-12-31']).then((dates) => dates && dates.order), 'oldest first');

    // A file with the newest row first: the dates are no numbers to forecast.
    const compact = days(121, (day, month, year) => '' + year + two(month) + two(day));
    await choose('compact.csv', ['Day,Sales'].concat(compact.slice(1).reverse().map((day, row) => day + ',' + (100 + row * 7 % 13))));
    assert.strictEqual(await targetName(), 'Sales');
    assert.strictEqual(await labelName(), 'Day');
    assert.match(await textOf('forecast-label-note'), /The newest row is first in this file/);
    assert.match(await textOf('forecast-plan'), /^Learns from 120 rows \(20251021 to 20260217\) and forecasts 20260218 to 20260301\. $/);
    await page.locator('#forecast-target').selectOption({ label: 'Day' });
    assert.strictEqual(await targetName(), 'Day', 'the user can still choose it');

    // Dates tell the newest row; without them the screen asks.
    const isAsked = () => page.locator('#forecast-order').isVisible();
    const answers = () => page.locator('#forecast-order label').allTextContents();
    const checked = () => page.locator('#forecast-order input:checked').evaluateAll((inputs) => inputs.map((input) => input.value));
    const reason = async () => (await textOf('forecast-submit-reason')).trim();
    await page.locator('#forecast-target').selectOption({ label: 'Sales' });
    assert.strictEqual(await labelName(), 'Day', 'the dates are suggested again');
    assert(!await isAsked());

    const GERMAN = ['Jan', 'Feb', 'März', 'Apr', 'Mai', 'Juni', 'Juli', 'Aug', 'Sept', 'Okt', 'Nov', 'Dez'];
    const german = days(120, (day, month, year) => day + '. ' + GERMAN[month - 1] + '. ' + year).reverse();
    const sales = german.map((unused, row) => String(100 + row * 7 % 13));
    const lines = ['Shop,Tag,Umsatz'].concat(german.map((day, row) => 'Nord,' + day + ',' + sales[row]));
    await choose('german.csv', lines);
    assert.strictEqual(await labelName(), 'Tag');
    assert(await isAsked());
    assert.deepStrictEqual(await answers(), ['The last row (20. Okt. 2025)', 'The first row (' + german[0] + ')']);
    assert.deepStrictEqual(await checked(), []);
    assert.strictEqual(await reason(), 'Choose which row is the newest.');
    assert(await page.locator('#forecast-submit').isDisabled());
    assert.strictEqual(await textOf('forecast-plan'), '');

    // The answer goes with the labels it is about; without labels, a column of texts may still have dates.
    await page.locator('#forecast-order-last').check();
    assert.strictEqual(await reason(), '');
    await page.locator('#forecast-label').selectOption({ label: 'None' });
    assert.deepStrictEqual([await checked(), await answers(), await reason()], [[], ['The last row', 'The first row'], 'Choose which row is the newest.']);
    await page.locator('#forecast-order-first').check();
    await page.locator('#forecast-label').selectOption({ label: 'Tag' });
    assert.deepStrictEqual(await checked(), []);
    await page.locator('#forecast-order-first').check();
    await page.locator('#forecast-header').uncheck();
    await page.locator('#forecast-header').check();
    assert.deepStrictEqual(await checked(), [], 'another header line clears the answer');
    await page.locator('#forecast-order-first').check();
    await choose('german-again.csv', lines);
    assert.deepStrictEqual(await checked(), [], 'another file clears the answer');

    await page.locator('#forecast-order-first').check();
    assert.strictEqual(await reason(), '');
    const [request] = await Promise.all([
      page.waitForRequest((sent) => sent.method() === 'POST' && sent.url().endsWith('/api/forecast')),
      page.locator('#forecast-submit').click()
    ]);
    const body = request.postDataJSON();
    assert.deepStrictEqual(body.values, sales.slice().reverse());
    assert.deepStrictEqual(body.labels, german.slice().reverse());
    assert.deepStrictEqual(body.future_labels.slice(0, 2), ['+1', '+2']);
    await page.locator('#forecast-result-body').waitFor({ timeout: 60000 });

    // Without labels the last row is selected only when no other column may have dates.
    const WITHOUT_LABELS = {
      'names.csv': ['Month', (row) => MONTHS[row % 12], []],
      'repeated-days.csv': ['Day', (row) => 20251130 - Math.floor(row / 5), []],
      'repeated-years.csv': ['Year', (row) => 2025 - Math.floor(row / 12), []],
      'repeated-months.csv': ['Month', (row) => 202512 - Math.floor(row / 12), []],
      'one-shop.csv': ['Shop', () => 'Nord', ['last']],
      'costs.csv': ['Costs', (row) => 300 + row * 5 % 11, ['last']]
    };
    for (const [name, [column, cellOf, selected]] of Object.entries(WITHOUT_LABELS)) {
      await choose(name, ['Sales,' + column].concat(range(120).map((row) => row * 7 % 13 + ',' + cellOf(row))));
      assert.deepStrictEqual([await labelName(), await isAsked(), await checked()], ['None', true, selected], name);
      assert.strictEqual(await reason(), selected.length ? '' : 'Choose which row is the newest.', name);
    }

    // Dates that are read but not chosen as labels do not tell the order, so the screen asks.
    await choose('compact-again.csv', ['Day,Sales'].concat(compact.slice(1).reverse().map((day, row) => day + ',' + (100 + row * 7 % 13))));
    assert(!await isAsked());
    await page.locator('#forecast-label').selectOption({ label: 'None' });
    assert.deepStrictEqual([await isAsked(), await checked()], [true, []]);

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
