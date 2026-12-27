/*
 * chart-table.js -- checks the Chart from a Table screen in a browser: the suggested columns and kind, the four kinds of chart with one and
 * four columns, decimal commas, negative numbers, gaps, empty and long labels, the reasons why there is no chart, one row, 60 bars,
 * 2,000 points, one column, an Excel file, pasted cells, the pointer and the keyboard, dark and 400 px, and that nothing is sent. Run:
 * node webui/tests/chart-table.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir; FOLDER
 * gets screenshots)
 */
'use strict';

const assert = require('assert');
const path = require('path');
const { chromium } = require('playwright');
const { oneSheet, rowsXml } = require('./xlsx-maker.js');

const PREFIX = '#chart-table-';
const MAX_DRAW_MS = 1000;
const KINDS = ['bars', 'horizontal', 'line', 'points'];

const range = (count) => Array.from({ length: count }, (unused, pos) => pos);
const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });
const isoDay = (pos) => new Date(Date.UTC(2021, 0, 1 + pos)).toISOString().slice(0, 10);
const LONG_NAMES = ['Research, development and testing of new products', 'Sales in the northern regions', 'IT', 'Customer service and returns',
  '<b>Legal</b> & taxes', 'Buildings, cleaning and energy', 'A very-long-name-without-any-space-that-does-not-fit-anywhere-at-all'];

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    const posts = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    page.on('console', (message) => { if (/Content Security Policy|<path>|<rect>|<text>/.test(message.text())) { pageErrors.push(message.text()); } });
    page.on('request', (request) => { if (request.method() !== 'GET') { posts.push(request.url()); } });
    const el = (id) => page.locator(PREFIX + id);
    const chosenName = (id) => el(id).locator('option:checked').textContent();
    const problem = () => el('problem').textContent();
    const isDrawn = () => el('result').isVisible();
    const texts = (selector = 'text') => el('chart').locator('svg ' + selector).allTextContents();
    const pathOf = (series, name = 'mark') => el('chart').locator(`svg path.table-chart-${name}[data-series="${series}"]`).last().getAttribute('d');
    // One bar or point starts with one M.
    const markCount = async (series, name) => (await pathOf(series, name)).split('M').length - 1;

    async function choose(file) {
      await page.setInputFiles(PREFIX + 'file', file);
      await page.waitForFunction(([name]) => document.getElementById('chart-table-file-name').textContent === name &&
        !document.getElementById('chart-table-problem').textContent.includes('Reading'), [file.name]);
    }

    // The problems of the layout: texts outside the svg, labels over each other, a page that scrolls sideways.
    const layoutProblems = () => page.evaluate(() => {
      const svg = document.querySelector('#chart-table-chart svg');
      const frame = svg.getBoundingClientRect();
      const problems = [];
      if (document.documentElement.scrollWidth > window.innerWidth) {
        problems.push('the page scrolls sideways');
      }
      const boxes = Array.from(svg.querySelectorAll('text')).map((text) => ({ text: text.textContent, isTilted: text.hasAttribute('transform'), box: text.getBoundingClientRect() }));
      boxes.forEach(({ text, box }) => {
        if (box.left < frame.left - 1 || box.right > frame.right + 1 || box.top < frame.top - 1 || box.bottom > frame.bottom + 1) {
          problems.push('outside: ' + text);
        }
      });
      const level = boxes.filter((one) => !one.isTilted);
      level.forEach((one, place) => level.slice(place + 1).forEach((other) => {
        if (one.box.left < other.box.right - 1 && other.box.left < one.box.right - 1 && one.box.top < other.box.bottom - 5 && other.box.top < one.box.bottom - 5) {
          problems.push('over each other: ' + one.text + ' | ' + other.text);
        }
      }));
      return problems;
    });

    // Every kind in light, in dark and at 400 px.
    async function lookAtKinds(name, kinds = KINDS) {
      for (const kind of kinds) {
        await el('kind').selectOption(kind);
        for (const look of ['light', 'dark', 'narrow']) {
          await page.setViewportSize({ width: look === 'narrow' ? 400 : 1280, height: 1000 });
          await page.evaluate((theme) => { document.documentElement.dataset.bsTheme = theme; }, look === 'dark' ? 'dark' : 'light');
          await page.waitForFunction(() => {
            const svg = document.querySelector('#chart-table-chart svg');
            return svg && Number(svg.getAttribute('width')) === Math.floor(svg.parentElement.clientWidth);
          });
          assert.deepStrictEqual(await layoutProblems(), [], `${name}, ${kind}, ${look}`);
          if (process.argv[3]) {
            await el('chart').screenshot({ path: path.join(process.argv[3], `${name}-${kind}-${look}.png`) });
          }
        }
      }
      await page.setViewportSize({ width: 1280, height: 1000 });
      await page.evaluate(() => { document.documentElement.dataset.bsTheme = 'light'; });
    }

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-chart-table').click();
    await page.waitForFunction(() => document.activeElement.id === 'chart-table-heading');
    assert.strictEqual(await page.locator('#screen-nav a[aria-current="page"]:visible').textContent(), 'Chart');
    assert.deepStrictEqual([await el('empty').isVisible(), await isDrawn(), await problem()], [true, false, '']);

    // Decimal commas, a negative number, a text, an empty cell and an empty label.
    await choose(csvFile('sales.csv', ['Id;Month;Sales;Costs;Tax;Profit', '1;January; 12,5 ;8;1;4,5', '2;February;-3,25;n/a;2;-5', '3;;20;;3;7', '4;April;7;5;4;2']));
    assert.deepStrictEqual([await chosenName('column'), await chosenName('value-1'), await chosenName('value-2'), await el('kind').inputValue()],
      ['Month', 'Sales', 'None', 'bars']);
    assert.deepStrictEqual([await isDrawn(), await el('empty').isVisible(), await el('decimal').inputValue(), await el('value-3-box').isVisible()],
      [true, false, ',', false]);
    assert.deepStrictEqual(await texts('.table-chart-title'), ['Sales by Month']);
    assert.deepStrictEqual(await texts('.table-chart-value'), ['12,5', '-3,25', '20', '7']);
    assert.deepStrictEqual(await texts('.table-chart-legend'), []);
    assert((await texts()).includes('Row 4'), 'an empty label is the row of the file');
    assert.strictEqual(await markCount(1), 4);
    assert.strictEqual(await el('chart').locator('svg').getAttribute('aria-label'),
      'Bars: Sales by Month. 4 rows. Sales goes from -3,25 (February) to 20 (Row 4).');
    assert.strictEqual(await el('left-out').textContent(), '');
    await lookAtKinds('one');

    // Four columns: the legend, what is left out, gaps in the line; a column keeps its colour.
    await el('value-2').selectOption({ label: 'Costs' });
    await el('value-3').selectOption({ label: 'Tax' });
    await el('value-4').selectOption({ label: 'Profit' });
    assert.deepStrictEqual(await texts('.table-chart-legend'), ['Sales', 'Costs', 'Tax', 'Profit']);
    assert.strictEqual(await el('left-out').textContent(), '1 cell is not a number and is left out: row 3 ("n/a"). 1 empty cell is left out.');
    await lookAtKinds('four');
    await el('kind').selectOption('line');
    assert.deepStrictEqual([await markCount(1, 'line'), await markCount(2, 'line'), await markCount(2)], [1, 2, 2]);
    await el('value-2').selectOption({ label: 'None' });
    assert.deepStrictEqual([await texts('.table-chart-legend'), await el('chart').locator('svg [data-series="2"]').count(),
      await el('chart').locator('svg path.table-chart-line[data-series="3"]').count() > 0], [['Sales', 'Tax', 'Profit'], 0, true]);

    // The pointer and the keyboard show a row; the colours are there and differ.
    const svgBox = await el('chart').locator('svg').boundingBox();
    await page.mouse.move(svgBox.x + svgBox.width - 20, svgBox.y + svgBox.height / 2);
    const tip = el('chart').locator('.table-chart-tip');
    assert.strictEqual(await tip.locator('.table-chart-tip-label').textContent(), 'April');
    if (process.argv[3]) {
      await page.screenshot({ path: path.join(process.argv[3], 'page.png') });
    }
    assert.deepStrictEqual(await tip.locator('.table-chart-tip-row').allTextContents(), ['7Sales', '4Tax', '2Profit']);
    await page.mouse.move(5, 5);
    assert(await tip.isHidden());
    await el('chart').focus();
    await page.keyboard.press('Home');
    await page.keyboard.press('ArrowRight');
    assert.strictEqual(await tip.locator('.table-chart-tip-label').textContent(), 'February');
    await page.waitForFunction(() => document.getElementById('job-announcer').textContent.includes('February: Sales -3,25, Tax 2, Profit -5.'));
    await page.keyboard.press('Escape');
    assert(await tip.isHidden());
    const strokes = await el('chart').locator('svg path.table-chart-line').evaluateAll((lines) => lines.map((line) => getComputedStyle(line).stroke));
    assert(new Set(strokes).size === 3 && !strokes.includes('none'), strokes.join());

    // The title of the user, and the reasons without a chart.
    await el('title').fill('A <b>year</b> & more');
    assert.deepStrictEqual(await texts('.table-chart-title'), ['A <b>year</b> & more']);
    await el('title').press('Enter');
    assert(await isDrawn());
    await el('value-2').selectOption({ label: 'Sales' });
    assert.deepStrictEqual([await problem(), await isDrawn()], ['"Sales" is chosen twice. Choose another column.', false]);
    await el('value-2').selectOption({ label: 'Month' });
    assert.strictEqual(await problem(), '"Month" is chosen twice. Choose another column.');
    await el('column').selectOption({ label: 'Id' });
    assert.strictEqual(await problem(), 'No cell of "Month" is a number. Choose another column.');
    await choose(csvFile('marks.csv', ['City,Weight', 'Rome,"1,5"', 'Oslo,"2,5"']));
    await el('decimal').selectOption('.');
    assert.strictEqual(await problem(), 'No cell of "Weight" is a number. Choose another column or the other decimal mark.');
    await el('decimal').selectOption(',');
    assert(await isDrawn());
    // The mark that the user chose stays when a second column is added.
    await choose(csvFile('unclear.csv', ['City,Weight,Size', 'Rome,"1,234","2,345"', 'Oslo,"2,500","3,456"']));
    assert.strictEqual(await el('decimal').inputValue(), '.');
    await el('decimal').selectOption(',');
    await el('value-2').selectOption({ label: 'Size' });
    assert.strictEqual(await el('decimal').inputValue(), ',');
    await choose(csvFile('words.csv', ['City,Country', 'Rome,Italy', 'Oslo,Norway']));
    assert.strictEqual(await problem(), 'No cell of "Country" is a number. Choose another column.');

    // Long labels, one row, numbers that are all 0, large numbers.
    await choose(csvFile('costs.csv', ['Department,Costs in the whole year,Budget'].concat(LONG_NAMES.map((name, pos) =>
      `"${name}",${(pos - 2) * 1234567.5},${pos * 1000000}`))));
    await lookAtKinds('long');
    assert.strictEqual(await el('chart').locator('svg b').count(), 0);
    await el('value-2').selectOption({ label: 'Budget' });
    await el('title').fill('The costs and the budget of all departments of the company in the year 2025, with the ones that were only planned');
    await lookAtKinds('long-two');
    await choose(csvFile('one.csv', ['Name,Number', 'Only,-5']));
    await lookAtKinds('single');
    await choose(csvFile('zero.csv', ['Name,Number', 'A,0', 'B,0']));
    await lookAtKinds('zero');

    // 60 bars are drawn, 61 are not; from then on a line is suggested.
    const rowsOf = (count) => ['Name,Up,Wave,Down,Noise'].concat(range(count).map((pos) =>
      `Customer ${pos + 1},${pos},${(20 * Math.sin(pos / 6)).toFixed(2)},${-pos / 2},${(pos * 7919) % 31}`));
    await choose(csvFile('sixty.csv', rowsOf(60)));
    assert.strictEqual(await chosenName('value-1'), 'Wave', 'a column that only counts the rows is not suggested');
    await el('value-1').selectOption({ label: 'Up' });
    await lookAtKinds('sixty');
    assert.strictEqual(await markCount(1), 60);
    await el('value-2').selectOption({ label: 'Wave' });
    await el('value-3').selectOption({ label: 'Down' });
    await el('value-4').selectOption({ label: 'Noise' });
    await lookAtKinds('sixty-four');
    await choose(csvFile('sixty-one.csv', rowsOf(61)));
    assert.strictEqual(await el('kind').inputValue(), 'line');
    for (const kind of ['bars', 'horizontal']) {
      await el('kind').selectOption(kind);
      assert.strictEqual(await problem(), 'Bars show up to 60 rows. This table has 61. Choose Line, or add up the rows with Totals of a Table.');
    }

    // 2,000 rows by day, all kinds that take them; one row more is too many.
    const days = (count) => ['Day,Visits,Orders'].concat(range(count).map((pos) =>
      `${isoDay(pos)},${Math.round(5000 + 2000 * Math.sin(pos / 60) + (pos * 7919) % 900)},${Math.round(3000 + pos + (pos * 104729) % 700)}`));
    await choose(csvFile('days.csv', days(2000)));
    assert.deepStrictEqual([await chosenName('column'), await el('kind').inputValue()], ['Day', 'line']);
    await lookAtKinds('days', ['line', 'points']);
    await el('value-2').selectOption({ label: 'Orders' });
    const drawMs = await page.evaluate(() => {
      const startMs = performance.now();
      document.getElementById('chart-table-kind').value = 'points';
      document.getElementById('chart-table-kind').dispatchEvent(new Event('change'));
      return performance.now() - startMs;
    });
    assert(drawMs < MAX_DRAW_MS, `2,000 rows took ${drawMs} ms`);
    assert.strictEqual(await markCount(2), 2000);
    await lookAtKinds('days-two', ['line', 'points']);
    await choose(csvFile('days.csv', days(2001)));
    await page.waitForFunction(() => document.getElementById('chart-table-problem').textContent ===
      'Line shows up to 2,000 rows. This table has 2,001. Add up the rows with Totals of a Table.');

    // Few dates start as a line; years are labels, not numbers.
    await choose(csvFile('years.csv', ['Year,People'].concat(range(30).map((pos) => `${1990 + pos},${50000 + pos * pos * 10}`))));
    assert.deepStrictEqual([await chosenName('column'), await chosenName('value-1')], ['Year', 'People']);
    await lookAtKinds('years');
    await choose(csvFile('week.csv', days(7)));
    assert.strictEqual(await el('kind').inputValue(), 'line');

    // An Excel file; pasted cells of one column get row numbers.
    await choose(Object.assign({ name: 'book.xlsx', mimeType: 'application/octet-stream' },
      { buffer: oneSheet(rowsXml([['City', 'Rain'], ['Rome', 3.5], ['Oslo', 7]])) }));
    assert.deepStrictEqual([await texts('.table-chart-title'), await markCount(1), await el('decimal-box').isHidden()], [['Rain by City'], 2, true]);
    await page.evaluate(() => {
      const clipboard = new DataTransfer();
      clipboard.setData('text/plain', 'Size\r\n5\r\n8\r\n-2\r\n');
      clipboard.setData('text/html', '<table><tr><td>Size</td></tr></table>');
      document.body.dispatchEvent(new ClipboardEvent('paste', { clipboardData: clipboard, bubbles: true, cancelable: true }));
    });
    await page.waitForFunction(() => document.getElementById('chart-table-file-name').textContent === 'Pasted table');
    assert.deepStrictEqual([await texts('.table-chart-title'), await texts('.table-chart-value'), await el('column-box').isHidden(), await el('value-2-box').isHidden()],
      [['Size'], ['5', '8', '-2'], true, true]);
    assert.deepStrictEqual(await texts('text[text-anchor="middle"]:not([class])'), ['2', '3', '4'], 'the labels are the rows of the file');
    await lookAtKinds('column');

    // A file that cannot be read leaves the chart of the one before.
    await page.setInputFiles(PREFIX + 'file', csvFile('empty.csv', ['']));
    await page.waitForFunction(() => document.getElementById('chart-table-file-error').textContent !== '');
    assert(await isDrawn());

    // A hidden chart is drawn at the right width when the screen shows again.
    await page.evaluate(() => { window.location.hash = '#home'; });
    await page.waitForFunction(() => document.getElementById('screen-chart-table').hidden);
    await page.setViewportSize({ width: 400, height: 1000 });
    await page.evaluate(() => { window.location.hash = '#chart-table'; });
    await page.waitForFunction(() => {
      const svg = document.querySelector('#chart-table-chart svg');
      return svg.clientWidth > 0 && Number(svg.getAttribute('width')) === svg.parentElement.clientWidth;
    });

    if (process.argv[3]) {
      await el('chart').scrollIntoViewIfNeeded();
      await page.screenshot({ path: path.join(process.argv[3], 'page-narrow.png') });
    }
    assert.deepStrictEqual(posts, [], 'nothing is sent');
    assert.deepStrictEqual(pageErrors, []);
    console.log(`Chart from a Table, 2,000 rows in ${Math.round(drawMs)} ms: OK`);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
