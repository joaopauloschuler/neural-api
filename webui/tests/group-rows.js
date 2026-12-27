/*
 * group-rows.js -- checks the Group Rows screen in a browser: a CSV file and a sheet of an Excel file with three clear groups, the
 * suggested types, the reasons that keep "Make groups" off, a run with its tries, the cards, names of groups also from two pages,
 * the rows of a group, thousands separators, the saved CSV file, Stop, reload, Results, an old address, texts with HTML, only the keyboard, 400 px, dark
 * and 20,000 rows. Run: node webui/tests/group-rows.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway
 * --data-dir; FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { book, rowsXml } = require('./xlsx-maker.js');

const MAX_BLOCK_MS = 700;
const MANY_ROWS = 20000;
const PREFIX = '#group-rows-';
// 60, 50 and 40 of 150 rows.
const KINDS = [
  { age: 25, spent: 12.5, city: 'Rome', plan: 'Basic' },
  { age: 45, spent: 80.5, city: 'Oslo', plan: 'Plus' },
  { age: 70, spent: 200.5, city: 'Lima <b>x</b>', plan: 'Gold' }
];
const kindOf = (row) => row % 15 < 6 ? 0 : row % 15 < 11 ? 1 : 2;

const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });

// Id, age, money spent, city, plan; every tenth row of the first kind lives in Oslo.
function customer(row) {
  const kind = KINDS[kindOf(row)];
  return [row + 1, kind.age + row % 5 - 2, (kind.spent + row % 3).toFixed(1), kindOf(row) === 0 && row % 10 === 0 ? 'Oslo' : kind.city, kind.plan];
}

(async () => {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    context.on('page', (opened) => opened.on('pageerror', (error) => pageErrors.push(error.message)));
    const page = await context.newPage();
    const el = (id, on = page) => on.locator(PREFIX + id);
    const shownText = (id) => el(id).textContent();
    const waitText = (id, text, on = page, timeout = 20000) => on.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: timeout });
    const card = (groupPos, on = page) => el('rows', on).locator('> li').nth(groupPos);
    const cardPart = (groupPos, name, on = page) => card(groupPos, on).locator('[data-field="' + name + '"]');
    const cardNames = (on = page) => el('rows', on).locator('h3').allTextContents();
    const types = () => el('columns').locator('select').evaluateAll((selects) => selects.map((select) => select.value));
    const announced = (text, on = page) => on.waitForFunction((wanted) =>
      document.getElementById('job-announcer').textContent.includes(wanted), text, { timeout: 10000 });
    const hasFocus = (selector) => page.waitForFunction((wanted) => document.activeElement.matches(wanted), selector, { timeout: 5000 });

    async function choose(file) {
      await page.setInputFiles(PREFIX + 'file', file);
      await waitText('file-name', file.name);
      await page.waitForFunction(() => !document.getElementById('group-rows-submit-reason').textContent.includes('Reading'));
    }

    async function waitTable(before) {
      await page.waitForFunction((value) => document.getElementById('screen-group-rows').dataset.screenState === 'ready' &&
        document.getElementById('group-rows-saved').value !== value && !document.getElementById('group-rows-save').disabled,
      before, { timeout: 90000 });
      assert.strictEqual(await shownText('error-text'), '');
    }

    async function start() {
      const before = await el('saved').inputValue();
      await el('submit').click();
      await waitTable(before);
    }

    async function rename(groupPos, name, on = page) {
      await cardPart(groupPos, 'rename', on).click();
      await cardPart(groupPos, 'input', on).fill(name);
      await cardPart(groupPos, 'input', on).press('Enter');
    }

    async function savedCsv(click = () => el('save').click()) {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      return { name: download.suggestedFilename(), lines: fs.readFileSync(await download.path(), 'utf8').replace('\uFEFF', '').trimEnd().split('\r\n') };
    }

    // Light and dark at both widths, and no sideways scroll.
    async function takePictures() {
      for (const scheme of ['light', 'dark']) {
        if (await page.locator('html').getAttribute('data-bs-theme') !== scheme) {
          await page.locator('#theme-toggle').click();
        }
        for (const width of [1280, 400]) {
          await page.setViewportSize({ width: width, height: 1000 });
          assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits ' + width + ' px');
          const lefts = await el('rows').locator('> li').evaluateAll((cards) => cards.map((one) => Math.round(one.getBoundingClientRect().left)));
          assert.strictEqual(new Set(lefts).size === 1, width === 400);
          if (process.argv[3]) {
            for (const [name, id] of [['form', 'heading'], ['result', 'saved-box'], ['rows', 'list']]) {
              await el(id).evaluate((element) => element.scrollIntoView());
              await page.screenshot({ path: path.join(process.argv[3], scheme + '-' + width + '-' + name + '.png') });
            }
          }
        }
      }
      await page.setViewportSize({ width: 1280, height: 1000 });
    }

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-group-rows').click();
    // The page follows the new address a moment after the click.
    await hasFocus('#group-rows-heading');
    assert.strictEqual(await page.locator('#screen-nav a[aria-current="page"]:visible').textContent(), 'Group');
    assert.strictEqual(await page.locator('#screens-list a[aria-current="page"]').textContent(), 'Group Rows');
    assert.strictEqual(await el('groups').inputValue(), '3');
    await waitText('submit-reason', 'Choose a CSV or Excel file first.');

    // A file with a row number, a column "Group", a decimal comma, a row whose cells that count are empty.
    const people = Array.from({ length: 150 }, (unused, row) => customer(row));
    const lines = ['Id;Age;Spent;City;Plan;Group;Note'].concat(people.map((cells, row) =>
      cells.join(';').replace(/(\d)\.(\d)/, '$1,$2') + ';old;' + (row === 0 ? '=1+1' : '')), '151;;;;;old;');
    await choose(csvFile('customers.csv', lines));
    assert.strictEqual(await shownText('file-size'), '151 rows, 7 columns');
    assert.deepStrictEqual(await types(), ['ignore', 'number', 'number', 'category', 'category', 'ignore', 'ignore']);
    assert.strictEqual(await el('decimal').inputValue(), ',');

    // The reasons, each for what the server refuses.
    await el('groups').selectOption('12');
    const setType = (columnPos, type) => el('columns').locator('select').nth(columnPos).selectOption(type);
    for (const columnPos of [1, 2, 3]) {
      await setType(columnPos, 'ignore');
    }
    assert.strictEqual(await shownText('submit-reason'), 'Only 3 rows are different in the columns that count, so they cannot make 12 groups. Choose fewer groups or use more columns.');
    await setType(4, 'ignore');
    assert.strictEqual(await shownText('submit-reason'), 'Every column is left out. Choose Number or Category for at least one.');
    await setType(3, 'number');
    assert((await shownText('submit-reason')).includes('Row 1 of the column "City" is not a number: "Oslo"'));
    assert(await el('submit').isDisabled());
    const refusals = [
      [['A,B'].concat(Array.from({ length: 9 }, (unused, row) => 'x' + row % 2 + ',' + row % 4), ',', ' , '), 'At least 10 rows with a filled cell in the columns that count are needed. This table has 9.'],
      [['A,B'], 'This file has no rows below the column names.'],
      [['A,B'].concat(Array.from({ length: MANY_ROWS + 1 }, () => 'a,1')), 'A table can have up to 20,000 rows.'],
      [[Array.from({ length: 11 }, (unused, pos) => 'c' + pos).join(',')].concat(Array.from({ length: 200 }, (unused, row) =>
        Array.from({ length: 11 }, () => 'v' + row % 50).join(','))), 'The categories have too many different values together.']
    ];
    for (const [pos, [refused, reason]] of refusals.entries()) {
      await choose(csvFile('refused' + pos + '.csv', refused));
      await el('header').check();
      assert((await shownText('submit-reason')).includes(reason), reason + ' -- ' + await shownText('submit-reason'));
    }

    // Only the keyboard: choose, start.
    await el('choose-other').focus();
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.keyboard.press('Enter')]);
    await chooser.setFiles(csvFile('customers.csv', lines));
    await waitText('file-size', '151 rows');
    await el('groups').focus();
    await page.keyboard.press('Home');
    await page.keyboard.press('ArrowDown');
    assert.strictEqual(await el('groups').inputValue(), '3');
    let sawTry = false;
    const watchTries = page.waitForFunction(() => /^Try \d of 8$/.test(document.getElementById('group-rows-progress-text').textContent),
      null, { polling: 5, timeout: 30000 }).then(() => { sawTry = true; });
    // A small table ends too soon to show its tries, so its first list of jobs is one of a run on its way.
    let isHeld = true;
    await page.route('**/api/jobs*', async (route) => {
      const reply = await route.fetch();
      const body = await reply.json();
      (body.jobs || []).filter((one) => isHeld && one.kind === 'group_rows').forEach((one) => Object.assign(one,
        { state: 'running', detail: 'Try 3 of 8', step: 3, step_count: 8, fraction: 0.25, finished_ms: 0, result: null }));
      await route.fulfill({ response: reply, json: body });
    });
    await page.keyboard.press('Tab');
    await hasFocus('#group-rows-submit');
    await page.keyboard.press('Enter');
    await watchTries;
    await hasFocus('#group-rows-stop');
    assert(sawTry);
    isHeld = false;
    await waitTable('');
    await page.unroute('**/api/jobs*');
    await announced('150 of 151 rows in 3 groups.');
    await hasFocus('#group-rows-submit');

    assert.match(await shownText('found'), /^150 of 151 rows in 3 groups\. 1 row has no group, because every cell that counts is empty\. The groups account for \d\d% of the differences between the rows\.$/);
    assert.strictEqual(await shownText('result-detail'), 'Age, Spent, City, Plan · customers.csv');
    assert.deepStrictEqual(await cardNames(), ['Group 1', 'Group 2', 'Group 3']);
    assert.strictEqual(await cardPart(0, 'size').textContent(), '60 rows (40%)');
    const facts = async (groupPos) => (await cardPart(groupPos, 'columns').locator('li').allTextContents()).sort();
    const first = await facts(0);
    assert.match(first[0], /^Age: typically 25 \(all rows: \d+\)$/);
    assert.match(first[1], /^City: Rome \d\d% \(all rows: \d\d%\), Oslo \d+% \(all rows: \d\d%\)$/);
    assert.strictEqual(first[2], 'Plan: Basic 100% (all rows: 40%)');
    assert.match(first[3], /^Spent: typically 13,5 \(all rows: \d+,5\)$/);
    assert((await facts(2)).includes('City: Lima <b>x</b> 100% (all rows: 27%)'));
    assert(await cardPart(0, 'show-all').isHidden());

    // The rows of a group.
    assert.deepStrictEqual(await el('group').locator('option').allTextContents(), ['Group 1 · 60 rows', 'Group 2 · 50 rows', 'Group 3 · 40 rows', 'No group · 1 row']);
    assert.strictEqual(await el('list-rows').locator('tr').count(), 60);
    await el('group').selectOption({ label: 'No group · 1 row' });
    assert.deepStrictEqual(await el('list-rows').locator('td').allTextContents(), ['151', '151', '–', '–', '–', '–', 'old', '–']);
    await el('group').selectOption({ label: 'Group 3 · 40 rows' });
    assert.strictEqual(await el('list-rows').locator('tr').nth(0).locator('td').nth(4).textContent(), 'Lima <b>x</b>');
    assert.strictEqual(await page.locator('#screen-group-rows b').count(), 0);

    // Names, by the keyboard: Enter saves, Escape cancels, the focus returns.
    await cardPart(0, 'rename').focus();
    await page.keyboard.press('Enter');
    await hasFocus('#group-rows-card-0-input');
    await page.keyboard.type('Never');
    await page.keyboard.press('Escape');
    await hasFocus('[aria-label="Rename Group 1"]');
    await page.keyboard.press('Enter');
    await page.keyboard.type('Group 2');
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.getElementById('group-rows-card-0-error').textContent === 'Another group has the name "Group 2". Type a different one.');
    await cardPart(0, 'input').fill('x'.repeat(61));
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.getElementById('group-rows-card-0-error').textContent === 'A name can have up to 60 characters. Shorten it.');
    await cardPart(0, 'input').fill('');
    await page.keyboard.type('Young <i>');
    await page.keyboard.press('Enter');
    await hasFocus('[aria-label="Rename Young <i>"]');
    await announced('The group is called Young <i> now. This table is now marked Keep.');
    assert.strictEqual(await page.locator('#group-rows-keep').getAttribute('aria-pressed'), 'true');
    assert.strictEqual(await el('group').locator('option').first().textContent(), 'Young <i> · 60 rows');
    await page.reload();
    await waitText('result-detail', 'customers.csv');
    assert.deepStrictEqual(await cardNames(), ['Young <i>', 'Group 2', 'Group 3']);

    // Another page renames: the names are read again, what was typed stays, and Enter then saves it.
    const other = await context.newPage();
    await other.goto(new URL('#group-rows', process.argv[2]).href);
    await waitText('result-detail', 'customers.csv', other);
    await cardPart(2, 'rename').click();
    await cardPart(2, 'input').fill('Rich');
    await rename(1, 'Middle', other);
    await other.waitForFunction(() => document.getElementById('group-rows-card-1-name').textContent === 'Middle');
    await cardPart(2, 'input').press('Enter');
    await page.waitForFunction(() => document.getElementById('group-rows-card-2-error').textContent.startsWith('The groups were renamed somewhere else.'));
    assert.deepStrictEqual(await cardNames(), ['Young <i>', 'Middle', 'Group 3']);
    assert.strictEqual(await cardPart(2, 'input').inputValue(), 'Rich');
    await cardPart(2, 'input').press('Enter');
    await hasFocus('[aria-label="Rename Rich"]');
    // The answer of a name that was saved is lost: the same name again counts as saved.
    await page.route('**/names', async (route) => { await route.fetch(); await route.abort(); }, { times: 1 });
    await rename(2, 'Older');
    await page.waitForFunction(() => document.getElementById('group-rows-card-2-error').textContent !== '');
    await cardPart(2, 'input').press('Enter');
    await hasFocus('[aria-label="Rename Older"]');
    // No place for the mark Keep.
    await page.route('**/names', async (route) => {
      const reply = await route.fetch();
      await route.fulfill({ response: reply, json: Object.assign(await reply.json(), { keep_limit_reached: true }) });
    }, { times: 1 });
    await rename(1, 'In between');
    await waitText('action-error', 'The name was saved, but this table is not protected: all ');
    await other.close();

    // Every row and column of the file, then the group under a free name.
    const saved = await savedCsv();
    assert.strictEqual(saved.name, 'customers-groups.csv');
    assert.strictEqual(saved.lines[0], '"Id","Age","Spent","City","Plan","Group","Note","Group (2)"');
    const names = ['Young <i>', 'In between', 'Older'];
    assert.deepStrictEqual(saved.lines.slice(1), people.map((cells, row) => cells[0] + ',' + cells[1] + ',"' + cells[2].replace('.', ',') + '","' +
      cells[3] + '","' + cells[4] + '","old","' + (row === 0 ? '\'=1+1' : '') + '","' + names[kindOf(row)] + '"')
      .concat('151,"","","","","old","",""'));
    assert((await shownText('save-note')).startsWith('The saved file has every row and column of customers.csv, then Group (2) with the name of the group.'));
    // The groups of a saved file do not count in the next run, unless the user says so.
    await choose(csvFile('customers-groups.csv', saved.lines));
    assert.strictEqual((await types())[7], 'ignore');
    assert.strictEqual(await el('columns').locator('> li').nth(7).locator('[data-field="note"]').textContent(),
      'May be the groups of an earlier run. If it should count, choose Category · 1 empty cell');
    await choose(csvFile('customers.csv', lines));
    await page.waitForFunction(() => !document.body.innerText.includes('Contact is back.'), null, { timeout: 15000 });
    await takePictures();

    // A sheet of an Excel file with more than five columns that count, and fewer groups than asked for.
    const wide = people.map((cells, row) => cells.concat(row % 2 ? 'Yes' : 'No', kindOf(row) * 3 + row % 2 + 0.5, row % 4 ? '' : row % 8 ? 'a' : 'b'));
    await choose({ name: 'people.xlsx', mimeType: '', buffer: book([{ name: 'Notes', xml: rowsXml([['Note'], ['Nothing here']]) },
      { name: 'People', xml: rowsXml([['Id', 'Age', 'Spent', 'City', 'Plan', 'Member', 'Score', 'Extra']].concat(wide)) }]) });
    await el('sheet').selectOption({ label: 'People' });
    await waitText('file-size', '150 rows, 8 columns');
    assert.deepStrictEqual(await types(), ['ignore', 'number', 'number', 'category', 'category', 'category', 'number', 'category']);
    await start();
    assert.strictEqual(await cardPart(0, 'columns').locator('li').count(), 5);
    await cardPart(0, 'show-all').click();
    assert.strictEqual(await cardPart(0, 'columns').locator('li').count(), 7);
    assert.strictEqual(await cardPart(0, 'show-all').textContent(), 'Show fewer columns');
    assert((await facts(0)).some((text) => /^Extra: .* · filled in \d+ of \d+ rows$/.test(text)));
    // Numbers with thousands separators go to the server and into the saved file as the user wrote them.
    const incomes = Array.from({ length: 20 }, (unused, row) => (row % 2 ? '52,' : '1,') + (100 + row * 37) + '.50');
    await choose(csvFile('incomes.csv', ['Income,City'].concat(incomes.map((income, row) => '"' + income + '",' + (row % 3 ? 'Rome' : 'Oslo')))));
    assert.deepStrictEqual([await types(), await el('decimal').inputValue()], [['number', 'category'], '.']);
    await el('columns').locator('select').nth(1).selectOption('number');
    assert.strictEqual(await shownText('submit-reason'), 'Row 1 of the column "City" is not a number: "Oslo". The decimal mark is ".". ' +
      'Write numbers such as 1234.5 or 1,234.5, without units.');
    await el('columns').locator('select').nth(1).selectOption('category');
    const [incomeRequest] = await Promise.all([page.waitForRequest((sent) => sent.method() === 'POST' && sent.url().endsWith('/api/group-rows')), start()]);
    assert.deepStrictEqual(incomeRequest.postDataJSON().rows.map((cells) => cells[0]), incomes);
    assert.deepStrictEqual((await savedCsv()).lines.slice(1).map((line) => line.split('",')[0]), incomes.map((income) => '"' + income));
    await choose(csvFile('few.csv', ['Size'].concat(Array.from({ length: 20 }, (unused, row) => ['1', '1.0', '2'][row % 3]))));
    await start();
    assert.match(await shownText('found'), /^20 rows in 2 groups\. You asked for 3, but too few rows are different\. /);

    // Results saves, renames and opens the table.
    await page.goto(new URL('#results/group_rows', process.argv[2]).href);
    await page.locator('#results-days').getByText('customers.csv · 3 groups').first().waitFor();
    assert.deepStrictEqual(await savedCsv(async () => {
      await page.locator('#results-select').click();
      await page.locator('#results-days input[type="checkbox"]').last().check();
      await page.getByRole('button', { name: 'Save', exact: true }).click();
    }), saved);
    const address = await page.locator('#results-days a[href^="#group-rows/"]').last().getAttribute('href');
    await page.locator('#results-days a[href^="#group-rows/"]').last().click();
    await waitText('result-detail', 'Age, Spent, City, Plan · customers.csv');
    await page.locator('#group-rows-rename').click();
    await page.locator('#group-rows-rename-input').fill('Spring');
    await page.keyboard.press('Enter');
    await waitText('result-heading', 'Spring');
    await el('delete').click();
    await page.getByText('The table and the names of its groups are deleted from the server.').waitFor();
    await page.locator('#confirm-dialog-accept').click();
    await waitText('result-detail', 'Size · few.csv');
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
    await choose(csvFile('many.csv', ['Id,Age,Spent,City,Plan'].concat(Array.from({ length: MANY_ROWS }, (unused, row) => customer(row).join(',')))));
    await el('groups').selectOption('12');
    const detailBefore = await shownText('result-detail');
    await el('submit').click();
    await waitText('progress-text', 'Preparing the table…');
    await el('stop').click();
    await waitText('stopped', 'Stopped. Nothing was kept.');
    assert.strictEqual(await shownText('result-detail'), detailBefore);
    await el('groups').selectOption('3');
    const startedMs = Date.now();
    await start();
    const runMs = Date.now() - startedMs;
    assert.strictEqual(await cardPart(0, 'size').textContent(), '8,003 rows (40%)');
    assert.strictEqual(await shownText('more-note'), '100 of 8,003 rows are shown.');
    await el('more').click();
    await hasFocus('#group-rows-list-rows tr:nth-child(101)');
    await rename(0, 'Many');
    await hasFocus('[aria-label="Rename Many"]');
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
