/*
 * find-duplicates.js -- checks the Find Duplicates screen in a browser: a typed list, a CSV file with its other columns, an
 * Excel file with two sheets, the ticks, the saved CSV file, Stop, reload, Results, no duplicates and 20,000 rows. Run:
 * node webui/tests/find-duplicates.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir;
 * FOLDER gets two screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { book, rowsXml } = require('./xlsx-maker.js');

const MAX_BLOCK_MS = 700;
const MANY_ROWS = 20000;
const PREFIX = '#find-duplicates-';

const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const textOf = (id) => el(id).textContent();
    const waitText = (id, text, timeout = 20000) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: timeout });
    const boxOf = (row) => el('row-' + (row - 1));
    const tickedCount = () => page.locator(PREFIX + 'rows input:checked').count();

    async function start() {
      const before = await el('saved').inputValue();
      await el('submit').click();
      // The new table is chosen and drawn: its buttons work.
      await page.waitForFunction((value) => document.getElementById('screen-find-duplicates').dataset.screenState === 'ready' &&
        document.getElementById('find-duplicates-saved').value !== value && !document.getElementById('find-duplicates-save').disabled,
      before, { timeout: 60000 });
      assert.strictEqual(await textOf('error-text'), '');
    }

    async function savedCsv(click = () => el('save').click()) {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      return { name: download.suggestedFilename(), text: fs.readFileSync(await download.path(), 'utf8') };
    }

    // The groups on the page: [[row, kind], ...] of each.
    const groups = () => page.locator(PREFIX + 'rows section').evaluateAll((sections) => sections.map((section) =>
      Array.from(section.querySelectorAll('li')).map((item) => [Number(item.querySelector('input').dataset.row) + 1,
        item.querySelector('strong').textContent])));

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-find-duplicates').click();
    await page.locator('#screen-nav a[aria-current="page"]', { hasText: 'Duplicates' }).waitFor();

    // A typed list. Nothing is ticked at first; the texts are shown as text.
    await waitText('submit-reason', 'Enter the texts first.');
    await el('input').fill('only one');
    await waitText('submit-reason', 'Comparing needs at least 2 texts.');
    await el('input').fill('<b>Blue garden chair</b>\n\nOak table, large\n<B>BLUE garden chair</B>\n=1+1\n<b>Blue garden chairs</b>\nLamp');
    await start();
    assert.deepStrictEqual(await groups(), [[[1, 'First'], [3, 'Same'], [5, (await groups())[0][2][1]]]]);
    assert.match((await groups())[0][2][1], /^\d\d% alike$/);
    assert.strictEqual(await page.locator('.find-duplicates-text').first().textContent(), '<b>Blue garden chair</b>');
    assert.strictEqual(await textOf('left-out'), '0 of 6 rows will be left out.');
    assert.strictEqual(await tickedCount(), 0);
    assert.match(await textOf('save-note'), /^The saved file has only the texts\..*a save from Results has every row/);
    await page.getByRole('checkbox', { name: 'Remove row 5', exact: true }).focus();
    await page.keyboard.press('Space');
    assert.strictEqual(await textOf('left-out'), '1 of 6 rows will be left out.');
    await el('tick-repeats').click();
    assert(!(await boxOf(1).isChecked()) && await boxOf(3).isChecked());
    assert.deepStrictEqual(await savedCsv(), { name: 'texts-cleaned.csv',
      text: '\uFEFF"Text"\r\n"<b>Blue garden chair</b>"\r\n"Oak table, large"\r\n"\'=1+1"\r\n"Lamp"\r\n' });
    await boxOf(1).check();
    assert(await page.locator(PREFIX + 'rows .find-duplicates-warning').isVisible());
    assert.strictEqual(await textOf('whole-groups'), 'In 1 group every row is ticked, so none of its rows stays in the file.');
    assert(await el('save').isEnabled());
    await el('clear').click();
    assert.strictEqual(await tickedCount(), 0);
    assert(await page.locator(PREFIX + 'rows .find-duplicates-warning').isHidden());
    await boxOf(3).check();

    // A CSV file with its other columns, a blank cell, a decimal comma and names that are empty or there twice.
    await page.setInputFiles(PREFIX + 'file', csvFile('customers.csv', ['Id;Name;Price;;Id', '1;Maria Silva;1,5;a;x', '2;John Smith;2;"b;c";x',
      '3;;3;;x', '4;Mario Silva;-4;;x', '5;maria  silva;5;"say ""hi""";x', '6;Jon Smith;6;;x']));
    await waitText('file-name', 'customers.csv');
    await el('column').selectOption('1');
    assert.strictEqual(await textOf('file-note'), '1 row without a text is in no group; it stays in the saved file.');
    await start();
    assert.deepStrictEqual(await groups(), [[[1, 'First'], [5, 'Same']]]);
    await page.getByRole('radio', { name: 'Also names with a typing error' }).check();
    await start();
    assert.deepStrictEqual((await groups()).map((group) => group.map((member) => member[0])), [[1, 4, 5], [2, 6]]);
    assert.match(await page.locator('.find-duplicates-words').first().textContent(), /Id: 1 · Price: 1,5 · Column 4: a · Id: x/);
    assert.match(await textOf('save-note'), /^The saved file has all 5 columns of your file\./);
    await boxOf(6).check();
    await boxOf(4).check();
    const cleaned = { name: 'customers-cleaned.csv', text: '\uFEFF"Id","Name","Price","","Id"\r\n1,"Maria Silva","1,5","a","x"\r\n' +
      '2,"John Smith",2,"b;c","x"\r\n3,"",3,"","x"\r\n5,"maria  silva",5,"say ""hi""","x"\r\n' };
    assert.deepStrictEqual(await savedCsv(), cleaned);
    if (process.argv[3]) {
      await page.screenshot({ path: path.join(process.argv[3], 'wide.png') });
      await page.setViewportSize({ width: 400, height: 900 });
      await page.screenshot({ path: path.join(process.argv[3], 'narrow-form.png') });
      await el('result-heading').scrollIntoViewIfNeeded();
      await el('result-heading').evaluate((heading) => heading.scrollIntoView());
      await page.screenshot({ path: path.join(process.argv[3], 'narrow.png') });
    }
    await page.setViewportSize({ width: 400, height: 900 });
    assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits 400 px');
    await page.setViewportSize({ width: 1280, height: 1000 });

    // The ticks belong to their table.
    await el('saved').selectOption({ index: 2 });
    await waitText('left-out', '1 of 6 rows');
    await page.waitForFunction(() => document.querySelector('.find-duplicates-text').textContent.includes('Blue'));
    assert(await boxOf(3).isChecked());

    // Results saves every row and opens the table with its ticks; a reload loses the ticks.
    await page.goto(new URL('#results/find_duplicates', process.argv[2]).href);
    const everyRow = await savedCsv(async () => {
      await page.locator('#results-select').click();
      await page.locator('#results-days input[type="checkbox"]').first().check();
      await page.getByRole('button', { name: 'Save', exact: true }).click();
    });
    assert.strictEqual(everyRow.name, 'customers.csv');
    assert.deepStrictEqual(everyRow.text.trimEnd().split('\r\n').slice(4), ['4,"Mario Silva",-4,"","x"', '5,"maria  silva",5,"say ""hi""","x"', '6,"Jon Smith",6,"","x"']);
    const link = page.locator('#results-days a[href^="#find-duplicates/"]').first();
    await link.click();
    await waitText('result-detail', 'also names with a typing error');
    assert.strictEqual(await tickedCount(), 2);
    await page.reload();
    await waitText('left-out', '0 of 6 rows will be left out.');
    assert.strictEqual(await tickedCount(), 0);
    assert.strictEqual((await groups()).length, 2);

    // An Excel file with two sheets, without the other columns.
    await page.setInputFiles(PREFIX + 'file', { name: 'lists.xlsx', mimeType: '', buffer: book([
      { name: 'Notes', xml: rowsXml([['Note'], ['Nothing here']]) },
      { name: 'Items', xml: rowsXml([['Id', 'Item'], [1, 'Red wooden bench'], [2, 'Red wooden bench'], [3, 'Glass']]) }]) });
    await waitText('file-name', 'lists.xlsx');
    await el('sheet').selectOption({ label: 'Items' });
    await waitText('count', '3 texts');
    await el('keep-columns').uncheck();
    await start();
    await el('tick-repeats').click();
    assert.strictEqual(await textOf('left-out'), '1 of 3 rows will be left out.');
    assert.deepStrictEqual(await savedCsv(), { name: 'lists-cleaned.csv', text: '\uFEFF"Item"\r\n"Red wooden bench"\r\n"Glass"\r\n' });

    // Every kind of cell comes back as it was, from CSV and Excel; the name of a single column and of its file stay.
    const cells = [['Código', 'Nome', 'Nota "x"\nfim'], ['007', 'São José, "Zé"', 'a\nb;c'], ['008', '', ' '], ['009', 'são josé  "zé"', '01,50'], ['010', 'Água', '']];
    const quoted = (cell) => /^\d+$/.test(cell) ? cell : '"' + cell.replace(/"/g, '""') + '"';
    const csvOf = (rows) => '\uFEFF' + rows.map((row) => row.map(quoted).join(',')).join('\r\n') + '\r\n';
    const xmlText = (cell) => cell.replace(/"/g, '&quot;');
    for (const [name, buffer] of [['exact.csv', Buffer.from(csvOf(cells))],
      ['exact.xlsx', book([{ name: 'A', xml: rowsXml(cells.map((row) => row.map(xmlText))) }])]]) {
      await page.setInputFiles(PREFIX + 'file', { name: name, mimeType: '', buffer: buffer });
      await waitText('file-name', name);
      await el('column').selectOption('1');
      await el('keep-columns').check();
      await start();
      assert.strictEqual(await tickedCount(), 0);
      assert.deepStrictEqual(await savedCsv(), { name: 'exact.csv', text: csvOf(cells) });
      await boxOf(1).check();
      assert.deepStrictEqual(await savedCsv(), { name: 'exact-cleaned.csv', text: csvOf(cells.filter((unused, row) => row !== 1)) });
    }
    await page.setInputFiles(PREFIX + 'file', csvFile('mails.csv', ['E-mail', 'a.person@example.org', '', 'A.Person@example.org', 'b@example.org']));
    await waitText('file-name', 'mails.csv');
    await start();
    assert.strictEqual(await tickedCount(), 0);
    await el('tick-repeats').click();
    assert.deepStrictEqual(await savedCsv(), { name: 'mails-cleaned.csv', text: '\uFEFF"E-mail"\r\n"a.person@example.org"\r\n"b@example.org"\r\n' });

    // No duplicates.
    await el('type').click();
    await el('input').fill('Apples and pears\nA long wooden table\nZebra');
    await start();
    assert.strictEqual(await textOf('none'), 'No duplicates were found in 3 rows.');
    assert(await el('found').isHidden() && await el('save').isHidden());

    // Texts with other numbers are no duplicates, unless a digit can be the typing error.
    await page.setInputFiles(PREFIX + 'file', csvFile('invoices.csv', ['Text', 'Invoice 123 paid', 'Invoice 124 paid', 'Invoice 123 paids']));
    await waitText('file-name', 'invoices.csv');
    await page.getByRole('radio', { name: 'Nearly the same text' }).check();
    await start();
    assert.deepStrictEqual((await groups()).map((group) => group.map((member) => member[0])), [[1, 3]]);
    await page.getByRole('radio', { name: 'Also names with a typing error' }).check();
    await start();
    assert.deepStrictEqual((await groups()).map((group) => group.map((member) => member[0])), [[1, 2, 3]]);

    // Many rows: one group with 5,000 and 1,000 with 15; the longest block of the page counts.
    const many = Array.from({ length: MANY_ROWS }, (unused, row) => row + ',' +
      (row % 4 === 0 ? 'The same words' : 'Item ' + String((row * 7919) % 1000).padStart(4, '0').split('').map((digit) => 'abcdefghij'[digit].repeat(4)).join('')) +
      ',' + 'other text '.repeat(3) + row);
    await page.setInputFiles(PREFIX + 'file', csvFile('many.csv', ['Id,Text,More'].concat(many)));
    await waitText('count', '20,000 texts');
    await el('column').selectOption('1');
    await page.evaluate(() => {
      let last = performance.now();
      window.longestMs = 0;
      setInterval(() => {
        window.longestMs = Math.max(window.longestMs, performance.now() - last);
        last = performance.now();
      }, 5);
    });
    await page.getByRole('radio', { name: 'The same text, ignoring capitals and punctuation' }).check();
    await start();
    await waitText('more-note', '100 of ');
    assert.strictEqual(await page.locator(PREFIX + 'rows section').count(), 100);
    const large = page.locator(PREFIX + 'rows section').first();
    assert.strictEqual(await large.locator('h3').textContent(), 'Group 1 · 5,000 rows');
    await large.getByRole('button', { name: 'Show 200 more rows' }).click();
    assert.strictEqual(await large.locator('li').count(), 220);
    assert.strictEqual(await page.evaluate(() => document.activeElement.dataset.row), String(20 * 4));
    await el('tick-repeats').click();
    const leftOut = await textOf('left-out');
    await el('more').click();
    assert.strictEqual(await page.locator(PREFIX + 'rows section').count(), 200);
    assert.strictEqual(await page.evaluate(() => document.activeElement.textContent.split(' · ')[0]), 'Group 101');
    assert.strictEqual(await page.locator(PREFIX + 'rows section').last().locator('input:checked').count() > 0, true);
    const saved = await savedCsv();
    const longestMs = await page.evaluate(() => window.longestMs);
    console.log('20,000 rows: ' + leftOut + ' Longest block ' + Math.round(longestMs) + ' ms');
    assert.strictEqual(saved.text.trimEnd().split('\r\n').length - 1, MANY_ROWS - Number(leftOut.split(' ')[0].replace(',', '')));
    assert(longestMs < MAX_BLOCK_MS);

    // Stop: long texts that look alike keep the server busy.
    await page.setInputFiles(PREFIX + 'file', csvFile('slow.csv', ['Text'].concat(Array.from({ length: MANY_ROWS }, (unused, row) =>
      Array.from({ length: 10 }, (alsoUnused, pos) => 'word' + (row * (pos + 3) * 7919) % 60).join(' ')))));
    await waitText('file-name', 'slow.csv');
    await page.getByRole('radio', { name: 'Also names with a typing error' }).check();
    await el('submit').click();
    await waitText('progress-text', 'Row ');
    await el('stop').click();
    await waitText('stopped', 'Stopped. Nothing was kept.');
    assert.match(await textOf('result-detail'), /many\.csv$/);

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
