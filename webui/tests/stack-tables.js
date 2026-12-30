/*
 * stack-tables.js -- checks the Put Tables Together screen in a browser: files whose columns match, other orders and spellings,
 * their order, columns to choose, to add and to leave out, the File column, decimal marks with the cells that stay, both warnings about dates,
 * an Excel file with sheets, wrong and too many files, the limits, saved files, "Use in…" Totals, reload, Results, Stop, 400 px,
 * dark and many rows. Run:
 * node webui/tests/stack-tables.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir; FOLDER
 * gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { oneSheet, rowsXml } = require('./xlsx-maker.js');

const MAX_BLOCK_MS = 700;
const PREFIX = '#stack-tables-';

const range = (count) => Array.from({ length: count }, (unused, pos) => pos);
const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });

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
    const reason = () => shownText('submit-reason');
    const fileNames = () => el('files').locator('[data-field="name"]').allTextContents();
    const fileRow = (name) => el('files').locator('li').filter({ has: page.getByText(name, { exact: true }) });
    const pick = (column, file) => el('grid').getByLabel(column + ' from ' + file, { exact: true });
    const chosenIn = (column, file) => pick(column, file).locator('option:checked').textContent();
    const resultNames = () => el('grid-rows').locator('input').evaluateAll((inputs) => inputs.map((input) => input.value));
    const tableRows = () => el('rows').locator('tr').evaluateAll((rows) => rows.map((row) => Array.from(row.cells, (cell) => cell.textContent)));
    const headNames = () => el('head').locator('th').allTextContents();
    const marks = () => el('marks').locator('p').allTextContents();
    const settled = () => page.waitForFunction(() => !/Reading/.test(document.getElementById('stack-tables-submit-reason').textContent));

    // Starts with no file; a hidden input takes them all at once.
    async function choose(files, isAdding) {
      while (!isAdding && await el('files').locator('li').count()) {
        await el('files').locator('[data-field="remove"]').first().click();
      }
      await page.setInputFiles(PREFIX + 'file', files);
      await settled();
    }

    async function run() {
      const before = await el('saved').inputValue();
      assert.strictEqual(await reason(), '');
      const [request] = await Promise.all([page.waitForRequest((sent) => sent.method() === 'POST' && sent.url().endsWith('/api/stack-tables')),
        el('submit').click()]);
      await page.waitForFunction((value) => document.getElementById('screen-stack-tables').dataset.screenState === 'ready' &&
        (document.getElementById('stack-tables-saved').value !== value && !document.getElementById('stack-tables-save').disabled ||
        document.getElementById('stack-tables-error-text').textContent), before, { timeout: 60000 });
      assert.strictEqual(await shownText('error-text'), '');
      return request.postDataJSON();
    }

    async function saved(id) {
      const [download] = await Promise.all([page.waitForEvent('download'), el(id).click()]);
      return { name: download.suggestedFilename(), text: fs.readFileSync(await download.path(), 'utf8').replace('\uFEFF', '') };
    }

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-stack-tables').click();
    await page.waitForFunction(() => document.activeElement.id === 'stack-tables-heading');
    assert.strictEqual(await page.locator('#screen-nav a[aria-current="page"]:visible').textContent(), 'Together');
    await waitText('submit-reason', 'Choose two or more CSV or Excel files.');

    // The normal case: choose the files, press the button. Another order, upper case and spaces change nothing.
    await choose([csvFile('jan.csv', ['Name,Price,Note', 'Ann,1.50,=1+1', '007,20,<b>x</b>'])]);
    assert.strictEqual(await reason(), 'Choose at least one more file.');
    assert(await el('together').isHidden());
    await choose([csvFile('feb.csv', [' price ,NAME,note', '3.25,Bob,', '4,Eve,late']), csvFile('mar.csv', ['name,note,price', 'Zoe,,5'])], true);
    assert.deepStrictEqual(await fileNames(), ['jan.csv', 'feb.csv', 'mar.csv']);
    assert.strictEqual(await shownText('match-text'), 'All 3 columns match.');
    assert.deepStrictEqual([await el('grid').isVisible(), await el('unused-box').isVisible(), await el('marks-box').isVisible(), await el('dates-box').isVisible()],
      [false, false, false, false]);
    const sent = await run();
    assert.deepStrictEqual(sent.columns, ['Name', 'Price', 'Note']);
    assert.deepStrictEqual([sent.file_column, sent.decimal, sent.tables.map((table) => table.name)], ['File', '.', ['jan.csv', 'feb.csv', 'mar.csv']]);
    const threeFiles = [['jan.csv', 'Ann', '1.50', '=1+1'], ['jan.csv', '007', '20', '<b>x</b>'], ['feb.csv', 'Bob', '3.25', ''], ['feb.csv', 'Eve', '4', 'late'],
      ['mar.csv', 'Zoe', '5', '']];
    assert.deepStrictEqual([await headNames(), await tableRows()], [['File', 'Name', 'Price', 'Note'], threeFiles]);
    assert.strictEqual(await shownText('found'), '5 rows and 4 columns from 3 files.');
    assert.deepStrictEqual(await el('tables').locator('li').allTextContents(), ['jan.csv: 2 rows.', 'feb.csv: 2 rows.', 'mar.csv: 1 row.']);
    assert.strictEqual(await page.locator('#screen-stack-tables td b').count(), 0);
    assert.deepStrictEqual(await saved('save'), { name: 'jan-together.csv',
      text: '"File","Name","Price","Note"\r\n"jan.csv","Ann",1.50,"\'=1+1"\r\n"jan.csv",007,20,"<b>x</b>"\r\n"feb.csv","Bob",3.25,""\r\n"feb.csv","Eve",4,"late"\r\n"mar.csv","Zoe",5,""\r\n' });
    assert.strictEqual((await saved('save-excel')).name, 'jan-together.xlsx');
    const firstOutput = await el('saved').inputValue();

    // The order of the files: the first one goes down twice, by keyboard, and the focus stays on it.
    const fileButton = (label) => el('files').getByRole('button', { name: label, exact: true });
    await fileButton('Move down jan.csv').focus();
    await page.keyboard.press('Enter');
    assert(await fileButton('Move down jan.csv').evaluate((button) => button === document.activeElement));
    await page.keyboard.press('Enter');
    assert.deepStrictEqual(await fileNames(), ['feb.csv', 'mar.csv', 'jan.csv']);
    assert(await fileButton('Move up jan.csv').evaluate((button) => button === document.activeElement));
    assert.deepStrictEqual([await fileButton('Move up feb.csv').isDisabled(), await fileButton('Move down jan.csv').isDisabled()], [true, true]);
    assert.deepStrictEqual([await resultNames(), (await run()).tables.map((table) => table.name)], [['Name', 'Price', 'Note'], ['feb.csv', 'mar.csv', 'jan.csv']]);
    assert.deepStrictEqual((await tableRows()).map((row) => row[1]), ['Bob', 'Eve', 'Zoe', 'Ann', '007']);

    // Without the wrong first file, whose columns no other file had, the next one gives the columns.
    await choose([csvFile('wrong.csv', ['X,Y', '1,2']), csvFile('b.csv', ['Name,Price', 'Bob,2']), csvFile('b.csv', ['price,name', '3,Eve'])]);
    await fileButton('Remove wrong.csv').click();
    assert.deepStrictEqual([await reason(), await resultNames()], ['', ['Name', 'Price']]);
    // Files with one name keep their names when they move.
    await fileButton('Move up b.csv (2)').click();
    await run();
    assert.deepStrictEqual(await tableRows(), [['b.csv (2)', 'Eve', '3'], ['b.csv', 'Bob', '2']]);

    // Columns that differ: nothing is lost without an answer; one answer counts for every file with that name.
    await choose([csvFile('a.csv', ['Name,Price', 'Ann,1']), csvFile('b.csv', ['Name,Cost,Extra,City', 'Bob,2,x,Rome']), csvFile('c.csv', ['name,price,extra,Memo', 'Zoe,3,y,z'])]);
    assert(await el('grid').isVisible());
    assert.strictEqual(await shownText('match-text'), '"Price" is missing in b.csv.');
    assert.strictEqual(await reason(), 'Choose what to do with "Cost" of b.csv.');
    assert.deepStrictEqual(await el('unused').locator('[data-field="name"]').allTextContents(),
      ['"Cost" of b.csv', '"Extra" of b.csv, c.csv', '"City" of b.csv', '"Memo" of c.csv']);
    if (process.argv[3]) {
      await page.screenshot({ path: path.join(process.argv[3], 'differences.png'), fullPage: true });
    }
    await pick('Price', 'b.csv').focus();
    await pick('Price', 'b.csv').selectOption({ label: 'Cost' });
    assert(await pick('Price', 'b.csv').evaluate((select) => select === document.activeElement));
    await el('unused').getByRole('button', { name: 'Add as new column: Extra' }).click();
    assert(await el('grid-rows').locator('input').last().evaluate((input) => input === document.activeElement && input.value === 'Extra'));
    assert.deepStrictEqual([await chosenIn('Extra', 'a.csv'), await chosenIn('Extra', 'b.csv'), await chosenIn('Extra', 'c.csv')], ['(missing)', 'Extra', 'extra']);
    await el('leave-all').click();
    assert.deepStrictEqual([await reason(), await el('unused').locator('[data-field="examples"]').allTextContents()], ['', ['Left out', 'Left out']]);
    // The answers stay when a file is added, for its columns too.
    await choose([csvFile('d.csv', ['Memo,Price,Name', 'q,4,Dan'])], true);
    assert.deepStrictEqual([await reason(), await chosenIn('Price', 'b.csv'), await chosenIn('Price', 'd.csv')], ['', 'Cost', 'Price']);
    // Names: another one, a taken one, none. The File column keeps out of the way.
    const names = el('grid-rows').locator('input');
    await names.nth(1).fill('file');
    await names.nth(1).press('Tab');
    assert.strictEqual(await el('file-column-name').inputValue(), 'File (2)');
    await names.nth(1).fill(' NAME ');
    await names.nth(1).press('Tab');
    assert.strictEqual(await reason(), 'Two columns of the result have the name "NAME". Give one of them another name.');
    await names.nth(1).fill('');
    await names.nth(1).press('Tab');
    assert.strictEqual(await reason(), 'A column of the result has no name. Give it one.');
    await names.nth(1).fill('Amount');
    await names.nth(1).press('Tab');
    await el('file-column-name').fill('amount');
    await el('file-column-name').press('Tab');
    assert.strictEqual(await reason(), 'Two columns of the result have the name "amount". Give one of them another name.');
    await el('file-column').uncheck();
    const different = await run();
    assert.deepStrictEqual([different.columns, different.file_column], [['Name', 'Amount', 'Extra'], null]);
    assert.deepStrictEqual(different.tables[1], { name: 'b.csv', decimal: '.', columns: [{ from: 0, numbers: false }, { from: 1, numbers: false },
      { from: 2, numbers: false }], rows: [['Bob', '2', 'x']] });
    assert.deepStrictEqual(await tableRows(), [['Ann', '1', ''], ['Bob', '2', 'x'], ['Zoe', '3', 'y'], ['Dan', '4', '']]);
    assert.deepStrictEqual(await el('tables').locator('li').allTextContents(), ['a.csv: 1 row. No "Extra".', 'b.csv: 1 row.', 'c.csv: 1 row.', 'd.csv: 1 row. No "Extra".']);
    // A column of a file goes to one place only, and one that every file misses stops the button.
    await pick('Amount', 'b.csv').selectOption({ label: 'Extra' });
    assert.strictEqual(await chosenIn('Extra', 'b.csv'), '(missing)');
    await pick('Extra', 'c.csv').selectOption({ label: '(missing)' });
    await el('leave-all').click();
    assert.strictEqual(await reason(), 'No file has a column for "Extra". Choose one, or leave it out.');
    await el('grid').getByRole('button', { name: 'Leave out Extra' }).click();
    assert.deepStrictEqual([await reason(), await resultNames()], ['', ['Name', 'Amount']]);
    // Another reading of a file takes its choices back, not those of the others.
    await fileRow('b.csv').locator('summary').click();
    await fileRow('b.csv').getByLabel('The first line has the column names').uncheck();
    assert.deepStrictEqual([await chosenIn('Name', 'b.csv'), await chosenIn('Name', 'c.csv')], ['(missing)', 'name']);
    assert(await fileRow('b.csv').getByLabel('The first line has the column names').evaluate((box) => box === document.activeElement));
    await fileRow('b.csv').getByLabel('The first line has the column names').check();
    assert.strictEqual(await chosenIn('Name', 'b.csv'), 'Name');
    await el('file-column').check();
    await el('file-column-name').fill('');
    await el('file-column-name').press('Tab');
    assert.strictEqual(await el('file-column-name').inputValue(), 'File');
    console.log('columns: ok');

    // Decimal marks: a column with 80% numbers and a decimal mark changes; codes and dates do not; cells that stay are counted.
    const point = csvFile('point.csv', ['Id;Price;Code;Date;Weight', '1;1.50;12;31.01.2025;1']);
    const comma = csvFile('comma.csv', ['Id;Price;Code;Date;Weight', '1;1.234,50;12.345.678;01.02.2025;2,5', '2;3,5;12.345.679;02.02.2025;abc', '3;"1,5 €";12.345.680;03.02.2025;x',
      '4;n/a;12.345.681;04.02.2025;3', '5;7;12.345.682;05.02.2025;4', '6;8,25;12.345.683;06.02.2025;5', '7;9;12.345.684;07.02.2025;6', '8;-1,5;12.345.685;08.02.2025;7',
      '9;12;12.345.686;09.02.2025;q', '10;13;12.345.687;10.02.2025;8']);
    await choose([point, comma]);
    assert.strictEqual(await shownText('match-text'), 'All 5 columns match.');
    const changeText = 'The decimal comma becomes a point in "Price". 1 cell of "Price" with a comma stays as it is: "1,5 €".';
    assert.deepStrictEqual(await marks(), ['comma.csv: ' + changeText]);
    const markBoxes = () => el('marks').locator('.form-check').evaluateAll((choices) => choices.map((choice) => [choice.querySelector('input').checked, choice.textContent]));
    assert.deepStrictEqual(await markBoxes(), [[true, 'Change "Price", for example 1.234,50 to 1234.50'], [false, 'Change "Code", for example 12.345.678 to 12345678'],
      [false, 'Change "Weight", for example 2,5 to 2.5']]);
    if (process.argv[3]) {
      await page.screenshot({ path: path.join(process.argv[3], 'marks.png'), fullPage: true });
    }
    const marked = await run();
    assert.deepStrictEqual([marked.decimal, marked.tables[1].decimal, marked.tables[1].columns.map((column) => column.numbers)], ['.', ',', [false, true, false, false, false]]);
    assert.deepStrictEqual((await tableRows()).slice(1, 4).map((row) => row.slice(2)), [['1234.50', '12.345.678', '01.02.2025', '2,5'], ['3.5', '12.345.679', '02.02.2025', 'abc'],
      ['1,5 €', '12.345.680', '03.02.2025', 'x']]);
    assert.deepStrictEqual(await el('tables').locator('li').allTextContents(), ['point.csv: 1 row.', 'comma.csv: 10 rows. 4 numbers got the decimal mark of the result. ' + changeText]);
    // Off per column, on for another one, and off by the mark of the file.
    await el('marks').getByLabel('Change "Price"').uncheck();
    assert.deepStrictEqual(await marks(), ['comma.csv: No decimal mark is changed.']);
    assert(await el('marks').getByLabel('Change "Price"').evaluate((box) => box === document.activeElement));
    await el('marks').getByLabel('Change "Weight"').check();
    assert.deepStrictEqual((await run()).tables[1].columns.map((column) => Boolean(column.numbers)), [false, false, false, false, true]);
    await fileRow('comma.csv').locator('summary').click();
    await fileRow('comma.csv').getByLabel('Decimal mark of this file').selectOption('.');
    assert.deepStrictEqual([await marks(), (await el('mixed').locator('p').allTextContents()).map((note) => note.split(':')[0])], [[], ['"Price" gets both decimal marks']]);
    assert.deepStrictEqual((await run()).tables[1].columns.map((column) => Boolean(column.numbers)), [false, false, false, false, false]);
    // What the page says stays or changes is what the server does.
    const cells = ['1,5', '1.234,5', '-1.234.567,25', '1 234,5', ' 7,5 ', '12', '555 123', '1.234', '1,5 €', '12,5 %', '(1,5)', '1,5-', '\u22121,5', '\u00a01,5', '1.234,5e3', '1,5e3',
      '192.168.100.200', '2,0', '0,000', '+3,25'];
    await choose([csvFile('p.csv', ['A', '1.5']), csvFile('q.csv', ['A'].concat(cells.map((cell) => '"' + cell + '"')))]);
    await el('marks').locator('input').check();
    assert.deepStrictEqual(await marks(), ['q.csv: The decimal comma becomes a point in "A". 7 cells of "A" with a comma stay as they are, for example "1,5 €".']);
    await run();
    const changed = await page.evaluate(() => fetch('/api/outputs/stack_tables').then((reply) => reply.json()).then((list) => fetch(list.outputs[0].url)).then((reply) => reply.json()));
    assert.deepStrictEqual(changed.rows.slice(1).map((row) => row[1]), ['1.5', '1234.5', '-1234567.25', '1234.5', ' 7.5 ', '12', '555 123', '1234', '1,5 €', '12,5 %', '(1,5)', '1,5-',
      '\u22121,5', '\u00a01,5', '1.234,5e3', '1.5e3', '192.168.100.200', '2.0', '0.000', '+3.25']);
    // 1.234 is 1234 in a file with commas, and must not become 1.234 in a table with points.
    await choose([csvFile('us.csv', ['Shop;Sales', 'West;1.50']), csvFile('eu.csv', ['Shop;Sales', 'Nord;1.234', 'Ost;950'])]);
    assert.deepStrictEqual(await marks(), ['eu.csv: The thousands separators are taken out of "Sales".']);
    await run();
    assert.deepStrictEqual((await tableRows()).map((row) => row[2]), ['1.50', '1234', '950']);
    // Amounts with a unit are not changed, so two marks in one column are told; the same mark, dates and codes are not.
    const mixed = async (...files) => {
      await choose(files.map((lines, pos) => csvFile('x' + (pos + 1) + '.csv', ['A;B'].concat(lines.map((cell) => cell + ';x')))));
      return el('mixed').locator('p').allTextContents();
    };
    assert.deepStrictEqual(await mixed(['1,5 €', '1.234,50 €', '3 €'], ['1.50']),
      ['"A" gets both decimal marks: a comma from x1.csv, for example "1,5 €", and a point from x2.csv, for example "1.50". To have one mark, correct the files or the mark in their options.']);
    assert(await el('marks-box').isVisible());
    for (const files of [[['1,5 €'], ['2,5']], [['1,5 €'], ['3 €', '1.234 €']], [['31.01.2025'], ['1,5']], [['192.168.1.20'], ['1,5']], [['see 1,5', 'a', 'b'], ['1.5']]]) {
      assert.deepStrictEqual(await mixed(...files), [], JSON.stringify(files));
    }

    // Names without numbers in front do not decide about the mark; an unclear one is told.
    await choose([csvFile('names.csv', ['Name,Price', 'Ann,']), csvFile('eu.csv', ['Name;Price', 'Bob;1,5']), csvFile('unclear.csv', ['Name;Price', 'Zoe;1,234'])]);
    assert.deepStrictEqual([await el('marks-box').isHidden(), await fileRow('unclear.csv').getByText('Numbers such as 1,234 are read as 1.234, not as 1234.').isVisible()], [true, true]);
    assert.strictEqual((await run()).decimal, ',');
    console.log('decimal marks: ok');

    // Dates.
    const dates = async (...files) => {
      await choose(files.map((lines, pos) => csvFile('f' + (pos + 1) + '.csv', ['Date,Name'].concat(lines.map((date) => date + ',x')))));
      return el('dates').locator('p').allTextContents();
    };
    assert.deepStrictEqual(await dates(['31/01/2025'], ['01/31/2025'], ['30/01/2025']),
      ['"Date": day/month/year in f1.csv, f3.csv, month/day/year in f2.csv. The dates are not changed.']);
    assert.deepStrictEqual(await dates(['31/01/2025'], ['05/05/2025', '03/04/2025']),
      ['"Date": day/month/year in f1.csv. The page cannot tell whether f2.csv has the same order, for example 03/04/2025. The dates are not changed.']);
    assert.deepStrictEqual(await dates(['2025-01-31'], ['31.01.2025']), ['"Date": year/month/day in f1.csv, day/month/year in f2.csv. The dates are not changed.']);
    assert.deepStrictEqual(await dates(['31/01/2025', 'open'], ['01/31/2025']), ['"Date": day/month/year in f1.csv, month/day/year in f2.csv. The dates are not changed.']);
    for (const files of [[['31/01/2025'], ['30.01.2025']], [['31/01/2025'], ['05/05/2025']], [['31/01/2025'], ['']], [['31/01/2025'], ['later']], [['2025'], ['20250131']], [['03/04/2025'], ['04/05/2025']]]) {
      assert.deepStrictEqual(await dates(...files), [], JSON.stringify(files));
    }
    console.log('dates: ok');

    // An Excel file with a CSV file, equal names, a month without rows, and files that cannot be read.
    const book = { name: 'book.xlsx', mimeType: '', buffer: oneSheet(rowsXml([['Shop', 'Amount'], ['Nord', 1.5], ['Süd', 1234.5]])) };
    await choose([csvFile('shops.csv', ['Shop;Amount', 'West;2,5']), book, csvFile('shops.csv', ['Shop;Amount'])]);
    assert.deepStrictEqual([await fileNames(), await fileRow('shops.csv (2)').locator('[data-field="size"]').textContent()], [['shops.csv', 'book.xlsx', 'shops.csv (2)'], '0 rows, 2 columns']);
    assert.deepStrictEqual(await marks(), ['book.xlsx: The decimal point becomes a comma in "Amount".']);
    assert(await fileRow('book.xlsx').getByLabel('Decimal mark of this file').isHidden());
    await run();
    assert.deepStrictEqual(await tableRows(), [['shops.csv', 'West', '2,5'], ['book.xlsx', 'Nord', '1,5'], ['book.xlsx', 'Süd', '1234,5']]);
    await choose([csvFile('good.csv', ['A', '1']), { name: 'x.pdf', mimeType: '', buffer: Buffer.from('x') }, csvFile('wide.csv', [range(60).join(','), range(60).join(',')])], true);
    await waitText('file-error', 'x.pdf: This is not a CSV or Excel file.');
    assert((await shownText('file-error')).includes('wide.csv: A table can have up to 50 columns. This file has 60.'));
    assert.deepStrictEqual((await fileNames()).slice(3), ['good.csv']);
    await choose(range(21).map((pos) => csvFile('n' + pos + '.csv', ['A', String(pos)])));
    await waitText('file-error', 'Up to 20 files can be put together. Not added: n20.csv.');
    assert.strictEqual((await run()).tables.length, 20);
    assert.deepStrictEqual((await tableRows()).map((row) => row[1]), range(20).map(String));

    // The limits.
    await choose([csvFile('empty1.csv', ['A,B']), csvFile('empty2.csv', ['A,B'])]);
    for (const name of ['empty1.csv', 'empty2.csv']) {
      if (!await fileRow(name).getByLabel('The first line').isChecked()) {
        await fileRow(name).locator('summary').click();
        await fileRow(name).getByLabel('The first line').check();
      }
    }
    assert.strictEqual(await reason(), 'The files have no rows below the column names. Choose other files.');
    await choose([csvFile('long.csv', ['A,B', '1,' + 'x'.repeat(1001)]), csvFile('short.csv', ['A,B', '1,2'])]);
    assert.strictEqual(await reason(), 'long.csv: the cell of "B" in row 1 is longer than 1,000 characters. Shorten it, or leave out the column.');
    await choose(['r1.csv', 'r2.csv'].map((name) => csvFile(name, ['A'].concat(range(10001)))));
    assert.strictEqual(await reason(), 'The files have 20,002 rows together; up to 20,000 can be put together. Remove a file.');
    const fifty = range(50).map((pos) => 'C' + pos).join(',');
    await choose(['w1.csv', 'w2.csv'].map((name) => csvFile(name, [fifty, range(50).join(',')])));
    assert.strictEqual(await reason(), 'The result has 51 columns with the file names; up to 50 are possible. Leave some out.');
    await el('file-column').uncheck();
    await run();
    await el('file-column').check();
    console.log('files and limits: ok');

    // A second sheet, and one that arrives after its file was removed.
    await choose([book, csvFile('one.csv', ['Shop,Amount', 'West,2'])]);
    await page.evaluate(() => {
      const read = window.webui.textList.readFile;
      window.webui.textList.readFile = async (...args) => {
        const file = await read(...args);
        const other = Object.assign({}, file, { rows: [['Shop', 'Total'], ['Ost', '9']], sheetPos: 1, sheets: ['Jan', 'Feb'] });
        file.sheets = other.sheets;
        file.readSheet = other.readSheet = () => new Promise((resolve) => { window.giveSheet = () => resolve(other); });
        return file;
      };
    });
    await choose([Object.assign({}, book, { name: 'two.xlsx' })], true);
    assert((await fileRow('two.xlsx').locator('[data-field="size"]').textContent()).endsWith('sheet "Jan" of 2'));
    await fileRow('two.xlsx').locator('summary').click();
    await fileRow('two.xlsx').getByLabel('Sheet', { exact: true }).selectOption('1');
    assert.strictEqual(await reason(), 'Reading the file…');
    await page.evaluate(() => window.giveSheet());
    await waitText('submit-reason', 'Choose what to do with "Total" of two.xlsx.');
    await fileRow('two.xlsx').getByLabel('Sheet', { exact: true }).selectOption('0');
    await fileRow('two.xlsx').locator('[data-field="remove"]').click();
    await page.evaluate(() => window.giveSheet());
    assert.deepStrictEqual([await reason(), await fileNames(), await resultNames()], ['', ['book.xlsx', 'one.csv'], ['Shop', 'Amount']]);

    // "Use in…" Totals; after a reload the newest table shows, and Results opens an older one.
    await run();
    await el('use-in').click();
    await page.locator('#screen-stack-tables .dropdown-menu.show [data-use-in="table-totals"]').click();
    await page.waitForFunction(() => document.getElementById('table-totals-file-size').textContent === '3 rows, 3 columns');
    await page.goto(new URL('#stack-tables', process.argv[2]).href);
    await page.reload();
    await waitText('result-detail', 'book.xlsx and one.csv');
    await page.goto(new URL('#results/stack_tables', process.argv[2]).href);
    const link = page.locator('#results-days a[href="#stack-tables/' + firstOutput + '"]').first();
    await link.click();
    await waitText('result-detail', 'jan.csv');
    assert.deepStrictEqual(await tableRows(), threeFiles);

    // Every width and theme; no sideways scroll of the page.
    await choose([point, comma, csvFile('march-with-a-long-name-2025.csv', ['Id,Price,Discount,Date', '1,2.50,3,01/31/2025'])]);
    for (const scheme of ['light', 'dark']) {
      if (await page.locator('html').getAttribute('data-bs-theme') !== scheme) {
        await page.locator('#theme-toggle').click();
      }
      for (const width of [1280, 400]) {
        await page.setViewportSize({ width: width, height: 1000 });
        assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits ' + width + ' px');
        for (const id of process.argv[3] ? ['heading', 'together', 'marks-box', 'result-heading'] : []) {
          await el(id).evaluate((element) => element.scrollIntoView());
          await page.screenshot({ path: path.join(process.argv[3], [scheme, width, id].join('-') + '.png') });
        }
      }
    }
    await page.setViewportSize({ width: 1280, height: 1000 });

    // Many rows, and a large grid; the longest block of the page counts.
    await page.evaluate(() => {
      let last = performance.now();
      window.longestMs = 0;
      setInterval(() => {
        window.longestMs = Math.max(window.longestMs, performance.now() - last);
        last = performance.now();
      }, 5);
    });
    const measure = async (title, work) => {
      await page.evaluate(() => { window.longestMs = 0; });
      await work();
      const longestMs = await page.evaluate(() => window.longestMs);
      console.log(title + ': longest block ' + Math.round(longestMs) + ' ms');
      assert(longestMs < MAX_BLOCK_MS, title);
    };
    const many = (name, mark) => csvFile(name, ['Id;Date;Amount;Text;Weight'].concat(range(10000).map((pos) =>
      [pos, (1 + pos % 28) + '/' + (1 + pos % 12) + '/2025', (pos / 4).toFixed(2).replace('.', mark), 'words ' + pos, (pos / 8).toFixed(3).replace('.', mark)].join(';'))));
    await choose([]);
    await measure('20,000 rows', async () => {
      await choose([many('m1.csv', '.'), many('m2.csv', ',')], true);
      await run();
    });
    assert.strictEqual(await shownText('more-note'), '50 of 20,000 rows are shown.');
    await el('more').click();
    assert(await el('rows').locator('tr').nth(50).evaluate((row) => row === document.activeElement));
    await choose([]);
    await measure('20 files of 49 columns', () => choose(range(20).map((file) => csvFile('g' + file + '.csv', [range(49).map((pos) => 'C' + (pos + (file === 19 ? 1 : 0))).join(','),
      range(49).join(',')])), true));

    // Stop keeps nothing. The job is over before a click, so another one stands in for it.
    let isStopped = false;
    await page.route('**/api/jobs', async (route) => {
      const response = await route.fetch();
      const reply = await response.json();
      reply.jobs.filter((job) => job.kind === 'stack_tables').slice(0, 1).forEach((job) => {
        Object.assign(job, { state: isStopped ? 'cancelled' : 'running', detail: 'Row 2,000 of 20,000', step: 2000, step_count: 20000, result: {} });
      });
      await route.fulfill({ response: response, json: reply });
    });
    await page.route('**/api/jobs/*/cancel', async (route) => {
      isStopped = true;
      await route.fulfill({ json: {} });
    });
    await page.evaluate(() => window.webui.jobs.refresh());
    await waitText('progress-text', 'Row 2,000 of 20,000');
    await el('stop').click();
    await waitText('stopped', 'Stopped. Nothing was kept.');

    assert.deepStrictEqual(pageErrors, []);
    console.log('stack-tables: ok');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
