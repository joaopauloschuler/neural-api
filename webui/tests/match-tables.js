/*
 * match-tables.js -- checks the Match Two Tables screen in a browser: a CSV file with an Excel file of two sheets, the key
 * columns, the four kinds of rows, Reject, the two saved CSV files, repeated keys and names, codes, limits, Stop, reload,
 * Results, 400 px and 20,000 rows. Run: node webui/tests/match-tables.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its
 * own with a throwaway --data-dir; FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { book, rowsXml } = require('./xlsx-maker.js');

const MAX_BLOCK_MS = 700;
const MANY_ROWS = 20000;
const PREFIX = '#match-tables-';

const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });
const csvText = (lines) => '\uFEFF' + lines.join('\r\n') + '\r\n';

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
    const keyOf = (side) => el(side + '-column').evaluate((select) => select.selectedOptions[0].textContent);
    const rowTexts = () => el('rows').locator('li').evaluateAll((items) => items.map((item) =>
      Array.from(item.querySelectorAll('p')).map((line) => line.textContent)));

    async function choose(side, file) {
      await page.setInputFiles(PREFIX + side + '-file', file);
      await waitText(side + '-file-name', file.name);
      await page.waitForFunction(() => !document.getElementById('match-tables-submit-reason').textContent.includes('Reading'));
    }

    async function start() {
      const before = await el('saved').inputValue();
      await el('submit').click();
      // The new table is chosen and drawn: its buttons work.
      await page.waitForFunction((value) => document.getElementById('screen-match-tables').dataset.screenState === 'ready' &&
        document.getElementById('match-tables-saved').value !== value && !document.getElementById('match-tables-save').disabled,
      before, { timeout: 60000 });
      assert.strictEqual(await textOf('error-text'), '');
    }

    async function savedCsv(click = () => el('save').click()) {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      return { name: download.suggestedFilename(), text: fs.readFileSync(await download.path(), 'utf8') };
    }

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-match-tables').click();
    // The bar has no room for a link to it; "All screens" lists every screen that no other screen opens.
    assert.strictEqual(await page.locator('#screen-nav a', { hasText: 'Match' }).isVisible(), false);
    assert.strictEqual(await page.locator('#screens-list a[aria-current="page"]').textContent(), 'Match Two Tables');
    assert.deepStrictEqual(await page.locator('#screens-list a').evaluateAll((links) => links.map((link) => link.hash.slice(1)).sort()),
      await page.locator('[data-screen]:not([data-parent-screen])').evaluateAll((screens) => screens.map((screen) => screen.dataset.screen).sort()));
    assert.strictEqual(await page.locator('#screen-nav a:visible').evaluateAll((links) =>
      new Set(links.map((link) => link.offsetTop)).size), 2);
    await waitText('submit-reason', 'First table: Choose a CSV or Excel file.');

    // A CSV file with ";", names that are empty or there twice, spaces, quotes, line breaks and an empty row; the key column is
    // the name that both tables have.
    const orders = csvFile('orders.csv', ['Order;Customer;Amount;;Order', '1;Jon Smithson;1,5; a ;x', '2;Mary Evans;-4;"b;c";=1+1',
      ';;;;', '3;;007;;', '4;Zoe Quill;"say ""hi""";"two', 'lines";+49 30', '5;MARY  EVANS.;6;;', '6;<b>Jane</b> Peterson;7;;']);
    await choose('first', orders);
    assert.strictEqual(await textOf('first-file-size'), '6 rows, 5 columns');
    assert.match(await textOf('first-file-note'), /^1 empty row is left out\. 2 columns have a changed name/);
    await waitText('submit-reason', 'Second table: Choose a CSV or Excel file.');
    const customers = { name: 'customers.xlsx', mimeType: '', buffer: book([
      { name: 'Notes', xml: rowsXml([['Note'], ['Nothing here']]) },
      { name: 'People', xml: rowsXml([['City', 'customer', 'Order', 'Order (2)', 'Zip'], ['Rome', 'John Smithson', 11, 'p', '00184'],
        ['Oslo', 'Mary Evans', 12, 'q', '0150'], ['Bonn', 'mary evans', 13, 'r', '53111'], ['Kiel', '', 14, 's', '24103'],
        ['Graz', '&lt;b&gt;Jane&lt;/b&gt; Petersen', 15, '', '8010']]) }]) };
    await choose('second', customers);
    assert.strictEqual(await textOf('second-file-size'), '1 row, 1 column');
    await el('second-sheet').selectOption({ label: 'People' });
    await waitText('second-file-size', '5 rows, 5 columns');
    assert.deepStrictEqual([await keyOf('first'), await keyOf('second')], ['Order', 'Order']);
    // A key chosen in one table is chosen in the other one too, when it has it.
    await el('first-column').selectOption({ label: 'Customer' });
    assert.deepStrictEqual([await keyOf('first'), await keyOf('second')], ['Customer', 'customer']);
    assert.strictEqual(await textOf('second-column-note'), 'For example: John Smithson · Mary Evans · mary evans');
    await page.getByRole('radio', { name: 'Also names with a typing error' }).check();
    await start();
    assert.strictEqual(await textOf('found'), 'Of 6 rows, 2 match exactly, 2 are similar, 1 was not found, 1 has no key.');
    assert.strictEqual(await textOf('repeats'), '1 row of customers.xlsx has a key that is there already. The first one is used.');
    assert(await el('kind-near').isChecked());
    const similar = await rowTexts();
    assert.deepStrictEqual(similar.map((texts) => [texts[0], texts[2]]), [['Jon Smithson', 'John Smithson'], ['<b>Jane</b> Peterson', '<b>Jane</b> Petersen']]);
    assert.strictEqual(similar[0][1], 'Row 1 · Order: 1 · Amount: 1,5 · Column 4: a · Order (2): x');
    assert.match(similar[0][3], /^Row 1 of customers\.xlsx · \d\d% alike · City: Rome · Order: 11 · Order \(2\): p · Zip: 00184$/);
    const head = '"Order","Customer","Amount","Column 4","Order (2)","City","customer","Order (3)","Order (2) (2)","Zip","Match","Similarity (%)"';
    const percents = similar.map((texts) => texts[3].match(/(\d\d)% alike/)[1]);
    const janeRow = '6,"<b>Jane</b> Peterson",7,"","",';
    const lines = [head, '1,"Jon Smithson","1,5"," a ","x","Rome","John Smithson",11,"p",00184,"Similar",' + percents[0],
      '2,"Mary Evans",-4,"b;c","\'=1+1","Oslo","Mary Evans",12,"q",0150,"Exact",100', '3,"",007,"","","","","","","","No key",""',
      '4,"Zoe Quill","say ""hi""","two\r\nlines","\'+49 30","","","","","","Not found",""', '5,"MARY  EVANS.",6,"","","Oslo","Mary Evans",12,"q",0150,"Exact",100',
      janeRow + '"Graz","<b>Jane</b> Petersen",15,"",8010,"Similar",' + percents[1]];
    assert.deepStrictEqual(await savedCsv(), { name: 'orders-matched.csv', text: csvText(lines) });

    // The rows of the second table that no match uses, and why when it is their key.
    const secondHead = '"City","customer","Order","Order (2)","Zip"';
    const unusedLines = [secondHead, '"Bonn","mary evans",13,"r",53111', '"Kiel","",14,"s",24103'];
    const saveUnused = () => savedCsv(() => el('save-unused').click());
    assert.strictEqual(await textOf('count-unused'), '2');
    await page.locator('label', { hasText: 'Not used' }).click();
    assert.deepStrictEqual(await rowTexts(), [['mary evans', 'Row 3 of customers.xlsx · Same key as row 2 · City: Bonn · Order: 13 · Order (2): r · Zip: 53111'],
      ['', 'Row 4 of customers.xlsx · No key · City: Kiel · Order: 14 · Order (2): s · Zip: 24103']]);
    assert.strictEqual(await el('rows').locator('input').count(), 0);
    assert.deepStrictEqual(await saveUnused(), { name: 'customers-not-used.csv', text: csvText(unusedLines) });
    await page.locator('label', { hasText: 'Similar' }).click();

    // A rejected match leaves the cells of the second table empty and frees its row; an exact one cannot be rejected.
    await page.getByRole('checkbox', { name: 'Reject row 6', exact: true }).focus();
    await page.keyboard.press('Space');
    assert.strictEqual(await textOf('rejected'), '1 of 2 similar rows is rejected.');
    assert.strictEqual(await textOf('count-unused'), '3');
    assert.deepStrictEqual(await saveUnused(), { name: 'customers-not-used.csv',
      text: csvText(unusedLines.concat('"Graz","<b>Jane</b> Petersen",15,"",8010')) });
    const rejectedLines = lines.slice(0, 6).concat(janeRow + '"","","","","","Rejected",' + percents[1]);
    assert.deepStrictEqual(await savedCsv(), { name: 'orders-matched.csv', text: csvText(rejectedLines) });
    if (process.argv[3]) {
      for (const scheme of ['light', 'dark']) {
        if (await page.locator('html').getAttribute('data-bs-theme') !== scheme) {
          await page.locator('#theme-toggle').click();
        }
        for (const width of [1280, 400]) {
          await page.setViewportSize({ width: width, height: 1000 });
          await page.locator('#match-tables-heading').evaluate((heading) => heading.scrollIntoView());
          await page.screenshot({ path: path.join(process.argv[3], scheme + '-' + width + '-form.png') });
          await el('saved-box').evaluate((box) => box.scrollIntoView());
          await page.screenshot({ path: path.join(process.argv[3], scheme + '-' + width + '-result.png') });
        }
      }
    }
    await page.setViewportSize({ width: 400, height: 900 });
    assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits 400 px');
    await page.setViewportSize({ width: 1280, height: 1000 });
    await page.locator('label', { hasText: 'Exact' }).click();
    assert.deepStrictEqual((await rowTexts()).map((texts) => [texts[0], texts[2]]), [['Mary Evans', 'Mary Evans'], ['MARY  EVANS.', 'Mary Evans']]);
    assert.strictEqual(await el('rows').locator('input').count(), 0);
    await page.locator('label', { hasText: 'Not found' }).click();
    assert.deepStrictEqual((await rowTexts()).map((texts) => texts.length), [2]);
    await page.locator('label', { hasText: 'Not used' }).click();
    assert.deepStrictEqual((await rowTexts()).map((texts) => texts[0]), ['mary evans', '', '<b>Jane</b> Petersen']);

    // Codes keep their zeros, and "7" is not "007"; a table without a key and a file that cannot be read are refused.
    await choose('first', csvFile('codes.csv', ['Code', '007', '7', '', '008']));
    assert.deepStrictEqual([await keyOf('first'), await keyOf('second')], ['Code', 'City']);
    const styles = '<numFmts><numFmt numFmtId="170" formatCode="000"/></numFmts><cellXfs><xf numFmtId="0"/><xf numFmtId="170"/></cellXfs>';
    await choose('second', { name: 'stock.xlsx', mimeType: '', buffer: book([{ name: 'A', xml: rowsXml([['Code', 'Left']]) +
      '<row><c s="1"><v>7</v></c><c><v>3</v></c></row><row><c s="1"><v>8</v></c><c><v>0.5</v></c></row>' }], { styles: styles }) });
    assert.deepStrictEqual([await keyOf('first'), await keyOf('second')], ['Code', 'Code']);
    await page.getByRole('radio', { name: 'The same text, ignoring capitals and punctuation' }).check();
    await start();
    assert.strictEqual(await textOf('found'), 'Of 4 rows, 2 match exactly, 0 are similar, 1 was not found, 1 has no key.');
    assert(await el('kind-none').isChecked() && await el('kind-near').isDisabled());
    assert.strictEqual(await textOf('repeats') + await textOf('rejected'), '');
    assert.deepStrictEqual(await savedCsv(), { name: 'codes-matched.csv',
      text: csvText(['"Code","Code (2)","Left","Match","Similarity (%)"', '007,007,3,"Exact",100', '7,"","","Not found",""',
        '"","","","No key",""', '008,008,0.5,"Exact",100']) });
    assert(await el('kind-unused').isDisabled() && await el('save-unused').isDisabled());
    assert.strictEqual(await textOf('count-unused'), '0');
    await page.setInputFiles(PREFIX + 'second-file', { name: 'x.pdf', mimeType: '', buffer: Buffer.from('x') });
    await waitText('second-file-error', 'This is not a CSV or Excel file.');
    assert.strictEqual(await textOf('second-file-name'), 'stock.xlsx');
    await page.setInputFiles(PREFIX + 'second-file', csvFile('wide.csv', [Array.from({ length: 51 }, (unused, pos) => 'c' + pos).join(',')]));
    await waitText('second-file-error', 'A table can have up to 50 columns. This file has 51.');
    await choose('second', csvFile('empty.csv', ['Code,Left', ',1']));
    await waitText('submit-reason', 'Second table: The key column is empty. Choose another one.');
    await choose('second', csvFile('long.csv', ['Code,Left', 'x'.repeat(2001) + ',1']));
    await waitText('submit-reason', 'Second table: The key of row 1 is longer than 2,000 characters.');
    // Without column names the first line is a row.
    await choose('second', csvFile('plain.csv', ['007,a', '9,b']));
    await el('second-header').uncheck();
    await waitText('second-file-size', '2 rows, 2 columns');
    assert.strictEqual(await keyOf('second'), 'Column 1');
    await start();
    assert.deepStrictEqual((await savedCsv()).text, csvText(['"Code","Column 1","Column 2","Match","Similarity (%)"', '007,007,"a","Exact",100',
      '7,"","","Not found",""', '"","","","No key",""', '008,"","","Not found",""']));

    // Invoice numbers are never nearly the same, only alike with a typing error; columns that are called as the added ones.
    await choose('first', csvFile('invoices.csv', ['Number,Match', 'INV-2024-00123,a']));
    await choose('second', csvFile('paid.csv', ['Number,Similarity (%)', 'INV-2024-00124,b']));
    const invoiceHead = '"Number","Match","Number (2)","Similarity (%)","Match (2)","Similarity (%) (2)"';
    await page.getByRole('radio', { name: 'Nearly the same text' }).check();
    await start();
    assert.deepStrictEqual((await savedCsv()).text, csvText([invoiceHead, '"INV-2024-00123","a","","","Not found",""']));
    assert.deepStrictEqual(await saveUnused(), { name: 'paid-not-used.csv', text: csvText(['"Number","Similarity (%)"', '"INV-2024-00124","b"']) });
    await page.getByRole('radio', { name: 'Also names with a typing error' }).check();
    await start();
    assert.match((await savedCsv()).text, /"INV-2024-00124","b","Similar",\d\d\r\n$/);
    assert(await el('save-unused').isDisabled());

    // The rejected rows belong to their table. Results saves every match and opens the table; a reload loses the ticks.
    await el('saved').selectOption({ index: 4 });
    await waitText('rejected', '1 of 2 similar rows is rejected.');
    // While another table is on its way, neither file of the one before can be saved.
    let sendTable;
    const isSent = new Promise((resolve) => { sendTable = resolve; });
    const isTable = (url) => url.pathname.startsWith('/files/match_tables/');
    await page.route(isTable, async (route) => { await isSent; await route.continue(); });
    assert(await el('save').isEnabled() && await el('save-unused').isEnabled());
    await el('saved').selectOption({ index: 1 });
    assert(await el('save').isDisabled() && await el('save-unused').isDisabled());
    sendTable();
    await waitText('count-unused', '1');
    assert(await el('save').isEnabled() && await el('save-unused').isEnabled());
    await page.unroute(isTable);
    await el('saved').selectOption({ index: 4 });
    await waitText('rejected', '1 of 2 similar rows is rejected.');
    await page.goto(new URL('#results/match_tables', process.argv[2]).href);
    const everyMatch = await savedCsv(async () => {
      await page.locator('#results-select').click();
      await page.locator('#results-days input[type="checkbox"]').last().check();
      await page.getByRole('button', { name: 'Save', exact: true }).click();
    });
    assert.deepStrictEqual(everyMatch, { name: 'orders-matched.csv', text: csvText(lines) });
    await page.locator('#results-days a[href^="#match-tables/"]').last().click();
    await waitText('result-detail', 'Customer · also names with a typing error · orders.csv · customers.xlsx');
    assert.strictEqual(await el('rows').locator('input:checked').count(), 1);
    await page.reload();
    await waitText('rejected', '0 of 2 similar rows are rejected.');
    assert.deepStrictEqual((await savedCsv()).text, csvText(lines));

    // Many rows; the longest block of the page counts.
    const wordOf = (number) => String(number).padStart(5, '0').split('').map((digit) => 'abcdefghij'[digit].repeat(3)).join('');
    const many = Array.from({ length: MANY_ROWS }, (unused, row) => [row, 'Item ' + wordOf((row * 7919) % MANY_ROWS)]);
    await page.evaluate(() => {
      let last = performance.now();
      window.longestMs = 0;
      setInterval(() => {
        window.longestMs = Math.max(window.longestMs, performance.now() - last);
        last = performance.now();
      }, 5);
    });
    await choose('first', csvFile('many.csv', ['Id,Name,More'].concat(many.map(([row, name]) => row + ',' + name + ',' + 'other text '.repeat(3) + row))));
    await choose('second', csvFile('list.csv', ['Name,Place'].concat(many.map(([row, name]) => name + (row % 4 ? '' : 'q') + ',p' + row).reverse())));
    assert.deepStrictEqual([await keyOf('first'), await keyOf('second')], ['Name', 'Name']);
    await start();
    await waitText('more-note', '100 of 20,000 rows are shown.'.replace('20,000', await textOf('count-near')));
    await el('more').click();
    assert.strictEqual(await el('rows').locator('li').count(), 200);
    assert.strictEqual(await page.evaluate(() => document.activeElement === document.querySelectorAll('#match-tables-rows li')[100]), true);
    const manySaved = (await savedCsv()).text.trimEnd().split('\r\n');
    const longestMs = await page.evaluate(() => window.longestMs);
    console.log('20,000 rows: ' + await textOf('found') + ' Longest block ' + Math.round(longestMs) + ' ms');
    assert.strictEqual(manySaved.length, MANY_ROWS + 1);
    many.filter(([row]) => row % 4).forEach(([row, name]) => assert.strictEqual(manySaved[row + 1],
      row + ',"' + name + '","' + 'other text '.repeat(3) + row + '","' + name + '","p' + row + '","Exact",100'));
    assert(longestMs < MAX_BLOCK_MS);

    // Stop: long keys that look alike keep the server busy.
    const slow = (seed) => csvFile('slow' + seed + '.csv', ['Text'].concat(Array.from({ length: MANY_ROWS }, (unused, row) =>
      Array.from({ length: 10 }, (alsoUnused, pos) => 'word' + (row * (pos + seed) * 7919) % 60).join(' '))));
    await choose('first', slow(3));
    await choose('second', slow(4));
    await page.getByRole('radio', { name: 'Also names with a typing error' }).check();
    await el('submit').click();
    await waitText('progress-text', 'Row ');
    await el('stop').click();
    await waitText('stopped', 'Stopped. Nothing was kept.');
    assert.match(await textOf('result-detail'), /many\.csv · list\.csv$/);

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
