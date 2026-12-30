/*
 * paste-table.js -- checks in a browser that cells copied in a spreadsheet and pasted outside a text box become the table of
 * Predict a Column, Forecast a Column, Group Rows, Find Unusual Rows, Totals of a Table, Label Texts, Match Two Tables, Put Tables Together,
 * Find Duplicates, Sort Texts and Make a Table from Texts, and when a paste is left alone. Run: node webui/tests/paste-table.js http://127.0.0.1:PORT/  (a server of its own
 * with a throwaway --data-dir)
 */
'use strict';

const assert = require('assert');
const { chromium } = require('playwright');

const SCREENS = {
  'predict-column': 'predict-column', forecast: 'forecast', 'group-rows': 'group-rows', 'unusual-rows': 'unusual-rows', 'table-totals': 'table-totals', 'label-texts': 'label-texts',
  'match-tables': 'match-tables-first', 'find-duplicates': 'find-duplicates', 'sort-texts': 'sort-texts', 'text-table': 'text-table'
};
const TEXT_LISTS = ['find-duplicates', 'sort-texts', 'text-table'];
const CELLS = 'Name\tPrice\r\n"two\nlines"\t1,5\r\nMary, Ann\t2,25\r\n';

(async () => {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ permissions: ['clipboard-read', 'clipboard-write'] });
    const page = await context.newPage();
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const textOf = (id) => page.locator('#' + id).textContent();
    const waitText = (id, text) => page.waitForFunction(([elementId, wanted]) =>
      document.getElementById(elementId).textContent.includes(wanted), [id, text], { timeout: 10000 });

    // Pastes on selector, as Excel does with a picture of the cells; whether the page took it. state: of the screen meanwhile.
    const paste = (text, selector = 'body', state = '', html = '<table></table>') => page.evaluate(([pasted, target, screenState, pastedHtml]) => {
      const data = new DataTransfer();
      data.setData('text/plain', pasted);
      data.setData('text/html', pastedHtml);
      data.items.add(new File(['x'], 'image.png', { type: 'image/png' }));
      const screen = document.querySelector('.screen:not([hidden])');
      const stateBefore = screen.dataset.screenState;
      screen.dataset.screenState = screenState || stateBefore;
      const isTaken = !document.querySelector(target).dispatchEvent(
        new ClipboardEvent('paste', { clipboardData: data, bubbles: true, cancelable: true }));
      screen.dataset.screenState = stateBefore;
      return isTaken;
    }, [text, selector, state, html]);

    // A new page, so that no table is left from before.
    async function open(screen) {
      await page.goto('about:blank');
      await page.goto(new URL('#' + screen, process.argv[2]).href);
      await page.locator('#' + screen + '-heading').waitFor();
    }

    for (const [screen, prefix] of Object.entries(SCREENS)) {
      const isTextList = TEXT_LISTS.includes(screen);
      await open(screen);
      const hint = page.locator('#screen-' + screen + ' p:has([data-paste-keys]):visible').first();
      assert.strictEqual(await hint.textContent(), isTextList
        ? 'Or copy cells in your spreadsheet, click outside the text box and press Ctrl+V.'
        : 'Or copy cells in your spreadsheet and press Ctrl+V here.');
      assert(!await paste('one cell\r\n'), 'a single cell');
      assert(!await paste('"one cell\nof two lines"\r\n'), 'a single cell of two lines');
      assert(!await paste('Dear Ann,\nsee you soon.\n', 'body', '', '<p>Dear Ann,</p>'), 'an ordinary text');
      await paste(CELLS, 'body', 'generating');
      await waitText(prefix + '-file-error', 'Wait until the job has ended, then paste the cells again.');
      assert.strictEqual(await textOf(prefix + '-file-name'), '', 'during a job');
      if (isTextList) {
        assert(!await paste(CELLS, '#' + prefix + '-input'), 'in the text box');
      }
      assert(await paste(CELLS), screen);
      await waitText(prefix + '-file-name', 'Pasted table');
      assert.strictEqual(await textOf(prefix + '-file-name'), 'Pasted table');
      assert.strictEqual(await textOf(prefix + '-file-error'), '');
      if (isTextList) {
        assert.strictEqual(await textOf(prefix + '-count'), '2 texts');
        assert.deepStrictEqual(await page.locator('#' + prefix + '-preview li').allTextContents(), ['two\nlines', 'Mary, Ann']);
        assert(await page.locator('#' + prefix + '-paste-hint').isHidden());
      } else {
        assert.strictEqual(await textOf(prefix + '-file-size'), '2 rows, 2 columns');
      }
      if (screen === 'table-totals') {
        // A count of the rows needs no decimal mark.
        await page.locator('#table-totals-measure').selectOption('sum');
      }
      if (await page.locator('#' + prefix + '-decimal').count()) {
        assert.strictEqual(await page.locator('#' + prefix + '-decimal').inputValue(), ',');
      }
      // The commas of one column stay in its texts.
      assert(await paste('Note\nred, green, blue\nblack\n'));
      if (isTextList) {
        await page.waitForFunction((id) => document.querySelector('#' + id + ' li').textContent === 'red, green, blue', prefix + '-preview');
      } else if (screen !== 'match-tables') {
        await waitText(prefix + '-file-size', '2 rows, 1 column');
      }
      console.log(screen + ': ok');
    }

    // A real key press; only the screen that shows takes it.
    await open('group-rows');
    await page.evaluate((text) => navigator.clipboard.writeText(text), CELLS);
    await page.keyboard.press('Control+V');
    await waitText('group-rows-file-name', 'Pasted table');
    assert.strictEqual(await textOf('predict-column-file-name'), '');
    // An empty paste shows the error of an empty file and keeps the table.
    assert(await paste('\t\t\r\n\t\t\r\n'));
    await waitText('group-rows-file-error', 'This file is empty.');
    assert.strictEqual(await textOf('group-rows-file-size'), '2 rows, 2 columns');
    // An open panel keeps the paste away from the screen behind it.
    await page.locator('#screens-open').click();
    await page.locator('#screens-panel.show').waitFor();
    assert(!await paste(CELLS), 'with a panel open');

    // Match Two Tables: the first table, then the second, then the one last filled or clicked.
    await open('match-tables');
    const sizes = async () => [await textOf('match-tables-first-file-size'), await textOf('match-tables-second-file-size')];
    const table = (rowCount) => 'Key\tValue\n' + 'a\tb\n'.repeat(rowCount);
    await paste(table(1));
    await paste(table(2));
    await waitText('match-tables-first-file-size', '1 row,');
    await waitText('match-tables-second-file-size', '2 rows');
    await page.locator('#match-tables-second-heading').click();
    await paste(table(3));
    await waitText('match-tables-second-file-size', '3 rows');
    await page.locator('#match-tables-first-column').focus();
    await paste(table(4), '#match-tables-first-column');
    await waitText('match-tables-first-file-size', '4 rows');
    assert.deepStrictEqual(await sizes(), ['4 rows, 2 columns', '3 rows, 2 columns']);
    await open('match-tables');
    await page.locator('#match-tables-second-heading').click();
    await paste(table(5));
    await waitText('match-tables-second-file-size', '5 rows');
    assert.strictEqual(await textOf('match-tables-first-file-size'), '');

    // Put Tables Together: every paste is one more file, with a name of its own.
    await open('stack-tables');
    await paste(CELLS, 'body', 'generating');
    await waitText('stack-tables-file-error', 'Wait until the job has ended, then paste the cells again.');
    assert.strictEqual(await textOf('stack-tables-files'), '');
    assert(await paste(CELLS));
    await waitText('stack-tables-files', '2 rows, 2 columns');
    assert(await paste('price\tname\n2,5\tEve\n'));
    await waitText('stack-tables-match-text', 'All 2 columns match.');
    assert.deepStrictEqual(await page.locator('#stack-tables-files [data-field="name"]').allTextContents(), ['Pasted table', 'Pasted table (2)']);
    assert.strictEqual(await textOf('stack-tables-file-error'), '');

    // Quotes that a spreadsheet copied as they are, empty rows around the cells, and a long column with empty cells below.
    const tsvOf = (text) => page.evaluate((copied) => window.webui.csvFile.tsvOfCopied(copied), text);
    assert.strictEqual(await tsvOf('"a" b\t"c\n"d\te"f'), '"""a"" b"\t"""c"\n"""d"\t"e""f"');
    assert.strictEqual(await tsvOf('\t\n"say ""hi""\tnow"\t\r\n\t\r\n'), '\n"say ""hi""\tnow"\t""');
    const ms = await page.evaluate(() => {
      const start = performance.now();
      window.webui.csvFile.tsvOfCopied('"x\n'.repeat(200000) + '\n'.repeat(800000));
      return performance.now() - start;
    });
    assert(ms < 1500, 'read in ' + ms + ' ms');

    // The keys on a Mac.
    const macPage = await context.newPage();
    await macPage.addInitScript(() => Object.defineProperty(Navigator.prototype, 'platform', { get: () => 'MacIntel' }));
    await macPage.goto(new URL('#forecast', process.argv[2]).href);
    assert.strictEqual(await macPage.locator('#screen-forecast [data-paste-keys]').textContent(), '⌘V');
    assert.deepStrictEqual(pageErrors, []);
    console.log('paste-table: ok');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
