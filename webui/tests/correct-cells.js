/*
 * correct-cells.js -- checks in a browser how a cell of a saved table of Sort Texts and of Make a Table from Texts is corrected: a
 * correction, "Restore the model's answer", a correction after another page changed the table, and one whose answer was lost.
 * No model is needed: the test writes the tables. Run: node webui/tests/correct-cells.js http://127.0.0.1:PORT/ DATA_DIR
 * (a server of its own with a throwaway --data-dir, that DATA_DIR)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const MODEL = { id: 'm', name: 'Model M' };
const CHANGED = 'This table was changed somewhere else. It was read again; make your correction once more.';
const NOW_MS = Date.now();
// button: the cell that is corrected; answers: what the model gave, then the user's values as the field takes them and as they show.
const KINDS = [
  { kind: 'sort_texts', screen: 'sort-texts', id: '20260102-030405-006', cell: 'tr[data-row="1"] button[data-column="0"]',
    model: 'Complaint', first: 'Praise', second: 'Question', third: 'Praise', isSelect: true,
    settings: { careful: false, categories: [{ name: 'Praise' }, { name: 'Complaint' }, { name: 'Question' }] }, info: { too_long_count: 0 },
    table: { careful: false, categories: ['Praise', 'Complaint', 'Question'], descriptions: ['', '', ''], rows: [
      { text: 'Nice', category: 0, confidence: 0.9, problem: '' }, { text: 'It broke', category: 1, confidence: 0.3, problem: '' }] } },
  { kind: 'text_table', screen: 'text-table', id: '20260102-030405-007', cell: 'tr[data-row="1"] button[data-column="1"]',
    model: '5', first: '7.5', second: '8', third: '9',
    settings: { columns: [{ name: 'Product', type: 'text' }, { name: 'Price', type: 'number' }] }, info: { problem_count: 0 },
    table: { columns: [{ name: 'Product', type: 'text' }, { name: 'Price', type: 'number' }], rows: [
      { text: 'Nice', values: ['Cup', 2], problem: '' }, { text: 'It broke', values: ['Kettle', 5], problem: '' }] } }
];

function writeTable(dataDir, one) {
  const folder = path.join(dataDir, 'outputs', one.kind);
  const file = one.id + '.table.json';
  const text = JSON.stringify(Object.assign({ version: 1, model: MODEL, text_count: 2 }, one.table));
  fs.mkdirSync(folder, { recursive: true });
  fs.writeFileSync(path.join(folder, file), text);
  fs.writeFileSync(path.join(folder, one.id + '.json'), JSON.stringify({ id: one.id, kind: one.kind, file: file, created_ms: NOW_MS,
    bytes: text.length, model: MODEL, settings: one.settings, info: Object.assign({ text_count: 2, row_count: 2, preview: 'Nice' }, one.info) }));
}

(async () => {
  KINDS.forEach((one) => writeTable(process.argv[3], one));
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext();
    const pageErrors = [];
    context.on('page', (opened) => opened.on('pageerror', (error) => pageErrors.push(error.message)));
    for (const one of KINDS) {
      const address = new URL('#' + one.screen + '/' + one.id, process.argv[2]).href;
      const page = await context.newPage();
      const other = await context.newPage();
      const cell = (on = page) => on.locator('#' + one.screen + '-rows ' + one.cell);
      const control = page.locator('.cell-edit').locator('select, input');
      const actionErrorIs = (text) => page.waitForFunction(([selector, wanted]) => {
        const shown = document.querySelector(selector).textContent;
        return wanted ? shown.startsWith(wanted) : !shown;
      }, ['#' + one.screen + '-action-error', text], { timeout: 10000 });
      const shows = (text, on = page) => on.waitForFunction(([selector, wanted]) => {
        const button = document.querySelector(selector);
        return button && !button.hidden && button.textContent === wanted;
      }, ['#' + one.screen + '-rows ' + one.cell, text], { timeout: 10000 });
      const correct = async (value, on = page) => {
        await cell(on).click();
        const field = on.locator('.cell-edit').locator('select, input');
        await (one.isSelect ? field.selectOption({ label: value }) : field.fill(value));
        await field.press('Enter');
      };
      const announced = (text) => page.waitForFunction((wanted) =>
        document.getElementById('job-announcer').textContent.includes(wanted), text, { timeout: 10000 });
      await page.goto(address);
      await shows(one.model);

      await correct(one.first);
      await shows(one.first + ' Corrected');
      await announced('The correction was saved. This table is now marked Keep.');
      assert(await cell().evaluate((button) => button === document.activeElement));
      await actionErrorIs('');
      await cell().click();
      assert((await page.locator('.cell-edit').textContent()).includes("The model's answer: " + one.model));
      await page.getByRole('button', { name: "Restore the model's answer" }).click();
      await shows(one.model);
      await announced("The model's answer is back.");

      // The other page was open before the change, so its correction comes too late.
      await other.goto(address);
      await shows(one.model, other);
      await cell().click();
      await correct(one.second, other);
      await shows(one.second + ' Corrected', other);
      await (one.isSelect ? control.selectOption({ label: one.third }) : control.fill(one.third));
      await control.press('Enter');
      await shows(one.second + ' Corrected');
      await actionErrorIs(CHANGED);
      await correct(one.third);
      await shows(one.third + ' Corrected');
      await actionErrorIs('');
      await other.close();

      // The program took the correction but its answer was lost: the same correction again counts as saved.
      await page.route('**/cell', async (route) => { await route.fetch(); await route.abort(); }, { times: 1 });
      await correct(one.second);
      await page.waitForFunction(() => document.querySelector('.cell-edit .form-error').textContent !== '');
      await control.press('Enter');
      await shows(one.second + ' Corrected');
      await actionErrorIs('');

      // No place for the mark Keep.
      await page.route('**/cell', async (route) => {
        const reply = await route.fetch();
        await route.fulfill({ response: reply, json: Object.assign(await reply.json(), { keep_limit_reached: true }) });
      }, { times: 1 });
      await correct(one.first);
      await shows(one.first + ' Corrected');
      await actionErrorIs('The correction was saved, but this table is not protected: all ');

      await page.reload();
      await shows(one.first + ' Corrected');
      await page.close();
      console.log(one.kind + ': OK');
    }
    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
