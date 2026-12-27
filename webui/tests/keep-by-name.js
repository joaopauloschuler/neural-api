/*
 * keep-by-name.js -- checks in a browser that a name (Speak, Sort Texts) or a description (Describe) turns Keep on and says so, that
 * the page says when no place for Keep was left, and that Keep turned off stays off. No model is needed: the test writes the results.
 * Run: node webui/tests/keep-by-name.js http://127.0.0.1:PORT/ DATA_DIR (a server of its own with a throwaway --data-dir, that DATA_DIR)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const MODEL = { id: 'm', name: 'Model M' };
const KEPT = ' It is now marked Keep, so it is not deleted automatically.';
const SECTIONS_KEPT = ' All sections of this recording are now marked Keep.';
const NOT_PROTECTED = ' was saved, but this result is not protected: too few of the 100 places for kept results are free. ' +
  'Turn off Keep on others, then press Keep here.';
const TABLE = JSON.stringify({ version: 1, model: MODEL, text_count: 1, careful: false, categories: ['Praise', 'Question'],
  descriptions: ['', ''], rows: [{ text: 'Nice', category: 0, confidence: 0.9, problem: '' }] });
const PIXEL = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==', 'base64');
const CASES = [
  { kind: 'speech', screen: 'speak', extension: 'wav', content: 'RIFF', error: 'keep-error',
    settings: { text: 'Hello' }, info: { seconds: 1 } },
  { kind: 'transcript', screen: 'transcribe', extension: 'txt', content: 'Hello', error: 'keep-error', keptText: SECTIONS_KEPT,
    settings: { recording: { id: 'r', part: 1, part_count: 2, seconds: 900 } }, info: { preview: 'Hello' } },
  { kind: 'sort_texts', screen: 'sort-texts', extension: 'table.json', content: TABLE, error: 'action-error',
    settings: { careful: false, categories: [{ name: 'Praise' }, { name: 'Question' }] },
    info: { text_count: 1, row_count: 1, preview: 'Nice', too_long_count: 0 } },
  { kind: 'describe', screen: 'describe', extension: 'png', content: PIXEL, error: 'keep-error', isDescription: true,
    settings: {}, info: { description: 'a cup', width: 1, height: 1 } }
];

function writeResult(dataDir, one, id, createdMs) {
  const folder = path.join(dataDir, 'outputs', one.kind);
  const file = id + '.' + one.extension;
  fs.mkdirSync(folder, { recursive: true });
  fs.writeFileSync(path.join(folder, file), one.content);
  fs.writeFileSync(path.join(folder, id + '.json'), JSON.stringify({ id: id, kind: one.kind, file: file, created_ms: createdMs,
    bytes: one.content.length, model: MODEL, settings: one.settings, info: one.info }));
}

(async () => {
  const now = Date.now();
  const ids = ['20260102-030405-006', '20260102-030405-007'];
  CASES.forEach((one) => ids.forEach((id, idPos) => writeResult(process.argv[3], one, id, now + idPos)));
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    // Every text of the announcer, which shows each only for a while.
    await page.addInitScript(() => {
      window.heard = '';
      document.addEventListener('DOMContentLoaded', () => new MutationObserver(() => {
        window.heard += document.getElementById('job-announcer').textContent + '\n';
      }).observe(document.getElementById('job-announcer'), { childList: true, characterData: true, subtree: true }));
    });
    for (const one of CASES) {
      const prefix = '#' + one.screen;
      const subject = one.isDescription ? 'The description' : 'The name';
      const keep = page.locator(prefix + '-keep');
      const doneText = (text) => (one.isDescription ? 'The description was saved.' : 'Renamed to ' + text + '.');
      const keepIs = (isKept) => page.waitForFunction(([selector, wanted]) =>
        document.querySelector(selector).getAttribute('aria-pressed') === wanted, [prefix + '-keep', String(isKept)], { timeout: 10000 });
      const errorIs = (text) => page.waitForFunction(([selector, wanted]) =>
        document.querySelector(selector).textContent === wanted, [prefix + '-' + one.error, text], { timeout: 10000 });
      const heard = (text) => page.waitForFunction((wanted) => window.heard.includes(wanted), text, { timeout: 10000 });
      const write = async (text) => {
        await page.evaluate(() => { window.heard = ''; });
        const reply = page.waitForResponse((response) => response.request().method() === 'POST' &&
          /\/(name|description)$/.test(response.url()));
        if (one.isDescription) {
          await page.locator('#describe-text').fill(text);
          await page.locator('#describe-text').press('Enter');
        } else {
          await page.locator(prefix + '-rename').click();
          await page.locator(prefix + '-rename-input').fill(text);
          await page.locator(prefix + '-rename-input').press('Enter');
        }
        await reply;
      };
      const open = async (id) => {
        await page.goto(new URL(prefix + '/' + id, process.argv[2]).href);
        await page.reload();
        await keep.waitFor();
        await keepIs(false);
      };

      // No place for the mark: the server saves the text without it.
      await open(ids[0]);
      await page.route(/\/(name|description)$/, async (route) => {
        const listed = await (await page.request.get(new URL('/api/outputs/' + one.kind, process.argv[2]).href)).json();
        const output = listed.outputs.find((other) => other.id === ids[0]);
        await route.fulfill({ json: { now_ms: now, output: output, keep_limit_reached: true } });
      }, { times: 1 });
      await write('first');
      await errorIs(subject + NOT_PROTECTED);
      await keepIs(false);
      await keep.click();
      await keepIs(true);
      await errorIs('');

      // Keep turned off on one section holds for the other: both start again.
      if (one.settings.recording) {
        await keep.click();
        await keepIs(false);
        ids.forEach((id, idPos) => writeResult(process.argv[3], one, id, now + idPos));
      }
      await open(ids[1]);
      await write('second');
      await keepIs(true);
      await heard(doneText('second') + (one.settings.recording ? ' This applies to all sections of this recording.' : '') +
        (one.keptText || KEPT));
      await errorIs('');
      await keep.click();
      await keepIs(false);
      await write('third');
      if (!one.isDescription) {
        await heard(doneText('third'));
      } else {
        await page.waitForFunction(() => document.getElementById('describe-save-status').textContent === 'Saved.');
      }
      await keepIs(false);
      assert(!(await page.evaluate(() => window.heard)).includes('marked Keep'));

      // A press on Keep saves the typed description, which turns Keep on before the click: Keep stays on.
      if (one.isDescription) {
        writeResult(process.argv[3], one, ids[0], now);
        await open(ids[0]);
        await page.locator('#describe-text').fill('fourth');
        await keep.hover();
        await page.mouse.down();
        await keepIs(true);
        const reply = page.waitForResponse((response) => response.url().endsWith('/keep'));
        await page.mouse.up();
        assert.strictEqual((await (await reply).json()).output.kept_by_user, true);
        await keepIs(true);
        await open(ids[1]);
      }

      // The pin in Results.
      await keep.click();
      await keepIs(true);
      await page.goto(new URL('#results', process.argv[2]).href);
      await page.locator('#results-days [data-field="kept"]:visible').first().waitFor();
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
