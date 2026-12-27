/*
 * memory-question.js -- checks in a browser the memory a chat model needs at Full (32-bit): twice its files on the CPU, once
 * on the graphics card, never doubled for an added model, and the question that returns when the CPU takes over.
 * Run: node webui/tests/memory-question.js http://127.0.0.1:PORT/ (a server of its own with a throwaway --data-dir; no
 * model is needed)
 */
'use strict';

const assert = require('assert');
const { chromium } = require('playwright');

const MODEL = 'qwen3.5-4b';
const ADDED = 'added-for-this-test';
const GB = 1024 ** 3; // as the page counts

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    // What GET /api/system says; undefined leaves the field out, as an older server does.
    const system = { precision: 'fp32', graphics_card_state: 'in_use', total_ram_bytes: 12 * GB };
    await page.route((url) => url.pathname === '/api/system', async (route) => {
      const response = await route.fetch();
      await route.fulfill({ response, json: Object.assign(await response.json(), system) });
    });
    await page.route((url) => url.pathname === '/api/catalogue', async (route) => {
      const response = await route.fetch();
      const catalogue = await response.json();
      const model = catalogue.checkpoints.find((entry) => entry.id === MODEL);
      catalogue.checkpoints.push(Object.assign({}, model, { id: ADDED, group: ADDED, name: 'Added model', ram_bytes: null, added_by_user: true }));
      await route.fulfill({ response, json: catalogue });
    });

    const setSystem = async (changes) => {
      Object.assign(system, changes);
      await page.evaluate(() => window.webui.refreshSystem({ afterPending: true }));
    };
    const need = (id) => page.evaluate((name) => {
      const store = window.webui.checkpoints;
      return store.memoryNeed(store.find(name));
    }, id);
    const ask = () => page.evaluate((name) => {
      const store = window.webui.checkpoints;
      window.answer = null;
      store.confirmMemory(store.find(name)).then((isAccepted) => { window.answer = isAccepted; });
    }, MODEL);
    const waitAnswer = (answer) => page.waitForFunction((wanted) => window.answer === wanted, answer, { timeout: 5000 });
    const dialog = page.locator('#confirm-dialog');
    const answerQuestion = async (pattern, button, answer) => {
      await ask();
      await dialog.waitFor({ state: 'visible' });
      assert.match(await page.locator('#confirm-dialog-text').textContent(), pattern);
      await page.waitForFunction(() => document.getElementById('confirm-dialog').contains(document.activeElement));
      await page.locator(button).click();
      await dialog.waitFor({ state: 'hidden' });
      await waitAnswer(answer);
    };

    await page.goto(new URL('#checkpoints/chat/' + MODEL, process.argv[2]).href);
    await page.waitForFunction((id) => window.webui.system && window.webui.checkpoints.reply && window.webui.checkpoints.find(id), ADDED);
    const { size, int4 } = await page.evaluate((id) => {
      const entry = window.webui.checkpoints.find(id);
      return { size: entry.size_bytes, int4: entry.ram_bytes };
    }, MODEL);

    for (const [state, factor] of [['in_use', 1], ['not_checked', 1], [undefined, 1], ['off', 2], ['not_built', 2], ['unusable', 2]]) {
      await setSystem({ graphics_card_state: state });
      assert.deepStrictEqual(await need(MODEL), { bytes: factor * size, isLowerBound: true }, 'state ' + state);
      assert.deepStrictEqual(await need(ADDED), { bytes: size, isLowerBound: true }, 'added model, state ' + state);
      assert.deepStrictEqual(await need('qwen2.5-0.5b-instruct'), { bytes: 9500000000, isLowerBound: false }, 'measured, state ' + state);
    }
    for (const precision of ['int4', 'int8']) {
      await setSystem({ precision: precision, graphics_card_state: 'off' });
      assert.strictEqual((await need(MODEL)).bytes, int4, precision);
    }

    // The open pane follows a change of the state alone.
    const waitFacts = (text) => page.waitForFunction((wanted) => Array.from(document.querySelectorAll('[data-field="memory-need"]'))
      .some((element) => element.offsetWidth > 0 && element.textContent === wanted), text, { timeout: 5000 });
    await setSystem({ precision: 'fp32', graphics_card_state: 'in_use' });
    await waitFacts('Needs at least about 8.7 GB of memory');
    await setSystem({ graphics_card_state: 'off' });
    await waitFacts('Needs at least about 17 GB of memory');

    // 12 GB: enough for the figure of the graphics card, not for the one of the CPU.
    await setSystem({ graphics_card_state: 'in_use' });
    await ask();
    await waitAnswer(true);
    assert.ok(await dialog.isHidden());
    await setSystem({ graphics_card_state: 'unusable' });
    await answerQuestion(/at least about 17 GB of memory at Full \(32-bit\)\. The server has 12 GB/, '#confirm-dialog-cancel', false);

    // "Try anyway" on the graphics card does not count for the CPU; each counts for itself.
    await setSystem({ graphics_card_state: 'in_use', total_ram_bytes: 8 * GB });
    await answerQuestion(/at least about 8\.7 GB/, '#confirm-dialog-accept', true);
    await ask();
    await waitAnswer(true);
    await setSystem({ graphics_card_state: 'off' });
    await answerQuestion(/at least about 17 GB/, '#confirm-dialog-accept', true);
    await ask();
    await waitAnswer(true);
    assert.ok(await dialog.isHidden());

    assert.deepStrictEqual(pageErrors, []);
    console.log('memory-question: all checks passed');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
