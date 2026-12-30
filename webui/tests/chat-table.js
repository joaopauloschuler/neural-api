/*
 * chat-table.js -- checks in a browser the buttons under a table of an answer of Chat: when they show, the cells of the CSV and
 * the Excel file, and "Use in…". A chat model on disk and its reply are made up in the page.
 * Run: node webui/tests/chat-table.js http://127.0.0.1:PORT/ [SCREENSHOT_FOLDER]  (a server of its own with a throwaway --data-dir)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const BUTTONS = ['Save as Excel', 'Save CSV', 'Use in…'];
const NO_ROWS_TEXT = 'This table has no rows to use.';
const BUSY_TEXT = 'Wait until the job on that screen has ended, or stop it there.';
const MIXED = ['| Code | =Note |', '| --- | --- |', '| 007 | 2024-01-02 |', '| -5 | =1+1 |', '| $x^2$ | a<br>b |', '| x \\| y | |',
  '| [site](http://127.0.0.1/) | **bold** |'].join('\n');
const MIXED_CELLS = [['Code', '=Note'], ['007', '2024-01-02'], ['-5', '=1+1'], ['$x^2$', 'a\nb'], ['x | y', ''], ['site', 'bold']];
const MIXED_CSV = '\uFEFF"Code","\'=Note"\r\n007,"2024-01-02"\r\n-5,"\'=1+1"\r\n"$x^2$","a\nb"\r\n"x | y",""\r\n"site","bold"\r\n';
const HEADING_ONLY = '| Name | Price |\n| --- | --- |';
const SMALL = '| Name | Price |\n| --- | --- |\n| Ann | 3 |';
// The tables in the thinking part and in the code block have no buttons.
const NESTED = '<think>\n' + SMALL + '\n</think>\n```\n' + SMALL + '\n```\n\n> | Size |\n> | --- |\n> | 10<sup>3</sup> |\n\n' +
  '- item\n\n  | A | B |\n  | --- | --- |\n  | 1 |\n  | 2 | 3 | 4 |';
const LONG_CELL = '| Text |\n| --- |\n| ' + 'x'.repeat(32768) + ' |';

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, acceptDownloads: true });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));

    const catalogue = await (await page.request.get(new URL('/api/catalogue', process.argv[2]).href)).json();
    const model = catalogue.checkpoints.find((entry) => entry.task === 'chat' && !(entry.attachments || []).length);
    const onDisk = { state: 'on_disk', disk_state: 'on_disk', bytes_on_disk: 1, job_id: null, download_error: '' };
    await page.route('**/api/checkpoint-states*', async (route) => {
      const reply = await (await route.fetch()).json();
      reply.checkpoints.push(Object.assign({ id: model.id }, onDisk));
      await route.fulfill({ json: reply });
    });
    await page.route('**/api/checkpoints/' + model.id, async (route) => {
      const reply = await (await route.fetch()).json();
      Object.assign(reply.checkpoint || reply, onDisk);
      await route.fulfill({ json: reply });
    });
    await page.route('**/api/chat/defaults/*', (route) => route.fulfill({ json: { now_ms: Date.now(), model: model.id, defaults: {},
      context_tokens: 4096, reasoning: false, reasoning_in_prompt: false, reasoning_marks: null, attachments: [],
      attachments_incomplete: false, attachment_limits: null } }));
    await page.route('**/api/chat/load', (route) => route.fulfill({ json: { now_ms: Date.now(), loaded: true } }));
    await page.addInitScript(([mixed, headingOnly, small, longCell, nested]) => {
      const question = (id) => ({ id, role: 'user', text: 'A table?' });
      const answer = (id, text, state = 'done') => ({ id, role: 'assistant', state, text, error: state === 'failed' ? 'It failed.' : undefined });
      window.localStorage.setItem('webui.chat.conversation.v1.tables', JSON.stringify({ id: 'tables', title: 'Costs: May 1.2', createdMs: 1e12,
        updatedMs: 1e12, messages: [question('q1'), answer('a1', 'First:\n\n' + mixed + '\n\nThen:\n\n- in a list\n\n  ' + headingOnly.replace('\n', '\n  ')),
          question('q2'), answer('a2', small, 'stopped'), question('q3'), answer('a3', small, 'failed'),
          question('q4'), answer('a4', longCell), question('q5'), Object.assign(answer('a5', nested), { hasReasoning: true })] }));
      window.localStorage.setItem('webui.chat.open.v1', 'tables');
      // The test sends the pieces of the reply.
      const fetchBefore = window.fetch;
      window.fetch = (address, options) => {
        if (address !== '/v1/chat/completions') {
          return fetchBefore(address, options);
        }
        const body = new ReadableStream({ start: (controller) => { window.reply = controller; } });
        return Promise.resolve(new Response(body, { headers: { 'Content-Type': 'text/event-stream' } }));
      };
      window.sendReply = (payload) => window.reply.enqueue(new TextEncoder().encode('data: ' + payload + '\n\n'));
    }, [MIXED, HEADING_ONLY, SMALL, LONG_CELL, NESTED]);
    await page.goto(new URL('#chat', process.argv[2]).href);

    const message = (id) => page.locator(`[data-message-id="${id}"]`);
    const actions = (id, tablePos = 0) => message(id).locator('.chat-table-actions').nth(tablePos);
    const button = (id, tablePos, name) => actions(id, tablePos).getByRole('button', { name, exact: true });
    const errorOf = (id, tablePos) => actions(id, tablePos).locator('[role="alert"]');
    const waitError = async (id, tablePos, text) => {
      await errorOf(id, tablePos).filter({ hasText: text }).waitFor();
      assert.strictEqual((await page.locator('.chat-table-actions [role="alert"]').allTextContents()).filter(Boolean).length, 1);
    };

    // Which answers have the buttons, each after its table.
    await message('a4').waitFor();
    for (const [id, tableCount] of [['q1', 0], ['a1', 2], ['a2', 1], ['a3', 0], ['a4', 1], ['a5', 2]]) {
      assert.strictEqual(await message(id).locator('.chat-table-actions').count(), tableCount, id);
      assert.strictEqual(await message(id).locator('table + .chat-table-actions').count(), tableCount, id);
    }
    assert.strictEqual(await message('a3').locator('table').count(), 1);
    assert.deepStrictEqual((await actions('a1').locator('button:visible').allTextContents()).map((text) => text.trim()), BUTTONS);
    const ids = await page.locator('.chat-table-actions [data-bs-toggle]').evaluateAll((toggles) => toggles.map((toggle) => toggle.id));
    assert.strictEqual(new Set(ids).size, 6);
    assert.strictEqual(await page.evaluate((list) => list.filter((id) => document.querySelectorAll('#' + id).length !== 1).length, ids), 0);
    assert.deepStrictEqual(await page.locator('.chat-table-actions').evaluateAll((groups) => groups.map((group) => group.getAttribute('aria-label'))),
      ['Table 1 of 2', 'Table 2 of 2', 'Table', 'Table', 'Table 1 of 2', 'Table 2 of 2']);
    console.log('answers with buttons: ok');

    // The saved files.
    async function saved(click) {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      return { name: download.suggestedFilename(), file: fs.readFileSync(await download.path()) };
    }
    const csv = await saved(() => button('a1', 0, 'Save CSV').click());
    assert.deepStrictEqual([csv.name, csv.file.toString('utf8')], ['Costs May 1.2 table 1.csv', MIXED_CSV]);
    let downloadCount = 0;
    page.on('download', () => { downloadCount++; });
    const excel = await saved(() => button('a1', 0, 'Save as Excel').evaluate((element) => {
      element.click();
      window.wasBusy = element.getAttribute('aria-disabled');
      element.click();
    }));
    assert.strictEqual(excel.name, 'Costs May 1.2 table 1.xlsx');
    assert.strictEqual(await page.evaluate(() => window.wasBusy), 'true');
    const sheetRows = (file) => page.evaluate(async (bytes) => {
      const book = await window.webui.xlsxFile.read(Uint8Array.from(atob(bytes), (char) => char.charCodeAt(0)).buffer);
      return book.rowsOf(0);
    }, file.toString('base64'));
    assert.deepStrictEqual(await sheetRows(excel.file), MIXED_CELLS.map((row) => (row[1] ? row : [row[0]])));
    // The parts of the file are not packed. Only "-5" is a number.
    assert.deepStrictEqual(excel.file.toString('utf8').match(/<c r="\w+"><v>[^<]*/g), ['<c r="A3"><v>-5']);
    assert.strictEqual((await saved(() => button('a1', 1, 'Save CSV').click())).file.toString('utf8'), '\uFEFF"Name","Price"\r\n');
    const headingOnly = await saved(() => button('a1', 1, 'Save as Excel').click());
    assert.deepStrictEqual([headingOnly.name, await sheetRows(headingOnly.file)], ['Costs May 1.2 table 2.xlsx', [['Name', 'Price']]]);
    assert.strictEqual((await saved(() => button('a5', 0, 'Save CSV').click())).file.toString('utf8'), '\uFEFF"Size"\r\n"10^3"\r\n');
    assert.strictEqual((await saved(() => button('a5', 1, 'Save CSV').click())).file.toString('utf8'), '\uFEFF"A","B"\r\n1,""\r\n2,3\r\n');
    assert.strictEqual((await saved(() => button('a2', 0, 'Save CSV').click())).name, 'Costs May 1.2.csv');
    assert.strictEqual(downloadCount, 6, 'a second press during a save is ignored');
    await button('a4', 0, 'Save as Excel').click();
    await waitError('a4', 0, '32,767');
    assert.strictEqual(await button('a4', 0, 'Save as Excel').getAttribute('aria-disabled'), 'false');
    await saved(() => button('a4', 0, 'Save CSV').click());
    assert.strictEqual(await errorOf('a4', 0).textContent(), '');
    console.log('saved files: ok');

    // "Use in…": refusals, then Group Rows.
    const pressUseIn = async (id, tablePos, target) => {
      await button(id, tablePos, 'Use in…').click();
      await actions(id, tablePos).locator(`.dropdown-menu.show [data-use-in="${target}"]`).click();
    };
    await pressUseIn('a1', 1, 'group-rows');
    await waitError('a1', 1, NO_ROWS_TEXT);
    assert(await button('a1', 1, 'Use in…').evaluate((toggle) => toggle === document.activeElement));
    await page.evaluate((text) => {
      const target = window.webui.fileTargets.forecast;
      window.busyTextBefore = target.busyText;
      target.busyText = () => text;
    }, BUSY_TEXT);
    await pressUseIn('a2', 0, 'forecast');
    await errorOf('a2', 0).filter({ hasText: BUSY_TEXT }).waitFor();
    assert(page.url().endsWith('#chat'));
    await page.evaluate(() => {
      window.webui.fileTargets.forecast.busyText = window.busyTextBefore;
      const target = window.webui.fileTargets['group-rows'];
      const choose = target.choose;
      target.choose = (file) => {
        window.taken = window.webui.textList.readFile(file, true).then((read) => ({ name: file.name, rows: read.rows }));
        choose(file);
      };
    });
    await pressUseIn('a1', 0, 'group-rows');
    await page.locator('#group-rows-file-name').filter({ hasText: 'Costs May 1.2 table 1' }).waitFor();
    assert.deepStrictEqual(await page.evaluate(() => window.taken), { name: 'Costs May 1.2 table 1.tsv', rows: MIXED_CELLS });
    assert.strictEqual(await page.locator('#group-rows-file-error').textContent(), '');
    console.log('"Use in…": ok');

    // A reply: no buttons before its end, although the last redraw has the same text.
    await page.evaluate(() => { window.location.hash = '#chat'; });
    await page.locator('#chat-input').fill('One more table');
    await page.locator('#chat-send').click();
    await page.waitForFunction(() => window.reply);
    const reply = page.locator('#chat-messages > :last-child');
    await page.evaluate((text) => window.sendReply(JSON.stringify({ choices: [{ delta: { content: text } }] })), SMALL + '\n\nThe end.');
    await reply.getByText('The end.').waitFor();
    assert.strictEqual(await reply.getAttribute('data-state'), 'streaming');
    assert.strictEqual(await reply.locator('table').count(), 1);
    assert.strictEqual(await reply.locator('.chat-table-actions').count(), 0);
    await reply.locator('table').evaluate((table) => { window.streamedTable = table; });
    await page.evaluate(() => { window.sendReply('[DONE]'); window.reply.close(); });
    await reply.locator('.chat-table-actions').waitFor();
    assert.strictEqual(await reply.getAttribute('data-state'), 'done');
    assert(await reply.locator('table').evaluate((table) => table === window.streamedTable), 'the text was not drawn again');
    assert.strictEqual(await reply.locator('.chat-table-actions').count(), 1);
    console.log('reply: ok');

    // Coder draws its answers with the same function.
    assert.deepStrictEqual(await page.evaluate((text) => {
      const box = document.createElement('div');
      window.webui.renderMarkdown(box, text);
      return [box.querySelectorAll('table').length, box.querySelectorAll('button').length];
    }, SMALL), [1, 0]);

    // The menu of the first and of the last table on a narrow page.
    for (const width of [1280, 400]) {
      await page.setViewportSize({ width, height: 700 });
      for (const [name, tableActions] of [['first', actions('a1')], ['last', reply.locator('.chat-table-actions')]]) {
        await tableActions.scrollIntoViewIfNeeded();
        await tableActions.locator('[data-bs-toggle]').click();
        for (const item of [tableActions.locator('[data-use-in]').first(), tableActions.locator('[data-use-in]').last()]) {
          await item.scrollIntoViewIfNeeded();
          assert(await item.evaluate((element) => {
            const box = element.getBoundingClientRect();
            return box.left >= 0 && box.right <= window.innerWidth &&
              element.contains(document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2));
          }), name + ' menu at ' + width + ' px');
        }
        if (process.argv[3]) {
          await page.screenshot({ path: path.join(process.argv[3], `chat-table-${width}-${name}.png`) });
        }
        await page.keyboard.press('Escape');
        assert(await tableActions.locator('[data-bs-toggle]').evaluate((toggle) => toggle === document.activeElement &&
          toggle.getAttribute('aria-expanded') === 'false' && !window.bootstrap.Dropdown.getInstance(toggle)), 'the closed menu is let go');
      }
      assert(await page.locator('#chat-scroll').evaluate((box) => box.scrollWidth <= box.clientWidth), 'fits ' + width + ' px');
    }
    console.log('menu: ok');
    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
