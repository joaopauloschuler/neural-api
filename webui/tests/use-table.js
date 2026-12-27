/*
 * use-table.js -- checks in a browser that a table chosen on Home opens in each of the thirteen table screens without starting a
 * job, how Home tells the kinds of files apart, that a picture and a sound open in their screens, that a busy screen keeps its
 * own file, and that an open panel for another file does not take the table. Then "Use in…" on table results: its screens, the
 * cells that arrive with ticks and corrections, a table that is not on the server, and what it refuses. Run:
 * node webui/tests/use-table.js http://127.0.0.1:PORT/ DATA_DIR
 * (a server of its own with a throwaway --data-dir, that DATA_DIR, and --debug-endpoints)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { oneSheet, rowsXml } = require('./xlsx-maker.js');

const BUSY_TEXT = 'Wait until the job on that screen has ended, or stop it there.';
const REFUSAL = 'Home takes an image, an MP4 or MOV video, a sound file, a Word or text file, subtitles, or a CSV or Excel table.';
// The prefix of the ids and the job kind of each screen, by the name of its button on Home; nameId: where the name of its file is.
// Without a job kind, a screen has no job and no table of its own.
const TOOLS = {
  'Sort Texts': { screen: 'sort-texts', jobKind: 'sort_texts' },
  'Label Texts': { screen: 'label-texts', jobKind: 'text_labels' },
  'Make a Table': { screen: 'text-table', jobKind: 'text_table' },
  'Search by Meaning': { screen: 'search-texts', jobKind: 'text_search' },
  'Predict a Column': { screen: 'predict-column', jobKind: 'column_prediction' },
  Forecast: { screen: 'forecast', jobKind: 'forecast' },
  'Find Duplicates': { screen: 'find-duplicates', jobKind: 'find_duplicates' },
  'Match Tables': { screen: 'match-tables', prefix: 'match-tables-first', jobKind: 'match_tables' },
  'Put Tables Together': { screen: 'stack-tables', nameId: 'stack-tables-files', jobKind: 'stack_tables' },
  'Group Rows': { screen: 'group-rows', jobKind: 'group_rows' },
  'Find Unusual Rows': { screen: 'unusual-rows', jobKind: 'unusual_rows' },
  'Totals of a Table': { screen: 'table-totals', jobKind: 'table_totals' },
  'Chart from a Table': { screen: 'chart-table' }
};
const TOOLS_WITH_JOB = Object.entries(TOOLS).filter(([, tool]) => tool.jobKind);
const WORDS = { Delivery: ['parcel', 'courier', 'late'], Payment: ['invoice', 'refund', 'card'] };
const EXAMPLE_ROWS = 90;
// Texts that a CSV file or a spreadsheet would change.
const TEXTS = ['=1+1', '-5', '007', 'say "hi"', 'a\tb', 'a\nb', 'a\r\nb', '"x"\t', 'one, two; three'];
const SORTED = { version: 1, model: { id: 'm', name: 'Model M' }, text_count: TEXTS.length, careful: false,
  categories: ['Praise', 'Complaint'], descriptions: ['', ''],
  rows: TEXTS.map((text) => ({ text: text, category: 1, confidence: 0.9, problem: '' })) };

const fileOf = (name, content, mimeType = '') => ({ name: name, mimeType: mimeType, buffer: Buffer.from(content) });
const csvOf = (name, rowCount = 3) => fileOf(name, 'Name,Price\n' + 'Ann,2\n'.repeat(rowCount), 'application/vnd.ms-excel');

// One second of silence: 8000 samples of 8 bits, whose middle value is 128.
function wavFile(name) {
  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + 8000, 4);
  header.write('WAVEfmt ', 8);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(8000, 24);
  header.writeUInt32LE(8000, 28);
  header.writeUInt16LE(1, 32);
  header.writeUInt16LE(8, 34);
  header.write('data', 36);
  header.writeUInt32LE(8000, 40);
  return fileOf(name, Buffer.concat([header, Buffer.alloc(8000, 128)]), 'audio/wav');
}

function writeSortedTable(dataDir, id, table, createdMs) {
  const folder = path.join(dataDir, 'outputs', 'sort_texts');
  const text = JSON.stringify(table);
  fs.mkdirSync(folder, { recursive: true });
  fs.writeFileSync(path.join(folder, id + '.table.json'), text);
  fs.writeFileSync(path.join(folder, id + '.json'), JSON.stringify({ id: id, kind: 'sort_texts', file: id + '.table.json',
    created_ms: createdMs, bytes: text.length, model: table.model,
    settings: { careful: false, categories: [{ name: 'Praise' }, { name: 'Complaint' }] },
    info: { text_count: table.text_count, row_count: table.rows.length, preview: 'Texts', too_long_count: 0 } }));
}

// Every fifth row has no topic, so that Label Texts and Predict a Column both have rows to fill.
function examplesFile() {
  const topics = Object.keys(WORDS);
  const lines = Array.from({ length: EXAMPLE_ROWS }, (unused, row) => {
    const topic = topics[row % topics.length];
    return WORDS[topic][row % 3] + ' ' + WORDS[topic][(row + 1) % 3] + ' no' + row + ',' + WORDS[topic][0] + ',' + (row % 5 ? topic : '');
  });
  return fileOf('examples.csv', ['Text,Word,Topic'].concat(lines).join('\n') + '\n', 'text/csv');
}

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    const posts = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    page.on('request', (request) => {
      if (request.method() === 'POST') {
        posts.push(request.url());
      }
    });
    const textOf = (id) => page.locator('#' + id).textContent();
    const waitText = (id, text) => page.waitForFunction(([elementId, wanted]) =>
      document.getElementById(elementId).textContent.includes(wanted), [id, text], { timeout: 10000 });
    const toolButtons = page.locator('#home-file [data-file-target]:visible');
    const toolNames = () => toolButtons.evaluateAll((buttons) => buttons.map((button) =>
      button.textContent.replace(' · Needs a download', '').trim()));

    async function openHome() {
      await page.evaluate(() => { window.location.hash = '#home'; });
      await page.locator('#home-file').waitFor();
    }

    async function chooseOnHome(file) {
      await openHome();
      await page.setInputFiles('#home-file-input', file);
    }

    async function pressTool(name) {
      await toolButtons.filter({ hasText: name }).click();
    }

    async function openWith(name, file) {
      const { screen, prefix = screen, nameId = prefix + '-file-name' } = TOOLS[name];
      await chooseOnHome(file);
      await pressTool(name);
      await page.locator('#' + screen + '-heading').waitFor();
      await waitText(nameId, file.name);
      assert.strictEqual(await textOf(prefix + '-file-error'), '');
    }

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.waitForFunction(() => window.webui.checkpoints.reply);

    // The kinds of files; Windows gives a .csv file the MIME type of an old Excel file.
    const tableFiles = [csvOf('a.csv'), csvOf('B.CSV'), fileOf('c.tsv', 'a\tb\n'), fileOf('d.xlsx', oneSheet(rowsXml([['a'], [1]]))),
      fileOf('e.xlsm', oneSheet(rowsXml([['a'], [1]])))];
    for (const file of tableFiles) {
      await chooseOnHome(file);
      assert.deepStrictEqual(await toolNames(), Object.keys(TOOLS), file.name);
      assert.strictEqual(await textOf('home-file-status'), '');
    }
    await chooseOnHome(fileOf('old.xls', 'x', 'application/vnd.ms-excel'));
    assert((await textOf('home-file-status')).startsWith('This is an old Excel file (.xls).'));
    assert.deepStrictEqual(await toolNames(), []);
    await chooseOnHome(fileOf('notes.zip', 'x', 'application/zip'));
    assert.strictEqual(await textOf('home-file-status'), REFUSAL);
    await chooseOnHome(fileOf('photo.png', 'x', 'image/png'));
    assert.strictEqual((await toolNames())[0], 'Enlarge');
    await chooseOnHome(fileOf('clip.mp4', 'x', 'video/mp4'));
    assert((await toolNames()).includes('Enlarge video'));
    await chooseOnHome(fileOf('sound.wav', 'x', 'audio/wav'));
    assert.deepStrictEqual(await toolNames(), ['Transcribe', 'Check a Sound', 'Cut a Sound', 'Reduce Background Noise',
      'Add Echo or Room Sound']);
    console.log('kinds: ok');

    const picture = fileOf('photo.png', await page.screenshot(), 'image/png');
    for (const [name, screen, file] of [['Enlarge', 'enlarge', picture], ['Check a Sound', 'sound-check', wavFile('sound.wav')]]) {
      await chooseOnHome(file);
      await pressTool(name);
      await page.locator('#' + screen + '-heading').waitFor();
      await waitText(screen + '-choice-name', file.name);
      console.log(name + ': ok');
    }

    for (const name of Object.keys(TOOLS)) {
      await openWith(name, csvOf(TOOLS[name].screen + '.csv'));
      console.log(name + ': ok');
    }
    await openWith('Group Rows', tableFiles[3]);
    // The second table goes to the empty side.
    await chooseOnHome(csvOf('second.csv'));
    await pressTool('Match Tables');
    await waitText('match-tables-second-file-name', 'second.csv');
    assert.strictEqual(await textOf('match-tables-first-file-name'), 'match-tables.csv');
    assert.deepStrictEqual(posts, [], 'no job starts');

    // A fake job stands in for one of each screen.
    let busyKind = '';
    await page.route('**/api/jobs', async (route) => {
      const response = await route.fetch();
      const reply = await response.json();
      reply.jobs.filter((job) => job.kind === 'debug').forEach((job) => {
        Object.assign(job, { kind: busyKind, result: { stage: 'generating', row_count: 0, text_count: 3 } });
      });
      await route.fulfill({ response: response, json: reply });
    });
    const fake = await (await page.request.post(new URL('/api/debug/job', process.argv[2]).href, { data: { seconds: 60 } })).json();
    for (const [name, { screen, prefix = screen, nameId = prefix + '-file-name', jobKind }] of TOOLS_WITH_JOB) {
      busyKind = jobKind;
      await page.evaluate(() => window.webui.jobs.refresh());
      await page.waitForFunction((id) => document.getElementById('screen-' + id).dataset.screenState === 'generating', screen);
      const nameBefore = await textOf(nameId);
      await chooseOnHome(csvOf('refused.csv'));
      await pressTool(name);
      assert.strictEqual(await textOf('home-file-status'), BUSY_TEXT, name);
      assert.strictEqual(new URL(page.url()).hash, '#home');
      assert.strictEqual(await textOf('home-file-name'), 'refused.csv');
      assert.strictEqual(await textOf(nameId), nameBefore);
    }
    await page.request.post(new URL('/api/jobs/' + fake.job.id + '/cancel', process.argv[2]).href);
    await page.unroute('**/api/jobs');
    console.log('busy screens: ok');

    // With the panel for another file open, the table still goes to the form.
    for (const [name, opener, panelNameId] of [['Predict a Column', 'fill-choose', 'fill-name'], ['Label Texts', 'fill-open', 'fill-file-name']]) {
      const { screen } = TOOLS[name];
      await page.reload();
      await openWith(name, examplesFile());
      await page.locator('#' + screen + '-submit').click();
      await page.locator('#' + screen + '-' + opener).click({ timeout: 60000 });
      if (screen === 'predict-column') {
        await page.setInputFiles('#predict-column-fill-file', examplesFile());
      }
      await page.locator('#' + screen + '-fill').waitFor();
      const panelName = await textOf(screen + '-' + panelNameId);
      await openWith(name, csvOf('form.csv'));
      assert(await page.locator('#' + screen + '-fill').isVisible(), 'the panel stays open');
      assert.strictEqual(await textOf(screen + '-' + panelNameId), panelName);
      console.log(name + ' with an open panel: ok');
    }

    // "Use in…": every screen with a table of its own has the others.
    await page.reload();
    await page.waitForFunction(() => window.webui.checkpoints.reply);
    for (const [name, { screen }] of TOOLS_WITH_JOB) {
      const items = await page.locator('#screen-' + screen + ' [data-use-in]').allTextContents();
      assert.deepStrictEqual(items.map((text) => text.trim()), Object.keys(TOOLS).filter((other) => other !== name), name);
      assert.strictEqual(await page.locator('#' + screen + '-save-excel + .dropdown > #' + screen + '-use-in').count(), 1);
    }
    assert.strictEqual(await page.locator('#similar-photos-use-in').count(), 0);

    // Notes each file that a screen gets, read as the screens read it.
    await page.evaluate(() => {
      window.taken = [];
      Object.values(window.webui.fileTargets).forEach((target) => {
        const choose = target.choose;
        target.choose = (file) => {
          window.taken.push(window.webui.textList.readFile(file, true).then((read) => ({ name: read.name, fileName: file.name, rows: read.rows })));
          choose(file);
        };
      });
    });
    const takenCount = () => page.evaluate(() => window.taken.length);
    const pressUseIn = async (from, name) => {
      await page.locator('#' + from + '-use-in').click();
      await page.locator('#screen-' + from + ' .dropdown-menu.show [data-use-in="' + TOOLS[name].screen + '"]').click();
    };
    const useIn = async (from, name) => {
      const countBefore = await takenCount();
      const { screen, prefix = screen, nameId = prefix + '-file-name' } = TOOLS[name];
      await pressUseIn(from, name);
      await page.locator('#' + screen + '-heading').waitFor();
      assert.strictEqual(await takenCount(), countBefore + 1);
      const taken = await page.evaluate(() => window.taken[window.taken.length - 1]);
      await waitText(nameId, taken.name);
      assert.strictEqual(await textOf(prefix + '-file-error'), '');
      return taken;
    };
    const refuses = async (from, name, text) => {
      const [countBefore, address] = [await takenCount(), page.url()];
      await pressUseIn(from, name);
      await waitText(from + '-action-error', text);
      assert(await page.locator('#' + from + '-use-in').evaluate((toggle) => toggle === document.activeElement));
      assert.deepStrictEqual([await takenCount(), page.url()], [countBefore, address]);
    };
    const show = async (hash) => {
      await page.evaluate((wanted) => { window.location.hash = wanted; }, hash);
      await page.locator('#' + hash.split('/')[0] + '-heading').waitFor();
    };

    // A corrected category and difficult texts.
    const [sortedId, emptyId] = ['20260102-030405-006', '20260102-030405-007'];
    writeSortedTable(process.argv[3], sortedId, SORTED, Date.now());
    writeSortedTable(process.argv[3], emptyId, Object.assign({}, SORTED, { rows: [] }), Date.now() - 1000);
    await show('sort-texts/' + sortedId);
    const category = page.locator('#sort-texts-rows tr[data-row="1"] button[data-column="0"]');
    const postCount = posts.length;
    await category.click();
    await page.locator('.cell-edit select').selectOption({ label: 'Praise' });
    await pressUseIn('sort-texts', 'Group Rows');
    await page.waitForFunction(() => document.querySelector('.cell-edit .form-error').textContent === 'Save or cancel this correction first.');
    assert(await page.locator('.cell-edit select').evaluate((select) => select === document.activeElement));
    assert.strictEqual(await takenCount(), 0);
    await page.locator('.cell-edit select').press('Enter');
    await page.waitForFunction(() => document.querySelector('#sort-texts-rows tr[data-row="1"]').textContent.includes('Corrected'));
    for (const name of Object.keys(TOOLS).filter((other) => other !== 'Sort Texts')) {
      await show('sort-texts');
      const sorted = await useIn('sort-texts', name);
      assert.deepStrictEqual([sorted.name, sorted.fileName], ['sorted-texts', 'sorted-texts.tsv']);
      assert.deepStrictEqual(sorted.rows, [['Text', 'Category', 'Confidence (%)', 'Unsure', 'Corrected']].concat(TEXTS.map((text, row) =>
        row === 1 ? [text, 'Praise', '', 'No', 'Yes'] : [text, 'Complaint', '90', 'No', 'No'])));
    }
    assert.deepStrictEqual(posts.slice(postCount).map((url) => url.split('/').pop()), ['cell'], 'no job starts');

    // The menu waits for a table that is on its way; the user's name goes along.
    await show('sort-texts');
    let sendTable;
    await page.route('**/' + emptyId + '.table.json*', async (route) => {
      await new Promise((resolve) => { sendTable = resolve; });
      await route.continue();
    });
    const asked = page.waitForRequest('**/' + emptyId + '.table.json*');
    await page.locator('#sort-texts-saved').selectOption(emptyId);
    await asked;
    assert(await page.locator('#sort-texts-use-in').isDisabled());
    sendTable();
    await page.waitForFunction(() => !document.getElementById('sort-texts-use-in').disabled);
    await refuses('sort-texts', 'Forecast', 'This table has no rows to use.');
    await page.locator('#sort-texts-saved').selectOption(sortedId);
    await page.request.post(new URL('/api/outputs/sort_texts/' + sortedId + '/name', process.argv[2]).href, { data: { name: 'May 1.2' } });
    await openHome();
    await show('sort-texts/' + sortedId);
    await waitText('sort-texts-result-heading', 'May 1.2');
    assert.strictEqual((await useIn('sort-texts', 'Forecast')).name, 'May 1.2.tsv');
    console.log('"Use in…" with a correction: ok');

    // Ticked duplicates stay behind; a table without duplicates can be used too.
    const findDuplicates = async (file, resultText) => {
      await openWith('Find Duplicates', file);
      await page.locator('#find-duplicates-column').selectOption({ label: 'Name' });
      await page.locator('#find-duplicates-submit').click();
      await waitText('find-duplicates-result-detail', file.name);
      await waitText('find-duplicates-result-body', resultText);
    };
    await findDuplicates(fileOf('people.csv', 'Id,Name\n007,Ann Lee\n008,Ann Lee\n'), 'Ann Lee');
    await page.locator('#find-duplicates-row-1').check();
    const cleaned = await useIn('find-duplicates', 'Predict a Column');
    assert.deepStrictEqual([cleaned.name, cleaned.rows], ['people-cleaned', [['Id', 'Name'], ['007', 'Ann Lee']]]);
    await show('find-duplicates');
    await page.locator('#find-duplicates-row-0').check();
    await refuses('find-duplicates', 'Group Rows', 'This table has no rows to use.');
    await findDuplicates(fileOf('single.csv', 'Id,Name\n1,Ann\n2,Zoltan\n'), 'No duplicates were found');
    assert(await page.locator('#find-duplicates-save').isHidden());
    assert.strictEqual((await useIn('find-duplicates', 'Label Texts')).name, 'single');

    // Numbers keep their zeros and their decimal mark: with 3.5 for 3,50, the screen would read 1.234 as a little more than 1.
    const written = [['Name', 'Price', 'Version', 'People', 'Change', 'Price'], ['Ann', '3,50', '1.10', '1.234', '+5,2', ''],
      ['Zoltan', '12,00', '1.1', '2.345', '-3,1', '1e5']];
    await findDuplicates(fileOf('comma.csv', written.map((row) => row.join(';')).join('\n')), 'No duplicates were found');
    const numbers = await useIn('find-duplicates', 'Group Rows');
    assert.deepStrictEqual([numbers.name, numbers.rows], ['comma', written]);
    await page.waitForFunction(() => document.getElementById('group-rows-decimal').value === ',');
    console.log('"Use in…" with ticks and numbers: ok');

    // The ended fake job stands in for one whose table the server could not save, a new one for a job on the target screen.
    await page.route('**/api/sort-texts/' + fake.job.id, (route) => route.fulfill({ json: SORTED }));
    await page.route('**/api/jobs', async (route) => {
      const response = await route.fetch();
      const reply = await response.json();
      reply.jobs.filter((job) => job.kind === 'debug').forEach((job) => {
        Object.assign(job, job.id === fake.job.id
          ? { kind: 'sort_texts', result: { save_error: 'The disk is full.', row_count: TEXTS.length, text_count: TEXTS.length } }
          : { kind: 'group_rows', result: {} });
      });
      await route.fulfill({ response: response, json: reply });
    });
    const running = await (await page.request.post(new URL('/api/debug/job', process.argv[2]).href, { data: { seconds: 60 } })).json();
    await show('sort-texts');
    await page.evaluate(() => window.webui.jobs.refresh());
    await page.waitForFunction(() => document.getElementById('screen-group-rows').dataset.screenState === 'generating');
    const unsavedKey = await page.locator('#sort-texts-saved option', { hasText: 'Not saved' }).getAttribute('value');
    await page.locator('#sort-texts-saved').selectOption(unsavedKey);
    await waitText('sort-texts-keep-note', 'The disk is full.');
    await refuses('sort-texts', 'Group Rows', BUSY_TEXT);
    assert.strictEqual((await useIn('sort-texts', 'Forecast')).rows.length, TEXTS.length + 1);
    await page.request.post(new URL('/api/jobs/' + running.job.id + '/cancel', process.argv[2]).href);
    await page.unroute('**/api/jobs');
    console.log('"Use in…" without a saved table and with a busy screen: ok');

    // The buttons fit a phone.
    await page.setViewportSize({ width: 400, height: 900 });
    await chooseOnHome(csvOf('a.csv'));
    assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth));
    assert.deepStrictEqual(pageErrors, []);
    console.log('use-table: ok');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
