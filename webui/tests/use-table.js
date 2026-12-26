/*
 * use-table.js -- checks in a browser that a table chosen on Home opens in each of the eight table screens without starting a
 * job, how Home tells the kinds of files apart, that a picture and a sound open in their screens, that a busy screen keeps its
 * own file, and that an open panel for another file does not take the table. Run:
 * node webui/tests/use-table.js http://127.0.0.1:PORT/  (a server of its own with a throwaway --data-dir and --debug-endpoints)
 */
'use strict';

const assert = require('assert');
const { chromium } = require('playwright');
const { oneSheet, rowsXml } = require('./xlsx-maker.js');

const BUSY_TEXT = 'Wait until the job on that screen has ended, or stop it there.';
const REFUSAL = 'Home takes an image, an MP4 or MOV video, a sound file, or a CSV or Excel table.';
// The prefix of the ids and the job kind of each screen, by the name of its button on Home.
const TOOLS = {
  'Sort Texts': { screen: 'sort-texts', jobKind: 'sort_texts' },
  'Label Texts': { screen: 'label-texts', jobKind: 'text_labels' },
  'Make a Table': { screen: 'text-table', jobKind: 'text_table' },
  'Predict a Column': { screen: 'predict-column', jobKind: 'column_prediction' },
  Forecast: { screen: 'forecast', jobKind: 'forecast' },
  'Find Duplicates': { screen: 'find-duplicates', jobKind: 'find_duplicates' },
  'Match Tables': { screen: 'match-tables', prefix: 'match-tables-first', jobKind: 'match_tables' },
  'Group Rows': { screen: 'group-rows', jobKind: 'group_rows' }
};
const WORDS = { Delivery: ['parcel', 'courier', 'late'], Payment: ['invoice', 'refund', 'card'] };
const EXAMPLE_ROWS = 90;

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
      const { screen, prefix = screen } = TOOLS[name];
      await chooseOnHome(file);
      await pressTool(name);
      await page.locator('#' + screen + '-heading').waitFor();
      await waitText(prefix + '-file-name', file.name);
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
    await chooseOnHome(fileOf('notes.txt', 'x', 'text/plain'));
    assert.strictEqual(await textOf('home-file-status'), REFUSAL);
    await chooseOnHome(fileOf('photo.png', 'x', 'image/png'));
    assert.strictEqual((await toolNames())[0], 'Enlarge');
    await chooseOnHome(fileOf('clip.mp4', 'x', 'video/mp4'));
    assert((await toolNames()).includes('Enlarge video'));
    await chooseOnHome(fileOf('sound.wav', 'x', 'audio/wav'));
    assert.deepStrictEqual(await toolNames(), ['Transcribe', 'Check a Sound']);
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
    for (const [name, { screen, prefix = screen, jobKind }] of Object.entries(TOOLS)) {
      busyKind = jobKind;
      await page.evaluate(() => window.webui.jobs.refresh());
      await page.waitForFunction((id) => document.getElementById('screen-' + id).dataset.screenState === 'generating', screen);
      const nameBefore = await textOf(prefix + '-file-name');
      await chooseOnHome(csvOf('refused.csv'));
      await pressTool(name);
      assert.strictEqual(await textOf('home-file-status'), BUSY_TEXT, name);
      assert.strictEqual(new URL(page.url()).hash, '#home');
      assert.strictEqual(await textOf('home-file-name'), 'refused.csv');
      assert.strictEqual(await textOf(prefix + '-file-name'), nameBefore);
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
