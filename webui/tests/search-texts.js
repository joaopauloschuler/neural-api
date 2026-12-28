/*
 * search-texts.js -- checks the Search by Meaning screen in a browser without a model: the test answers for the model list, the
 * jobs and the saved results. The download panel, the submit reasons, a typed list, a reload during a search, a CSV and a text file,
 * a second question, Stop, a failed search, the saved CSV file, Results and "Use in…". Run:
 * node webui/tests/search-texts.js http://127.0.0.1:PORT/ (a server of its own with a throwaway --data-dir)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const { chromium } = require('playwright');

const PREFIX = '#search-texts-';
const MODEL = 'all-minilm-l6-v2';
const DOWNLOAD_ID = 1000;
const PLACEHOLDER = 'What do customers say about delivery?';

const fileOf = (name, text) => ({ name: name, mimeType: 'text/plain', buffer: Buffer.from(text) });

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const textOf = (id) => el(id).textContent();
    const waitText = (id, text) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: 10000 });
    const waitState = (state) => page.waitForFunction((wanted) =>
      document.getElementById('screen-search-texts').dataset.screenState === wanted, state, { timeout: 10000 });

    // ------------------------------------------------ the server's side

    let modelState = 'missing';   // or 'downloading', 'on_disk'
    let scores = [];              // of the rows of the next search, the best first: [[row, score, passage], ...]
    const jobs = [];
    const outputs = [];
    const tables = {};
    const requests = [];
    const jobOf = (id, kind, fields) => Object.assign({ id: id, kind: kind, lane: 'compute', title: kind, state: 'running', fraction: null,
      step: 0, step_count: 0, detail: '', phases: [], error: '', cancel_requested: false, queue_position: 0, eta_seconds: null,
      bytes_done: null, bytes_total: null, created_ms: Date.now(), started_ms: Date.now(), finished_ms: null, result: {} }, fields);
    const stateFields = () => ({ id: MODEL, state: modelState, disk_state: modelState === 'on_disk' ? 'on_disk' : 'missing',
      bytes_on_disk: modelState === 'on_disk' ? 91335235 : 0, job_id: modelState === 'downloading' ? DOWNLOAD_ID : null, download_error: '' });
    const refreshJobs = () => page.evaluate(() => window.webui.jobs.refresh());

    async function endJob(state, fields) {
      Object.assign(jobs[0], { state: state, finished_ms: Date.now() }, fields);
      await refreshJobs();
    }

    async function finishSearch() {
      const request = requests[requests.length - 1];
      const id = '20260102-030405-' + String(outputs.length + 100);
      tables['/api/test-tables/' + id] = { version: 1, name: request.name, question: request.question, columns: request.columns,
        column: request.column, hits: scores.map(([row, score, passage]) => ({ row: row, cells: request.rows[row], score: score, passage: passage })) };
      outputs.unshift({ id: id, kind: 'text_search', url: '/api/test-tables/' + id, created_ms: Date.now(), bytes: 1,
        settings: { question: request.question, source: { kind: 'upload', name: request.name } },
        info: { row_count: request.rows.length, searched_count: request.rows.length, hit_count: scores.length, preview: request.question } });
      await endJob('done', { result: { output: outputs[0] } });
      await waitState('ready');
      await page.waitForFunction((question) => document.getElementById('search-texts-asked').textContent === question &&
        !document.getElementById('search-texts-save').disabled, request.question);
    }

    const answer = (path, reply) => page.route((url) => url.pathname === path, async (route) =>
      route.fulfill({ json: Object.assign({ now_ms: Date.now() }, await reply(route)) }));
    await answer('/api/jobs', () => ({ jobs: jobs }));
    await answer('/api/outputs/text_search', () => ({ outputs: outputs, max_kept: 200, kept_by_user_max: 100 }));
    await page.route('**/api/test-tables/*', (route) => route.fulfill({ json: tables[new URL(route.request().url()).pathname] }));
    await answer('/api/checkpoint-states', async (route) => {
      const reply = await (await route.fetch()).json();
      reply.checkpoints = modelState === 'missing' ? [] : [stateFields()];
      return reply;
    });
    const checkpointReply = async (route) => {
      const reply = await (await page.request.get(new URL('/api/checkpoints/' + MODEL, route.request().url()).href)).json();
      return { checkpoint: Object.assign(reply.checkpoint, stateFields()) };
    };
    await answer('/api/checkpoints/' + MODEL, checkpointReply);
    await answer('/api/checkpoints/' + MODEL + '/download', async (route) => {
      modelState = 'downloading';
      jobs.unshift(jobOf(DOWNLOAD_ID, 'download', { lane: 'download', fraction: 0.25 }));
      return Object.assign(await checkpointReply(route), { job: jobs[0] });
    });
    await page.route((url) => url.pathname === '/api/search-texts', async (route) => {
      if (route.request().method() === 'GET') {
        return route.continue();
      }
      requests.push(route.request().postDataJSON());
      jobs.unshift(jobOf(DOWNLOAD_ID + requests.length, 'text_search',
        { result: { stage: 'loading', checkpoint: { id: MODEL, name: 'MiniLM' } } }));
      return route.fulfill({ json: { now_ms: Date.now(), job: jobs[0] } });
    });
    await page.route('**/api/jobs/*/cancel', async (route) => {
      Object.assign(jobs[0], { state: 'cancelled', cancel_requested: true, finished_ms: Date.now() });
      await route.fulfill({ json: { now_ms: Date.now(), job: jobs[0] } });
    });

    // ------------------------------------------------ the download

    await page.goto(new URL('#home', process.argv[2]).href);
    const tile = page.locator('#home-tile-search-texts');
    await page.waitForFunction(() => document.getElementById('home-tile-search-texts').dataset.state === 'missing');
    await tile.click();
    await page.locator('#screen-nav a[aria-current="page"]', { hasText: 'Search' }).waitFor();
    await waitState('missing');
    assert.strictEqual(await el('question').getAttribute('placeholder'), PLACEHOLDER);
    await waitText('submit-reason', 'Type a question first.');
    await el('question').fill(PLACEHOLDER);
    await el('input').fill('Great colours.');
    await waitText('submit-reason', 'Download the model first.');
    // The list of jobs is drawn again while the panel shows.
    await refreshJobs();
    assert(await el('checkpoint-panel').isVisible());
    await el('checkpoint-panel').getByRole('button', { name: /^Download all-MiniLM-L6-v2/ }).click();
    await waitState('downloading');
    await waitText('submit-reason', 'Search turns on when the download finishes.');
    modelState = 'on_disk';
    await endJob('done');
    await waitState('ready');
    await page.waitForFunction(() => !document.getElementById('search-texts-submit').disabled);
    assert(await el('checkpoint-panel').isHidden());
    console.log('download: ok');

    // ------------------------------------------------ a typed list

    await el('input').fill('');
    await waitText('submit-reason', 'Enter the texts first.');
    await el('question').fill('x'.repeat(301));
    await waitText('submit-reason', 'The question is longer than 300 characters. Shorten it.');
    await el('question').fill('  Is it <i>late</i>?  ');
    await el('input').fill('Great colours.\n\n<b>The parcel</b> came late.\n=1+1');
    scores = [[1, 0.335, '<b>The parcel</b> came late.'], [0, 0.004, 'Great colours.'], [2, -0.2, '=1+1']];
    await el('question').press('Enter');
    await waitState('generating');
    await waitText('progress-text', 'Loading MiniLM');
    assert.deepStrictEqual(requests[0], { model: MODEL, question: 'Is it <i>late</i>?', name: '', columns: ['Text'], column: 0,
      rows: [['Great colours.'], ['<b>The parcel</b> came late.'], ['=1+1']] });
    Object.assign(jobs[0], { result: Object.assign({}, jobs[0].result, { stage: 'generating' }), detail: 'Passage 2 of 3', step: 2, step_count: 3 });
    await refreshJobs();
    await waitText('progress-text', 'Passage 2 of 3');
    // A reload in the middle of the search finds the running job again, not the download panel.
    await page.reload();
    await waitState('generating');
    await waitText('progress-text', 'Passage 2 of 3');
    assert(await el('stop').isVisible());
    assert(await el('checkpoint-panel').isHidden());
    await finishSearch();
    const hits = () => page.locator(PREFIX + 'rows li').evaluateAll((items) => items.map((item) => [item.querySelector('.search-texts-rank').textContent]
      .concat(Array.from(item.querySelectorAll('p')).map((line) => line.textContent))));
    assert.deepStrictEqual(await hits(), [['1', '<b>The parcel</b> came late.', 'Score 34 · Row 2'], ['2', 'Great colours.', 'Score 0 · Row 1'],
      ['3', '=1+1', 'Score 0 · Row 3']]);
    assert.strictEqual(await textOf('asked'), 'Is it <i>late</i>?');
    assert.strictEqual(await textOf('result-detail'), '3 texts');

    async function savedCsv() {
      const [download] = await Promise.all([page.waitForEvent('download'), el('save').click()]);
      return { name: download.suggestedFilename(), text: fs.readFileSync(await download.path(), 'utf8') };
    }
    assert.deepStrictEqual(await savedCsv(), { name: 'search-results.csv', text: '\uFEFF"Rank","Score","Text","Closest passage"\r\n' +
      '1,34,"<b>The parcel</b> came late.","<b>The parcel</b> came late."\r\n2,0,"Great colours.","Great colours."\r\n3,0,"\'=1+1","\'=1+1"\r\n' });
    console.log('typed list: ok');

    // ------------------------------------------------ a CSV file, a second question and a text file

    await page.setInputFiles(PREFIX + 'file', fileOf('reviews.csv', 'Id,Review,Rank\r\n007,Great colours and a long text.,a\r\n8,,b\r\n9,The parcel came three days late.,c\r\n'));
    await waitText('file-name', 'reviews.csv');
    assert.strictEqual(await textOf('file-note'), '1 row without a text is not searched; it stays in the saved file.');
    await el('question').fill('Which parcel was late?');
    scores = [[2, 0.61, 'The parcel came three days late.']];
    await el('submit').click();
    await waitState('generating');
    assert.deepStrictEqual([requests[1].columns, requests[1].column, requests[1].rows.length], [['Id', 'Review', 'Rank'], 1, 3]);
    await finishSearch();
    assert.deepStrictEqual(await hits(), [['1', 'The parcel came three days late.', 'Score 61 · Row 3', 'Id: 9 · Rank: c']]);
    assert.strictEqual(await textOf('result-detail'), 'the best 1 of 3 texts · reviews.csv');
    assert(await el('question').isEditable());
    await el('question').fill('What about colours?');
    scores = [[0, 0.5, 'Great colours and a long text.'], [2, 0.1, 'The parcel came three days late.']];
    await el('submit').click();
    await waitState('generating');
    assert.deepStrictEqual(requests[2], Object.assign({}, requests[1], { question: 'What about colours?' }));
    await finishSearch();
    const rows = '1,50,007,"Great colours and a long text.","a","Great colours and a long text."\r\n' +
      '2,10,9,"The parcel came three days late.","c","The parcel came three days late."\r\n';
    assert.deepStrictEqual(await savedCsv(), { name: 'reviews-search.csv', text: '\uFEFF"Rank (2)","Score","Id","Review","Rank","Closest passage"\r\n' + rows });
    await page.setInputFiles(PREFIX + 'file', fileOf('notes.txt', 'First line\nSecond line\n'));
    await waitText('file-name', 'notes.txt');
    await el('submit').click();
    await waitState('generating');
    assert.deepStrictEqual([requests[3].name, requests[3].rows], ['notes.txt', [['First line'], ['Second line']]]);
    console.log('files and a second question: ok');

    // ------------------------------------------------ Stop, a failure and a model that goes away

    await el('stop').click();
    await waitState('ready');
    await waitText('stopped', 'Stopped. Nothing was kept.');
    await el('submit').click();
    await waitState('generating');
    await endJob('failed', { error: 'There is not enough memory.' });
    await waitText('error-text', 'The texts were not searched. There is not enough memory.');
    modelState = 'missing';
    await page.evaluate(() => window.webui.checkpoints.fetch());
    await waitState('missing');
    await refreshJobs();
    await waitState('missing');
    assert(await el('result-body').isVisible(), 'the results stay without a model');
    modelState = 'on_disk';
    await page.evaluate(() => window.webui.checkpoints.fetch());
    await waitState('ready');
    console.log('Stop and failures: ok');

    // ------------------------------------------------ Results and "Use in…"

    await page.goto(new URL('#results/text_search', process.argv[2]).href);
    await page.locator('#results-days a[href^="#search-texts/"]').nth(2).click();
    await waitText('asked', 'Is it <i>late</i>?');
    assert.strictEqual(await textOf('result-heading'), 'Results from before');
    await el('saved').selectOption({ index: 0 });
    await waitText('asked', 'What about colours?');
    await page.setViewportSize({ width: 400, height: 900 });
    assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits 400 px');
    await page.setViewportSize({ width: 1280, height: 1000 });
    await el('use-in').click();
    await page.locator('#screen-search-texts .dropdown-menu.show [data-use-in="sort-texts"]').click();
    await page.locator('#sort-texts-heading').waitFor();
    await page.waitForFunction(() => document.getElementById('sort-texts-file-name').textContent === 'reviews-search');
    assert.deepStrictEqual(await page.locator('#sort-texts-preview li').allTextContents(),
      ['Great colours and a long text.', 'The parcel came three days late.']);
    console.log('Results and "Use in…": ok');
    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
