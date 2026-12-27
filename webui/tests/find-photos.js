/*
 * find-photos.js -- checks the Find Photos by Words screen in a browser without a model: the test answers for the model list, the
 * jobs and the saved results. The download panel, the submit reasons, what is sent, a second question, a broken file, 501 photos,
 * Stop, a failed search, a reload, the saved CSV file and Results. Run:
 * node webui/tests/find-photos.js http://127.0.0.1:PORT/ (a server of its own with a throwaway --data-dir)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const PREFIX = '#find-photos-';
const MODEL = 'clip-vit-base-patch32';
const DOWNLOAD_ID = 1000;
const PHOTOS = ['park.jpg', 'art2.jpg', 'art1.png'].map((name) => path.join(__dirname, '..', '..', 'docs', name));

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
      document.getElementById('screen-find-photos').dataset.screenState === wanted, state, { timeout: 10000 });
    const names = () => page.locator(PREFIX + 'rows .similar-photos-name').allTextContents();

    // ------------------------------------------------ the server's side

    let modelState = 'missing';   // or 'downloading', 'on_disk'
    const jobs = [];
    const outputs = [];
    const tables = {};
    const requests = [];
    const jobOf = (id, kind, fields) => Object.assign({ id: id, kind: kind, lane: 'compute', title: kind, state: 'running', fraction: null,
      step: 0, step_count: 0, detail: '', phases: [], error: '', cancel_requested: false, queue_position: 0, eta_seconds: null,
      bytes_done: null, bytes_total: null, created_ms: Date.now(), started_ms: Date.now(), finished_ms: null, result: {} }, fields);
    const stateFields = () => ({ id: MODEL, state: modelState, disk_state: modelState === 'on_disk' ? 'on_disk' : 'missing',
      bytes_on_disk: modelState === 'on_disk' ? 606638558 : 0, job_id: modelState === 'downloading' ? DOWNLOAD_ID : null, download_error: '' });
    const refreshJobs = () => page.evaluate(() => window.webui.jobs.refresh());

    async function endJob(state, fields) {
      Object.assign(jobs[0], { state: state, finished_ms: Date.now() }, fields);
      await refreshJobs();
    }

    // order: the positions of the found photos, the best first.
    async function finishSearch(order) {
      const request = requests[requests.length - 1];
      const id = '20260102-030405-' + String(outputs.length + 100);
      tables['/api/test-tables/' + id] = { version: 1, name: request.name, words: request.words, picture_count: request.pictures.length,
        hits: order.map((picturePos, hitPos) => {
          const { jpeg, ...facts } = request.pictures[picturePos];
          return Object.assign({ picture: picturePos, score: 0.31214 - hitPos / 100, thumbnail: jpeg }, facts);
        }) };
      outputs.unshift({ id: id, kind: 'photo_search', url: '/api/test-tables/' + id, created_ms: Date.now(), bytes: 1,
        settings: { words: request.words, source: { kind: 'upload', name: request.name } },
        info: { picture_count: request.pictures.length, hit_count: order.length, preview: request.words } });
      await endJob('done', { result: { output: outputs[0] } });
      await waitState('ready');
      await page.waitForFunction((words) => document.getElementById('find-photos-asked').textContent === words &&
        !document.getElementById('find-photos-save').disabled, request.words);
    }

    const answer = (address, reply) => page.route((url) => url.pathname === address, async (route) =>
      route.fulfill({ json: Object.assign({ now_ms: Date.now() }, await reply(route)) }));
    await answer('/api/jobs', () => ({ jobs: jobs }));
    await answer('/api/outputs/photo_search', () => ({ outputs: outputs, max_kept: 200, kept_by_user_max: 100 }));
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
    await page.route((url) => url.pathname === '/api/find-photos', async (route) => {
      if (route.request().method() === 'GET') {
        return route.continue();
      }
      requests.push(route.request().postDataJSON());
      jobs.unshift(jobOf(DOWNLOAD_ID + requests.length, 'photo_search',
        { result: { stage: 'loading', checkpoint: { id: MODEL, name: 'CLIP' } } }));
      return route.fulfill({ json: { now_ms: Date.now(), job: jobs[0] } });
    });
    await page.route('**/api/jobs/*/cancel', async (route) => {
      Object.assign(jobs[0], { state: 'cancelled', cancel_requested: true, finished_ms: Date.now() });
      await route.fulfill({ json: { now_ms: Date.now(), job: jobs[0] } });
    });

    // ------------------------------------------------ the download

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.waitForFunction(() => document.getElementById('home-tile-find-photos').dataset.state === 'missing');
    await page.locator('#home-tile-find-photos').click();
    await page.locator('#screen-nav a[aria-current="page"]', { hasText: 'Photos' }).waitFor();
    await waitState('missing');
    await waitText('submit-reason', 'Type what is in the photo first.');
    await el('words').fill('trees in a park');
    await waitText('submit-reason', 'Choose photos first.');
    await page.setInputFiles(PREFIX + 'file', PHOTOS);
    await waitText('file-size', '3 photos');
    await waitText('submit-reason', 'Download the model first.');
    await el('checkpoint-panel').getByRole('button', { name: /^Download CLIP/ }).click();
    await waitState('downloading');
    await waitText('submit-reason', 'Find photos turns on when the download finishes.');
    modelState = 'on_disk';
    await endJob('done');
    await waitState('ready');

    // ------------------------------------------------ the first search

    await el('words').fill('x'.repeat(201));
    await waitText('submit-reason', 'The words are longer than 200 characters. Shorten them.');
    await el('words').fill('  trees in a park ');
    await el('words').press('Enter');
    await waitState('generating');
    await waitText('progress-text', 'Loading CLIP');
    Object.assign(jobs[0], { detail: 'Photo 2 of 3', step: 2, step_count: 3, fraction: 2 / 3 });
    jobs[0].result.stage = 'generating';
    await refreshJobs();
    await waitText('progress-text', 'Photo 2 of 3');
    assert.strictEqual(requests[0].words, 'trees in a park');
    assert.deepStrictEqual(Object.keys(requests[0]).sort(), ['model', 'name', 'pictures', 'words']);
    assert.deepStrictEqual(requests[0].pictures.map((picture) => [picture.name, picture.width, picture.height, picture.bytes]),
      [['park.jpg', 941, 518], ['art2.jpg', 883, 445], ['art1.png', 488, 164]].map((facts, pos) => facts.concat(fs.statSync(PHOTOS[pos]).size)));

    // The copy is the middle square: its corners are those of the square in the photo, not of the whole photo.
    const difference = await page.evaluate(async ([jpeg, photo]) => {
      const pixels = (bitmap, left, side) => {
        const canvas = Object.assign(document.createElement('canvas'), { width: 32, height: 32 });
        canvas.getContext('2d').drawImage(bitmap, left, 0, side, side, 0, 0, 32, 32);
        return canvas.getContext('2d').getImageData(0, 0, 32, 32).data;
      };
      const bitmapOf = (base64) => createImageBitmap(new Blob([Uint8Array.from(atob(base64), (char) => char.charCodeAt(0))]));
      const [copy, whole] = [await bitmapOf(jpeg), await bitmapOf(photo)];
      const wanted = pixels(whole, (whole.width - whole.height) / 2, whole.height);
      const sum = pixels(copy, 0, copy.width).reduce((total, value, pos) => total + Math.abs(value - wanted[pos]), 0);
      return { width: copy.width, height: copy.height, mean: sum / wanted.length };
    }, [requests[0].pictures[0].jpeg, fs.readFileSync(PHOTOS[0]).toString('base64')]);
    assert(difference.width === 224 && difference.height === 224 && difference.mean < 12, JSON.stringify(difference));
    assert(requests[0].pictures.every((picture) => Buffer.from(picture.jpeg, 'base64').length <= 40960));

    await finishSearch([0, 2, 1]);
    assert.deepStrictEqual(await names(), ['park.jpg', 'art1.png', 'art2.jpg']);
    assert.deepStrictEqual(await page.locator('.find-photos-rank').allTextContents(), ['1', '2', '3']);
    assert.strictEqual(await textOf('result-heading'), 'Best matches');
    assert.strictEqual(await textOf('result-detail'), '3 photos');
    await page.waitForFunction(() => Array.from(document.querySelectorAll('#find-photos-rows img')).every((image) => image.naturalWidth === 224));

    // ------------------------------------------------ the next question: the same photos, byte for byte

    assert.strictEqual(await el('words').inputValue(), '  trees in a park ');
    await el('words').fill('a painting');
    await el('submit').click();
    await waitState('generating');
    assert.deepStrictEqual(requests[1].pictures, requests[0].pictures);
    await finishSearch([1, 2]);
    assert.strictEqual(await textOf('result-detail'), 'The 2 best of 3 photos');

    // ------------------------------------------------ Stop, and a failed search

    await el('submit').click();
    await waitState('generating');
    await el('stop').click();
    await waitText('stopped', 'Stopped. Nothing was kept.');
    await el('submit').click();
    await waitState('generating');
    await endJob('failed', { error: 'Too many words for this model. Use fewer.' });
    await waitText('error-text', 'The photos were not searched. Too many words for this model. Use fewer.');

    // ------------------------------------------------ files that are no photos, and too many

    await page.setInputFiles(PREFIX + 'file', [{ name: 'broken.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('no picture') }]);
    await waitText('file-error', '1 file could not be read and is left out: broken.jpg.');
    await waitText('submit-reason', 'Choose at least 1 photo.');
    await page.evaluate(() => {
      const files = new DataTransfer();
      for (let number = 0; number <= 500; number++) {
        files.items.add(new File(['x'], number + '.jpg', { type: 'image/jpeg' }));
      }
      const input = document.getElementById('find-photos-file');
      input.files = files.files;
      input.dispatchEvent(new Event('change'));
    });
    await waitText('submit-reason', 'Up to 500 photos at once. You chose 501.');

    // ------------------------------------------------ a reload, the saved file, and Results

    await page.goto(new URL('#find-photos/' + outputs[1].id, process.argv[2]).href);
    await page.reload();
    await waitText('asked', 'trees in a park');
    assert.deepStrictEqual(await names(), ['park.jpg', 'art1.png', 'art2.jpg']);
    const [download] = await Promise.all([page.waitForEvent('download'), el('save').click()]);
    assert.strictEqual(download.suggestedFilename(), 'found-photos.csv');
    const lines = fs.readFileSync(await download.path(), 'utf8').trimEnd().split('\r\n');
    assert.strictEqual(lines[0], '\uFEFF"Rank","File","Width","Height","Bytes","Score"');
    assert.strictEqual(lines[1], '1,"park.jpg",941,518,' + fs.statSync(PHOTOS[0]).size + ',0.3121');
    assert.strictEqual(lines.length, 4);
    await page.goto(new URL('#results/photo_search', process.argv[2]).href);
    await page.locator('#results-days a[href="#find-photos/' + outputs[0].id + '"]').click();
    await waitText('asked', 'a painting');

    assert.deepStrictEqual(pageErrors, []);
    // The page may still be asking for the model.
    await page.unrouteAll({ behavior: 'ignoreErrors' });
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
