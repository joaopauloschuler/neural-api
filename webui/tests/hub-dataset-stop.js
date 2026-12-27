/*
 * hub-dataset-stop.js -- checks in a browser what the download dialog of a Hugging Face image dataset shows after a stop or a
 * failure: pictures kept, kept after an error, deleted; Open the dataset, closing the dialog, and the address in Activity.
 * Hugging Face and the job are faked. Run: node webui/tests/hub-dataset-stop.js http://127.0.0.1:PORT/ [FOLDER]
 * (a server of its own with a throwaway --data-dir; FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const path = require('path');
const { chromium } = require('playwright');

const REPO = 'uoft-cs/cifar10';
const DATASET_ID = '20260101-000000-001';
const NOTE = '#download-image-dataset-hub-note';
const CHANGED = REPO + ' changed on Hugging Face since the look-up; look it up again.';
const DELETED = 'Stopped; the 3 pictures saved so far were deleted: a dataset needs 2 classes with 2 or more pictures.';
const STOPPED_RESULT = {
  kept: true, stopped: true, error_code: null, summary: 'Stopped; kept 412 of 2,000 pictures.', pictures_kept: 412,
  missing_classes: Array.from({ length: 20 }, (_, index) => ({ name: index ? 'class ' + index : '<b>frog</b>', pictures: 0 })),
  missing_class_count: 1023, incomplete_classes: [{ name: 'ship', kept: 12, planned: 1200 }, { name: 'truck', kept: 2, planned: 200 }],
  incomplete_class_count: 2, held_out_complete: false
};
const FAILED_RESULT = {
  kept: true, stopped: false, error_code: 'dataset_changed', summary: CHANGED + ' Kept 5 of 7 pictures.', pictures_kept: 5,
  missing_classes: [], missing_class_count: 0, incomplete_classes: [], incomplete_class_count: 0, held_out_complete: true
};

const FACTS = {
  dataset: REPO, revision: 'a'.repeat(40), licence_tag: null, licence: 'Licence on Hugging Face: unknown.', configs: ['default'],
  config: 'default', image_column: 'img', parts: { training: 'train', held_out: 'test' },
  columns: [{ name: 'label', category_count: 2, categories: [{ name: 'ship', training: 1000, held_out: 200 },
    { name: 'truck', training: 1000, held_out: 200 }], training_pictures: 2000, held_out_pictures: 400 }],
  column: 'label', choices: [], suggested_name: 'cifar10', defaults: { training_per_category: 500, held_out_per_category: 100 },
  pictures_max: 120000, rows_per_page: 100, seconds_per_picture: 0.01, seconds_per_rows_page: 0.8, seconds_per_filter_page: 5
};
const STORED = {
  id: DATASET_ID, name: 'cifar10', state: 'ready', source: { kind: 'huggingface', address: REPO }, added_ms: 1, finished_ms: 2,
  category_count: 2, picture_count: 412, external: false, stored_bytes: 1000, in_use: false, revision: 0, split_seed: 1, left_out: [],
  resolution: { kind: 'uniform', width: 32, height: 32, min_width: 32, max_width: 32, min_height: 32, max_height: 32, landscape: 0, portrait: 0, square: 412 }
};

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    let job = null;
    let isStored = false;
    let endOnStop = null;
    const end = (state, error, result) => {
      isStored = Boolean(result.kept);
      job = { ...job, state, error, finished_ms: Date.now(), result: { ...job.result, ...result } };
    };
    const reply = (body) => ({ json: { now_ms: Date.now(), ...body } });
    await page.route('**/api/hub-datasets/look-up', (route) => route.fulfill(reply({ dataset: FACTS })));
    await page.route('**/api/hub-datasets/download', (route) => {
      job = { id: (job ? job.id : 500) + 1, kind: 'dataset_download', lane: 'download', title: 'Download cifar10', state: 'running', step: 3,
        step_count: 1200, detail: 'Saving picture 3 of 1200', error: '', cancel_requested: false, queue_position: 0, fraction: 0.01, phases: [],
        created_ms: Date.now(), started_ms: Date.now(), finished_ms: null, bytes_done: null, bytes_total: null, bytes_per_second: null, eta_seconds: null,
        result: { source: { dataset: REPO, config: 'default', column: 'label', revision: FACTS.revision }, dataset: { id: DATASET_ID, name: 'cifar10' } } };
      return route.fulfill(reply({ job }));
    });
    await page.route('**/api/jobs', (route) => route.fulfill(reply({ jobs: job ? [job] : [] })));
    await page.route('**/api/jobs/*', (route) => route.fulfill(reply({ job })));
    await page.route('**/api/jobs/*/cancel', (route) => {
      end('cancelled', '', endOnStop);
      return route.fulfill(reply({ job }));
    });
    await page.route('**/api/datasets', async (route) => {
      const response = await route.fetch();
      const body = await response.json();
      await route.fulfill({ response, json: { ...body, datasets: isStored ? [STORED] : [] } });
    });

    const dialog = page.locator('#download-image-dataset');
    const part = (name) => page.locator('#download-image-dataset-hub-' + name);
    const row = page.locator(`[data-dataset-id="${DATASET_ID}"]`);
    const screenshot = async (name) => {
      if (process.argv[3]) {
        await page.screenshot({ path: path.join(process.argv[3], name + '.png') });
      }
    };
    const details = () => page.locator('#download-image-dataset-hub-kept-details li').allTextContents();
    async function openDialog() {
      await page.locator('[data-dataset-id="cifar10"]').getByRole('button', { name: 'Download…' }).click();
      await part('download').waitFor();
    }
    async function startDownload() {
      await part('download').click();
      await part('stop').waitFor();
      assert.match(await dialog.textContent(), /Stop keeps the pictures saved so far if at least 2 classes have 2 or more\./);
    }
    async function waitFocus(selector) {
      await page.waitForFunction((wanted) => document.activeElement.matches(wanted), selector, { timeout: 5000 });
    }

    await page.goto(new URL('#datasets', process.argv[2]).href);

    // Stopped with too few pictures: deleted, nothing to open.
    await openDialog();
    await startDownload();
    endOnStop = { kept: false, stopped: true, error_code: null, summary: DELETED };
    await part('stop').click();
    await page.locator(NOTE).waitFor();
    assert.strictEqual((await part('note-text').textContent()), DELETED);
    assert.strictEqual(await part('open').isVisible(), false);
    assert.deepStrictEqual(await details(), []);
    await waitFocus('#download-image-dataset-hub-download');

    // Stopped and kept: what is missing, names as text, and Open the dataset.
    await startDownload();
    endOnStop = STOPPED_RESULT;
    await part('stop').click();
    await part('open').waitFor();
    assert.strictEqual(await part('note-text').textContent(), STOPPED_RESULT.summary);
    const lines = await details();
    assert.strictEqual(lines.length, 3);
    assert.match(lines[0], /^Missing classes: <b>frog<\/b>, class 1, .*, class 19 and 1,003 more\.$/);
    assert.strictEqual(lines[1], 'Classes with fewer pictures than planned: ship (12 of 1,200), truck (2 of 200).');
    assert.match(lines[2], /^Not all test pictures arrived\./);
    assert.strictEqual(await part('error').isVisible(), false);
    await waitFocus('#download-image-dataset-hub-open');
    await screenshot('stopped-kept');
    assert.strictEqual(await page.evaluate((shown) => window.webui.jobScreenHash(shown), job), '#datasets/image/' + DATASET_ID);
    await part('open').click();
    await dialog.waitFor({ state: 'hidden' });
    await waitFocus(`[data-dataset-id="${DATASET_ID}"]`);

    // Failed and kept: the error stays, Download waits for a new look-up; closing the dialog shows the dataset too.
    await openDialog();
    await startDownload();
    end('failed', CHANGED, FAILED_RESULT);
    await part('open').waitFor();
    await page.waitForFunction((text) => document.querySelector('#download-image-dataset-hub-error-text').textContent === text, FAILED_RESULT.summary);
    assert.strictEqual(await part('note-text').textContent(), 'The dataset "cifar10" holds the pictures saved before the error.');
    assert.deepStrictEqual(await details(), []);
    assert.strictEqual(await part('download').isDisabled(), true);
    assert.strictEqual(await part('look-up').isVisible(), true);
    await screenshot('failed-kept');
    await dialog.locator('.btn-close').click();
    await dialog.waitFor({ state: 'hidden' });
    await waitFocus(`[data-dataset-id="${DATASET_ID}"]`);

    // Failed without a picture: only the error.
    await openDialog();
    await startDownload();
    end('failed', 'No contact.', { kept: false, stopped: false, error_code: 'hub_error', summary: 'No contact.' });
    await page.waitForFunction(() => document.querySelector('#download-image-dataset-hub-error-text').textContent === 'No contact.');
    assert.strictEqual(await page.locator(NOTE).isVisible(), false);
    assert.strictEqual(await page.evaluate((shown) => window.webui.jobScreenHash(shown), job), '#datasets/image');
    await row.waitFor({ state: 'detached' });

    assert.deepStrictEqual(pageErrors, []);
    console.log('hub-dataset-stop: OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
