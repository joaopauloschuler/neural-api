/*
 * moving-photo.js -- checks the Moving 3D Photo screen in a browser: Home, the settings of the request, the result, the still
 * picture, reduced motion, "Change movement", "Use in…" from a Blur result, Results, a reload, Stop, a small picture, and the
 * download panel beside that of Blur Background. Run:
 * node webui/tests/moving-photo.js http://127.0.0.1:PORT/ http://127.0.0.1:PORT2/ [FOLDER]
 * Both servers need a throwaway --data-dir. The first one runs with --test-step-delay 100 and NEURAL_API_HUB_CACHE=<folder
 * filled by tiny-depth-model.js>, the second one with an empty folder there. FOLDER gets screenshots.
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const [, , ADDRESS, ADDRESS_WITHOUT_MODEL, SHOT_FOLDER] = process.argv;
const PHOTO = path.join(__dirname, '..', '..', 'docs', 'park.jpg');
const DEFAULTS = { movement: 'side', strength: 50, still: 'middle', side_max: 480 };

(async () => {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 1100 }, colorScheme: 'light' });
    const page = await context.newPage();
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const requests = [];
    page.on('request', (request) => {
      if (request.method() === 'POST' && /\/api\/(moving-photo|blur)/.test(request.url())) {
        requests.push({ path: new URL(request.url()).pathname, body: request.postDataJSON() });
      }
    });
    const el = (id) => page.locator('#moving-photo-' + id);
    const waitScreen = (state, screen = 'moving-photo') => page.waitForFunction(([name, wanted]) =>
      document.getElementById('screen-' + name).dataset.screenState === wanted, [screen, state], { timeout: 30000 });
    const waitReady = (prefix = 'moving-photo') => page.waitForFunction((id) => !document.getElementById(id).disabled, prefix + '-submit',
      { timeout: 15000 });
    const waitAnnounced = (text) => page.waitForFunction((wanted) => Array.from(document.querySelectorAll('[aria-live], [role="status"]'))
      .some((region) => region.textContent.includes(wanted)), text, { timeout: 5000 });
    const focusedId = () => page.evaluate(() => document.activeElement.id);
    const imageSource = () => el('result-image').getAttribute('src');
    const hrefOf = (prefix) => page.locator('#' + prefix + '-download').getAttribute('href');
    const open = (hash, address = ADDRESS) => page.goto(new URL(hash, address).href);
    const setTheme = (name) => page.evaluate((value) => document.documentElement.setAttribute('data-bs-theme', value), name);
    const screenshot = async (name) => {
      if (SHOT_FOLDER) {
        await page.waitForTimeout(300);
        await page.screenshot({ path: path.join(SHOT_FOLDER, name + '.png') });
      }
    };

    // Runs press() and waits for the result it makes; returns the request.
    async function make(press, prefix = 'moving-photo') {
      const before = await hrefOf(prefix);
      const requestCount = requests.length;
      await press();
      await page.waitForFunction(([name, href]) => {
        const state = document.getElementById('screen-' + name).dataset.screenState;
        return state === 'failed' || (state !== 'generating' && state !== 'loading' &&
          document.getElementById(name + '-download').getAttribute('href') !== href);
      }, [prefix, before], { timeout: 45000 });
      assert.strictEqual(await page.locator('#' + prefix + '-error-text').textContent(), '');
      assert.strictEqual(requests.length, requestCount + 1);
      return requests[requestCount];
    }

    function settingsOf(body) {
      return { movement: body.movement, strength: body.strength, still: body.still, side_max: body.side_max };
    }

    // From Home, with the first settings.
    await open('#home');
    await page.waitForFunction(() => document.getElementById('home-tile-moving-photo').dataset.state === 'ready');
    await page.setInputFiles('#home-file-input', PHOTO);
    await page.locator('#home-file [data-file-target="moving-photo"]').click();
    await waitReady();
    assert.match(page.url(), /#moving-photo$/);
    await screenshot('chosen');
    let isFrameShown = false;
    const first = await make(async () => {
      await el('submit').click();
      await page.waitForFunction(() => /^Frame \d+ of 30$/.test(document.getElementById('moving-photo-progress-text').textContent), null,
        { timeout: 30000 });
      await page.waitForFunction(() => /Frame \d+ of 30/.test(document.getElementById('job-indicator').getAttribute('aria-label')), null,
        { timeout: 10000 });
      isFrameShown = true;
    });
    assert(isFrameShown);
    assert.strictEqual(first.path, '/api/moving-photo');
    assert.deepStrictEqual(settingsOf(first.body), DEFAULTS);
    assert.strictEqual(await focusedId(), 'moving-photo-download');
    const [download] = await Promise.all([page.waitForEvent('download'), el('download').click()]);
    assert.strictEqual(download.suggestedFilename(), 'park-moving.gif');
    assert.strictEqual(fs.readFileSync(await download.path()).toString('latin1', 0, 6), 'GIF89a');
    assert.match(await el('result-detail').textContent(), /^480 × \d+ · took /);
    assert.strictEqual(await page.locator('#screen-moving-photo [id$="-use-in"], #screen-moving-photo [id$="-save-jpeg"]').count(), 0);
    const firstGif = await hrefOf('moving-photo');
    console.log('result: OK');

    // The still picture has the size of the GIF.
    assert.strictEqual(await imageSource(), firstGif);
    const box = await el('result-image').boundingBox();
    await el('motion').click();
    assert.match(await imageSource(), /\.poster\.png$/);
    assert.strictEqual((await el('motion').innerText()).trim(), 'Play');
    assert.strictEqual(await el('result-image').evaluate((image) => image.decode().then(() => image.naturalWidth)), 480);
    assert.deepStrictEqual(await el('result-image').boundingBox(), box);
    await el('motion').click();
    assert.strictEqual(await imageSource(), firstGif);
    await screenshot('result');

    // Other settings, all in the request and kept over a reload.
    const wanted = { movement: 'circle', strength: 80, still: 'far', side_max: 320 };
    await el('movement-circle').check();
    await el('strength').fill('80');
    assert.strictEqual(await el('strength-value').textContent(), '80');
    await el('still').selectOption('far');
    await el('size').selectOption('320');
    assert.deepStrictEqual(settingsOf((await make(() => el('submit').click())).body), wanted);
    assert.match(await el('result-detail').textContent(), /^320 × /);
    await page.reload();
    await page.waitForFunction(() => document.getElementById('moving-photo-strength').value === '80');
    assert(await el('movement-circle').isChecked());
    assert.deepStrictEqual([await el('still').inputValue(), await el('size').inputValue()], ['far', '320']);
    console.log('settings: OK');

    // "Change movement" starts from the settings of the result; Cancel changes nothing.
    const secondGif = await hrefOf('moving-photo');
    await el('change-open').click();
    assert.strictEqual(await focusedId(), 'moving-photo-change-movement-circle');
    assert.deepStrictEqual([await el('change-strength').inputValue(), await el('change-still').inputValue(), await el('change-size').inputValue()],
      ['80', 'far', '320']);
    await screenshot('change');
    await el('change-cancel').click();
    assert(!await el('change').isVisible());
    assert.strictEqual(await focusedId(), 'moving-photo-change-open');
    await el('change-open').click();
    await el('change-movement-side').check();
    await el('change-still').selectOption('near');
    const changed = await make(() => el('change-apply').click());
    assert.strictEqual(changed.path, '/api/moving-photo/adjust');
    assert.deepStrictEqual(changed.body, Object.assign({ id: /([^/]+)\.gif$/.exec(secondGif)[1] }, wanted, { movement: 'side', still: 'near' }));
    assert(!await el('change').isVisible());
    assert.strictEqual(await page.locator('#moving-photo-gallery [data-image-id]').count(), 3, 'the first results stay');
    assert(await el('movement-circle').isChecked(), 'the form keeps its own settings');
    const card = page.locator('#moving-photo-gallery [data-image-id]').first();
    assert.match(await card.locator('[data-field="thumbnail"]').getAttribute('src'), /\.poster\.png$/);
    assert.strictEqual(await card.locator('[data-action="download"]').getAttribute('aria-label'), 'Save GIF');
    assert.strictEqual(await card.locator('[data-action="enlarge"], [data-action="cutout"], [data-action="edit"]').count(), 0);
    console.log('Change movement: OK');

    // Blur Background, its "Change blur", and "Use in…" on its result.
    await open('#blur');
    await page.setInputFiles('#blur-file', PHOTO);
    await waitReady('blur');
    await make(() => page.locator('#blur-submit').click(), 'blur');
    await page.locator('#blur-change-open').click();
    assert.strictEqual(await focusedId(), 'blur-change-focus-pad');
    assert.strictEqual(await page.locator('#blur-compare').getAttribute('data-picking'), 'on');
    await page.keyboard.press('ArrowLeft');
    await page.locator('#blur-change-cancel').click();
    assert.strictEqual(await focusedId(), 'blur-change-open');
    await page.locator('#blur-change-open').click();
    await page.keyboard.press('ArrowLeft');
    const blurChange = await make(() => page.locator('#blur-change-apply').click(), 'blur');
    assert.strictEqual(blurChange.path, '/api/blur/adjust');
    assert.deepStrictEqual(blurChange.body.focus, { x: 0.5, y: 0.5 });
    assert.strictEqual(await page.locator('#blur-compare').getAttribute('data-picking'), 'off');
    assert(!await page.locator('#blur-change').isVisible());
    await page.locator('#blur-use-in').click();
    assert.deepStrictEqual((await page.locator('#blur-result .dropdown-item').allInnerTexts()).map((text) => text.trim()),
      ['Moving 3D Photo', 'Erase', 'Find Objects', 'Colorize', 'Describe Pictures']);
    const requestCount = requests.length;
    await page.locator('#blur-result [data-use-in="moving-photo"]').click();
    await waitAnnounced('Press Make moving photo.');
    assert.match(page.url(), /#moving-photo$/);
    await waitReady();
    assert.strictEqual(requests.length, requestCount, 'nothing starts');
    assert.strictEqual((await make(() => el('submit').click())).body.output.kind, 'blur');
    assert.strictEqual(await el('result-name').textContent(), 'From Blur Background');
    assert.match(await el('download').getAttribute('download'), /^moving-.+\.gif$/);
    console.log('Blur Background and Use in…: OK');

    // Stop keeps nothing.
    const beforeStop = await hrefOf('moving-photo');
    await el('submit').click();
    await page.waitForFunction(() => /^Frame /.test(document.getElementById('moving-photo-progress-text').textContent), null, { timeout: 30000 });
    assert(Number(await el('progress-bar').getAttribute('aria-valuenow')) < 50, 'the bar counts the frames');
    await screenshot('progress');
    await el('stop').click();
    await waitScreen('ready');
    assert.strictEqual(await hrefOf('moving-photo'), beforeStop);

    // A picture that is too small.
    const small = await page.evaluate(() => {
      const canvas = Object.assign(document.createElement('canvas'), { width: 40, height: 40 });
      canvas.getContext('2d').fillRect(0, 0, 20, 40);
      return canvas.toDataURL('image/png').split(',')[1];
    });
    await page.setInputFiles('#moving-photo-file', { name: 'small.png', mimeType: 'image/png', buffer: Buffer.from(small, 'base64') });
    await waitReady();
    await el('submit').click();
    await waitScreen('failed');
    assert.strictEqual(await el('error-title').textContent(), 'The moving photo was not made.');
    assert.match(await el('error-text').textContent(), /too small.*at least 64 pixels/);
    console.log('Stop and a small picture: OK');

    // Results opens the result; with reduced motion the still picture shows first.
    await open('#results/moving_photo');
    const id = /([^/]+)\.gif$/.exec(firstGif)[1];
    const link = page.locator(`#results-days a[href="#moving-photo/${id}"]`);
    await link.waitFor();
    assert.match(await link.locator('img').getAttribute('src'), /\.poster\.png$/);
    await link.click();
    await page.waitForFunction((url) => document.getElementById('moving-photo-result-image').getAttribute('src') === url, firstGif);
    assert.strictEqual(await el('result-name').textContent(), 'park.jpg');
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const gifReads = [];
    page.on('request', (request) => { if (/\.gif$/.test(request.url())) { gifReads.push(request.url()); } });
    await page.reload();
    await page.waitForFunction(() => /\.poster\.png$/.test(document.getElementById('moving-photo-result-image').getAttribute('src') || ''));
    assert.strictEqual((await el('motion').innerText()).trim(), 'Play');
    assert.deepStrictEqual(gifReads, [], 'the still needs no GIF');
    await page.emulateMedia({ reducedMotion: 'no-preference' });
    console.log('Results and reduced motion: OK');

    // How it looks.
    await page.setInputFiles('#moving-photo-file', PHOTO);
    await waitReady();
    await el('change-open').click();
    for (const [name, width, height] of [['wide', 1280, 1100], ['narrow', 400, 844]]) {
      await page.setViewportSize({ width: width, height: height });
      for (const colours of ['light', 'dark']) {
        await setTheme(colours);
        await page.evaluate(() => { document.getElementById('app-main').scrollTop = 0; });
        assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits ' + width + ' px');
        await screenshot(name + '-' + colours);
        if (width === 400) {
          await el('strength').evaluate((control) => control.scrollIntoView());
          await screenshot(name + '-settings-' + colours);
          await el('result').evaluate((panel) => panel.scrollIntoView());
          await screenshot(name + '-result-' + colours);
          await el('change-apply').evaluate((control) => control.scrollIntoView());
          await screenshot(name + '-actions-' + colours);
        }
      }
    }
    await page.setViewportSize({ width: 1280, height: 1100 });
    await open('#home');
    await page.locator('#home-tile-moving-photo').evaluate((tile) => tile.scrollIntoView({ block: 'center' }));
    await screenshot('home');

    // Without the model both screens offer the same download.
    await open('#blur', ADDRESS_WITHOUT_MODEL);
    await waitScreen('missing', 'blur');
    await waitScreen('missing');
    const panelTitle = (prefix) => page.locator(`#${prefix}-checkpoint-panel [data-field="missing-title"]`).textContent();
    assert.strictEqual(await panelTitle('blur'), 'Blur Background needs a model');
    assert.strictEqual(await panelTitle('moving-photo'), 'Moving 3D Photo needs a model');
    const modelIds = await page.locator('#blur-checkpoint-panel [data-checkpoint-id], #moving-photo-checkpoint-panel [data-checkpoint-id]')
      .evaluateAll((panels) => panels.map((panel) => panel.dataset.checkpointId));
    assert.strictEqual(modelIds.length, 2);
    assert.strictEqual(modelIds[0], modelIds[1]);
    assert(await page.locator('#blur-checkpoint-panel [data-action="download"]').isVisible());
    await open('#moving-photo', ADDRESS_WITHOUT_MODEL);
    assert(await page.locator('#moving-photo-checkpoint-panel [data-action="download"]').isVisible());
    assert.strictEqual(await el('submit-reason').textContent(), 'Download the model first.');
    await screenshot('missing');
    console.log('without the model: OK');

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
