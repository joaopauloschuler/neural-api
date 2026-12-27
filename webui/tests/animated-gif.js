/*
 * animated-gif.js -- checks the Make an Animated GIF screen in a browser: pictures dropped on Home, the order by keyboard, removing,
 * a broken file, a turned phone photo, too few and too many pictures, the settings, the frames and times of the GIF, the still
 * picture, Stop, Rename, Results, a reload and hostile names. Needs ffmpeg and ffprobe. Run:
 * node webui/tests/animated-gif.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir;
 * FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { chromium } = require('playwright');

const DOCS = path.join(__dirname, '..', '..', 'docs');
const COLOURS = { red: [255, 0, 0], lime: [0, 255, 0], blue: [0, 0, 255], yellow: [255, 255, 0], white: [255, 255, 255] };
const TURNED_NAME = 'turned <b>&photo of the long evening at the lake with everybody.jpg';

const ffmpeg = (args) => execFileSync('ffmpeg', ['-v', 'error', '-y'].concat(args));

// An upright picture, red above and blue below, stored lying on its side with the Exif orientation 6 of a phone.
function makeTurned(place) {
  const lying = path.join(place, 'lying.jpg');
  ffmpeg(['-f', 'lavfi', '-i', 'color=red:s=400x400', '-f', 'lavfi', '-i', 'color=blue:s=400x400', '-filter_complex',
    '[0][1]vstack,transpose=2', '-frames:v', '1', '-q:v', '2', lying]);
  const jpeg = fs.readFileSync(lying);
  const exif = Buffer.from('ffe1002245786966000049492a0008000000010012010300010000000600000000000000', 'hex');
  fs.writeFileSync(path.join(place, TURNED_NAME), Buffer.concat([jpeg.subarray(0, 2), exif, jpeg.subarray(2)]));
}

function makePictures(place) {
  const colour = (name, colourName, size) => ffmpeg(['-f', 'lavfi', '-i', `color=${colourName}:s=${size}`, '-frames:v', '1', path.join(place, name)]);
  colour('p1.png', 'red', '600x400');
  colour('p2.png', 'lime', '900x600');
  colour('p10.png', 'blue', '300x200');
  colour('tall.png', 'yellow', '100x400');
  makeTurned(place);
  fs.writeFileSync(path.join(place, 'broken.jpg'), 'This is no picture.');
}

// {size, count, delays in seconds, loops} of a GIF file, and the colour of its frames at points given as fractions.
function gifFacts(file) {
  const probe = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-ignore_loop', '1', '-show_frames', '-show_streams', '-of', 'json', file]));
  const stream = probe.streams[0];
  const width = stream.width;
  const height = stream.height;
  const pixels = execFileSync('ffmpeg', ['-v', 'error', '-i', file, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
    { maxBuffer: 1 << 30 });
  const colourAt = (framePos, x, y) => {
    const start = (framePos * width * height + Math.floor(y * height) * width + Math.floor(x * width)) * 3;
    const pixel = Array.from(pixels.subarray(start, start + 3));
    return Object.keys(COLOURS).find((name) => COLOURS[name].every((level, pos) => Math.abs(level - pixel[pos]) < 60)) || pixel.join();
  };
  return { size: width + 'x' + height, delays: probe.frames.map((frame) => Number(frame.duration_time)),
    isRepeated: fs.readFileSync(file).includes('NETSCAPE2.0'), colourAt: colourAt,
    centres: probe.frames.map((frame, framePos) => colourAt(framePos, 0.5, 0.5)) };
}

(async () => {
  const place = fs.mkdtempSync(path.join(os.tmpdir(), 'animated-gif-'));
  const browser = await chromium.launch();
  try {
    makePictures(place);
    const inPlace = (names) => names.map((name) => path.join(place, name));
    const context = await browser.newContext({ viewport: { width: 1280, height: 1000 } });
    const page = await context.newPage();
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    page.on('console', (message) => { if (message.type() === 'error') { pageErrors.push(message.text()); } });
    const el = (id) => page.locator('#animated-gif-' + id);
    const textOf = (id) => el(id).textContent();
    const waitText = (id, text, timeout = 15000) => page.waitForFunction(([elementId, wanted]) =>
      document.getElementById(elementId).textContent.includes(wanted), ['animated-gif-' + id, text], { timeout: timeout });
    const waitReady = () => page.waitForFunction(() => !document.getElementById('animated-gif-submit').disabled, null, { timeout: 15000 });
    const waitAnnounced = (text) => page.waitForFunction((wanted) => Array.from(document.querySelectorAll('[aria-live], [role="status"]'))
      .some((region) => region.textContent.includes(wanted)), text, { timeout: 5000 });
    const names = () => page.locator('.animated-gif-name').allTextContents();
    const rowButton = (rowPos, action) => page.locator('.animated-gif-row').nth(rowPos).locator(`[data-action="${action}"]`);
    const focusedAction = () => page.evaluate(() => [document.activeElement.dataset.action,
      Array.from(document.querySelectorAll('.animated-gif-row')).indexOf(document.activeElement.closest('.animated-gif-row'))]);
    const theme = (name) => page.evaluate((value) => document.documentElement.setAttribute('data-bs-theme', value), name);
    const screenshot = async (name) => {
      if (process.argv[3]) {
        await page.waitForTimeout(300);
        await page.screenshot({ path: path.join(process.argv[3], name + '.png') });
      }
    };
    const outputId = async () => /([^/]+)\.gif$/.exec(await el('download').getAttribute('href'))[1];
    const saved = async (click) => {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      return { name: download.suggestedFilename(), path: await download.path() };
    };

    async function make() {
      const before = await el('download').getAttribute('href');
      await el('submit').click();
      await page.waitForFunction((href) => document.getElementById('screen-animated-gif').dataset.screenState !== 'generating' &&
        (document.getElementById('animated-gif-download').getAttribute('href') !== href ||
          document.getElementById('screen-animated-gif').dataset.screenState === 'failed'), before, { timeout: 60000 });
      assert.strictEqual(await textOf('error-text'), '');
      return saved(() => el('download').click());
    }

    // Several pictures on Home, then the screen.
    await page.goto(new URL('#home', process.argv[2]).href);
    await page.setInputFiles('#home-file-input', inPlace(['p1.png', 'broken.jpg', 'p10.png', 'p2.png']));
    assert.strictEqual(await page.locator('#home-file-name').textContent(), '4 pictures');
    assert.deepStrictEqual(await page.locator('#home-file [data-file-target]:visible').allInnerTexts(), [' Animated GIF']);
    await screenshot('home');
    await page.keyboard.press('Enter');
    await waitReady();
    assert.match(page.url(), /#animated-gif$/);
    assert.deepStrictEqual(await names(), ['p1.png', 'p2.png', 'p10.png']);
    await waitText('file-error', '1 file could not be read and is left out: broken.jpg.');
    assert.strictEqual(await textOf('plan'), 'The GIF will be 480 × 320 pixels and 1.5 s long.');

    // The order by keyboard: the focus stays on the moved row.
    await rowButton(2, 'earlier').focus();
    await page.keyboard.press('Enter');
    await waitAnnounced('Picture 3 is now 2 of 3.');
    assert.deepStrictEqual(await focusedAction(), ['earlier', 1]);
    await page.keyboard.press('Enter');
    assert.deepStrictEqual(await names(), ['p10.png', 'p1.png', 'p2.png']);
    assert.deepStrictEqual(await focusedAction(), ['later', 0]);
    await page.keyboard.press('Enter');
    assert.deepStrictEqual(await names(), ['p1.png', 'p10.png', 'p2.png']);

    // A turned photo and a tall picture are shown whole, on white.
    await page.setInputFiles('#animated-gif-file', inPlace([TURNED_NAME, 'tall.png']));
    await waitText('count', '5 pictures');
    await waitReady();
    assert.deepStrictEqual((await names()).slice(3), ['tall.png', TURNED_NAME]);
    const first = await make();
    assert.strictEqual(first.name, 'p1.gif');
    const facts = gifFacts(first.path);
    assert.strictEqual(facts.size, '480x320');
    assert.deepStrictEqual(facts.centres.slice(0, 4), ['red', 'blue', 'lime', 'yellow']);
    assert.deepStrictEqual(facts.delays, [0.5, 0.5, 0.5, 0.5, 0.5]);
    assert(facts.isRepeated);
    for (const framePos of [0, 1, 2]) {
      assert.strictEqual(facts.colourAt(framePos, 0.001, 0.999), facts.centres[framePos], 'no white edge');
    }
    assert.deepStrictEqual([facts.colourAt(3, 0.1, 0.5), facts.colourAt(4, 0.5, 0.1), facts.colourAt(4, 0.5, 0.9), facts.colourAt(4, 0.1, 0.5)],
      ['white', 'red', 'blue', 'white']);
    assert.match(await textOf('result-detail'), /^480 × 320 · 5 pictures · 2\.5 s · \d+\sKB$/);
    assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'animated-gif-download');

    // The still picture has the size of the GIF.
    const sourceKind = () => page.evaluate(() => document.getElementById('animated-gif-result-image').getAttribute('src').slice(0, 14));
    await el('motion').click();
    assert.strictEqual(await sourceKind(), 'data:image/png');
    assert.strictEqual((await textOf('motion')).trim(), 'Play');
    assert.strictEqual(await el('result-image').evaluate((image) => image.decode().then(() => image.naturalWidth)), 480);
    await el('motion').click();
    assert.strictEqual(await sourceKind(), '/files/animate');

    // Other settings with the same pictures: a play in tenths, once, back and forth.
    await el('seconds').fill('0,1');
    await el('width').selectOption('240');
    await page.getByRole('switch', { name: 'Repeat for ever' }).uncheck();
    await page.getByRole('switch', { name: 'Back and forth' }).check();
    await rowButton(4, 'remove').click();
    assert.deepStrictEqual(await focusedAction(), ['remove', 3]);
    assert.strictEqual(await textOf('plan'), 'The GIF will be 240 × 160 pixels and 0.6 s long.');
    const second = gifFacts((await make()).path);
    assert.strictEqual(second.size, '240x160');
    assert.deepStrictEqual(second.centres, ['red', 'blue', 'lime', 'yellow', 'lime', 'blue']);
    assert.deepStrictEqual(second.delays, [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]);
    assert(!second.isRepeated);
    // Play starts it again from the first picture.
    await page.waitForTimeout(900);
    await el('motion').click();
    await el('motion').click();
    const shot = async () => (await el('result-image').screenshot()).toString('base64');
    const lastShot = await page.waitForTimeout(1200).then(shot);
    await el('motion').click();
    await el('motion').click();
    let hasMoved = false;
    for (let tryPos = 0; tryPos < 8 && !hasMoved; tryPos++) {
      hasMoved = await shot() !== lastShot;
    }
    assert(hasMoved, 'Play starts a GIF without repeat again');

    // A wrong time.
    for (const text of ['0.05', '11', 'x', '']) {
      await el('seconds').fill(text);
      assert.strictEqual(await textOf('submit-reason'), 'Time per picture must be 0.1 to 10 seconds.');
    }
    await el('seconds').fill('0.5');

    // A tall first picture shrinks both sides.
    await rowButton(3, 'earlier').click();
    await rowButton(2, 'earlier').click();
    await rowButton(1, 'earlier').click();
    await waitText('plan', 'The GIF will be 240 × 960 pixels');
    await el('width').selectOption('640');
    await waitText('plan', 'The GIF will be 240 × 960 pixels and 3 s long. It is narrower than you chose');

    // Too few, none, too many.
    for (const left of [3, 2, 1]) {
      await rowButton(0, 'remove').click();
      assert.strictEqual((await names()).length, left);
    }
    await waitText('submit-reason', 'Choose at least 2 pictures.');
    await rowButton(0, 'remove').click();
    assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'animated-gif-choose');
    const chooseMany = (fileCount) => page.evaluate(async (wantedCount) => {
      const canvas = Object.assign(document.createElement('canvas'), { width: 640, height: 960 });
      const drawing = canvas.getContext('2d');
      const transfer = new DataTransfer();
      for (let number = 1; number <= wantedCount; number++) {
        drawing.fillStyle = `hsl(${number * 7} 80% 50%)`;
        drawing.fillRect(0, 0, 640, 960);
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.8));
        transfer.items.add(new File([blob], 'photo ' + number + '.jpg', { type: 'image/jpeg' }));
      }
      const input = document.getElementById('animated-gif-file');
      input.files = transfer.files;
      input.dispatchEvent(new Event('change'));
    }, fileCount);
    await chooseMany(101);
    await waitText('file-error', 'Up to 50 pictures. You chose 101. Choose fewer.');
    assert.strictEqual((await names()).length, 0);
    await chooseMany(51);
    await waitText('count', 'Reading picture ');
    // Too many more while these are being read: these stay.
    await chooseMany(100);
    await waitText('file-error', 'You chose 151.');
    await waitText('submit-reason', 'Up to 50 pictures. Remove 1.');
    assert.strictEqual((await names())[9], 'photo 10.jpg');
    await rowButton(50, 'remove').click();
    await waitReady();

    // Stop keeps nothing, and the pictures stay.
    const beforeStop = await outputId();
    await el('submit').click();
    await waitText('progress-text', 'Picture ');
    await el('stop').click();
    await page.waitForFunction(() => document.getElementById('screen-animated-gif').dataset.screenState === 'ready', null, { timeout: 15000 });
    assert.strictEqual(await outputId(), beforeStop);
    assert.strictEqual((await names()).length, 50);
    await el('clear').click();
    assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'animated-gif-choose');

    // Rename, Results, and the address after a reload.
    await el('rename').click();
    await el('rename-input').fill('Lake / summer');
    await page.keyboard.press('Enter');
    await waitText('result-name', 'Lake / summer');
    const id = await outputId();
    assert.strictEqual((await saved(() => el('download').click())).name, 'Lake - summer.gif');
    await page.goto(new URL('#results/animated_gif', process.argv[2]).href);
    const link = page.locator(`#results-days a[href="#animated-gif/${id}"]`);
    await link.waitFor();
    assert.match(await link.locator('img').getAttribute('src'), /poster\.png$/);
    await link.click();
    await page.reload();
    await waitText('result-name', 'Lake / summer');
    await page.waitForFunction(() => document.getElementById('animated-gif-result-image').naturalWidth === 240);
    assert.strictEqual(await el('repeat').isChecked(), false, 'the form is remembered');
    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator(`#home-result-list a[href="#animated-gif/${id}"]`).waitFor();

    // Names that a program sent past the page.
    const jpeg = await page.evaluate(() => Object.assign(document.createElement('canvas'), { width: 64, height: 32 }).toDataURL('image/jpeg').split(',')[1]);
    for (const [sent, shown, file] of [['../..\\<img src=x>.jpg', '../..\\<img src=x>.jpg', '..-..--img src=x-.gif'], ['a\u202egpj.jpg', '2 pictures', null], ['', '2 pictures', null]]) {
      const reply = await page.evaluate((body) => fetch('/api/animated-gif', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body) }).then((answer) => answer.json()), { pictures: [jpeg, jpeg], name: sent, frame_ms: 100 });
      const done = await page.evaluate(async (jobId) => {
        for (;;) {
          const job = (await (await fetch('/api/jobs/' + jobId)).json()).job;
          if (job.state !== 'queued' && job.state !== 'running') { return job; }
          await new Promise((resolve) => setTimeout(resolve, 100));
        }
      }, reply.job.id);
      await page.goto(new URL('#animated-gif/' + done.result.output.id, process.argv[2]).href);
      await waitText('result-name', shown);
      await page.waitForFunction((wanted) => document.getElementById('animated-gif-download').href.includes(wanted), done.result.output.id);
      assert.strictEqual(await textOf('result-name'), shown);
      assert.strictEqual(await el('download').getAttribute('download'), file || 'animated-' + done.result.output.id + '.gif');
    }

    // With reduced motion the still shows first.
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto(new URL('#animated-gif/' + id, process.argv[2]).href);
    await page.reload();
    await waitText('motion', 'Play');
    await page.waitForFunction(() => document.getElementById('animated-gif-result-image').src.startsWith('data:image/png'));
    await page.emulateMedia({ reducedMotion: 'no-preference' });

    // How it looks, with photos.
    const photos = ['park.jpg', 'art2.jpg', 'beautiful-art-gan6.jpg'].map((name) => path.join(DOCS, name));
    await screenshot('empty-light');
    await page.setInputFiles('#animated-gif-file', photos.concat(inPlace([TURNED_NAME, 'broken.jpg'])));
    await waitReady();
    await el('width').selectOption('480');
    await make();
    for (const [name, width, height] of [['wide', 1280, 1100], ['narrow', 390, 844]]) {
      await page.setViewportSize({ width: width, height: height });
      for (const colours of ['light', 'dark']) {
        await theme(colours);
        await page.evaluate(() => { document.getElementById('app-main').scrollTop = 0; });
        assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits ' + width + ' px');
        await screenshot(name + '-' + colours);
        if (width === 390) {
          await el('seconds').evaluate((box) => box.scrollIntoView());
          await screenshot(name + '-settings-' + colours);
          await el('result').evaluate((panel) => panel.scrollIntoView());
          await screenshot(name + '-result-' + colours);
        }
      }
    }
    await page.emulateMedia({ forcedColors: 'active' });
    await screenshot('narrow-result-contrast');
    await page.setViewportSize({ width: 1280, height: 1100 });
    await screenshot('wide-contrast');

    // Delete.
    await el('delete').click();
    await page.getByText('Delete this GIF?').waitFor();
    await page.locator('#confirm-dialog').getByRole('button', { name: 'Delete', exact: true }).click();
    await waitAnnounced('GIF deleted.');

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
    fs.rmSync(place, { recursive: true, force: true });
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
