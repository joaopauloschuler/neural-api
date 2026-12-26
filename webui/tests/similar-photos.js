/*
 * similar-photos.js -- checks the Find Similar Photos screen in a browser: a folder with copies of docs/*.jpg in other sizes,
 * qualities and brightness, a moved view, a blank picture and a broken file; what is sent, the ticks, the saved CSV and Excel files,
 * reload, Results, drops, 500 photos with Stop, and 501. Needs ffmpeg. Run:
 * node webui/tests/similar-photos.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir;
 * FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { chromium } = require('playwright');

const MAX_MANY_MS = 120000;
const PREFIX = '#similar-photos-';
const DOCS = path.join(__dirname, '..', '..', 'docs');
const LONG_NAME = 'd'.repeat(200) + '/' + 'l'.repeat(180) + '.jpg';

// park.jpg as a phone stores it: lying on its side, with the Exif orientation 6 that turns it upright.
function turnedJpeg(place) {
  const lying = path.join(place, 'lying.jpg');
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', path.join(DOCS, 'park.jpg'), '-vf', 'transpose=2', '-q:v', '2', lying]);
  const jpeg = fs.readFileSync(lying);
  const exif = Buffer.from('ffe1002245786966000049492a0008000000010012010300010000000600000000000000', 'hex');
  return Buffer.concat([jpeg.subarray(0, 2), exif, jpeg.subarray(2)]);
}

// The folder "Rome" in place; returns its path.
function makeFolder(place) {
  const folder = path.join(place, 'Rome');
  const convert = (source, name, filter, quality = 2) => execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', path.join(DOCS, source),
    '-vf', filter, '-frames:v', '1', '-q:v', String(quality), path.join(folder, name)]);
  fs.mkdirSync(path.join(folder, 'day 1'), { recursive: true });
  fs.mkdirSync(path.join(folder, path.dirname(LONG_NAME)));
  fs.copyFileSync(path.join(DOCS, 'park.jpg'), path.join(folder, 'day 1', 'park.jpg'));
  convert('park.jpg', 'park-small.jpg', 'scale=400:-1');
  convert('park.jpg', '=park-poor.jpg', 'null', 24);
  convert('park.jpg', 'park-bright.jpg', 'scale=900:-1,eq=brightness=0.04');
  convert('park.jpg', 'park-moved.jpg', 'crop=iw*0.94:ih*0.94:iw*0.06:ih*0.03');
  fs.copyFileSync(path.join(DOCS, 'art2.jpg'), path.join(folder, 'art.jpg'));
  convert('art2.jpg', LONG_NAME, 'scale=300:-1');
  fs.copyFileSync(path.join(DOCS, 'beautiful-art-gan6.jpg'), path.join(folder, 'other.jpg'));
  execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'color=white:s=640x480', '-frames:v', '1', path.join(folder, 'blank.png')]);
  fs.writeFileSync(path.join(folder, 'broken.jpg'), 'This is no picture.');
  fs.writeFileSync(path.join(folder, 'phone.heic'), 'This is none either.');
  fs.writeFileSync(path.join(folder, 'notes.txt'), 'Not a picture, so not mentioned.');
  fs.writeFileSync(path.join(folder, '._park.jpg'), 'A file of the system.');
  fs.mkdirSync(path.join(folder, '.thumbnails'));
  fs.copyFileSync(path.join(DOCS, 'park.jpg'), path.join(folder, '.thumbnails', 'park.jpg'));
  fs.writeFileSync(path.join(place, 'phone.jpg'), turnedJpeg(place));
  return folder;
}

(async () => {
  const place = fs.mkdtempSync(path.join(os.tmpdir(), 'similar-photos-'));
  const browser = await chromium.launch();
  try {
    const folder = makeFolder(place);
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    const sentBodies = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    page.on('request', (request) => {
      if (request.postDataBuffer()) {
        sentBodies.push(request.postDataBuffer());
      }
    });
    const el = (id) => page.locator(PREFIX + id);
    const textOf = (id) => el(id).textContent();
    const waitText = (id, text, timeout = 20000) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: timeout });
    const waitRead = (timeout) => page.waitForFunction(() => !document.getElementById('similar-photos-submit').disabled, null, { timeout: timeout || 20000 });
    const screenshot = async (name) => {
      if (process.argv[3]) {
        // The colours of the buttons fade after a change of the theme.
        await page.waitForTimeout(300);
        await page.screenshot({ path: path.join(process.argv[3], name + '.png') });
      }
    };

    async function find() {
      const before = await el('saved').inputValue();
      await el('submit').click();
      await page.waitForFunction((value) => document.getElementById('screen-similar-photos').dataset.screenState === 'ready' &&
        document.getElementById('similar-photos-saved').value !== value && !document.getElementById('similar-photos-save').disabled,
      before, { timeout: 60000 });
      assert.strictEqual(await textOf('error-text'), '');
    }

    // The groups on the page: the names of each, the suggested one first.
    const groups = () => page.locator(PREFIX + 'rows section').evaluateAll((sections) => sections.map((section) =>
      Array.from(section.querySelectorAll('.similar-photos-name')).map((name) => name.textContent)));
    const boxOf = (name) => page.getByRole('checkbox', { name: 'Drop ' + name, exact: true });

    async function saved(click) {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      return { name: download.suggestedFilename(), file: fs.readFileSync(await download.path()) };
    }

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-similar-photos').click();
    await page.locator('#screen-nav a[aria-current="page"]', { hasText: 'Similar' }).waitFor();
    await waitText('submit-reason', 'Choose photos first.');

    // A folder: files that are no pictures by their name are not mentioned, unreadable ones are.
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), el('choose-folder').click()]);
    await chooser.setFiles(folder);
    await waitRead();
    assert.strictEqual(await textOf('file-name'), 'Rome');
    assert.strictEqual(await textOf('file-size'), '9 photos');
    await waitText('file-error', '2 files could not be read and are left out: ');
    assert.match(await textOf('file-error'), /broken\.jpg/);
    assert.match(await textOf('file-error'), /phone\.heic/);
    assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'similar-photos-choose-other');
    sentBodies.length = 0;
    await find();
    const longCard = 'l'.repeat(180) + '.jpg';
    const byName = (names) => [names[0]].concat(names.slice(1).sort());
    assert.deepStrictEqual((await groups()).map(byName).sort(), [['art.jpg', longCard], ['park.jpg', '=park-poor.jpg', 'park-bright.jpg', 'park-small.jpg']]);
    assert.strictEqual(await textOf('result-detail'), 'Rome · 2 groups · 9 photos · same picture');
    assert.strictEqual(await page.locator('.similar-photos-keep').count(), 2);

    // Only small copies were sent: no part of an original, as it is or in base64.
    const sent = Buffer.concat(sentBodies);
    assert(sent.length > 9 * 1024 * 4 / 3 && sent.length < 9 * 24 * 1024, sent.length + ' bytes sent');
    for (const name of ['day 1/park.jpg', 'art.jpg', 'other.jpg', 'park-small.jpg']) {
      const file = fs.readFileSync(path.join(folder, name));
      const part = file.subarray(file.length >> 1, (file.length >> 1) + 48);
      assert.strictEqual(sent.indexOf(part), -1);
      for (const shift of [0, 1, 2]) {
        assert.strictEqual(sent.indexOf(part.subarray(shift, shift + 30).toString('base64')), -1);
      }
    }
    const pictures = JSON.parse(sentBodies.find((body) => body.includes('"pictures"'))).pictures;
    const longName = pictures.find((picture) => picture.name.endsWith(longCard)).name;
    assert(longName.startsWith('…d') && longName.length === 300);
    assert(pictures.every((picture) => Buffer.from(picture.grey, 'base64').length === 1024));
    const blank = pictures.find((picture) => picture.name === 'Rome/blank.png');
    assert(Buffer.from(blank.grey, 'base64').every((grey) => grey >= 254) && blank.width === 640 && blank.height === 480);

    // The thumbnails show.
    const areThumbnailsShown = () => page.waitForFunction(() => {
      const images = Array.from(document.querySelectorAll('#similar-photos-rows img'));
      return images.length === 6 && images.every((image) => image.complete && Math.max(image.naturalWidth, image.naturalHeight) === 160);
    });
    await areThumbnailsShown();
    const longElement = page.locator('.similar-photos-name', { hasText: longCard });
    assert(await longElement.evaluate((name) => name.clientHeight < 50 && name.parentElement.title.endsWith(name.textContent)));

    // The ticks.
    assert.strictEqual(await textOf('ticked'), '0 of 6 photos are ticked to drop.');
    await boxOf('park.jpg').focus();
    await page.keyboard.press('Space');
    assert.strictEqual(await textOf('ticked'), '1 of 6 photos is ticked to drop.');
    for (const name of ['=park-poor.jpg', 'park-bright.jpg', 'park-small.jpg']) {
      await boxOf(name).check();
    }
    assert.strictEqual(await page.locator(PREFIX + 'rows .find-duplicates-warning:visible').textContent(), 'Every photo of this group is ticked.');
    assert.strictEqual(await textOf('whole-groups'), 'In 1 group every photo is ticked.');
    await el('tick-others').click();
    assert.strictEqual(await textOf('ticked'), '4 of 6 photos are ticked to drop.');
    assert(!(await boxOf('park.jpg').isChecked()) && await boxOf(longCard).isChecked());
    assert.strictEqual(await textOf('whole-groups'), '');
    await page.evaluate(() => document.documentElement.setAttribute('data-bs-theme', 'light'));
    await screenshot('wide-light');
    await page.locator('#similar-photos-group-1').evaluate((heading) => heading.scrollIntoView());
    await screenshot('wide-light-second');
    await page.locator(PREFIX + 'box').evaluate((box) => box.scrollTo(0, 0));

    // Both files.
    const csv = await saved(() => el('save').click());
    const lines = csv.file.toString('utf8').trimEnd().split('\r\n');
    assert.strictEqual(csv.name, 'similar-photos.csv');
    assert.strictEqual(lines[0], '\uFEFF"Group","File","Width","Height","Bytes","Alike (%)","Suggested","Drop"');
    assert.strictEqual(lines.length, 7);
    const parkBytes = fs.statSync(path.join(DOCS, 'park.jpg')).size;
    assert(lines.some((line) => /^[12],"Rome\/day 1\/park\.jpg",/.test(line) && line.endsWith(',941,518,' + parkBytes + ',,Keep,No')), lines.join('\n'));
    assert(lines.some((line) => /^[12],"Rome\/park-small\.jpg",400,220,\d+,9\d,,Yes$/.test(line)), lines.join('\n'));
    const excel = await saved(() => el('save-excel').click());
    assert.strictEqual(excel.name, 'similar-photos.xlsx');
    const rows = await page.evaluate(async (bytes) => {
      const book = await window.webui.xlsxFile.read(Uint8Array.from(atob(bytes), (char) => char.charCodeAt(0)).buffer);
      return book.rowsOf(0);
    }, excel.file.toString('base64'));
    assert.strictEqual(rows.length, 7);
    assert(rows.some((row) => String(row[1]) === 'Rome/=park-poor.jpg' && String(row[7]) === 'Yes'));

    // Phone width, and the dark theme.
    await page.setViewportSize({ width: 400, height: 900 });
    assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits 400 px');
    await screenshot('narrow-form-light');
    await el('result-heading').evaluate((heading) => heading.scrollIntoView());
    await screenshot('narrow-light');
    await page.evaluate(() => document.documentElement.setAttribute('data-bs-theme', 'dark'));
    await screenshot('narrow-dark');
    await page.setViewportSize({ width: 1280, height: 1000 });
    await page.evaluate(() => { document.getElementById('app-main').scrollTop = 0; });
    await screenshot('wide-dark');

    // The moved view belongs only to "Very similar".
    await page.setInputFiles(PREFIX + 'folder', folder);
    await waitRead();
    await page.getByRole('radio', { name: 'Very similar' }).check();
    await find();
    const park = (await groups()).find((names) => names[0] === 'park.jpg');
    assert.deepStrictEqual(park.slice().sort(), ['=park-poor.jpg', 'park-bright.jpg', 'park-moved.jpg', 'park-small.jpg', 'park.jpg']);
    assert(!(await groups()).flat().some((name) => name === 'other.jpg' || name === 'blank.png'));

    // Results saves the list without the ticks and opens the result with its thumbnails; a reload loses the ticks.
    await page.goto(new URL('#results/similar_photos', process.argv[2]).href);
    const fromResults = await saved(async () => {
      await page.locator('#results-select').click();
      await page.locator('#results-days input[type="checkbox"]').last().check();
      await page.getByRole('button', { name: 'Save', exact: true }).click();
    });
    assert.match(fromResults.file.toString('utf8'), /^\uFEFF"Group","File","Width","Height","Bytes","Alike \(%\)","Suggested"\r\n/);
    await page.locator('#results-days a[href^="#similar-photos/"]').last().click();
    await waitText('ticked', '4 of 6 photos');
    await page.reload();
    await waitText('ticked', '0 of 6 photos are ticked to drop.');
    await areThumbnailsShown();
    assert.match(await textOf('keep-note'), /^Saved on the server\. The newest \d+ results are kept; Keep protects a result\.$/);

    // Single photos: too few, and none that are alike.
    await page.setInputFiles(PREFIX + 'file', path.join(folder, 'other.jpg'));
    await waitText('submit-reason', 'Choose at least 2 photos.');
    assert.strictEqual(await textOf('file-size'), '1 photo');
    await page.setInputFiles(PREFIX + 'file', [path.join(folder, 'other.jpg'), path.join(folder, 'art.jpg')]);
    await waitRead();
    assert.strictEqual(await textOf('file-name'), 'Chosen photos');
    await find();
    assert.strictEqual(await textOf('none'), 'No similar photos were found among 2 photos.');
    assert(await el('found').isHidden() && await el('save').isHidden() && await el('save-excel').isHidden());

    // A phone photo is upright in its size, its grey copy and its thumbnail.
    await page.setInputFiles(PREFIX + 'file', [path.join(place, 'phone.jpg'), path.join(folder, 'day 1', 'park.jpg')]);
    await waitRead();
    await page.getByRole('radio', { name: 'Same picture' }).check();
    await find();
    assert.strictEqual((await groups()).flat().length, 2);
    assert.strictEqual(await page.locator(PREFIX + 'rows .similar-photos-words', { hasText: '941 × 518' }).count(), 2);
    await page.waitForFunction(() => Array.from(document.querySelectorAll('#similar-photos-rows img')).every((image) =>
      image.naturalWidth === 160 && image.naturalHeight === 88));

    // Drops: a folder is refused and leaves the choice; files are taken.
    const dropOn = (isFolder) => page.evaluate((isDirectory) => {
      const event = new Event('drop', { bubbles: true, cancelable: true });
      const file = new File(['no picture'], 'dropped.jpg', { type: 'image/jpeg' });
      Object.defineProperty(event, 'dataTransfer', { value: { types: ['Files'], files: [file],
        items: [{ webkitGetAsEntry: () => ({ isDirectory: isDirectory }) }] } });
      document.getElementById('similar-photos-drop').dispatchEvent(event);
    }, isFolder);
    await dropOn(true);
    await waitText('file-error', 'Use "Choose a folder" for a folder.');
    assert.strictEqual(await textOf('file-size'), '2 photos');
    await dropOn(false);
    await waitText('file-error', '1 file could not be read and is left out: dropped.jpg.');
    assert.strictEqual(await textOf('file-size'), '0 photos');

    // Many different photos, made in the page.
    await page.evaluate(async () => {
      const small = Object.assign(document.createElement('canvas'), { width: 6, height: 6 });
      const large = Object.assign(document.createElement('canvas'), { width: 640, height: 480 });
      window.manyFiles = new DataTransfer();
      for (let number = 0; number <= 500; number++) {
        const pixels = new ImageData(6, 6);
        pixels.data.forEach((unused, pos) => { pixels.data[pos] = pos % 4 === 3 ? 255 : Math.random() * 256; });
        small.getContext('2d').putImageData(pixels, 0, 0);
        large.getContext('2d').drawImage(small, 0, 0, 640, 480);
        const blob = await new Promise((resolve) => large.toBlob(resolve, 'image/jpeg', 0.8));
        window.manyFiles.items.add(new File([blob], 'photo ' + number + '.jpg', { type: 'image/jpeg' }));
      }
    });
    const chooseMany = () => page.evaluate(() => {
      const input = document.getElementById('similar-photos-file');
      input.files = window.manyFiles.files;
      input.dispatchEvent(new Event('change'));
    });
    await chooseMany();
    await waitText('submit-reason', 'Up to 500 photos at once. You chose 501.');
    await page.evaluate(() => window.manyFiles.items.remove(500));
    const startMs = Date.now();
    await chooseMany();
    await waitText('file-size', ' of 500…');
    await waitText('submit-reason', 'Wait until the photos have been read.');
    // Another choice ends this reading.
    await chooseMany();
    await waitRead(MAX_MANY_MS);
    const readMs = Date.now() - startMs;
    assert.strictEqual(await textOf('file-size'), '500 photos');
    await el('submit').click();
    await waitText('progress-text', 'Photo ');
    await el('stop').click();
    await waitText('stopped', 'Stopped. Nothing was kept.');
    const findMs = Date.now();
    await find();
    console.log('500 photos: read in ' + (readMs / 1000).toFixed(1) + ' s, compared in ' + ((Date.now() - findMs) / 1000).toFixed(1) + ' s');
    assert(readMs + Date.now() - findMs < MAX_MANY_MS);

    // Delete names the result, not a table.
    await el('delete').click();
    await page.getByText('Delete this result?').waitFor();
    await page.getByRole('button', { name: 'Cancel', exact: true }).click();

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
