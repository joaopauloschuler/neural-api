/*
 * sound-loudness.js -- checks the Set the loudness screen in a browser: the way from Check a Sound with the file kept, the
 * three targets, the saved WAV and MP3, a limited and a silent sound, Stop, reload, Results and a narrow window. Run:
 * node webui/tests/sound-loudness.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir;
 * FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const RATE = 44100;
const PREFIX = '#sound-loudness-';
const WAV_HEADER_BYTES = 44;

// A 16-bit stereo WAV file; sampleAt(second) gives the sample of both channels, -1 to 1.
function wavFile(name, seconds, sampleAt, rate = RATE) {
  const frames = Math.round(seconds * rate);
  const buffer = Buffer.alloc(WAV_HEADER_BYTES + frames * 4);
  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(buffer.length - 8, 4);
  buffer.write('WAVEfmt ', 8);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(2, 22);
  buffer.writeUInt32LE(rate, 24);
  buffer.writeUInt32LE(rate * 4, 28);
  buffer.writeUInt16LE(4, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write('data', 36);
  buffer.writeUInt32LE(frames * 4, 40);
  for (let framePos = 0; framePos < frames; framePos += 1) {
    const sample = Math.round(sampleAt(framePos / rate) * 32767);
    buffer.writeInt16LE(sample, WAV_HEADER_BYTES + framePos * 4);
    buffer.writeInt16LE(sample, WAV_HEADER_BYTES + 2 + framePos * 4);
  }
  return { name: name, mimeType: 'audio/wav', buffer: buffer };
}

const tone = (level) => (second) => level * Math.sin(2 * Math.PI * 1000 * second);
const talk = wavFile('talk.wav', 5, tone(0.05));
// A quiet tone with one short loud part.
const peaks = wavFile('peaks.wav', 5, (second) => tone(second > 2 && second < 2.01 ? 0.8 : 0.02)(second));
const silent = wavFile('silent.wav', 3, () => 0);
const long = wavFile('long.wav', 280, tone(0.05));

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const textOf = (id) => el(id).textContent();
    const waitText = (selector, text) => page.waitForFunction(([wantedSelector, wanted]) =>
      document.querySelector(wantedSelector).textContent.includes(wanted), [selector, text], { timeout: 30000 });
    const waitReady = (screen) => page.waitForFunction((id) => !document.getElementById(id).disabled, screen + '-submit');
    const screenshot = async (name) => {
      if (process.argv[3]) {
        await page.screenshot({ path: path.join(process.argv[3], name), fullPage: true });
      }
    };

    // Starts with the target and waits for its result: the texts of the figures.
    async function setLoudness(target) {
      const before = await el('list').locator('li').count();
      await el('target-' + target).check();
      await el('submit').click();
      await page.waitForFunction((count) => document.querySelectorAll('#sound-loudness-list > li').length > count &&
        document.getElementById('screen-sound-loudness').dataset.screenState === 'ready', before, { timeout: 30000 });
      return el('result-figures').locator('li').allTextContents();
    }

    async function saved(button) {
      const [download] = await Promise.all([page.waitForEvent('download'), el(button).click()]);
      return { name: download.suggestedFilename(), bytes: fs.readFileSync(await download.path()) };
    }

    // From Check a Sound to the child screen with the same file.
    await page.goto(new URL('#sound-check', process.argv[2]).href);
    const openButton = page.locator('#sound-check-set-loudness');
    assert(await openButton.isHidden());
    await page.locator('#sound-check-file').setInputFiles(silent);
    await waitReady('sound-check');
    await page.locator('#sound-check-file').setInputFiles(talk);
    await waitText('#sound-check-choice-name', 'talk.wav');
    await waitReady('sound-check');
    await screenshot('check-1280.png');
    await openButton.click();
    await page.locator('#screen-sound-loudness').waitFor();
    await waitReady('sound-loudness');
    assert.strictEqual(await textOf('choice-name'), 'talk.wav');
    assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'sound-loudness-heading');
    await page.locator('#screen-nav a[aria-current="page"]', { hasText: 'Check' }).waitFor();
    assert(await el('target-streaming').isChecked());
    console.log('from Check a Sound: OK');

    // The three targets. The tone has room for each.
    for (const [target, lufs] of [['broadcast', 23], ['podcast', 16], ['streaming', 14]]) {
      const figures = await setLoudness(target);
      assert.strictEqual(figures.length, 2);
      assert.match(figures[0], new RegExp(`^Loudness: −2\\d\\.\\d → −${lufs}\\.0 LUFS\\.$`));
      assert.match(figures[1], /^Highest peak: −\d+\.\d dBTP\.$/);
      const wav = await saved('download');
      assert.strictEqual(wav.name, `talk-${lufs}LUFS.wav`);
      assert.strictEqual(wav.bytes.length, talk.buffer.length);
      assert(wav.bytes.subarray(0, WAV_HEADER_BYTES).equals(talk.buffer.subarray(0, WAV_HEADER_BYTES)));
    }
    assert.strictEqual(await textOf('result-detail'), '0:05 · stereo');
    // A new result does not play by itself, and the two players never sound at once.
    const resultPlayer = el('result-player');
    const isPaused = () => resultPlayer.evaluate((player) => player.paused);
    assert(await isPaused());
    await el('play').click();
    await resultPlayer.evaluate((player) => player.play());
    await page.locator(PREFIX + 'play[aria-label="Play"]').waitFor();
    await el('play').click();
    assert(await isPaused());
    await el('play').click();
    console.log('targets, saved WAV and players: OK');

    // MP3, or the reason why not.
    const mp3Reason = await page.evaluate(async () => (await (await fetch('/api/system')).json()).ffmpeg.mp3_unavailable_text);
    if (mp3Reason) {
      assert(await el('save-mp3').isDisabled());
      await waitText(PREFIX + 'mp3-reason', mp3Reason);
    } else {
      const mp3 = await saved('save-mp3');
      assert.strictEqual(mp3.name, 'talk-14LUFS.mp3');
      assert(mp3.bytes.length > 1000);
    }
    console.log(mp3Reason ? 'MP3 reason: OK' : 'MP3: OK');

    // Its peak holds the sound back; the target is remembered over a reload of the result's address.
    await el('file').setInputFiles(peaks);
    await waitText(PREFIX + 'choice-name', 'peaks.wav');
    await waitReady('sound-loudness');
    const limited = await setLoudness('podcast');
    assert.strictEqual(limited[1], 'Highest peak: −1.0 dBTP.');
    assert.strictEqual(limited[2], 'It stays quieter than −16 LUFS: louder, its highest peak would go over −1 dBTP.');
    await screenshot('result-1280.png');
    const peaksId = await el('list').locator('li').first().getAttribute('data-output-id');
    await page.goto(new URL('#sound-loudness/' + peaksId, process.argv[2]).href);
    await page.reload();
    await waitText(PREFIX + 'result-name', 'peaks.wav');
    assert.strictEqual(await el('result-figures').locator('li').count(), 3);
    assert(await el('target-podcast').isChecked());
    await waitText(PREFIX + 'submit-reason', 'Choose a sound file first.');
    console.log('limited sound and reload: OK');

    // A silent file fails and leaves the shown result alone.
    await el('file').setInputFiles(silent);
    await waitReady('sound-loudness');
    await el('submit').click();
    await waitText(PREFIX + 'error-text', 'This sound is silent, so its loudness cannot be set. Choose another file.');
    assert.strictEqual(await textOf('error-title'), 'The loudness was not set.');
    assert.strictEqual(await el('list').locator('li').count(), 4);

    // Stop keeps nothing.
    await el('file').setInputFiles(long);
    await waitText(PREFIX + 'choice-name', 'long.wav');
    await waitReady('sound-loudness');
    await el('submit').click();
    await el('stop').click();
    await page.waitForFunction(() => ['ready', 'failed'].includes(document.getElementById('screen-sound-loudness').dataset.screenState));
    assert.strictEqual(await el('list').locator('li').count(), 4);
    console.log('silent sound and Stop: OK');

    // A file opened from Check a Sound while the last one is being sent takes its place after that.
    let sendUpload = null;
    await page.route('**/api/uploads/audio', (route) => {
      sendUpload = () => route.continue();
    });
    await page.goto(new URL('#sound-check', process.argv[2]).href);
    await page.locator('#sound-check-file').setInputFiles(talk);
    await waitReady('sound-check');
    await openButton.click();
    await waitReady('sound-loudness');
    await el('submit').click();
    await waitText(PREFIX + 'send-status', 'Sending the sound…');
    await page.goBack();
    await page.locator('#sound-check-file').setInputFiles(peaks);
    await waitText('#sound-check-choice-name', 'peaks.wav');
    await waitReady('sound-check');
    await openButton.click();
    await page.locator('#screen-sound-loudness').waitFor();
    assert.strictEqual(await textOf('choice-name'), 'talk.wav');
    sendUpload();
    await waitText(PREFIX + 'choice-name', 'peaks.wav');
    await waitText(PREFIX + 'result-name', 'talk.wav');
    await page.unroute('**/api/uploads/audio');
    console.log('file opened during an upload: OK');

    // Narrow: no sideways scrolling.
    await page.setViewportSize({ width: 400, height: 900 });
    const isWide = () => page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    assert(!await isWide());
    await screenshot('result-400.png');
    await el('recent-note').scrollIntoViewIfNeeded();
    await screenshot('list-400.png');

    // Results lists it and leads back to it.
    await page.goto(new URL('#results/sound_loudness', process.argv[2]).href);
    const row = page.locator('#screen-results a[href="#sound-loudness/' + peaksId + '"]');
    await row.waitFor();
    assert((await row.textContent()).includes('Set the loudness'));
    await row.click();
    await waitText(PREFIX + 'result-name', 'peaks.wav');
    await el('delete').click();
    await page.locator('#confirm-dialog-accept').click();
    await page.waitForFunction(() => document.querySelectorAll('#sound-loudness-list > li').length === 4);
    console.log('Results, delete and 400 px: OK');

    // Check a Sound still measures, and refuses what it cannot read.
    await page.goto(new URL('#sound-check', process.argv[2]).href);
    await page.locator('#sound-check-file').setInputFiles(talk);
    await waitReady('sound-check');
    assert(!await isWide());
    await screenshot('check-400.png');
    await page.locator('#sound-check-submit').click();
    await waitText('#sound-check-result-figures', 'LUFS');
    await page.locator('#sound-check-file').setInputFiles({ name: 'text.wav', mimeType: 'audio/wav', buffer: Buffer.from('no sound') });
    await waitText('#sound-check-submit-reason', 'This sound file cannot be read by this browser.');
    assert(await openButton.isHidden());
    await page.locator('#sound-check-file').setInputFiles(wavFile('too-long.wav', 601, () => 0, 8000));
    await waitText('#sound-check-submit-reason', 'This sound is 10:01 long; at most 10:00 can be read here.');
    assert(await openButton.isHidden());
    console.log('Check a Sound: OK');

    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
