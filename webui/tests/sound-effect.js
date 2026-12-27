/*
 * sound-effect.js -- checks the Add Echo or Room Sound screen in a browser: a file from Home, the three effects, before and
 * after of different lengths, a sound that is turned down, the way to Set the loudness, the saved WAV and MP3, a silent
 * sound, Stop, reload, Results, delete and a narrow window. Run:
 * node webui/tests/sound-effect.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir;
 * FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const RATE = 16000;
const RESULT_RATE = 48000;
const PREFIX = '#sound-effect-';
const WAV_HEADER_BYTES = 44;

// A mono 16-bit WAV file.
function wavFile(name, seconds, sampleAt) {
  const frames = Math.round(seconds * RATE);
  const buffer = Buffer.alloc(WAV_HEADER_BYTES + frames * 2);
  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(buffer.length - 8, 4);
  buffer.write('WAVEfmt ', 8);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(1, 22);
  buffer.writeUInt32LE(RATE, 24);
  buffer.writeUInt32LE(RATE * 2, 28);
  buffer.writeUInt16LE(2, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write('data', 36);
  buffer.writeUInt32LE(frames * 2, 40);
  for (let framePos = 0; framePos < frames; framePos += 1) {
    buffer.writeInt16LE(Math.round(32767 * sampleAt(framePos / RATE)), WAV_HEADER_BYTES + framePos * 2);
  }
  return { name: name, mimeType: 'audio/wav', buffer: buffer };
}

// Half a second of tone, half a second of pause.
const talkAt = (level) => (second) => (second % 1 < 0.5 ? level * Math.sin(2 * Math.PI * 440 * second) : 0);
const talk = wavFile('talk.wav', 6, talkAt(0.3));
const loud = wavFile('loud.wav', 3, talkAt(0.99));
const silent = wavFile('silent.wav', 2, () => 0);
const long = wavFile('long.wav', 590, talkAt(0.3));

(async () => {
  const [address, folder] = process.argv.slice(2);
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 }, reducedMotion: 'reduce' });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    // Every start of a sound: from where, and its length and channels.
    await page.addInitScript(() => {
      window.startedSounds = [];
      const start = AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start = function (when, offset) {
        window.startedSounds.push({ offset: offset, seconds: this.buffer.duration, channels: this.buffer.numberOfChannels });
        return start.apply(this, arguments);
      };
    });
    const el = (id) => page.locator(PREFIX + id);
    const textOf = (id) => el(id).textContent();
    const waitText = (selector, text) => page.waitForFunction(([wantedSelector, wanted]) =>
      document.querySelector(wantedSelector).textContent.includes(wanted), [selector, text], { timeout: 30000 });
    const waitReady = (screen = 'sound-effect') => page.waitForFunction((id) => !document.getElementById(id).disabled, screen + '-submit');
    const open = (hash) => page.goto(new URL(hash, address).href);
    const rowCount = () => el('list').locator('> li').count();
    const isWide = () => page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    const lastStart = () => page.evaluate(() => window.startedSounds[window.startedSounds.length - 1]);
    const startCount = () => page.evaluate(() => window.startedSounds.length);
    const waitPlaying = (id) => page.locator(PREFIX + id + '[aria-label="Pause"]').waitFor();
    const waitPaused = (id) => page.locator(PREFIX + id + '[aria-label="Play"]').waitFor();
    const slider = () => el('result-seek').evaluate((seek) => ({ position: Number(seek.value), end: Number(seek.max) }));
    const side = (name) => page.locator(`label[for="sound-effect-side-${name}"]`);
    const screenshot = async (name) => {
      if (folder) {
        await page.screenshot({ path: path.join(folder, name), fullPage: true });
      }
    };

    async function choose(file) {
      await el('file').setInputFiles(file);
      await waitText(PREFIX + 'choice-name', file.name);
      await waitReady();
    }

    async function add(effect, strength) {
      const before = await rowCount();
      await el('effect-' + effect).check();
      await el('strength-' + strength).check();
      await el('submit').click();
      await page.waitForFunction((count) => document.querySelectorAll('#sound-effect-list > li').length > count &&
        document.getElementById('screen-sound-effect').dataset.screenState === 'ready', before, { timeout: 30000 });
    }

    async function saved(button) {
      const [download] = await Promise.all([page.waitForEvent('download'), el(button).click()]);
      return { name: download.suggestedFilename(), bytes: fs.readFileSync(await download.path()) };
    }

    // From Home, by the tile and with a file.
    await open('#home');
    await page.locator('#home-tile-sound-effect').click();
    await waitText(PREFIX + 'submit-reason', 'Choose a sound file first.');
    await page.locator('#screen-nav a[aria-current="page"]', { hasText: 'Echo' }).waitFor();
    assert(await el('effect-room').isChecked());
    assert(await el('strength-medium').isChecked());
    await screenshot('effect-empty-1280.png');
    await open('#home');
    await page.locator('#home-file-input').setInputFiles(talk);
    await page.locator('[data-file-target="sound-effect"]').click();
    await waitText(PREFIX + 'choice-name', 'talk.wav');
    await waitReady();
    console.log('from Home: OK');

    // Each effect: the name of the saved file, its length and channels.
    const details = { telephone: 'Telephone, light · 0:06 · mono', echo: 'Echo, medium · 0:07 · mono', room: 'Room, strong · 0:09 · stereo' };
    const seconds = { telephone: 6, echo: 6 + 4 * 0.28, room: 6 + 2.52 };
    for (const [effect, strength] of [['telephone', 'light'], ['echo', 'medium'], ['room', 'strong']]) {
      await add(effect, strength);
      assert.strictEqual(await textOf('result-detail'), details[effect]);
      assert(await el('turned-down').isHidden());
      const wav = await saved('download');
      const channels = effect === 'room' ? 2 : 1;
      assert.strictEqual(wav.name, 'talk-' + effect + '.wav');
      assert.strictEqual(wav.bytes.readUInt16LE(22), channels);
      assert.strictEqual(wav.bytes.readUInt32LE(24), RESULT_RATE);
      const wavSeconds = (wav.bytes.length - WAV_HEADER_BYTES) / (2 * channels * RESULT_RATE);
      assert(Math.abs(wavSeconds - seconds[effect]) < 0.05, effect + ': ' + wavSeconds);
    }
    console.log('effects and saved WAV: OK');

    // A switch goes on at the position; the slider ends with the sound that is heard.
    assert.strictEqual(await startCount(), 0);
    const end = (await slider()).end;
    assert(Math.abs(end - seconds.room) < 0.05);
    await el('result-play').click();
    await waitPlaying('result-play');
    const after = await lastStart();
    assert(after.offset === 0 && after.channels === 2);
    await el('result-seek').fill('3');
    await side('before').click();
    let start = await lastStart();
    assert(start.offset >= 3 && start.offset < 4.5 && start.seconds === 6 && start.channels === 1, JSON.stringify(start));
    assert.strictEqual((await slider()).end, 6);
    await screenshot('effect-before-1280.png');
    // Within the tail Before has ended: it starts again.
    await side('after').click();
    await el('result-seek').fill('7');
    await side('before').click();
    start = await lastStart();
    assert(start.offset === 0 && start.seconds === 6, JSON.stringify(start));
    await waitPlaying('result-play');
    await el('result-play').click();
    await waitPaused('result-play');
    // The same while paused, without a start.
    await side('after').click();
    await el('result-seek').fill('7');
    const starts = await startCount();
    await side('before').click();
    assert.deepStrictEqual(await slider(), { position: 0, end: 6 });
    await side('after').click();
    assert.deepStrictEqual(await slider(), { position: 0, end: end });
    await el('result-seek').fill('2');
    await side('before').click();
    assert.deepStrictEqual(await slider(), { position: 2, end: 6 });
    assert.strictEqual(await startCount(), starts);
    // The chosen file and the result pause each other; a row plays After from the start.
    await el('result-play').click();
    await waitPlaying('result-play');
    await el('play').click();
    await waitPaused('result-play');
    await el('list').locator('li').nth(1).locator('[data-action="play"]').click();
    await waitPlaying('result-play');
    await waitPaused('play');
    assert.strictEqual(await textOf('result-detail'), details.echo);
    start = await lastStart();
    assert(start.offset === 0 && Math.abs(start.seconds - seconds.echo) < 0.05);
    assert(await el('sides').isVisible());
    await el('result-play').click();
    console.log('before and after: OK');

    // MP3, or the reason why not.
    const mp3Reason = await page.evaluate(async () => (await (await fetch('/api/system')).json()).ffmpeg.mp3_unavailable_text);
    if (mp3Reason) {
      assert(await el('save-mp3').isDisabled());
      await waitText(PREFIX + 'mp3-reason', mp3Reason);
    } else {
      const mp3 = await saved('save-mp3');
      assert.strictEqual(mp3.name, 'talk-echo.mp3');
      assert(mp3.bytes.length > 1000);
    }
    console.log(mp3Reason ? 'MP3 reason: OK' : 'MP3: OK');

    // The result goes on to Set the loudness.
    await el('set-loudness').click();
    await page.locator('#screen-sound-loudness').waitFor();
    await waitText('#sound-loudness-choice-name', 'talk-echo.wav');
    await waitReady('sound-loudness');
    await page.goBack();
    await page.locator('#screen-sound-effect').waitFor();
    console.log('next step: OK');

    // A loud sound in a room is turned down, and the page says so.
    await choose(loud);
    await add('room', 'medium');
    assert.match(await textOf('turned-down'), /^Everything was made \d+\.\d dB quieter, so that no peak goes over −1 dBTP\.$/);
    assert(await el('turned-down').isVisible());
    const loudId = await el('list').locator('li').first().getAttribute('data-output-id');
    await screenshot('effect-turned-down-1280.png');

    // After a reload Before is gone; the form and the result stay.
    await open('#sound-effect/' + loudId);
    await page.reload();
    await waitText(PREFIX + 'result-name', 'loud.wav');
    assert(await el('sides').isHidden());
    await waitText(PREFIX + 'before-note', 'Before cannot be played for this result');
    assert(await el('strength-medium').isChecked());
    await el('result-play').click();
    await waitPlaying('result-play');
    await open('#home');
    await open('#sound-effect');
    await waitPaused('result-play');
    console.log('turned down and reload: OK');

    // A silent file fails and leaves the shown result alone; Stop keeps nothing.
    const rows = await rowCount();
    await choose(silent);
    await el('submit').click();
    await waitText(PREFIX + 'error-text', 'This sound is silent, so an effect would change nothing. Choose another file.');
    assert.strictEqual(await textOf('error-title'), 'The effect was not added.');
    await choose(long);
    await el('strength-strong').check();
    await el('submit').click();
    await waitText(PREFIX + 'progress-text', 'Adding the effect');
    await el('stop').click();
    await page.waitForFunction(() => ['ready', 'failed'].includes(document.getElementById('screen-sound-effect').dataset.screenState));
    assert.strictEqual(await rowCount(), rows);
    console.log('silent sound and Stop: OK');

    // Narrow, light and dark.
    await page.setViewportSize({ width: 400, height: 900 });
    await choose(loud);
    await add('echo', 'strong');
    for (const theme of ['light', 'dark']) {
      await page.evaluate((name) => document.documentElement.setAttribute('data-bs-theme', name), theme);
      assert(!await isWide());
      await screenshot('effect-' + theme + '-400.png');
    }
    await page.setViewportSize({ width: 1280, height: 1000 });

    // Results lists it and leads back to it; without a result nothing plays on.
    await open('#results/sound_effect');
    const row = page.locator('#screen-results a[href="#sound-effect/' + loudId + '"]');
    await row.waitFor();
    assert((await row.textContent()).includes('Add Echo or Room Sound'));
    await row.click();
    await waitText(PREFIX + 'result-name', 'loud.wav');
    await el('result-play').click();
    await waitPlaying('result-play');
    for (let left = await rowCount(); left > 0; left -= 1) {
      await el('delete').click();
      await page.locator('#confirm-dialog-accept').click();
      await page.waitForFunction((count) => document.querySelectorAll('#sound-effect-list > li').length === count, left - 1);
    }
    assert.strictEqual(await el('result-play').getAttribute('aria-label'), 'Play');
    assert(await el('result-empty').isVisible());
    console.log('400 px, Results and delete: OK');

    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
