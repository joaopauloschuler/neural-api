/*
 * sound-noise.js -- checks the Reduce Background Noise screen in a browser: a file from Home, the three strengths, before and
 * after at one position, a sound without a pause and one above full scale, the ways to Transcribe, Add Echo or Room Sound and
 * Set the loudness, the saved WAV and MP3, a silent sound, Stop, reload, Results and a narrow window. Run:
 * node webui/tests/sound-noise.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir;
 * FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const RATE = 16000;
const PREFIX = '#sound-noise-';
const WAV_HEADER_BYTES = 44;
const NO_PAUSE = 'This recording has no quiet pause, so parts of it may be removed too. Listen before you use it.';

// A mono WAV file of 32-bit floats; sampleAt(second) may go above 1.
function wavFile(name, seconds, sampleAt) {
  const frames = Math.round(seconds * RATE);
  const buffer = Buffer.alloc(WAV_HEADER_BYTES + frames * 4);
  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(buffer.length - 8, 4);
  buffer.write('WAVEfmt ', 8);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(3, 20);
  buffer.writeUInt16LE(1, 22);
  buffer.writeUInt32LE(RATE, 24);
  buffer.writeUInt32LE(RATE * 4, 28);
  buffer.writeUInt16LE(4, 32);
  buffer.writeUInt16LE(32, 34);
  buffer.write('data', 36);
  buffer.writeUInt32LE(frames * 4, 40);
  for (let framePos = 0; framePos < frames; framePos += 1) {
    buffer.writeFloatLE(sampleAt(framePos / RATE), WAV_HEADER_BYTES + framePos * 4);
  }
  return { name: name, mimeType: 'audio/wav', buffer: buffer };
}

let randomState = 1;
function noise(level) {
  randomState = (randomState * 48271) % 2147483647;
  return level * (2 * randomState / 2147483647 - 1);
}

// Half a second of tone, half a second of pause, with noise in both.
const talkAt = (level) => (second) => noise(level / 20) +
  (second % 1 < 0.5 ? level * Math.sin(2 * Math.PI * 300 * second) : 0);
const talk = wavFile('talk.wav', 12, talkAt(0.3));
const loud = wavFile('loud.wav', 3, talkAt(2));
const steady = wavFile('steady.wav', 4, () => noise(0.1));
const silent = wavFile('silent.wav', 3, () => 0);
const long = wavFile('long.wav', 590, talkAt(0.3));

(async () => {
  const [address, folder] = process.argv.slice(2);
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 }, reducedMotion: 'reduce' });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    // Every start of a sound: where, and its level in the first pause (0.6 to 0.9 s) and its peak.
    await page.addInitScript(() => {
      window.startedSounds = [];
      const start = AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start = function (when, offset) {
        const samples = this.buffer.getChannelData(0);
        const rate = this.buffer.sampleRate;
        let pause = 0;
        for (let pos = Math.round(0.6 * rate); pos < 0.9 * rate; pos += 1) {
          pause = Math.max(pause, Math.abs(samples[pos]));
        }
        window.startedSounds.push({ offset: offset, pause: pause, peak: samples.reduce((most, one) => Math.max(most, Math.abs(one)), 0) });
        return start.apply(this, arguments);
      };
    });
    const el = (id) => page.locator(PREFIX + id);
    const textOf = (id) => el(id).textContent();
    const waitText = (selector, text) => page.waitForFunction(([wantedSelector, wanted]) =>
      document.querySelector(wantedSelector).textContent.includes(wanted), [selector, text], { timeout: 30000 });
    const waitReady = (screen = 'sound-noise') => page.waitForFunction((id) => !document.getElementById(id).disabled, screen + '-submit');
    const open = (hash) => page.goto(new URL(hash, address).href);
    const rowCount = () => el('list').locator('> li').count();
    const isWide = () => page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    const lastStart = () => page.evaluate(() => window.startedSounds[window.startedSounds.length - 1]);
    const startCount = () => page.evaluate(() => window.startedSounds.length);
    const waitPlaying = (id) => page.locator(PREFIX + id + '[aria-label="Pause"]').waitFor();
    const waitPaused = (id) => page.locator(PREFIX + id + '[aria-label="Play"]').waitFor();
    const position = () => el('result-seek').evaluate((slider) => Number(slider.value));
    const side = (name) => page.locator(`label[for="sound-noise-side-${name}"]`);
    const setTheme = (name) => page.evaluate((theme) => document.documentElement.setAttribute('data-bs-theme', theme), name);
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

    // Starts and waits for the result: the text of its figure.
    async function reduce() {
      const before = await rowCount();
      await el('submit').click();
      await page.waitForFunction((count) => document.querySelectorAll('#sound-noise-list > li').length > count &&
        document.getElementById('screen-sound-noise').dataset.screenState === 'ready', before, { timeout: 30000 });
      return textOf('result-figures');
    }

    async function saved(button) {
      const [download] = await Promise.all([page.waitForEvent('download'), el(button).click()]);
      return { name: download.suggestedFilename(), bytes: fs.readFileSync(await download.path()) };
    }

    // From Home, by the tile and with a file.
    await open('#home');
    await page.locator('#home-tile-sound-noise').click();
    await waitText(PREFIX + 'submit-reason', 'Choose a sound file first.');
    await page.locator('#screen-nav a[aria-current="page"]', { hasText: 'Noise' }).waitFor();
    assert(await el('strength-medium').isChecked());
    await screenshot('empty-1280.png');
    await open('#home');
    await page.locator('#home-file-input').setInputFiles(talk);
    await page.locator('[data-file-target="sound-noise"]').click();
    await waitText(PREFIX + 'choice-name', 'talk.wav');
    await waitReady();
    console.log('from Home: OK');

    // The three strengths: each lowers the pauses more.
    let quieterBefore = 0;
    for (const strength of ['light', 'medium', 'strong']) {
      await el('strength-' + strength).check();
      const levels = /^Background noise: −(\d+\.\d) → −(\d+\.\d) dBFS\.$/.exec(await reduce());
      const quieter = levels[2] - levels[1];
      assert(quieter > quieterBefore + 3, strength + ': ' + quieter);
      quieterBefore = quieter;
      assert(await el('warning').isHidden());
      assert.strictEqual(await textOf('result-detail'), strength[0].toUpperCase() + strength.slice(1) + ' · 0:12 · mono');
    }
    const wav = await saved('download');
    assert.strictEqual(wav.name, 'talk-less-noise.wav');
    assert.strictEqual(wav.bytes.readUInt32LE(24), RATE);
    assert.strictEqual(wav.bytes.length, WAV_HEADER_BYTES + 12 * RATE * 2);
    console.log('strengths and saved WAV: OK');

    // Nothing plays by itself. A switch keeps the position, playing or paused.
    assert.strictEqual(await startCount(), 0);
    await el('result-play').click();
    await waitPlaying('result-play');
    const after = await lastStart();
    assert.strictEqual(after.offset, 0);
    await el('result-seek').fill('4');
    await side('before').click();
    const before = await lastStart();
    assert(before.offset >= 4 && before.offset < 5.5, 'position ' + before.offset);
    assert(before.pause > 4 * after.pause);
    await waitPlaying('result-play');
    await setTheme('light');
    await screenshot('light-1280.png');
    await el('result-play').click();
    await waitPaused('result-play');
    const pausedAt = await position();
    const startsBefore = await startCount();
    await side('after').click();
    assert.strictEqual(await startCount(), startsBefore);
    assert.strictEqual(await position(), pausedAt);
    await el('result-play').click();
    assert(Math.abs((await lastStart()).offset - pausedAt) < 0.11);
    assert.strictEqual((await lastStart()).pause, after.pause);
    // The chosen file and the result pause each other.
    await el('play').click();
    await waitPlaying('play');
    await waitPaused('result-play');
    await el('result-play').click();
    await waitPaused('play');
    await el('result-play').click();
    // An earlier strength of the same file can be compared too.
    await el('list').locator('li').nth(2).locator('[data-action="play"]').click();
    await waitPlaying('result-play');
    assert.strictEqual(await textOf('result-detail'), 'Light · 0:12 · mono');
    const light = await lastStart();
    assert(light.offset === 0 && light.pause > after.pause && light.pause < before.pause);
    assert(await el('sides').isVisible());
    assert(await el('before-note').isHidden());
    await el('result-play').click();
    console.log('before and after: OK');

    // MP3, or the reason why not.
    const mp3Reason = await page.evaluate(async () => (await (await fetch('/api/system')).json()).ffmpeg.mp3_unavailable_text);
    if (mp3Reason) {
      assert(await el('save-mp3').isDisabled());
      await waitText(PREFIX + 'mp3-reason', mp3Reason);
    } else {
      const mp3 = await saved('save-mp3');
      assert.strictEqual(mp3.name, 'talk-less-noise.mp3');
      assert(mp3.bytes.length > 1000);
    }
    console.log(mp3Reason ? 'MP3 reason: OK' : 'MP3: OK');

    // The next steps; a busy Transcribe says why.
    await page.evaluate(() => {
      window.realBusyText = webui.fileTargets.transcribe.busyText;
      webui.fileTargets.transcribe.busyText = () => 'Stop the recording first.';
    });
    await el('transcribe').click();
    await waitText(PREFIX + 'next-error', 'Transcribe is busy. Stop the recording first.');
    await page.evaluate(() => {
      webui.fileTargets.transcribe.busyText = window.realBusyText;
    });
    await el('transcribe').click();
    await page.locator('#screen-transcribe').waitFor();
    await waitText('#transcribe-choice-name', 'talk-less-noise.wav');
    await page.goBack();
    await el('add-effect').click();
    await page.locator('#screen-sound-effect').waitFor();
    await waitText('#sound-effect-choice-name', 'talk-less-noise.wav');
    await page.goBack();
    await el('set-loudness').click();
    await page.locator('#screen-sound-loudness').waitFor();
    await waitText('#sound-loudness-choice-name', 'talk-less-noise.wav');
    await waitReady('sound-loudness');
    await page.goBack();
    assert.strictEqual(await textOf('next-error'), '');
    console.log('next steps: OK');

    // Above full scale: Before is as quiet as the result.
    await choose(loud);
    await reduce();
    await side('before').click();
    await el('result-play').click();
    assert((await lastStart()).peak <= 1);
    await el('result-play').click();

    // No pause: the warning shows with the result.
    await choose(steady);
    assert.match(await reduce(), /^Quietest moments: /);
    assert.strictEqual(await textOf('warning'), NO_PAUSE);
    assert(await el('warning').isVisible());
    await screenshot('warning-light-1280.png');
    const steadyId = await el('list').locator('li').first().getAttribute('data-output-id');
    console.log('above full scale and no pause: OK');

    // After a reload Before is gone; the first Play reads the result, again after a failure.
    await open('#sound-noise/' + steadyId);
    await page.reload();
    await waitText(PREFIX + 'result-name', 'steady.wav');
    assert(await el('sides').isHidden());
    await waitText(PREFIX + 'before-note', 'Before cannot be played for this result');
    assert(await el('warning').isVisible());
    assert(await el('strength-strong').isChecked());
    await waitText(PREFIX + 'submit-reason', 'Choose a sound file first.');
    await page.route('**/' + steadyId + '.wav*', (route) => route.fulfill({ status: 500, body: '' }));
    await el('result-play').click();
    await waitText(PREFIX + 'play-error', 'The sound could not be read. Press Play to try again.');
    await page.unroute('**/' + steadyId + '.wav*');
    await el('result-play').click();
    await waitPlaying('result-play');
    assert.strictEqual(await textOf('play-error'), '');
    // While the chosen file plays, a result that must be read first takes over too.
    await page.reload();
    await waitText(PREFIX + 'result-name', 'steady.wav');
    await choose(talk);
    await page.route('**/' + steadyId + '.wav*', (route) => setTimeout(() => route.continue(), 500));
    await el('play').click();
    await waitPlaying('play');
    await el('result-play').click();
    await waitPlaying('result-play');
    await waitPaused('play');
    await page.unroute('**/' + steadyId + '.wav*');
    await open('#home');
    await open('#sound-noise');
    await waitPaused('result-play');
    console.log('reload: OK');

    // A silent file fails and leaves the shown result alone; Stop keeps nothing.
    const rows = await rowCount();
    await choose(silent);
    await el('submit').click();
    await waitText(PREFIX + 'error-text', 'This sound is silent, so there is no noise to remove. Choose another file.');
    assert.strictEqual(await textOf('error-title'), 'The noise was not reduced.');
    await choose(long);
    await el('submit').click();
    await page.waitForFunction(() => /noise/.test(document.getElementById('sound-noise-progress-text').textContent));
    await el('stop').click();
    await page.waitForFunction(() => ['ready', 'failed'].includes(document.getElementById('screen-sound-noise').dataset.screenState));
    assert.strictEqual(await rowCount(), rows);
    console.log('silent sound and Stop: OK');

    // Narrow, light and dark: the warning is in sight when the result comes.
    await page.setViewportSize({ width: 400, height: 900 });
    await choose(steady);
    await reduce();
    assert(await el('warning').evaluate((warning) => {
      const box = warning.getBoundingClientRect();
      return box.top >= 0 && document.elementFromPoint(200, box.bottom - 2) === warning;
    }));
    for (const theme of ['light', 'dark']) {
      await setTheme(theme);
      assert(!await isWide());
      await screenshot('warning-' + theme + '-400.png');
    }
    await el('list').locator(`[data-output-id="${steadyId}"] [data-action="play"]`).click();
    await waitPlaying('result-play');
    assert(!await isWide());
    await screenshot('row-dark-400.png');
    await page.setViewportSize({ width: 1280, height: 1000 });
    await screenshot('dark-1280.png');

    // Results lists it and leads back to it; without a result nothing plays on.
    await open('#results/sound_noise');
    const row = page.locator('#screen-results a[href="#sound-noise/' + steadyId + '"]');
    await row.waitFor();
    assert((await row.textContent()).includes('Reduce Background Noise'));
    await row.click();
    await waitText(PREFIX + 'result-name', 'steady.wav');
    await el('result-play').click();
    await waitPlaying('result-play');
    for (let left = await rowCount(); left > 0; left -= 1) {
      await el('delete').click();
      await page.locator('#confirm-dialog-accept').click();
      await page.waitForFunction((count) => document.querySelectorAll('#sound-noise-list > li').length === count, left - 1);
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
