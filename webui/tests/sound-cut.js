/*
 * sound-cut.js -- checks the Cut a Sound screen in a browser: From and To with their refusals and the player position,
 * keep and remove with exact lengths and no click, long files, the form during an upload, WAV, MP3, Rename, Keep, reload,
 * Home, Results, a narrow window, the way in from the other sound screens and the ways out of the result. Run:
 * node webui/tests/sound-cut.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir;
 * FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const PREFIX = '#sound-cut-';
const WAV_HEADER_BYTES = 44;
const FADE_SECONDS = 0.005;

// A 16-bit WAV file; sampleAt(second) gives the sample of all channels, -1 to 1.
function wavFile(name, frames, rate, channels, sampleAt) {
  const buffer = Buffer.alloc(WAV_HEADER_BYTES + frames * channels * 2);
  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(buffer.length - 8, 4);
  buffer.write('WAVEfmt ', 8);
  [[16, 16, 4], [20, 1, 2], [22, channels, 2], [24, rate, 4], [28, rate * channels * 2, 4], [32, channels * 2, 2], [34, 16, 2]]
    .forEach(([at, value, bytes]) => buffer.writeUIntLE(value, at, bytes));
  buffer.write('data', 36);
  buffer.writeUInt32LE(buffer.length - WAV_HEADER_BYTES, 40);
  for (let framePos = 0; framePos < frames; framePos += 1) {
    const sample = Math.round(sampleAt(framePos / rate) * 32767);
    for (let channelPos = 0; channelPos < channels; channelPos += 1) {
      buffer.writeInt16LE(sample, WAV_HEADER_BYTES + (framePos * channels + channelPos) * 2);
    }
  }
  return { name: name, mimeType: 'audio/wav', buffer: buffer };
}

function readWav(bytes) {
  const channels = bytes.readUInt16LE(22);
  const frames = (bytes.length - WAV_HEADER_BYTES) / (channels * 2);
  const samples = Array.from({ length: frames }, (unused, framePos) => bytes.readInt16LE(WAV_HEADER_BYTES + framePos * channels * 2));
  return { channels: channels, rate: bytes.readUInt32LE(24), samples: samples };
}

// The largest step from one sample to the next.
const largestStep = (samples) => samples.reduce((largest, sample, pos) =>
  pos ? Math.max(largest, Math.abs(sample - samples[pos - 1])) : 0, 0);
const isNear = (sample, wanted) => Math.abs(sample - wanted) <= 1;

// Three seconds and a bit, first high, then low: a cut without fades would jump.
const RATE = 44100;
const TALK_FRAMES = 3 * RATE + 321;
const talk = wavFile('talk.wav', TALK_FRAMES, RATE, 2, (second) => second < 1.5 ? 0.5 : -0.5);
const long = wavFile('long.wav', 660 * 8000, 8000, 1, (second) => 0.2 * Math.sin(2 * Math.PI * 200 * second));

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const textOf = (id) => el(id).textContent();
    const waitText = (id, text) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: 30000 });
    const screenshot = async (name) => {
      if (process.argv[3]) {
        await page.screenshot({ path: path.join(process.argv[3], name), fullPage: true });
      }
    };

    async function choose(file) {
      await el('file').setInputFiles(file);
      await waitText('choice-name', file.name);
      await el('part').waitFor();
    }

    async function setPart(action, from, to) {
      await el('action-' + action).check();
      await el('part-start').fill(from);
      await el('part-end').fill(to);
    }

    // The WAV of a new result.
    async function cut(action, from, to) {
      const before = await el('list').locator('li').count();
      await setPart(action, from, to);
      await el('submit').click();
      await page.waitForFunction((count) => document.querySelectorAll('#sound-cut-list > li').length > count &&
        document.getElementById('screen-sound-cut').dataset.screenState === 'ready', before, { timeout: 30000 });
      return readWav((await saved('download')).bytes);
    }

    async function saved(button) {
      const [download] = await Promise.all([page.waitForEvent('download'), el(button).click()]);
      return { name: download.suggestedFilename(), bytes: fs.readFileSync(await download.path()) };
    }

    // From Home, with the whole sound marked and nothing cut yet.
    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-sound-cut').waitFor();
    await page.locator('#home-file-input').setInputFiles(talk);
    await page.locator('[data-file-target="sound-cut"]').click();
    await waitText('choice-name', 'talk.wav');
    await el('part').waitFor();
    assert.strictEqual(await el('part-start').inputValue(), '0:00');
    assert.strictEqual(await el('part-end').inputValue(), '0:04');
    assert.strictEqual(await textOf('submit-reason'), 'This keeps the whole sound. Change From or To.');
    console.log('from Home: OK');

    // Refusals.
    for (const [action, from, to, reason, box] of [
      ['remove', '0:00', '0:04', 'This removes the whole sound. Choose a shorter part.', 'end'],
      ['remove', '0.05', '', 'Less than a tenth of a second would be left. Choose a shorter part.', 'end'],
      ['keep', '1', '1.05', 'The part must be at least a tenth of a second long.', 'end'],
      ['keep', 'one', '2', 'From must be a time such as 90, 1:30 or 1:02:03, or empty for the sound\'s start.', 'start'],
      ['keep', '3:00', '', 'From must be before the end of the sound (0:03.01).', 'start'],
      ['keep', '1', '5', 'To is past the end of the sound (0:04).', 'end'],
      ['keep', '2', '1', 'Choose a To time later than From.', 'end']]) {
      await setPart(action, from, to);
      assert.strictEqual(await textOf('submit-reason'), reason);
      assert(await el('submit').isDisabled());
      assert.strictEqual(await el('part-' + box).getAttribute('aria-invalid'), 'true');
    }
    console.log('refusals: OK');

    // Keep: exact length, faded at both new edges only.
    const fadeFrames = Math.round(FADE_SECONDS * RATE);
    const high = Math.round(0.5 * 32767);
    const kept = await cut('keep', '0:00.5', '2');
    assert.deepStrictEqual([kept.channels, kept.rate, kept.samples.length], [2, RATE, 1.5 * RATE]);
    assert.strictEqual(kept.samples[0], 0);
    assert.strictEqual(kept.samples[kept.samples.length - 1], 0);
    assert(isNear(kept.samples[fadeFrames], high) && isNear(kept.samples[kept.samples.length - 1 - fadeFrames], -high));
    assert.strictEqual(await textOf('result-detail'), 'Kept 0:00.5–0:02 · 0:02 · stereo');
    assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'sound-cut-download');
    await screenshot('cut-1280.png');
    // Up to the shown end: the last sample stays.
    const tail = await cut('keep', '2', '0:04');
    assert.strictEqual(tail.samples.length, TALK_FRAMES - 2 * RATE);
    assert(tail.samples[0] === 0 && isNear(tail.samples[tail.samples.length - 1], -high));

    // Remove: the join is quiet, and the original start and end stay.
    const joined = await cut('remove', '1', '2');
    assert.strictEqual(joined.samples.length, TALK_FRAMES - RATE);
    assert(isNear(joined.samples[0], high) && isNear(joined.samples[joined.samples.length - 1], -high));
    assert(isNear(joined.samples[RATE - fadeFrames - 1], high) && isNear(joined.samples[RATE + fadeFrames], -high));
    assert(largestStep(joined.samples) < 200, 'step ' + largestStep(joined.samples));
    assert.strictEqual(await textOf('result-detail'), 'Removed 0:01–0:02 · 0:02 · stereo');
    // At the start there is nothing before the part.
    const headless = await cut('remove', '', '1');
    assert.strictEqual(headless.samples.length, TALK_FRAMES - RATE);
    assert(headless.samples[0] === 0 && isNear(headless.samples[headless.samples.length - 1], -high));
    console.log('keep and remove: OK');

    // The player position, and the two players never at once.
    await el('seek').evaluate((slider) => {
      slider.value = '1.5';
      slider.dispatchEvent(new Event('input', { bubbles: true }));
      slider.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await el('part-start-player').click();
    assert.strictEqual(await el('part-start').inputValue(), '0:01.5');
    const resultPlayer = el('result-player');
    await el('play').click();
    await resultPlayer.evaluate((player) => player.play());
    await page.locator(PREFIX + 'play[aria-label="Play"]').waitFor();
    await el('play').click();
    assert(await resultPlayer.evaluate((player) => player.paused));
    await el('play').click();
    console.log('player position: OK');

    // Another file starts again; 11 minutes give one minute.
    await choose(long);
    assert.strictEqual(await el('part-start').inputValue(), '0:00');
    assert.strictEqual(await el('part-end').inputValue(), '10:00');
    await setPart('keep', '0:10', '10:30');
    assert.strictEqual(await textOf('submit-reason'), 'The part is 10:20 long; at most 10:00 can be saved. Choose a shorter part.');
    await setPart('remove', '1:00', '1:10');
    assert.strictEqual(await textOf('submit-reason'), '10:50 would be left; at most 10:00 can be saved. Choose a longer part.');
    let sendUpload = null;
    await page.route('**/api/uploads/audio', (route) => {
      sendUpload = () => route.continue();
    });
    await setPart('keep', '10:00', '');
    await el('submit').click();
    await waitText('send-status', 'Sending the sound…');
    assert(await el('part-start').isDisabled() && await el('action-remove').isDisabled());
    while (!sendUpload) {
      await page.waitForTimeout(50);
    }
    sendUpload();
    await waitText('result-detail', 'Kept 10:00–11:00 · 1:00 · mono');
    await page.unroute('**/api/uploads/audio');
    assert(await el('part-start').isEnabled());
    const minute = await saved('download');
    assert.strictEqual(minute.name, 'long-cut.wav');
    assert.strictEqual(minute.bytes.length, WAV_HEADER_BYTES + 60 * 8000 * 2);
    // One sample without a finite value would turn the whole result down to silence.
    const broken = wavFile('broken.wav', RATE, RATE, 2, () => 0.5);
    broken.buffer.writeUInt16LE(3, 20);
    broken.buffer.writeUInt32LE(RATE * 8, 28);
    broken.buffer.writeUInt16LE(8, 32);
    broken.buffer.writeUInt16LE(32, 34);
    for (let bytePos = WAV_HEADER_BYTES; bytePos < broken.buffer.length; bytePos += 4) {
      broken.buffer.writeFloatLE(bytePos === WAV_HEADER_BYTES + 8000 ? Infinity : 0.5, bytePos);
    }
    await el('file').setInputFiles(broken);
    await waitText('submit-reason', 'This sound is far above full scale.');
    assert(await el('part').isHidden());
    // Over 30 minutes nothing can be cut.
    await el('file').setInputFiles(wavFile('hour.wav', 1801 * 8000, 8000, 1, () => 0));
    await waitText('submit-reason', 'This sound is 30:01 long; at most 30:00 can be read here.');
    assert(await el('part').isHidden());
    console.log('long files and upload: OK');

    // MP3, or the reason why not.
    const mp3Reason = await page.evaluate(async () => (await (await fetch('/api/system')).json()).ffmpeg.mp3_unavailable_text);
    if (mp3Reason) {
      assert(await el('save-mp3').isDisabled());
      await waitText('mp3-reason', mp3Reason);
    } else {
      const mp3 = await saved('save-mp3');
      assert.strictEqual(mp3.name, 'long-cut.mp3');
      assert(mp3.bytes.length > 1000);
    }
    console.log(mp3Reason ? 'MP3 reason: OK' : 'MP3: OK');

    // Rename and Keep of the result, then a reload of its address.
    const panel = el('result-body');
    await panel.getByRole('button', { name: 'Keep', exact: true }).click();
    await panel.getByRole('button', { name: /^Rename/ }).click();
    await page.keyboard.press('Control+A');
    await page.keyboard.type('Last minute');
    await page.keyboard.press('Enter');
    await waitText('result-name', 'Last minute');
    const minuteId = await el('list').locator('li').first().getAttribute('data-output-id');
    await page.goto(new URL('#sound-cut/' + minuteId, process.argv[2]).href);
    await page.reload();
    await waitText('result-name', 'Last minute');
    await panel.locator('[aria-pressed="true"]').first().waitFor();
    assert.strictEqual((await saved('download')).name, 'Last minute.wav');
    assert.strictEqual(await textOf('submit-reason'), 'Choose a sound file first.');
    assert(await el('part').isHidden());
    console.log('Rename, Keep and reload: OK');

    // "Cut this sound…" for a sound that is only too long for the screen it was chosen on.
    const open = (hash) => page.goto(new URL(hash, process.argv[2]).href);
    const tooLong = (name, minutes, channels) => wavFile(name, minutes * 60 * 8000 + 8000, 8000, channels, () => 0.1);
    for (const prefix of ['sound-check', 'sound-loudness', 'sound-noise', 'sound-mix-voice', 'sound-mix-music']) {
      const cutFirst = page.locator('#' + prefix + '-cut-first');
      const reason = '#' + (prefix.startsWith('sound-mix') ? 'sound-mix' : prefix) + '-submit-reason';
      const waitReason = (text) => page.waitForFunction(([selector, wanted]) =>
        document.querySelector(selector).textContent.endsWith(wanted), [reason, text], { timeout: 30000 });
      await open('#' + (prefix.startsWith('sound-mix') ? 'sound-mix' : prefix));
      if (prefix === 'sound-mix-music') {
        await page.locator('#sound-mix-voice-file').setInputFiles(talk);
      }
      const file = page.locator('#' + prefix + '-file');
      await file.setInputFiles(talk);
      await page.waitForFunction((id) => /^\d/.test(document.getElementById(id).textContent), prefix + '-choice-size');
      assert(await cutFirst.isHidden());
      await file.setInputFiles(tooLong('hour.wav', 30, 1));
      await waitReason('This sound is 30:01 long; at most 10:00 can be read here. Choose a shorter sound.');
      assert(await cutFirst.isHidden());
      const name = prefix + '.wav';
      await file.setInputFiles(Object.assign({}, long, { name: name }));
      await waitReason('This sound is 11:00 long; at most 10:00 can be read here. Choose a shorter sound, or cut this one first.');
      if (prefix === 'sound-check' || prefix === 'sound-mix-music') {
        await screenshot('way-in-' + prefix + '.png');
      }
      await page.locator('#' + prefix + '-choose-other').focus();
      await page.keyboard.press('Tab');
      assert.strictEqual(await page.evaluate(() => document.activeElement.id), prefix + '-cut-first');
      await page.keyboard.press('Enter');
      await page.locator('#screen-sound-cut').waitFor();
      await waitText('choice-name', name);
      await el('part').waitFor();
      assert.strictEqual(await el('part-end').inputValue(), '10:00');
    }
    assert(await el('cut-first').isHidden());
    // The same file again keeps the marked part.
    await el('part-start').fill('5:00');
    await page.goBack();
    await page.locator('#sound-mix-music-cut-first').click();
    await page.locator('#screen-sound-cut').waitFor();
    assert.strictEqual(await el('part-start').inputValue(), '5:00');

    // A file that comes while Cut a Sound sends another one is taken after that.
    await page.goBack();
    await page.locator('#sound-mix-music-file').setInputFiles(Object.assign({}, long, { name: 'waiting.wav' }));
    await page.locator('#sound-mix-music-cut-first').waitFor();
    await page.goForward();
    let sendWaiting = null;
    await page.route('**/api/uploads/audio', (route) => {
      sendWaiting = () => route.continue();
    });
    await setPart('keep', '10:00', '');
    await el('submit').click();
    while (!sendWaiting) {
      await page.waitForTimeout(50);
    }
    await page.goBack();
    await page.locator('#sound-mix-music-cut-first').click();
    await page.locator('#screen-sound-cut').waitFor();
    assert.strictEqual(await textOf('choice-name'), 'sound-mix-music.wav');
    sendWaiting();
    await waitText('choice-name', 'waiting.wav');
    await page.unroute('**/api/uploads/audio');
    await waitText('result-name', 'sound-mix-music.wav');
    await el('part').waitFor();
    console.log('ways in: OK');

    // The result goes on to the other screens; a busy one says why.
    await page.evaluate(() => {
      window.realBusyText = webui.fileTargets['sound-noise'].busyText;
      webui.fileTargets['sound-noise'].busyText = () => 'Wait until the sound has been sent.';
    });
    await el('reduce-noise').click();
    await waitText('next-error', 'Reduce Background Noise is busy. Wait until the sound has been sent.');
    await screenshot('ways-out.png');
    await page.evaluate(() => {
      webui.fileTargets['sound-noise'].busyText = window.realBusyText;
    });
    for (const [button, screen] of [['reduce-noise', 'sound-noise'], ['transcribe', 'transcribe'], ['add-effect', 'sound-effect'],
      ['set-loudness', 'sound-loudness']]) {
      await el(button).click();
      await page.locator('#screen-' + screen).waitFor();
      await page.waitForFunction((id) => document.getElementById(id).textContent === 'sound-mix-music-cut.wav', screen + '-choice-name');
      await page.goBack();
      await page.locator('#screen-sound-cut').waitFor();
      assert.strictEqual(await textOf('next-error'), '');
    }
    console.log('ways out: OK');

    // Narrow: no sideways scrolling.
    await page.setViewportSize({ width: 400, height: 900 });
    await choose(talk);
    await setPart('remove', '1', '2');
    assert(!await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth));
    await screenshot('cut-400.png');

    // Results lists it and leads back to it.
    await page.goto(new URL('#results/sound_cut', process.argv[2]).href);
    const row = page.locator('#screen-results a[href="#sound-cut/' + minuteId + '"]');
    await row.waitFor();
    assert((await row.textContent()).includes('Cut a Sound'));
    await row.click();
    await waitText('result-name', 'Last minute');
    await el('delete').click();
    await page.locator('#confirm-dialog-accept').click();
    await page.waitForFunction(() => document.querySelectorAll('#sound-cut-list > li').length === 5);
    console.log('400 px, Results and delete: OK');

    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
