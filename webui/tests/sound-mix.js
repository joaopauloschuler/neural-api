/*
 * sound-mix.js -- checks the Put Music behind a Voice screen in a browser: the two boxes by button and by drop, the reasons that
 * keep the button off, repeated and cut music, a mix that is turned down, the saved WAV, one player at a time, "Add music…" on
 * Speak and "Put behind a voice…" on Music, a clip that comes during an upload, a failed upload of the music, a silent sound,
 * Stop, reload, Results, light and dark at 400 px. No model is needed: the test writes the clips of Speak and Music. Run:
 * node webui/tests/sound-mix.js http://127.0.0.1:PORT/ DATA_DIR [FOLDER]  (a server of its own with a throwaway --data-dir, that
 * DATA_DIR; FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const PREFIX = '#sound-mix-';
const WAV_HEADER_BYTES = 44;
const MIX_RATE = 48000;
const MODEL = { id: 'm', name: 'Model M' };
const SPEECH_ID = '20260102-030405-006';
const MUSIC_ID = '20260102-030405-007';

// A 16-bit WAV file with a tone of this level and frequency.
function wavFile(name, seconds, rate, channelCount, level, frequency) {
  const frames = Math.round(seconds * rate);
  const frameBytes = channelCount * 2;
  const buffer = Buffer.alloc(WAV_HEADER_BYTES + frames * frameBytes);
  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(buffer.length - 8, 4);
  buffer.write('WAVEfmt ', 8);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(channelCount, 22);
  buffer.writeUInt32LE(rate, 24);
  buffer.writeUInt32LE(rate * frameBytes, 28);
  buffer.writeUInt16LE(frameBytes, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write('data', 36);
  buffer.writeUInt32LE(frames * frameBytes, 40);
  for (let framePos = 0; framePos < frames; framePos += 1) {
    const sample = Math.round(level * Math.sin(2 * Math.PI * frequency * framePos / rate) * 32767);
    for (let channelPos = 0; channelPos < channelCount; channelPos += 1) {
      buffer.writeInt16LE(sample, WAV_HEADER_BYTES + framePos * frameBytes + channelPos * 2);
    }
  }
  return { name: name, mimeType: 'audio/wav', buffer: buffer };
}

const talk = wavFile('talk.wav', 5, 24000, 1, 0.1, 440);
const loudTalk = wavFile('loud.wav', 3, 24000, 1, 0.99, 440);
const longTalk = wavFile('long.wav', 280, 24000, 1, 0.1, 440);
const shortSong = wavFile('short-song.wav', 2, 44100, 2, 0.3, 1000);
const longSong = wavFile('long-song.wav', 8, 44100, 2, 0.3, 1000);
const silent = wavFile('silent.wav', 3, 24000, 1, 0, 440);

function writeClip(dataDir, kind, id, wav, settings) {
  const folder = path.join(dataDir, 'outputs', kind);
  fs.mkdirSync(folder, { recursive: true });
  fs.writeFileSync(path.join(folder, id + '.wav'), wav.buffer);
  fs.writeFileSync(path.join(folder, id + '.json'), JSON.stringify({ id: id, kind: kind, file: id + '.wav', created_ms: Date.now(),
    bytes: wav.buffer.length, model: MODEL, settings: settings, info: { duration_seconds: 4 } }));
}

(async () => {
  const [address, dataDir, folder] = process.argv.slice(2);
  writeClip(dataDir, 'speech', SPEECH_ID, wavFile('', 4, 24000, 1, 0.1, 440), { text: 'Hello' });
  writeClip(dataDir, 'music', MUSIC_ID, wavFile('', 3, 32000, 1, 0.3, 1000), { prompt: 'A slow piano' });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1100 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const waitText = (id, text) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: 30000 });
    const waitReady = () => page.waitForFunction(() => !document.getElementById('sound-mix-submit').disabled);
    const open = (hash) => page.goto(new URL(hash, address).href);
    const rowCount = () => el('list').locator('li').count();
    const figures = () => el('result-figures').locator('li').allTextContents();
    const isWide = () => page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    const screenshot = async (name) => {
      if (folder) {
        await page.screenshot({ path: path.join(folder, name), fullPage: true });
      }
    };

    async function choose(side, file) {
      await el(side + '-file').setInputFiles(file);
      await waitText(side + '-choice-name', file.name);
      await page.waitForFunction((id) => /^\d/.test(document.getElementById(id).textContent), 'sound-mix-' + side + '-choice-size');
    }

    // Drops a file on the element; gives whether the page kept it from the browser.
    function drop(selector, file) {
      return page.evaluate(([target, name, base64]) => {
        const transfer = new DataTransfer();
        transfer.items.add(new File([Uint8Array.from(atob(base64), (one) => one.charCodeAt(0))], name, { type: 'audio/wav' }));
        const init = { dataTransfer: transfer, bubbles: true, cancelable: true };
        document.querySelector(target).dispatchEvent(new DragEvent('dragover', init));
        const isOver = document.querySelectorAll('#screen-sound-mix .file-choice-drop[data-drop-over]').length;
        const event = new DragEvent('drop', init);
        document.querySelector(target).dispatchEvent(event);
        return { isKept: event.defaultPrevented, boxesOver: isOver };
      }, [selector, file.name, file.buffer.toString('base64')]);
    }

    async function mix() {
      const before = await rowCount();
      await el('submit').click();
      await page.waitForFunction((count) => document.querySelectorAll('#sound-mix-list > li').length > count &&
        document.getElementById('screen-sound-mix').dataset.screenState === 'ready', before, { timeout: 30000 });
      return figures();
    }

    // The reasons, and a file for each box by its button.
    await open('#home');
    await page.locator('#home-tile-sound-mix').click();
    await page.locator('#screen-nav a[aria-current="page"]', { hasText: 'Mix' }).waitFor();
    await waitText('submit-reason', 'Choose the voice first.');
    await screenshot('empty-1280.png');
    await choose('voice', talk);
    await waitText('submit-reason', 'Choose the music first.');
    await el('music-file').setInputFiles({ name: 'text.wav', mimeType: 'audio/wav', buffer: Buffer.from('no sound') });
    await waitText('submit-reason', 'Music: This sound file cannot be read by this browser.');
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), el('music-choose-other').click()]);
    await chooser.setFiles(shortSong);
    await waitReady();
    assert.strictEqual(await el('voice-choice-name').textContent(), 'talk.wav');
    assert.strictEqual(await el('submit-reason').textContent(), '');
    assert(await el('below-18').isChecked());
    console.log('files and reasons: OK');

    // Repeated music: the lines and the saved file.
    assert.deepStrictEqual(await mix(), ['The music is 18 dB below the voice.', 'The music was repeated.']);
    assert.strictEqual(await el('result-name').textContent(), 'talk.wav with short-song.wav');
    assert.strictEqual(await el('result-detail').textContent(), '0:05 · stereo');
    const [download] = await Promise.all([page.waitForEvent('download'), el('download').click()]);
    assert.strictEqual(download.suggestedFilename(), 'talk-with-music.wav');
    const wav = fs.readFileSync(await download.path());
    assert.strictEqual(wav.readUInt16LE(22), 2);
    assert.strictEqual(wav.readUInt32LE(24), MIX_RATE);
    assert(Math.abs((wav.length - WAV_HEADER_BYTES) / 4 - 5 * MIX_RATE) <= 1);
    await screenshot('result-1280.png');
    console.log('repeated music and saved WAV: OK');

    // One player at a time.
    const resultPlayer = el('result-player');
    const playing = async () => [
      await el('voice-play').getAttribute('aria-label') === 'Pause', await el('music-play').getAttribute('aria-label') === 'Pause',
      !await resultPlayer.evaluate((player) => player.paused)];
    assert.deepStrictEqual(await playing(), [false, false, false]);
    await el('voice-play').click();
    assert.deepStrictEqual(await playing(), [true, false, false]);
    await el('music-play').click();
    assert.deepStrictEqual(await playing(), [false, true, false]);
    await resultPlayer.evaluate((player) => player.play());
    assert.deepStrictEqual(await playing(), [false, false, true]);
    await el('voice-play').click();
    assert.deepStrictEqual(await playing(), [true, false, false]);
    await el('voice-play').click();
    console.log('one player at a time: OK');

    // Drops: each box takes its own, and beside them nothing happens. Then cut music and a mix that is turned down.
    assert.deepStrictEqual(await drop(PREFIX + 'music-drop', longSong), { isKept: true, boxesOver: 1 });
    await waitText('music-choice-name', 'long-song.wav');
    assert.deepStrictEqual(await drop(PREFIX + 'voice-drop', loudTalk), { isKept: true, boxesOver: 1 });
    await waitText('voice-choice-name', 'loud.wav');
    assert.deepStrictEqual(await drop(PREFIX + 'result', talk), { isKept: true, boxesOver: 0 });
    await waitReady();
    assert.strictEqual(await el('voice-choice-name').textContent(), 'loud.wav');
    assert.strictEqual(await el('music-choice-name').textContent(), 'long-song.wav');
    await el('below-12').check();
    const loudLines = await mix();
    assert.deepStrictEqual(loudLines.slice(0, 2), ['The music is 12 dB below the voice.', 'The music was cut.']);
    assert.match(loudLines[2], /^Everything was made \d\.\d dB quieter, so that no peak goes over −1 dBTP\.$/);
    assert.strictEqual(loudLines.length, 3);
    console.log('drops, cut music and loud voice: OK');

    // A reload of the result's address keeps the result and the level, not the files.
    const loudId = await el('list').locator('li').first().getAttribute('data-output-id');
    await open('#sound-mix/' + loudId);
    await page.reload();
    await waitText('result-name', 'loud.wav with long-song.wav');
    assert.deepStrictEqual(await figures(), loudLines);
    assert(await el('below-12').isChecked());
    await waitText('submit-reason', 'Choose the voice first.');

    // From Speak and Music: a failed read says so, a second press reads once, and the other sound stays.
    const addMusic = page.locator('#speak-add-music');
    await open('#speak/' + SPEECH_ID);
    await page.route('**/' + SPEECH_ID + '.wav*', (route) => route.fulfill({ status: 500, body: '' }));
    await addMusic.click();
    await page.locator('#speak-add-music-error', { hasText: 'The clip could not be read. Try again.' }).waitFor();
    await page.unroute('**/' + SPEECH_ID + '.wav*');
    let readCount = 0;
    await page.route('**/' + SPEECH_ID + '.wav*', async (route) => {
      readCount += route.request().resourceType() === 'fetch' ? 1 : 0;
      await route.continue();
    });
    await screenshot('speak-1280.png');
    await addMusic.evaluate((button) => {
      button.click();
      button.click();
    });
    await waitText('voice-choice-name', 'speech-' + SPEECH_ID + '.wav');
    await waitText('submit-reason', 'Choose the music first.');
    assert.strictEqual(readCount, 1);
    assert.strictEqual(await page.locator('#speak-add-music-error').textContent(), '');
    await open('#music/' + MUSIC_ID);
    await page.locator('#music-behind-voice').waitFor();
    await screenshot('music-1280.png');
    await page.locator('#music-behind-voice').click();
    await waitText('music-choice-name', 'music-' + MUSIC_ID + '.wav');
    await waitReady();
    assert.strictEqual(await el('voice-choice-name').textContent(), 'speech-' + SPEECH_ID + '.wav');
    assert.deepStrictEqual(await mix(), ['The music is 12 dB below the voice.', 'The music was repeated.']);
    assert.strictEqual(await el('result-detail').textContent(), '0:04 · mono');
    console.log('from Speak and Music: OK');

    // The music's upload fails: the voice's is deleted, and both stay chosen. Both boxes are locked meanwhile, and a clip that
    // comes from Speak waits for the end.
    const deleted = [];
    page.on('request', (request) => {
      if (request.method() === 'DELETE') {
        deleted.push(new URL(request.url()).pathname);
      }
    });
    const uploads = [];
    let failMusic = null;
    await page.route('**/api/uploads/audio', async (route) => {
      if (uploads.length === 1) {
        failMusic = () => route.fulfill({ status: 500, json: { error: { code: 'internal', message: 'The disk is full.' } } });
        return;
      }
      const response = await route.fetch();
      uploads.push((await response.json()).upload.id);
      await route.fulfill({ response: response });
    });
    await choose('voice', talk);
    await choose('music', shortSong);
    await el('submit').click();
    await waitText('music-send-status', 'Sending the sound…');
    for (const id of ['voice-choose-other', 'music-choose-other']) {
      assert(await el(id).isDisabled());
    }
    await waitText('voice-choose-reason', 'Wait until the sound has been sent.');
    assert.deepStrictEqual(await drop(PREFIX + 'voice-drop', loudTalk), { isKept: true, boxesOver: 0 });
    await screenshot('sending-1280.png');
    await open('#speak/' + SPEECH_ID);
    await addMusic.click();
    await page.locator('#screen-sound-mix').waitFor();
    assert.strictEqual(await el('voice-choice-name').textContent(), 'talk.wav');
    failMusic();
    await waitText('error-text', 'The disk is full.');
    assert.strictEqual(await el('error-title').textContent(), 'The sounds were not mixed.');
    await waitText('voice-choice-name', 'speech-' + SPEECH_ID + '.wav');
    assert.strictEqual(await el('music-choice-name').textContent(), 'short-song.wav');
    assert.deepStrictEqual(deleted, ['/api/uploads/' + uploads[0]]);
    await page.unroute('**/api/uploads/audio');
    await waitReady();
    console.log('failed upload and clip during an upload: OK');

    // The server's sentence for a silent sound; Stop keeps nothing.
    const rowsBefore = await rowCount();
    await choose('music', silent);
    await waitReady();
    await el('submit').click();
    await waitText('error-text', 'The music is silent. Choose another file.');
    await choose('voice', longTalk);
    await choose('music', shortSong);
    await waitReady();
    await el('submit').click();
    await el('stop').click();
    await page.waitForFunction(() => ['ready', 'failed'].includes(document.getElementById('screen-sound-mix').dataset.screenState));
    assert.strictEqual(await rowCount(), rowsBefore);
    console.log('silent music and Stop: OK');

    // Light, dark and narrow, then Results and Delete.
    await page.setViewportSize({ width: 400, height: 900 });
    assert(!await isWide());
    for (const theme of ['dark', 'light']) {
      await page.evaluate((name) => document.documentElement.setAttribute('data-bs-theme', name), theme);
      await screenshot(theme + '-400.png');
    }
    await page.setViewportSize({ width: 1280, height: 1100 });
    await screenshot('light-1280.png');
    await open('#results/sound_mix');
    const row = page.locator('#screen-results a[href="#sound-mix/' + loudId + '"]');
    await row.waitFor();
    assert((await row.textContent()).includes('Put Music behind a Voice'));
    await row.click();
    await waitText('result-name', 'loud.wav with long-song.wav');
    await el('delete').click();
    await page.locator('#confirm-dialog-accept').click();
    await page.waitForFunction((count) => document.querySelectorAll('#sound-mix-list > li').length === count, rowsBefore - 1);
    console.log('400 px, Results and Delete: OK');

    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
