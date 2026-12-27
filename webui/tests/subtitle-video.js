/*
 * subtitle-video.js -- checks in a browser that the video of Add subtitles to a video goes when a text of another recording is
 * opened: at once, or after the answer when a request is sending it, which keeps its own text. Needs ffmpeg but no model: the
 * test writes the texts. Run:
 * node webui/tests/subtitle-video.js http://127.0.0.1:PORT/ DATA_DIR (a server of its own with a throwaway --data-dir, that DATA_DIR)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { chromium } = require('playwright');

const PREFIX = '#subtitle-video-';
const UPLOAD_ROUTE = '**/api/uploads/subtitle-video';
const TEXTS_ROUTE = '**/api/outputs/transcript?limit=200';
const REQUEST_ROUTE = '**/api/subtitle-video';
const TALK = { kind: 'transcript', screen: 'transcribe', id: '20260102-030405-001', text: 'The talk',
  settings: { source: { kind: 'upload', name: 'talk.mp3' } } };
const TALK_IN_GERMAN = { kind: 'translation', screen: 'translate', id: '20260102-030405-002', text: 'Der Vortrag',
  settings: { text: 'The talk', source_language: 'en', target_language: 'de',
    source: { kind: 'transcript', id: TALK.id, name: 'talk.mp3' } } };
const FILM = { kind: 'translation', screen: 'translate', id: '20260102-030405-003', text: 'Der Film',
  settings: { text: 'The film', source_language: 'en', target_language: 'de',
    source: { kind: 'upload', name: 'film.srt' } } };

function writeText(dataDir, one) {
  const folder = path.join(dataDir, 'outputs', one.kind);
  const content = one.text + '\n';
  fs.mkdirSync(folder, { recursive: true });
  fs.writeFileSync(path.join(folder, one.id + '.txt'), content);
  fs.writeFileSync(path.join(folder, one.id + '.srt'), '1\n00:00:00,000 --> 00:00:01,000\n' + one.text + '\n\n');
  fs.writeFileSync(path.join(folder, one.id + '.vtt'), 'WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n' + one.text + '\n\n');
  fs.writeFileSync(path.join(folder, one.id + '.json'), JSON.stringify({ id: one.id, kind: one.kind, file: one.id + '.txt',
    companions: { srt: one.id + '.srt', vtt: one.id + '.vtt' }, created_ms: Date.now(), bytes: content.length,
    model: { id: 'm', name: 'Model M' }, settings: one.settings,
    info: { preview: one.text, translation: one.text, cue_count: 1, sentence_count: 1, duration_seconds: 1 } }));
}

(async () => {
  const [, , address, dataDir] = process.argv;
  [TALK, TALK_IN_GERMAN, FILM].forEach((one) => writeText(dataDir, one));
  const video = path.join(dataDir, 'clip.mp4');
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=64x48:rate=10:duration=2',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', video]);
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    page.setDefaultTimeout(15000);
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const waitText = (id, text) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text]);
    const waitVideo = (state) => page.locator(PREFIX + `drop[data-state="${state}"]`).waitFor();
    const waitReady = () => page.waitForFunction((id) => !document.getElementById(id).disabled, 'subtitle-video-submit');
    // The server deletes the video of a job when the job ends.
    const waitNoUploads = async () => {
      const folder = path.join(dataDir, 'uploads');
      for (let tries = 0; fs.readdirSync(folder).length > 0; tries += 1) {
        assert(tries < 50, 'left behind: ' + fs.readdirSync(folder).join(', '));
        await page.waitForTimeout(100);
      }
    };

    // Opens the text as the user does: its result, then "Add to a video…".
    async function openText(one) {
      await page.goto(new URL('#' + one.screen + '/' + one.id, address).href);
      await page.locator('#' + one.screen + '-add-to-video').click();
      await waitText('text-preview', one.text);
    }

    async function openTalkWithVideo() {
      await openText(TALK);
      await el('file').setInputFiles(video);
      await waitReady();
    }

    // Holds the next request to route; the returned hold() waits until it came and gives it.
    async function holdNext(route) {
      let caught;
      const isCaught = new Promise((resolve) => { caught = resolve; });
      await page.route(route, (held) => caught(held), { times: 1 });
      return () => isCaught;
    }

    async function waitResults(count) {
      await page.waitForFunction((wanted) => document.querySelectorAll('#subtitle-video-list > li').length === wanted &&
        document.getElementById('screen-subtitle-video').dataset.screenState === 'ready', count);
    }

    async function checkVideoGone() {
      await waitVideo('empty');
      await waitText('text-preview', FILM.text);
      await waitText('submit-reason', 'Choose a video first.');
      await waitNoUploads();
    }

    // The first Start names the video sent at the choice; the next one sends the file again.
    async function startAndHoldSecondUpload(resultCount) {
      await openTalkWithVideo();
      await el('submit').click();
      await waitResults(resultCount);
      const held = await holdNext(UPLOAD_ROUTE);
      const requested = page.waitForRequest((request) => request.method() === 'POST' && request.url().endsWith('/api/subtitle-video'));
      requested.catch(() => {});
      await el('submit').click();
      return { upload: await held(), requested: requested };
    }

    await openTalkWithVideo();
    await openText(FILM);
    await checkVideoGone();
    console.log('nothing sent: OK');

    let sent = await startAndHoldSecondUpload(1);
    await openText(FILM);
    await waitVideo('chosen');
    await sent.upload.continue();
    let body = (await sent.requested).postDataJSON();
    assert.deepStrictEqual(body.transcripts, [TALK.id]);
    assert.strictEqual(body.translation, undefined);
    assert.strictEqual(body.name, 'clip.mp4');
    await waitResults(2);
    await checkVideoGone();
    console.log('another recording during the upload: OK');

    sent = await startAndHoldSecondUpload(3);
    await openText(TALK_IN_GERMAN);
    await sent.upload.continue();
    body = (await sent.requested).postDataJSON();
    assert.deepStrictEqual(body.transcripts, [TALK.id]);
    await waitResults(4);
    await waitVideo('chosen');
    await waitReady();
    console.log('the same recording during the upload: OK');

    sent = await startAndHoldSecondUpload(5);
    await openText(FILM);
    await openText(TALK);
    await sent.upload.continue();
    body = (await sent.requested).postDataJSON();
    assert.deepStrictEqual(body.transcripts, [TALK.id]);
    await waitResults(6);
    await waitVideo('chosen');
    await waitReady();
    console.log('back to the first recording during the upload: OK');

    // Start reads the texts again before it sends anything.
    let requestCount = 0;
    const countRequest = (request) => { requestCount += request.method() === 'POST' ? 1 : 0; };
    let held = await holdNext(TEXTS_ROUTE);
    page.on('request', countRequest);
    await el('submit').click();
    let request = await held();
    await openText(FILM);
    await waitVideo('chosen');
    await request.continue();
    await waitText('error-text', 'Another text was opened meanwhile.');
    await checkVideoGone();
    page.off('request', countRequest);
    assert.strictEqual(requestCount, 0);
    console.log('another recording while the texts are read: OK');

    sent = await startAndHoldSecondUpload(7);
    await openText(FILM);
    await sent.upload.abort();
    await el('error').waitFor();
    await checkVideoGone();
    console.log('failed upload: OK');

    await openTalkWithVideo();
    held = await holdNext(REQUEST_ROUTE);
    await el('submit').click();
    request = await held();
    await openText(FILM);
    await waitVideo('chosen');
    await request.continue();
    await waitResults(8);
    await checkVideoGone();
    console.log('another recording during the request: OK');

    // The server refuses the request: its text was deleted meanwhile.
    await openTalkWithVideo();
    held = await holdNext(REQUEST_ROUTE);
    await el('submit').click();
    request = await held();
    await openText(FILM);
    assert((await page.request.delete(new URL('/api/outputs/transcript/' + TALK.id, address).href)).ok());
    await el('choose-other').focus();
    await request.continue();
    await waitText('error-text', 'A text was deleted meanwhile.');
    await checkVideoGone();
    assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'subtitle-video-choose');
    assert.strictEqual(await el('list').locator('li').count(), 8);
    console.log('refused request: OK');

    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
