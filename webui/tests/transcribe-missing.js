/*
 * transcribe-missing.js -- checks in a browser that Transcribe sends the missing sections of a recording again: a failed and a stopped
 * section, a double press, a retry that fails, is refused or is stopped, the saved files, another model, another page, another sound,
 * a reload, a recording from the microphone and a part. No model is needed: the test answers for the models, the uploads, the jobs and the texts. Run:
 * node webui/tests/transcribe-missing.js http://127.0.0.1:PORT/ [FOLDER]
 * (a server of its own with a throwaway --data-dir; FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const FOLDER = process.argv[3];
const PREFIX = '#transcribe-';
const MODELS = ['whisper-base', 'whisper-tiny'];
const RATE = 16000;
const clock = (seconds) => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');

// A 16-bit mono WAV of a steady tone.
function wavFile(name, seconds) {
  const buffer = Buffer.alloc(44 + seconds * RATE * 2);
  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(buffer.length - 8, 4);
  buffer.write('WAVEfmt ', 8);
  [[16, 16, 4], [20, 1, 2], [22, 1, 2], [24, RATE, 4], [28, RATE * 2, 4], [32, 2, 2], [34, 16, 2]].forEach(([at, value, bytes]) =>
    buffer.writeUIntLE(value, at, bytes));
  buffer.write('data', 36);
  buffer.writeUInt32LE(buffer.length - 44, 40);
  for (let pos = 0; pos < seconds * RATE; pos += 1) {
    buffer.writeInt16LE(Math.round(8000 * Math.sin(pos * 0.17)), 44 + pos * 2);
  }
  return { name: name, mimeType: 'audio/wav', buffer: buffer };
}

(async () => {
  const browser = await chromium.launch({ args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const waitText = (id, text) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: 10000 });
    const waitState = (state) => page.waitForFunction((wanted) =>
      document.getElementById('screen-transcribe').dataset.screenState === wanted, state, { timeout: 10000 });

    // ------------------------------------------------ the server's side

    const requests = [];
    const jobs = [];
    let outputs = [];
    let uploadCount = 0;
    let uploadGate = Promise.resolve();
    let isListRefused = false;
    let isSendRefused = false;
    const deletedUploads = [];
    const refreshJobs = () => page.evaluate(() => window.webui.jobs.refresh());
    const refreshList = () => page.evaluate(() => window.webui.jobs.refresh().then(() =>
      window.webui.taskScreen.resultLists.find((list) => list.kind === 'transcript').forgetOutputs([])));

    async function waitRequests(count) {
      for (let tries = 0; requests.length < count && tries < 100; tries += 1) {
        await page.waitForTimeout(50);
      }
      assert.strictEqual(requests.length, count);
      await waitState('generating');
    }

    function outputOf(request, id) {
      const seconds = request.recording.part === request.recording.part_count ? 5 : 18;
      return { id: id, kind: 'transcript', url: '/files/transcript/' + id + '.txt', srt_url: '/files/transcript/' + id + '.srt',
        vtt_url: '/files/transcript/' + id + '.vtt', created_ms: Date.now(), bytes: 1, checkpoint: { id: MODELS[0], name: 'Whisper Base' },
        settings: { language: request.language, task: request.task, source: { kind: 'upload', name: request.name },
          recording: request.recording, part_start_seconds: request.part_start_seconds },
        info: { duration_seconds: seconds, preview: 'Text of part ' + request.recording.part } };
    }

    // The job of requests[requestPos] ends.
    function endJob(requestPos, state) {
      const job = jobs.find((one) => one.id === 1000 + requestPos);
      Object.assign(job, { state: state, finished_ms: Date.now(), error: state === 'failed' ? 'There is not enough memory.' : '' });
      if (state === 'done') {
        const output = outputOf(requests[requestPos], '20260102-030405-' + (100 + requestPos));
        outputs.unshift(output);
        job.result = { output: output };
      }
    }

    const answer = (matches, reply) => page.route((url) => matches(url.pathname), async (route) =>
      route.fulfill({ json: Object.assign({ now_ms: Date.now() }, await reply(route)) }));
    const jobOfPath = (route) => jobs.find((one) => one.id === Number(new URL(route.request().url()).pathname.split('/')[3]));
    await answer((name) => name === '/api/jobs', () => ({ jobs: jobs }));
    await answer((name) => /^\/api\/jobs\/\d+$/.test(name), (route) => ({ job: jobOfPath(route) }));
    await page.route((url) => url.pathname === '/api/outputs/transcript', (route) =>
      isListRefused && route.request().url().includes('limit=200')
        ? route.fulfill({ status: 500, json: { error: { code: 'internal', message: 'It broke.' } } })
        : route.fulfill({ json: { now_ms: Date.now(), outputs: outputs, total: outputs.length, max_kept: 200, kept_by_user_max: 100,
          kept_by_user_total: 0 } }));
    await page.route('**/files/transcript/*', (route) => {
      const [id, extension] = new URL(route.request().url()).pathname.split('/').pop().split('.');
      const text = outputs.find((output) => output.id === id).info.preview;
      const mark = extension === 'srt' ? ',' : '.';
      return route.fulfill({ contentType: 'text/plain', body: extension === 'txt' ? text + '\n'
        : (extension === 'srt' ? '1\n' : 'WEBVTT\n\n') + `00:00:01${mark}000 --> 00:00:02${mark}000\n${text}\n\n` });
    });
    const stateFields = { state: 'on_disk', disk_state: 'on_disk', bytes_on_disk: 1000, job_id: null, download_error: '' };
    await answer((name) => name === '/api/checkpoint-states', async (route) => {
      const reply = await (await route.fetch()).json();
      reply.checkpoints = MODELS.map((id) => Object.assign({ id: id }, stateFields));
      return reply;
    });
    await answer((name) => MODELS.includes(name.replace('/api/checkpoints/', '')), async (route) => {
      const reply = await (await route.fetch()).json();
      Object.assign(reply.checkpoint, stateFields);
      reply.checkpoint.limits.seconds_max = 20;
      return reply;
    });
    await answer((name) => name === '/api/uploads/audio', async () => {
      await uploadGate;
      uploadCount += 1;
      return { upload: { id: 'upload-' + uploadCount } };
    });
    await answer((name) => /^\/api\/uploads\/upload-\d+$/.test(name), (route) => {
      deletedUploads.push(new URL(route.request().url()).pathname.split('/').pop());
      return { deleted: true };
    });
    await answer((name) => name === '/api/transcribe', (route) => {
      requests.push(route.request().postDataJSON());
      jobs.unshift({ id: 1000 + requests.length - 1, kind: 'transcript', lane: 'compute', title: 'Transcribe', state: 'running', fraction: null,
        step: 0, step_count: 0, detail: '', phases: [], error: '', cancel_requested: false, queue_position: 0, eta_seconds: null,
        bytes_done: null, bytes_total: null, created_ms: Date.now(), started_ms: Date.now(), finished_ms: null, result: {} });
      return { job: jobs[0] };
    });
    await page.route((url) => url.pathname === '/api/transcribe', (route) => isSendRefused
      ? route.fulfill({ status: 429, json: { error: { code: 'transcribe_jobs_busy', message: 'Too many wait.' } } }) : route.fallback());
    await answer((name) => /^\/api\/jobs\/\d+\/cancel$/.test(name), (route) => {
      const job = jobOfPath(route);
      Object.assign(job, { state: 'cancelled', cancel_requested: true, finished_ms: Date.now() });
      return { job: job };
    });

    async function savedWhole(format) {
      await el('save-whole').click();
      const [download] = await Promise.all([page.waitForEvent('download'), page.locator(`[data-whole-format="${format}"]`).click()]);
      return fs.readFileSync(await download.path(), 'utf8');
    }

    async function picture(name) {
      if (FOLDER) {
        await page.screenshot({ path: path.join(FOLDER, 'transcribe-missing-' + name + '.png') });
      }
    }

    // Chooses a recording and sends its 4 sections in English.
    async function sendRecording(name) {
      const before = requests.length;
      await page.setInputFiles(PREFIX + 'file', wavFile(name, 70));
      await waitText('part-note', 'Sent as 4 sections of at most 0:20.');
      await el('language').selectOption('en');
      await el('task-transcribe').check();
      await el('submit').click();
      await waitRequests(before + 4);
    }

    // ------------------------------------------------ a failed and a stopped section

    await page.goto(new URL('#transcribe', process.argv[2]).href);
    await waitState('ready');
    await page.evaluate((id) => window.webui.checkpoints.select('transcribe', id), MODELS[0]);
    await sendRecording('talk.wav');
    assert(await el('missing').isHidden());
    ['done', 'failed', 'done', 'cancelled'].forEach((state, requestPos) => endJob(requestPos, state));
    await refreshJobs();
    await waitState('failed');
    const starts = requests.map((request) => request.part_start_seconds);
    // The mocked texts of 1 and 3 last 18 s; a gap starts where the text before it ends, and its end is rounded up.
    const gapTexts = [clock(18) + ' to ' + clock(Math.ceil(starts[2])), clock(starts[2] + 18) + ' to 1:10'];
    await waitText('missing-text', 'No text for ');
    assert.strictEqual(await el('missing-text').textContent(), `No text for ${gapTexts.join(', ')}.`);
    assert.strictEqual(await el('missing-label').textContent(), 'Transcribe the 2 missing sections');
    assert(await el('missing-send').isEnabled());
    for (const theme of ['light', 'dark']) {
      await page.evaluate((wanted) => { document.documentElement.dataset.bsTheme = wanted; }, theme);
      await picture(theme);
    }
    await page.setViewportSize({ width: 400, height: 900 });
    await el('missing').scrollIntoViewIfNeeded();
    assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits 400 px');
    await picture('400');
    await page.setViewportSize({ width: 1280, height: 1000 });
    assert((await savedWhole('txt')).includes(`[No text: ${gapTexts[0]}]`));
    console.log('a failed and a stopped section: ok');

    // ------------------------------------------------ the retry: a double press, the first run's settings, a failure, Stop

    await el('language').selectOption('de');
    await el('task-translate').check();
    await el('missing-send').evaluate((button) => {
      button.click();
      button.click();
    });
    await waitRequests(6);
    assert(await el('missing').isHidden());
    [[4, 1], [5, 3]].forEach(([retryPos, firstPos]) => {
      assert.match(requests[retryPos].upload, /^upload-\d+$/);
      assert.notStrictEqual(requests[retryPos].upload, requests[firstPos].upload);
      assert.deepStrictEqual(Object.assign({}, requests[retryPos], { upload: '' }), Object.assign({}, requests[firstPos], { upload: '' }));
    });
    assert.strictEqual(requests[4].language, 'en');
    assert.deepStrictEqual([requests[4].recording.part, requests[5].recording.part], [2, 4]);
    endJob(4, 'done');
    endJob(5, 'failed');
    await refreshJobs();
    await waitText('missing-label', 'Transcribe the missing section');
    await waitState('failed');
    assert.strictEqual(await el('missing-text').textContent(), `No text for ${gapTexts[1]}.`);
    await el('missing-send').click();
    await waitRequests(7);
    assert.strictEqual(requests[6].recording.part, 4);
    endJob(6, 'failed');
    await refreshJobs();
    await waitState('failed');
    await waitText('error-text', 'There is not enough memory.');
    assert(await el('missing-send').isEnabled());
    isSendRefused = true;
    await el('missing-send').click();
    await waitText('error-text', 'Too many wait.');
    isSendRefused = false;
    await page.waitForFunction(() => !document.getElementById('transcribe-missing-send').disabled);
    assert.deepStrictEqual(deletedUploads, ['upload-' + uploadCount]);
    await el('missing-send').click();
    await waitRequests(8);
    await el('stop').click();
    await refreshJobs();
    await waitState('ready');
    await el('missing-send').click();
    await waitRequests(9);
    endJob(8, 'done');
    await refreshJobs();
    await waitState('ready');
    await el('missing').waitFor({ state: 'hidden' });
    assert.strictEqual(await savedWhole('txt'), [1, 2, 3, 4].map((part) => 'Text of part ' + part).join('\n\n') + '\n');
    const srt = await savedWhole('srt');
    assert.strictEqual(srt.match(/ --> /g).length, 4);
    assert(!srt.includes('No text'));
    console.log('the retry: ok');

    // ------------------------------------------------ another model, another page, a list that cannot be read

    const taken = outputs.shift();
    await refreshList();
    await waitText('missing-label', 'Transcribe the missing section');
    await el('checkpoint-select').selectOption(MODELS[1]);
    await waitText('missing-reason', 'This recording was started with Whisper Base. Choose that model to add its missing sections.');
    assert(await el('missing-send').isDisabled());
    await picture('model');
    await el('checkpoint-select').selectOption(MODELS[0]);
    await page.waitForFunction(() => !document.getElementById('transcribe-missing-send').disabled);
    isListRefused = true;
    await el('missing-send').click();
    await waitText('error-text', 'The texts of this recording could not be read. Try again.');
    await page.waitForFunction(() => document.activeElement.id === 'transcribe-missing-send');
    isListRefused = false;
    outputs.unshift(taken);
    await el('missing-send').click();
    await page.getByText('Every section has its text now.').first().waitFor({ state: 'attached' });
    await el('missing').waitFor({ state: 'hidden' });
    await waitState('ready');
    assert.strictEqual(requests.length, 9);
    console.log('reasons and another page: ok');

    // ------------------------------------------------ another sound while the retry is sent, a reload

    outputs.shift();
    await refreshList();
    await el('missing-send').waitFor();
    let openGate = null;
    uploadGate = new Promise((resolve) => {
      openGate = resolve;
    });
    await el('missing-send').click();
    await waitText('send-status', 'Sending the sound…');
    assert(await el('missing-send').isDisabled());
    await page.setInputFiles(PREFIX + 'file', wavFile('other.wav', 70));
    await waitText('choice-name', 'other.wav');
    await el('missing').waitFor({ state: 'hidden' });
    openGate();
    await waitRequests(10);
    assert.deepStrictEqual(requests[9].recording, requests[3].recording);
    endJob(9, 'failed');
    await refreshJobs();
    await waitState('failed');
    assert(await el('missing').isHidden());
    await sendRecording('other.wav');
    assert.notStrictEqual(requests[10].recording.id, requests[0].recording.id);
    ['done', 'done', 'failed', 'done'].forEach((state, sectionPos) => endJob(10 + sectionPos, state));
    await refreshJobs();
    await waitText('missing-label', 'Transcribe the missing section');
    await el('missing-send').waitFor();
    await page.reload();
    await waitState('ready');
    await el('result-body').waitFor();
    assert(await el('missing').isHidden());
    console.log('another sound and a reload: ok');

    // ------------------------------------------------ Record, Stop and the recording as the chosen sound

    await sendRecording('third.wav');
    ['done', 'failed', 'done', 'done'].forEach((state, sectionPos) => endJob(14 + sectionPos, state));
    await refreshJobs();
    await waitState('failed');
    await el('missing-send').waitFor();
    await el('play').click();
    await page.waitForFunction(() => document.getElementById('transcribe-play').title === 'Pause');
    await el('record-other').click();
    await waitText('record-text', 'Recording 0:01');
    assert.strictEqual(await el('play').getAttribute('title'), 'Play');
    assert(await el('play').isDisabled());
    assert(await el('choose-other').isDisabled());
    assert(await el('missing-send').isDisabled());
    assert.strictEqual(await el('missing-reason').textContent(), 'Stop the recording first.');
    assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'transcribe-record-stop');
    await picture('recording');
    await el('record-stop').click();
    await waitText('choice-name', 'Recording ');
    await el('record-save').waitFor();
    await page.waitForFunction(() => !document.getElementById('transcribe-submit').disabled);
    assert(await el('record-panel').isHidden());
    assert(await el('missing').isHidden());
    assert(await el('choose-other').isEnabled());
    await el('play').click();
    await page.waitForFunction(() => document.getElementById('transcribe-play').title === 'Pause');
    await el('submit').click();
    await waitRequests(19);
    assert.match(requests[18].name, /^Recording .+\.webm$/);
    console.log('a recording: ok');

    // ------------------------------------------------ a part, marked with From and To

    Object.assign(jobs[0], { state: 'cancelled', finished_ms: Date.now() });
    await refreshJobs();
    await page.waitForFunction(() =>
      document.getElementById('screen-transcribe').dataset.screenState !== 'generating');
    await Promise.all([page.waitForEvent('download'), el('record-save').click()]);
    await el('file').setInputFiles(wavFile('talk.wav', 15));
    await waitText('choice-name', 'talk.wav');
    await el('part').waitFor();
    await el('part-range').check();
    assert.strictEqual(await el('part-end').inputValue(), '0:15');
    await el('part-start').fill('0:20');
    await waitText('submit-reason', 'From must be before the end of the recording (0:15).');
    assert.strictEqual(await el('part-start').getAttribute('aria-invalid'), 'true');
    await el('part-start-player').click();
    assert.strictEqual(await el('part-start').inputValue(), '0:00');
    await el('part-start').fill('2,5');
    await el('part-end').fill('0:10');
    await el('submit').click();
    await waitRequests(20);
    assert.strictEqual(requests[19].part_start_seconds, 2.5);
    assert.strictEqual(requests[19].name, 'talk (0m02s-0m10s).wav');
    console.log('a part: ok');
    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
