/*
 * open-document.js -- checks in a browser which files Home takes as a document or as subtitles, that Chat, Translate and Speak
 * open with them without starting a job, and how Speak takes a Word or text file by its button and by a drop. No model is
 * needed: the test says that the voice model is on disk where Speak has to count clips. Run:
 * node webui/tests/open-document.js http://127.0.0.1:PORT/ [SCREENSHOT_FOLDER]
 * (a server of its own with a throwaway --data-dir and --debug-endpoints)
 */
'use strict';

const assert = require('assert');
const path = require('path');
const { chromium } = require('playwright');
const { WORD_TYPE, lines, word, oleFile } = require('./docx-maker.js');

const MAX_CHANGE_MS = 1000;
const DOCUMENT_TOOLS = ['Chat', 'Translate', 'Speak'];
const HOME_REFUSAL = 'Home takes an image, an MP4 or MOV video, a sound file, a Word or text file, subtitles, or a CSV or Excel table.';
const SPEAK_REFUSAL = 'This file cannot be used here. Choose a Word or TXT file.';
const OLD = 'This is an old Word file (.doc). In your word processor, save it as .docx or plain text (UTF-8), then choose that file.';
const PDF = 'PDF files cannot be read here. Copy the text from the PDF and paste it, or save it as a Word (.docx) or text file.';
const OTHER_KIND = 'This kind of document cannot be read here. In your word processor, save it as .docx or plain text (UTF-8), then choose that file.';
const BUSY = 'Wait until Translate has finished, or press Stop on its screen.';
const HOSTILE_NAME = '<img src=x onerror=alert(1)>.docx';
const HOSTILE_TEXT = '<img src=x onerror=alert(2)>';
const SUBTITLES = '1\n00:00:01,000 --> 00:00:02,000\nHello\n';

const fileOf = (name, content, mimeType = '') => ({ name: name, mimeType: mimeType, buffer: Buffer.from(content) });
const letter = (name, ...texts) => fileOf(name, word(lines(...texts.map((text) => text.replace(/</g, '&lt;')))), WORD_TYPE);

(async () => {
  const [, , address, shotFolder] = process.argv;
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.setDefaultTimeout(10000);
    const pageErrors = [];
    const posts = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    page.on('dialog', (dialog) => { pageErrors.push('a dialog of the browser: ' + dialog.message()); dialog.dismiss(); });
    page.on('request', (request) => request.method() === 'POST' && posts.push(request.url()));
    const textOf = (id) => page.locator('#' + id).textContent();
    const valueOf = (id) => page.locator('#' + id).inputValue();
    const waitText = (id, text) => page.waitForFunction(([wantedId, wanted]) => document.getElementById(wantedId).textContent === wanted, [id, text]);
    const waitValue = (id, text) => page.waitForFunction(([wantedId, wanted]) => document.getElementById(wantedId).value === wanted, [id, text]);
    const toolButtons = page.locator('#home-file [data-file-target]:visible');
    const toolNames = () => toolButtons.evaluateAll((buttons) => buttons.map((button) => button.textContent.replace(' · Needs a download', '').trim()));
    const show = async (screen) => {
      await page.evaluate((hash) => { window.location.hash = hash; }, '#' + screen);
      await page.locator('#screen-' + screen).waitFor();
    };
    const chooseOnHome = async (...files) => {
      await show('home');
      await page.setInputFiles('#home-file-input', files);
    };
    // Opens the tool with the file; the browser's history gets one entry.
    const openWith = async (name, file) => {
      await chooseOnHome(file);
      const entriesBefore = await page.evaluate(() => window.history.length);
      await toolButtons.filter({ hasText: name }).click();
      await page.locator('#screen-' + name.toLowerCase()).waitFor();
      return async () => assert.strictEqual(await page.evaluate(() => window.history.length), Math.min(entriesBefore + 1, 50), name);
    };
    const answer = async (button) => {
      await page.locator('#confirm-dialog-' + button).click();
      await page.locator('.modal-backdrop').waitFor({ state: 'detached' });
    };
    const drop = (selector, ...files) => page.evaluate(([wanted, dropped]) => {
      const transfer = new DataTransfer();
      dropped.forEach(([name, base64]) => transfer.items.add(new File([Uint8Array.from(atob(base64), (char) => char.charCodeAt(0))], name)));
      const element = document.querySelector(wanted);
      const send = (type) => element.dispatchEvent(new DragEvent(type, { dataTransfer: transfer, bubbles: true, cancelable: true }));
      send('dragenter');
      send('dragover');
      const isLit = document.getElementById('speak-input').dataset.dropOver === 'true';
      send('drop');
      return isLit && !document.querySelector('[data-drop-over]');
    }, [selector, files.map((file) => [file.name, file.buffer.toString('base64')])]);
    const shoot = async (name) => {
      for (const theme of ['light', 'dark']) {
        await page.evaluate((value) => document.documentElement.setAttribute('data-bs-theme', value), theme);
        for (const width of [1280, 400]) {
          await page.setViewportSize({ width: width, height: 900 });
          assert(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), name + ' scrolls sideways');
          if (shotFolder) {
            await page.screenshot({ path: path.join(shotFolder, `document-${name}-${theme}-${width}.png`) });
          }
        }
      }
      await page.evaluate(() => document.documentElement.setAttribute('data-bs-theme', 'light'));
      await page.setViewportSize({ width: 1280, height: 900 });
    };

    await page.goto(new URL('#home', address).href);
    await page.waitForFunction(() => window.webui.checkpoints.reply);

    // The kinds: the extension counts before the MIME type.
    for (const [file, tools] of [[letter('a.docx', 'x'), DOCUMENT_TOOLS], [fileOf('A.DOCM', 'x'), DOCUMENT_TOOLS], [fileOf('a.txt', 'x', 'text/plain'), DOCUMENT_TOOLS],
      [fileOf('a.md', 'x', 'image/png'), DOCUMENT_TOOLS], [fileOf('a.srt', SUBTITLES, 'application/x-subrip'), ['Translate']], [fileOf('a.vtt', 'x', 'text/vtt'), ['Translate']]]) {
      await chooseOnHome(file);
      assert.deepStrictEqual(await toolNames(), tools, file.name);
      assert.strictEqual(await textOf('home-file-status'), '');
    }
    for (const [name, sentence] of [['a.doc', OLD], ['a.pdf', PDF], ['a.odt', OTHER_KIND], ['a.rtf', OTHER_KIND], ['a.zip', HOME_REFUSAL]]) {
      await chooseOnHome(fileOf(name, 'x'));
      assert.strictEqual(await textOf('home-file-status'), sentence);
      assert.deepStrictEqual(await toolNames(), []);
    }
    await chooseOnHome(letter('a.docx', 'x'), letter('b.docx', 'x'));
    assert((await textOf('home-file-status')).startsWith('Choose one file here'));
    await chooseOnHome(letter(HOSTILE_NAME, 'x'));
    assert.strictEqual(await textOf('home-file-name'), HOSTILE_NAME);
    assert.strictEqual(await toolButtons.filter({ hasText: 'Needs a download' }).count(), 3);
    await shoot('home');
    console.log('kinds: ok');

    // Chat: each file opens a new chat, and the unsent text stays with its own.
    const inserted = (name, text) => name + ':\n```\n' + text + '\n```\n';
    let assertOneEntry = await openWith('Chat', letter(HOSTILE_NAME, HOSTILE_TEXT, 'Second line'));
    await waitValue('chat-input', inserted(HOSTILE_NAME, HOSTILE_TEXT + '\nSecond line'));
    await assertOneEntry();
    assertOneEntry = await openWith('Chat', fileOf('notes.txt', 'A note', 'text/plain'));
    await waitValue('chat-input', inserted('notes.txt', 'A note'));
    await assertOneEntry();
    await openWith('Chat', fileOf('bad.docx', 'x'));
    await page.waitForFunction(() => /^bad\.docx: This Word file could not be read\./.test(document.getElementById('chat-attach-error').textContent));
    assert.strictEqual(await valueOf('chat-input'), '');
    console.log('Chat: ok');

    // Translate.
    assertOneEntry = await openWith('Translate', letter('a.docx', 'Good morning.'));
    await waitValue('translate-text', 'Good morning.');
    await assertOneEntry();
    await openWith('Translate', letter('b.docx', 'Good night.'));
    await waitText('confirm-dialog-title', 'Replace the text you typed?');
    await answer('accept');
    await waitValue('translate-text', 'Good night.');
    await openWith('Translate', fileOf('film.srt', SUBTITLES));
    await waitText('translate-source-lines', '1 line of subtitles');
    // A fake job stands in for a translation.
    let jobKind = 'translation';
    await page.route('**/api/jobs', async (route) => {
      const response = await route.fetch();
      const reply = await response.json();
      reply.jobs.filter((job) => job.kind === 'debug').forEach((job) => { Object.assign(job, { kind: jobKind, result: { stage: 'generating' } }); });
      await route.fulfill({ response: response, json: reply });
    });
    const runFakeJob = async (kind, screen, whileRunning) => {
      jobKind = kind;
      const fake = await (await page.request.post(new URL('/api/debug/job', address).href, { data: { seconds: 60 } })).json();
      await page.evaluate(() => window.webui.jobs.refresh());
      await page.waitForFunction((id) => document.getElementById('screen-' + id).dataset.screenState === 'generating', screen);
      await whileRunning();
      await page.request.post(new URL('/api/jobs/' + fake.job.id + '/cancel', address).href);
      await page.waitForFunction((id) => document.getElementById('screen-' + id).dataset.screenState !== 'generating', screen);
    };
    await runFakeJob('translation', 'translate', async () => {
      await chooseOnHome(letter('late.docx', 'Too late'));
      await toolButtons.filter({ hasText: 'Translate' }).click();
      assert.strictEqual(await textOf('home-file-status'), BUSY);
      assert.strictEqual(new URL(page.url()).hash, '#home');
      assert.strictEqual(await textOf('home-file-name'), 'late.docx');
      assert.strictEqual(await textOf('translate-source-lines'), '1 line of subtitles');
    });
    console.log('Translate: ok');

    // Speak from Home, without a voice model.
    assertOneEntry = await openWith('Speak', letter(HOSTILE_NAME, HOSTILE_TEXT, 'It rains.'));
    await waitValue('speak-text', HOSTILE_TEXT + '\nIt rains.');
    await assertOneEntry();
    assert(await page.locator('#speak-checkpoint-panel').isVisible());
    assert(await page.locator('#speak-text').evaluate((box) => box === document.activeElement && box.selectionEnd === 0));

    // By its button and by a drop beside the text box; the question guards text that was not spoken.
    const chooser = page.waitForEvent('filechooser');
    await page.locator('#speak-file-choose').click();
    await (await chooser).setFiles(fileOf('notes.md', '# Notes\r\nmore\rlast', 'text/markdown'));
    await waitText('confirm-dialog-title', 'Replace the text in Speak?');
    await answer('cancel');
    assert.strictEqual(await valueOf('speak-text'), HOSTILE_TEXT + '\nIt rains.');
    assert(await drop('#speak-heading', fileOf('notes.md', '# Notes\r\nmore\rlast')), 'the text field lights up during the drag');
    await waitText('confirm-dialog-title', 'Replace the text in Speak?');
    await answer('accept');
    await waitValue('speak-text', '# Notes\nmore\nlast');

    // Refusals keep the text; a new choice empties the alert.
    for (const [name, sentence] of [['a.doc', OLD], ['a.pdf', PDF], ['a.odt', OTHER_KIND], ['a.srt', SPEAK_REFUSAL], ['a.vtt', SPEAK_REFUSAL], ['a.png', SPEAK_REFUSAL], ['noname', SPEAK_REFUSAL]]) {
      await page.setInputFiles('#speak-file', fileOf(name, 'x'));
      await waitText('speak-file-error', sentence);
    }
    await page.setInputFiles('#speak-file', fileOf('old.docx', oleFile('WordDocument')));
    await waitText('speak-file-error', OLD);
    await page.setInputFiles('#speak-file', fileOf('large.txt', Buffer.alloc(2 * 1024 * 1024 + 1, 0x20)));
    await waitText('speak-file-error', 'This file is larger than 2 MB. Split it into smaller files.');
    await drop('#speak-text', fileOf('a.txt', 'one'), fileOf('b.txt', 'two'));
    await waitText('speak-file-error', 'Choose one file at a time.');
    assert.strictEqual(await valueOf('speak-text'), '# Notes\nmore\nlast');
    await shoot('speak');
    await page.setInputFiles('#speak-file', fileOf('same.txt', '# Notes\nmore\nlast'));
    await waitText('speak-file-error', '');

    // Of two files the later choice counts, also when the first is read last; a file read after the user left is dropped.
    await page.locator('#speak-text').fill('');
    await page.evaluate(() => {
      const readBefore = window.webui.docxFile.read;
      window.webui.docxFile.read = (bytes) => new Promise((resolve) => { window.goOn = resolve; }).then(() => readBefore(bytes));
    });
    for (const leave of [() => page.setInputFiles('#speak-file', fileOf('second.txt', 'second')), () => show('chat')]) {
      await page.evaluate(() => { window.goOn = null; });
      await page.setInputFiles('#speak-file', letter('first.docx', 'first'));
      await page.waitForFunction(() => window.goOn);
      await leave();
      await waitValue('speak-text', 'second');
      await page.evaluate(async () => {
        window.goOn();
        await new Promise((resolve) => setTimeout(resolve, 200));
      });
      assert.strictEqual(await valueOf('speak-text'), 'second');
      assert(await page.locator('#confirm-dialog').isHidden());
    }

    // While a clip is made.
    await show('speak');
    await page.locator('#speak-text').fill('');
    await runFakeJob('speech', 'speak', async () => {
      await page.setInputFiles('#speak-file', fileOf('next.txt', 'The next text'));
      await waitValue('speak-text', 'The next text');
    });

    // The clips count once the voice model is on disk.
    await page.route(/\/api\/checkpoints(\/[^/?]+)?(\?.*)?$/, async (route) => {
      const response = await route.fetch();
      const reply = await response.json();
      [reply.checkpoint].concat(reply.checkpoints || []).filter((entry) => entry && entry.task === 'speech').forEach((entry) => {
        Object.assign(entry, { state: 'on_disk', disk_state: 'on_disk' });
        (entry.voices || []).forEach((voice) => { voice.on_disk = true; });
      });
      await route.fulfill({ response: response, json: reply });
    });
    await page.reload();
    await page.waitForFunction(() => document.getElementById('screen-speak').dataset.screenState === 'ready' && document.getElementById('speak-voice').value);
    await page.locator('#speak-text').fill('');
    await page.setInputFiles('#speak-file', letter('three.docx', ...Array(3).fill('Word '.repeat(300) + 'end.')));
    await waitText('speak-clip-count', 'This text is read in 3 clips.');
    assert(await page.locator('#speak-submit').isEnabled());
    // A long text is not remembered, and the one before it does not come back.
    await page.locator('#speak-text').fill('An earlier text');
    await page.setInputFiles('#speak-file', fileOf('long.txt', 'Long. '.repeat(10000)));
    await answer('accept');
    await page.waitForFunction(() => document.getElementById('speak-text').value.length === 60000);
    const remembered = await page.evaluate(() => JSON.parse(window.localStorage.getItem('webui.taskscreen.speak.form.v1')));
    assert(!('text' in remembered) && remembered.voice, 'the other fields are remembered');
    await page.reload();
    await page.waitForFunction(() => document.getElementById('screen-speak').dataset.screenState === 'ready' && document.getElementById('speak-voice').value);
    assert.strictEqual(await valueOf('speak-text'), '');
    const book = Array(1300).fill('The quick brown fox jumps over the lazy dog. '.repeat(35).trim());
    const largest = fileOf('book.txt', book.join('\n'));
    assert(largest.buffer.length > 2000000 && largest.buffer.length < 2 * 1024 * 1024);
    await page.setInputFiles('#speak-file', largest);
    await waitText('speak-submit-reason', 'This text needs 1300 clips; Speak makes at most 10 at once. Shorten the text.');
    assert.strictEqual((await valueOf('speak-text')).length, largest.buffer.length);
    assert(await page.locator('#speak-submit').isDisabled());
    // The same with a full storage of the browser.
    await page.evaluate((text) => {
      try {
        for (let pos = 0; ; pos += 1) {
          window.localStorage.setItem('filler' + pos, 'x'.repeat(100000));
        }
      } catch (storageError) {
        // Full.
      }
      window.webui.fileTargets.speak.choose(new File([text], 'book2.txt'));
    }, largest.buffer.toString() + ' End.');
    await answer('accept');
    await page.waitForFunction(() => document.getElementById('speak-text').value.endsWith(' End.'));
    const typedMs = await page.evaluate(() => {
      const start = performance.now();
      document.getElementById('speak-text').dispatchEvent(new Event('input', { bubbles: true }));
      return Math.round(performance.now() - start);
    });
    console.log('A change of a text of 2 MB: ' + typedMs + ' ms');
    assert(typedMs < MAX_CHANGE_MS);
    console.log('Speak: ok');

    assert.deepStrictEqual(posts, [], 'no job starts');
    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
