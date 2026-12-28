/*
 * correct-translation.js -- checks in a browser "Correct text" of Translate: subtitles beside their originals, a typed text, a
 * translation of an earlier version, Restore, Keep, a save after another page's and one whose answer was lost; then the same
 * dialog on Transcribe. No model is needed: the test writes the texts. Run:
 * node webui/tests/correct-translation.js http://127.0.0.1:PORT/ DATA_DIR [FOLDER]
 * (a server of its own with a throwaway --data-dir, that DATA_DIR; FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const DIALOG = '#transcript-edit-';
const LANGUAGES = { source_language: 'en', target_language: 'de' };
const FILM = { kind: 'translation', id: '20260102-030405-001', lines: ['Die Katze schläft.', 'Der Hund bellt laut.', 'Ende.'],
  originals: ['The cat sleeps on the warm roof of the old house by the river.', 'The dog barks loudly.', ''], source: 'film.srt' };
const OLD_FILM = { kind: 'translation', id: '20260102-030405-002', lines: ['Guten Morgen.', 'Gute Nacht.'],
  originals: ['Good morning.', 'Good night.'], source: 'old.srt', isOld: true };
const TYPED = { kind: 'translation', id: '20260102-030405-003', text: 'Der Brief ist da.\nEr ist lang.',
  original: 'The letter is here.\nIt is long.' };
const TALK = { kind: 'transcript', id: '20260102-030405-004', lines: ['Good evening.', 'Welcome.'], source: 'talk.mp3' };

const clock = (seconds, mark) => '00:00:0' + seconds + mark + '000';
const subtitles = (lines, mark) => lines.map((line, pos) => (mark === ',' ? pos + 1 + '\n' : '') + clock(pos * 2, mark) + ' --> ' +
  clock(pos * 2 + 1, mark) + '\n' + line + '\n\n').join('');

function writeText(dataDir, one, createdMs) {
  const folder = path.join(dataDir, 'outputs', one.kind);
  const isTranslation = one.kind === 'translation';
  const text = one.lines ? one.lines.join('\n') + '\n' : one.text;
  const companions = {};
  const write = (name, extension, content) => {
    fs.writeFileSync(path.join(folder, one.id + '.' + extension), content);
    if (name) {
      companions[name] = one.id + '.' + extension;
    }
  };
  fs.mkdirSync(folder, { recursive: true });
  write('', 'txt', text);
  if (one.lines) {
    write('srt', 'srt', subtitles(one.lines, ','));
    write('vtt', 'vtt', 'WEBVTT\n\n' + subtitles(one.lines, '.'));
  }
  if (one.originals && !one.isOld) {
    write('source_vtt', 'source.vtt', 'WEBVTT\n\n' + subtitles(one.originals.filter(Boolean), '.'));
  }
  const original = one.originals ? one.originals.filter(Boolean).join('\n') + '\n' : one.original;
  fs.writeFileSync(path.join(folder, one.id + '.json'), JSON.stringify({ id: one.id, kind: one.kind, file: one.id + '.txt',
    companions: companions, created_ms: createdMs, bytes: Buffer.byteLength(text), model: { id: 'm', name: 'Model M' },
    settings: Object.assign({}, isTranslation && Object.assign({ text: original }, LANGUAGES),
      one.source && { source: { kind: 'upload', name: one.source } }),
    info: Object.assign({ duration_seconds: 9, elapsed_seconds: 2 }, isTranslation ? { translation: text, sentence_count: 3, cut_sentence_count: 1 }
      : { preview: text, language: 'en' }, one.lines && { cue_count: one.lines.length }) }));
}

(async () => {
  const [, , address, dataDir, shotFolder] = process.argv;
  const now = Date.now();
  [FILM, OLD_FILM, TYPED, TALK].forEach((one, pos) => writeText(dataDir, one, now - pos * 1000));
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin: new URL(address).origin });
    const pageErrors = [];
    context.on('page', (opened) => {
      opened.setDefaultTimeout(10000);
      opened.on('pageerror', (error) => pageErrors.push(error.message));
    });
    const page = await context.newPage();
    const el = (id, on = page) => on.locator(DIALOG + id);
    const boxes = (on = page) => el('lines', on).locator('textarea');
    const textIs = (selector, text, on = page) => on.waitForFunction(([wantedSelector, wanted]) =>
      document.querySelector(wantedSelector).textContent.includes(wanted), [selector, text]);
    const translationIs = (text, on = page) => textIs('#translate-result-translation', text, on);
    const announced = (text) => textIs('#job-announcer', text);
    const isClosed = (on = page) => el('dialog', on).waitFor({ state: 'hidden' });
    const outputOf = async (one) => (await (await page.request.get(
      new URL('/api/outputs/' + one.kind + '/' + one.id, address).href)).json()).output;

    async function show(one, on = page) {
      await on.goto(new URL('#' + (one.kind === 'transcript' ? 'transcribe' : 'translate') + '/' + one.id, address).href);
      if (one.kind === 'translation') {
        await translationIs((one.text || one.lines[0]).split('\n')[0], on);
      }
    }

    async function openDialog(on = page, button = '#translate-edit') {
      await on.locator(button).click();
      await on.waitForFunction((prefix) => document.querySelector(prefix + 'dialog').classList.contains('show') &&
        !document.querySelector(prefix + 'status').textContent, DIALOG);
    }

    async function answer(button) {
      await page.locator('#confirm-dialog-' + button).click();
      // The answer counts once the shade of the question has faded out.
      await page.waitForFunction(() => document.querySelectorAll('.modal-backdrop').length < 2 &&
        !document.getElementById('confirm-dialog').offsetParent);
    }

    async function shoot(name) {
      const widthsFit = await page.evaluate(() => [document.documentElement, document.querySelector('#transcript-edit-dialog .modal-body')]
        .every((element) => element.scrollWidth <= element.clientWidth));
      assert(widthsFit, name + ' scrolls sideways');
      if (shotFolder) {
        await page.screenshot({ path: path.join(shotFolder, 'correct-' + name + '.png'), animations: 'disabled' });
      }
    }

    async function shootAll(name) {
      for (const theme of ['light', 'dark']) {
        await page.evaluate((wanted) => { document.documentElement.dataset.bsTheme = wanted; }, theme);
        await shoot(name + '-' + theme);
        await page.setViewportSize({ width: 390, height: 800 });
        await shoot(name + '-' + theme + '-390');
        await page.setViewportSize({ width: 1280, height: 900 });
      }
      await page.evaluate(() => { document.documentElement.dataset.bsTheme = 'light'; });
    }

    // Subtitles, with the keyboard only.
    await show(FILM);
    assert(await page.locator('#translate-result-note').isVisible());
    await page.locator('#translate-edit').focus();
    await page.keyboard.press('Enter');
    await boxes().first().waitFor();
    const originals = el('lines').locator('[data-field="original"]');
    assert.deepStrictEqual(await originals.allTextContents(), [FILM.originals[0], FILM.originals[1], '–']);
    assert.deepStrictEqual(await originals.evaluateAll((all) => all.map((one) => one.lang)), ['en', 'en', '']);
    assert.strictEqual(await boxes().first().getAttribute('lang'), 'de');
    assert.strictEqual(await boxes().first().evaluate((box) =>
      document.getElementById(box.getAttribute('aria-describedby')).textContent), FILM.originals[0]);
    assert.strictEqual(await el('lines').locator('[data-action="play"]:visible').count(), 0);
    assert(await el('whole-original').isHidden() && await el('plain').isHidden() && await el('original-note').isHidden());
    assert.strictEqual(await el('reason').textContent(), 'Change a line first.');
    const placeOf = async (locator) => locator.boundingBox();
    assert((await placeOf(originals.first())).x + 100 < (await placeOf(boxes().first())).x);
    await shootAll('subtitles');
    await page.setViewportSize({ width: 390, height: 800 });
    assert((await placeOf(originals.first())).y + 10 < (await placeOf(boxes().first())).y);
    for (let presses = 0; !await boxes().first().evaluate((box) => box === document.activeElement); presses += 1) {
      assert(presses < 5, 'Tab does not reach the first line');
      await page.keyboard.press('Tab');
    }
    await page.keyboard.press('Control+A');
    await page.keyboard.type('Die Katze träumt.');
    await page.keyboard.press('Enter');
    assert.strictEqual(await boxes().first().inputValue(), 'Die Katze träumt.');
    await page.keyboard.press('Escape');
    await answer('cancel');
    assert.strictEqual(await boxes().first().inputValue(), 'Die Katze träumt.');
    await boxes().nth(2).fill('');
    await el('save').focus();
    await page.keyboard.press('Enter');
    await isClosed();
    await announced('The corrections were saved. This translation is now marked Keep.');
    assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'translate-edit');
    await page.setViewportSize({ width: 1280, height: 900 });
    console.log('subtitles: OK');

    // Every place shows the new text without a reload.
    const corrected = 'Die Katze träumt.\nDer Hund bellt laut.\n';
    await translationIs(corrected);
    await textIs('#translate-result-detail', '2 lines of subtitles');
    await textIs('#translate-list', 'Die Katze träumt.');
    assert(await page.locator('#translate-result-note').isHidden());
    await page.locator('#translate-copy').click();
    await page.waitForFunction(async (wanted) => await navigator.clipboard.readText() === wanted, corrected);
    for (const [link, wanted] of [['download', corrected], ['save-srt', 'Die Katze träumt.'], ['save-vtt', 'Die Katze träumt.']]) {
      const content = await page.locator('#translate-' + link).evaluate(async (anchor) => (await fetch(anchor.href)).text());
      assert(content.includes(wanted) && !content.includes('Ende.'), link + ': ' + content);
    }
    await page.locator('#translate-add-to-video').click();
    await textIs('#subtitle-video-text-preview', 'Die Katze träumt.');
    await page.evaluate(() => { location.hash = '#results'; });
    await page.locator('#results-search').fill('träumt');
    await page.waitForFunction((id) => {
      const links = Array.from(document.querySelectorAll('#screen-results a[href*="#translate/"]')).filter((link) => link.offsetParent);
      return links.length > 0 && links.every((link) => link.getAttribute('href').includes(id));
    }, FILM.id);
    console.log('the corrected text everywhere: OK');

    // Another page saves first: the typed text stays, and Save waits.
    await show({ kind: 'translation', id: FILM.id, text: 'Die Katze träumt.' });
    const other = await context.newPage();
    await show({ kind: 'translation', id: FILM.id, text: 'Die Katze träumt.' }, other);
    await openDialog();
    await openDialog(other);
    await boxes(other).nth(1).fill('Der Hund knurrt.');
    await el('save', other).click();
    await isClosed(other);
    await other.close();
    await boxes().nth(1).fill('Der Hund jault.');
    await el('save').click();
    await textIs(DIALOG + 'error', 'This text was corrected somewhere else meanwhile, so your corrections were not saved.');
    assert.strictEqual(await boxes().nth(1).inputValue(), 'Der Hund jault.');
    assert(await el('save').isDisabled());
    await page.keyboard.press('Escape');
    await answer('accept');
    await isClosed();
    await translationIs('Der Hund knurrt.');
    console.log('another page saved first: OK');

    await openDialog();
    await el('restore').click();
    await answer('accept');
    await isClosed();
    await announced('The original translation is back.');
    await translationIs(FILM.lines.join('\n'));
    await textIs('#translate-result-detail', '3 lines of subtitles');
    assert(await page.locator('#translate-result-note').isVisible());
    console.log('restore: OK');

    // A translation of an earlier version, and no place left for its Keep mark.
    await show(OLD_FILM);
    await openDialog();
    assert.strictEqual(await originals.locator('visible=true').count(), 0);
    assert.strictEqual(await el('original').textContent(), 'Good morning.\nGood night.\n');
    assert(await el('original-note').isVisible() && await el('plain').isHidden());
    await shootAll('old');
    await page.route('**/api/translate/*/text', async (route) => {
      const response = await route.fetch();
      const reply = await response.json();
      delete reply.output.kept_by_user;
      await route.fulfill({ response: response, json: Object.assign(reply, { keep_limit_reached: true }) });
    }, { times: 1 });
    await boxes().first().fill('Schönen Morgen.');
    await el('save').click();
    await isClosed();
    await textIs('#translate-keep-error', 'The correction was saved, but this result is not protected');
    await translationIs('Schönen Morgen.');
    console.log('a translation of an earlier version: OK');

    // A typed text; the answer of its save is lost.
    await show(TYPED);
    await openDialog();
    assert.strictEqual(await el('original').textContent(), TYPED.original);
    assert.strictEqual(await el('original').getAttribute('lang'), 'en');
    assert.strictEqual(await el('text').inputValue(), TYPED.text);
    assert.strictEqual(await el('text').getAttribute('lang'), 'de');
    assert(await el('lines-hint').isHidden() && await el('original-note').isHidden());
    assert.strictEqual(await boxes().count(), 0);
    assert.strictEqual(await el('reason').textContent(), 'Change the text first.');
    await shootAll('typed');
    await el('text').fill('');
    await el('save').click();
    await textIs(DIALOG + 'error', 'The translation is empty.');
    await el('text').fill('Der Brief ist hier.');
    await page.keyboard.press('Enter');
    await page.keyboard.type('Er ist sehr lang.');
    await page.route('**/api/translate/*/text', async (route) => {
      await route.fetch();
      await route.abort();
    }, { times: 1 });
    await el('save').click();
    await isClosed();
    await announced('The corrections were saved.');
    await translationIs('Der Brief ist hier.\nEr ist sehr lang.');
    assert.strictEqual((await outputOf(TYPED)).info.translation, 'Der Brief ist hier.\nEr ist sehr lang.');
    console.log('a typed text: OK');

    // Transcribe's dialog keeps its own route, words and no trace of the translation.
    await show(TALK);
    await openDialog(page, '#transcribe-correct');
    assert.deepStrictEqual(await boxes().evaluateAll((all) => all.map((box) => box.value)), TALK.lines);
    assert.strictEqual(await originals.locator('visible=true').count(), 0);
    assert(await el('whole-original').isHidden() && await el('plain').isHidden() && await el('original-note').isHidden());
    assert(await el('lines-hint').isVisible());
    await shootAll('transcribe');
    await boxes().nth(1).fill('Welcome, all.');
    await el('save').click();
    await isClosed();
    await announced('The corrections were saved. This transcript is now marked Keep.');
    await textIs('#transcribe-result-text', 'Welcome, all.');
    await openDialog(page, '#transcribe-correct');
    await el('restore').click();
    await answer('accept');
    await isClosed();
    await announced('The original text is back.');
    await textIs('#transcribe-result-text', TALK.lines.join('\n'));
    console.log('Transcribe: OK');

    assert.deepStrictEqual(pageErrors, []);
    console.log('correct-translation: OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
