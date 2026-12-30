/*
 * synth-typed-text.js -- checks in a browser that Studio (Synth Music) keeps refused steps and chords while their track or
 * section is missing: steps of an added track through Undo and Redo, chords typed after a section rename, steps of a section
 * through a rename, two texts whose section gets the same name, a score without a list of sections, a track deleted in the
 * score file, and another project that clears them. No model is needed. Run:
 * node webui/tests/synth-typed-text.js http://127.0.0.1:PORT/  (a server of its own with a throwaway --data-dir)
 */
'use strict';

const assert = require('assert');
const { chromium } = require('playwright');

const BAD_STEPS = 'x . ? .';
const BAD_CHORDS = 'i nonsense';
const SHARED_CHORDS = 'i VI III VII';
const SCORE = {
  version: 1, title: 'Typed text', key: 'A minor', tempo: 120, progression: SHARED_CHORDS,
  sections: [{ name: 'verse', bars: 4 }, { name: 'lift', bars: 4, progression: 'VI VII' }],
  tracks: { bass: { instrument: 'synth_bass', steps: '1 . 1 .' } },
};
const STUDIO_API = '/api/synth/studio/';

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
    page.setDefaultTimeout(10000);
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator('#' + id);
    const status = () => el('status').textContent();
    const settled = () => page.waitForFunction(() => !document.body.dataset.busy && document.querySelector('#draft-state').textContent.includes('Autosaved'));
    const waitStatus = (text) => page.waitForFunction((wanted) => document.getElementById('status').textContent.includes(wanted), text);
    const asksBeforeUnload = () => page.evaluate(() => {
      const event = new Event('beforeunload', { cancelable: true });
      window.dispatchEvent(event);
      return event.defaultPrevented;
    });
    // How often the status has shown a text that contains these words.
    const saidCount = (words) => page.evaluate((wanted) => window.saidStatuses.filter((said) => said.includes(wanted)).length, words);

    async function newProject(score = SCORE) {
      const id = await page.evaluate(async ([address, text]) => {
        const reply = await fetch(address, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: text }) });
        return (await reply.json()).result.session.id;
      }, [STUDIO_API + 'load', JSON.stringify(score)]);
      await openProject(id);
      return id;
    }

    async function openProject(id) {
      await page.evaluate((hash) => { location.hash = hash; }, '#synth-music/studio/' + id);
      await page.waitForFunction((wanted) => location.hash.endsWith(wanted) && !document.body.dataset.busy &&
        document.querySelectorAll('#tracks .track').length > 0, id);
    }

    // Undo or Redo, until its version is on screen.
    async function move(button) {
      const before = await saidCount(button + ' · ');
      await el(button).click();
      await page.waitForFunction(([words, count]) => window.saidStatuses.filter((said) => said.includes(words)).length > count, [button + ' · ', before]);
      await settled();
    }

    async function rename(from, to) {
      await selectSection(from);
      await el('sec-name').fill(to);
      await el('sec-name').press('Enter');
      await page.locator(`#timeline .section[data-name="${to}"]`).waitFor();
      await settled();
    }

    async function selectSection(name) {
      const button = page.locator(`#timeline .section[data-name="${name}"] .sec-name`);
      if (await button.getAttribute('aria-pressed') !== 'true') await button.click();
      await page.waitForFunction((wanted) => document.getElementById('sec-name')?.value === wanted, name);
    }

    async function selectTrack(name) {
      await page.locator(`#tracks .track[data-name="${name}"] .name`).click();
      await page.waitForFunction((wanted) => document.getElementById('inspector-track').textContent.startsWith(wanted + ' · '), name);
    }

    async function typeSteps(text) {
      await el('insp-steps').fill(text);
      await el('insp-steps').press('Enter');
      await el('insp-steps-revert').waitFor();
    }

    async function typeChords(text) {
      await el('chords').click();
      await el('chords-input').fill(text);
      await el('chords-input').press('Enter');
      await waitStatus('The chords were not saved.');
      await el('f-time').click();
      await el('chords-revert').waitFor();
      await el('chords').waitFor();
    }

    async function closeSave() {
      await el('library-close').click();
      await el('library-dialog').waitFor({ state: 'hidden' });
    }

    async function saveIsRefused(reason) {
      await el('library-save').click();
      await page.waitForFunction((wanted) => document.getElementById('library-message').textContent.includes(wanted), reason);
      assert.strictEqual(await el('library-keep').isDisabled(), true);
      await closeSave();
    }

    async function saveWorks() {
      await el('library-save').click();
      await page.waitForFunction(() => document.getElementById('library-keep')?.disabled === false);
      await closeSave();
    }

    await page.goto(new URL('#synth-music', process.argv[2]).href);
    await page.evaluate(() => {
      window.saidStatuses = [];
      new MutationObserver((changes) => changes.forEach((change) => change.addedNodes.forEach((said) =>
        window.saidStatuses.push(said.textContent)))).observe(document.getElementById('status'), { childList: true });
    });

    // Steps of an added track.
    const first = await newProject();
    await el('f-tempo').fill('110');
    await el('f-tempo').press('Enter');
    await settled();
    await el('add-track').click();
    await page.locator('#instrument-list li[data-name="kick"]').click();
    await page.waitForFunction(() => document.getElementById('inspector-track').textContent.startsWith('kick'));
    await settled();
    await typeSteps(BAD_STEPS);
    await saveIsRefused('The steps of kick have a problem');
    const stepsKept = 'The steps typed for kick are kept. They show again when kick is back.';
    await move('undo');
    assert.strictEqual(await status(), stepsKept);
    assert.strictEqual(await asksBeforeUnload(), true);
    await saveWorks();
    await move('undo');
    assert.strictEqual(await saidCount(stepsKept), 1, 'the notice is said once');
    await move('redo');
    await move('redo');
    await selectTrack('kick');
    assert.strictEqual(await el('insp-steps').inputValue(), BAD_STEPS);
    assert.ok(await el('insp-steps-revert').isVisible());
    await saveIsRefused('The steps of kick have a problem');
    await move('undo');
    assert.strictEqual(await saidCount(stepsKept), 2, 'the notice is said again after the track returned');
    await move('redo');
    await selectTrack('kick');
    await el('insp-steps-revert').click();
    assert.notStrictEqual(await el('insp-steps').inputValue(), BAD_STEPS);
    assert.strictEqual(await asksBeforeUnload(), false);
    await saveWorks();

    // Chords typed after a rename: refused by the server, then text equal to the shared chords that did not reach it.
    for (const text of [BAD_CHORDS, SHARED_CHORDS]) {
      await newProject();
      await rename('lift', 'drop');
      if (text === SHARED_CHORDS) await page.route('**' + STUDIO_API + 'edit', (route) => route.abort());
      await typeChords(text);
      await page.unroute('**' + STUDIO_API + 'edit');
      await page.waitForFunction(() => !document.body.dataset.offline);
      await saveIsRefused('The chords of drop have a problem');
      const before = await saidCount('The chords typed for drop are kept.');
      await move('undo');
      assert.strictEqual(await status(), 'The chords typed for drop are kept. They show again when drop is back.');
      assert.strictEqual(await saidCount('The chords typed for drop are kept.'), before + 1);
      assert.strictEqual(await asksBeforeUnload(), true);
      assert.strictEqual(await el('chords-revert').isVisible(), false);
      await saveWorks();
      await move('redo');
      await selectSection('drop');
      assert.ok(await el('chords-revert').isVisible());
      await saveIsRefused('The chords of drop have a problem');
      await el('chords').click();
      assert.strictEqual(await el('chords-input').inputValue(), text);
      await el('chords-revert').click();
      await el('chords-revert').waitFor({ state: 'hidden' });
      assert.strictEqual(await asksBeforeUnload(), false);
      await saveWorks();
    }

    // Steps of a section follow its rename, and Undo of the rename.
    await newProject();
    await selectTrack('bass');
    await selectSection('lift');
    await typeSteps(BAD_STEPS);
    await rename('lift', 'drop');
    assert.strictEqual(await el('inspector-track').textContent(), 'bass · drop only');
    assert.strictEqual(await el('insp-steps').inputValue(), BAD_STEPS);
    await saveIsRefused('The steps of bass in drop have a problem');
    await move('undo');
    await selectSection('lift');
    assert.strictEqual(await el('insp-steps').inputValue(), BAD_STEPS);

    // The section goes and another one takes its name: its own typed steps stay, and Revert brings the older ones.
    await page.locator('#section-bar [data-act="remove"]').click();
    await waitStatus('The steps typed for bass in lift are kept. They show again when lift is back.');
    await selectSection('verse');
    await typeSteps('x ! x');
    await rename('verse', 'lift');
    assert.strictEqual(await el('insp-steps').inputValue(), 'x ! x');
    await el('insp-steps-revert').click();
    assert.strictEqual(await el('insp-steps').inputValue(), BAD_STEPS);
    await el('insp-steps-revert').click();
    assert.strictEqual(await asksBeforeUnload(), false);

    // A score that gives its length as bars has one section, which is not in a list.
    const { sections, ...plain } = SCORE;
    await newProject({ ...plain, bars: 4 });
    await selectTrack('bass');
    await page.locator('#timeline .sec-name').click();
    await page.waitForFunction(() => document.getElementById('inspector-track').textContent.endsWith(' only'));
    await typeSteps(BAD_STEPS);
    await saveIsRefused('The steps of bass in ');
    await el('insp-steps-revert').click();
    assert.strictEqual(await asksBeforeUnload(), false);

    // A track deleted in the score file: the notice stays on screen.
    const twoTracks = { ...SCORE, tracks: { ...SCORE.tracks, kick: { instrument: 'kick', steps: 'x . x .' } } };
    const writeScore = async (score) => {
      if (!await el('yaml-input').isVisible()) await el('yaml-toggle').click();
      await el('yaml-input').fill(JSON.stringify(score, null, 2));
      await page.waitForFunction((count) => document.querySelectorAll('#tracks .track').length === count, Object.keys(score.tracks).length);
      await settled();
    };
    await writeScore(twoTracks);
    await selectTrack('kick');
    if (await el('insp-tab-steps').isVisible()) await el('insp-tab-steps').click();
    await typeSteps(BAD_STEPS);
    await writeScore(SCORE);
    assert.strictEqual(await status(), stepsKept);

    // A lost contact, then the saved text typed again: the error does not stay on screen.
    await page.route('**' + STUDIO_API + 'text', (route) => route.abort());
    await el('yaml-input').fill(JSON.stringify(twoTracks, null, 2));
    await page.locator('#status.error').waitFor();
    await page.unroute('**' + STUDIO_API + 'text');
    await writeScore(SCORE);
    assert.strictEqual(await status(), '');

    // Another project clears them: they do not return with this one.
    const last = page.url().split('/').pop();
    await openProject(first);
    assert.strictEqual(await asksBeforeUnload(), false);
    await openProject(last);
    await move('undo');
    await selectTrack('kick');
    assert.strictEqual(await el('insp-steps').inputValue(), 'x . x .');
    assert.strictEqual(await el('insp-steps-revert').isVisible(), false);

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
