/*
 * dialogs.js -- checks in a browser the shared question (webui.confirm) when the screen changes, where the focus goes after
 * it, and the side panels that are closed while they open. Run: node webui/tests/dialogs.js http://127.0.0.1:PORT/
 * (a server of its own with a throwaway --data-dir)
 */
'use strict';

const assert = require('assert');
const { chromium } = require('playwright');

const WIDE = { width: 1280, height: 900 };
const NARROW = { width: 600, height: 900 };
// Name, width, screen, button that opens it.
const PANELS = [
  ['screens-panel', NARROW, 'home', '#screens-open'],
  ['screens-panel', WIDE, 'home', '#screens-open'],
  ['jobs-panel', WIDE, 'home', '[data-bs-target="#jobs-panel"]'],
  ['chat-settings', WIDE, 'chat', '#chat-settings-open'],
  ['chat-sidebar', NARROW, 'chat', '#chat-sidebar-open']
];

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: WIDE });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const dialog = page.locator('#confirm-dialog');
    const open = async (address) => {
      await page.goto(new URL('#' + address, process.argv[2]).href);
      await page.locator('#screen-' + address.split('/')[0]).waitFor();
    };
    const waitFocus = (selector) => page.waitForFunction((wanted) => document.activeElement.matches(wanted), selector, { timeout: 5000 });
    const headingOf = (screen) => `[data-screen="${screen}"] h1`;

    // Opens a question with the focus on opener. isFadingIn: returns while the dialog fades in.
    async function ask(opener, isFadingIn = false) {
      await page.evaluate(([selector, isEarly]) => new Promise((resolve) => {
        window.answer = 'none';
        document.querySelector(selector).focus();
        if (!isEarly) {
          document.getElementById('confirm-dialog').addEventListener('shown.bs.modal', () => resolve(), { once: true });
        }
        window.webui.confirm({ title: 'Go on?', text: 'A question.', acceptLabel: 'Yes', cancelLabel: 'No' }).then((value) => { window.answer = value; });
        if (isEarly) {
          resolve();
        }
      }), [opener, isFadingIn]);
    }

    async function expectAnswer(value) {
      await page.waitForFunction(() => window.answer !== 'none', null, { timeout: 5000 });
      assert.strictEqual(await page.evaluate(() => window.answer), value);
      await dialog.waitFor({ state: 'hidden' });
      assert.strictEqual(await page.locator('.modal-backdrop').count(), 0);
    }

    // Back while the question is open, and while it fades in.
    await open('home');
    await page.evaluate(() => { window.location.hash = '#translate'; });
    await page.locator('#screen-translate').waitFor();
    for (const isFadingIn of [false, true]) {
      await ask('#translate-text', isFadingIn);
      await page.goBack();
      await expectAnswer(false);
      await waitFocus(headingOf('home'));
      await page.goForward();
      await page.locator('#screen-translate').waitFor();
    }

    // Yes in the fade-in stands when the screen changes after it, and is ignored after the change.
    for (const isYesFirst of [true, false]) {
      await ask('#translate-text', true);
      await page.evaluate((isFirst) => {
        const steps = [() => document.getElementById('confirm-dialog-accept').click(),
          () => document.dispatchEvent(new CustomEvent('webui:route', { detail: { screenName: 'translate', subPath: [], isScreenChange: true } }))];
        (isFirst ? steps : steps.reverse()).forEach((step) => step());
      }, isYesFirst);
      await expectAnswer(isYesFirst);
    }

    // Without a change of the screen the opener gets the focus back; a hidden one leaves it to the heading.
    await ask('#translate-text');
    await page.keyboard.press('Escape');
    await expectAnswer(false);
    await waitFocus('#translate-text');
    await ask('#translate-text');
    await page.evaluate(() => { document.getElementById('translate-text').hidden = true; });
    await page.locator('#confirm-dialog-accept').click();
    await expectAnswer(true);
    await waitFocus(headingOf('translate'));
    console.log('question and screen change: OK');

    // Another part of the same screen keeps the question.
    await open('checkpoints/music');
    await ask('#checkpoints-search');
    await page.evaluate(() => { window.location.hash = '#checkpoints/image'; });
    await page.waitForFunction(() => document.querySelector('[data-screen="checkpoints"]').dataset.route === 'image');
    assert(await dialog.evaluate((element) => element.classList.contains('show')));
    assert.strictEqual(await page.evaluate(() => window.answer), 'none');
    await page.locator('#confirm-dialog-accept').click();
    await expectAnswer(true);
    await waitFocus('#checkpoints-search');
    console.log('question and part of a screen: OK');

    for (const [id, viewport, screen, opener] of PANELS) {
      await page.setViewportSize(viewport);
      await open(screen);
      const panel = page.locator('#' + id);
      const closed = () => page.waitForFunction((panelId) => {
        const element = document.getElementById(panelId);
        return !element.matches('.show, .showing, .hiding') && !document.querySelector('.offcanvas-backdrop');
      }, id, { timeout: 5000 });
      const openPanel = async () => {
        await page.locator(opener).click();
        await page.waitForFunction((panelId) => document.getElementById(panelId).matches('.show:not(.hiding)') &&
          document.getElementById(panelId).contains(document.activeElement), id, { timeout: 5000 });
      };
      // A double click, then Escape before the panel has the focus.
      for (const closeEarly of [
        () => page.evaluate((selector) => { const button = document.querySelector(selector); button.focus(); button.click(); button.click(); }, opener),
        () => page.evaluate((selector) => {
          const button = document.querySelector(selector);
          button.focus();
          button.click();
          button.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
        }, opener)
      ]) {
        await closeEarly();
        assert(await panel.evaluate((element) => element.matches('.showing, .show')), id);
        await closed();
        await waitFocus(opener);
        await openPanel();
        await page.keyboard.press('Escape');
        await closed();
        await waitFocus(opener);
      }
      console.log(`${id}, ${viewport.width} px: OK`);
    }

    // The callers that close a panel while it opens: Activity, "All screens", the conversation list and "More models".
    await page.setViewportSize(WIDE);
    await open('home');
    await page.evaluate(() => {
      document.querySelector('[data-bs-target="#jobs-panel"]').click();
      window.webui.closeActivity();
      window.location.hash = '#translate';
    });
    await page.locator('.offcanvas-backdrop').waitFor({ state: 'detached' });
    await waitFocus(headingOf('translate'));
    await page.setViewportSize(NARROW);
    await page.evaluate(() => {
      document.querySelector('#screens-open').click();
      window.location.hash = '#home';
    });
    await page.locator('.offcanvas-backdrop').waitFor({ state: 'detached' });
    await waitFocus(headingOf('home'));
    await open('chat');
    await page.evaluate(() => {
      document.querySelector('#chat-sidebar-open').click();
      document.querySelector('#chat-new-conversation').click();
    });
    await page.locator('.offcanvas-backdrop').waitFor({ state: 'detached' });
    assert(!await page.locator('#chat-sidebar').evaluate((element) => element.matches('.show, .showing')));
    await page.setViewportSize(WIDE);
    await page.evaluate(() => {
      document.querySelector('#chat-settings-open').click();
      document.querySelector('#chat-settings .checkpoint-choice-more').click();
    });
    await page.locator('#screen-checkpoints').waitFor();
    await page.locator('.offcanvas-backdrop').waitFor({ state: 'detached' });
    await waitFocus(headingOf('checkpoints'));
    console.log('panels closed by the page: OK');

    // A question from the conversation list: the list, still open, is hidden with its screen.
    await page.setViewportSize(NARROW);
    await open('home');
    await page.evaluate(() => { window.location.hash = '#chat'; });
    await page.locator('#chat-sidebar-open').click();
    await page.waitForFunction(() => document.getElementById('chat-sidebar').contains(document.activeElement));
    await ask('#chat-new-conversation');
    await page.goBack();
    await page.waitForFunction(() => window.answer === false);
    await waitFocus(headingOf('home'));
    console.log('question over a panel: OK');
    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
