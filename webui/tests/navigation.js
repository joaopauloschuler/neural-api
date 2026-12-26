/*
 * navigation.js -- checks in a browser the links of the screens: one row with the current screen from 992 px, also beside a
 * long Activity title, the "All screens" panel, and the bottom bar below 992 px.
 * Run: node webui/tests/navigation.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway --data-dir;
 * FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const path = require('path');
const { chromium } = require('playwright');

const WIDE_WIDTHS = [992, 1100, 1260, 1280, 1500, 1920];
const LONG_JOB = { id: 1, kind: 'find_duplicates', lane: 'compute', title: 'Find Duplicates \u00b7 a file with a very long name', state: 'running',
  fraction: 0.35, step: 12000, step_count: 34000, detail: 'Text 12,000 of 34,000', phases: [], error: '',
  cancel_requested: false, queue_position: 0, created_ms: Date.now(), started_ms: Date.now(), finished_ms: null, result: {} };

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    // A running task with a long title, without a model.
    let jobs = [];
    await page.route((url) => url.pathname === '/api/jobs', (route) => route.fulfill({ json: { now_ms: Date.now(), jobs: jobs } }));
    const setWidth = (width) => page.setViewportSize({ width: width, height: 900 });
    const waitFocus = (selector) => page.waitForFunction((wanted) => document.activeElement.matches(wanted), selector, { timeout: 5000 });
    const screenshot = async (name) => {
      if (process.argv[3]) {
        await page.screenshot({ path: path.join(process.argv[3], name + '.png') });
      }
    };
    // Shows a screen and waits until the page has drawn it.
    const show = (screen) => page.evaluate((name) => new Promise((resolve) => {
      window.location.hash = '#' + name;
      requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    }), screen);
    const isFullyVisible = (screen) => page.evaluate((name) => {
      const nav = document.getElementById('screen-nav').getBoundingClientRect();
      const link = document.querySelector(`#screen-nav [data-screen-link="${name}"]`).getBoundingClientRect();
      return link.width > 0 && link.left >= nav.left - 1 && link.right <= nav.right + 1;
    }, screen);

    await page.goto(new URL('#home', process.argv[2]).href);
    const screens = await page.locator('[data-screen]').evaluateAll((elements) =>
      elements.map((element) => ({ name: element.dataset.screen, linkName: element.dataset.parentScreen || element.dataset.screen })));
    const listedScreens = screens.filter((screen) => screen.name === screen.linkName).map((screen) => screen.name);

    // Problems of the row of links, and how many links it shows.
    const checkRow = (linkName) => page.evaluate((name) => {
      const box = (selector) => document.querySelector(selector).getBoundingClientRect();
      const nav = box('#screen-nav');
      const all = box('#screens-open');
      const links = Array.from(document.querySelectorAll('#screen-nav a')).filter((link) => link.offsetWidth > 0);
      const boxes = links.map((link) => link.getBoundingClientRect());
      const current = links.filter((link) => link.getAttribute('aria-current') === 'page').map((link) => link.dataset.screenLink);
      const problems = [];
      const expect = (isTrue, text) => { if (!isTrue) { problems.push(text); } };
      expect(new Set(boxes.concat(all).map((link) => Math.round(link.top + link.height / 2))).size === 1, 'more than one row');
      expect(current.join() === name, 'current link: ' + current.join());
      expect(boxes.every((link) => link.left >= nav.left - 0.5 && link.right <= nav.right + 0.5), 'a link is cut');
      expect(boxes.every((link, linkPos) => linkPos === 0 || link.left >= boxes[linkPos - 1].right), 'links overlap');
      expect(nav.left >= box('#app-brand').right && nav.right <= all.left && all.right <= box('.app-jobs').left, 'the parts overlap');
      expect(box('.app-jobs').right <= window.innerWidth, 'Activity is cut');
      expect(document.documentElement.scrollWidth <= window.innerWidth, 'the page scrolls sideways');
      expect(document.getElementById('screens-open').innerText.trim() === 'All screens', 'the button says something else');
      expect(document.getElementById('screen-nav-left').hidden && document.getElementById('screen-nav-right').hidden, 'arrows');
      return { problems: problems, linkCount: links.length };
    }, linkName);

    for (const isLong of [false, true]) {
      if (isLong) {
        // The room for the links changes, the screen and the window do not.
        await setWidth(1280);
        await show('blur');
        const { linkCount } = await checkRow('blur');
        jobs = [LONG_JOB];
        await page.waitForFunction((count) => Array.from(document.querySelectorAll('#screen-nav a')).filter((link) =>
          link.offsetWidth > 0).length < count, linkCount, { timeout: 15000 });
      }
      const counts = [];
      for (const width of WIDE_WIDTHS) {
        await setWidth(width);
        if (isLong) {
          // Another progress text or title leaves the links where they are.
          const shownLinks = () => page.locator('#screen-nav a:visible').evaluateAll((links) =>
            links.map((link) => link.dataset.screenLink + ' ' + link.getBoundingClientRect().left));
          const waitDetail = (text) => page.waitForFunction((wanted) =>
            document.getElementById('job-indicator').getAttribute('aria-label').includes(wanted), text, { timeout: 15000 });
          await show('blur');
          const linksBefore = await shownLinks();
          jobs = [Object.assign({}, LONG_JOB, { title: 'Chat', detail: '7%' })];
          await waitDetail('Activity: Chat,');
          await show('blur');
          assert.deepStrictEqual(await shownLinks(), linksBefore, `${width} px, another progress`);
          jobs = [LONG_JOB];
          await waitDetail('a very long name');
        }
        const linkCounts = [];
        for (const screen of screens) {
          await show(screen.name);
          const row = await checkRow(screen.linkName);
          assert.deepStrictEqual(row.problems, [], `${width} px, ${screen.name}`);
          linkCounts.push(row.linkCount);
        }
        counts.push(`${width} px ${Math.min(...linkCounts)}-${Math.max(...linkCounts)}`);
        await screenshot(`row-${width}${isLong ? '-activity' : ''}`);
      }
      console.log(`one row${isLong ? ' beside a long Activity title' : ''}, links shown: ${counts.join(', ')}: OK`);
    }
    jobs = [];
    await page.waitForFunction(() => document.getElementById('job-indicator').dataset.state === 'idle', null, { timeout: 15000 });

    // A link that has the focus stays when the room shrinks; a hidden link is not in the Tab order.
    await setWidth(1920);
    await show('home');
    const lastShown = await page.locator('#screen-nav a:visible:not([data-nav-first])').last().getAttribute('data-screen-link');
    await page.locator(`#screen-nav [data-screen-link="${lastShown}"]`).focus();
    await setWidth(1100);
    await page.waitForFunction(() => document.querySelectorAll('#screen-nav [data-overflow]').length > 15);
    await waitFocus(`[data-screen-link="${lastShown}"]`);
    assert(await isFullyVisible(lastShown));
    const shownNames = await page.locator('#screen-nav a:visible').evaluateAll((links) => links.map((link) => link.dataset.screenLink));
    await page.locator('#app-brand').focus();
    for (const name of shownNames) {
      await page.keyboard.press('Tab');
      await waitFocus(`#screen-nav [data-screen-link="${name}"]`);
    }
    await page.keyboard.press('Tab');
    await waitFocus('#screens-open');
    console.log('focus in the row: OK');

    // The panel lists every screen that no other screen opens, once, by its full name.
    assert.deepStrictEqual(await page.locator('#screens-list a').evaluateAll((links) => links.map((link) => link.hash.slice(1)).sort()),
      listedScreens.slice().sort());
    assert.deepStrictEqual(await page.locator('#screens-list ul').evaluateAll((lists) => lists.map((list) =>
      document.getElementById(list.getAttribute('aria-labelledby')).textContent)),
    ['Home and chat', 'Texts', 'Tables', 'Speech and sound', 'Pictures and video', 'Training and models']);
    const panelIs = (state) => page.waitForFunction((wanted) => {
      const panel = document.getElementById('screens-panel');
      return wanted === 'open' ? panel.matches('.show:not(.hiding)') && panel.contains(document.activeElement)
        : !panel.matches('.show, .showing, .hiding') && !document.querySelector('.offcanvas-backdrop');
    }, state, { timeout: 5000 });
    for (const width of [992, 1280, 1500]) {
      await setWidth(width);
      await show('match-tables');
      await page.locator('#screens-open').focus();
      await page.keyboard.press('Enter');
      await panelIs('open');
      const panel = await page.locator('#screens-panel').boundingBox();
      assert.strictEqual(panel.y, 0);
      assert(panel.height <= 0.85 * 900 + 1, `panel of ${panel.height} px`);
      assert(await page.locator('#screens-panel .offcanvas-body').evaluate((body) => body.scrollWidth <= body.clientWidth));
      assert.strictEqual(await page.locator('#screens-list a[aria-current="page"]').textContent(), 'Match Two Tables');
      await screenshot('panel-' + width);
      await page.keyboard.press('Escape');
      await panelIs('closed');
      await waitFocus('#screens-open');
      await page.keyboard.press('Enter');
      await panelIs('open');
      for (let tabCount = 0; tabCount < 4; tabCount++) {
        await page.keyboard.press('Tab');
      }
      await waitFocus('#screens-list a[href="#coder"]');
      await page.keyboard.press('Enter');
      await panelIs('closed');
      await waitFocus('[data-screen="coder"] h1');
    }
    // A window that crosses 992 px closes it.
    await page.locator('#screens-open').click();
    await panelIs('open');
    await setWidth(600);
    await panelIs('closed');
    await waitFocus('[data-screen="coder"] h1');
    console.log('All screens: OK');

    // The bottom bar: every link is in it, arrows from 576 px only.
    for (const width of [600, 400]) {
      await setWidth(width);
      for (const screen of screens) {
        await show(screen.name);
        assert(await isFullyVisible(screen.linkName), `${width} px, ${screen.name}`);
      }
      assert.strictEqual(await page.locator('#screen-nav [data-overflow]').count(), 0);
      assert.strictEqual(await page.locator('#screen-nav a:visible').count(), listedScreens.length);
      assert.strictEqual(await page.locator('#screens-open').innerText(), 'All');
      assert.strictEqual(await page.locator('#screen-nav-left').isVisible(), width === 600);
      assert.strictEqual(await page.locator('#screen-nav-right').isVisible(), width === 600);
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
      await show('home');
      await page.waitForFunction(() => document.getElementById('screen-nav').scrollLeft === 0);
      if (width === 600) {
        assert.strictEqual(await page.locator('#screen-nav-left').getAttribute('aria-disabled'), 'true');
        await page.locator('#screen-nav-right').click();
        await page.waitForFunction(() => document.getElementById('screen-nav').scrollLeft > 0 &&
          document.getElementById('screen-nav-left').getAttribute('aria-disabled') === 'false');
      }
      await screenshot('bar-' + width);
      await page.locator('#screens-open').click();
      await panelIs('open');
      const panel = await page.locator('#screens-panel').boundingBox();
      assert.strictEqual(Math.round(panel.y + panel.height), 900);
      await screenshot('panel-' + width);
      await page.keyboard.press('Escape');
      await panelIs('closed');
    }
    console.log('bottom bar: OK');
    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
