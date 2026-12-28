/*
 * navigation.js -- checks in a browser the links of the screens: one row with the current screen from 992 px, also beside a
 * long Activity title, the "All screens" panel, the bottom bar below 992 px, and the sections of Home.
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

const MOST_USED = ['synth-music', 'synth-sound', 'enlarge', 'chat', 'coder', 'speak', 'checkpoints', 'dependencies'];

// Runs in the page while Home shows: the problems of its sections. "All screens" gives the expected categories.
function homeProblems({ mostUsed, columnCount }) {
  const problems = [];
  const expectEqual = (actual, expected, text) => {
    if (JSON.stringify(actual) !== JSON.stringify(expected)) {
      problems.push(`${text}: ${JSON.stringify(actual)}, not ${JSON.stringify(expected)}`);
    }
  };
  const sectionOf = (list) => ({ title: document.getElementById(list.getAttribute('aria-labelledby')).textContent,
    screens: Array.from(list.querySelectorAll('a'), (link) => link.hash.slice(1)) });
  const home = document.getElementById('screen-home');
  const grids = Array.from(home.querySelectorAll('.home-tiles'));
  const expected = Array.from(document.querySelectorAll('#screens-list ul'), sectionOf).map((group) => ({
    title: group.title === 'Home and chat' ? 'Chat and results' : group.title,
    screens: group.screens.filter((screen) => screen !== 'home') }));
  expectEqual(grids.map(sectionOf), [{ title: 'Most used', screens: mostUsed }].concat(expected), 'sections');
  expectEqual(grids.map((grid) => grid.getAttribute('role')), grids.map(() => 'group'), 'roles');
  grids.forEach((grid) => expectEqual(getComputedStyle(grid).gridTemplateColumns.split(' ').length, columnCount, 'columns'));
  expectEqual(Array.from(home.querySelectorAll('#home-most-used, .home-note, #home-results, #home-groups'), (part) => part.id || part.className),
    ['home-most-used', 'home-note', 'home-results', 'home-groups'], 'order of the parts');
  const formats = new Set(Array.from(home.querySelectorAll('.home-tile'), (tile) => {
    const style = getComputedStyle(tile);
    return [style.width, style.padding, style.flexDirection, style.borderWidth, getComputedStyle(tile.querySelector('.home-tile-title')).fontSize].join(' ');
  }));
  expectEqual(formats.size, 1, 'tile formats: ' + Array.from(formats).join('; '));
  mostUsed.forEach((screen) => {
    const copies = Array.from(home.querySelectorAll(`.home-tile[href="#${screen}"]`), (tile) => [tile.dataset.state, tile.innerText]);
    expectEqual(copies, [copies[0], copies[0]], 'the two tiles of ' + screen);
  });
  const ids = Array.from(document.querySelectorAll('[id]'), (element) => element.id);
  expectEqual(ids.filter((id, idPos) => ids.indexOf(id) !== idPos), [], 'ids that occur twice');
  expectEqual(Array.from(home.querySelectorAll('h1, h2, h3, h4'), (heading) => heading.tagName),
    ['H1'].concat(Array(expected.length + 2).fill('H2')), 'headings');
  // The keyboard follows the markup.
  const places = Array.from(home.querySelectorAll('.home-tile'), (tile) => tile.getBoundingClientRect());
  expectEqual(places.every((place, placePos) => placePos === 0 || place.top > places[placePos - 1].top + 1 ||
    (Math.abs(place.top - places[placePos - 1].top) <= 1 && place.left > places[placePos - 1].left)), true, 'tiles in the order of the markup');
  expectEqual(document.documentElement.scrollWidth <= window.innerWidth, true, 'no sideways scrolling');
  return problems;
}

// Runs in the page: gives every speech model these fields and returns the state and text of both Speak tiles.
function speakTiles(entryFields) {
  window.webui.checkpoints.byTask('speech').forEach((entry) => Object.assign(entry, entryFields));
  window.webui.checkpoints.notify();
  return Array.from(document.querySelectorAll('.home-tile[href="#speak"]'), (tile) => [tile.dataset.state,
    tile.querySelector('.home-tile-status').innerText.trim()]);
}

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
    ['Pictures and video', 'Speech and sound', 'Home and chat', 'Texts', 'Training and models', 'Tables']);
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
      await waitFocus('#screens-list a[href="#cutout"]');
      await page.keyboard.press('Enter');
      await panelIs('closed');
      await waitFocus('[data-screen="cutout"] h1');
    }
    // A window that crosses 992 px closes it.
    await page.locator('#screens-open').click();
    await panelIs('open');
    await setWidth(600);
    await panelIs('closed');
    await waitFocus('[data-screen="cutout"] h1');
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

    // Home: "Most used", then the categories of "All screens" with a second tile for each of "Most used".
    await show('home');
    await page.waitForFunction(() => !document.querySelector('.home-tile[data-state="loading"]') &&
      document.querySelector('.dependencies-summary').hasAttribute('data-available'), null, { timeout: 15000 });
    for (const [width, columnCount] of [[1280, 4], [768, 2], [375, 1], [320, 1]]) {
      await setWidth(width);
      assert.deepStrictEqual(await page.evaluate(homeProblems, { mostUsed: MOST_USED, columnCount: columnCount }), [], `${width} px`);
      await screenshot('home-' + width);
    }
    for (const [entryFields, tile] of [
      [{ disk_state: 'missing', state: 'downloading', job_id: null }, ['downloading', 'Downloading \u00b7 0%']],
      [{ disk_state: 'on_disk', state: 'on_disk' }, ['ready', 'Ready']],
      [{ disk_state: 'missing', state: 'missing' }, ['missing', 'Needs a download']]]) {
      assert.deepStrictEqual(await page.evaluate(speakTiles, entryFields), [tile, tile]);
    }
    await page.locator('#home-groups .home-tile[href="#dependencies"]').click();
    await waitFocus('[data-screen="dependencies"] h1');
    console.log('Home: OK');
    assert.deepStrictEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
