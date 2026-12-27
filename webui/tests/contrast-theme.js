/*
 * contrast-theme.js -- checks in a browser, by the pixels of screenshots, that a contrast theme of the system (forced
 * colours), light and dark, shows sliders, progress bars, the line of the compare view, checked marks and the keyboard
 * focus, and that the normal themes keep their colours. Run:
 * node webui/tests/contrast-theme.js http://127.0.0.1:PORT/ [FOLDER]  (FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const path = require('path');
const { chromium } = require('playwright');

const VISIBLE_CONTRAST = 3;
const BLUE = [13, 110, 253];
const picture = (colour) => 'data:image/svg+xml,' + encodeURIComponent(
  `<svg xmlns="http://www.w3.org/2000/svg" width="200" height="60"><rect width="200" height="60" fill="${colour}"/></svg>`);
const progress = (id, attributes) =>
  `<div class="progress mb-2" id="${id}"><div class="progress-bar" ${attributes}></div></div>`;
const compare = (id, colour, state) =>
  `<div class="compare" id="${id}" data-compare="${state}"><img src="${picture(colour)}" alt=""><span class="compare-line"></span></div>`;
const box = (id, type, attributes) => `<input class="form-check-input m-2" type="${type}" id="${id}" ${attributes}>`;

const SAMPLES = `<div id="samples" style="width: 420px; padding: 20px">
  <input type="range" class="form-range" id="range" value="50">
  <input type="range" class="form-range" id="range-disabled" value="50" disabled>
  ${progress('bar-0', 'style="width: 0%"')}
  ${progress('bar-40', 'style="width: 40%"')}
  ${progress('bar-100', 'style="width: 100%"')}
  ${progress('bar-unknown', 'style="width: 100%"').replace('progress-bar', 'progress-bar is-indeterminate')}
  <ul class="classify-classes"><li class="classify-class"></li><li class="classify-class">
    ${progress('bar-class', 'style="width: 40%"').replace('mb-2', 'classify-class-bar')}</li></ul>
  ${compare('line-white', '#fff', 'on')} ${compare('line-black', '#000', 'on')} ${compare('line-off', '#fff', 'off')}
  <div>${['checkbox', 'radio'].map((type) => box(type + '-off', type, '') + box(type + '-on', type, 'checked') +
    box(type + '-disabled-off', type, 'disabled') + box(type + '-disabled-on', type, 'checked disabled')).join('')}
    ${box('checkbox-some', 'checkbox', '')}
    <span class="form-check form-switch d-inline-block">${box('switch-on', 'checkbox', 'checked')}</span></div>
  <div class="position-relative" id="indicator" style="height: 10px"><span class="job-indicator-bar"><span style="width: 40%"></span></span></div>
  <div class="d-flex gap-3 mt-3"><button class="btn btn-primary" id="button">Run</button>
    <input type="radio" class="btn-check" id="toggle"><label class="btn btn-outline-secondary" for="toggle" id="toggle-label">All</label>
    <input class="form-control" id="field"><select class="form-select" id="list"></select>
    <span class="studio border-0"><input class="field" id="studio-field" size="4"></span></div>
</div>`;

// The controls that take the keyboard focus, and the element that shows it.
const FOCUS_RINGS = { range: 'range', button: 'button', toggle: 'toggle-label', field: 'field', list: 'list',
  'studio-field': 'studio-field', 'checkbox-off': 'checkbox-off', 'checkbox-on': 'checkbox-on', 'radio-on': 'radio-on',
  'switch-on': 'switch-on' };

function luminance(colour) {
  const [red, green, blue] = colour.map((part) => part / 255)
    .map((part) => part <= 0.04045 ? part / 12.92 : Math.pow((part + 0.055) / 1.055, 2.4));
  return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
}

function contrast(colour, other) {
  const [low, high] = [luminance(colour), luminance(other)].sort((a, b) => a - b);
  return (high + 0.05) / (low + 0.05);
}

(async () => {
  const browser = await chromium.launch();
  try {
    // The samples in a page with the client's own style sheets.
    async function openSamples(theme, options) {
      const page = await browser.newPage({ viewport: { width: 460, height: 640 }, ...options });
      await page.goto(process.argv[2]);
      await page.evaluate(([html, wantedTheme]) => {
        document.documentElement.dataset.bsTheme = wantedTheme;
        document.body.innerHTML = html;
        document.getElementById('checkbox-some').indeterminate = true;
      }, [SAMPLES, theme]);
      await page.evaluate(() => Promise.all(Array.from(document.images, (image) => image.decode())));
      return page;
    }

    // The pixels of one element, enlarged by margin: at(x, y) and all of them, as [red, green, blue].
    async function pixelsOf(page, id, margin = 0) {
      const area = await page.locator('#' + id).boundingBox();
      const clip = { x: Math.floor(area.x) - margin, y: Math.floor(area.y) - margin,
        width: Math.ceil(area.width) + 2 * margin, height: Math.ceil(area.height) + 2 * margin };
      const png = (await page.screenshot({ clip: clip, animations: 'disabled' })).toString('base64');
      const image = await page.evaluate(async (data) => {
        const shot = new Image();
        shot.src = 'data:image/png;base64,' + data;
        await shot.decode();
        const context = new OffscreenCanvas(shot.width, shot.height).getContext('2d');
        context.drawImage(shot, 0, 0);
        return { width: shot.width, height: shot.height,
          data: Array.from(context.getImageData(0, 0, shot.width, shot.height).data) };
      }, png);
      const at = (x, y) => image.data.slice((y * image.width + x) * 4, (y * image.width + x) * 4 + 3);
      const all = [];
      for (let pixelPos = 0; pixelPos < image.data.length; pixelPos += 4) {
        all.push(image.data.slice(pixelPos, pixelPos + 3));
      }
      return { width: image.width, height: image.height, at: at, all: all };
    }

    const middle = (pixels) => pixels.at(Math.floor(pixels.width / 2), Math.floor(pixels.height / 2));
    const assertVisible = (colour, other, what) => assert(contrast(colour, other) >= VISIBLE_CONTRAST,
      `${what}: ${colour} on ${other}`);
    const visibleCount = (pixels, ground) =>
      pixels.all.filter((colour) => contrast(colour, ground) >= VISIBLE_CONTRAST).length;

    // The theme of the page and that of the system are independent of each other.
    async function checkContrastTheme(systemTheme, theme) {
      const page = await openSamples(theme, { forcedColors: 'active', colorScheme: systemTheme });
      assert(await page.evaluate(() => matchMedia('(forced-colors: active)').matches));
      if (process.argv[3]) {
        await page.screenshot({ path: path.join(process.argv[3], `contrast-${systemTheme}-page-${theme}.png`), animations: 'disabled' });
      }
      const ground = (await pixelsOf(page, 'samples')).at(2, 2);

      for (const id of ['range', 'range-disabled']) {
        const range = await pixelsOf(page, id);
        assertVisible(middle(range), ground, id + ' thumb');
        const quarter = Math.floor(range.width / 4);
        const column = Array.from({ length: range.height }, (_, y) => range.at(quarter, y));
        assert.strictEqual(column.filter((colour) => contrast(colour, ground) >= VISIBLE_CONTRAST).length, 2, id + ' track');
      }
      const enabledThumb = middle(await pixelsOf(page, 'range'));
      assert.notDeepStrictEqual(middle(await pixelsOf(page, 'range-disabled')), enabledThumb);
      await page.keyboard.press('Tab');
      assert.strictEqual(await page.evaluate(() => document.activeElement.id), 'range');
      for (const [id, ringId] of Object.entries(FOCUS_RINGS)) {
        await page.locator('#' + id).focus();
        const focused = await pixelsOf(page, ringId, 4);
        await page.locator('#' + id).blur();
        const ringCount = visibleCount(focused, ground) - visibleCount(await pixelsOf(page, ringId, 4), ground);
        assert(ringCount > focused.width + focused.height, `${id} focus ring: ${ringCount} pixels`);
      }
      await page.locator('#range').hover();
      await page.mouse.down();
      assertVisible(middle(await pixelsOf(page, 'range')), ground, 'pressed thumb');
      await page.mouse.up();

      for (const [id, percent] of [['bar-0', 0], ['bar-40', 40], ['bar-100', 100], ['bar-class', 40]]) {
        const bar = await pixelsOf(page, id);
        const row = Math.floor(bar.height / 2);
        const at = (part) => bar.at(Math.round(bar.width * part / 100), row);
        assertVisible(bar.at(0, row), ground, id + ' left edge');
        assertVisible(bar.at(bar.width - 1, row), ground, id + ' right edge');
        for (const part of [5, 35, 45, 95]) {
          if (part < percent) {
            assertVisible(at(part), ground, `${id} at ${part}%`);
          } else {
            assert.deepStrictEqual(at(part), ground, `${id} at ${part}%`);
          }
        }
      }
      const indicator = await pixelsOf(page, 'indicator');
      assertVisible(indicator.at(20, 8), ground, 'indicator bar');
      assert.deepStrictEqual(indicator.at(indicator.width - 20, 8), ground);
      // A bar without a known fraction has a light part that moves, so it does not look like a full one.
      assert.notStrictEqual(await page.locator('#bar-unknown > div').evaluate((bar) =>
        getComputedStyle(bar).backgroundImage), 'none');
      assertVisible((await pixelsOf(page, 'bar-unknown')).at(200, 8), ground, 'bar-unknown');

      for (const [id, colour] of [['line-white', [255, 255, 255]], ['line-black', [0, 0, 0]]]) {
        const view = await pixelsOf(page, id);
        assert.deepStrictEqual(view.at(20, 30), colour);
        const lineCount = Array.from({ length: 10 }, (_, x) => view.at(95 + x, 30))
          .filter((pixel) => contrast(pixel, colour) >= VISIBLE_CONTRAST).length;
        assert(lineCount >= 2, `${id}: ${lineCount} pixels`);
      }
      assert.deepStrictEqual(middle(await pixelsOf(page, 'line-off')), [255, 255, 255]);
      assert(await page.locator('#line-off .compare-line').isHidden());

      for (const type of ['checkbox', 'radio']) {
        for (const state of ['', '-disabled']) {
          const off = await pixelsOf(page, type + state + '-off');
          const on = await pixelsOf(page, type + state + '-on');
          assert(visibleCount(off, ground) >= 20, type + state + ' box');
          assert(visibleCount(on, ground) >= visibleCount(off, ground) + 15, type + state + ' mark');
        }
      }
      // A checked box is filled with a mark in it; a partly checked one looks like neither.
      const checked = await pixelsOf(page, 'checkbox-on');
      const some = await pixelsOf(page, 'checkbox-some');
      const fill = checked.at(Math.floor(checked.width / 2), 3);
      assertVisible(fill, ground, 'checkbox fill');
      assert(visibleCount(checked, fill) >= 8, 'checkbox mark');
      assert.notDeepStrictEqual(some.all, checked.all);
      assert.notDeepStrictEqual(some.all, (await pixelsOf(page, 'checkbox-off')).all);
      assert.deepStrictEqual((await pixelsOf(page, 'switch-on')).at(8, 8), BLUE);
      await page.close();
      console.log(`contrast theme, ${systemTheme}, page ${theme}: OK`);
    }

    async function checkNormalTheme(theme) {
      const page = await openSamples(theme, {});
      const styleOf = (selector, name) => page.locator(selector).evaluate((element, property) =>
        getComputedStyle(element)[property], name);
      const colourOf = (variable) => page.evaluate((name) => {
        const probe = document.body.appendChild(document.createElement('i'));
        probe.style.color = `var(${name})`;
        const colour = getComputedStyle(probe).color;
        probe.remove();
        return colour;
      }, variable);
      assert.deepStrictEqual(middle(await pixelsOf(page, 'range')), BLUE);
      assert.strictEqual(await styleOf('#bar-40', 'borderTopWidth'), '0px');
      assert.strictEqual(await styleOf('#bar-40 > div', 'backgroundColor'), `rgb(${BLUE.join(', ')})`);
      assert.strictEqual(await styleOf('#bar-class > div', 'backgroundColor'), await colourOf('--bs-secondary-color'));
      assert.strictEqual(await styleOf('#line-white .compare-line', 'backgroundColor'), await colourOf('--bs-body-bg'));
      assert((await styleOf('#line-white .compare-line', 'boxShadow')).startsWith(await colourOf('--bs-border-color')));
      assert.strictEqual(await styleOf('#checkbox-on', 'appearance'), 'none');
      assert.strictEqual(await styleOf('#checkbox-on', 'backgroundColor'), `rgb(${BLUE.join(', ')})`);
      assert.strictEqual(await styleOf('#checkbox-disabled-on', 'opacity'), '0.5');
      await page.keyboard.press('Tab');
      for (const [id, ringId] of Object.entries(FOCUS_RINGS)) {
        await page.locator('#' + id).focus();
        assert.strictEqual(await styleOf('#' + ringId, 'outlineStyle'), 'none', id);
      }
      if (process.argv[3]) {
        await page.screenshot({ path: path.join(process.argv[3], 'normal-' + theme + '.png'), animations: 'disabled' });
      }
      await page.close();
      console.log(`normal theme, ${theme}: OK`);
    }

    await Promise.all(['light', 'dark'].flatMap((theme) =>
      [checkContrastTheme('light', theme), checkContrastTheme('dark', theme), checkNormalTheme(theme)]));
    console.log('contrast-theme: OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
