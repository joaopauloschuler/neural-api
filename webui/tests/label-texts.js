/*
 * label-texts.js -- checks the Label Texts from Examples screen in a browser: a CSV file and a sheet of an Excel file, the
 * choice of both columns, the reasons that keep "Learn and label" off, a run with its rounds, the three kinds of rows, the saved
 * CSV file, repeated texts, labels that cannot be learned, Stop, reload, Results, the links with Sort Texts, another file and one
 * text for what was learned, 400 px and 5,000 rows. Run: node webui/tests/label-texts.js http://127.0.0.1:PORT/ [FOLDER]  (a server of its own with a throwaway
 * --data-dir; FOLDER gets screenshots)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { book, rowsXml } = require('./xlsx-maker.js');

const MAX_BLOCK_MS = 700;
const MANY_ROWS = 5000;
const PREFIX = '#label-texts-';
const TOPICS = [
  { name: 'Delivery', words: ['parcel', 'courier', 'late', 'address', 'tracking', 'shipped', 'doorstep', 'driver'] },
  { name: 'Payment', words: ['invoice', 'refund', 'card', 'charged', 'price', 'bank', 'receipt', 'amount'] },
  { name: 'Account', words: ['password', 'login', 'profile', 'email', 'username', 'settings', 'locked', 'security'] }
];
const COMMON = ['please', 'the', 'my', 'again', 'today', 'still', 'about', 'help', 'with', 'question'];

const csvFile = (name, lines) => ({ name: name, mimeType: 'text/csv', buffer: Buffer.from(lines.join('\r\n') + '\r\n') });
const topicOf = (row) => TOPICS[row % TOPICS.length];

// A made-up text about the topic of row; no two rows have the same one.
function textOf(row) {
  const { words } = topicOf(row);
  const word = (list, step) => list[(row * step + Math.floor(row / 7) + step) % list.length];
  return [word(COMMON, 3), word(words, 1), word(COMMON, 7), word(words, 5), word(words, 3), word(COMMON, 1), 'no' + row].join(' ');
}

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    const el = (id) => page.locator(PREFIX + id);
    const shownText = (id) => el(id).textContent();
    const waitText = (id, text, timeout = 20000) => page.waitForFunction(([selector, wanted]) =>
      document.querySelector(selector).textContent.includes(wanted), [PREFIX + id, text], { timeout: timeout });
    const columnOf = (id) => el(id).evaluate((select) => select.selectedOptions[0].textContent);
    const chosenColumns = async () => [await columnOf('column'), await columnOf('label-column')];
    const rowTexts = () => el('rows').locator('tr').evaluateAll((rows) => rows.map((row) =>
      Array.from(row.cells).map((cell) => cell.textContent)));
    const press = (kind) => page.locator('label[for="label-texts-kind-' + kind + '"]').click();

    async function choose(file) {
      await page.setInputFiles(PREFIX + 'file', file);
      await waitText('file-name', file.name);
      await page.waitForFunction(() => !document.getElementById('label-texts-submit-reason').textContent.includes('Reading'));
    }

    async function waitTable(before) {
      await page.waitForFunction((value) => document.getElementById('screen-label-texts').dataset.screenState === 'ready' &&
        document.getElementById('label-texts-saved').value !== value && !document.getElementById('label-texts-save').disabled,
      before, { timeout: 90000 });
      assert.strictEqual(await shownText('error-text'), '');
    }

    async function start() {
      const before = await el('saved').inputValue();
      await el('submit').click();
      await waitTable(before);
    }

    // Screenshots in light and dark colours at both widths, and no sideways scroll at 400 px.
    async function takePictures(id, name) {
      for (const scheme of ['light', 'dark']) {
        if (process.argv[3] && await page.locator('html').getAttribute('data-bs-theme') !== scheme) {
          await page.locator('#theme-toggle').click();
        }
        for (const width of [1280, 400]) {
          await page.setViewportSize({ width: width, height: 1000 });
          assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), name + ' fits ' + width + ' px');
          if (process.argv[3]) {
            await el(id).evaluate((element) => element.scrollIntoView());
            await page.screenshot({ path: path.join(process.argv[3], scheme + '-' + width + '-' + name + '.png') });
          }
        }
      }
      await page.setViewportSize({ width: 1280, height: 1000 });
    }

    const hasFocus = (id) => page.waitForFunction((elementId) => document.activeElement.id === elementId, 'label-texts-' + id);

    async function chooseFill(file) {
      await page.setInputFiles(PREFIX + 'fill-file', file);
      await waitText('fill-file-name', file.name);
      await page.waitForFunction(() => !document.getElementById('label-texts-fill-reason').textContent.includes('Reading'));
    }

    async function fill() {
      const before = await el('saved').inputValue();
      await el('fill-submit').click();
      await waitTable(before);
    }

    async function savedCsv(click = () => el('save').click()) {
      const [download] = await Promise.all([page.waitForEvent('download'), click()]);
      return { name: download.suggestedFilename(), lines: fs.readFileSync(await download.path(), 'utf8').replace('\uFEFF', '').trimEnd().split('\r\n') };
    }

    await page.goto(new URL('#home', process.argv[2]).href);
    await page.locator('#home-tile-label-texts').click();
    assert.strictEqual(await page.locator('#screen-nav a[aria-current="page"]:visible').textContent(), 'Label');
    assert.strictEqual(await page.locator('#screens-list a[aria-current="page"]').textContent(), 'Label Texts from Examples');
    await page.locator('#label-texts-form a[href="#sort-texts"]').click();
    await page.locator('#sort-texts-form a[href="#label-texts"]').click();
    await waitText('submit-reason', 'Choose a CSV or Excel file.');

    // A file dropped beside the box is taken too.
    await page.locator('#label-texts-heading').evaluate((heading) => {
      const data = new DataTransfer();
      data.items.add(new File(['Text,Label\r\na,b\r\n'], 'dropped.csv', { type: 'text/csv' }));
      heading.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: data }));
    });
    await waitText('file-name', 'dropped.csv');

    // 200 rows of which 150 have a label, one row without a text, a rare label, spaces around a label.
    const labelIn = (row) => row === 3 ? 'Other…' : row === 4 ? ' Payment ' : row % 4 === 3 ? '' : topicOf(row).name;
    const mails = Array.from({ length: 200 }, (unused, row) => [row, row === 7 ? '' : textOf(row), 'web', labelIn(row)]);
    const mailLines = ['Id,Mail,Unsure,Topic'].concat(mails.map((row) => row.join(',')));
    await choose(csvFile('mails.csv', mailLines));
    assert.strictEqual(await shownText('file-size'), '200 rows, 4 columns');
    assert.deepStrictEqual(await chosenColumns(), ['Mail', 'Topic']);
    await waitText('plan', 'Learns 3 labels from 150 rows, then labels 48 rows.');
    assert.deepStrictEqual(await el('labels').locator('li').allTextContents(), ['Delivery 50', 'Payment 50', 'Account 50', 'Other… 1']);
    assert.strictEqual(await shownText('labels-note'), 'A label that fewer than 5 rows have is not learned. Its rows keep it.');
    // The labels move away from the column that the user chooses for the texts.
    await el('column').selectOption({ label: 'Topic' });
    assert.deepStrictEqual(await chosenColumns(), ['Topic', 'Id']);
    await el('label-column').selectOption({ label: 'Topic' });
    assert.strictEqual(await shownText('submit-reason'), 'The texts and the labels need two different columns.');
    assert.strictEqual(await shownText('plan'), '');
    await el('column').selectOption({ label: 'Mail' });
    // Without column names the choice stays and the first line is a row.
    await el('header').uncheck();
    assert.deepStrictEqual(await chosenColumns(), ['Column 2', 'Column 4']);
    await waitText('file-size', '201 rows');
    await el('header').check();

    let sawRound = false;
    const watchRounds = page.waitForFunction(() => /^Training round \d+, at most \d+$/.test(
      document.getElementById('label-texts-progress-text').textContent), null, { polling: 30, timeout: 60000 }).then(() => { sawRound = true; });
    await start();
    await watchRounds;
    assert(sawRound);
    const quality = /^Right in (\d+)% of (\d+) rows it had not seen\. Always answering “(Delivery|Payment|Account)” would be right in \d+%\.$/;
    assert.match(await shownText('quality-text'), quality);
    assert(Number((await shownText('quality-text')).match(quality)[1]) >= 90);
    assert(await el('quality').evaluate((box) => box.classList.contains('alert-success')));
    assert.strictEqual(await shownText('result-detail'), 'Topic · 48 of 200 rows labelled · mails.csv');
    assert.strictEqual(await shownText('left-out'), 'Never predicted, because fewer than 5 rows have it: Other….');
    assert.strictEqual(await shownText('empty-note'), '1 row has no text, so it got no label.');
    assert.deepStrictEqual([await shownText('count-labelled'), await shownText('count-yours')], ['48', '151']);
    const unsureCount = Number(await shownText('count-unsure'));
    assert.strictEqual(await shownText('guess-note'), unsureCount ? 'Labels are guesses. Check the unsure ones first.' : 'Labels are guesses. Check them before you use them.');
    assert(await el(unsureCount ? 'kind-unsure' : 'kind-labelled').isChecked());
    assert.strictEqual(await el('rows').locator('tr').count(), unsureCount || 48);
    await press('labelled');
    const labelled = await rowTexts();
    assert.strictEqual(labelled.length, 48);
    assert.strictEqual(labelled.filter((cells) => Number(cells[2].replace('%', '')) < 70).length, unsureCount);
    assert(labelled.filter((cells) => cells[1] === topicOf(Number(cells[0]) - 1).name).length >= 44);
    labelled.forEach((cells) => assert.strictEqual(cells[3], textOf(Number(cells[0]) - 1)));
    await press('yours');
    assert.strictEqual(await shownText('more-note'), '100 of 151 rows are shown.');
    await el('more').click();
    assert.strictEqual(await page.evaluate(() => document.activeElement === document.querySelectorAll('#label-texts-rows tr')[100]), true);
    assert(await el('more').isHidden());
    assert.deepStrictEqual((await rowTexts())[4], ['5', 'Payment', '–', textOf(4)]);

    // Every row and column of the file, then the three columns; the file has the name of one already.
    const saved = await savedCsv();
    assert.strictEqual(saved.name, 'mails-labelled.csv');
    assert.strictEqual(saved.lines[0], '"Id","Mail","Unsure","Topic","Labelled by","Confidence (%)","Unsure (2)"');
    assert.strictEqual(await shownText('source-note'), 'The saved file has every row and column of mails.csv, then Labelled by, Confidence (%) and Unsure (2).');
    const byRow = new Map(labelled.map((cells) => [Number(cells[0]) - 1, cells]));
    assert.deepStrictEqual(saved.lines.slice(1), mails.map(([row, text, source, label]) => {
      const cells = byRow.get(row);
      const percent = cells && cells[2].replace('%', '');
      return row + ',"' + text + '","' + source + '","' + (cells ? cells[1] : label) + '",' +
        (cells ? '"Network",' + percent + ',"' + (Number(percent) < 70 ? 'Yes' : 'No') + '"' : (label ? '"You"' : '""') + ',"","No"');
    }));
    if (process.argv[3]) {
      await press('labelled');
      for (const scheme of ['light', 'dark']) {
        if (await page.locator('html').getAttribute('data-bs-theme') !== scheme) {
          await page.locator('#theme-toggle').click();
        }
        for (const width of [1280, 400]) {
          await page.setViewportSize({ width: width, height: 1000 });
          await page.locator('#label-texts-heading').evaluate((heading) => heading.scrollIntoView());
          await page.screenshot({ path: path.join(process.argv[3], scheme + '-' + width + '-form.png') });
          await el('saved-box').evaluate((box) => box.scrollIntoView());
          await page.screenshot({ path: path.join(process.argv[3], scheme + '-' + width + '-result.png') });
        }
      }
    }
    await page.setViewportSize({ width: 400, height: 900 });
    assert(await page.locator('#app-main').evaluate((main) => main.scrollWidth <= main.clientWidth), 'fits 400 px');
    await page.setViewportSize({ width: 1280, height: 1000 });

    // The saved file again: its own columns are not taken for the labels.
    await choose(csvFile('mails-labelled.csv', saved.lines));
    assert.deepStrictEqual(await chosenColumns(), ['Mail', 'Topic']);

    // The reasons, each for what the server refuses.
    const labelledLines = (count, labelFor) => ['Text,Label'].concat(Array.from({ length: count }, (unused, row) => textOf(row) + ',' + labelFor(row)));
    const refusals = [
      [['Text,Label'], 'This file has no rows below the column names.'],
      [['Text', 'one', 'two'], 'This file has only one column.'],
      [labelledLines(60, () => ''), 'No row with a text has a label in "Label". Label at least 50 rows'],
      [labelledLines(49, (row) => topicOf(row).name), 'At least 50 rows with a text and a label are needed to learn from. "Label" has 49.'],
      [labelledLines(60, (row) => row < 48 ? topicOf(row % 2).name : 'rare' + row % 3), '"Label" has 48, without the labels that fewer than 5 rows have.'],
      [labelledLines(60, (row) => row < 57 ? 'same' : 'rare'), 'Only one label of "Label" is in 5 or more rows.'],
      [labelledLines(102, (row) => 'l' + row % 51), '"Label" has 51 different labels; up to 50 can be used, the rare ones included.'],
      [labelledLines(60, (row) => row === 9 ? 'x'.repeat(201) : topicOf(row).name), 'The label of row 10 is longer than 200 characters.'],
      [['Text,Label', 'y'.repeat(10001) + ',a'], 'The text of row 1 is longer than 10,000 characters. Shorten it, or choose another text column.'],
      [['Text,Label'].concat(Array.from({ length: 20001 }, () => 'a,b')), 'A table can have up to 20,000 rows. This file has 20,001.'],
      [[Array.from({ length: 26 }, (unused, pos) => 'c' + pos).join(',')].concat(Array.from({ length: 19500 }, () => 'a' + ',b'.repeat(25))),
        'This table has 507,000 cells; up to 500,000 can be used.'],
      [['Text,Label'].concat(Array.from({ length: 510 }, () => 'z'.repeat(9900) + ',a')), 'The texts have 5,049,000 characters together; up to 5,000,000 can be read.']
    ];
    for (const [pos, [lines, reason]] of refusals.entries()) {
      await choose(csvFile('refused' + pos + '.csv', lines));
      await el('header').check();
      if (lines[0] === 'Text,Label') {
        await el('column').selectOption({ label: 'Text' });
        await el('label-column').selectOption({ label: 'Label' });
      }
      assert((await shownText('submit-reason')).includes(reason), reason + ' -- ' + await shownText('submit-reason'));
      assert(await el('submit').isDisabled());
    }
    await page.setInputFiles(PREFIX + 'file', csvFile('wide.csv', [Array.from({ length: 51 }, (unused, pos) => 'c' + pos).join(',')]));
    await waitText('file-error', 'A table can have up to 50 columns. This file has 51.');

    // A sheet of an Excel file; no label is missing, and half of the texts are there twice.
    const twice = Array.from({ length: 120 }, (unused, row) => [textOf(row % 60).replace(/ no\d+$/, ''), topicOf(row % 60).name]);
    await choose({ name: 'twice.xlsx', mimeType: '', buffer: book([{ name: 'Notes', xml: rowsXml([['Note'], ['Nothing here']]) },
      { name: 'Mails', xml: rowsXml([['Mail', 'Topic']].concat(twice)) }]) });
    await waitText('submit-reason', 'This file has only one column.');
    await el('sheet').selectOption({ label: 'Mails' });
    await waitText('plan', 'Learns 3 labels from 120 rows. No label is missing, so nothing is filled.');
    await start();
    assert.match(await shownText('quality-text'), /^Right in \d+% of 18 rows that it was tested on\. Always answering .* \d+ of these rows have a text that it also learned from, so this says less about new texts\.$/);
    assert.strictEqual(await shownText('guess-note'), 'No label was missing, so nothing was filled.');
    assert(await el('kind-yours').isChecked() && await el('kind-unsure').isDisabled() && await el('kind-labelled').isDisabled());

    // Labels without a reason: the rows are hidden at first.
    await choose(csvFile('coins.csv', labelledLines(200, (row) => row % 10 === 5 ? '' : (row * 7919 % 1009) % 2 ? 'heads' : 'tails')
      .concat(Array.from('жщюфбдгл', (letter) => letter + ','))));
    await start();
    assert.match(await shownText('quality-text'), /^This did not work: the predictions are no better than always answering “(heads|tails)”\. The texts may not tell enough, or too few rows have a label\.$/);
    assert.match(await shownText('quality-figures'), /^Right in \d+% of \d+ rows it had not seen\./);
    assert(await el('list').isHidden());
    await el('show').click();
    assert(await el('list').isVisible());
    assert.strictEqual(await shownText('show'), 'Hide the labels');
    // A text of which the examples have nothing.
    assert((await rowTexts()).slice(-8).some((cells) => cells[2] === '0%'));
    assert.strictEqual(await shownText('unsure-hint'), 'Labels with a confidence below 70%. At 0% no part of the text was in your examples.');

    // Results saves and opens the table; a reload shows it again.
    await page.goto(new URL('#results/text_labels', process.argv[2]).href);
    const fromResults = await savedCsv(async () => {
      await page.locator('#results-select').click();
      await page.locator('#results-days input[type="checkbox"]').last().check();
      await page.getByRole('button', { name: 'Save', exact: true }).click();
    });
    assert.deepStrictEqual(fromResults, saved);
    await page.locator('#results-days a[href^="#label-texts/"]').last().click();
    await waitText('result-detail', 'Topic · 48 of 200 rows labelled · mails.csv');
    await page.reload();
    await waitText('result-detail', 'Topic · 48 of 200 rows labelled · mails.csv');

    // Another file: the columns have the names of the table that was learned from, and a row with a label keeps it.
    const detailOfMails = 'Topic · 48 of 200 rows labelled · mails.csv';
    const fillColumns = async () => [await columnOf('fill-column'), await columnOf('fill-label-column')];
    await el('fill-open').click();
    await hasFocus('fill-choose');
    assert.strictEqual(await shownText('fill-reason'), 'Choose a CSV or Excel file.');
    await el('fill-cancel').click();
    await hasFocus('fill-open');
    assert(await el('fill').isHidden());
    await el('fill-open').click();
    const more = Array.from({ length: 30 }, (unused, row) => ['a remark that is longer than every text as long as it can be and then some more ' + row,
      row === 2 ? ' ' : textOf(900 + row), row < 2 ? 'My own' : '']);
    const moreFile = csvFile('more.csv', ['Remark,Mail,Topic'].concat(more.map((row) => row.join(','))));
    // Cells pasted while the panel is open go to it, not to the form.
    await page.evaluate((cells) => {
      const data = new DataTransfer();
      data.setData('text/plain', cells);
      document.body.dispatchEvent(new ClipboardEvent('paste', { clipboardData: data, bubbles: true, cancelable: true }));
    }, 'Mail\tTopic\na parcel\t\n');
    await waitText('fill-file-name', 'Pasted table');
    assert.strictEqual(await shownText('file-name'), '');
    // Dropped on the panel, the file is not taken by the form.
    await el('fill-drop').evaluate((drop, lines) => {
      const data = new DataTransfer();
      data.items.add(new File([lines], 'more.csv', { type: 'text/csv' }));
      drop.dispatchEvent(new DragEvent('dragover', { bubbles: true, cancelable: true, dataTransfer: data }));
      window.isFormLit = document.getElementById('label-texts-drop').hasAttribute('data-drop-over');
      drop.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: data }));
    }, moreFile.buffer.toString());
    await waitText('fill-file-name', 'more.csv');
    assert.strictEqual(await page.evaluate(() => window.isFormLit), false);
    assert.strictEqual(await shownText('file-name'), '');
    assert.deepStrictEqual(await fillColumns(), ['Mail', 'Topic']);
    assert.strictEqual(await shownText('fill-reason'), '');
    assert.strictEqual(await shownText('fill-plan'), 'Labels 27 rows. A row that has a label keeps it.');
    await el('fill-label-column').selectOption({ label: 'Remark' });
    assert.strictEqual(await shownText('fill-reason'), 'Every row with a text has a label in "Remark". Choose another column with the labels, or "Add a column".');
    await el('fill-label-column').selectOption({ label: 'Mail' });
    assert.deepStrictEqual(await fillColumns(), ['Remark', 'Mail']);
    await el('fill-column').selectOption({ label: 'Mail' });
    assert.strictEqual(await shownText('fill-reason'), 'The texts and the labels need two different columns.');
    await el('fill-label-column').selectOption({ label: 'Add a column' });
    assert.strictEqual(await shownText('fill-plan'), 'Labels 29 rows in a new column "Topic (2)".');
    await el('fill-label-column').selectOption({ label: 'Topic' });
    await takePictures('fill', 'fill');
    // A refusal keeps the file and gives the focus back.
    await page.route('**/fill', (route) => route.fulfill({ status: 429, contentType: 'application/json',
      body: JSON.stringify({ error: { code: 'label_jobs_busy', message: 'Texts are being labelled already.' } }) }));
    await el('fill-submit').click();
    await waitText('error-text', 'The texts were not labelled.');
    await hasFocus('fill-submit');
    assert.strictEqual(await shownText('fill-file-name'), 'more.csv');
    await page.unroute('**/fill');
    await fill();
    assert.strictEqual(await shownText('result-detail'), 'Topic · 27 of 30 rows labelled · more.csv');
    assert.match(await shownText('predictor'), /^Labelled with what was learned from .*mails.*\. The figures are from there too\.$/);
    assert(await el('fill').isHidden() && await el('fill-open').isHidden() && await el('try-open').isHidden());
    assert.strictEqual(await shownText('count-yours'), '2');
    const filled = await savedCsv();
    assert.strictEqual(filled.lines[0], '"Remark","Mail","Topic","Labelled by","Confidence (%)","Unsure"');
    assert(filled.lines[1].endsWith(',"My own","You","","No"') && filled.lines[3].endsWith(',"","","","No"'));
    assert(filled.lines.slice(4).filter((line, row) => line.includes('"' + topicOf(903 + row).name + '","Network"')).length >= 24);
    await takePictures('saved-box', 'filled');
    // The link goes back to the table that was learned from; without the names the longest texts and a new column are chosen.
    await el('predictor').locator('a').click();
    await waitText('result-detail', detailOfMails);
    assert(await el('predictor').isHidden());
    await el('fill-open').click();
    await chooseFill(csvFile('plain.csv', ['No,Words'].concat(more.map((row, pos) => pos + ',' + row[1]))));
    assert.deepStrictEqual(await fillColumns(), ['Words', 'Add a column']);
    await waitText('fill-plan', 'Labels 29 rows in a new column "Topic".');
    await fill();
    assert.strictEqual((await savedCsv()).lines[0], '"No","Words","Topic","Labelled by","Confidence (%)","Unsure"');
    assert.strictEqual(await shownText('empty-note'), '1 row has no text, so it got no label.');
    await el('predictor').locator('a').click();
    await waitText('result-detail', detailOfMails);

    // One text.
    const tryText = (text) => el('try-text').fill(text);
    await el('try-open').click();
    await hasFocus('try-text');
    assert.strictEqual(await shownText('try-reason'), 'Type or paste a text.');
    await tryText(' \u200b\n');
    assert(await el('try-submit').isDisabled());
    await tryText('y'.repeat(10001));
    assert.strictEqual(await shownText('try-reason'), 'This text has 10,001 characters; up to 10,000 can be read. Shorten it.');
    await tryText('Where is my parcel? The courier is late, says the tracking.');
    await page.keyboard.press('Control+Enter');
    await waitText('try-value', 'Topic: Delivery');
    assert.match(await shownText('try-detail'), /^Confidence \d+%\. Next: (Payment|Account) \d+%, (Payment|Account) \d+%\.$/);
    assert(await el('try-unsure').isHidden() && await el('try-old').isHidden());
    await page.waitForFunction(() => document.getElementById('job-announcer').textContent.includes('Topic: Delivery. Confidence'));
    await tryText('parcel courier invoice refund password login');
    assert(await el('try-old').isVisible());
    await el('try-submit').click();
    await page.waitForFunction(() => document.getElementById('label-texts-try-old').hidden);
    const isUnsure = Number((await shownText('try-detail')).match(/\d+/)[0]) < 70;
    assert.strictEqual(await el('try-unsure').isVisible(), isUnsure);
    console.log('Three topics in one text: ' + await shownText('try-detail'));
    await takePictures('try', 'try');
    // A single letter has few features, so for some of these no feature was learned.
    const isKnownLetter = async (letter) => {
      await tryText(letter);
      await el('try-submit').click();
      await page.waitForFunction(() => document.getElementById('label-texts-try-old').hidden);
      return (await shownText('try-value')).startsWith('Topic: ');
    };
    let isKnown = true;
    for (const letter of 'жщюфбдгл') {
      isKnown = isKnown && await isKnownLetter(letter);
    }
    assert.strictEqual(await shownText('try-value'), 'No word of this text was in your examples.');
    assert(await el('try-unsure').isHidden());
    assert.strictEqual(await shownText('try-detail'), '');
    // An unsure answer and one of two labels, as the server would send them.
    const answerWith = (prediction) => page.route('**/try', (route) => route.fulfill({ contentType: 'application/json',
      body: JSON.stringify({ now_ms: 1, prediction: prediction }) }), { times: 1 });
    await answerWith({ answer: 'Payment', confidence: 0.6999, scores: [{ label: 'Payment', confidence: 0.6999 }, { label: 'Account', confidence: 0.3001 }] });
    await tryText('unsure');
    await el('try-submit').click();
    await waitText('try-detail', 'Confidence 69%. Next: Account 30%.');
    assert(await el('try-unsure').isVisible());
    // An answer for a text that was changed meanwhile is dropped, and so is one for an earlier table.
    let release;
    const holdAnswer = () => page.route('**/try', async (route) => {
      const reply = await route.fetch();
      await new Promise((resolve) => { release = resolve; });
      await route.fulfill({ response: reply });
    }, { times: 1 });
    const answerHeld = async () => { while (!release) { await page.waitForTimeout(20); } };
    const letThrough = async () => {
      const arrived = page.waitForResponse('**/try');
      release();
      release = null;
      await (await arrived).finished();
      await page.waitForTimeout(100);
    };
    await holdAnswer();
    await tryText('invoice refund');
    await el('try-submit').click();
    await answerHeld();
    await tryText('password login');
    await letThrough();
    assert.strictEqual(await shownText('try-value'), 'Topic: Payment');
    assert(await el('try-old').isVisible());
    await holdAnswer();
    await el('try-submit').click();
    await answerHeld();
    await el('fill-open').click();
    await el('saved').selectOption({ index: 0 });
    await waitText('result-detail', 'plain.csv');
    await letThrough();
    await el('predictor').locator('a').click();
    await waitText('result-detail', detailOfMails);
    assert(await el('fill').isHidden() && await el('try').isHidden());
    await el('try-open').click();
    assert(await el('try-answer').isHidden());
    await page.route('**/try', (route) => route.fulfill({ status: 409, contentType: 'application/json',
      body: JSON.stringify({ error: { code: 'predictor_missing', message: 'What was learned is damaged.' } }) }), { times: 1 });
    await el('try-submit').click();
    await waitText('try-error', 'What was learned is damaged.');
    await el('try-submit').click();
    await waitText('try-value', 'Topic: Account');
    assert.strictEqual(await shownText('try-error'), '');
    await el('try-open').click();
    await hasFocus('try-open');
    // Delete says what else goes.
    await el('delete').click();
    await page.getByText('What was learned from them is deleted too.').waitFor();
    await page.locator('#confirm-dialog').getByRole('button', { name: 'Cancel' }).click();
    await page.locator('#confirm-dialog').waitFor({ state: 'hidden' });

    // Many rows; the longest block of the page counts. Stop keeps nothing.
    await page.evaluate(() => {
      let last = performance.now();
      window.longestMs = 0;
      setInterval(() => {
        window.longestMs = Math.max(window.longestMs, performance.now() - last);
        last = performance.now();
      }, 5);
    });
    const many = csvFile('many.csv', ['Id,Mail,Topic'].concat(Array.from({ length: MANY_ROWS }, (unused, row) =>
      row + ',' + (textOf(row) + ' ').repeat(5) + ',' + (row % 5 ? '' : topicOf(row).name))));
    await choose(many);
    await waitText('plan', 'Learns 3 labels from 1,000 rows, then labels 4,000 rows.');
    await el('submit').click();
    await waitText('progress-text', 'Training round ');
    await el('stop').click();
    await waitText('stopped', 'Stopped. Nothing was kept.');
    assert.strictEqual(await shownText('result-detail'), 'Topic · 48 of 200 rows labelled · mails.csv');
    const startedMs = Date.now();
    await start();
    const runMs = Date.now() - startedMs;
    assert.strictEqual(await shownText('count-labelled'), '4,000');
    await press('labelled');
    await el('more').click();
    assert.strictEqual((await savedCsv()).lines.length, MANY_ROWS + 1);
    const longestMs = await page.evaluate(() => window.longestMs);
    console.log('5,000 rows: ' + await shownText('quality-text') + ' ' + Math.round(runMs / 1000) + ' s, longest block ' + Math.round(longestMs) + ' ms');
    assert(longestMs < MAX_BLOCK_MS);

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
