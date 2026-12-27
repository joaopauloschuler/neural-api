/*
 * docx-file.js -- checks in a browser how webui.textList.readDocument reads Word files: text, tables, tracked changes, limits
 * and refusals; then Chat and Translate, which take one. The files are made here. No model is needed. Run:
 * node webui/tests/docx-file.js http://127.0.0.1:PORT/ [FILE.docx] [SCREENSHOT_FOLDER]
 * (a server of its own with a throwaway --data-dir; the text of FILE is printed)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { zip, relations, HEAD, oneSheet, rowsXml } = require('./xlsx-maker.js');

const MAX_BLOCK_MS = 400;
const DAMAGED = 'This Word file could not be read. It may be damaged. Save it again in your word processor.';
const PASSWORD = 'This Word file is protected with a password. Remove the password in your word processor, then choose it again.';
const OLD = 'This is an old Word file (.doc). In your word processor, save it as .docx or plain text (UTF-8), then choose that file.';
const TOO_LARGE = 'This Word file has too much text. Copy the part you need instead.';
const NO_TEXT = 'This Word file has no text.';
const NO_UNPACK = 'This browser cannot open Word files. Update it, or save the document as plain text (UTF-8).';
const PDF = 'PDF files cannot be read here. Copy the text from the PDF and paste it, or save it as a Word (.docx) or text file.';
const OTHER_KIND = 'This kind of document cannot be read here. In your word processor, save it as .docx or plain text (UTF-8), then choose that file.';
const WORD_TYPE = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';

const run = (text) => `<w:r><w:t xml:space="preserve">${text}</w:t></w:r>`;
const paragraph = (...inner) => `<w:p>${inner.join('')}</w:p>`;
const lines = (...texts) => texts.map((text) => paragraph(run(text))).join('');
const table = (...rows) => '<w:tbl><w:tblPr/>' + rows.map((cells) => '<w:tr>' + cells.map((cell) => `<w:tc>${cell}</w:tc>`).join('') + '</w:tr>').join('') + '</w:tbl>';
const documentXml = (body) => HEAD + '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">' +
  `<w:body>${body}<w:sectPr/></w:body></w:document>`;
const wordParts = (body) => ({ '_rels/.rels': relations([['officeDocument', 'word/document.xml']]), 'word/document.xml': documentXml(body) });
const word = (body, options) => zip(wordParts(body), options);
const oleFile = (text) => Buffer.concat([Buffer.from('d0cf11e0a1b11ae1', 'hex'), Buffer.alloc(504), Buffer.from(text, 'utf16le'), Buffer.alloc(100)]);

// The text that readDocument gives in the page, or its error.
function readIn(page, buffer, name = 'letter.docx') {
  return page.evaluate(async ([base64, fileName]) => {
    const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
    try {
      return await window.webui.textList.readDocument(new File([bytes], fileName), 2);
    } catch (error) {
      return { error: error.message };
    }
  }, [buffer.toString('base64'), name]);
}

async function checkText(page) {
  const textBox = '<w:r><mc:AlternateContent><mc:Choice><w:drawing><wps:txbx><w:txbxContent>' + lines('In a box') +
    '</w:txbxContent></wps:txbx></w:drawing></mc:Choice><mc:Fallback><w:pict><w:txbxContent>' + lines('In a box') + '</w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r>';
  // [label, body, text]
  const cases = [
    ['runs', paragraph(run('Hel'), '<w:hyperlink>' + run('lo ') + '</w:hyperlink>', run('world')) + lines('Second'), 'Hello world\nSecond'],
    ['tabs', paragraph('<w:pPr><w:tabs><w:tab w:val="left" w:pos="500"/></w:tabs></w:pPr>', run('a'), '<w:r><w:tab/><w:t>b</w:t></w:r>'), 'a\tb'],
    ['breaks', paragraph('<w:r><w:t>a</w:t><w:br/><w:t>b</w:t><w:cr/><w:t>c</w:t><w:noBreakHyphen/><w:t>d</w:t><w:br w:type="page"/><w:t>e</w:t></w:r>'), 'a\nb\nc\u2011d\ne'],
    ['empty paragraphs', '<w:p/>' + lines(' One') + '<w:p/>' + lines('Two') + '<w:p/><w:p/><w:p/>' + lines('Three') + '<w:p/>', 'One\n\nTwo\n\nThree'],
    ['entities', paragraph(run('a &amp; b &lt;i&gt; &#x20AC; &#233;'), '<w:r><w:t><![CDATA[<x>]]></w:t></w:r><!-- no -->'), 'a & b <i> € é<x>'],
    ['a line break in the XML', paragraph(run('a\r\nb&#0;')), 'a b'],
    ['table', lines('Before') + table([lines('Name'), lines('Two', 'parts')], [lines(''), lines('x')], [lines(''), lines('')],
      [paragraph('<w:r><w:t>a</w:t><w:tab/><w:t>b</w:t><w:br/><w:t>c</w:t></w:r>'), table([lines('n1'), lines('n2')], [lines('n3'), lines('n4')]) + '<w:p/>']) + lines('After'),
    'Before\nName\tTwo parts\n\tx\na b c\tn1 n2 n3 n4\nAfter'],
    ['empty first cell', '<w:p/>' + table([lines(''), lines('Q1')], [lines('Oslo'), lines('5')]), '\tQ1\nOslo\t5'],
    ['tracked changes', paragraph('<w:pPr><w:rPr><w:del w:id="1"/></w:rPr></w:pPr>', '<w:ins>' + run('new ') + '</w:ins>', '<w:del>' + run('SKIP') +
      '<w:r><w:rPr><w:del/></w:rPr><w:delText>SKIP</w:delText></w:r></w:del>', '<w:moveFromRangeStart/><w:moveFrom>' + run('SKIP') + '</w:moveFrom><w:moveFromRangeEnd/>',
    '<w:moveTo>' + run('moved') + '</w:moveTo>', '<w:r><w:instrText>SKIP</w:instrText></w:r>'), 'new moved'],
    ['deleted row', table([lines('a')]) + '<w:tbl><w:tr><w:trPr><w:del/></w:trPr><w:tc>' + paragraph('<w:del>' + run('SKIP') + '</w:del>') + '</w:tc></w:tr></w:tbl>' + lines('b'), 'a\nb'],
    ['text box', paragraph(run('Title'), textBox, run('goes on')), 'Title\nIn a box\ngoes on'],
    ['text box in a cell', table([paragraph(run('Cell'), textBox), lines('x')]), 'Cell In a box\tx'],
    ['emoji', paragraph(run('Hi '), '<w:r><mc:AlternateContent><mc:Choice Requires="w16se"><w16se:symEx w16se:font="Segoe UI Emoji" w16se:char="1F60A"/></mc:Choice>' +
      '<mc:Fallback><w:t>\u{1F60A}</w:t></mc:Fallback></mc:AlternateContent></w:r>', run('!')), 'Hi \u{1F60A}!'],
    ['aligned tab', paragraph(run('a'), '<w:r><w:ptab w:alignment="right"/><w:t>b</w:t></w:r>'), 'a\tb'],
    ['pronunciation', paragraph('<w:r><w:ruby><w:rt>' + run('SKIP') + '</w:rt><w:rubyBase>' + run('漢字') + '</w:rubyBase></w:ruby></w:r>'), '漢字']
  ];
  for (const [label, body, text] of cases) {
    assert.deepStrictEqual(await readIn(page, word(body)), text, label);
  }
  assert.strictEqual(await readIn(page, word(lines('stored'), { isStored: true }), 'LETTER.DOCM'), 'stored');
  assert.strictEqual(await readIn(page, zip({ '_rels/.rels': relations([['officeDocument', '/Other/main.xml']], 'http://purl.oclc.org/ooxml/officeDocument/relationships'),
    'other/main.xml': '<document><body><p><r><t>elsewhere</t></r></p></body></document>' })), 'elsewhere');
  assert.strictEqual(await readIn(page, Buffer.from('plain\ntext'), 'notes.md'), 'plain\ntext');
}

async function checkRefusals(page) {
  const good = wordParts(lines('text'));
  const goodFile = zip(good);
  const cases = [
    ['no zip', Buffer.from('Hello'), DAMAGED], ['empty', Buffer.alloc(0), DAMAGED], ['cut', goodFile.subarray(0, goodFile.length - 30), DAMAGED],
    ['open tag', word('<w:p>'), DAMAGED], ['no main part', zip({ '_rels/.rels': relations([]) }), DAMAGED], ['a workbook', oneSheet(rowsXml([['a']])), DAMAGED],
    ['doctype', zip(Object.assign({}, good, { 'word/document.xml': '<!DOCTYPE a [<!ENTITY b "c">]>' + good['word/document.xml'].slice(HEAD.length) })), DAMAGED],
    ['password', oleFile('EncryptedPackage'), PASSWORD], ['old content', oleFile('WordDocument'), OLD],
    ['large part', zip(Object.assign({}, good, { 'word/document.xml': Buffer.concat([Buffer.from(good['word/document.xml']), Buffer.alloc(70 * 1024 * 1024, 0x20)]) }),
      { statedSize: 1000 }), TOO_LARGE],
    ['long text', word(lines('x'.repeat(2000001))), TOO_LARGE], ['long text in a table', word(table([lines('x'.repeat(1000001), 'x'.repeat(1000001))])), TOO_LARGE],
    ['no text', word('<w:p/>' + table([lines(' '), '<w:p/>'])), NO_TEXT],
    ['large file', Buffer.alloc(20 * 1024 * 1024 + 1), 'This file is larger than 20 MB. Split it into smaller files.'],
    ['doc', goodFile, OLD, 'a.DOC'], ['pdf', goodFile, PDF, 'a.pdf'], ['odt', goodFile, OTHER_KIND, 'a.odt'], ['rtf', Buffer.from('{\\rtf1}'), OTHER_KIND, 'a.rtf'],
    ['large text file', Buffer.alloc(2 * 1024 * 1024 + 1, 0x20), 'This file is larger than 2 MB. Split it into smaller files.', 'a.txt']
  ];
  for (const [label, buffer, sentence, name] of cases) {
    assert.deepStrictEqual(await readIn(page, buffer, name), { error: sentence }, label);
  }
  // The characters of a table count once.
  assert.strictEqual((await readIn(page, word(table([lines('x'.repeat(1500000))])))).length, 1500000);
  await page.evaluate(() => {
    window.keptStream = window.DecompressionStream;
    window.DecompressionStream = undefined;
  });
  assert.deepStrictEqual(await readIn(page, goodFile), { error: NO_UNPACK });
  await page.evaluate(() => { window.DecompressionStream = window.keptStream; });
}

async function checkBlocks(page) {
  const sentence = 'The quick brown fox jumps over the lazy dog, twice. ';
  const large = word(paragraph(sentence.split(' ').map((part) => run(part + ' ')).join('')).repeat(20000));
  const timed = await page.evaluate(async (base64) => {
    const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
    let longestMs = 0;
    let last = performance.now();
    const timer = setInterval(() => {
      longestMs = Math.max(longestMs, performance.now() - last);
      last = performance.now();
    }, 5);
    const start = performance.now();
    const text = await window.webui.textList.readDocument(new File([bytes], 'large.docx'), 2);
    await new Promise((resolve) => setTimeout(resolve, 20));
    clearInterval(timer);
    return { chars: text.length, readMs: Math.round(performance.now() - start), longestMs: Math.round(longestMs) };
  }, large.toString('base64'));
  console.log('A document of 1 MB of text: ' + JSON.stringify(timed));
  assert(timed.chars > 1000000 && timed.longestMs < MAX_BLOCK_MS);
}

(async () => {
  const [, , address, wordFile, shotFolder] = process.argv;
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.setDefaultTimeout(10000);
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    page.on('console', (message) => message.text().includes('could not be added') && pageErrors.push(message.text()));
    const fileOf = (name, content) => ({ name: name, mimeType: /\.docx$/.test(name) ? WORD_TYPE : '', buffer: Buffer.from(content) });
    const waitText = (id, text) => page.waitForFunction(([wantedId, wanted]) => document.getElementById(wantedId).textContent === wanted, [id, text]);
    const waitValue = (id, text) => page.waitForFunction(([wantedId, wanted]) => document.getElementById(wantedId).value === wanted, [id, text]);
    const open = async (screen) => {
      await page.goto(new URL('#' + screen, address).href);
      await page.locator('#screen-' + screen).waitFor();
    };
    const answer = async (button) => {
      await page.locator('#confirm-dialog-' + button).click();
      // The next question can be asked once the shade of this one has faded out.
      await page.locator('.modal-backdrop').waitFor({ state: 'detached' });
    };
    const drop = (selector, name, content) => page.evaluate(([wanted, fileName, base64]) => {
      const transfer = new DataTransfer();
      transfer.items.add(new File([Uint8Array.from(atob(base64), (char) => char.charCodeAt(0))], fileName));
      ['dragenter', 'dragover', 'drop'].forEach((type) => document.querySelector(wanted).dispatchEvent(
        new DragEvent(type, { dataTransfer: transfer, bubbles: true, cancelable: true })));
    }, [selector, name, Buffer.from(content).toString('base64')]);
    const shoot = async (name) => {
      for (const width of [1280, 390]) {
        await page.setViewportSize({ width: width, height: 900 });
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), name + ' scrolls sideways');
        if (shotFolder) {
          await page.screenshot({ path: path.join(shotFolder, `docx-${name}-${width}.png`) });
        }
      }
      await page.setViewportSize({ width: 1280, height: 900 });
    };

    await open('chat');
    if (wordFile) {
      console.log(JSON.stringify(await readIn(page, fs.readFileSync(wordFile)), null, 1));
    }
    await checkText(page);
    await checkRefusals(page);
    await checkBlocks(page);

    // Chat.
    const hostile = '<img src=x onerror=alert(1)>';
    const letter = word(lines(hostile.replace(/</g, '&lt;'), '```'));
    const inserted = (name, text) => name + ':\n````\n' + text + '\n````\n';
    assert.strictEqual(await page.locator('#chat-attach').getAttribute('title'), 'Add a text or Word file');
    assert.strictEqual(await page.locator('#chat-attach').textContent().then((text) => text.trim()), 'Add a text or Word file');
    await page.setInputFiles('#chat-attach-file', fileOf('letter.docx', letter));
    await waitValue('chat-input', inserted('letter.docx', hostile + '\n```'));
    await drop('.chat-main', 'Second.DOCX', letter);
    await waitValue('chat-input', inserted('letter.docx', hostile + '\n```') + inserted('Second.DOCX', hostile + '\n```'));
    await page.locator('#chat-input').fill('');
    // 100 KB of UTF-8 bytes, not of characters: "é" has two.
    await page.setInputFiles('#chat-attach-file', fileOf('most.docx', word(lines('é'.repeat(51200)))));
    await page.waitForFunction(() => document.getElementById('chat-input').value.length > 51200);
    await page.locator('#chat-input').fill('kept');
    await page.setInputFiles('#chat-attach-file', fileOf('long.docx', word(lines('é'.repeat(51200) + 'x'))));
    await waitText('chat-attach-error', 'long.docx: The text of this file is larger than 100 KB, the most Chat adds to a message. Copy the part you need into the message instead.');
    await page.setInputFiles('#chat-attach-file', fileOf('a.pdf', '%PDF-1.7'));
    await waitText('chat-attach-error', 'a.pdf: ' + PDF);
    await shoot('chat');
    await page.setInputFiles('#chat-attach-file', fileOf('bad.docx', 'x'));
    await waitText('chat-attach-error', 'bad.docx: ' + DAMAGED);
    await page.setInputFiles('#chat-attach-file', fileOf('a.bin', Buffer.from([0, 1])));
    await waitText('chat-attach-error', 'a.bin: This file is not plain text in UTF-8. Choose a text or Word file, or save this one as UTF-8 text.');
    assert.strictEqual(await page.locator('#chat-input').inputValue(), 'kept');
    // Another conversation is opened while the file is read.
    await page.evaluate(() => {
      const readBefore = window.webui.docxFile.read;
      window.webui.docxFile.read = (bytes) => new Promise((resolve) => { window.goOn = resolve; }).then(() => {
        window.webui.docxFile.read = readBefore;
        return readBefore(bytes);
      });
    });
    await page.setInputFiles('#chat-attach-file', fileOf('late.docx', letter));
    await page.waitForFunction(() => window.goOn);
    await page.evaluate(() => window.webui.chatScreen.startWithText('other'));
    await answer('accept');
    await page.waitForFunction(() => document.getElementById('chat-input').value.startsWith('other'));
    await page.evaluate(() => window.goOn());
    await waitText('chat-attach-error', 'late.docx: This file was not added because another conversation was opened.');
    assert.strictEqual(await page.locator('#chat-input').inputValue(), 'other\n\n');

    // Translate.
    await open('translate');
    await waitText('translate-file-hint', 'Word, text or subtitle file. SRT and VTT keep their times.');
    await page.setInputFiles('#translate-file', fileOf('letter.docx', word(lines('Good morning.', 'It rains.'))));
    await waitValue('translate-text', 'Good morning.\nIt rains.');
    await drop('#translate-input', 'other.docm', word(lines('Other text')));
    await waitText('confirm-dialog-title', 'Replace the text you typed?');
    await answer('cancel');
    assert.strictEqual(await page.locator('#translate-text').inputValue(), 'Good morning.\nIt rains.');
    await drop('#translate-input', 'other.docm', word(lines('Other text')));
    await answer('accept');
    await waitValue('translate-text', 'Other text');
    for (const [name, sentence] of [['a.pdf', PDF], ['a.doc', OLD], ['a.odt', OTHER_KIND], ['a.rtf', OTHER_KIND], ['a.docx', DAMAGED],
      ['a.csv', 'This file cannot be used here. Choose a Word, TXT, SRT or VTT file.']]) {
      await page.setInputFiles('#translate-file', fileOf(name, 'x'));
      await waitText('translate-file-error', sentence);
    }
    await shoot('translate');
    await page.locator('#translate-text').fill('');
    await page.setInputFiles('#translate-file', fileOf('notes.md', '# Notes\r\ntext'));
    await waitValue('translate-text', '# Notes\ntext');
    await waitText('translate-file-error', '');
    await page.setInputFiles('#translate-file', fileOf('film.srt', '1\n00:00:01,000 --> 00:00:02,000\nHello\n'));
    await waitText('translate-source-lines', '1 line of subtitles');

    assert.deepStrictEqual(pageErrors, []);
    console.log('OK');
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
