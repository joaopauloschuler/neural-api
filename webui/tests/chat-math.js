/*
 * chat-math.js -- checks in a browser the formulas in the answers of Chat: the delimiters, what stays text, the fallback to
 * the source, wide formulas, and Copy, Save and Speak. Run: node webui/tests/chat-math.js http://127.0.0.1:PORT/
 * [SCREENSHOT_FOLDER] (a server of its own with a throwaway --data-dir; no model is needed)
 */
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

// Name, Markdown, the mode of each formula it gives.
const FORMULAS = [
  ['round', 'so \\(x^2\\), then', ['inline']],
  ['round over two lines', 'so \\(x +\ny\\) then', ['inline']],
  ['square', '\\[\nx^2\n\\]', ['block']],
  ['square after a line of text', 'We get\n\\[x^2\\]\nand more', ['block']],
  ['square inside a line', 'We get \\[x^2\\] here', ['block']],
  ['matrix with a row that ends before "]"', '\\[\\begin{matrix}a\\\\[1em] b\\end{matrix}\\]', ['block']],
  ['double dollar', '$$\nx = 1\n- y\n+ z\n$$', ['block']],
  ['double dollar inside a line', 'so $$x$$ then', ['block']],
  ['text with dollars in double dollar', '$$x \\text{ if $n$ is even}$$', ['block']],
  ['single dollar', 'so $a_1 + b$, or $x$ and $5$.', ['inline', 'inline', 'inline']],
  ['list', '1. first\n   \\[x^2\\]\n   more\n2. $x^2$ and\n   $$\n   a\n   + b\n   $$', ['block', 'inline', 'block']],
  ['table', '| a | b |\n| --- | --- |\n| $x^2$ | \\(y\\) |', ['inline', 'inline']],
  ['quote', '> $$\n> x\n> $$', ['block']],
  ['heading and link', '# The \\(x\\)\n\n[see \\(y\\)](http://127.0.0.1/)', ['inline', 'inline']],
  ['two with marks inside', '\\(a*b_1\\) and \\(c*d_1\\)', ['inline', 'inline']],
  ['after a code span', '`$a` and $b_1$', ['inline']],
  ['round after an open round', 'an open \\( and \\(x\\)', ['inline']]
];

// Plain formulas between single dollars, without a sign that only mathematics has.
const PLAIN_FORMULAS = ['f(x)', 'n-1', 'n - 1', 'a/b', 'P(A|B)', 'P(A | B)', '2n', 'xy', '-1', '1/2', '3.5', '1,000', '|x|', 'n!', "f'(x)", 'a*b',
  '(0, 1)', '[0, 1)', 'f(g(x), y)', 'f: A', 'β', '1, 2, ..., n'];

const EMPHASIS = [
  ['strong', '**so \\(a**b\\) holds**'],
  ['em', '*a \\(x*y\\) b*'],
  ['em', '_a $x_1 + y_ z$ b_'],
  ['strong', '**\\(x\\)**']
];

const TEXTS = [
  '$5 and $10', '5$ or 10$', '$5-$10', '$PATH:$HOME', 'US$5 = 4€, US$6 = 5€', '$$ - $$$', '$$$ and $$', 'echo $$ $$', 'a_b costs $5', '`$x^2$`',
  '$HOME/bin', 'US$ 5 or A$ 6', '$HOME/bin and $PATH/', '$5/$10', '$5 or 5$', '$5 (or 5$)', '($5)/(6$)', '$5/kg, or 6$/kg', '$5, $6, $7.',
  '$/kg or $/lb', '$1/$2, $a/$_', '${HOME}/${USER}', '$HOME$', '**$5**/**6$**', '从$5元或5$', '$.$ and $,$', '$-$',
  '`\\(x\\)`', '```\n$$\nx\n$$\n\\(y\\)\n```', '\\\\(x\\\\)', '\\$x^2\\$', '$ x^2 $', '\\[x\n\ny\\]',
  '<span class="chat-math">$</span>', '<math><mi>x</mi></math>', '![\\(x\\)](http://example.org/a.png)'
];

// Long paragraphs of open formulas, code marks, or formulas with emphasis: each must be drawn at once.
const LONG_TEXTS = ['\\( a *b* '.repeat(500), '\\[ a\n'.repeat(1500), '$$ a\n$ b\n'.repeat(800), '$a_ *b* '.repeat(1000),
  Array.from({ length: 80 }, (unused, pos) => '`'.repeat(pos + 1) + 'a *b*').join(' '), '$' + 'a-'.repeat(20000)];

const OPEN_BLOCK = 'Text\n\\[\n\\frac{a}{b} * c * d\n= \\sqrt{x_1}\n\\]\nmore $$x_1$$ and $y_1$ end';
const WIDE = Array.from({ length: 60 }, (unused, pos) => `x_{${pos}}`).join(' + ');
const SAVED = 'With \\(x^2\\) and\n\\[\n\\frac{a}{b}\n\\]\ncosts $5.';

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, acceptDownloads: true });
    const problems = [];
    page.on('pageerror', (error) => problems.push(error.message));
    page.on('console', (message) => { if (/error|warning/.test(message.type())) { problems.push(message.text()); } });
    page.on('request', (request) => {
      if (/^http/.test(request.url()) && new URL(request.url()).origin !== new URL(process.argv[2]).origin) {
        problems.push('request to ' + request.url());
      }
    });
    await page.goto(new URL('#chat', process.argv[2]).href);
    await page.locator('#screen-chat').waitFor();
    await page.evaluate(() => {
      window.box = document.createElement('div');
      window.box.className = 'markdown-body';
      document.querySelector('.chat-main').prepend(window.box);
      window.draw = (text) => {
        window.webui.renderMarkdown(window.box, text);
        return {
          modes: Array.from(window.box.querySelectorAll('math'), (math) => (math.getAttribute('display') === 'block' ? 'block' : 'inline')),
          text: window.box.textContent,
          tags: Array.from(window.box.querySelectorAll('*'), (element) => element.localName)
        };
      };
    });
    const draw = (text) => page.evaluate((markdown) => window.draw(markdown), text);

    for (const [name, text, modes] of FORMULAS) {
      assert.deepStrictEqual((await draw(text)).modes, modes, name);
    }
    for (const formula of PLAIN_FORMULAS) {
      assert.deepStrictEqual((await draw(`so $${formula}$, and $5.`)).modes, ['inline'], formula);
    }
    for (const [tag, text] of EMPHASIS) {
      await draw(text);
      assert.strictEqual(await page.evaluate((name) => window.box.querySelectorAll(`p > ${name}:only-child math`).length, tag), 1, text);
    }
    for (const text of TEXTS) {
      assert.deepStrictEqual((await draw(text)).modes, [], text);
    }
    for (const text of LONG_TEXTS) {
      const startMs = Date.now();
      await draw(text);
      assert(Date.now() - startMs < 2000, `${Date.now() - startMs} ms: ${text.slice(0, 20)}`);
    }
    assert.strictEqual((await draw('![a **b** $5](http://example.org/a.png)')).text.trim(), 'a b $5');
    assert.strictEqual((await draw('![\\(x\\)](http://example.org/a.png)')).text.trim(), '\\(x\\)');
    console.log('formulas and texts: OK');

    // As an answer is written: an open formula is text and takes in nothing.
    for (let length = 1; length <= OPEN_BLOCK.length; length += 1) {
      const { modes, text } = await draw(OPEN_BLOCK.slice(0, length));
      const closed = ['\\]', 'x_1$$', 'y_1$'].filter((end) => OPEN_BLOCK.indexOf(end) + end.length <= length).length;
      assert.strictEqual(modes.length, closed, OPEN_BLOCK.slice(0, length));
      assert(text.startsWith('T'));
    }
    console.log('every prefix: OK');

    for (const text of ['\\(\\frac{a\\)', '\\(\\def\\x{\\x}\\x\\)', `\\(${'{'.repeat(2400)}x${'}'.repeat(2400)}\\)`,
      `$$${'{'.repeat(20000)}x${'}'.repeat(20000)}$$`]) {
      const drawn = await draw(text);
      assert(drawn.text.includes(text) || drawn.modes.length === 1, text.slice(0, 40));
    }
    assert.strictEqual((await draw('\\(\\frac{a\\)')).text.trim(), '\\(\\frac{a\\)');
    assert.strictEqual((await draw('\\(\\gdef\\y{1}\\y\\) \\(\\y\\)')).modes.length, 1);
    for (const formula of ['\\href{javascript:alert(1)}{x}', '\\url{http://example.org}', '\\htmlStyle{color:red}{x}',
      '\\includegraphics{http://example.org/a.png}', '\\text{<script>alert(1)</script><style>*{}</style>}']) {
      const { tags } = await draw(`\\(${formula}\\)`);
      assert(!tags.some((tag) => /^(a|script|style|img|mglyph)$/.test(tag)), formula);
      assert.strictEqual(await page.evaluate(() => window.box.querySelectorAll('[href], [src], [onclick]').length), 0, formula);
    }
    console.log('fallback and unsafe formulas: OK');

    await page.setViewportSize({ width: 400, height: 800 });
    for (const text of [`\\[${WIDE}\\]`, `so \\(${WIDE}\\) then`, `- so\n  $$${WIDE}$$`]) {
      await draw(text);
      const sizes = await page.evaluate(() => {
        const formula = window.box.querySelector('.chat-math');
        formula.scrollLeft = 1e6;
        return { page: document.documentElement.scrollWidth, box: window.box.scrollWidth - window.box.clientWidth,
          scrolled: formula.scrollLeft, left: formula.scrollWidth - formula.clientWidth, up: formula.scrollHeight - formula.clientHeight };
      });
      assert(sizes.page <= 400 && sizes.box <= 0 && sizes.scrolled > 100 && sizes.up <= 1, text.slice(0, 20) + JSON.stringify(sizes));
    }
    // A formula in a line stands on its baseline and adds no line height of note.
    await draw('word');
    const lineHeight = await page.evaluate(() => window.box.firstElementChild.clientHeight);
    await draw('word $x$');
    assert(await page.evaluate(() => window.box.firstElementChild.clientHeight) <= lineHeight + 4);
    await page.evaluate(() => window.box.remove());
    await page.setViewportSize({ width: 1280, height: 900 });
    console.log('wide formulas: OK');

    // Copy, Save and Speak of a stored conversation; the second answer is one of the user's choices.
    await page.addInitScript(([saved]) => {
      const answer = (id, text, more) => Object.assign({ id, role: 'assistant', state: 'done', text }, more);
      window.localStorage.setItem('webui.chat.conversation.v1.math', JSON.stringify({ id: 'math', title: 'Formulas', createdMs: 1e12,
        updatedMs: 1e12, messages: [{ id: 'q1', role: 'user', text: 'Show $x^2$' }, answer('a1', saved),
          { id: 'q2', role: 'user', text: 'Which?' }, answer('a2', '(a)', { answerFormat: 'choices' }),
          { id: 'q3', role: 'user', text: 'More' },
          answer('a3', 'The roots of \\(a x^2 + b x + c = 0\\) with $a \\ne 0$ are\n\\[\nx_{1,2} = \\frac{-b \\pm \\sqrt{b^2 - 4 a c}}{2 a}\n\\]\n' +
            '- the sum $$\\sum_{k=1}^{n} k = \\frac{n (n + 1)}{2}$$\n- the matrix \\(\\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix}\\) in a line\n' +
            '- a price of $5 and $10\n\n| Name | Formula |\n| --- | --- |\n| Euler | $e^{i \\pi} + 1 = 0$ |\n\n$$\\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}$$')] }));
      window.localStorage.setItem('webui.chat.open.v1', 'math');
      window.copied = [];
      Object.defineProperty(navigator, 'clipboard', { value: { writeText: (text) => { window.copied.push(text); return Promise.resolve(); } } });
    }, [SAVED]);
    await page.reload();
    const message = (id) => page.locator(`[data-message-id="${id}"]`);
    await message('a3').waitFor();
    assert.strictEqual(await message('q1').locator('math').count(), 0);
    assert.strictEqual(await message('a1').locator('math').count(), 2);
    assert.strictEqual(await message('a2').locator('math').count(), 0);
    assert.strictEqual((await message('a2').locator('[data-field="text"]').textContent()).trim(), '(a)');
    await message('a1').locator('[data-action="copy"]').click();
    assert.deepStrictEqual(await page.evaluate(() => window.copied), [SAVED]);
    const downloading = page.waitForEvent('download');
    await page.locator('#chat-save').click();
    assert(fs.readFileSync(await (await downloading).path(), 'utf8').includes(SAVED));

    // The cursor of an answer being written shows after a formula at its end.
    assert(await message('a3').evaluate((element) => {
      element.setAttribute('data-state', 'streaming');
      const cursor = window.getComputedStyle(element.querySelector('.markdown-body > :last-child'), '::after').content;
      element.setAttribute('data-state', 'done');
      return cursor.includes('\u258d') && !element.querySelector('.markdown-body > :last-child').matches('.chat-math');
    }));
    assert(await message('a3').evaluate((element) => Array.from(element.querySelectorAll('.chat-math'))
      .every((formula) => formula.scrollHeight <= formula.clientHeight + 1)), 'a formula is cut off below');
    if (process.argv[3]) {
      await page.setViewportSize({ width: 1280, height: 1400 });
      await message('a3').screenshot({ path: path.join(process.argv[3], 'chat-math.png') });
    }
    for (const [id, spoken] of [['a1', 'With \\(x^2\\) and\n\\[ \\frac{a}{b} \\]\ncosts $5.'], ['a2', '(a)']]) {
      await page.evaluate(() => { window.location.hash = '#chat'; window.webui.speakScreen.takeText = (text) => { window.spoken = text; }; });
      await message(id).locator('[data-action="speak"]').click();
      assert.strictEqual(await page.evaluate(() => window.spoken), spoken);
    }
    console.log('Copy, Save and Speak: OK');
    assert.deepStrictEqual(problems, []);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
