/*
 * math-text.js -- the LaTeX formulas in Markdown as mathematics (webui.mathText): the marked extension that puts each
 * formula into a placeholder with its source, and fill, which draws the placeholders with KaTeX as MathML. Used by
 * chat.js. See docs/CLIENT.md "Chat".
 */
(function () {
  'use strict';

  var webui = window.webui;

  // A longer formula shows its source.
  var SOURCE_MAX_CHARS = 5000;
  var CACHE_MAX_ENTRIES = 200;

  // The four forms of a formula. None holds a blank line, so an open one cannot take in later paragraphs. "\(" and "\["
  // hold no second one of their kind: many open ones would each be searched to the end of the paragraph.
  var BLANK_LINE = '\\n[ \\t]*\\n';
  var CHARACTER = '(?:[^\\\\]|\\\\[^\\n]|\\\\(?=\\n))';
  var ROUND = '\\\\\\((?!\\s*\\\\\\))(?:(?!\\\\[()]|' + BLANK_LINE + ')' + CHARACTER + ')+\\\\\\)';
  var SQUARE = '\\\\\\[(?!\\s*\\\\\\])(?:(?!\\\\[\\[\\]]|' + BLANK_LINE + ')' + CHARACTER + ')+\\\\\\]';
  var DOUBLE_DOLLAR = '\\$\\$(?!\\$|\\s*\\$\\$)(?:(?!\\$\\$|' + BLANK_LINE + ')' + CHARACTER + ')+\\$\\$(?!\\$)';
  // Told from prices and shell variables by a sign of mathematics, or as a plain formula such as "f(x)" or "n-1": terms
  // and operators, spaces only next to an operator, no word of three letters, no "**", brackets that open before they close.
  var MATH_SIGN = '(?=[^$\\n]*[\\\\^_=+{}<>])';
  var LETTER = '[\\p{Script=Latin}\\p{Script=Greek}]';
  var OPERATOR = '[-/*,:|]';
  var PLAIN_FORMULA = '(?![^$\\n]*(?:' + LETTER + '{3}|\\*\\*))(?![^()\\[\\]$\\n]*[)\\]])(?![^$\\n]*[(\\[][^()\\[\\]$\\n]*\\$)' +
    '(?=[-|(\\[]*(?:' + LETTER + '|\\p{N}))' +
    '(?=(?:' + LETTER + '|[\\p{N}.()\\[\\]!\']|' + OPERATOR + '| (?=' + OPERATOR + ')|(?<=' + OPERATOR + ') )+(?<![-/*,:. ])\\$)';
  var SINGLE_DOLLAR = '\\$(?!\\s)(?:' + MATH_SIGN + '|' + PLAIN_FORMULA + ')' +
    '(?:[^\\\\$\\n]|\\\\[^\\n])*(?:[^\\\\$\\s]|\\\\[^\\n])\\$(?![\\p{L}\\p{N}${])';
  var BLOCK = '(?:' + SQUARE + '|' + DOUBLE_DOLLAR + ')';
  var ANY = '(?:' + [ROUND, SQUARE, DOUBLE_DOLLAR, SINGLE_DOLLAR].join('|') + ')';

  var INLINE_START = new RegExp('^' + ANY, 'u');
  var BLOCK_START = new RegExp('^ {0,3}(' + BLOCK + ')[ \\t]*(?:\\n|$)', 'u');
  var FORMULA = new RegExp(ANY, 'u');
  var PARAGRAPH_END = new RegExp(BLANK_LINE);
  var NEXT_BLOCK = new RegExp('\\n {0,3}' + BLOCK + '[ \\t]*(?:\\n|$)', 'u');
  // Group 1 is a formula; the rest is what hides a "$" or "\(": a code span, an escape, a "$" after a word, "$$$".
  var FORMULA_SCAN = new RegExp('(' + ANY + ')|(`+)(?!`)(?:[^`]|[^`][^]*?[^`])\\2(?!`)|`+|\\\\[^]|[\\p{L}\\p{N}]\\$(?!\\$)|\\$+', 'gu');
  var DISPLAY_START = /^(?:\\\[|\$\$)/;

  // The drawn element by source, null for a source KaTeX refused; the oldest entry is first.
  var drawnFormulas = new Map();

  function placeholderHtml(source) {
    var placeholder = document.createElement('span');
    placeholder.className = 'chat-math';
    placeholder.textContent = source;
    return placeholder.outerHTML;
  }

  // maskedText with "+" in the places of the formulas of text, which is its end.
  function withFormulasMasked(text, maskedText) {
    var offset = maskedText.length - text.length;
    var parts = [];
    var copiedTo = 0;
    text.replace(FORMULA_SCAN, function (match, formula, ticks, pos) {
      if (formula) {
        parts.push(maskedText.slice(copiedTo, offset + pos), '+'.repeat(formula.length));
        copiedTo = offset + pos + formula.length;
      }
      return match;
    });
    return parts.join('') + maskedText.slice(copiedTo);
  }

  var markedExtension = {
    renderer: {
      // The alternative text of an image is plain text: its Markdown source, without placeholders.
      image: function (token) {
        return !FORMULA.test(token.text) ? false
          : window.marked.Renderer.prototype.image.call(this, Object.assign({}, token, { tokens: null }));
      }
    },
    tokenizer: {
      // Without this a "*" or "_" inside a formula ends the emphasis around it.
      emStrong: function (text, maskedText, previousChar) {
        // marked asks at every piece of text; only a mark is worth the scan.
        var mask = /^[*_]/.test(text) ? withFormulasMasked(text, maskedText) : maskedText;
        return window.marked.Tokenizer.prototype.emStrong.call(this, text, mask, previousChar);
      }
    },
    extensions: [{
      name: 'mathBlock',
      level: 'block',
      start: function (text) {
        // The paragraph ends at a blank line; the rest of a long answer is not searched for each paragraph.
        var pos = text.split(PARAGRAPH_END, 1)[0].search(NEXT_BLOCK);
        return pos < 0 ? undefined : pos + 1;
      },
      tokenizer: function (text) {
        var match = BLOCK_START.exec(text);
        return match ? { type: 'mathBlock', raw: match[0], source: match[1] } : undefined;
      },
      renderer: function (token) {
        return '<p>' + placeholderHtml(token.source) + '</p>\n';
      }
    }, {
      name: 'mathInline',
      level: 'inline',
      start: function (text) {
        var pos = text.indexOf('$');
        return pos < 0 ? undefined : pos;
      },
      tokenizer: function (text, tokens) {
        var match = /^[\\$]/.test(text) ? INLINE_START.exec(text) : null;
        if (!match) {
          return undefined;
        }
        var previousToken = tokens[tokens.length - 1];
        var textBefore = previousToken ? previousToken.raw : '';
        if (text[0] === '$' && (text[1] === '$' ? /\$$/ : /[\p{L}\p{N}$]$/u).test(textBefore)) {
          return undefined;
        }
        return { type: 'mathInline', raw: match[0], source: match[0] };
      },
      renderer: function (token) {
        return placeholderHtml(token.source);
      }
    }]
  };

  // The <math> element of a source with its delimiters, or null when KaTeX refuses it.
  function drawFormula(source) {
    var holder = document.createElement('div');
    var markLength = /^\$(?!\$)/.test(source) ? 1 : 2;
    try {
      window.katex.render(source.slice(markLength, -markLength), holder, {
        output: 'mathml',
        displayMode: DISPLAY_START.test(source),
        trust: false,
        throwOnError: true,
        strict: 'ignore',
        maxExpand: 100,
        maxSize: 20,
        macros: {}        // \gdef writes into it
      });
      return holder.querySelector('math');
    } catch (error) {
      return null;        // also a RangeError of deep nesting
    }
  }

  function cachedFormula(source) {
    if (!drawnFormulas.has(source)) {
      if (drawnFormulas.size >= CACHE_MAX_ENTRIES) {
        drawnFormulas.delete(drawnFormulas.keys().next().value);
      }
      drawnFormulas.set(source, drawFormula(source));
    }
    return drawnFormulas.get(source);
  }

  // The placeholders in container; taken before the classes are removed.
  function placeholders(container) {
    return container.querySelectorAll('.chat-math');
  }

  // Draws each placeholder; one that cannot be drawn keeps its source.
  function fill(elements) {
    elements.forEach(function (element) {
      var source = element.textContent;
      var formula = source.length <= SOURCE_MAX_CHARS ? cachedFormula(source) : null;
      if (formula) {
        element.className = DISPLAY_START.test(source) ? 'chat-math chat-math-block' : 'chat-math';
        element.replaceChildren(formula.cloneNode(true));
      }
    });
  }

  webui.mathText = { markedExtension: markedExtension, placeholders: placeholders, fill: fill };
})();
