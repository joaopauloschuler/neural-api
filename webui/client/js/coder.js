// The Coder screen: the coding agent of the server (GET /api/coder) with one
// card per command block and file, which runs or is saved only after a click on
// that card. What the model and the commands write is inserted as text, with
// control characters marked; only the final answer is rendered as Markdown.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var POLL_RUNNING_MS = 500;
  var POLL_IDLE_MS = 3000;
  var STICK_TO_END_PX = 48;
  // A longer output shows only its last lines until the user asks for all.
  var OUTPUT_LINES_MAX = 8;
  var OUTPUT_TAIL_LINES = 4;
  // A card takes no approval in its first moment: the second click of a double
  // click on the card before it could land there.
  var APPROVAL_GUARD_MS = 500;
  // The control and invisible format characters of NextDisplayEscape
  // (neuralcoder/nctext.pas); a tab and a line feed stay.
  var HIDDEN_CHARS = /[\x00-\x08\x0b-\x1f\x7f-\x9f\xad\u{600}-\u{605}\u{61c}\u{6dd}\u{70f}\u{890}\u{891}\u{8e2}\u{180e}\u{200b}-\u{200f}\u{2028}-\u{202e}\u{2060}-\u{2064}\u{2066}-\u{206f}\u{feff}\u{fff9}-\u{fffb}\u{110bd}\u{110cd}\u{13430}-\u{1343f}\u{1bca0}-\u{1bca3}\u{1d173}-\u{1d17a}\u{e0001}\u{e0020}-\u{e007f}]/gu;
  // In what is approved also the blanks and marks that look like a space or like
  // nothing (no-break space, variation selectors); prose may use them.
  var UNCLEAR_CHARS = new RegExp(HIDDEN_CHARS.source + '|(?! )\\p{Zs}|\\p{Default_Ignorable_Code_Point}|\\u{2800}', 'gu');
  // In a changed line also tabs, which look like spaces.
  var CHANGED_LINE_CHARS = new RegExp(UNCLEAR_CHARS.source + '|\\t', 'gu');
  var EVERY_CHAR = /[^]/gu;
  // Old lines times new lines, without the common start and end: up to here the
  // page aligns them.
  var DIFF_CELLS_MAX = 4000000;
  var CONTEXT_LINES = 3;       // unchanged lines shown beside a change
  var BLOCK_TAG = /<(runcode|final_answer|savetofile|appendtofile|replaceinfile)(\s[^>\n]*)?>/gi;
  // csPreviousAnswerTag of neuralcoder/ncprompt.pas: the model confirms that its reply
  // before was the answer.
  var CONFIRMATION = '<previous_reply_is_final_answer/>';
  var BACKTICK = '\x60';
  var LABELS = { runcode: 'Command', savetofile: 'Save file', appendtofile: 'Append to file', replaceinfile: 'Change file' };
  var APPROVE_LABELS = { runcode: 'Run', savetofile: 'Save file', appendtofile: 'Append', replaceinfile: 'Save file' };
  // Why a save shows no comparison (old_text_problem).
  var NO_COMPARISON_TEXTS = {
    too_large: 'No comparison: the existing file is larger than 128 KB.',
    not_text: 'No comparison: the existing file is not UTF-8 text.',
    unreadable: 'No comparison: the program could not read the existing file.'
  };
  // Why a save has no undo (undo_problem).
  var NO_UNDO_TEXTS = {
    too_large: 'This save cannot be undone: the old or new file is too large.',
    unreadable: 'This save cannot be undone: the old file could not be read.'
  };
  var DIFF_CLASSES = { '-': 'coder-line-removed', '+': 'coder-line-added' };
  var ENDED_TEXTS = {
    step_limit: 'The task ended at the step limit. Send a message to go on.',
    context_full: 'This conversation is longer than the model can read. Press New task to start again.',
    stopped: 'You stopped the task.'
  };
  var REDUCTION_TEXTS = {
    shortened: 'Older steps were shortened to save space.',
    summarized: 'Older steps were summarised to save space.',
    failed: 'Older steps could not be summarised.'
  };

  var screen = byId('screen-coder');
  var scroller = byId('coder-scroll');
  var list = byId('coder-messages');
  var input = byId('coder-input');
  var sendButton = byId('coder-send');
  var stopButton = byId('coder-stop');
  var newButton = byId('coder-new');
  var select = byId('coder-checkpoint-select');
  var typing = webui.cloneTemplate('tpl-coder-reply');   // the caret while no other item shows progress

  var session = null;          // of the events shown; null before the first reply
  var lastNumber = 0;
  var snapshot = null;         // the last GET /api/coder, without its events
  var reply = null;            // the newest reply of the turn: {step, text, shown, isOpen, isActing, isAnswer, element}
  var previousReply = null;    // the one before it in this turn
  var card = null;             // the card without a result yet: {tag, approvalId, element}
  var savedCards = new Map();  // approval id -> the card of a save that was done
  var rejectedTag = '';        // of the card this turn rejected or stopped
  var isStuckToEnd = true;
  var isSending = false;       // from Send until the page has read the new state
  var pollTimer = null;
  var activePoll = null;
  var nextPoll = null;

  // ---------------------------------------------------------------- text

  // \x1b, or \u and \U with 4 and 8 digits, as NeuralCoder writes them in a terminal.
  function escapeOf(character) {
    var code = character.codePointAt(0);
    var digits = code < 0x100 ? 2 : (code < 0x10000 ? 4 : 8);
    return '\\' + { 2: 'x', 4: 'u', 8: 'U' }[digits] + code.toString(16).padStart(digits, '0');
  }

  // Puts text into element as text nodes, each character of markedChars
  // (HIDDEN_CHARS when left out) as a marked escape, a tab as an arrow and the tab.
  function setMarkedText(element, text, markedChars) {
    var content = document.createDocumentFragment();
    var textStart = 0;
    text.replace(markedChars || HIDDEN_CHARS, function (character, position) {
      var mark = document.createElement('span');
      mark.className = 'coder-mark';
      mark.textContent = character === '\t' ? '\u2192\t' : escapeOf(character);
      content.append(text.slice(textStart, position), mark);
      textStart = position + character.length;
      // A lone carriage return would draw over its line in a terminal: a new line here.
      if (character === '\r' && textStart < text.length && text[textStart] !== '\n') {
        content.append('\n');
      }
      return '';
    });
    content.append(text.slice(textStart));
    element.replaceChildren(content);
  }

  // Windows line ends are plain line breaks outside of what is approved.
  function withPlainLineEnds(text) {
    return text.replace(/\r\n/g, '\n');
  }

  function countText(count, singular) {
    return count.toLocaleString('en-US') + ' ' + singular + (count === 1 ? '' : 's');
  }

  // ---------------------------------------------------------------- comparison

  // {rows: [{change, line}], isAligned}: every line of both texts with its line
  // feed, change "same", "removed" or "added". Not aligned: too many to compare.
  function compareLines(oldText, newText) {
    var oldLines = oldText.match(/[^\n]*\n|[^\n]+/g) || [];
    var newLines = newText.match(/[^\n]*\n|[^\n]+/g) || [];
    var start = 0;
    var oldEnd = oldLines.length;
    var newEnd = newLines.length;
    while (start < oldEnd && start < newEnd && oldLines[start] === newLines[start]) {
      start++;
    }
    while (oldEnd > start && newEnd > start && oldLines[oldEnd - 1] === newLines[newEnd - 1]) {
      oldEnd--;
      newEnd--;
    }
    var rows = [];
    var added = [];

    function addRow(change, line) {
      rows.push({ change: change, line: line });
    }

    // Removed lines go to rows at once, so each change shows them first.
    function endChange() {
      added.forEach(addRow.bind(null, 'added'));
      added = [];
    }

    var oldPos = start;
    var newPos = start;
    var rowSize = newEnd - start + 1;
    var isAligned = (oldEnd - start) * (newEnd - start) <= DIFF_CELLS_MAX;
    // Per pair of positions the longest common subsequence of the lines from there
    // on. 16 bits hold it: the shorter side has at most 2,000 lines.
    var commonCounts = new Uint16Array(isAligned ? (oldEnd - start + 1) * rowSize : 0);

    function cellOf(oldIndex, newIndex) {
      return (oldIndex - start) * rowSize + newIndex - start;
    }

    if (isAligned) {
      for (var i = oldEnd - 1; i >= start; i--) {
        for (var j = newEnd - 1; j >= start; j--) {
          commonCounts[cellOf(i, j)] = oldLines[i] === newLines[j] ? commonCounts[cellOf(i + 1, j + 1)] + 1
            : Math.max(commonCounts[cellOf(i + 1, j)], commonCounts[cellOf(i, j + 1)]);
        }
      }
    }
    oldLines.slice(0, start).forEach(addRow.bind(null, 'same'));
    while (oldPos < oldEnd || newPos < newEnd) {
      if (isAligned && oldPos < oldEnd && newPos < newEnd && oldLines[oldPos] === newLines[newPos]) {
        endChange();
        addRow('same', oldLines[oldPos]);
        oldPos++;
        newPos++;
      } else if (oldPos < oldEnd && (!isAligned || newPos === newEnd ||
          commonCounts[cellOf(oldPos + 1, newPos)] >= commonCounts[cellOf(oldPos, newPos + 1)])) {
        addRow('removed', oldLines[oldPos++]);
      } else {
        added.push(newLines[newPos++]);
      }
    }
    endChange();
    oldLines.slice(oldEnd).forEach(addRow.bind(null, 'same'));
    return { rows: rows, isAligned: isAligned };
  }

  function addSpan(parent, className, text, markedChars) {
    var span = document.createElement('span');
    span.className = className;
    setMarkedText(span, text, markedChars);
    parent.appendChild(span);
    return span;
  }

  // One line of the comparison. In a changed line each blank at the end is marked too.
  function comparisonRow(row) {
    var element = document.createElement('div');
    var hasLineEnd = row.line.endsWith('\n');
    var text = hasLineEnd ? row.line.slice(0, -1) : row.line;
    element.className = 'coder-diff-row';
    element.setAttribute('data-change', row.change);
    // Screen readers may leave out the signs.
    if (row.change !== 'same') {
      element.setAttribute('role', row.change === 'added' ? 'insertion' : 'deletion');
    }
    addSpan(element, 'coder-diff-sign', { same: ' ', removed: '-', added: '+' }[row.change]);
    var shownText = addSpan(element, 'coder-diff-text', '');
    if (row.change === 'same') {
      setMarkedText(shownText, text, UNCLEAR_CHARS);
      return element;
    }
    var blanksStart = text.length;
    while (blanksStart > 0 && ' \t\r'.indexOf(text[blanksStart - 1]) >= 0) {
      blanksStart--;
    }
    addSpan(shownText, '', text.slice(0, blanksStart), CHANGED_LINE_CHARS);
    addSpan(shownText, '', text.slice(blanksStart), EVERY_CHAR);
    if (!hasLineEnd) {
      addSpan(element, 'coder-diff-note', 'No line end at the end of the file');
    }
    return element;
  }

  // Fills container; a button takes the place of unchanged lines away from a change.
  function showComparison(container, rows) {
    var content = document.createDocumentFragment();
    var runStart = 0;

    function rowsBetween(start, end) {
      var part = document.createDocumentFragment();
      rows.slice(start, end).forEach(function (row) {
        part.appendChild(comparisonRow(row));
      });
      return part;
    }

    function addShowButton(start, end) {
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'text-button coder-diff-show';
      button.textContent = 'Show ' + countText(end - start, 'unchanged line');
      button.addEventListener('click', function () {
        button.replaceWith(rowsBetween(start, end));
        container.focus({ preventScroll: true });
      });
      content.appendChild(button);
    }

    while (runStart < rows.length) {
      var runEnd = runStart + 1;
      while (runEnd < rows.length && rows[runEnd].change === rows[runStart].change) {
        runEnd++;
      }
      var hiddenStart = runStart === 0 ? 0 : runStart + CONTEXT_LINES;
      var hiddenEnd = runEnd === rows.length ? runEnd : runEnd - CONTEXT_LINES;
      // The button takes a line itself.
      if (rows[runStart].change === 'same' && hiddenEnd - hiddenStart > 1) {
        content.append(rowsBetween(runStart, hiddenStart));
        addShowButton(hiddenStart, hiddenEnd);
        content.append(rowsBetween(hiddenEnd, runEnd));
      } else {
        content.append(rowsBetween(runStart, runEnd));
      }
      runStart = runEnd;
    }
    container.replaceChildren(content);
  }

  // ---------------------------------------------------------------- replies

  // The tagged blocks of a reply, [{tag, attributes, content, start, end}]; a
  // block without its closing tag goes to the end.
  function replyBlocks(text) {
    var blocks = [];
    var match;
    BLOCK_TAG.lastIndex = 0;
    while ((match = BLOCK_TAG.exec(text)) !== null) {
      if (text[match.index - 1] === BACKTICK) {
        continue;
      }
      var bodyStart = match.index + match[0].length;
      var closingTag = new RegExp('</' + match[1] + '>', 'gi');
      closingTag.lastIndex = bodyStart;
      var closing = closingTag.exec(text);
      var end = closing ? closingTag.lastIndex : text.length;
      blocks.push({ tag: match[1].toLowerCase(), attributes: match[2] || '',
        content: text.slice(bodyStart, closing ? closing.index : end), start: match.index, end: end });
      BLOCK_TAG.lastIndex = end;
    }
    return blocks;
  }

  // Whether text is CONFIRMATION, or while the reply still grows its start.
  function isConfirmation(text, isGrowing) {
    var line = text.replace(/\s+/g, '');
    return line === CONFIRMATION || (isGrowing && line !== '' && CONFIRMATION.startsWith(line));
  }

  // {reasoning, text}: a leading <think> section apart, and without the blocks
  // that a card or the answer shows, or may still show while the program works on
  // this reply. A block that nothing showed in the end stays in the text. A
  // CONFIRMATION, and the reply that it made the answer, have no text.
  function splitReply(item) {
    var text = withPlainLineEnds(item.text);
    var reasoning = '';
    var opening = /^\s*<think>/.exec(text);
    if (opening) {
      var closePos = text.indexOf('</think>');
      reasoning = text.slice(opening[0].length, closePos < 0 ? text.length : closePos).trim();
      text = closePos < 0 ? '' : text.slice(closePos + '</think>'.length);
    }
    if (item.isAnswer || isConfirmation(text, item.isOpen)) {
      return { reasoning: reasoning, text: '' };
    }
    var shown = item.shown.slice();
    var rest = '';
    var position = 0;
    replyBlocks(text).forEach(function (block) {
      var shownPos = shown.findIndex(function (other) {
        // The card of a replaceinfile shows lines of the file, not the block; the program
        // takes these blocks in their order.
        return other.tag === block.tag && (block.tag === 'replaceinfile' ||
          withPlainLineEnds(other.content).trim() === block.content.trim());
      });
      if (shownPos >= 0) {
        shown.splice(shownPos, 1);
      }
      if (shownPos >= 0 || item.isActing || isConfirmation(block.content, item.isOpen)) {
        rest += text.slice(position, block.start) + '\n\n';
        position = block.end;
      }
    });
    rest += text.slice(position);
    // One beside other text did not count, and says nothing to the user.
    rest = rest.split(CONFIRMATION).join('');
    return { reasoning: reasoning, text: rest.replace(/\n{3,}/g, '\n\n').trim() };
  }

  function renderReply(item) {
    var parts = splitReply(item);
    item.element.setAttribute('data-state', item.isOpen ? 'streaming' : 'done');
    webui.field(item.element, 'reasoning-block').hidden = !parts.reasoning;
    setMarkedText(webui.field(item.element, 'reasoning'), parts.reasoning);
    setMarkedText(webui.field(item.element, 'text'), parts.text);
    item.element.hidden = !item.isOpen && !parts.reasoning && !parts.text;
  }

  function addReplyText(event) {
    if (!reply || reply.step !== event.step) {
      endReply();
      previousReply = reply;
      reply = { step: event.step, text: '', shown: [], isOpen: true, isActing: false, isAnswer: false,
        element: webui.cloneTemplate('tpl-coder-reply') };
      list.appendChild(reply.element);
    }
    reply.text += event.text;
    renderReply(reply);
  }

  // The program is done with the blocks of the reply.
  function endReply() {
    if (reply) {
      reply.isOpen = reply.isActing = false;
      renderReply(reply);
    }
  }

  // A card or the answer shows this block of the reply from now on.
  function noteShown(tag, content) {
    if (reply) {
      reply.isOpen = false;
      reply.isActing = true;
      reply.shown.push({ tag: tag, content: content });
      renderReply(reply);
    }
  }

  // ---------------------------------------------------------------- cards

  // One command block or file; content null: the events do not hold it.
  function addCard(tag, content, path) {
    var element = webui.cloneTemplate('tpl-coder-card');
    var added = { tag: tag, approvalId: null, element: element };
    webui.fillFields(element, { label: LABELS[tag] });
    setMarkedText(webui.field(element, 'path'), (path || '').replace(/\n/g, '\\x0a'), UNCLEAR_CHARS);
    setCardContent(added, content);
    list.appendChild(element);
    return added;
  }

  function setCardContent(target, content) {
    var element = webui.field(target.element, 'content');
    webui.field(target.element, 'content-block').hidden = content === null;
    if (target.tag !== 'replaceinfile') {
      setMarkedText(element, content || '', UNCLEAR_CHARS);
      return;
    }
    element.replaceChildren.apply(element, (content || '').split('\n').map(function (text) {
      var line = document.createElement('span');
      line.className = 'coder-line ' + (DIFF_CLASSES[text[0]] || '');
      setMarkedText(line, text, UNCLEAR_CHARS);
      return line;
    }));
  }

  // What is at the path of a waiting file now, from the approval of GET /api/coder; ''
  // for a new file, which the line above the buttons names.
  function targetText(pending) {
    if (pending.target_state === 'new') {
      return '';
    }
    return pending.target_state === 'unreadable' ? 'Could not check what is there now.'
      : 'The existing file has ' + countText(pending.target_size, 'byte') + '.';
  }

  // The sentence above the comparison, '' when the lines alone tell.
  function comparisonText(oldText, newText, isAligned) {
    if (oldText === newText) {
      return 'This save changes nothing.';
    }
    if (oldText + '\n' === newText || oldText === newText + '\n') {
      return 'Only the line end at the end of the file is ' + (newText.length > oldText.length ? 'added.' : 'removed.');
    }
    return isAligned ? '' : 'Too many lines to match: all old lines come first, then the new ones.';
  }

  // Says what is at the path and shows the changes of a save first.
  function showTarget(target, pending) {
    var sentences = [targetText(pending)];
    if (typeof pending.old_text === 'string') {
      var comparison = compareLines(pending.old_text, pending.content);
      showComparison(webui.field(target.element, 'changes'), comparison.rows);
      sentences.push(comparisonText(pending.old_text, pending.content, comparison.isAligned));
      bindViews(target);
    } else if (pending.target_state === 'exists' && pending.old_text_problem) {
      sentences.push(NO_COMPARISON_TEXTS[pending.old_text_problem]);
    }
    var text = sentences.filter(Boolean).join(' ');
    webui.field(target.element, 'target').hidden = text === '';
    webui.fillFields(target.element, { 'target-text': text });
  }

  function bindViews(target) {
    var views = webui.field(target.element, 'views');

    function showView(view) {
      webui.field(target.element, 'changes').hidden = view !== 'changes';
      webui.field(target.element, 'content-block').hidden = view !== 'whole';
      views.querySelectorAll('button').forEach(function (button) {
        var isShown = button.getAttribute('data-view') === view;
        button.setAttribute('aria-pressed', String(isShown));
        button.classList.toggle('active', isShown);
      });
    }

    views.hidden = false;
    views.addEventListener('click', function (event) {
      var button = event.target.closest('button');
      if (button) {
        showView(button.getAttribute('data-view'));
      }
    });
    showView('changes');
  }

  function setCardState(target, state, stateText) {
    target.element.setAttribute('data-state', state);
    webui.fillFields(target.element, { state: stateText || '' });
  }

  // Ends the card with a sentence, in the colour of a failure for state "failed".
  function finishCard(target, state, text) {
    setCardState(target, state);
    var line = webui.field(target.element, 'result');
    line.hidden = !text;
    line.classList.toggle('coder-card-failure', state === 'failed');
    setMarkedText(line, text);
    if (card === target) {
      card = null;
    }
  }

  function addCommands(event) {
    noteShown('runcode', event.text);
    card = addCard('runcode', event.text, '');
    setCardState(card, 'running');
  }

  // The buttons belong to this request: they send the id the card was drawn
  // with, and the server refuses an id that no longer waits. pending is the request
  // that waits now, or null.
  function addApproval(event, pending) {
    if (event.tag === 'runcode' && card && card.tag === 'runcode' && card.approvalId === null) {
      setCardContent(card, event.content);
    } else {
      noteShown(event.tag, event.content);
      card = addCard(event.tag, event.content, event.write_target);
      if (pending && pending.id === event.approval && pending.target_state) {
        showTarget(card, pending);
      }
    }
    var target = card;
    var approvalId = event.approval;
    var shownMs = Date.now();
    var approveButton = target.element.querySelector('[data-action="approve"]');
    var rejectButton = target.element.querySelector('[data-action="reject"]');
    target.approvalId = approvalId;
    var change = webui.field(target.element, 'change');
    change.textContent = event.change || '';
    change.hidden = !event.change;
    approveButton.textContent = APPROVE_LABELS[event.tag];
    setCardState(target, 'waiting', 'Waiting for your approval');

    function answer(isApproved) {
      if (isApproved && Date.now() - shownMs < APPROVAL_GUARD_MS) {
        return;
      }
      showError('');
      isStuckToEnd = true;
      approveButton.disabled = rejectButton.disabled = true;
      // Not to the next card: a held key would press its button.
      target.element.focus({ preventScroll: true });
      webui.api.post('/api/coder/approval', { id: approvalId, approve: isApproved }).catch(function (error) {
        // Answered in another tab, or stopped: the events tell.
        if (error.code !== 'approval_stale') {
          showError(error.message);
        }
      }).then(pollNow).then(function () {
        approveButton.disabled = rejectButton.disabled = false;
      });
    }

    approveButton.addEventListener('click', function () {
      answer(true);
    });
    rejectButton.addEventListener('click', function () {
      answer(false);
    });
  }

  function addDecision(event) {
    if (!card || card.approvalId !== event.approval) {
      return;
    }
    var isCommand = card.tag === 'runcode';
    if (event.approved) {
      setCardState(card, 'running', isCommand ? 'Running…' : 'Saving…');
      return;
    }
    rejectedTag = card.tag;
    finishCard(card, 'rejected', (event.stopped ? 'Stopped' : 'Rejected') + (isCommand ? ', not run' : ', not saved'));
  }

  function fileResultText(event) {
    var sizeText = event.file_size === null ? '' : countText(event.file_size, 'byte');
    switch (event.result) {
      case 'done':
        return { savetofile: 'Saved, ', appendtofile: 'Appended, the file now has ',
          replaceinfile: 'Changed, the file now has ' }[event.tag] + sizeText;
      case 'failed':
        return 'Not saved. ' + (event.error || '').replace(/^./, function (first) {
          return first.toUpperCase();
        });
      case 'not_attempted':
        return 'Not saved, because the file before it was not saved';
      default:
        return 'Stopped, not saved';
    }
  }

  // The two texts of a replaceinfile block as removed and added lines.
  function linesOfBlock(content) {
    var texts = /^\s*<old>\n?([\s\S]*?)<\/old>\s*<new>\n?([\s\S]*?)<\/new>\s*$/.exec(withPlainLineEnds(content));
    return !texts ? content : [texts[1], texts[2]].map(function (text, index) {
      return text && text.replace(/\n$/, '').replace(/^/gm, '-+'[index]);
    }).filter(Boolean).join('\n');
  }

  // The content of a file that never came to an approval, from the reply.
  function replyFileContent(event) {
    if (event.tag === 'replaceinfile') {
      var isSameTag = function (other) {
        return other.tag === event.tag;
      };
      var next = reply && replyBlocks(reply.text).filter(isSameTag)[reply.shown.filter(isSameTag).length];
      return next ? linesOfBlock(next.content) : null;
    }
    var block = (reply ? replyBlocks(reply.text) : []).filter(function (other) {
      return other.tag === event.tag && ['"', '\''].some(function (quote) {
        return other.attributes.indexOf(quote + event.file_name + quote) >= 0;
      });
    })[0];
    return block ? block.content : null;
  }

  function addFileResult(event) {
    var target = card && card.tag === event.tag ? card : null;
    if (!target) {
      // The decision ended the card of this file already.
      if (rejectedTag) {
        return;
      }
      var content = replyFileContent(event);
      if (content !== null) {
        noteShown(event.tag, content);
      }
      target = addCard(event.tag, content, event.write_target || event.file_name);
    }
    var state = { done: 'done', failed: 'failed', not_attempted: 'failed' }[event.result] || 'rejected';
    finishCard(target, state, fileResultText(event));
    if (state === 'done') {
      showUndoText(target, NO_UNDO_TEXTS[event.undo_problem] || '');
      if (target.approvalId !== null) {
        bindUndo(target);
      }
    }
  }

  function showUndoText(target, text, isFailure) {
    var line = webui.field(target.element, 'undo-text');
    line.classList.toggle('coder-card-failure', Boolean(isFailure));
    setMarkedText(line, text);
  }

  // The button sends the approval id of its own save; the server refuses one whose
  // file has other content by now.
  function bindUndo(target) {
    savedCards.set(target.approvalId, target);
    target.element.querySelector('[data-action="undo"]').addEventListener('click', function () {
      target.isUndoing = true;
      showUndoText(target, '');
      renderUndoButtons();
      target.element.focus({ preventScroll: true });
      webui.api.post('/api/coder/undo', { approval: target.approvalId }).catch(function (error) {
        showUndoText(target, error.message, true);
      }).then(pollNow).then(function () {
        target.isUndoing = false;
        renderUndoButtons();
      });
    });
  }

  function renderUndoButtons() {
    savedCards.forEach(function (target, approvalId) {
      var button = target.element.querySelector('[data-action="undo"]');
      button.hidden = !snapshot || snapshot.undo_ids.indexOf(approvalId) < 0;
      button.disabled = isRunning() || isSending || Boolean(target.isUndoing);
    });
  }

  function addUndone(event) {
    var target = savedCards.get(event.approval);
    if (target) {
      showUndoText(target, event.deleted ? 'Undone: the file this save created was deleted.'
        : 'Undone: the file is as it was before this save.');
    }
  }

  // One line per picture that goes to the model with the output. A line of text only:
  // the name comes from the model.
  function addPictures(target, pictures) {
    var lines = webui.field(target.element, 'pictures');
    pictures.forEach(function (picture) {
      var line = document.createElement('div');
      var originalSize = picture.original_width === null ? ''
        : ', ' + picture.original_width + 'x' + picture.original_height;
      setMarkedText(line, 'Shown to the model: ' + picture.name + originalSize +
        ', sent as ' + picture.width + 'x' + picture.height, UNCLEAR_CHARS);
      lines.appendChild(line);
    });
    lines.hidden = pictures.length === 0;
  }

  function addOutput(event) {
    var target = card && card.tag === 'runcode' ? card : addCard('runcode', null, '');
    var output = webui.field(target.element, 'output');
    var showAll = target.element.querySelector('[data-action="show-all"]');
    var text = withPlainLineEnds(event.text).replace(/\s+$/, '');
    var lines = text.split('\n');
    var isLong = lines.length > OUTPUT_LINES_MAX;
    output.hidden = text === '';
    setMarkedText(output, isLong ? lines.slice(-OUTPUT_TAIL_LINES).join('\n') : text);
    showAll.hidden = !isLong;
    showAll.textContent = 'Show all ' + lines.length.toLocaleString('en-US') + ' lines';
    showAll.addEventListener('click', function () {
      setMarkedText(output, text);
      showAll.hidden = true;
      output.focus({ preventScroll: true });
    });
    addPictures(target, event.pictures);
    if (event.stopped) {
      finishCard(target, 'failed', 'Stopped');
    } else if (event.timed_out) {
      finishCard(target, 'failed', 'Stopped at the time limit');
    } else if (event.exit_code !== 0) {
      finishCard(target, 'failed', 'Exit code ' + event.exit_code);
    } else {
      finishCard(target, 'done', text === '' ? 'No output' : '');
    }
  }

  // ---------------------------------------------------------------- the other events

  function addNote(text, isFailure) {
    var note = document.createElement('p');
    note.className = isFailure ? 'coder-note coder-card-failure' : 'coder-note';
    setMarkedText(note, text);
    list.appendChild(note);
  }

  function addTask(event) {
    endReply();
    reply = previousReply = null;
    rejectedTag = '';
    var element = webui.cloneTemplate('tpl-coder-task');
    setMarkedText(webui.field(element, 'text'), withPlainLineEnds(event.text));
    list.appendChild(element);
  }

  function addAnswer(event) {
    if (previousReply && previousReply.step === event.step) {
      previousReply.isAnswer = true;
      renderReply(previousReply);
      endReply();
    } else {
      noteShown('final_answer', event.text);
    }
    var element = webui.cloneTemplate('tpl-coder-answer');
    var text = withPlainLineEnds(event.text).replace(HIDDEN_CHARS, escapeOf);
    webui.renderMarkdown(webui.field(element, 'text'), text);
    element.querySelector('[data-action="copy"]').addEventListener('click', function (clickEvent) {
      webui.copyText(clickEvent.currentTarget, text);
    });
    list.appendChild(element);
  }

  function addEnd(event) {
    endReply();
    if (card && event.result === 'error' && card.element.getAttribute('data-state') === 'running' && card.approvalId !== null) {
      finishCard(card, 'failed', 'Approved, but the task ended without a result');
    } else if (card) {
      finishCard(card, 'rejected', card.tag === 'runcode' ? 'Stopped, not run' : 'Stopped, not saved');
    }
    if (event.result === 'error') {
      addNote('The task ended with an error. ' + (event.error || webui.api.INTERNAL_ERROR_TEXT), true);
    } else if (event.result === 'not_approved') {
      addNote('You rejected the ' + (rejectedTag === 'runcode' || !rejectedTag ? 'command' : 'file') + '. The task ended.');
    } else if (ENDED_TEXTS[event.result]) {
      addNote(ENDED_TEXTS[event.result]);
    }
  }

  var EVENT_HANDLERS = {
    task: addTask,
    reply: addReplyText,
    commands: addCommands,
    approval: addApproval,
    decision: addDecision,
    file: addFileResult,
    undone: addUndone,
    output: addOutput,
    answer: addAnswer,
    ended: addEnd,
    reduction: function (event) {
      endReply();
      addNote(REDUCTION_TEXTS[event.stage] || event.text);
    },
    // Every event that is kept follows it: the transcript starts again with them.
    dropped: function () {
      clearTranscript();
      addNote('The start of this conversation is no longer kept.');
    }
  };

  function clearTranscript() {
    list.textContent = '';
    reply = previousReply = null;
    card = null;
    rejectedTag = '';
    savedCards.clear();
  }

  // ---------------------------------------------------------------- the screen

  function isRunning() {
    return snapshot !== null && snapshot.state !== 'idle';
  }

  function showError(text) {
    byId('coder-error').hidden = !text;
    webui.setAlertText(byId('coder-error-text'), text);
  }

  function renderControls() {
    if (!snapshot) {
      return;
    }
    var isBusy = isRunning() || isSending;
    webui.setScreenState(screen, isBusy ? 'generating' : 'ready');
    webui.setTextIfChanged(byId('coder-folder'), 'Works in ' + snapshot.folder);
    byId('coder-folder').title = snapshot.folder;
    list.setAttribute('aria-busy', String(snapshot.state === 'running'));
    newButton.disabled = isBusy;
    stopButton.disabled = !isRunning() || snapshot.state === 'stopping';
    if (snapshot.state !== 'running' || card || (reply && reply.isOpen)) {
      typing.remove();
    } else if (list.lastElementChild !== typing) {
      list.appendChild(typing);
    }
    renderUndoButtons();
    renderModel();
    renderSend();
  }

  // During a turn the choice shows the model at work, else the one Chat uses too.
  function renderModel() {
    var store = webui.checkpoints;
    var chosen = store.reply ? store.selected('chat') : null;
    var shownId = isRunning() ? snapshot.model : chosen && chosen.id;
    select.disabled = isRunning() || isSending;
    if (shownId && select.value !== shownId) {
      select.value = shownId;
    }
    byId('coder-no-model').hidden = !store.reply || chosen !== null;
  }

  function renderSend() {
    var store = webui.checkpoints;
    webui.setDisabledReason(sendButton, 'coder-model', !store.reply ? true
      : (store.selected('chat') ? null : 'Download a chat model first.'));
    webui.setDisabledReason(sendButton, 'coder-empty', input.value.trim() ? null : true);
  }

  // To the end, or to the first line of a waiting card that is taller than the
  // screen: its buttons come after everything that is approved.
  function scrollToEnd() {
    if (!isStuckToEnd) {
      return;
    }
    scroller.scrollTop = scroller.scrollHeight;
    if (card && card.element.getAttribute('data-state') === 'waiting') {
      var hiddenPx = scroller.getBoundingClientRect().top - card.element.getBoundingClientRect().top;
      if (hiddenPx > 0) {
        scroller.scrollTop -= hiddenPx + 8;
      }
    }
  }

  // ---------------------------------------------------------------- polling

  function applySnapshot(next) {
    snapshot = next;
    var newEvents = next.events.filter(function (event) {
      return event.number > lastNumber;
    });
    delete next.events;
    newEvents.forEach(function (event) {
      lastNumber = event.number;
      if (EVENT_HANDLERS[event.kind]) {
        EVENT_HANDLERS[event.kind](event, next.approval);
      }
    });
    renderControls();
    if (newEvents.length > 0) {
      scrollToEnd();
    }
  }

  // Another session is a new conversation or a restarted program: its events
  // are read from the first one.
  function readEvents() {
    return webui.api.get('/api/coder' + (session === null ? '' : '?after=' + lastNumber)).then(function (next) {
      if (session !== null && next.session !== session) {
        session = null;
        return readEvents();
      }
      if (session === null) {
        clearTranscript();
        lastNumber = 0;
        isStuckToEnd = true;
        session = next.session;
      }
      applySnapshot(next);
      return null;
    });
  }

  function isShown() {
    return !screen.hidden && !document.hidden;
  }

  function schedulePoll() {
    window.clearTimeout(pollTimer);
    if (isShown() && screen.getAttribute('data-screen-state') !== 'unusable') {
      pollTimer = window.setTimeout(pollIfShown, isRunning() && !webui.connection.isLost() ? POLL_RUNNING_MS : POLL_IDLE_MS);
    }
  }

  // Resolves after a read that started after this call; never two reads at once.
  function pollNow() {
    if (activePoll) {
      nextPoll = nextPoll || activePoll.then(function () {
        nextPoll = null;
        return pollNow();
      });
      return nextPoll;
    }
    window.clearTimeout(pollTimer);
    activePoll = readEvents().catch(function (error) {
      if (error.code === 'coder_off') {
        session = null;
        snapshot = null;
        webui.setScreenState(screen, 'unusable');
      } else if (!error.isConnectionError) {
        // The shared banner tells of lost contact.
        showError(error.message);
      }
    }).then(function () {
      activePoll = null;
      schedulePoll();
    });
    return activePoll;
  }

  function pollIfShown() {
    if (isShown()) {
      pollNow();
    }
  }

  // ---------------------------------------------------------------- actions

  // Sends the task box; while a turn runs the text waits there.
  function sendTask() {
    var text = input.value.trim();
    if (!text || !snapshot || isRunning() || isSending || sendButton.disabled) {
      return;
    }
    var entry = webui.checkpoints.selected('chat');
    isSending = true;
    showError('');
    webui.checkpoints.confirmMemory(entry).then(function (isAccepted) {
      if (!isAccepted) {
        return null;
      }
      renderControls();
      return webui.api.post('/api/coder/task', { model: entry.id, task: text }).then(function () {
        webui.checkpoints.noteUsed('chat', entry.id);
        if (input.value.trim() === text) {
          input.value = '';
          fitInput();
        }
        isStuckToEnd = true;
        return pollNow();
      });
    }).catch(function (error) {
      showError(error.message);
      return pollNow();
    }).then(function () {
      isSending = false;
      renderControls();
      input.focus();
    });
  }

  function postAndPoll(path) {
    showError('');
    webui.api.post(path).catch(function (error) {
      showError(error.message);
    }).then(pollNow);
    input.focus();
  }

  function fitInput() {
    input.style.height = 'auto';
    input.style.height = input.scrollHeight + 2 + 'px';
  }

  function start() {
    byId('coder-form').addEventListener('submit', function (event) {
      event.preventDefault();
      sendTask();
    });
    // Enter only ever sends the task box.
    input.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        sendTask();
      }
    });
    input.addEventListener('input', function () {
      fitInput();
      renderSend();
    });
    stopButton.addEventListener('click', function () {
      postAndPoll('/api/coder/stop');
    });
    newButton.addEventListener('click', function () {
      postAndPoll('/api/coder/new');
    });
    // The code blocks of an answer.
    list.addEventListener('click', function (event) {
      var button = event.target.closest('button[data-action="copy-code"]');
      if (button) {
        webui.copyText(button, button.closest('.code-block').querySelector('code').textContent);
      }
    });
    scroller.addEventListener('scroll', function () {
      isStuckToEnd = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < STICK_TO_END_PX;
    });
    webui.checkpoints.subscribe(function () {
      renderModel();
      renderSend();
    });
    webui.connection.subscribe(function (isLost) {
      if (!isLost) {
        pollIfShown();
      }
    });
    document.addEventListener('webui:server-restart', pollIfShown);
    document.addEventListener('webui:route', pollIfShown);
    document.addEventListener('visibilitychange', pollIfShown);
    pollIfShown();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
