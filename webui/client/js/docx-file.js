/*
 * docx-file.js -- the text of a Word file (.docx, .docm) (webui.docxFile), read in the page with zip-xml.js;
 * webui.textList.readDocument uses it. The file is not trusted: a text past the limit below is refused. See docs/CLIENT.md
 * "Word files".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var zipXml = webui.zipXml;

  var MAX_CHARS = 2000000;
  // Skipped with everything in them: text deleted or moved away in tracked changes, the second copy of a text box or emoji, and
  // how to pronounce a text.
  var SKIPPED = ['del', 'moveFrom', 'Fallback', 'rt'];

  var OLD_FILE_TEXT = 'This is an old Word file (.doc). In your word processor, save it as .docx or plain text (UTF-8), then choose that file.';
  var PASSWORD_TEXT = 'This Word file is protected with a password. Remove the password in your word processor, then choose it again.';
  var NO_TEXT_TEXT = 'This Word file has no text.';
  var WORDS = {
    damaged: 'This Word file could not be read. It may be damaged. Save it again in your word processor.',
    tooLarge: 'This Word file has too much text. Copy the part you need instead.',
    noUnpack: 'This browser cannot open Word files. Update it, or save the document as plain text (UTF-8).'
  };

  // Collects the text of a document: add(text), breakLine(), startBlock() before a text box, and the tables, whose rows are
  // one line each. text() gives the whole.
  function createWriter() {
    var pieces = [];
    var charCount = 0;
    var isLineStart = true;
    var tableDepth = 0;         // a table in a cell is a part of the cell
    var cells = [];             // of the open row of the outer table
    var cell = [];              // the pieces of its open cell
    var hasPendingSpace = false;

    function push(list, piece) {
      charCount += piece.length;
      if (charCount > MAX_CHARS) {
        throw zipXml.refusal(WORDS.tooLarge);
      }
      list.push(piece);
    }

    function add(text) {
      if (tableDepth === 0) {
        push(pieces, text);
        isLineStart = false;
        return;
      }
      if (hasPendingSpace && cell.length > 0) {
        push(cell, ' ');
      }
      hasPendingSpace = false;
      push(cell, text);
    }

    function breakLine() {
      hasPendingSpace = true;
      if (tableDepth === 0) {
        push(pieces, '\n');
        isLineStart = true;
      }
    }

    return {
      add: add,
      breakLine: breakLine,
      addTab: function () {
        if (tableDepth === 0) {
          add('\t');
        } else {
          hasPendingSpace = true;
        }
      },
      startBlock: function () {
        if (tableDepth > 0 || !isLineStart) {
          breakLine();
        }
      },
      startTable: function () { tableDepth++; },
      endTable: function () { tableDepth--; },
      startCell: function () {
        hasPendingSpace = true;
        if (tableDepth === 1) {
          cell = [];
        }
      },
      endCell: function () {
        hasPendingSpace = true;
        if (tableDepth === 1) {
          cells.push(cell.join('').trim());
          charCount++;          // the tab behind it; the text is counted already
        }
      },
      // A row without a text, such as a deleted one, gives no line.
      endRow: function () {
        if (tableDepth === 1) {
          if (cells.some(Boolean)) {
            pieces.push(cells.join('\t'), '\n');
          }
          cells = [];
        }
      },
      // Keeps the tab of an empty first cell.
      text: function () {
        return pieces.join('').trimEnd().replace(/^\s*\n/, '').replace(/^[^\S\t]+/, '').replace(/\n{3,}/g, '\n\n');
      }
    };
  }

  // Promises the text of the bytes of a file; rejects with the sentence to show.
  async function read(bytes) {
    try {
      var oldKind = zipXml.oldContainerKind(bytes);
      if (oldKind) {
        throw zipXml.refusal(oldKind === 'password' ? PASSWORD_TEXT : OLD_FILE_TEXT);
      }
      var parts = zipXml.open(bytes, WORDS);
      var documentName = zipXml.nameByType(await parts.relationsOf(''), 'officeDocument');
      var writer = createWriter();
      var skippedDepth = 0;     // the open elements from a skipped one on
      var isText = false;
      var startActions = { noBreakHyphen: function () { writer.add('\u2011'); }, br: writer.breakLine, cr: writer.breakLine,
        ptab: writer.addTab, txbxContent: writer.startBlock, tbl: writer.startTable, tc: writer.startCell };
      var endActions = { p: writer.breakLine, tbl: writer.endTable, tc: writer.endCell, tr: writer.endRow };

      // An emoji of Word, whose copy as text is in the skipped Fallback.
      function addSymbol(attributes) {
        writer.add(String.fromCodePoint(parseInt(attributes.char, 16)).replace(/\u0000/g, ''));
      }

      function run(actions, name) {
        if (Object.prototype.hasOwnProperty.call(actions, name)) {
          actions[name]();
        }
      }

      await parts.scanPart(documentName, false, function (name, parent, attributesText) {
        zipXml.check(parent !== undefined || name === 'document');
        if (skippedDepth > 0 || SKIPPED.indexOf(name) >= 0) {
          skippedDepth++;
          return;
        }
        isText = name === 't' && parent === 'r';
        if (name === 'tab' && parent === 'r') {
          // The tab stops in "tabs" have this name too.
          writer.addTab();
        } else if (name === 'symEx') {
          addSymbol(zipXml.attributesOf(attributesText));
        }
        run(startActions, name);
      }, function (part) {
        if (isText && skippedDepth === 0) {
          // A line break here shows as a space. NUL is left out: the server takes none.
          writer.add(part.replace(/\r\n?|\n/g, ' ').replace(/\u0000/g, ''));
        }
      }, function (name) {
        isText = false;
        if (skippedDepth > 0) {
          skippedDepth--;
        } else {
          run(endActions, name);
        }
      });
      var text = writer.text();
      if (!text) {
        throw zipXml.refusal(NO_TEXT_TEXT);
      }
      return text;
    } catch (error) {
      throw zipXml.refusalOf(error, WORDS);
    }
  }

  webui.docxFile = { read: read, OLD_FILE_TEXT: OLD_FILE_TEXT };
})();
