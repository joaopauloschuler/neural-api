/*
 * zip-xml.js -- the parts of a ZIP file and the elements of its XML (webui.zipXml), read in the page without a library, for
 * xlsx-file.js and docx-file.js. The file is not trusted: nothing is unpacked past the limits below. See docs/CLIENT.md
 * "ZIP and XML".
 */
(function () {
  'use strict';

  var webui = window.webui;

  // Of unpacked bytes: one part of the file, and the counted parts with one that is not.
  var MAX_PART_BYTES = 64 * 1024 * 1024;
  var MAX_TOGETHER_BYTES = 100 * 1024 * 1024;
  var MAX_ATTRIBUTES_CHARS = 8192;
  // The page can react after so long.
  var MAX_BLOCK_MS = 40;
  var TAGS_PER_CLOCK = 500;

  // An error whose message is for the user; every other one means a damaged file.
  function refusal(text) {
    return Object.assign(new Error(text), { isRefusal: true });
  }

  // words: those of open.
  function refusalOf(error, words) {
    return error.isRefusal ? error : refusal(words.damaged);
  }

  // Throws the error of a damaged file.
  function check(isRight) {
    if (!isRight) {
      throw new Error('The file is damaged.');
    }
  }

  // 'old' or 'password' for the container of old Office files and of new ones with a password, else ''.
  function oldContainerKind(bytes) {
    if (new Uint8Array(bytes, 0, Math.min(8, bytes.byteLength)).join() !== '208,207,17,224,161,177,26,225') {
      return '';
    }
    return new window.TextDecoder('utf-16le').decode(bytes.slice(0, bytes.byteLength & ~1)).indexOf('EncryptedPackage') >= 0
      ? 'password' : 'old';
  }

  // ---------------------------------------------------------------- the ZIP file

  // A Map from the name of each part, in small letters, to {method, start, size (packed)}, by the central directory.
  function partsOf(bytes) {
    var view = new DataView(bytes);
    var endPos = view.byteLength - 22;
    while (endPos >= 0 && view.getUint32(endPos, true) !== 0x06054b50) {
      endPos--;
      // The comment behind it has at most 65,535 bytes.
      check(endPos >= view.byteLength - 22 - 65535);
    }
    var partCount = view.getUint16(endPos + 10, true);
    var entryPos = view.getUint32(endPos + 16, true);
    // Zip64 has these marks.
    check(partCount !== 0xffff && entryPos !== 0xffffffff);
    var parts = new Map();
    for (var partPos = 0; partPos < partCount; partPos++) {
      check(view.getUint32(entryPos, true) === 0x02014b50);
      var size = view.getUint32(entryPos + 20, true);
      var nameSize = view.getUint16(entryPos + 28, true);
      var headerPos = view.getUint32(entryPos + 42, true);
      var name = new window.TextDecoder().decode(new Uint8Array(bytes, entryPos + 46, nameSize));
      check(size !== 0xffffffff && headerPos !== 0xffffffff);
      parts.set(name.replace(/\\/g, '/').replace(/^\//, '').toLowerCase(),
        { method: view.getUint16(entryPos + 10, true), headerPos: headerPos, size: size });
      entryPos += 46 + nameSize + view.getUint16(entryPos + 30, true) + view.getUint16(entryPos + 32, true);
    }
    return parts;
  }

  // Resolves {text, byteCount} of a part; stops as soon as it has more than maxBytes, whatever size the file states.
  async function unpack(bytes, part, maxBytes, words) {
    check(part);
    var view = new DataView(bytes);
    check(view.getUint32(part.headerPos, true) === 0x04034b50);
    var start = part.headerPos + 30 + view.getUint16(part.headerPos + 26, true) + view.getUint16(part.headerPos + 28, true);
    var stream = new window.Blob([new Uint8Array(bytes, start, part.size)]).stream();
    check(part.method === 0 || part.method === 8);
    if (part.method === 8) {
      var unpacker;
      try {
        unpacker = new window.DecompressionStream('deflate-raw');
      } catch (missingError) {
        throw refusal(words.noUnpack);
      }
      stream = stream.pipeThrough(unpacker);
    }
    var reader = stream.getReader();
    var decoder = new window.TextDecoder('utf-8', { fatal: true });
    var texts = [];
    var byteCount = 0;
    for (;;) {
      var chunk = await reader.read();
      if (chunk.done) {
        break;
      }
      byteCount += chunk.value.length;
      if (byteCount > maxBytes) {
        reader.cancel().catch(function () {});
        throw refusal(words.tooLarge);
      }
      texts.push(decoder.decode(chunk.value, { stream: true }));
    }
    return { text: texts.join('') + decoder.decode(), byteCount: byteCount };
  }

  // ---------------------------------------------------------------- XML

  // Unlike a timer it is not slowed down while the user looks at another tab.
  function nextTask() {
    return new Promise(function (resolve) {
      var channel = new window.MessageChannel();
      channel.port1.onmessage = function () {
        channel.port1.close();
        resolve();
      };
      channel.port2.postMessage(null);
    });
  }

  var ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: '\'' };

  function plainText(text) {
    return text.indexOf('&') < 0 ? text : text.replace(/&([^;&]*);?/g, function (unused, name) {
      if (name[0] === '#') {
        return String.fromCodePoint(name[1] === 'x' ? parseInt(name.slice(2), 16) : Number(name.slice(1)));
      }
      check(Object.prototype.hasOwnProperty.call(ENTITIES, name));
      return ENTITIES[name];
    });
  }

  // The attributes of a tag by their names without prefix.
  function attributesOf(text) {
    check(text.length <= MAX_ATTRIBUTES_CHARS);
    var attributes = {};
    text.replace(/(?:^|\s)([^\s=]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g, function (unused, name, doubleQuoted, singleQuoted) {
      if (!/^xmlns(:|$)/.test(name)) {
        attributes[name.replace(/^.*:/, '')] = plainText(doubleQuoted === undefined ? singleQuoted : doubleQuoted);
      }
    });
    return attributes;
  }

  // The place of the ">" that ends the tag at tagPos; one in quotes does not.
  function tagEnd(text, tagPos) {
    var quote = 0;
    for (var charPos = tagPos; charPos < text.length; charPos++) {
      var code = text.charCodeAt(charPos);
      if (quote) {
        quote = code === quote ? 0 : quote;
      } else if (code === 62) {
        return charPos;
      } else if (code === 34 || code === 39) {
        quote = code;
      }
    }
    return check(false);
  }

  // Calls onStart(name, name of the parent, text for attributesOf), onText(text) and onEnd(name) for the elements of text, by
  // their names without prefix, because a strict file has other namespaces. Lets the page react now and then.
  async function scan(text, onStart, onText, onEnd) {
    var names = [];
    var pos = 0;
    var tagCount = 0;
    var blockStart = performance.now();

    function skipTo(mark) {
      var markPos = text.indexOf(mark, pos);
      check(markPos >= 0);
      pos = markPos + mark.length;
      return markPos;
    }

    for (var tagPos = text.indexOf('<'); tagPos >= 0; tagPos = text.indexOf('<', pos)) {
      if (tagPos > pos) {
        onText(plainText(text.slice(pos, tagPos)));
      }
      pos = tagPos;
      var second = text[tagPos + 1];
      if (second === '?') {
        skipTo('?>');
      } else if (second === '!') {
        if (text.startsWith('<!--', tagPos)) {
          skipTo('-->');
        } else {
          // Also refuses <!DOCTYPE, which could define entities.
          check(text.startsWith('<![CDATA[', tagPos));
          onText(text.slice(tagPos + 9, skipTo(']]>')));
        }
      } else {
        pos = tagEnd(text, tagPos) + 1;
        var tag = text.slice(tagPos + (second === '/' ? 2 : 1), pos - 1);
        var name = /^(?:[^\s:\/]*:)?([^\s:\/]+)/.exec(tag);
        check(name);
        if (second === '/') {
          check(names.pop() === name[1]);
          onEnd(name[1]);
        } else {
          onStart(name[1], names[names.length - 1], tag.slice(name[0].length));
          if (tag[tag.length - 1] === '/') {
            onEnd(name[1]);
          } else {
            names.push(name[1]);
          }
        }
      }
      if (++tagCount % TAGS_PER_CLOCK === 0 && performance.now() - blockStart > MAX_BLOCK_MS) {
        await nextTask();
        blockStart = performance.now();
      }
    }
    check(tagCount > 0 && names.length === 0);
  }

  function nothing() {}

  // ---------------------------------------------------------------- the file

  // {scanPart, relationsOf} of the bytes of a ZIP file. words: the sentences {damaged, tooLarge, noUnpack} of the program
  // that writes such files; other errors than tooLarge and noUnpack go through refusalOf.
  function open(bytes, words) {
    var parts = partsOf(bytes);
    var countedByteCount = 0;   // unpacked

    // Calls the handlers of scan for a part. isUncounted: its bytes do not count toward the limit for all parts.
    async function scanPart(name, isUncounted, onStart, onText, onEnd) {
      var part = await unpack(bytes, parts.get(name), Math.min(MAX_PART_BYTES, MAX_TOGETHER_BYTES - countedByteCount), words);
      countedByteCount += isUncounted ? 0 : part.byteCount;
      await scan(part.text, onStart, onText || nothing, onEnd || nothing);
    }

    // [{id, type, the last word of its address, name of the part}] of the parts that a part ('' for the file) uses.
    async function relationsOf(partName) {
      var relations = [];
      await scanPart(partName.replace(/[^\/]*$/, '_rels/$&.rels'), false, function (name, parent, text) {
        if (name === 'Relationship') {
          var attributes = attributesOf(text);
          if (attributes.TargetMode !== 'External') {
            relations.push({ id: attributes.Id, type: attributes.Type.replace(/^.*\//, ''),
              name: decodeURIComponent(new URL(attributes.Target, 'http://file/' + partName).pathname).slice(1).toLowerCase() });
          }
        }
      });
      return relations;
    }

    return { scanPart: scanPart, relationsOf: relationsOf };
  }

  // The part of that type in the answer of relationsOf; '' without one.
  function nameByType(relations, type) {
    return (relations.find(function (relation) { return relation.type === type; }) || { name: '' }).name;
  }

  webui.zipXml = { open: open, oldContainerKind: oldContainerKind, nameByType: nameByType, attributesOf: attributesOf, check: check,
    refusal: refusal, refusalOf: refusalOf, nextTask: nextTask };
})();
