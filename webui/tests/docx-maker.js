/*
 * docx-maker.js -- makes small Word files for the browser checks in this folder.
 */
'use strict';

const { zip, relations, HEAD } = require('./xlsx-maker.js');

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

module.exports = { WORD_TYPE, run, paragraph, lines, table, wordParts, word, oleFile };
