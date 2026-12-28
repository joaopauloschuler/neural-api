/*
 * csv-names.js -- checks the column names of webui.csvTable.create against a plain implementation of their rules, the
 * columns that webui.textList.readFile counts, and the time for a very wide table. Run: node webui/tests/csv-names.js
 */
'use strict';

const fs = require('fs');
const path = require('path');
const assert = require('assert');

global.window = { webui: { byId: () => null }, TextDecoder: TextDecoder };
['csv-file.js', 'text-list.js', 'csv-table.js'].forEach((name) => {
  (0, eval)(fs.readFileSync(path.join(__dirname, '../client/js', name), 'utf8'));
});
const { csvTable, textList } = window.webui;

const WIDE = 16384;
const MAX_WIDE_MS = 1000;
const BAD_NAME_CHARS = /[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]+/g;

// The rules without any short cut: slow for many columns.
function plainUniqueName(name, taken) {
  let unique = name;
  for (let number = 2; taken.has(unique); number++) {
    unique = Array.from(name).slice(0, 192).join('') + ' (' + number + ')';
  }
  return unique;
}

function plainNames(cells) {
  const taken = new Set();
  const names = cells.map((cell) => Array.from(cell.trim().replace(BAD_NAME_CHARS, ' ').trim()).slice(0, 200).join('').trim());
  return names.map((name, columnPos) => {
    const isRepeated = !name || names.indexOf(name) < columnPos;
    const unique = plainUniqueName(name || 'Column ' + (columnPos + 1), isRepeated ? new Set([...names, ...taken]) : taken);
    taken.add(unique);
    return unique;
  });
}

function tableOf(cells, rowCount) {
  const rows = [cells].concat(Array.from({ length: rowCount }, () => cells.map(() => '1')));
  return csvTable.create({ rows: rows, columnCount: cells.length, skippedLineCount: 0 }, true);
}

function checkNames(what, cells) {
  assert.deepStrictEqual(tableOf(cells, 1).names, plainNames(cells), what);
}

const long = 'x'.repeat(200);
const emoji = '\u{1F600}';
const cases = {
  distinct: ['Id', 'Age', 'City'],
  empty: ['', 'Age', ' ', ''],
  'empty beside its own replacement': ['', 'Column 1', 'Column 1', 'Column 5', ''],
  repeated: ['Price', 'Price', 'price', 'Price', 'Price'],
  '"Price (2)" last': ['Price', 'Price', 'Price', 'Price (2)'],
  '"Price (2)" first': ['Price (2)', 'Price', 'Price', 'Price (2)', 'Price (2)'],
  '200 characters': [long, long, long + 'y', long.slice(0, 192) + ' (2)', long.slice(0, 199) + 'z', long.slice(0, 199) + 'z'],
  emoji: [emoji, emoji, emoji.repeat(200), emoji.repeat(201), emoji.repeat(200)],
  'control characters': ['A\u0000B', 'A B', '\u0007', '\u202eA\u0001\u0002B', 'A\nB'],
  'names of an object': ['constructor', '__proto__', '__proto__', 'constructor']
};
Object.keys(cases).forEach((what) => checkNames(what, cases[what]));

// Random headers of a few names that get in the way of each other.
const parts = ['', 'A', 'A (2)', 'A (3)', 'A (2) (2)', 'Column 2', 'Column 4', 'Column 4 (2)', long, long + 'y', long.slice(0, 192) + ' (2)', emoji];
let seed = 1;
for (let round = 0; round < 3000; round++) {
  const cells = Array.from({ length: 1 + round % 14 }, () => {
    seed = (seed * 48271) % 2147483647;
    return parts[seed % parts.length];
  });
  checkNames(JSON.stringify(cells), cells);
}
['Predicted', long].forEach((name) => {
  const taken = new Set([name, plainUniqueName(name, new Set([name]))]);
  assert.strictEqual(csvTable.uniqueName(name, taken), plainUniqueName(name, taken), 'uniqueName without a map');
});
console.log('names: OK');

const wideNames = { equal: () => 'Price', 'equal, 200 characters': () => long, empty: () => '', distinct: (unused, pos) => 'C' + pos };
Object.keys(wideNames).forEach((what) => {
  const cells = Array.from({ length: WIDE }, wideNames[what]);
  const start = performance.now();
  const names = tableOf(cells, 20).names;
  const ms = performance.now() - start;
  console.log(WIDE + ' columns, ' + what + ': ' + Math.round(ms) + ' ms');
  assert.strictEqual(new Set(names).size, WIDE, what);
  assert(ms < MAX_WIDE_MS, what + ' took ' + ms + ' ms');
});

async function columnCountOf(text, name) {
  return (await textList.readFile(new File([text], name || 'a.csv'))).columnCount;
}

(async () => {
  assert.strictEqual(await columnCountOf('a,b,,\n1,2,, \n'), 2, 'empty columns at the end');
  assert.strictEqual(await columnCountOf('a,b,c\n1,2,\n'), 3, 'a column with only a name');
  assert.strictEqual(await columnCountOf('a,b\n1,2,,3,\n'), 4, 'a longer row');
  assert.strictEqual(await columnCountOf('a,,b\n1,,2\n'), 3, 'an empty column in the middle');
  assert.strictEqual(await columnCountOf(',,\n,,\n'), 1, 'only empty cells');
  assert.strictEqual(await columnCountOf('a,b,c', 'a.txt'), 1, 'a text file');
  assert.strictEqual(await columnCountOf('1,'.repeat(WIDE) + ','.repeat(100)), WIDE, 'the most columns');
  await assert.rejects(columnCountOf('1,'.repeat(20000)),
    { message: 'This file has 20,000 columns; up to 16,384 can be read. Remove some in the file.' });
  console.log('column count: OK');
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
