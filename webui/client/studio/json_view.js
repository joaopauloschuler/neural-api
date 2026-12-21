// The score file shown with highlighting and line numbers (JSON), problems marked by line;
// json_edit.js makes it editable. lineOf finds the line a problem's place names.

const TOKEN = /("(?:[^"\\]|\\.)*"?)(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|\b(true|false|null)\b|([{}[\],:])/g;

function span(cls, text) {
  const el = document.createElement("span");
  el.className = cls;
  el.textContent = text;
  return el;
}

// One line of JSON as nodes: keys, strings, numbers, true / false / null, punctuation.
export function highlightLine(line) {
  const out = [];
  let last = 0;
  for (const m of line.matchAll(TOKEN)) {
    if (m.index > last) out.push(document.createTextNode(line.slice(last, m.index)));
    if (m[1] && m[2]) out.push(span("k", m[1]), span("p", m[2]));
    else if (m[1]) out.push(span("s", m[1]));
    else if (m[3]) out.push(span("n", m[3]));
    else if (m[4]) out.push(span("n", m[4]));
    else out.push(span("p", m[5]));
    last = m.index + m[0].length;
  }
  if (last < line.length) out.push(document.createTextNode(line.slice(last)));
  return out;
}

// The lines (1-based) of `text` that `before` did not have: what an edit changed.
export function changedLines(before, text) {
  if (!before) return new Set();
  const left = new Map();
  for (const line of before.split("\n")) left.set(line, (left.get(line) || 0) + 1);
  const out = new Set();
  text.split("\n").forEach((line, i) => {
    const n = left.get(line) || 0;
    if (n) left.set(line, n - 1);
    else if (line.trim()) out.add(i + 1);
  });
  return out;
}

// Show `text` in `pre`; `badLines` (1-based; a Map gives each line's message) are marked,
// `changed` lines flash and the first one is scrolled into view (the line a control just changed).
export function showJson(pre, text, badLines = new Set(), changed = new Set()) {
  const lines = text.split("\n"); // a last empty line too: the editor's caret can be there
  pre.replaceChildren(...lines.map((line, i) => {
    const el = document.createElement("span");
    el.className = `ln${badLines.has(i + 1) ? " bad" : ""}${changed.has(i + 1) ? " changed" : ""}`;
    if (badLines instanceof Map && badLines.get(i + 1)) el.title = badLines.get(i + 1);
    const parts = highlightLine(line);
    if (parts.length) el.append(...parts);
    else el.textContent = " ";
    return el;
  }));
  const first = pre.querySelector(".ln.changed");
  const panel = pre.closest(".panel");
  if (first && panel && panel.scrollHeight > panel.clientHeight) {
    // scroll the panel only (never the page, never sideways) so the changed line is in view
    const top = first.getBoundingClientRect().top - panel.getBoundingClientRect().top + panel.scrollTop;
    if (top < panel.scrollTop + 30 || top > panel.scrollTop + panel.clientHeight - 40) panel.scrollTop = Math.max(0, top - panel.clientHeight / 3);
  }
}

// ----- the line of a problem's place ------------------------------------------------------------

// Each value's path in `text` ("tracks.kick.steps", "sections[1].bars") with the line it starts on
// (an object's member: the line of its key). A text that stops reading gives the paths read so far.
function pathLines(text) {
  const lines = new Map();
  let pos = 0;
  let line = 1;
  const space = () => {
    while (pos < text.length && /\s/.test(text[pos])) {
      if (text[pos] === "\n") line++;
      pos++;
    }
  };
  const string = () => {
    let out = "";
    pos++;
    while (pos < text.length && text[pos] !== '"') {
      if (text[pos] === "\\") {
        const c = text[pos + 1];
        if (c === "u") {
          out += String.fromCharCode(parseInt(text.slice(pos + 2, pos + 6), 16));
          pos += 6;
          continue;
        }
        out += { n: "\n", t: "\t", r: "\r", b: "\b", f: "\f" }[c] ?? c;
        pos += 2;
        continue;
      }
      if (text[pos] === "\n") throw new Error("line end in a string");
      out += text[pos++];
    }
    if (pos >= text.length) throw new Error("unterminated string");
    pos++;
    return out;
  };
  const value = (path) => {
    space();
    const c = text[pos];
    if (c === "{") {
      pos++;
      space();
      if (text[pos] === "}") return pos++;
      for (;;) {
        space();
        if (text[pos] !== '"') throw new Error("a key expected");
        const keyLine = line;
        const key = string();
        const child = path ? `${path}.${key}` : key;
        if (!lines.has(child)) lines.set(child, keyLine);
        space();
        if (text[pos++] !== ":") throw new Error("':' expected");
        value(child);
        space();
        if (text[pos] === ",") pos++;
        else if (text[pos] === "}") return pos++;
        else throw new Error("',' or '}' expected");
      }
    }
    if (c === "[") {
      pos++;
      space();
      if (text[pos] === "]") return pos++;
      for (let i = 0; ; i++) {
        space();
        const child = `${path}[${i}]`;
        if (!lines.has(child)) lines.set(child, line);
        value(child);
        space();
        if (text[pos] === ",") pos++;
        else if (text[pos] === "]") return pos++;
        else throw new Error("',' or ']' expected");
      }
    }
    if (c === '"') return string();
    const m = /^(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)/.exec(text.slice(pos, pos + 400));
    if (!m) throw new Error("a value expected");
    pos += m[0].length;
    return null;
  };
  try {
    value("");
  } catch {
    // the paths read so far still give their lines
  }
  return lines;
}

const linesOf = { text: null, lines: null };

// The line (1-based) of `place` in the JSON `text`: "line 4, column 9" (a syntax error), or a
// path such as "tracks.kick.instrument" (its key's line; a path not written: its nearest parent
// that is); null when neither is found.
export function lineOf(text, place) {
  const at = /^line (\d+)/.exec(place || "");
  if (at) return Number(at[1]);
  if (!place || typeof text !== "string") return null;
  if (linesOf.text !== text) Object.assign(linesOf, { text, lines: pathLines(text) });
  // the whole place first (a key may hold spaces: "tracks.Lead Synth"), then the part before a
  // space ("tracks.kick.steps [mark]"); the longer path written wins
  let best = null;
  for (const head of [place, place.split(" ")[0]]) {
    const found = writtenPath(head);
    if (found && (!best || found.path.length > best.path.length)) best = found;
  }
  return best ? best.line : null;
}

// The longest written path of `head` (itself, else its nearest written parent): {path, line}.
function writtenPath(head) {
  const parts = [...head.matchAll(/\[(\d+)\]|([^.[\]]+)/g)].map((m) => (m[1] !== undefined ? `[${m[1]}]` : m[2]));
  for (let n = parts.length; n > 0; n--) {
    const path = parts.slice(0, n).reduce((a, p) => (p.startsWith("[") ? a + p : a ? `${a}.${p}` : p), "");
    if (linesOf.lines.has(path)) return { path, line: linesOf.lines.get(path) };
  }
  return null;
}
