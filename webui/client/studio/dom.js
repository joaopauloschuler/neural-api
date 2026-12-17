// The studio's markup without innerHTML of any text: html`<b>${text}</b>` gives a DocumentFragment
// built from the template's own markup (the page's code), and every ${value} goes in as a text node,
// as nodes (a Node, a fragment, an array of them), or as an attribute's text; a value is never read
// as markup. An attribute whose whole value is null or undefined is left out; false leaves it out
// too and true makes it present and empty, except for aria-* and data-*, which take "true" / "false".

const OPEN = "\uE000";
const CLOSE = "\uE001";
const MARK = new RegExp(`${OPEN}(\\d+)${CLOSE}`, "g");
const WHOLE = new RegExp(`^${OPEN}(\\d+)${CLOSE}$`);
const SLOT = /^h:(\d+)$/;

// Where the markup stands after `text`: in a tag, and in which quote.
function scan(text, at) {
  for (const c of text) {
    if (at.quote) {
      if (c === at.quote) at.quote = null;
    } else if (at.tag) {
      if (c === '"' || c === "'") at.quote = c;
      else if (c === ">") at.tag = false;
    } else if (c === "<") {
      at.tag = true;
    }
  }
}

function nodes(value, out) {
  if (value === null || value === undefined || value === false) return out;
  if (Array.isArray(value)) {
    for (const item of value) nodes(item, out);
  } else if (value instanceof Node) {
    out.push(value);
  } else {
    out.push(document.createTextNode(String(value)));
  }
  return out;
}

export function html(strings, ...values) {
  const at = { tag: false, quote: null };
  let markup = "";
  strings.forEach((part, i) => {
    scan(part, at);
    markup += part;
    if (i >= values.length) return;
    if (!at.tag) markup += `<!--h:${i}-->`;
    else if (at.quote) markup += `${OPEN}${i}${CLOSE}`;
    else if (/=\s*$/.test(part)) markup += `"${OPEN}${i}${CLOSE}"`;
    else throw new Error("html: a value inside a tag must be an attribute's value");
  });
  const template = document.createElement("template");
  template.innerHTML = markup; // the page's own markup only: the values are not in it
  const root = template.content;
  const slots = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_COMMENT);
  while (walker.nextNode()) if (SLOT.test(walker.currentNode.data)) slots.push(walker.currentNode);
  for (const slot of slots) slot.replaceWith(...nodes(values[Number(SLOT.exec(slot.data)[1])], []));
  for (const el of root.querySelectorAll("*")) {
    for (const attr of [...el.attributes]) {
      if (!attr.value.includes(OPEN)) continue;
      const whole = WHOLE.exec(attr.value);
      const value = whole ? values[Number(whole[1])] : null;
      const plain = attr.name.startsWith("aria-") || attr.name.startsWith("data-");
      if (whole && (value === null || value === undefined || (value === false && !plain))) el.removeAttribute(attr.name);
      else if (whole && !plain && value === true) el.setAttribute(attr.name, "");
      else el.setAttribute(attr.name, attr.value.replace(MARK, (m, k) => String(values[Number(k)] ?? "")));
    }
  }
  return root;
}
