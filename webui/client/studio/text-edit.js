// A text of the score edited in place: a track row's steps or the chords. Enter or leaving the field
// saves it, Esc discards it. Text that was not saved is kept by the caller, which opens with it again.

// The first problem of an {ok: false} answer as a sentence.
export function problemText(r) {
  const p = r.problems[0];
  return `${p.where ? p.where + ": " : ""}${p.message}`;
}

// Whether the open field holds text not saved yet. `defaultValue` is the text as opened, last saved or kept.
export const isTextTyped = (input) => input.value.trim() !== input.defaultValue.trim();

// Edit in `input`, already on the page. Returns {discard}. The calls of `edit`:
//   saved()          the score's text; null once its place is gone
//   kept()           the text kept after a failed save as {text, problem}, or null
//   keep(text, r)    keep it with the answer `r` that says why
//   forget()         drop the kept text; whether there was one
//   showForgotten()  redraw what else shows the kept text (optional)
//   mistake(text)    the {ok: false} answer for text that needs no request to refuse it (optional)
//   check(text)      try it without saving
//   save(text, beforeShow)  save it as ctx.commit does
//   isSaving()       whether another control saves the same value (optional)
//   showProblem(r)   show the answer of a check or a failed save
//   close()          put the field away and redraw
export function editText(ctx, input, edit) {
  const listening = new AbortController();
  const on = (type, listener) => input.addEventListener(type, listener, { signal: listening.signal });
  const opened = edit.kept();
  input.defaultValue = input.value = opened?.text ?? edit.saved();
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
  if (opened) edit.showProblem(opened.problem);

  let timer = 0;
  let checkCount = 0; // a check's answer shows only while it is the latest
  const dropCheck = () => {
    clearTimeout(timer);
    return ++checkCount;
  };
  on("input", () => {
    const id = dropCheck();
    timer = setTimeout(async () => {
      const r = await edit.check(input.value.trim());
      if (id === checkCount) edit.showProblem(r);
    }, 250);
  });

  let isClosed = false;
  const close = () => {
    isClosed = true;
    dropCheck();
    listening.abort();
    edit.close();
  };
  const discard = () => {
    if (edit.forget()) edit.showForgotten?.();
    if (!isClosed) close();
  };
  let isKept = Boolean(opened); // whether this field's text was kept and not saved since
  const keep = (text, r) => {
    isKept = true;
    edit.keep(text, r);
    input.defaultValue = text;
    edit.showProblem(r);
    if (document.activeElement !== input) close();
  };

  let saving = null; // {text}: the last save under way
  const save = async (isEnter) => {
    const text = input.value.trim();
    if (saving?.text === text) return; // its end closes the field
    if (!saving) {
      const savedText = edit.saved();
      if (savedText === null) return close();
      if (text === savedText.trim()) return discard();
      if (!isTextTyped(input) && !(isEnter && edit.kept())) return close();
    }
    dropCheck();
    const mistake = edit.mistake?.(text);
    if (mistake) return keep(text, mistake);
    const kept = edit.kept();
    const isLatest = () => edit.kept() === kept; // false: another control kept newer text or dropped this one
    const forget = () => {
      if (!isLatest()) return false;
      isKept = false;
      return edit.forget();
    };
    const mine = saving = { text };
    const r = await edit.save(text, forget);
    if (saving !== mine) return;
    saving = null;
    if (isClosed) return;
    if (r.ok) {
      if (forget()) edit.showForgotten?.();
      input.defaultValue = text;
    }
    if (input.value.trim() !== text) return; // typed during the save: Enter or leaving saves it
    if (r.ok || r.stale || edit.saved() === null || !isLatest() || edit.isSaving?.()) return close();
    keep(text, r);
  };
  on("keydown", (e) => {
    if (e.isComposing) return;
    if (e.key === "Enter") {
      e.preventDefault();
      save(true);
    } else if (e.key === "Escape") {
      e.preventDefault();
      discard();
    }
  });
  // Switching windows also blurs the field, but it stays the active element.
  on("blur", () => ctx.delayEdit(input, 120, () => {
    if (isClosed || document.activeElement === input) return;
    if (isKept && !edit.kept()) close(); // Revert elsewhere discards this text too
    else save(false);
  }));
  return { discard };
}
