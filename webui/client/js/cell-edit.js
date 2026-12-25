/*
 * cell-edit.js -- the cells of a table the user can correct (webui.cellEdit): each is a button that opens a field in its
 * place, with Save, Cancel and "Restore the model's answer". Used by kept-table.js. See docs/CLIENT.md "Kept tables".
 */
(function () {
  'use strict';

  var webui = window.webui;

  var MAX_TEXT_CHARS = 2000; // csWebUISavedTableCellMaxChars
  // Without thousands separators.
  var NUMBER_PATTERN = /^[+-]?(\d+([.,]\d*)?|[.,]\d+)(e[+-]?\d+)?$/i;
  // 1,234 is 1234 for some people and 1.234 for others, so the user is asked.
  var UNCLEAR_COMMA_PATTERN = /^[+-]?[1-9]\d{0,2},\d{3}$/;

  // The content of a cell the user can press; columnPos is its place among the columns that can be corrected.
  function createButton(text, columnPos, isCorrected) {
    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'cell-button';
    button.dataset.column = columnPos;
    button.title = 'Correct this';
    button.tabIndex = -1;
    button.textContent = text;
    if (isCorrected) {
      var marker = document.createElement('span');
      marker.className = 'cell-corrected';
      marker.textContent = 'Corrected';
      button.append(' ', marker);
    }
    return button;
  }

  function shownNumber(value) {
    return value === null ? '' : numberText(value);
  }

  // A number as people write it: 0.0000001 and not 1e-7.
  function numberText(value) {
    var text = String(value);
    return text.indexOf('e') < 0 ? text : value.toLocaleString('en-US', { useGrouping: false, maximumFractionDigits: 20 });
  }

  // {value} of what the user typed, or {problem}.
  function typedValue(type, typed) {
    // A pasted tab is a space, as in a corrected transcript.
    var text = typed.replace(/[\x00-\x1f\x7f]+/g, ' ').trim();
    if (!text) {
      return { value: null };
    }
    if (type === 'number') {
      text = text.replace('\u2212', '-');
      if (UNCLEAR_COMMA_PATTERN.test(text)) {
        return { problem: 'Does ' + text + ' mean ' + text.replace(',', '') + ' or ' + text.replace(',', '.') + '? Type it that way.' };
      }
      var number = NUMBER_PATTERN.test(text) ? Number(text.replace(',', '.')) : NaN;
      return isFinite(number) ? { value: number } : { problem: 'Type a number such as 1234.5, without spaces or units.' };
    }
    return webui.textList.charCount(text) > MAX_TEXT_CHARS
      ? { problem: 'This is longer than ' + MAX_TEXT_CHARS.toLocaleString('en-US') + ' characters. Shorten it.' } : { value: text };
  }

  // table: the element with the rows, each a tr with data-row that has createButton cells. options:
  // cell(row, column), null when it cannot be corrected now, else {name, type ('text', 'number' or 'choice'), choices
  // ([{text, value}]), value, isCorrected, modelText, canConfirm: Save sends an unchanged value too};
  // send(place, change), change being {value} or {restore: true}: promises the sentence to announce once the table has
  // the change; '' when the table was drawn again instead.
  function create(table, options) {
    var edit = null; // {place, cell, button, form, control, errorLine, initial, isSending}

    function buttonAt(place) {
      return table.querySelector('tr[data-row="' + place.row + '"] button[data-column="' + place.column + '"]');
    }

    function placeOf(button) {
      return { row: Number(button.closest('tr').dataset.row), column: Number(button.dataset.column) };
    }

    // One cell is in the Tab order; the arrow keys go to the others.
    function setTabStop(button) {
      table.querySelectorAll('button[data-column][tabindex="0"]').forEach(function (other) {
        other.tabIndex = -1;
      });
      if (button) {
        button.tabIndex = 0;
      }
    }

    function isVisible(button) {
      return button.getClientRects().length > 0;
    }

    // After rows came, went or were hidden.
    function updateTabStop() {
      var stop = table.querySelector('button[data-column][tabindex="0"]');
      if (!stop || !isVisible(stop)) {
        setTabStop(Array.from(table.querySelectorAll('button[data-column]')).find(isVisible));
      }
    }

    function focusCell(place) {
      var button = buttonAt(place);
      if (button) {
        setTabStop(button);
        button.focus();
      }
    }

    function isChanged() {
      return edit !== null && edit.control.value !== edit.initial;
    }

    function askToFinish() {
      showError('Save or cancel this correction first.');
      edit.control.focus();
    }

    function showError(text) {
      edit.control.setAttribute('aria-invalid', String(text !== ''));
      edit.control.classList.toggle('is-invalid', text !== '');
      webui.setAlertText(edit.errorLine, text);
    }

    function createControl(cell) {
      var control = document.createElement(cell.type === 'choice' ? 'select' : 'input');
      control.className = cell.type === 'choice' ? 'form-select form-select-sm' : 'form-control form-control-sm';
      control.autocomplete = 'off';
      if (cell.type === 'choice') {
        cell.choices.forEach(function (choice, choicePos) {
          control.append(new Option(choice.text, choicePos, false, choice.value === cell.value));
        });
      } else {
        control.type = 'text';
        control.inputMode = cell.type === 'number' ? 'decimal' : 'text';
        control.value = cell.type === 'number' ? shownNumber(cell.value) : cell.value || '';
      }
      return control;
    }

    function readControl() {
      if (edit.cell.type !== 'choice') {
        return typedValue(edit.cell.type, edit.control.value);
      }
      var value = edit.cell.choices[edit.control.selectedIndex].value;
      return value === undefined ? { problem: 'Choose one first.' } : { value: value };
    }

    function close() {
      var place = edit.place;
      edit.form.remove();
      edit.button.hidden = false;
      edit = null;
      return place;
    }

    function send(change) {
      var sent = edit;
      if (sent.isSending) {
        return;
      }
      sent.isSending = true;
      showError('');
      options.send(sent.place, change).then(function (doneText) {
        if (edit === sent) {
          // The row has new elements; a user who went on elsewhere stays there.
          var isFocusFree = document.activeElement === document.body || sent.form.contains(document.activeElement);
          edit = null;
          if (isFocusFree) {
            focusCell(sent.place);
          }
          updateTabStop();
        }
        if (doneText) {
          webui.announce(doneText);
        }
      }, function (error) {
        sent.isSending = false;
        if (edit === sent) {
          showError(error.message);
          sent.control.focus();
        } else {
          webui.announce(error.message);
        }
      });
    }

    function save() {
      var read = readControl();
      if (read.problem) {
        showError(read.problem);
        edit.control.focus();
      } else if (!isChanged() && !edit.cell.canConfirm) {
        focusCell(close());
      } else {
        send({ value: read.value });
      }
    }

    function cancel() {
      if (!edit.isSending) {
        focusCell(close());
      }
    }

    function open(button) {
      if (edit) {
        if (edit.isSending) {
          return;
        }
        if (isChanged()) {
          askToFinish();
          return;
        }
        close();
      }
      var place = placeOf(button);
      var cell = options.cell(place.row, place.column);
      if (!cell) {
        return;
      }
      var form = webui.cloneTemplate('tpl-cell-edit');
      var control = createControl(cell);
      var part = function (name) { return form.querySelector('[data-part="' + name + '"]'); };
      control.setAttribute('aria-label', cell.name + ', text ' + (place.row + 1));
      form.prepend(control);
      part('model-answer').hidden = part('restore').hidden = !cell.isCorrected;
      part('model-answer').textContent = "The model's answer: " + cell.modelText;
      part('cancel').addEventListener('click', cancel);
      part('restore').addEventListener('click', function () {
        send({ restore: true });
      });
      form.addEventListener('submit', function (event) {
        event.preventDefault();
        save();
      });
      form.addEventListener('keydown', function (event) {
        if (event.isComposing) {
          return;
        }
        if (event.key === 'Escape') {
          event.preventDefault();
          event.stopPropagation();
          cancel();
        } else if (event.key === 'Enter' && event.target === control) {
          event.preventDefault();
          save();
        }
      });
      edit = { place: place, cell: cell, button: button, form: form, control: control, errorLine: part('error'),
        initial: control.value, isSending: false };
      setTabStop(button);
      button.hidden = true;
      button.after(form);
      control.focus();
      if (control.select) {
        control.select();
      }
      // The buttons too, in a table that scrolls sideways.
      form.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }

    // The cell the key goes to from button; null when there is none.
    function neighbour(button, key) {
      var row = button.closest('tr');
      var isBack = key === 'ArrowUp' || key === 'ArrowLeft';
      if (key === 'ArrowLeft' || key === 'ArrowRight') {
        return row.querySelector('button[data-column="' + (Number(button.dataset.column) + (isBack ? -1 : 1)) + '"]');
      }
      do {
        row = isBack ? row.previousElementSibling : row.nextElementSibling;
      } while (row && !row.getClientRects().length);
      return row && row.querySelector('button[data-column="' + button.dataset.column + '"]');
    }

    table.addEventListener('click', function (event) {
      var button = event.target.closest('button[data-column]');
      if (button) {
        open(button);
      }
    });
    table.addEventListener('keydown', function (event) {
      var button = event.target.closest('button[data-column]');
      if (!button || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
          ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].indexOf(event.key) < 0) {
        return;
      }
      event.preventDefault();
      var next = neighbour(button, event.key);
      if (next && isVisible(next)) {
        setTabStop(next);
        next.focus();
      }
    });

    return {
      isEditing: function () {
        return edit !== null;
      },
      isChanged: isChanged,
      // A changed field that is not on its way to the server: it would be lost.
      hasUnsentChange: function () {
        return isChanged() && !edit.isSending;
      },
      askToFinish: askToFinish,
      // Before all rows are drawn again: the cell that then gets the focus back, null when it was elsewhere.
      leave: function () {
        var focused = document.activeElement;
        var button = table.contains(focused) ? focused.closest('button[data-column]') : null;
        var place = edit && (edit.form.contains(focused) || focused === document.body) ? edit.place
          : button ? placeOf(button) : null;
        edit = null;
        return place;
      },
      focusCell: focusCell,
      updateTabStop: updateTabStop
    };
  }

  webui.cellEdit = { create: create, createButton: createButton, numberText: numberText };
})();
