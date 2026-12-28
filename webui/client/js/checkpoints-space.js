// The dialog "Free up space" of the Models screen and the disk space warnings
// (webui.freeSpace): the files of downloaded models, ticked and deleted one after another.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var store = webui.checkpoints;
  var parts = webui.checkpointParts;
  var newMap = parts.newMap;

  var IN_USE_TEXT = 'This model is in use now, so it was not deleted.';
  var DOUBLE_CLICK_MS = 600;

  var rowById = newMap();      // entry id -> its row
  var rowSerial = 0;           // makes the ids that tie a row's label and texts to its checkbox
  var selectedIds = newMap();  // the ticked models; during a deletion those still to delete
  var failures = newMap();     // id -> why the last deletion left the model
  var run = null;              // {currentId, deletedIds, freedBytes} while models are being deleted
  var isOpen = false;
  var isAsking = false;        // the question above the footer shows
  var askedMs = 0;             // performance.now() when the question opened
  var isRouteLeft = false;     // the address changed while the dialog faded in
  var opener = null;
  var neededId = null;         // the model that needs the room, or null
  var freshStatesCount = 0;    // store.statesCount from which free_bytes counts the last deletion

  function dialogElement() {
    return byId('free-space-dialog');
  }

  // Files the user can delete here and download again.
  function isListed(entry) {
    return (entry.disk_state === 'on_disk' || entry.disk_state === 'partial') && entry.bytes_on_disk > 0 &&
      !entry.bundled && !entry.model_folder && !entry.external && !entry.added_by_user && !entry.trained_by_user;
  }

  function isBusy(entry) {
    return entry.state === 'downloading' || entry.state === 'loading';
  }

  // The listed entries, largest on disk first, then by name; never the model that needs the room.
  function listedEntries() {
    return store.entries.filter(function (entry) {
      return entry.id !== neededId && isListed(entry) && !(run && run.deletedIds[entry.id]);
    }).sort(function (entryA, entryB) {
      return entryB.bytes_on_disk - entryA.bytes_on_disk || entryA.name.localeCompare(entryB.name);
    });
  }

  function hasModels(exceptId) {
    return store.entries.some(function (entry) {
      return entry.id !== exceptId && isListed(entry);
    });
  }

  function selectedEntries() {
    return listedEntries().filter(function (entry) {
      return selectedIds[entry.id];
    });
  }

  function bytesOf(entries) {
    return entries.reduce(function (sum, entry) {
      return sum + entry.bytes_on_disk;
    }, 0);
  }

  // ---------------------------------------------------------------- texts

  function totalText(entries) {
    var bytes = bytesOf(entries);
    return entries.length === 0 ? 'Nothing selected'
      : entries.length + ' selected · frees ' + (bytes < parts.HALF_MB ? '' : 'up to ') + parts.diskBytesText(bytes);
  }

  // Whether the ticked entries make room for the model of the warning; '' without one,
  // when it downloads or is here, and while the free space is not known.
  function needText(entries) {
    var entry = neededId === null ? null : store.find(neededId);
    var freeBytes = store.reply ? store.reply.free_bytes : null;
    if (!entry || (entry.state !== 'missing' && entry.state !== 'partial') || typeof freeBytes !== 'number' ||
        run || store.statesCount < freshStatesCount) {
      return '';
    }
    var missingBytes = entry.size_bytes - entry.bytes_on_disk - freeBytes - bytesOf(entries);
    if (missingBytes > 0) {
      return parts.diskBytesText(missingBytes) + ' still missing for ' + entry.name + '.';
    }
    return 'Enough for ' + entry.name + '.' + (entries.length > 0 ? ''
      : ' Close this, then press ' + (entry.state === 'partial' ? 'Continue download.' : 'Download.'));
  }

  function questionText(entries) {
    var bytes = bytesOf(entries);
    var isOne = entries.length === 1;
    var loadedEntry = entries.filter(function (entry) {
      return entry.state === 'loaded';
    })[0];
    return 'Delete ' + (isOne ? entries[0].name : entries.length + ' models') + '? This frees ' +
      (bytes < parts.HALF_MB ? 'less than 1 MB' : 'up to ' + webui.formatBytes(bytes)) + ' of disk space. You can download ' +
      (isOne ? 'it' : 'them') + ' again later.' +
      (loadedEntry ? ' ' + loadedEntry.name + ' is in memory now; the program frees that memory first.' : '');
  }

  // " 2 were not deleted." for the summary, '' for none.
  function countText(count, what) {
    return count === 0 ? '' : ' ' + count + (count === 1 ? ' was ' : ' were ') + what + '.';
  }

  // names: every model of the run; goneCount: those without files at their turn (deleted elsewhere);
  // freedBytes: the sum of the server's freed_bytes.
  function summaryText(names, deletedCount, goneCount, freedBytes) {
    if (names.length === 1 && deletedCount === 0) {
      return names[0] + (goneCount === 1 ? ' was already deleted.' : ' was not deleted.');
    }
    return 'Deleted ' + (names.length === 1 ? names[0]
      : deletedCount < names.length ? deletedCount + ' of ' + names.length + ' models' : names.length + ' models') + '.' +
      (freedBytes <= 0 ? '' : freedBytes < parts.HALF_MB ? ' Less than 1 MB freed.' : ' ' + webui.formatBytes(freedBytes) + ' freed.') +
      countText(goneCount, 'already deleted') + countText(names.length - deletedCount - goneCount, 'not deleted');
  }

  function detailText(entry) {
    var texts = [parts.SCREEN_TITLE_OF_TASK[entry.task], parts.diskBytesText(entry.bytes_on_disk)];
    if (isBusy(entry)) {
      texts.push(store.stateText(entry));
    } else if (entry.disk_state === 'partial') {
      texts.push('Partly downloaded');
    }
    if (entry.state === 'loaded') {
      texts.push('in memory now');
    }
    if (store.recent(entry.task).indexOf(entry.id) >= 0) {
      texts.push('used recently in this browser');
    }
    return texts.join(' · ');
  }

  // ---------------------------------------------------------------- rendering

  function createRow(id) {
    var row = webui.cloneTemplate('tpl-free-space-row');
    var checkbox = row.querySelector('input');
    rowSerial += 1;
    row.setAttribute('data-checkpoint-id', id);
    checkbox.id = 'free-space-check-' + rowSerial;
    webui.field(row, 'name').htmlFor = checkbox.id;
    checkbox.setAttribute('aria-describedby', ['detail', 'note', 'error'].map(function (name) {
      var element = webui.field(row, name);
      element.id = 'free-space-' + name + '-' + rowSerial;
      return element.id;
    }).join(' '));
    checkbox.addEventListener('change', function () {
      if (checkbox.checked) {
        selectedIds[id] = true;
      } else {
        delete selectedIds[id];
      }
      render();
    });
    return row;
  }

  function rowOf(entry) {
    var row = rowById[entry.id] || (rowById[entry.id] = createRow(entry.id));
    var checkbox = row.querySelector('input');
    checkbox.checked = Boolean(selectedIds[entry.id]);
    checkbox.disabled = isAsking || run !== null || isBusy(entry);
    webui.fillFields(row, {
      name: entry.name,
      detail: detailText(entry),
      note: run && run.currentId === entry.id ? store.notes[entry.id] || 'Deleting…' : '',
      error: failures[entry.id] || ''
    });
    return row;
  }

  // Outside a deletion a model that left the list, downloads or loads loses its tick.
  function dropLostTicks() {
    Object.keys(selectedIds).forEach(function (id) {
      var entry = store.find(id);
      if (!entry || !isListed(entry) || isBusy(entry)) {
        delete selectedIds[id];
      }
    });
  }

  function render() {
    if (!isOpen) {
      return;
    }
    var focused = document.activeElement;
    if (!run) {
      dropLostTicks();
    }
    var selected = selectedEntries();
    isAsking = isAsking && selected.length > 0;
    var entries = listedEntries();
    webui.placeRows(byId('free-space-list'), entries.map(rowOf));
    byId('free-space-empty').hidden = entries.length > 0;
    // Both lines are one live region, which stays quiet while the ticks of a deletion go.
    if (!run) {
      webui.setTextIfChanged(byId('free-space-total'), totalText(selected));
    }
    webui.setTextIfChanged(byId('free-space-need'), needText(selected));
    byId('free-space-need').hidden = byId('free-space-need').textContent === '';
    byId('free-space-delete').disabled = selected.length === 0 || isAsking || run !== null;
    byId('free-space-question').hidden = !isAsking;
    if (isAsking) {
      webui.setTextIfChanged(byId('free-space-question-text'), questionText(selected));
      byId('free-space-confirm').textContent = selected.length === 1 ? 'Delete model' : 'Delete ' + selected.length + ' models';
    }
    keepFocus(focused);
  }

  // A moved row drops the focus: it goes back there, or to the dialog when that element went or waits.
  function keepFocus(focused) {
    if (!dialogElement().contains(focused)) {
      return;
    }
    if (document.activeElement !== focused) {
      focused.focus();
    }
    if (document.activeElement !== focused || focused.matches(':disabled') || focused.closest('[hidden]')) {
      dialogElement().focus();
    }
  }

  // ---------------------------------------------------------------- question and deletion

  function ask() {
    isAsking = true;
    askedMs = performance.now();
    render();
    if (isAsking) {
      byId('free-space-keep').focus();
    }
  }

  function keep() {
    isAsking = false;
    render();
    byId('free-space-delete').focus();
  }

  // Resolves 'deleted', 'gone' (no files are left) or 'failed' (its reason is then in failures).
  // A fetch on its way ends first: with a new catalogue every entry is without files until then.
  async function deleteOne(id) {
    await Promise.resolve(store.fetchPromise).catch(function () {});
    var entry = store.find(id);
    if (!entry || !isListed(entry)) {
      return 'gone';
    }
    if (isBusy(entry)) {
      failures[id] = IN_USE_TEXT;
      return 'failed';
    }
    try {
      run.freedBytes += (await store.deleteFiles(id)).freed_bytes;
      run.deletedIds[id] = true;
      return 'deleted';
    } catch (error) {
      failures[id] = error.message;
      return 'failed';
    }
  }

  // The question opens under the pointer, so the second click of a double-click on Delete is no answer.
  function confirmDeletion() {
    if (isAsking && performance.now() - askedMs >= DOUBLE_CLICK_MS) {
      deleteSelected();
    }
  }

  // Deletes the ticked models one after another, the one in memory last, then gives one summary.
  async function deleteSelected() {
    var pending = selectedEntries();
    if (run || pending.length === 0) {
      return;
    }
    var names = pending.map(function (entry) {
      return entry.name;
    });
    var pendingIds = pending.filter(function (entry) {
      return entry.state !== 'loaded';
    }).concat(pending.filter(function (entry) {
      return entry.state === 'loaded';
    })).map(function (entry) {
      return entry.id;
    });
    var counts = { deleted: 0, gone: 0, failed: 0 };
    run = { currentId: null, deletedIds: newMap(), freedBytes: 0 };
    failures = newMap();
    isAsking = false;
    webui.setTextIfChanged(byId('free-space-status'), '');
    for (var idPos = 0; idPos < pendingIds.length; idPos += 1) {
      run.currentId = pendingIds[idPos];
      render();
      counts[await deleteOne(run.currentId)] += 1;
      delete selectedIds[run.currentId];
    }
    var summary = summaryText(names, counts.deleted, counts.gone, run.freedBytes);
    run = null;
    finish(summary);
  }

  // A fetch on its way may have read the free space before the last deletion.
  function finish(summary) {
    freshStatesCount = store.statesCount + (store.fetchPromise ? 2 : 1);
    render();
    if (isOpen) {
      byId('free-space-status').textContent = summary;
      (byId('free-space-list').querySelector('input:not(:disabled)') || byId('free-space-close')).focus();
    } else {
      webui.announce(summary);
    }
    webui.refreshSystem().catch(function () {});
    store.fetch().catch(function () {});
  }

  // ---------------------------------------------------------------- dialog

  // entry: the model that needs the room, or null; openerButton gets the focus back.
  // Bootstrap shows nothing while the dialog still fades out.
  function open(entry, openerButton) {
    if (dialogElement().style.display === 'block') {
      return;
    }
    opener = openerButton;
    neededId = entry ? entry.id : null;
    isOpen = true;
    isRouteLeft = false;
    render();
    window.bootstrap.Modal.getOrCreateInstance(dialogElement()).show();
  }

  // What the user has read goes with the dialog; a running deletion keeps its state.
  function onHide() {
    isOpen = false;
    isAsking = false;
    if (!run) {
      selectedIds = newMap();
      failures = newMap();
    }
  }

  // The focus goes to the opener, else to the Download button beside it or the heading of the
  // shown screen, unless it is elsewhere already.
  function onHidden() {
    byId('free-space-status').textContent = '';
    var focused = document.activeElement;
    if (focused && focused !== document.body && !dialogElement().contains(focused)) {
      return;
    }
    if (opener.offsetParent !== null) {
      opener.focus();
    } else {
      parts.focusDownload(opener.closest('[data-checkpoint-id]'));
    }
  }

  function start() {
    var dialog = dialogElement();
    byId('checkpoints-free-space').addEventListener('click', function (event) {
      open(null, event.currentTarget);
    });
    // The buttons at the disk space warnings of the panels and size items.
    document.addEventListener('click', function (event) {
      var button = event.target.closest('[data-action="free-space"]');
      if (button) {
        open(store.find(button.closest('[data-checkpoint-id]').getAttribute('data-checkpoint-id')), button);
      }
    });
    byId('free-space-delete').addEventListener('click', ask);
    byId('free-space-keep').addEventListener('click', keep);
    byId('free-space-confirm').addEventListener('click', confirmDeletion);
    // Before Bootstrap, which closes the dialog on Escape.
    dialog.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && isAsking) {
        event.preventDefault();
        event.stopImmediatePropagation();
        keep();
      }
    }, true);
    dialog.addEventListener('hide.bs.modal', onHide);
    dialog.addEventListener('hidden.bs.modal', onHidden);
    // Bootstrap ignores hide() while the dialog still fades in.
    dialog.addEventListener('shown.bs.modal', function () {
      if (isRouteLeft) {
        window.bootstrap.Modal.getInstance(dialog).hide();
      }
    });
    document.addEventListener('webui:route', function () {
      if (isOpen) {
        isRouteLeft = true;
        window.bootstrap.Modal.getInstance(dialog).hide();
      }
    });
    store.subscribe(render);
  }

  webui.freeSpace = { open: open, hasModels: hasModels };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
