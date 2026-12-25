// The Models screen: one searchable list of model groups (a group is one model in
// several sizes; each size is a catalogue entry), its filters and the detail pane.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var store = webui.checkpoints;
  var parts = webui.checkpointParts;

  var GB = webui.GB;
  var newMap = parts.newMap;
  var ROWS_PER_STEP = 50;
  var SEARCH_DELAY_MS = 150;
  var FILTERS_KEY = 'webui.models.filters.v1';
  // Download size filter: [from, below) in bytes.
  var SIZE_RANGES = { any: [0, Infinity], under1: [0, GB], '1to5': [GB, 5 * GB], '5to20': [5 * GB, 20 * GB], over20: [20 * GB, Infinity] };
  // Licence filter: the licence_kind values each choice keeps (null: none given).
  var LICENCE_KINDS = { any: null, open: ['open'], restricted: ['non-commercial', 'research'], other: ['other', null] };
  var SORTS = ['recommended', 'name', 'size'];
  var DESIGN_ENTRY_STATE = {
    missing: 'not-downloaded',
    partial: 'partial',
    downloading: 'downloading',
    on_disk: 'on-disk',
    loading: 'loading',
    loaded: 'loaded'
  };
  var OPEN_LICENCE_TEXT = 'Licence: free for any use.';
  var BUNDLED_TEXT = 'Part of the program';
  var TRAINED_TEXT = 'Saved on the server';

  // What the user chose; all but task and search stay in localStorage.
  var filters = { task: 'all', search: '', downloadedOnly: false, fits: true, maker: '', size: 'any', licence: 'any', sort: 'recommended' };
  var SAVED_FILTERS = ['downloadedOnly', 'fits', 'maker', 'size', 'licence', 'sort'];

  var index = null;          // the groups of one catalogue version, see buildIndex
  var results = null;        // the last computeResults
  var shownRowCount = ROWS_PER_STEP;
  var rowsByBlock = { all: newMap(), local: newMap() };   // group key -> row element
  var rowSerial = 0;         // makes the ids of the row parts its name is read from
  var openGroupKey = null;
  var openRouteId = null;    // the entry id the pane's hash names
  var paneOpener = null;     // the row button that opened the pane
  var pendingOpener = null;  // the row button whose hash is on its way to open the pane
  var pressedButton = null;  // the pane's action button last pressed, until its result shows
  var listScrollTop = 0;     // the list's scroll position while a narrow pane covers it
  var variantItems = newMap(); // entry id -> its item in the pane
  var pendingRouteId = null; // the entry #checkpoints/<task>/<id> asks for, until it can open
  var routeCheck = null;
  var searchTimer = null;
  var shownTotalRamBytes;
  // Download job id -> entry id of downloads started on the Models screen.
  var modelsScreenDownloads = newMap();

  function screen() {
    return byId('screen-checkpoints');
  }

  function isWide() {
    return window.matchMedia('(min-width: 992px)').matches;
  }

  function hasTotalRam() {
    return Boolean(webui.system && webui.system.total_ram_bytes);
  }

  // ---------------------------------------------------------------- remembered filters

  function loadFilters() {
    var saved = webui.storage.getJSON(FILTERS_KEY);
    if (!saved || typeof saved !== 'object') {
      return;
    }
    ['downloadedOnly', 'fits'].forEach(function (name) {
      if (typeof saved[name] === 'boolean') {
        filters[name] = saved[name];
      }
    });
    if (typeof saved.maker === 'string') {
      filters.maker = saved.maker;
    }
    if (Object.prototype.hasOwnProperty.call(SIZE_RANGES, saved.size)) {
      filters.size = saved.size;
    }
    if (Object.prototype.hasOwnProperty.call(LICENCE_KINDS, saved.licence)) {
      filters.licence = saved.licence;
    }
    if (SORTS.indexOf(saved.sort) >= 0) {
      filters.sort = saved.sort;
    }
  }

  function saveFilters() {
    var saved = {};
    SAVED_FILTERS.forEach(function (name) {
      saved[name] = filters[name];
    });
    webui.storage.set(FILTERS_KEY, JSON.stringify(saved));
  }

  // ---------------------------------------------------------------- group index

  function groupOrderByName(collator) {
    return function (groupA, groupB) {
      return collator.compare(groupA.name, groupB.name) || collator.compare(groupA.task, groupB.task);
    };
  }

  // Groups of the store's entries in catalogue order, with their lower-case search
  // text and one array per sort order; built once per catalogue version.
  function buildIndex() {
    var groups = [];
    var byKey = newMap();
    var makers = newMap();
    var countByTask = newMap();
    countByTask.all = 0;
    parts.TASKS.forEach(function (task) {
      countByTask[task] = 0;
    });
    store.entries.forEach(function (entry) {
      var key = entry.group || entry.id;
      var group = byKey[key];
      if (!group) {
        group = { key: key, task: entry.task, name: entry.group_name || entry.name, maker: entry.maker || '', entries: [] };
        byKey[key] = group;
        groups.push(group);
        countByTask.all += 1;
        countByTask[entry.task] = (countByTask[entry.task] || 0) + 1;
      }
      group.entries.push(entry);
    });
    groups.forEach(function (group) {
      var shownEntry = group.entries.filter(function (entry) {
        return entry.recommended;
      })[0] || group.entries[0];
      group.description = shownEntry.description || '';
      group.routeId = shownEntry.id;
      group.isRecommended = group.entries.some(function (entry) {
        return entry.recommended;
      });
      group.isAddedByUser = group.entries.some(function (entry) {
        return entry.added_by_user === true;
      });
      // A classifier trained here or added from a file is also added_by_user; it is marked "Your classifier" instead.
      group.isTrainedByUser = group.entries.some(function (entry) {
        return entry.trained_by_user === true;
      });
      group.minSize = Math.min.apply(null, group.entries.map(function (entry) {
        return entry.size_bytes;
      }));
      // One text per size: the group's name and maker with that size's own fields.
      group.searchTexts = group.entries.map(function (entry) {
        return [group.name, group.maker, entry.name, entry.variant || '', entry.repo || entry.model_folder || '', entry.description || ''].join('\n').toLowerCase();
      });
      if (group.maker) {
        makers[group.maker] = true;
      }
    });
    var collator = new Intl.Collator('en', { sensitivity: 'base', numeric: true });
    var byName = groups.slice().sort(groupOrderByName(collator));
    index = {
      version: store.catalogueVersion,
      groups: groups,
      byKey: byKey,
      countByTask: countByTask,
      makers: Object.keys(makers).sort(collator.compare),
      sorted: {
        name: byName,
        recommended: byName.filter(function (group) {
          return group.isRecommended;
        }).concat(byName.filter(function (group) {
          return !group.isRecommended;
        })),
        size: byName.slice().sort(function (groupA, groupB) {
          return groupA.minSize - groupB.minSize;
        })
      }
    };
    // Rows and pane items of what is still listed stay, so the focus stays on them.
    ['all', 'local'].forEach(function (block) {
      Object.keys(rowsByBlock[block]).forEach(function (key) {
        if (!byKey[key]) {
          rowsByBlock[block][key].remove();
          delete rowsByBlock[block][key];
        }
      });
    });
    Object.keys(variantItems).forEach(function (id) {
      if (!store.find(id)) {
        delete variantItems[id];
      }
    });
    fillMakerChoice();
  }

  function fillMakerChoice() {
    var select = byId('checkpoints-maker');
    select.textContent = '';
    [''].concat(index.makers).forEach(function (maker) {
      var option = document.createElement('option');
      option.value = maker;
      option.textContent = maker || 'Any';
      select.appendChild(option);
    });
    if (filters.maker && index.makers.indexOf(filters.maker) < 0) {
      filters.maker = '';
    }
    select.value = filters.maker;
  }

  // ---------------------------------------------------------------- filtering

  // The group's sizes whose search text holds every word.
  function matchingEntries(group, words) {
    return words.length === 0 ? group.entries : group.entries.filter(function (entry, entryPos) {
      return webui.matchesWords(group.searchTexts[entryPos], words);
    });
  }

  function isInTask(group) {
    return filters.task === 'all' || group.task === filters.task;
  }

  // A model that comes with the program has no download, so the download size filter leaves it.
  function passesVariantFilters(entry) {
    var range = SIZE_RANGES[filters.size];
    var kinds = LICENCE_KINDS[filters.licence];
    return (entry.bundled || (entry.size_bytes >= range[0] && entry.size_bytes < range[1])) &&
      (kinds === null || kinds.indexOf(entry.licence_kind || null) >= 0);
  }

  function isFitsActive() {
    return filters.fits && hasTotalRam();
  }

  // A bundled model whose file is missing or damaged is not on the server.
  function isLocal(entry) {
    return entry.state !== 'missing' && entry.state !== 'unusable';
  }

  function zeroCounts() {
    var counts = newMap();
    ['all'].concat(parts.TASKS).forEach(function (task) {
      counts[task] = 0;
    });
    return counts;
  }

  // Groups of any task with a variant that is not missing and matching the search.
  function localGroupsOfAnyTask(words) {
    return index.sorted[filters.sort].filter(function (group) {
      return matchingEntries(group, words).some(isLocal);
    });
  }

  // The groups to list with their variants left by the filters, the counts per task
  // (of the groups the list would show: local ones under "Downloaded only"), and
  // how many groups only the memory filter hides.
  function computeResults() {
    var words = webui.searchWords(filters.search);
    var isFits = isFitsActive();
    var counts = zeroCounts();
    var shown = [];
    var matchedCount = 0;
    var hiddenByMemory = 0;
    index.sorted[filters.sort].forEach(function (group) {
      if (filters.maker && group.maker !== filters.maker) {
        return;
      }
      var variants = matchingEntries(group, words).filter(passesVariantFilters);
      if (variants.length === 0) {
        return;
      }
      var fitting = isFits ? variants.filter(function (entry) {
        return !store.needsMoreMemory(entry);
      }) : variants;
      if (fitting.length > 0 && !filters.downloadedOnly) {
        counts.all += 1;
        counts[group.task] += 1;
      }
      if (!isInTask(group)) {
        return;
      }
      matchedCount += 1;
      if (fitting.length > 0) {
        shown.push({ group: group, variants: fitting });
      } else {
        hiddenByMemory += 1;
      }
    });
    if (filters.downloadedOnly) {
      localGroupsOfAnyTask(words).forEach(function (group) {
        counts.all += 1;
        counts[group.task] += 1;
      });
    }
    return { words: words, shown: shown, matchedCount: matchedCount, hiddenByMemory: hiddenByMemory, counts: counts };
  }

  // Groups with a variant that is not missing, in the task and matching the search.
  function localGroups() {
    return localGroupsOfAnyTask(webui.searchWords(filters.search)).filter(isInTask);
  }

  // ---------------------------------------------------------------- rows

  // "0.5B to 3B": the labels of the smallest and the largest download; "6 language pairs" of Translate.
  function variantRangeText(variants) {
    var labels = variants.slice().sort(function (entryA, entryB) {
      return entryA.size_bytes - entryB.size_bytes;
    }).map(function (entry) {
      return entry.variant;
    }).filter(Boolean);
    if (labels.length < 2) {
      return labels[0] || '';
    }
    if (variants[0].task === 'translate') {
      return labels.length + ' language pairs';
    }
    return labels[0] + ' to ' + labels[labels.length - 1];
  }

  // "1.0 to 6.2 GB", "995 MB to 6.2 GB", "1.0 GB"; "Part of the program" for a
  // model that comes with the program.
  function sizeRangeText(variants) {
    if (variants.every(function (entry) {
      return entry.bundled;
    })) {
      return BUNDLED_TEXT;
    }
    var sizes = variants.map(function (entry) {
      return entry.size_bytes;
    });
    var smallest = webui.formatBytes(Math.min.apply(null, sizes));
    var largest = webui.formatBytes(Math.max.apply(null, sizes));
    if (smallest === largest) {
      return smallest;
    }
    var smallestParts = smallest.split(' ');
    var largestParts = largest.split(' ');
    return (smallestParts[1] === largestParts[1] ? smallestParts[0] : smallest) + ' to ' + largest;
  }

  function isEveryOverMemory(entries) {
    return entries.every(function (entry) {
      return store.needsMoreMemory(entry);
    });
  }

  var BADGE_FIELDS = ['recommended', 'non-commercial', 'added-by-user', 'trained-by-user', 'memory-marker'];

  // "Non-commercial" only when every size shown has that limit; the pane names each size's licence.
  function fillBadges(root, group, variants) {
    webui.field(root, 'recommended').hidden = !group.isRecommended;
    webui.field(root, 'non-commercial').hidden = !variants.every(function (entry) {
      return entry.licence_kind === 'non-commercial' || entry.licence_kind === 'research';
    });
    webui.field(root, 'added-by-user').hidden = !group.isAddedByUser || group.isTrainedByUser;
    webui.field(root, 'trained-by-user').hidden = !group.isTrainedByUser;
    webui.field(root, 'memory-marker').hidden = !isEveryOverMemory(variants);
  }

  // The row's button is named by its name, task and sizes (or states); the shown
  // badges and the description describe it, so Tab does not read a paragraph.
  function labelRow(row, block) {
    var button = row.querySelector('[data-action="open"]');
    button.setAttribute('aria-labelledby', ['name', 'task', block === 'local' ? 'states' : 'variants'].map(function (name) {
      return webui.field(row, name).id;
    }).join(' '));
    var describedBy = BADGE_FIELDS.concat(block === 'local' ? [] : ['description']).filter(function (name) {
      var element = webui.field(row, name);
      return !element.hidden && element.textContent !== '';
    }).map(function (name) {
      return webui.field(row, name).id;
    }).join(' ');
    if (button.getAttribute('aria-describedby') !== describedBy) {
      button.setAttribute('aria-describedby', describedBy);
    }
  }

  // A row adds the pane's hash to the history; the route opens the pane, so Back
  // closes it and a reload shows it again.
  function onRowOpen(key, button) {
    var group = index && index.byKey[key];
    if (!group) {
      return;
    }
    var hash = parts.paneHash(filters.task, group.routeId);
    if (window.location.hash === hash) {
      openPane(key, button, group.routeId);
      return;
    }
    pendingOpener = button;
    window.location.hash = hash;
  }

  function createRow(group, block) {
    var row = webui.cloneTemplate('tpl-checkpoint-row');
    var key = group.key;
    rowSerial += 1;
    row.setAttribute('data-group', key);
    row.setAttribute('data-block', block);
    row.querySelectorAll('[data-field]').forEach(function (element) {
      element.id = 'checkpoint-row-' + rowSerial + '-' + element.getAttribute('data-field');
    });
    row.querySelector('[data-action="open"]').addEventListener('click', function (event) {
      onRowOpen(key, event.currentTarget);
    });
    return row;
  }

  function rowOf(group, block) {
    var row = rowsByBlock[block][group.key];
    if (!row) {
      row = createRow(group, block);
      rowsByBlock[block][group.key] = row;
    }
    markOpenRow(row, group.key);
    return row;
  }

  function fillAllRow(row, item) {
    webui.fillFields(row, {
      name: item.group.name,
      task: parts.SCREEN_TITLE_OF_TASK[item.group.task],
      variants: variantRangeText(item.variants),
      size: sizeRangeText(item.variants),
      description: item.group.description
    });
    fillBadges(row, item.group, item.variants);
    labelRow(row, 'all');
  }

  // "0.5B Downloaded · in memory now · 949 MB", one span per variant on the server;
  // the size on disk (kept on one line) only once every file is there and no download runs.
  function fillLocalRow(row, group) {
    var localEntries = group.entries.filter(isLocal);
    var texts = localEntries.map(function (entry) {
      var hasDiskSize = entry.disk_state === 'on_disk' && entry.state !== 'downloading' && !entry.bundled && !entry.model_folder;
      return (entry.variant ? entry.variant + ' ' : '') + store.stateText(entry) +
        (hasDiskSize ? ' · ' + parts.diskBytesText(entry.bytes_on_disk).replace(/ /g, '\u00a0') : '');
    });
    var statesElement = webui.field(row, 'states');
    if (statesElement.getAttribute('data-texts') !== texts.join('\n')) {
      statesElement.setAttribute('data-texts', texts.join('\n'));
      statesElement.textContent = '';
      texts.forEach(function (text) {
        var span = document.createElement('span');
        span.textContent = text;
        statesElement.appendChild(span);
      });
    }
    webui.fillFields(row, { name: group.name, task: parts.SCREEN_TITLE_OF_TASK[group.task] });
    fillBadges(row, group, group.entries);
    labelRow(row, 'local');
  }

  // ---------------------------------------------------------------- rendering

  function modelCountText(count) {
    return count + (count === 1 ? ' model' : ' models');
  }

  function renderSummary() {
    var reply = store.reply;
    byId('checkpoints-folder-path').textContent = reply.folder;
    byId('checkpoints-disk-use').textContent = webui.formatBytes(reply.folder_bytes) + ' used';
    byId('checkpoints-disk-free').textContent = reply.free_bytes === null ? 'free space unknown' : webui.formatBytes(reply.free_bytes) + ' free';
    byId('checkpoints-free-space').hidden = !webui.freeSpace.hasModels(null);
  }

  // The search box is written only where the code changes the search (routes, Clear filters).
  function renderTools() {
    byId('checkpoints-sort').value = filters.sort;
    byId('checkpoints-task-' + filters.task).checked = true;
    byId('checkpoints-downloaded-only').checked = filters.downloadedOnly;
    var fitsBox = byId('checkpoints-fits');
    var isRamUnknown = webui.system !== null && !hasTotalRam();
    fitsBox.disabled = isRamUnknown;
    fitsBox.checked = filters.fits && !isRamUnknown;
    byId('checkpoints-fits-reason').hidden = !isRamUnknown;
    if (isRamUnknown) {
      fitsBox.setAttribute('aria-describedby', 'checkpoints-fits-reason');
    } else {
      fitsBox.removeAttribute('aria-describedby');
    }
    byId('checkpoints-maker').value = filters.maker;
    byId('checkpoints-size').value = filters.size;
    byId('checkpoints-licence').value = filters.licence;
    var moreCount = (filters.maker ? 1 : 0) + (filters.size !== 'any' ? 1 : 0) + (filters.licence !== 'any' ? 1 : 0);
    byId('checkpoints-more-filters-count').textContent = moreCount > 0 ? ' (' + moreCount + ' on)' : '';
    var countTexts = newMap();
    ['all'].concat(parts.TASKS).forEach(function (task) {
      countTexts['count-' + task] = String(results.counts[task]);
    });
    webui.fillFields(screen(), countTexts);
  }

  function renderAllBlock() {
    var total = index.countByTask[filters.task] || 0;
    byId('checkpoints-all').hidden = filters.downloadedOnly || results.shown.length === 0;
    byId('checkpoints-all-count').textContent = results.shown.length === total
      ? '(' + total + ')' : '(' + results.shown.length + ' of ' + total + ' match)';
    var hiddenCount = isFitsActive() ? results.hiddenByMemory : 0;
    byId('checkpoints-hidden-line').hidden = hiddenCount === 0;
    byId('checkpoints-hidden-text').textContent = hiddenCount === 1
      ? '1 model is hidden because it needs more memory than the server has.'
      : hiddenCount + ' models are hidden because they need more memory than the server has.';
    var shownItems = results.shown.slice(0, shownRowCount);
    webui.placeRows(byId('checkpoints-all-list'), shownItems.map(function (item) {
      var row = rowOf(item.group, 'all');
      fillAllRow(row, item);
      return row;
    }));
    byId('checkpoints-more').hidden = shownItems.length === results.shown.length;
  }

  // Returns the number of local groups shown.
  function renderLocalBlock() {
    var groups = localGroups();
    byId('checkpoints-local').hidden = groups.length === 0;
    byId('checkpoints-local-count').textContent = '(' + groups.length + ')';
    webui.placeRows(byId('checkpoints-local-list'), groups.map(function (group) {
      var row = rowOf(group, 'local');
      fillLocalRow(row, group);
      return row;
    }));
    return groups.length;
  }

  // The one sentence (and button) for an empty list; hidden otherwise. While "On
  // the server" lists models, the sentences speak of the other models.
  function renderEmpty(localCount) {
    var text = '';
    var action = '';
    var isSearchMiss = false;
    var taskWord = filters.task === 'all' ? '' : parts.TASK_WORD[filters.task] + ' ';
    var noModel = localCount > 0 ? 'No other model' : 'No model';
    var noClassifiers = filters.task === 'classify' && !index.countByTask.classify;
    if (noClassifiers) {
      text = 'There are no trained classifiers yet.';
    } else if (filters.downloadedOnly) {
      if (localCount === 0 && results.words.length > 0) {
        text = 'No model matches "' + filters.search.trim() + '". Check the spelling or clear the filters.';
        action = 'clear';
        isSearchMiss = true;
      } else if (localCount === 0) {
        text = filters.task === 'classify'
          ? 'No trained classifier is ready. Clear the filters to see all classifiers.'
          : 'No ' + taskWord + 'model is downloaded yet. Clear "Downloaded only" to see every model.';
        if (filters.task === 'classify') {
          action = 'clear';
        }
      }
    } else if ((index.countByTask[filters.task] || 0) === 0) {
      text = 'No ' + taskWord + 'model is in the list yet.';
    } else if (results.matchedCount === 0) {
      text = results.words.length > 0
        ? noModel + ' matches "' + filters.search.trim() + '". Check the spelling or clear the filters.'
        : noModel + ' matches the filters under More filters. Clear the filters to see every model.';
      action = 'clear';
      isSearchMiss = results.words.length > 0;
    } else if (results.shown.length === 0) {
      text = (localCount > 0 ? 'Every other matching model' : 'Every matching model') +
        ' needs more memory than the server has (' + webui.formatBytes(webui.system.total_ram_bytes) + ').';
      action = 'show-hidden';
    }
    byId('checkpoints-empty').hidden = text === '' || Boolean(byId('checkpoints-route-status').textContent);
    byId('checkpoints-empty-train').hidden = !noClassifiers;
    webui.setTextIfChanged(byId('checkpoints-empty-text'), text);
    var button = byId('checkpoints-empty-action');
    button.hidden = action === '';
    button.setAttribute('data-action', action);
    button.textContent = action === 'clear' ? 'Clear filters' : 'Show them anyway';
    // Only chat models can be added.
    byId('checkpoints-empty-add').hidden = !isSearchMiss || (filters.task !== 'all' && filters.task !== 'chat');
  }

  // Filters and sorts again; isUserChange: a choice of the user, so the count is announced.
  function refresh(isUserChange) {
    if (!index || !store.reply) {
      return;
    }
    if (isUserChange) {
      shownRowCount = ROWS_PER_STEP;
    }
    results = computeResults();
    shownTotalRamBytes = webui.system ? webui.system.total_ram_bytes : undefined;
    var focused = document.activeElement;
    renderTools();
    renderAllBlock();
    var localCount = renderLocalBlock();
    renderEmpty(localCount);
    // Back can restore a different task filter. Moving the focused row drops focus in WebKit.
    if (focused && document.activeElement === document.body && focused.matches('.checkpoint-row-list [data-action="open"]')) {
      focused.focus({ preventScroll: isWide() });
    }
    if (isUserChange) {
      webui.setTextIfChanged(byId('checkpoints-result-count'),
        modelCountText(filters.downloadedOnly ? localCount : results.shown.length));
    }
  }

  // After each store change: a new catalogue or memory size filters again;
  // otherwise only the disk summary, the local rows and the pane change.
  function onStoreChange() {
    if (screen().hidden || !store.reply) {
      return;
    }
    var totalRamBytes = webui.system ? webui.system.total_ram_bytes : undefined;
    if (!index || index.version !== store.catalogueVersion) {
      buildIndex();
      refresh(false);
    } else if (!results || totalRamBytes !== shownTotalRamBytes) {
      refresh(false);
    } else {
      renderEmpty(renderLocalBlock());
    }
    renderSummary();
    openRoutedEntry();
    renderPane();
  }

  // ---------------------------------------------------------------- detail pane

  function licenceText(entry) {
    return entry.licence || (entry.licence_kind === 'open' ? OPEN_LICENCE_TEXT : '');
  }

  // "Needs about 2.3 GB of memory", "Needs at least about 4.0 GB of memory", "Memory use not known".
  function memoryNeedText(entry) {
    if (!entry.ram_bytes) {
      return 'Memory use not known';
    }
    return 'Needs ' + (entry.ram_bytes_is_lower_bound ? 'at least ' : '') + 'about ' +
      webui.formatBytes(entry.ram_bytes) + ' of memory';
  }

  // From GET /api/checkpoints/<id>: "12 voices", "Image sizes: 512 × 512, 768 × 512".
  function detailsText(entry) {
    if (entry.classifier) {
      return 'Model input ' + webui.classifierNetwork.inputText(entry.classifier) + ' px';
    }
    if (entry.voices && entry.voices.length > 0) {
      return entry.voices.length === 1 ? '1 voice' : entry.voices.length + ' voices';
    }
    if (entry.sizes && entry.sizes.length > 0) {
      return 'Image sizes: ' + entry.sizes.map(function (size) {
        return size.width + ' × ' + size.height;
      }).join(', ');
    }
    return '';
  }

  // A download started on the Models screen (here or in the add dialog) becomes its
  // task's model when it ends done (also when it ended before its start was answered).
  function followDownload(job, id) {
    modelsScreenDownloads[job.id] = id;
    webui.jobs.follow(job.id);
    settleDownload(webui.jobs.find(job.id) || job);
  }

  function startDownload(id) {
    return store.download(id).then(function (job) {
      if (job) {
        followDownload(job, id);
        webui.announce(job.title + ' started.');
      }
    });
  }

  function getMissing(id) {
    store.setNote(id, '');
    return store.getMissing(id).then(function (job) {
      if (job) {
        webui.jobs.follow(job.id);
        webui.announce(job.title + ' started.');
      } else {
        store.setNote(id, 'No file is missing.');
      }
    });
  }

  // The sentence above the button that gets the missing files; '' when there is nothing to get.
  function missingText(entry) {
    var count = entry.missing_files.length;
    if (!store.canGetMissing(entry)) {
      return '';
    }
    if (count === 0) {
      return 'You added this model with an earlier version of this program, which asked for fewer files. Check whether it has more now.';
    }
    var size = entry.missing_bytes ? ' (' + webui.formatFileBytes(entry.missing_bytes) + ')' : '';
    return count === 1 ? 'One file of this model is not on the server' + size + '. It works, but may not do everything it can.'
      : count + ' files of this model are not on the server' + size + '. It works, but may not do everything it can.';
  }

  function onAction(button, action) {
    pressedButton = button;
    parts.runAction(button, action);
  }

  function createVariantItem(id) {
    var item = webui.cloneTemplate('tpl-checkpoint-variant');
    item.setAttribute('data-checkpoint-id', id);
    item.querySelectorAll('[data-action="download"]').forEach(function (downloadButton) {
      downloadButton.addEventListener('click', function (event) {
        onAction(event.currentTarget, function () {
          return startDownload(id);
        });
      });
    });
    item.querySelector('[data-action="cancel-download"]').addEventListener('click', function (event) {
      onAction(event.currentTarget, function () {
        return store.cancelDownload(id);
      });
    });
    item.querySelector('[data-action="get-missing"]').addEventListener('click', function (event) {
      onAction(event.currentTarget, function () {
        return getMissing(id);
      });
    });
    item.querySelectorAll('[data-action="delete"]').forEach(function (deleteButton) {
      deleteButton.addEventListener('click', function (event) {
        onAction(event.currentTarget, function () {
          var entry = store.find(id);
          return entry ? parts.confirmDelete(entry).then(function (isAccepted) {
            return isAccepted ? store.remove(id) : null;
          }) : Promise.resolve();
        });
      });
    });
    return item;
  }

  // The action buttons name the size they act on: "Download Alpha Chat 0.5B".
  function nameActions(item, entry) {
    item.querySelectorAll('.checkpoint-variant-actions [data-action]').forEach(function (button) {
      var label = button.textContent.trim() + ' ' + entry.name;
      if (button.getAttribute('aria-label') !== label) {
        button.setAttribute('aria-label', label);
      }
    });
  }

  // When the pressed button went away with its result (Download becomes Cancel
  // download), the focus goes to the size's button now shown, else the pane heading.
  function keepActionFocus() {
    if (!pressedButton || pressedButton.offsetParent !== null) {
      return;
    }
    var active = document.activeElement;
    if (active === pressedButton || !active || active === document.body) {
      var item = pressedButton.closest('.checkpoint-variant');
      var shown = item && item.isConnected ? Array.prototype.filter.call(item.querySelectorAll('.checkpoint-variant-actions [data-action]'), function (button) {
        return button.offsetParent !== null;
      })[0] : null;
      (shown || byId('checkpoint-pane-heading')).focus({ preventScroll: isWide() });
    }
    pressedButton = null;
  }

  // A model that comes with the program (bundled) or was trained here has no Download or Delete here
  // (a trained one is deleted with the pane's Delete): state "bundled", or "unusable" with the server's sentence.
  function fillVariantItem(item, entry, group, groupLicence) {
    var isOwnFile = entry.bundled || entry.trained_by_user || entry.model_folder;
    var isUnusable = isOwnFile && entry.state === 'unusable';
    item.setAttribute('data-state', isOwnFile ? (isUnusable ? 'unusable' : 'bundled')
      : DESIGN_ENTRY_STATE[entry.state] || 'not-downloaded');
    webui.fillFields(item, {
      name: entry.name,
      size: entry.model_folder ? parts.diskBytesText(entry.size_bytes) : entry.bundled ? BUNDLED_TEXT : entry.trained_by_user ? TRAINED_TEXT + ' · ' +
        parts.diskBytesText(entry.size_bytes) : webui.formatBytes(entry.size_bytes) + ' download',
      'memory-need': memoryNeedText(entry),
      description: entry.description && entry.description !== group.description ? entry.description : '',
      details: entry.model_folder ? (entry.external ? 'Server folder · ' : 'Uploaded copy · ') + entry.model_folder : detailsText(entry),
      'state-text': store.stateText(entry),
      error: isUnusable ? store.unusableText(entry) : entry.state === 'downloading' ? '' : store.errorText(entry),
      note: store.notes[entry.id] || ''
    });
    var missing = missingText(entry);
    var missingElement = webui.field(item, 'missing');
    webui.setTextIfChanged(missingElement, missing);
    missingElement.hidden = missing === '';
    item.querySelector('[data-action="get-missing"]').hidden = missing === '';
    webui.setTextIfChanged(webui.field(item, 'get-missing-label'), entry.missing_files.length === 0 ? 'Check for missing files'
      : entry.missing_files.length === 1 ? 'Get the missing file' : 'Get the missing files');
    // The note names Continue download, which a model that is on disk does not have.
    item.querySelector('.download-note').hidden = entry.disk_state === 'on_disk';
    webui.field(item, 'recommended').hidden = !entry.recommended;
    var licence = licenceText(entry);
    var licenceElement = webui.field(item, 'licence');
    webui.setTextIfChanged(licenceElement, licence !== groupLicence ? licence : '');
    licenceElement.hidden = licence === groupLicence || licence === '';
    parts.showWarning(webui.field(item, 'memory-warning'), store.memoryWarning(entry));
    parts.showDiskWarning(item, entry);
    if (entry.state === 'downloading') {
      parts.fillDownloadProgress(item, entry);
    }
    var hasRepo = parts.isRepoId(entry.repo);
    var repoLink = webui.field(item, 'repo');
    webui.field(item, 'repo-line').hidden = !hasRepo;
    if (hasRepo && repoLink.textContent !== 'huggingface.co/' + entry.repo) {
      repoLink.textContent = 'huggingface.co/' + entry.repo;
      repoLink.href = 'https://huggingface.co/' + entry.repo;
    }
    nameActions(item, entry);
  }

  function renderPane() {
    if (screen().hidden || openGroupKey === null || !index) {
      return;
    }
    var group = index.byKey[openGroupKey];
    if (!group) {
      closePane(false);
      return;
    }
    group.entries.forEach(function (entry) {
      store.fetchDetails(entry.id).catch(function () {});
    });
    var groupLicence = licenceText(group.entries[0]);
    webui.setTextIfChanged(byId('checkpoint-pane-heading'), group.name);
    webui.setTextIfChanged(byId('checkpoint-pane-description'), group.description);
    webui.setTextIfChanged(byId('checkpoint-pane-meta'), (group.maker ? 'Made by ' + group.maker + ' · ' : '') +
      'For ' + parts.SCREEN_TITLE_OF_TASK[group.task]);
    webui.setTextIfChanged(byId('checkpoint-pane-licence'), groupLicence);
    fillBadges(byId('checkpoint-pane-badges'), group, group.entries);
    var entry = store.find(openRouteId);
    webui.classifyView.showModelActions(entry);
    byId('checkpoint-pane-chat').hidden = !(entry && entry.added_by_user && entry.task === 'chat' &&
      entry.disk_state === 'on_disk');
    renderAddedActions(group);
    var list = byId('checkpoint-pane-variants');
    webui.placeRows(list, group.entries.map(function (entry) {
      var item = variantItems[entry.id];
      if (!item) {
        item = createVariantItem(entry.id);
        variantItems[entry.id] = item;
      }
      fillVariantItem(item, entry, group, groupLicence);
      return item;
    }));
    keepActionFocus();
  }

  function markOpenRow(row, key) {
    var button = row.querySelector('[data-action="open"]');
    if (key === openGroupKey) {
      button.setAttribute('aria-current', 'true');
    } else {
      button.removeAttribute('aria-current');
    }
  }

  function markOpenRows() {
    ['all', 'local'].forEach(function (block) {
      Object.keys(rowsByBlock[block]).forEach(function (key) {
        markOpenRow(rowsByBlock[block][key], key);
      });
    });
  }

  // opener: the row button to give the focus back to, or null; routeId: the id its hash names.
  function openPane(key, opener, routeId) {
    var group = index && index.byKey[key];
    if (!group) {
      return;
    }
    var main = byId('app-main');
    if (openGroupKey === null) {
      listScrollTop = main.scrollTop;
    }
    if (key !== openGroupKey) {
      stopRenaming(false);
      webui.setAlertText(byId('checkpoint-pane-added-error'), '');
    }
    openGroupKey = key;
    openRouteId = routeId;
    paneOpener = opener;
    pressedButton = null;
    byId('checkpoint-pane-variants').textContent = '';
    byId('checkpoint-pane').scrollTop = 0;
    screen().setAttribute('data-pane', 'open');
    markOpenRows();
    renderPane();
    if (!isWide()) {
      main.scrollTop = 0;
    }
    byId('checkpoint-pane-heading').focus({ preventScroll: isWide() });
  }

  // isByUser: the user closed it, so the hash loses the id (Back when a row added
  // it). The focus goes back to the row (or the search box) when it was in the pane.
  function closePane(isByUser) {
    if (openGroupKey === null) {
      return;
    }
    var openedKey = openGroupKey;
    var hadFocus = byId('checkpoint-pane').contains(document.activeElement);
    openGroupKey = null;
    openRouteId = null;
    webui.classifyView.showModelActions(null);
    pressedButton = null;
    stopRenaming(false);
    screen().setAttribute('data-pane', 'closed');
    markOpenRows();
    if (!isWide()) {
      byId('app-main').scrollTop = listScrollTop;
    }
    if (isByUser) {
      leavePaneHash();
    }
    if (isByUser || hadFocus) {
      var row = paneOpener && paneOpener.isConnected ? paneOpener
        : ['local', 'all'].map(function (block) {
          var element = rowsByBlock[block][openedKey];
          return element && element.isConnected ? element.querySelector('[data-action="open"]') : null;
        }).filter(Boolean)[0];
      (row || byId('checkpoints-search')).focus({ preventScroll: isWide() });
    }
    paneOpener = null;
  }

  // ---------------------------------------------------------------- added models

  var paneRename = null;     // the pane's name box (webui.checkpointParts.wireAddedRename)

  // The entry of the open pane when the user added it (its group has only it), else null.
  function openAddedEntry() {
    var group = openGroupKey !== null && index ? index.byKey[openGroupKey] : null;
    return group && group.isAddedByUser ? group.entries[0] : null;
  }

  // Rename and Remove from list, only for a model the user added; "Delete" for one trained here.
  function renderAddedActions(group) {
    var block = byId('checkpoint-pane-added');
    var entry = group.isAddedByUser ? group.entries[0] : null;
    block.hidden = !entry;
    if (!entry) {
      return;
    }
    block.setAttribute('data-state', paneRename.renamingId() === entry.id ? 'renaming' : 'idle');
    var removeButton = byId('checkpoint-pane-remove');
    var removeLabel = entry.model_folder ? (entry.external ? 'Remove from library' : 'Delete uploaded copy')
      : entry.trained_by_user ? 'Delete' : 'Remove from list';
    webui.setTextIfChanged(byId('checkpoint-pane-remove-label'), removeLabel);
    webui.setDisabledReason(removeButton, 'state', parts.removeBlockedReason(entry));
    [[byId('checkpoint-pane-rename'), 'Rename'], [removeButton, removeLabel]].forEach(function (pair) {
      var label = pair[1] + ' ' + entry.name;
      if (pair[0].getAttribute('aria-label') !== label) {
        pair[0].setAttribute('aria-label', label);
      }
    });
  }

  function startRenaming() {
    var entry = openAddedEntry();
    if (entry) {
      paneRename.start(entry);
    }
  }

  function stopRenaming(isFocusBack) {
    paneRename.stop(isFocusBack);
  }

  // After the removal the pane closes, its hash goes, the focus goes to the search box.
  function removeAddedModel() {
    var removeButton = byId('checkpoint-pane-remove');
    var entry = openAddedEntry();
    if (!entry || removeButton.disabled) {
      return;
    }
    webui.setAlertText(byId('checkpoint-pane-added-error'), '');
    webui.setDisabledReason(removeButton, 'running', true);
    parts.confirmRemoveAdded(entry).then(function (answer) {
      if (answer) {
        webui.setDisabledReason(removeButton, 'running', (entry.trained_by_user ? 'Deleting ' : 'Removing ') +
          entry.name + '…');
      }
      return answer ? store.removeAdded(entry.id, answer === 'other').then(function () {
        closePane(false);
        if (parseRoute(window.location.hash.split('/').slice(1)).id === entry.id) {
          leavePaneHash();
        }
        var focused = document.activeElement;
        if (!focused || focused === document.body || !focused.isConnected || focused.offsetParent === null) {
          byId('checkpoints-search').focus();
        }
      }) : null;
    }).catch(function (error) {
      webui.setAlertText(byId('checkpoint-pane-added-error'), error.message);
    }).then(function () {
      webui.setDisabledReason(removeButton, 'running', null);
    });
  }

  // ---------------------------------------------------------------- routes

  function taskHash() {
    return '#checkpoints' + (filters.task === 'all' ? '' : '/' + filters.task);
  }

  // The hash loses the pane's id: Back when a row added that entry, else replaced.
  function leavePaneHash() {
    if (window.history.state && window.history.state.fromModelsList) {
      window.history.back();
    } else if (/^#checkpoints\/[^/]+\/./.test(window.location.hash)) {
      window.history.replaceState(null, '', taskHash());
    }
  }

  function openRoutedEntry() {
    if (pendingRouteId === null || !index || routeCheck) {
      return;
    }
    var entry = store.find(pendingRouteId);
    var opener = pendingOpener;
    pendingRouteId = null;
    pendingOpener = null;
    if (!entry) {
      closePane(false);
      byId('checkpoints-route-status').textContent = 'WebUI could not find this model. Someone may have removed it.';
      byId('checkpoints-empty').hidden = true;
      return;
    }
    var key = entry.group || entry.id;
    // View in Models can open the same hash again from Classify. Only the row's entry goes Back.
    if (opener) {
      window.history.replaceState({ fromModelsList: true }, '');
    }
    // The add dialog can open from an empty search. Keep the search when the new model matches.
    if (!opener && filters.search && !matchingEntries(index.byKey[key], webui.searchWords(filters.search)).length) {
      clearSearch();
      refresh(false);
    }
    if (key !== openGroupKey) {
      openPane(key, opener, entry.id);
    } else {
      openRouteId = entry.id;
      renderPane();
      if (!byId('checkpoint-pane').contains(document.activeElement)) {
        byId('checkpoint-pane-heading').focus({ preventScroll: isWide() });
      }
    }
  }

  function clearRouteCheck() {
    routeCheck = null;
    pendingRouteId = null;
    byId('checkpoints-route-status').textContent = '';
  }

  function checkRoute() {
    var status = byId('checkpoints-route-status');
    status.textContent = 'Reading the list of models…';
    var check = store.refreshList();
    routeCheck = check;
    function finish(error) {
      if (routeCheck !== check || screen().hidden) {
        return;
      }
      routeCheck = null;
      if (error && !store.find(pendingRouteId)) {
        status.textContent = 'WebUI could not read the model list. ' + error.message;
        pendingRouteId = null;
      } else {
        status.textContent = '';
      }
      onStoreChange();
    }
    check.then(function () { finish(); }, finish);
  }

  // {task, id} of a sub-path: [], [task], [task, id] with task one of TASKS or
  // "all"; an id that does not decode counts as none.
  function parseRoute(subPath) {
    var task = subPath[0] === 'all' || parts.TASKS.indexOf(subPath[0]) >= 0 ? subPath[0] : 'all';
    var id = null;
    if (subPath[0] === task && subPath.length > 1 && subPath.slice(1).join('/') !== '') {
      try {
        id = decodeURIComponent(subPath.slice(1).join('/'));
      } catch (decodeError) {
        id = null;
      }
    }
    return { task: task, id: id };
  }

  // #checkpoints, #checkpoints/<task>, #checkpoints/<task or all>/<id> (opens that
  // pane); isScreenChange: coming from another screen, where a task clears the search.
  function applyRoute(subPath, isScreenChange) {
    clearRouteCheck();
    // #checkpoints/add: the add dialog (checkpoints-add.js) over the list as it is.
    if (subPath[0] === 'add') {
      onStoreChange();
      return;
    }
    var route = parseRoute(subPath);
    if (route.task !== filters.task) {
      filters.task = route.task;
      shownRowCount = ROWS_PER_STEP;
    }
    if (isScreenChange && route.task !== 'all') {
      clearSearch();
    }
    pendingRouteId = route.id;
    if (route.id === null) {
      pendingOpener = null;
      closePane(false);
    }
    if ((route.id && !store.find(route.id)) ||
        (!route.id && filters.task === 'classify' && !store.byTask('classify').length)) {
      closePane(false);
      checkRoute();
    }
    if (index && index.version === store.catalogueVersion) {
      refresh(false);
      openRoutedEntry();
    } else {
      onStoreChange();
    }
  }

  // ---------------------------------------------------------------- controls

  function setFilter(name, value) {
    if (!routeCheck) {
      clearRouteCheck();
    }
    filters[name] = value;
    if (SAVED_FILTERS.indexOf(name) >= 0) {
      saveFilters();
    }
    refresh(true);
  }

  function clearSearch() {
    window.clearTimeout(searchTimer);
    if (filters.search) {
      shownRowCount = ROWS_PER_STEP;
    }
    filters.search = '';
    byId('checkpoints-search').value = '';
  }

  function clearFilters() {
    clearSearch();
    filters.downloadedOnly = false;
    filters.maker = '';
    filters.size = 'any';
    filters.licence = 'any';
    saveFilters();
    refresh(true);
    byId('checkpoints-search').focus();
  }

  function showHidden() {
    setFilter('fits', false);
    byId('checkpoints-fits').focus();
  }

  function attachControls() {
    var search = byId('checkpoints-search');
    search.addEventListener('input', function () {
      window.clearTimeout(searchTimer);
      searchTimer = window.setTimeout(function () {
        setFilter('search', search.value);
      }, SEARCH_DELAY_MS);
    });
    byId('checkpoints-sort').addEventListener('change', function (event) {
      setFilter('sort', event.currentTarget.value);
    });
    document.querySelectorAll('input[name="checkpoints-task"]').forEach(function (radio) {
      radio.addEventListener('change', function () {
        filters.task = radio.value;
        clearRouteCheck();
        if (filters.task === 'classify' && !store.byTask('classify').length) {
          checkRoute();
        }
        window.history.replaceState(window.history.state, '',
          openRouteId !== null ? parts.paneHash(filters.task, openRouteId) : taskHash());
        refresh(true);
      });
    });
    byId('checkpoints-downloaded-only').addEventListener('change', function (event) {
      setFilter('downloadedOnly', event.currentTarget.checked);
    });
    byId('checkpoints-fits').addEventListener('change', function (event) {
      setFilter('fits', event.currentTarget.checked);
    });
    ['maker', 'size', 'licence'].forEach(function (name) {
      byId('checkpoints-' + name).addEventListener('change', function (event) {
        setFilter(name, event.currentTarget.value);
      });
    });
    byId('checkpoints-show-hidden').addEventListener('click', showHidden);
    byId('checkpoints-empty-action').addEventListener('click', function (event) {
      if (event.currentTarget.getAttribute('data-action') === 'clear') {
        clearFilters();
      } else {
        showHidden();
      }
    });
    byId('checkpoints-more').addEventListener('click', function (event) {
      var firstNewPos = shownRowCount;
      shownRowCount += ROWS_PER_STEP;
      renderAllBlock();
      if (event.currentTarget.hidden) {
        var firstNew = byId('checkpoints-all-list').children[firstNewPos];
        (firstNew ? firstNew.querySelector('[data-action="open"]') : byId('checkpoints-all-heading')).focus();
      }
    });
    byId('checkpoint-pane-back').addEventListener('click', function () {
      closePane(true);
    });
    byId('checkpoint-pane-close').addEventListener('click', function () {
      closePane(true);
    });
    byId('checkpoint-pane-rename').addEventListener('click', startRenaming);
    byId('checkpoint-pane-chat').addEventListener('click', function () {
      var entry = openAddedEntry();
      if (entry && entry.task === 'chat' && entry.disk_state === 'on_disk') {
        store.select('chat', entry.id);
        window.location.hash = '#chat';
      }
    });
    byId('checkpoint-pane-remove').addEventListener('click', removeAddedModel);
    paneRename = parts.wireAddedRename({
      box: byId('checkpoint-pane-added'),
      form: byId('checkpoint-pane-rename-form'),
      input: byId('checkpoint-pane-rename-input'),
      error: byId('checkpoint-pane-rename-error'),
      save: byId('checkpoint-pane-rename-save'),
      cancel: byId('checkpoint-pane-rename-cancel'),
      renameButton: byId('checkpoint-pane-rename')
    });
    webui.bindSearchShortcut(screen(), search);
    // Escape empties the search box when it holds text, else closes the pane.
    screen().addEventListener('keydown', function (event) {
      if (event.key !== 'Escape' || event.defaultPrevented) {
        return;
      }
      if (event.target === search && search.value !== '') {
        event.preventDefault();
        window.clearTimeout(searchTimer);
        search.value = '';
        setFilter('search', '');
      } else if (openGroupKey !== null) {
        event.preventDefault();
        closePane(true);
      }
    });
  }

  // A download started on the Models screen that ended done: its model is now
  // the one its task uses.
  function settleDownload(job) {
    var id = modelsScreenDownloads[job.id];
    if (id === undefined || webui.isActiveJob(job)) {
      return;
    }
    delete modelsScreenDownloads[job.id];
    var entry = store.find(id);
    if (job.state === 'done' && entry) {
      store.select(entry.task, id);
      webui.announce(entry.name + ' is now used for ' + parts.SCREEN_TITLE_OF_TASK[entry.task] + '.');
    } else if (entry) {
      webui.announce(job.title + (job.state === 'failed' ? ' failed. ' + job.error : ' was cancelled.'));
    }
  }

  function start() {
    loadFilters();
    attachControls();
    store.subscribe(onStoreChange);
    webui.onSystem(onStoreChange);
    webui.jobs.subscribe(function (jobsStore, changes) {
      changes.forEach(function (change) {
        settleDownload(change.job);
      });
      // A classification that starts or ends changes whether its trained model can be deleted.
      if (changes.some(function (change) {
        return change.job.kind === 'classify';
      })) {
        renderPane();
      }
    });
    document.addEventListener('webui:server-restart', function () {
      modelsScreenDownloads = newMap();
    });
    // Opening the Models screen reads every entry's files again (?rescan=1; the
    // page load does that itself); a move inside the screen does not.
    document.addEventListener('webui:route', function (event) {
      if (event.detail.screenName === 'checkpoints') {
        if (event.detail.isScreenChange) {
          store.fetch({ rescan: true }).catch(function () {});
        }
        applyRoute(event.detail.subPath, event.detail.isScreenChange);
      } else {
        webui.classifyView.showModelActions(null);
      }
    });
    if (!screen().hidden) {
      applyRoute(screen().dataset.route ? screen().dataset.route.split('/') : [], true);
    }
  }

  // For the add dialog (checkpoints-add.js).
  webui.modelsScreen = { followDownload: followDownload };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
