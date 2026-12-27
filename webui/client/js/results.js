/*
 * results.js -- the Results screen ("All results"): the outputs of every task screen in
 * one list by day, with a search, a tool choice and Kept only, all held in the address,
 * and Keep, Save and Delete for several selected ones.
 * Home (home.js) uses its tools and row builder. See docs/CLIENT.md "Results".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var PAGE_ROWS = 60;
  var READ_LIMIT = 200; // GET /api/outputs/<kind> limit
  var ADDRESS_DELAY_MS = 200;
  // The output kinds listed here and on Home: those whose screen opens one result by its address.
  var TOOLS = {
    speech: { name: 'Speak', icon: 'speak' },
    music: { name: 'Music', icon: 'music' },
    synth_sound: { name: 'Synth Sound', icon: 'synth-sound' },
    image: { name: 'Image', icon: 'image' },
    upscale: { name: 'Enlarge', icon: 'enlarge' },
    video_upscale: { name: 'Enlarge · Video', icon: 'video' },
    cutout: { name: 'Cut Out', icon: 'cutout' },
    video_cutout: { name: 'Cut Out · Video', icon: 'video' },
    colorize: { name: 'Colorize', icon: 'colorize' },
    blur: { name: 'Blur Background', icon: 'blur' },
    moving_photo: { name: 'Moving 3D Photo', icon: 'moving-photo' },
    detect: { name: 'Find Objects', icon: 'detect' },
    video_detect: { name: 'Find Objects · Video', icon: 'video' },
    erase: { name: 'Erase', icon: 'erase' },
    describe: { name: 'Describe Pictures', icon: 'describe' },
    transcript: { name: 'Transcribe', icon: 'microphone' },
    translation: { name: 'Translate', icon: 'translate' },
    video_subtitle: { name: 'Add subtitles', icon: 'video' },
    sort_texts: { name: 'Sort Texts', icon: 'sort-texts' },
    text_labels: { name: 'Label Texts from Examples', icon: 'label-texts' },
    text_table: { name: 'Make a Table', icon: 'text-table' },
    text_search: { name: 'Search by Meaning', icon: 'search-texts' },
    column_prediction: { name: 'Predict a Column', icon: 'predict-column' },
    forecast: { name: 'Forecast a Column', icon: 'forecast' },
    find_duplicates: { name: 'Find Duplicates', icon: 'find-duplicates' },
    match_tables: { name: 'Match Two Tables', icon: 'match-tables' },
    stack_tables: { name: 'Put Tables Together', icon: 'stack-tables' },
    group_rows: { name: 'Group Rows', icon: 'group-rows' },
    unusual_rows: { name: 'Find Unusual Rows', icon: 'unusual-rows' },
    table_totals: { name: 'Totals of a Table', icon: 'table-totals' },
    photo_search: { name: 'Find Photos by Words', icon: 'find-photos' },
    similar_photos: { name: 'Find Similar Photos', icon: 'similar-photos' },
    animated_gif: { name: 'Animated GIF', icon: 'animated-gif' },
    sound_check: { name: 'Check a Sound', icon: 'sound-check' },
    sound_loudness: { name: 'Set the loudness', icon: 'speak' },
    sound_cut: { name: 'Cut a Sound', icon: 'sound-cut' },
    sound_noise: { name: 'Reduce Background Noise', icon: 'sound-noise' },
    sound_effect: { name: 'Add Echo or Room Sound', icon: 'sound-effect' },
    sound_mix: { name: 'Put Music behind a Voice', icon: 'sound-mix' }
  };

  var screen = byId('screen-results');
  var heading = byId('results-heading');
  var searchInput = byId('results-search');
  var toolSelect = byId('results-tool');
  var keptOnlyButton = byId('results-kept');
  var dayList = byId('results-days');
  var moreButton = byId('results-more');
  var clearButton = byId('results-clear');
  var selectButton = byId('results-select');
  var selectionBar = webui.cloneTemplate('tpl-recent-selection');
  var selectionStatus = webui.field(selectionBar, 'status');
  var selectionError = webui.field(selectionBar, 'error');
  var selectAllButton = selectionBar.querySelector('[data-action="select-all"]');
  var keepSelectedButton = selectionBar.querySelector('[data-action="keep-selected"]');
  var saveSelectedButton = selectionBar.querySelector('[data-action="save-selected"]');
  var deleteSelectedButton = selectionBar.querySelector('[data-action="delete-selected"]');
  // Per tool {list, results, total, reading, mustReadAgain, hasFailed}; results: {list, output, hash, searchText}.
  var readers = webui.taskScreen.resultLists.filter(function (list) {
    return TOOLS[list.kind];
  }).map(function (list) {
    return { list: list, results: [], total: 0, reading: null, mustReadAgain: false, hasFailed: false };
  });
  var transcriptReader = readers.find(function (reader) {
    return reader.list.kind === 'transcript';
  });
  var filters = { kind: 'all', isKeptOnly: false, search: '' };
  var drawnMax = PAGE_ROWS;
  var hasFirstLists = false;    // every kind was read once, or its request failed
  var rowsByHash = new Map();   // result address -> its <li>
  var daysByDate = new Map();   // local date -> its <section>
  var addressTimer = 0;
  var isSelecting = false;      // the rows have checkboxes
  var selectedHashes = new Set(); // the addresses of the ticked results, also those not drawn
  var selectionRun = null;      // {verb, pos, total} while the ticked results are kept, saved or deleted
  var isAskingToDelete = false; // the question of deleteSelected is open
  var placeToRestore = null;    // {drawnMax, scrollTop, openedHash} of the history entry, until the rows are drawn

  // result: {list, output}, list one of webui.taskScreen.resultLists. The caller fills title and when.
  function createRow(result, hash) {
    var row = webui.cloneTemplate('tpl-home-result');
    var tool = TOOLS[result.list.kind];
    var icon = row.querySelector('.icon');
    var thumbnail = webui.field(row, 'thumbnail');
    var thumbnailUrl = result.list.thumbnailUrl(result.output);
    row.querySelector('a').href = hash;
    icon.querySelector('use').setAttribute('href', '#icon-' + tool.icon);
    webui.fillFields(row, { tool: tool.name });

    function showThumbnail(isShown) {
      thumbnail.hidden = !isShown;
      icon.classList.toggle('d-none', isShown);
    }

    if (thumbnailUrl) {
      thumbnail.addEventListener('error', function () {
        showThumbnail(false);
      });
      showThumbnail(true);
      thumbnail.src = thumbnailUrl;
    }
    return row;
  }

  // ------------------------------------------------------------ reading

  function searchTextOf(list, output) {
    return webui.taskScreen.outputSearchText(output) + '\n' + list.resultName(output).toLowerCase();
  }

  function transcripts() {
    return transcriptReader.results.map(function (result) {
      return result.output;
    });
  }

  function isSearchingTranscripts() {
    return filters.search.trim() !== '' && (filters.kind === 'all' || filters.kind === 'transcript');
  }

  function loadTranscriptTexts() {
    if (!screen.hidden && isSearchingTranscripts()) {
      webui.transcriptTexts.load(transcripts());
    }
  }

  function onTranscriptTexts() {
    transcriptReader.results.forEach(function (result) {
      result.searchText = searchTextOf(result.list, result.output);
    });
    // The rows found now must not push the one with the focus out of the drawn ones.
    var focused = focusedRow();
    var focusedHash = focused ? focused.querySelector('a').getAttribute('href') : '';
    if (focusedHash) {
      drawnMax = Math.max(drawnMax, 1 + matchingResults().findIndex(function (result) {
        return result.hash === focusedHash;
      }));
    }
    render();
  }

  function applyReply(reader, reply) {
    reader.hasFailed = false;
    reader.total = reply.total;
    reader.results = reply.outputs.map(function (output) {
      return {
        list: reader.list,
        output: output,
        hash: webui.outputHash(reader.list.kind, output.id),
        searchText: searchTextOf(reader.list, output)
      };
    });
  }

  // A call during a read asks for one more read after it; the promise ends with the last one.
  function read(reader) {
    if (reader.reading) {
      reader.mustReadAgain = true;
      return reader.reading;
    }
    reader.reading = webui.api.get('/api/outputs/' + reader.list.kind + '?limit=' + READ_LIMIT).then(function (reply) {
      // A reply asked for before a deletion would bring the deleted result back.
      if (!reader.mustReadAgain) {
        applyReply(reader, reply);
      }
    }, function () {
      reader.hasFailed = true;
    }).then(function () {
      reader.reading = null;
      if (reader.mustReadAgain) {
        reader.mustReadAgain = false;
        return read(reader);
      }
      if (reader === transcriptReader) {
        loadTranscriptTexts();
      }
      render();
    });
    return reader.reading;
  }

  function readAll() {
    return Promise.all(readers.map(read)).then(function () {
      hasFirstLists = true;
      render();
    });
  }

  function retryFailed() {
    var retryButton = byId('results-retry');
    webui.setDisabledReason(retryButton, 'reading', true);
    Promise.all(readers.filter(function (reader) {
      return reader.hasFailed;
    }).map(read)).then(function () {
      var hadFocus = document.activeElement === retryButton || document.activeElement === document.body;
      webui.setDisabledReason(retryButton, 'reading', '');
      if (screen.hidden) {
        return;
      }
      if (byId('results-problem').hidden) {
        webui.announce('All results were read.');
      } else {
        webui.announce(byId('results-problem-text').textContent);
      }
      if (hadFocus) {
        (byId('results-problem').hidden ? heading : retryButton).focus({ preventScroll: true });
      }
    });
  }

  // ------------------------------------------------------------ filters and address

  function hasFilters() {
    return filters.kind !== 'all' || filters.isKeptOnly || filters.search.trim() !== '';
  }

  function addressOfFilters() {
    return '#results' + (hasFilters() ? '/' + filters.kind + '/' + (filters.isKeptOnly ? 'kept' : 'all') +
      (filters.search ? '/' + encodeURIComponent(filters.search) : '') : '');
  }

  function decoded(text) {
    try {
      return decodeURIComponent(text);
    } catch (error) {
      return text; // an address typed by hand
    }
  }

  // place: what Back restores, null for the top of the list.
  function writeAddress(place) {
    window.clearTimeout(addressTimer);
    if (!screen.hidden && /^#results(\/|$)/.test(window.location.hash)) {
      window.history.replaceState({ resultsPlace: place }, '', addressOfFilters());
    }
  }

  function readAddress(subPath) {
    filters.kind = Object.keys(TOOLS).indexOf(subPath[0]) >= 0 ? subPath[0] : 'all';
    filters.isKeptOnly = subPath[1] === 'kept';
    filters.search = decoded(subPath.slice(2).join('/'));
    searchInput.value = filters.search;
    toolSelect.value = filters.kind;
  }

  function onFilterChange() {
    drawnMax = PAGE_ROWS;
    placeToRestore = null;
    loadTranscriptTexts();
    render();
  }

  function onSearchInput() {
    filters.search = searchInput.value;
    window.clearTimeout(addressTimer);
    addressTimer = window.setTimeout(writeAddress, ADDRESS_DELAY_MS, null);
    onFilterChange();
  }

  function clearFilters() {
    readAddress([]);
    writeAddress(null);
    onFilterChange();
    searchInput.focus();
  }

  // ------------------------------------------------------------ drawing

  function matchingResults() {
    var words = webui.searchWords(filters.search);
    var results = [];
    readers.forEach(function (reader) {
      if (filters.kind === 'all' || filters.kind === reader.list.kind) {
        results = results.concat(reader.results.filter(function (result) {
          return (!filters.isKeptOnly || result.output.kept_by_user) && webui.matchesWords(result.searchText, words);
        }));
      }
    });
    return results.sort(function (resultA, resultB) {
      return resultB.output.created_ms - resultA.output.created_ms;
    });
  }

  // "Speak", "Speak and Music", "Speak, Music and Image".
  function toolNames(shownReaders) {
    var names = shownReaders.map(function (reader) {
      return TOOLS[reader.list.kind].name;
    });
    return names.slice(0, -1).join(', ') + (names.length > 1 ? ' and ' : '') + names[names.length - 1];
  }

  function countResults() {
    return readers.reduce(function (sum, reader) {
      return sum + reader.results.length;
    }, 0);
  }

  function renderNotes(matchCount) {
    var resultCount = countResults();
    var failed = readers.filter(function (reader) {
      return reader.hasFailed;
    });
    var cut = readers.filter(function (reader) {
      return reader.total > reader.results.length && reader.results.length > 0 &&
        (filters.kind === 'all' || filters.kind === reader.list.kind);
    });
    var countText = matchCount + (hasFilters() ? ' of ' + resultCount : '') + (resultCount === 1 ? ' result' : ' results');
    webui.setTextIfChanged(byId('results-status'), resultCount === 0 ? '' : matchCount === 0 ? 'No matches' : countText);
    webui.setTextIfChanged(byId('results-limit'), cut.length === 0 ? ''
      : 'Shows the newest ' + READ_LIMIT + ' results of ' + toolNames(cut) + '.');
    webui.setTextIfChanged(byId('results-problem-text'), failed.length === 0 ? ''
      : toolNames(failed) + ' results could not be read.');
    byId('results-problem').hidden = failed.length === 0;
    webui.setTextIfChanged(byId('results-hint'),
      isSearchingTranscripts() ? webui.transcriptTexts.hintText(transcripts()) : '');
    byId('results-empty').hidden = resultCount > 0 || failed.length > 0;
    clearButton.hidden = !hasFilters();
    keptOnlyButton.setAttribute('aria-pressed', String(filters.isKeptOnly));
  }

  // The text around a found word that the row does not show; also hides the line again.
  function renderExcerpt(row, result, words) {
    var excerpt = result.list.kind !== 'transcript' ? ''
      : webui.transcriptTexts.excerpt(result.output, words, ['title', 'tool', 'when'].map(function (name) {
        return webui.field(row, name).textContent;
      }).join('\n'));
    webui.fillFields(row, { excerpt: excerpt });
    webui.field(row, 'excerpt').hidden = !excerpt;
  }

  function daySection(date, title) {
    var section = daysByDate.get(date) || webui.cloneTemplate('tpl-results-day');
    webui.fillFields(section, { day: title.charAt(0).toUpperCase() + title.slice(1) });
    return section;
  }

  // The drawn rows by day; a row and a day that stay keep their elements.
  function renderDays(results) {
    var nowMs = webui.jobs.serverNow();
    var words = webui.searchWords(filters.search);
    var shownRows = new Map();
    var shownDays = new Map();
    var rowsByDate = new Map();
    results.forEach(function (result) {
      var created = new Date(result.output.created_ms);
      var date = created.toDateString();
      var row = rowsByHash.get(result.hash) || createRow(result, result.hash);
      webui.fillFields(row, {
        title: result.list.resultName(result.output),
        when: created.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
      });
      webui.field(row, 'kept').hidden = !result.output.kept_by_user;
      renderExcerpt(row, result, words);
      if (!shownDays.has(date)) {
        shownDays.set(date, daySection(date, webui.classifiers.addedText(result.output.created_ms, nowMs)));
        rowsByDate.set(date, []);
      }
      rowsByDate.get(date).push(row);
      shownRows.set(result.hash, row);
    });
    // What goes leaves first, so that placeRows moves nothing else, which would lose the focus.
    rowsByHash.forEach(function (row, hash) {
      if (!shownRows.has(hash)) {
        row.remove();
      }
    });
    daysByDate.forEach(function (section, date) {
      if (!shownDays.has(date)) {
        section.remove();
      }
    });
    rowsByHash = shownRows;
    daysByDate = shownDays;
    webui.placeRows(dayList, Array.from(shownDays.values()));
    shownDays.forEach(function (section, date) {
      webui.placeRows(section.querySelector('ul'), rowsByDate.get(date));
    });
  }

  function rows() {
    return Array.from(dayList.querySelectorAll('li'));
  }

  function focusedRow() {
    return dayList.contains(document.activeElement) ? document.activeElement.closest('li') : null;
  }

  // Focuses the link, or with isCheckbox the checkbox, of the row at rowPos, else of the last row.
  function focusRow(rowPos, isCheckbox) {
    var row = rows()[Math.min(rowPos, rows().length - 1)];
    var target = row && ((isCheckbox && row.querySelector('input')) || row.querySelector('a'));
    (target || heading).focus({ preventScroll: true });
  }

  function restorePlace() {
    var place = placeToRestore;
    var openedRow = rowsByHash.get(place.openedHash);
    placeToRestore = null;
    if (openedRow && (document.activeElement === heading || document.activeElement === document.body)) {
      openedRow.querySelector('a').focus({ preventScroll: true });
    }
    byId('app-main').scrollTop = place.scrollTop;
  }

  function render() {
    if (!hasFirstLists || screen.hidden) {
      return;
    }
    var focusedPos = rows().indexOf(focusedRow());
    var isCheckboxFocused = focusedPos >= 0 && document.activeElement.matches('input');
    var results = matchingResults();
    renderNotes(results.length);
    renderDays(results.slice(0, drawnMax));
    moreButton.hidden = results.length <= drawnMax;
    byId('results-reading').hidden = true;
    renderSelection();
    if (focusedPos >= 0 && !dayList.contains(document.activeElement)) {
      focusRow(focusedPos, isCheckboxFocused);
    }
    if (placeToRestore) {
      restorePlace();
    }
  }

  function showMore() {
    var firstNewPos = drawnMax;
    drawnMax += PAGE_ROWS;
    render();
    focusRow(firstNewPos, false);
  }

  // ------------------------------------------------------------ several results

  // The ticked results in list order.
  function selectedResults() {
    return readers.reduce(function (results, reader) {
      return results.concat(reader.results);
    }, []).filter(function (result) {
      return selectedHashes.has(result.hash);
    }).sort(function (resultA, resultB) {
      return resultB.output.created_ms - resultA.output.created_ms;
    });
  }

  function hiddenCountOf(selected) {
    return selected.filter(function (result) {
      return !rowsByHash.has(result.hash);
    }).length;
  }

  function isNotKept(result) {
    return !result.output.kept_by_user;
  }

  // "Deleting 2 of 3…", or the count of the ticks.
  function selectionText(selected) {
    return selectionRun ? selectionRun.verb + ' ' + selectionRun.pos + ' of ' + selectionRun.total + '…'
      : webui.taskScreen.selectionCountText(selected.length, hiddenCountOf(selected));
  }

  function renderCheckbox(row, hash) {
    var label = row.querySelector('.row-select');
    if (!isSelecting) {
      if (label) {
        label.remove();
      }
      return;
    }
    if (!label) {
      label = webui.cloneTemplate('tpl-row-select');
      row.prepend(label);
    }
    label.firstElementChild.setAttribute('aria-label', 'Select ' + webui.field(row, 'title').textContent);
    label.firstElementChild.checked = selectedHashes.has(hash);
    label.firstElementChild.disabled = selectionRun !== null;
  }

  // The bar above the list and the checkbox of every drawn row; a tick of a result that is gone goes too.
  function renderSelection() {
    var selected = selectedResults();
    selectedHashes = new Set(selected.map(function (result) {
      return result.hash;
    }));
    selectButton.hidden = isSelecting || (countResults() < 2 && document.activeElement !== selectButton);
    selectionBar.hidden = !isSelecting;
    webui.setTextIfChanged(selectionStatus, isSelecting ? selectionText(selected) : '');
    selectionBar.querySelectorAll('button').forEach(function (button) {
      button.disabled = selectionRun !== null;
    });
    if (!selectionRun) {
      keepSelectedButton.disabled = !selected.some(isNotKept);
      saveSelectedButton.disabled = selected.length === 0;
      deleteSelectedButton.disabled = selected.length === 0;
    }
    rowsByHash.forEach(renderCheckbox);
  }

  function onSelectionChange() {
    webui.setAlertText(selectionError, '');
    renderSelection();
  }

  function setSelecting(isOn) {
    isSelecting = isOn;
    selectedHashes.clear();
    onSelectionChange();
  }

  // rowPos: the row that gets the focus when Select is hidden.
  function endSelection(rowPos) {
    setSelecting(false);
    if (selectButton.hidden) {
      focusRow(rowPos, false);
    } else {
      selectButton.focus();
    }
  }

  // Leaving the screen ends the selection, during a run only when the run ends.
  function endSelectionOfHiddenScreen() {
    if (screen.hidden && isSelecting && !selectionRun) {
      setSelecting(false);
    }
  }

  // A user who went on to a row, the search or another screen during a run stays there.
  function hasFreeFocus() {
    var focused = document.activeElement;
    return !screen.hidden && (!focused || focused === document.body || selectionBar.contains(focused));
  }

  function focusBarButton(button) {
    (button.disabled ? selectAllButton : button).focus({ preventScroll: true });
  }

  // Awaits step(result) for each result in turn; a lost connection ends the run. Returns {done, firstError}.
  async function runSelection(verb, results, step) {
    var done = [];
    var firstError = null;
    webui.setAlertText(selectionError, '');
    for (var pos = 0; pos < results.length; pos += 1) {
      selectionRun = { verb: verb, pos: pos + 1, total: results.length };
      renderSelection();
      try {
        await step(results[pos]);
        done.push(results[pos]);
      } catch (error) {
        firstError = firstError || error;
        if (error.isConnectionError) {
          break;
        }
      }
    }
    selectionRun = null;
    return { done: done, firstError: firstError };
  }

  // Calls the change function of each tool's list (forgetOutputs, replaceOutputs) once with its outputs.
  function updateToolLists(functionName, kindsWithOutputs) {
    readers.forEach(function (reader) {
      var outputs = kindsWithOutputs.filter(function (item) {
        return item.list === reader.list;
      }).map(function (item) {
        return item.output;
      });
      if (outputs.length > 0) {
        reader.list[functionName](outputs);
        read(reader);
      }
    });
  }

  // A read during the run may have replaced the results of the readers, hence the comparison by address.
  function forgetResults(gone) {
    var goneHashes = new Set(gone.map(function (result) {
      return result.hash;
    }));
    readers.forEach(function (reader) {
      var countBefore = reader.results.length;
      reader.results = reader.results.filter(function (result) {
        return !goneHashes.has(result.hash);
      });
      reader.total -= countBefore - reader.results.length;
    });
    updateToolLists('forgetOutputs', gone);
  }

  function showPartialFailure(run, total, participle) {
    var reason = run.firstError.status === 404 ? 'This result is no longer on the server.' : run.firstError.message;
    var text = webui.taskScreen.partialFailureText(run.done.length, total, participle, reason);
    webui.setAlertText(selectionError, text, run.firstError.code);
    if (screen.hidden) {
      webui.announce(text);
    }
  }

  // Sets Keep on; the ticks stay.
  async function keepSelected() {
    var results = selectedResults().filter(isNotKept);
    var gone = [];
    var run = await runSelection('Keeping', results, async function (result) {
      try {
        result.output = await result.list.requestKeep(result.output.id, true);
      } catch (error) {
        if (error.status === 404) {
          gone.push(result);
        }
        throw error;
      }
    });
    var isFocusFree = hasFreeFocus();
    var keptByHash = new Map(run.done.map(function (result) {
      return [result.hash, result.output];
    }));
    readers.forEach(function (reader) {
      reader.results.forEach(function (result) {
        result.output = keptByHash.get(result.hash) || result.output;
      });
    });
    updateToolLists('replaceOutputs', run.done);
    forgetResults(gone);
    render();
    renderSelection();
    if (run.firstError) {
      showPartialFailure(run, results.length, 'kept');
    } else {
      webui.announce(results.length + ' kept.' + (results.some(function (result) {
        return webui.taskScreen.recordingOf(result.output);
      }) ? ' All sections of a recording are kept together.' : ''));
      endSelectionOfHiddenScreen();
    }
    if (isFocusFree) {
      focusBarButton(keepSelectedButton);
    }
  }

  // The page cannot know whether the browser took a file.
  async function saveSelected() {
    var results = selectedResults();
    webui.announce(webui.taskScreen.savingText(results.length));
    var run = await runSelection('Saving', results, async function (result) {
      if (result.list.saveFile) {
        // A table is read first, which can fail.
        await result.list.saveFile(result.output);
      } else {
        webui.taskScreen.saveUrl(result.output.url, result.list.fileName(result.output));
      }
      await webui.taskScreen.waitBetweenSaves();
    });
    var isFocusFree = hasFreeFocus();
    renderSelection();
    if (run.firstError) {
      showPartialFailure(run, results.length, 'saved');
    } else {
      endSelectionOfHiddenScreen();
    }
    if (isFocusFree) {
      focusBarButton(saveSelectedButton);
    }
  }

  async function deleteSelected() {
    // Enter pressed twice on Delete reaches this again before the dialog has the focus.
    if (isAskingToDelete) {
      return;
    }
    var results = selectedResults();
    isAskingToDelete = true;
    var isAccepted = await webui.confirm(results.length === 1
      ? results[0].list.deletionQuestion(results[0].output)
      : webui.taskScreen.severalDeletionQuestion(results.map(function (result) {
        return result.output;
      }), 'results', hiddenCountOf(results)));
    isAskingToDelete = false;
    if (!isAccepted) {
      focusBarButton(deleteSelectedButton);
      return;
    }
    var run = await runSelection('Deleting', results, function (result) {
      return result.list.requestDeletion(result.output);
    });
    var isFocusFree = hasFreeFocus();
    var firstRowPos = run.done.length > 0 ? Math.max(0, rows().indexOf(rowsByHash.get(run.done[0].hash))) : 0;
    forgetResults(run.done);
    render();
    if (run.firstError) {
      renderSelection();
      showPartialFailure(run, results.length, 'deleted');
      if (isFocusFree) {
        focusBarButton(deleteSelectedButton);
      }
      return;
    }
    webui.announce(results.length + ' deleted.');
    if (isFocusFree) {
      endSelection(firstRowPos);
    } else {
      setSelecting(false);
    }
  }

  function wireSelection() {
    keepSelectedButton.hidden = false;
    dayList.before(selectionBar);
    selectButton.addEventListener('click', function () {
      setSelecting(true);
      selectAllButton.focus();
    });
    selectAllButton.addEventListener('click', function () {
      rowsByHash.forEach(function (row, hash) {
        selectedHashes.add(hash);
      });
      onSelectionChange();
    });
    keepSelectedButton.addEventListener('click', keepSelected);
    saveSelectedButton.addEventListener('click', saveSelected);
    deleteSelectedButton.addEventListener('click', deleteSelected);
    selectionBar.querySelector('[data-action="end-selection"]').addEventListener('click', function () {
      endSelection(0);
    });
    dayList.addEventListener('change', function (event) {
      var hash = event.target.closest('li').querySelector('a').getAttribute('href');
      if (event.target.checked) {
        selectedHashes.add(hash);
      } else {
        selectedHashes.delete(hash);
      }
      onSelectionChange();
    });
  }

  // isEntering: from another screen, or at page load.
  function openScreen(subPath, isEntering) {
    placeToRestore = (window.history.state && window.history.state.resultsPlace) || null;
    drawnMax = placeToRestore ? placeToRestore.drawnMax : PAGE_ROWS;
    readAddress(subPath);
    if (!isEntering) {
      byId('app-main').scrollTop = 0;
    }
    loadTranscriptTexts();
    render();
    if (isEntering) {
      readAll();
    }
  }

  Object.keys(TOOLS).forEach(function (kind) {
    toolSelect.add(new Option(TOOLS[kind].name, kind));
  });
  searchInput.addEventListener('input', onSearchInput);
  searchInput.addEventListener('keydown', function (event) {
    if (event.key === 'Escape' && searchInput.value && !event.isComposing) {
      event.preventDefault();
      searchInput.value = '';
      onSearchInput();
    }
  });
  toolSelect.addEventListener('change', function () {
    filters.kind = toolSelect.value;
    writeAddress(null);
    onFilterChange();
  });
  keptOnlyButton.addEventListener('click', function () {
    filters.isKeptOnly = !filters.isKeptOnly;
    writeAddress(null);
    onFilterChange();
  });
  clearButton.addEventListener('click', clearFilters);
  moreButton.addEventListener('click', showMore);
  byId('results-retry').addEventListener('click', retryFailed);
  webui.bindSearchShortcut(screen, searchInput);
  wireSelection();

  // Any link, also one of the navigation, may leave the screen: Back comes to this place.
  document.addEventListener('click', function (event) {
    var link = event.target.closest && event.target.closest('a[href^="#"]');
    if (link && !screen.hidden) {
      writeAddress({
        drawnMax: drawnMax,
        scrollTop: byId('app-main').scrollTop,
        openedHash: dayList.contains(link) ? link.getAttribute('href') : ''
      });
    }
  }, true);

  document.addEventListener('webui:route', function (event) {
    window.clearTimeout(addressTimer);
    if (event.detail.screenName === 'results') {
      openScreen(event.detail.subPath, event.detail.isScreenChange);
    } else {
      endSelectionOfHiddenScreen();
    }
  });
  readers.forEach(function (reader) {
    var hasFirstRead = false; // at page load the screen reads each kind itself
    reader.list.firstRead.then(function () {
      hasFirstRead = true;
    });
    document.addEventListener('webui:outputs', function (event) {
      if (event.detail.kind === reader.list.kind && hasFirstRead && !screen.hidden) {
        read(reader);
      }
    });
  });

  document.addEventListener('webui:transcript-texts', onTranscriptTexts);

  webui.results = { TOOLS: TOOLS, createRow: createRow };

  // The first webui:route came before this script.
  if (!screen.hidden) {
    openScreen(screen.dataset.route.split('/'), true);
  }
})();
