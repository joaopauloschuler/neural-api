/*
 * results.js -- the Results screen ("All results"): the outputs of every task screen in
 * one list by day, with a search, a tool choice and Kept only, all held in the address.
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
    detect: { name: 'Find Objects', icon: 'detect' },
    transcript: { name: 'Transcribe', icon: 'microphone' }
  };

  var screen = byId('screen-results');
  var heading = byId('results-heading');
  var searchInput = byId('results-search');
  var toolSelect = byId('results-tool');
  var keptOnlyButton = byId('results-kept');
  var dayList = byId('results-days');
  var moreButton = byId('results-more');
  var clearButton = byId('results-clear');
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
    var focusedHash = dayList.contains(document.activeElement) ? document.activeElement.getAttribute('href') : '';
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
      applyReply(reader, reply);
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

  function renderNotes(matchCount) {
    var resultCount = readers.reduce(function (sum, reader) {
      return sum + reader.results.length;
    }, 0);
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

  function rowLinks() {
    return Array.from(dayList.querySelectorAll('a'));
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
    var focusedPos = rowLinks().indexOf(document.activeElement);
    var results = matchingResults();
    renderNotes(results.length);
    renderDays(results.slice(0, drawnMax));
    moreButton.hidden = results.length <= drawnMax;
    byId('results-reading').hidden = true;
    if (focusedPos >= 0 && !dayList.contains(document.activeElement)) {
      (rowLinks()[Math.min(focusedPos, rowLinks().length - 1)] || heading).focus({ preventScroll: true });
    }
    if (placeToRestore) {
      restorePlace();
    }
  }

  function showMore() {
    var firstNewPos = drawnMax;
    drawnMax += PAGE_ROWS;
    render();
    (rowLinks()[firstNewPos] || heading).focus({ preventScroll: true });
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
