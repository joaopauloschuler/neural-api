/*
 * home.js -- "Recent results" on Home: the newest outputs of the task screens
 * (webui.taskScreen.resultLists), each a link to the result on its screen. Home sends
 * no request of its own; the tiles are checkpoints.js. See docs/CLIENT.md "Home".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var MAX_RESULTS = 6;
  var MINUTE_MS = 60 * 1000;
  var HOUR_MS = 60 * MINUTE_MS;
  var results = webui.results; // results.js: the tools and the row builder

  var section = byId('home-results');
  var resultList = byId('home-result-list');
  var rowsByHash = new Map();   // result address -> its <li>
  var hasFirstLists = false;    // every list was read once, or its request failed

  // "just now", "12 min ago", "3 h ago", then "yesterday" or the date.
  function ageText(createdMs, nowMs) {
    var ageMs = nowMs - createdMs;
    if (ageMs < MINUTE_MS) {
      return 'just now';
    }
    if (ageMs < HOUR_MS) {
      return Math.floor(ageMs / MINUTE_MS) + ' min ago';
    }
    return ageMs < 24 * HOUR_MS ? Math.floor(ageMs / HOUR_MS) + ' h ago'
      : webui.classifiers.addedText(createdMs, nowMs);
  }

  // Each list is newest first already.
  function newestResults() {
    var newest = [];
    webui.taskScreen.resultLists.forEach(function (list) {
      if (results.TOOLS[list.kind]) {
        list.outputs().slice(0, MAX_RESULTS).forEach(function (output) {
          newest.push({ list: list, output: output });
        });
      }
    });
    return newest.sort(function (resultA, resultB) {
      return resultB.output.created_ms - resultA.output.created_ms;
    }).slice(0, MAX_RESULTS);
  }

  // Only while Home shows, so that a hidden Home loads no thumbnails.
  function render() {
    if (!hasFirstLists || byId('screen-home').hidden) {
      return;
    }
    var hadFocus = resultList.contains(document.activeElement);
    var nowMs = webui.jobs.serverNow();
    var shownRows = new Map();
    newestResults().forEach(function (result) {
      var hash = webui.outputHash(result.list.kind, result.output.id);
      var row = rowsByHash.get(hash) || results.createRow(result, hash);
      webui.fillFields(row, {
        title: result.list.resultName(result.output),
        when: ageText(result.output.created_ms, nowMs)
      });
      shownRows.set(hash, row);
    });
    // The rows that go leave first, so that placeRows moves no other row, which would lose the focus.
    rowsByHash.forEach(function (row, hash) {
      if (!shownRows.has(hash)) {
        row.remove();
      }
    });
    rowsByHash = shownRows;
    webui.placeRows(resultList, Array.from(shownRows.values()));
    section.hidden = shownRows.size === 0;
    if (hadFocus && !resultList.contains(document.activeElement)) {
      (resultList.querySelector('li:last-child a') || byId('home-heading')).focus({ preventScroll: true });
    }
  }

  document.addEventListener('webui:outputs', render);
  document.addEventListener('webui:route', render);
  // Every read of the jobs list also moves the ages on.
  webui.jobs.subscribe(render);
  // The lists arrive one by one: drawn earlier, the links would move under the pointer.
  Promise.all(webui.taskScreen.resultLists.map(function (list) {
    return list.firstRead;
  })).then(function () {
    hasFirstLists = true;
    render();
  });
})();
