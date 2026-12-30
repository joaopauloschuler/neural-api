(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var check = byId('dependencies-check');
  var message = byId('dependencies-message');
  var summaries = document.querySelectorAll('.dependencies-summary'); // the tile on Home and its copy
  var hasResults = false;
  var serverGeneration = 0;

  function focusHeading() {
    if (!byId('screen-dependencies').hidden) {
      byId('dependencies-heading').focus({ preventScroll: true });
    }
  }

  // An open dialog traps the shell's first focus attempt until its route listener closes it.
  window.addEventListener('hashchange', focusHeading);
  // Bootstrap ignores hide() while the Add Model dialog is opening.
  document.addEventListener('shown.bs.modal', function (event) {
    if (event.target.id === 'add-model-dialog' && !byId('screen-dependencies').hidden) {
      window.bootstrap.Modal.getInstance(event.target).hide();
      focusHeading();
    }
  });

  // Activity can open over System Dependencies itself, so no hashchange fires.
  byId('jobs-panel').addEventListener('click', function (event) {
    if (event.target.closest('a[href="#dependencies"]')) {
      focusHeading();
    }
  });

  function renderDependency(name, result) {
    var row = byId('dependency-' + name);
    var status = row.querySelector('.dependency-status');
    status.dataset.available = result.available;
    status.textContent = result.available ? 'Available' : 'Unavailable';
    row.querySelector('.dependency-version').textContent = result.version ? 'Version ' + result.version : 'Version unknown';
    row.querySelector('.dependency-detail').textContent = result.detail;
  }

  function showSummary(text) {
    summaries.forEach(function (summary) { summary.textContent = text; });
  }

  function renderResults(results) {
    renderDependency('ffmpeg', results.ffmpeg);
    renderDependency('openssl', results.openssl);
    var available = results.ffmpeg.available && results.openssl.available;
    summaries.forEach(function (summary) { summary.dataset.available = available; });
    message.textContent = available ? 'Both available' : 'Missing dependencies';
    showSummary(message.textContent);
    var install = byId('dependencies-install');
    install.querySelectorAll('[data-server-os]').forEach(function (instructions) {
      instructions.hidden = instructions.dataset.serverOs !== results.os;
    });
    install.hidden = false;
    hasResults = true;
  }

  // Routine system polls repeat the startup results, even after a manual check.
  webui.onSystem(function (system) {
    if (!hasResults && system.dependencies && !check.disabled) {
      renderResults(system.dependencies);
    }
  });

  document.addEventListener('webui:server-restart', function () {
    serverGeneration++;
    hasResults = false;
    check.disabled = false;
  });

  check.addEventListener('click', function () {
    var generation = serverGeneration;
    check.disabled = true;
    message.textContent = 'Checking…';
    webui.api.post('/api/system/dependencies', {}, { timeoutMs: 30000 }).then(function (results) {
      if (generation === serverGeneration) renderResults(results);
    }).catch(function (error) {
      if (generation !== serverGeneration) return;
      message.textContent = 'Check failed. ' + error.message + (hasResults ? ' Showing the last results.' : '');
      if (!hasResults) showSummary('Check failed');
    }).finally(function () {
      if (generation === serverGeneration) check.disabled = false;
    });
  });
})();
