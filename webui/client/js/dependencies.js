(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var check = byId('dependencies-check');
  var message = byId('dependencies-message');
  var hasResults = false;
  var serverGeneration = 0;

  // An open dialog traps the shell's first focus attempt until its route listener closes it.
  window.addEventListener('hashchange', function () {
    if (!byId('screen-dependencies').hidden) {
      byId('dependencies-heading').focus({ preventScroll: true });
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

  function renderResults(results) {
    renderDependency('ffmpeg', results.ffmpeg);
    renderDependency('openssl', results.openssl);
    var summary = byId('dependencies-summary');
    var available = results.ffmpeg.available && results.openssl.available;
    summary.dataset.available = available;
    summary.textContent = available ? 'Both available' : 'Missing dependencies';
    message.textContent = summary.textContent;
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
      if (!hasResults) byId('dependencies-summary').textContent = 'Check failed';
    }).finally(function () {
      if (generation === serverGeneration) check.disabled = false;
    });
  });
})();
