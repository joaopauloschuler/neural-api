// Presentation only: loaded in <head>, so the first paint already has the chosen colours.
// Dark unless the user chose light colours (localStorage 'webui.theme'); #theme-toggle switches.
(function () {
  'use strict';

  var STORAGE_KEY = 'webui.theme';
  var BROWSER_BAR_COLOUR = { dark: '#212529', light: '#ffffff' };
  var TOGGLE_LABEL = { dark: 'Light colours', light: 'Dark colours' };

  function storedTheme() {
    try {
      return window.localStorage.getItem(STORAGE_KEY) === 'light' ? 'light' : 'dark';
    } catch (error) {
      return 'dark';
    }
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-bs-theme', theme);
    var themeColour = document.querySelector('meta[name="theme-color"]');
    if (themeColour) {
      themeColour.setAttribute('content', BROWSER_BAR_COLOUR[theme]);
    }
    var toggle = document.getElementById('theme-toggle');
    if (toggle) {
      toggle.textContent = TOGGLE_LABEL[theme];
    }
  }

  applyTheme(storedTheme());

  document.addEventListener('DOMContentLoaded', function () {
    applyTheme(storedTheme());
    document.getElementById('theme-toggle').addEventListener('click', function () {
      var theme = document.documentElement.getAttribute('data-bs-theme') === 'light' ? 'dark' : 'light';
      try {
        window.localStorage.setItem(STORAGE_KEY, theme);
      } catch (error) {
        // Storage refused (private window): the choice lasts until the page reloads.
      }
      applyTheme(theme);
    });
  });

  // A choice made in another tab of this page.
  window.addEventListener('storage', function (event) {
    if (event.key === STORAGE_KEY) {
      applyTheme(storedTheme());
    }
  });
})();
