// Presentation only: shows the screen named by the URL hash.
(function () {
  'use strict';

  var DEFAULT_SCREEN = 'home';
  var APP_TITLE = 'CAI Neural API';

  // "#checkpoints/music" -> {screenName: 'checkpoints', subPath: ['music']};
  // a hash that names no screen is Home.
  function parseHash() {
    var parts = window.location.hash.replace(/^#/, '').split('/');
    var isKnown = Array.prototype.some.call(document.querySelectorAll('[data-screen]'), function (screen) {
      return screen.dataset.screen === parts[0];
    });
    return isKnown ? { screenName: parts[0], subPath: parts.slice(1) } : { screenName: DEFAULT_SCREEN, subPath: [] };
  }

  var shownScreenName = null;

  // isHashChange: the user moved; when the screen changed too, its h1 takes the focus.
  // The shown screen's data-route holds the sub-path ("music"); webui:route follows.
  function showScreenFromHash(isHashChange) {
    var route = parseHash();
    var screenName = route.screenName;
    var isScreenChange = isHashChange === true && screenName !== shownScreenName;
    shownScreenName = screenName;
    document.querySelectorAll('[data-screen]').forEach(function (screen) {
      var isCurrent = screen.dataset.screen === screenName;
      screen.hidden = !isCurrent;
      if (isCurrent) {
        screen.dataset.route = route.subPath.join('/');
        document.title = screen.dataset.screenTitle + ' · ' + APP_TITLE;
      }
    });
    document.querySelectorAll('#screen-nav [data-screen-link]').forEach(function (link) {
      if (link.dataset.screenLink === screenName) {
        link.setAttribute('aria-current', 'page');
      } else {
        link.removeAttribute('aria-current');
      }
    });
    var heading = document.querySelector('[data-screen="' + screenName + '"] h1');
    if (isScreenChange || isHashChange !== true) {
      document.getElementById('app-main').scrollTop = 0;
    }
    if (isScreenChange && heading) {
      heading.focus({ preventScroll: true });
    }
    document.dispatchEvent(new CustomEvent('webui:route', {
      detail: { screenName: screenName, subPath: route.subPath, isScreenChange: isScreenChange }
    }));
  }

  window.addEventListener('hashchange', function () {
    showScreenFromHash(true);
  });
  showScreenFromHash(false);
})();
