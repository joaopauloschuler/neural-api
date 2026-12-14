// Presentation only: shows the screen named by the URL hash.
(function () {
  'use strict';

  var DEFAULT_SCREEN = 'home';
  var APP_TITLE = 'CAI Neural API';

  // isScreenChange: the user moved to another screen, so its h1 takes the focus.
  function showScreenFromHash(isScreenChange) {
    var screenName = window.location.hash.replace('#', '');
    if (!document.querySelector('[data-screen="' + screenName + '"]')) {
      screenName = DEFAULT_SCREEN;
    }
    document.querySelectorAll('[data-screen]').forEach(function (screen) {
      var isCurrent = screen.dataset.screen === screenName;
      screen.hidden = !isCurrent;
      if (isCurrent) {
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
    document.getElementById('app-main').scrollTop = 0;
    var heading = document.querySelector('[data-screen="' + screenName + '"] h1');
    if (isScreenChange === true && heading) {
      heading.focus({ preventScroll: true });
    }
  }

  window.addEventListener('hashchange', function () {
    showScreenFromHash(true);
  });
  showScreenFromHash(false);
})();
