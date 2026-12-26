// Presentation only: shows the screen named by the URL hash.
(function () {
  'use strict';

  var DEFAULT_SCREEN = 'home';
  var nav = document.getElementById('screen-nav');
  var screenLinks = nav.querySelectorAll('[data-screen-link]');
  var scrollLeftButton = document.getElementById('screen-nav-left');
  var scrollRightButton = document.getElementById('screen-nav-right');
  var allButton = document.getElementById('screens-open');
  var panelList = document.getElementById('screens-list');

  function addPanelLink(screen, iconHref) {
    var item = document.createElement('li');
    item.innerHTML = '<a><svg class="icon" aria-hidden="true"><use/></svg><span></span></a>';
    item.firstChild.href = '#' + screen.dataset.screen;
    item.querySelector('use').setAttribute('href', iconHref);
    item.querySelector('span').textContent = screen.dataset.screenTitle;
    panelList.appendChild(item);
  }

  // "All screens": the screens of the bar's links in their order, also of a hidden link, then the screens without one,
  // but not one opened from another screen (data-parent-screen).
  function buildPanelList() {
    var otherScreens = Array.from(document.querySelectorAll('[data-screen]'));
    screenLinks.forEach(function (link) {
      var screen = document.querySelector('[data-screen="' + link.dataset.screenLink + '"]');
      otherScreens.splice(otherScreens.indexOf(screen), 1);
      addPanelLink(screen, link.querySelector('use').getAttribute('href'));
    });
    otherScreens.forEach(function (screen) {
      if (!screen.dataset.parentScreen) {
        addPanelLink(screen, '#icon-settings');
      }
    });
  }

  function markCurrent(link, isCurrent) {
    if (isCurrent) {
      link.setAttribute('aria-current', 'page');
    } else {
      link.removeAttribute('aria-current');
    }
  }

  function updateScrollButtons() {
    scrollLeftButton.setAttribute('aria-disabled', nav.scrollLeft <= 0);
    scrollRightButton.setAttribute('aria-disabled', nav.scrollLeft + nav.clientWidth >= nav.scrollWidth - 1);
  }

  // Keep the page in place. If the rest of the row fits, show those choices together.
  function revealChoice(row, choice) {
    if (row.scrollWidth <= row.clientWidth) {
      return;
    }
    var left = choice.offsetLeft;
    var fitsToEnd = row.scrollWidth - left <= row.clientWidth;
    if (fitsToEnd || left < row.scrollLeft || left + choice.offsetWidth > row.scrollLeft + row.clientWidth) {
      row.scrollLeft = left;
    }
  }

  function revealCurrentScreen() {
    nav.style.removeProperty('--screen-link-width');
    var fits = nav.scrollWidth <= nav.parentElement.clientWidth - allButton.offsetWidth;
    scrollLeftButton.hidden = scrollRightButton.hidden = fits;
    if (fits) {
      return;
    }
    // Fit a whole number of links between the scroll buttons, allowing for the widest label.
    var widest = Math.max.apply(null, Array.from(screenLinks, function (link) { return link.offsetWidth; }));
    var visible = Math.max(1, Math.floor(nav.clientWidth / widest));
    nav.style.setProperty('--screen-link-width', (100 / visible) + '%');
    var current = nav.querySelector('[aria-current="page"]:not([hidden])');
    if (current) {
      revealChoice(nav, current);
    }
    updateScrollButtons();
  }

  function revealTask() {
    var selected = document.querySelector('[data-screen]:not([hidden]) .checkpoints-task-options :checked + label');
    if (selected) {
      revealChoice(selected.parentElement, selected);
    }
  }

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
      }
    });
    var linkedName = document.querySelector('[data-screen="' + screenName + '"]').dataset.parentScreen || screenName;
    screenLinks.forEach(function (link) {
      markCurrent(link, link.dataset.screenLink === linkedName);
    });
    panelList.querySelectorAll('a').forEach(function (link) {
      markCurrent(link, link.hash === '#' + linkedName);
    });
    revealCurrentScreen();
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
    revealTask();
  }

  [scrollLeftButton, scrollRightButton].forEach(function (button) {
    button.addEventListener('click', function () {
      nav.scrollLeft += button === scrollLeftButton ? -nav.clientWidth : nav.clientWidth;
    });
  });
  nav.addEventListener('scroll', updateScrollButtons);
  // Counts arrive after the route and can move a checked label out of view.
  var taskSize = new ResizeObserver(revealTask);
  document.querySelectorAll('.checkpoints-task-options').forEach(function (options) {
    options.addEventListener('focusin', revealTask);
    options.addEventListener('change', revealTask);
    taskSize.observe(options);
    options.querySelectorAll('label').forEach(function (label) { taskSize.observe(label); });
  });
  window.addEventListener('resize', revealCurrentScreen);
  window.addEventListener('hashchange', function () {
    showScreenFromHash(true);
  });
  buildPanelList();
  showScreenFromHash(false);
})();
