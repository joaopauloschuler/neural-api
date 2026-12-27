// Presentation only: shows the screen named by the URL hash.
(function () {
  'use strict';

  var DEFAULT_SCREEN = 'home';
  // The groups of "All screens". Every screen without data-parent-screen is in one of them.
  var PANEL_GROUPS = [
    { title: 'Home and chat', screens: ['home', 'chat', 'coder', 'results'] },
    { title: 'Texts', screens: ['translate', 'sort-texts', 'label-texts', 'text-table', 'search-texts'] },
    { title: 'Tables', screens: ['predict-column', 'forecast', 'find-duplicates', 'match-tables', 'stack-tables', 'group-rows',
      'unusual-rows', 'table-totals', 'chart-table'] },
    { title: 'Speech and sound', screens: ['speak', 'transcribe', 'music', 'synth-music', 'synth-sound', 'sound-check', 'sound-cut',
      'sound-noise', 'sound-effect', 'sound-mix'] },
    { title: 'Pictures and video', screens: ['image', 'enlarge', 'cutout', 'colorize', 'blur', 'moving-photo', 'detect', 'erase', 'describe',
      'find-photos', 'similar-photos', 'animated-gif'] },
    { title: 'Training and models', screens: ['classifiers', 'datasets', 'checkpoints', 'dependencies'] }
  ];
  var wideWindow = window.matchMedia('(min-width: 992px)');
  var nav = document.getElementById('screen-nav');
  var screenLinks = nav.querySelectorAll('[data-screen-link]');
  var scrollLeftButton = document.getElementById('screen-nav-left');
  var scrollRightButton = document.getElementById('screen-nav-right');
  var allButton = document.getElementById('screens-open');
  var panelList = document.getElementById('screens-list');

  // "All screens": one link per screen of PANEL_GROUPS, with the icon of its link in the bar.
  function buildPanelList() {
    PANEL_GROUPS.forEach(function (group, groupPos) {
      var heading = document.createElement('h3');
      heading.id = 'screens-group-' + groupPos;
      heading.textContent = group.title;
      var list = document.createElement('ul');
      list.setAttribute('aria-labelledby', heading.id);
      group.screens.forEach(function (screenName) {
        var item = document.createElement('li');
        item.innerHTML = '<a><svg class="icon" aria-hidden="true"><use/></svg><span></span></a>';
        item.firstChild.href = '#' + screenName;
        item.querySelector('use').setAttribute('href',
          nav.querySelector('[data-screen-link="' + screenName + '"] use').getAttribute('href'));
        item.querySelector('span').textContent =
          document.querySelector('[data-screen="' + screenName + '"]').dataset.screenTitle;
        list.appendChild(item);
      });
      var section = document.createElement('div');
      section.append(heading, list);
      panelList.appendChild(section);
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

  function fitPriority(link) {
    if (link.hasAttribute('aria-current')) {
      return 0;
    }
    if (link === document.activeElement) {
      return 1;
    }
    return link.hasAttribute('data-nav-first') ? 2 : 3;
  }

  // One row beside the brand and Activity: marks the links that do not fit with data-overflow.
  function fitLinks() {
    scrollLeftButton.hidden = scrollRightButton.hidden = true;
    var links = Array.from(screenLinks).sort(function (a, b) { return fitPriority(a) - fitPriority(b); });
    var gap = parseFloat(window.getComputedStyle(nav).columnGap);
    var room = nav.getBoundingClientRect().width + gap;
    var widths = links.map(function (link) { return link.getBoundingClientRect().width + gap; });
    links.forEach(function (link, linkPos) {
      room -= widths[linkPos];
      link.toggleAttribute('data-overflow', room < 0);
    });
  }

  function arrangeLinks() {
    screenLinks.forEach(function (link) { link.removeAttribute('data-overflow'); });
    if (wideWindow.matches) {
      fitLinks();
    } else {
      revealCurrentScreen();
    }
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
    arrangeLinks();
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
  wideWindow.addEventListener('change', arrangeLinks);
  // A window or an Activity button of another width leaves another room for the links.
  new ResizeObserver(arrangeLinks).observe(nav.parentElement);
  window.addEventListener('hashchange', function () {
    showScreenFromHash(true);
  });
  buildPanelList();
  showScreenFromHash(false);
})();
