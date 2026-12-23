/*
 * background-choice.js -- the background behind a cut-out: a radio group with a swatch
 * per choice, shared by both modes of Cut Out (cutout.js and video-mode.js).
 * See docs/CLIENT.md "Background choice".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // "Green" for "green".
  function capitalized(text) {
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  // config: prefix, optional firstItem (an item shown before the colours) and onChange(item);
  // an item is {name, color, label}, label being the capitalised name by default.
  function createBackgroundChoice(config) {
    var list = byId(config.prefix + '-background-list');
    var radioName = config.prefix + '-background';
    var items = [];
    var hasColours = false;
    var chosen = config.firstItem || { name: '' };

    function itemNamed(name) {
      return items.filter(function (item) {
        return item.name === name;
      })[0] || null;
    }

    function addItem(item) {
      var label = document.createElement('label');
      var input = document.createElement('input');
      var swatch = document.createElement('span');
      label.className = 'background-choice-item';
      input.type = 'radio';
      input.name = radioName;
      input.value = item.name;
      input.checked = item.name === chosen.name;
      swatch.className = 'background-swatch';
      swatch.setAttribute('aria-hidden', 'true');
      swatch.style.background = item.color || '';
      label.appendChild(input);
      label.appendChild(swatch);
      label.appendChild(document.createTextNode(item.label || capitalized(item.name)));
      list.appendChild(label);
      items.push(item);
    }

    // Before the colours arrive, a name without an item waits for renderColours.
    function select(name) {
      var item = itemNamed(name) || (hasColours ? null : { name: name });
      if (!item) {
        return;
      }
      chosen = item;
      list.querySelectorAll('input').forEach(function (input) {
        input.checked = input.value === name;
      });
    }

    // Adds "limits.backgrounds" ([{name, color}]) once; an unknown choice becomes the first item.
    function renderColours(colours) {
      if (hasColours || !colours || !colours.length) {
        return;
      }
      hasColours = true;
      colours.forEach(addItem);
      select((itemNamed(chosen.name) || items[0]).name);
      byId(config.prefix + '-backgrounds').hidden = false;
    }

    if (config.firstItem) {
      addItem(config.firstItem);
    }
    list.addEventListener('change', function (event) {
      if (event.target.name === radioName) {
        chosen = itemNamed(event.target.value);
        if (config.onChange) {
          config.onChange(chosen);
        }
      }
    });

    return {
      renderColours: renderColours,
      select: select,
      chosen: function () {
        return chosen;
      }
    };
  }

  webui.createBackgroundChoice = createBackgroundChoice;
})();
