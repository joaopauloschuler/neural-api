/*
 * background-choice.js -- the background behind a cut-out: a radio group with a swatch
 * per choice, shared by both modes of Cut Out (cutout.js and video-mode.js), and a
 * picture of the user's as one more choice where the page has a button for it.
 * See docs/CLIENT.md "Background choice".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // The name of the item that is the user's picture.
  var PICTURE_NAME = 'picture';

  // "Green" for "green".
  function capitalized(text) {
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  // config: prefix, optional firstItem (an item shown before the colours) and onChange(item);
  // an item is {name, color, label}, label being the capitalised name by default, or a picture's {name, label, file, previewUrl}.
  function createBackgroundChoice(config) {
    var list = byId(config.prefix + '-background-list');
    var radioName = config.prefix + '-background';
    var pictureButton = byId(config.prefix + '-background-choose');
    var pictureInput = byId(config.prefix + '-background-file');
    var pictureError = byId(config.prefix + '-background-error');
    var pictureLabel = null;
    // A picture still being read is dropped when a newer choice has raised it.
    var choiceSerial = 0;
    var items = [];
    var hasColours = false;
    var chosen = config.firstItem || { name: '' };

    function itemNamed(name) {
      return items.filter(function (item) {
        return item.name === name;
      })[0] || null;
    }

    // Adds the item's radio after the others, the picture's always last, and returns its label.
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
      swatch.style.background = webui.imageChoice.backgroundCss(item);
      label.appendChild(input);
      label.appendChild(swatch);
      label.appendChild(document.createTextNode(item.label || capitalized(item.name)));
      list.insertBefore(label, pictureLabel || pictureButton);
      items.push(item);
      return label;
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

    // The user's choice: a sentence about an earlier picture goes.
    function choose(name) {
      select(name);
      if (pictureError) {
        webui.setAlertText(pictureError, '');
      }
      if (config.onChange) {
        config.onChange(chosen);
      }
    }

    // Puts the picture in place of an earlier one; a save under way keeps the earlier item.
    function setPicture(file, label, previewUrl) {
      if (pictureLabel) {
        pictureLabel.remove();
        pictureLabel = null;
        items = items.filter(function (item) {
          return item.name !== PICTURE_NAME;
        });
      }
      pictureLabel = addItem({ name: PICTURE_NAME, label: label, file: file, previewUrl: previewUrl });
      pictureButton.textContent = 'Another picture…';
      choose(PICTURE_NAME);
      webui.announce('Background: ' + label + '.');
    }

    // Only the file and its small preview are kept; an unreadable file leaves the choice as it is.
    function readBackgroundPicture(file) {
      var name = webui.fileChoice.displayName(file.name);
      choiceSerial += 1;
      var serial = choiceSerial;
      webui.setAlertText(pictureError, '');
      webui.imageChoice.readPicture(file, false).then(function (picture) {
        try {
          return serial === choiceSerial ? webui.imageChoice.previewUrl(picture.bitmap) : '';
        } finally {
          picture.bitmap.close();
        }
      }).then(function (previewUrl) {
        if (serial === choiceSerial) {
          setPicture(file, name || 'Picture', previewUrl);
        }
      }).catch(function (error) {
        if (serial === choiceSerial) {
          window.console.warn('Background choice: the picture could not be read', error);
          webui.setAlertText(pictureError, webui.imageChoice.unreadableText(name));
        }
      });
    }

    if (config.firstItem) {
      addItem(config.firstItem);
    }
    list.addEventListener('change', function (event) {
      if (event.target.name === radioName) {
        choiceSerial += 1;
        choose(event.target.value);
      }
    });
    if (pictureButton) {
      pictureButton.addEventListener('click', function () {
        pictureInput.click();
      });
      pictureInput.addEventListener('change', function () {
        var file = pictureInput.files[0];
        // Without this, choosing the same file again gives no change event.
        pictureInput.value = '';
        if (file) {
          readBackgroundPicture(file);
        }
      });
    }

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
