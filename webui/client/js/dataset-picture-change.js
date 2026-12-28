// Moves one stored picture of an image dataset to another class or removes it, from the tiles of View pictures and
// of the held-out check. dataset-pictures.js calls show, update and hide; both scripts add their tiles.
(function () {
  'use strict';

  var webui = window.webui;
  var classifiers = webui.classifiers;
  // A list or picture request during another change gets one of these although nothing is wrong.
  var RETRY_CODES = ['dataset_busy', 'dataset_changed'];
  var RETRY_MS = 400;
  var IN_USE_TEXT = 'A training run, transform or check uses this dataset. Wait until it ends to move or remove pictures.';
  var GONE_TEXT = 'This picture was moved or removed.';
  var UNREADABLE_TEXT = 'This picture could not be read.';
  var dataset = null;     // the shown dataset; null while the dialog is closed
  var handlers = null;    // {changed(dataset), gone(), refresh(), deleted()} of dataset-pictures.js
  var groups = [];
  var knownId = '';       // the dataset of pictures
  // class/part/file, now or earlier: {part, place: {class, file}, or null once gone, goneText}. A file name is never
  // used twice, so every tile of one picture shares this object.
  var pictures = {};
  var panel = webui.cloneTemplate('tpl-dataset-picture-change');
  var panelTile = null;   // the tile whose panel is open
  var select = webui.field(panel, 'class');
  var question = webui.field(panel, 'question');
  var choice = webui.field(panel, 'choice');

  function retryOnce(request) {
    return request().catch(function (error) {
      if (RETRY_CODES.indexOf(error.code) < 0) {
        throw error;
      }
      return new Promise(function (resolve) {
        window.setTimeout(resolve, RETRY_MS);
      }).then(request);
    });
  }

  function pictureAt(classIndex, part, file) {
    var key = classIndex + '/' + part + '/' + file;
    pictures[key] = pictures[key] || { part: part, place: { class: classIndex, file: file }, goneText: '' };
    return pictures[key];
  }

  // With the file name the server ignores the position.
  function pictureUrl(picture) {
    return classifiers.datasetPath(knownId) + '/pictures/' + picture.place.class + '/' + picture.part + '/0?file=' +
      encodeURIComponent(picture.place.file);
  }

  function movedText(picture) {
    return 'Moved to ' + classifiers.quoted(dataset.categories[picture.place.class].name) + '.';
  }

  // The picture is still in the class that its tile shows.
  function isInPlace(tile) {
    return Boolean(tile.picture.place) && tile.picture.place.class === tile.classIndex;
  }

  // ---------------------------------------------------------------- tiles

  function smallButton(text, label, onPress) {
    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'btn btn-sm btn-outline-secondary dataset-picture-action';
    button.textContent = text;
    button.setAttribute('aria-label', label);
    button.onclick = onPress;
    return button;
  }

  // A transform preview, training or check reserves the dataset, so the server would refuse a change.
  function renderInUse(tile) {
    if (tile.button) {
      var wasFocused = document.activeElement === tile.button;
      tile.button.setAttribute('aria-describedby', tile.group.reason.id);
      webui.setDisabledReason(tile.button, 'in-use', dataset.in_use ? IN_USE_TEXT : '');
      if (wasFocused && dataset.in_use) {
        tile.group.reason.focus();
      }
    }
  }

  function showSquareText(tile, text) {
    var hadFocus = tile.square.contains(document.activeElement);
    tile.square.textContent = text;
    if (hadFocus) {
      focusTile(tile);
    }
  }

  // Asks why the image failed: true when the picture is gone, and then its tiles say so.
  function checkGone(tile) {
    var picture = tile.picture;
    var place = picture.place;
    return retryOnce(function () {
      return webui.api.getFile(pictureUrl(picture));
    }).then(function () {
      return false;
    }, function (error) {
      if (!tile.element.isConnected) {
        return true;
      }
      if (error.code === 'dataset_not_found') {
        handlers.deleted();
        return true;
      }
      if (error.code !== 'dataset_changed') {
        return false;
      }
      if (picture.place === place) {
        picture.place = null;
        picture.goneText = GONE_TEXT;
        renderPicture(picture);
        handlers.gone();
      }
      return true;
    });
  }

  function onImageError(tile, image) {
    if (!image.isConnected) {
      return;
    }
    checkGone(tile).then(function (isGone) {
      if (isGone || !image.isConnected) {
        return;
      }
      if (image.wasRetried) {
        showSquareText(tile, UNREADABLE_TEXT);
      } else {
        image.wasRetried = true;
        image.src = pictureUrl(tile.picture);
      }
    });
  }

  function tileImage(tile) {
    var image = document.createElement('img');
    image.loading = 'lazy';
    image.alt = tile.name;
    image.onerror = onImageError.bind(null, tile, image);
    return image;
  }

  function renderTile(tile) {
    var picture = tile.picture;
    var hadFocus = tile.element.contains(document.activeElement);
    var note = document.createElement('div');
    tile.button = null;
    tile.foot.textContent = '';
    tile.element.classList.toggle('is-moved', Boolean(picture.place) && !isInPlace(tile));
    if (!picture.place) {
      tile.square.textContent = picture.goneText;
    } else {
      var image = tileImage(tile);
      if (isInPlace(tile)) {
        tile.square.replaceChildren(tile.wrapImage ? tile.wrapImage(image, pictureUrl(picture)) : image);
        tile.button = smallButton('Move or remove…', 'Move or remove… ' + tile.name, function () {
          if (panelTile === tile) {
            closePanel();
            focusTile(tile);
          } else {
            openPanel(tile);
          }
        });
        tile.button.setAttribute('aria-expanded', 'false');
      } else {
        tile.square.replaceChildren(image);
        note.textContent = movedText(picture);
        tile.foot.appendChild(note);
        tile.button = smallButton('Undo', 'Undo: ' + movedText(picture) + ' ' + tile.name, function () {
          send(tile, tile.classIndex);
        });
      }
      tile.foot.appendChild(tile.button);
      renderInUse(tile);
      image.src = pictureUrl(picture);
    }
    if (hadFocus) {
      focusTile(tile);
    }
  }

  // Every shown tile of the picture: View pictures and the check can both show it.
  function renderPicture(picture) {
    if (panelTile && panelTile.picture === picture) {
      var hadFocus = panel.contains(document.activeElement);
      var tile = panelTile;
      closePanel();
      renderTile(tile);
      if (hadFocus) {
        focusTile(tile);
      }
    }
    groups.forEach(function (group) {
      group.tiles.forEach(function (other) {
        if (other.picture === picture && other !== tile) {
          renderTile(other);
        }
      });
    });
  }

  // The tile's button; without one, that of the next tile, else of the one before, else the line that counts the tiles.
  function focusTile(tile) {
    var tiles = tile.group.tiles;
    var position = tiles.indexOf(tile);
    var target = tiles.slice(position).concat(tiles.slice(0, Math.max(position, 0)).reverse()).filter(function (other) {
      return other.button && !other.button.disabled;
    })[0];
    (target ? target.button : dataset && dataset.in_use ? tile.group.reason : tile.group.countLine).focus();
  }

  // ---------------------------------------------------------------- panel

  function showPanelError(text) {
    classifiers.showListAlert(webui.field(panel, 'error'), text);
  }

  function showQuestion(isAsking) {
    question.hidden = !isAsking;
    choice.hidden = isAsking;
    showPanelError('');
  }

  function closePanel() {
    if (panelTile) {
      panelTile.element.classList.remove('is-changing');
      if (panelTile.button) {
        panelTile.button.setAttribute('aria-expanded', 'false');
      }
      panelTile = null;
    }
    panel.remove();
  }

  function openPanel(tile) {
    closePanel();
    panelTile = tile;
    webui.field(panel, 'title').textContent = tile.name;
    webui.field(panel, 'held-out-note').hidden = tile.picture.part !== 'held-out';
    webui.field(panel, 'status').textContent = '';
    select.replaceChildren(new Option('Choose a class', ''));
    dataset.categories.forEach(function (category, index) {
      if (index !== tile.classIndex) {
        select.add(new Option(category.name, String(index)));
      }
    });
    select.value = tile.answer === undefined ? '' : String(tile.answer);
    showQuestion(false);
    tile.element.classList.add('is-changing');
    tile.button.setAttribute('aria-expanded', 'true');
    tile.element.after(panel);
    select.focus();
    panel.scrollIntoView({ block: 'nearest' });
  }

  function showFailure(tile, error) {
    var text = classifiers.failureText(error);
    if (!tile.element.isConnected) {
      webui.announce(text);
    } else if (panelTile === tile) {
      showPanelError(text);
    } else {
      var alert = tile.foot.querySelector('[role="alert"]') || document.createElement('div');
      alert.setAttribute('role', 'alert');
      alert.className = 'text-danger-emphasis';
      tile.foot.appendChild(alert);
      webui.setAlertText(alert, text);
    }
  }

  // toClass: the index of the new class; null removes the picture for good.
  function send(tile, toClass) {
    var picture = tile.picture;
    var datasetId = knownId;
    if (picture.isChanging) {
      return;
    }
    picture.isChanging = true;
    showPanelError('');
    if (panelTile === tile) {
      webui.field(panel, 'status').textContent = toClass === null ? 'Removing the picture…' : 'Moving the picture…';
    }
    var body = { class: picture.place.class, part: picture.part, file: picture.place.file };
    if (toClass !== null) {
      body.to = toClass;
    }
    retryOnce(function () {
      // A removal from a dataset of mixed sizes first reads the sizes of all other pictures.
      return webui.api.post(classifiers.datasetPath(datasetId) + '/pictures/' + (toClass === null ? 'remove' : 'move'),
        body, { timeoutMs: 0 });
    }).then(function (reply) {
      picture.isChanging = false;
      picture.place = null;
      picture.goneText = 'Removed.';
      if (reply.picture) {
        picture.place = { class: reply.picture.class, file: reply.picture.file };
      }
      if (reply.picture && datasetId === knownId) {
        pictures[reply.picture.class + '/' + picture.part + '/' + reply.picture.file] = picture;
      }
      webui.announce(!reply.picture ? 'Picture removed.' : 'Moved to ' +
        classifiers.quoted(reply.dataset.categories[reply.picture.class].name) + '.');
      if (dataset && dataset.id === datasetId) {
        renderPicture(picture);
        handlers.changed(reply.dataset);
      }
      document.dispatchEvent(new CustomEvent('webui:dataset-changed'));
    }, function (error) {
      picture.isChanging = false;
      webui.field(panel, 'status').textContent = '';
      if (error.code === 'dataset_not_found' && dataset && dataset.id === datasetId) {
        handlers.deleted();
        return;
      }
      showFailure(tile, error);
      if (dataset && dataset.id === datasetId && (error.code === 'dataset_in_use' || error.code === 'dataset_changed')) {
        handlers.refresh();
        if (error.code === 'dataset_changed') {
          checkGone(tile);
        }
      }
    });
  }

  webui.field(panel, 'move').onclick = function () {
    if (!select.value) {
      showPanelError('Choose the class first.');
      select.focus();
      return;
    }
    send(panelTile, Number(select.value));
  };
  webui.field(panel, 'ask').onclick = function () {
    showQuestion(true);
    webui.field(panel, 'keep').focus();
  };
  webui.field(panel, 'keep').onclick = function () {
    showQuestion(false);
    webui.field(panel, 'ask').focus();
  };
  webui.field(panel, 'remove').onclick = function () {
    send(panelTile, null);
  };
  webui.field(panel, 'close').onclick = function () {
    var tile = panelTile;
    closePanel();
    focusTile(tile);
  };
  // Escape closes the panel; the next one closes the dialog.
  panel.addEventListener('keydown', function (event) {
    if (event.key === 'Escape') {
      event.stopPropagation();
      webui.field(panel, 'close').click();
    }
  });

  webui.datasetPictureChange = {
    retryOnce: retryOnce,
    pictureAt: pictureAt,
    isInPlace: isInPlace,
    // list: the ul of the tiles. reason: the line that says why the buttons are disabled. countLine: takes the focus
    // when no tile can. The tiles of the group are the shown ones, in order.
    createGroup: function (list, reason, countLine) {
      var group = { list: list, reason: reason, countLine: countLine, tiles: [] };
      groups.push(group);
      return group;
    },
    clearGroup: function (group) {
      if (panelTile && panelTile.group === group) {
        closePanel();
      }
      group.tiles = [];
      group.list.textContent = group.reason.textContent = '';
    },
    // options: picture (of pictureAt), classIndex (the class the tile shows), name; optional: caption, answer (the class
    // chosen at first), wrapImage(image, url) (gives the element to show while the picture is in its class).
    addTile: function (group, options) {
      var tile = Object.assign({ group: group, button: null, element: document.createElement('li'),
        square: document.createElement('div'), foot: document.createElement('div') }, options);
      tile.square.className = 'dataset-picture-square';
      tile.foot.className = 'dataset-picture-foot';
      tile.element.appendChild(tile.square);
      if (options.caption) {
        var caption = document.createElement('div');
        caption.textContent = options.caption;
        tile.element.appendChild(caption);
      }
      tile.element.appendChild(tile.foot);
      group.tiles.push(tile);
      group.list.appendChild(tile.element);
      renderTile(tile);
    },
    show: function (shownDataset, datasetHandlers) {
      if (knownId !== shownDataset.id) {
        knownId = shownDataset.id;
        pictures = {};
      }
      dataset = shownDataset;
      handlers = datasetHandlers;
    },
    // Newer counts, or whether a job uses the dataset.
    update: function (shownDataset) {
      dataset = shownDataset;
      groups.forEach(function (group) {
        group.tiles.forEach(renderInUse);
      });
    },
    hide: function () {
      groups.forEach(webui.datasetPictureChange.clearGroup);
      dataset = handlers = null;
    }
  };
})();
