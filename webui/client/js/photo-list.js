/*
 * photo-list.js -- the choice of many photos in Find Similar Photos and Find Photos by Words (webui.photoList): single photos, a
 * folder or a drop, read one by one in the page, and the small copy and the words of a photo in a result. Names are inserted
 * as text. See docs/CLIENT.md "Photo list".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var newElement = webui.csvTable.newElement;
  var imageChoice = webui.imageChoice;

  // For the files of a folder: a system may not know the type of a picture that the page then reports as not readable.
  var PICTURE_NAME = /\.(avif|bmp|gif|heic|heif|jpe?g|jfif|png|tiff?|webp)$/i;

  // The elements are #screen-<prefix>, #<prefix>-drop, #<prefix>-file and so on. options: limits(), those of the server or null;
  // copyOf(bitmap, limits), the fields of a photo in the request beside its name, width, height and bytes; onChange().
  function create(prefix, options) {
    var drop = byId(prefix + '-drop');
    var fileInput = byId(prefix + '-file');
    var folderInput = byId(prefix + '-folder');
    // {folder, files, isRead, position of the file being read, pictures as the request has them, unread names}
    var chosen = null;

    function problem(limits) {
      if (!chosen) {
        return 'Choose photos first.';
      }
      if (!limits) {
        return '';
      }
      if (chosen.files.length > limits.max_pictures) {
        return 'Up to ' + limits.max_pictures.toLocaleString('en-US') + ' photos at once. You chose ' +
          chosen.files.length.toLocaleString('en-US') + '.';
      }
      if (!chosen.isRead) {
        return 'Wait until the photos have been read.';
      }
      return chosen.pictures.length < limits.min_pictures ? 'Choose at least ' + count(limits.min_pictures, 'photo') + '.' : '';
    }

    function render() {
      drop.setAttribute('data-state', chosen ? 'chosen' : 'empty');
      if (chosen) {
        var isReading = !chosen.isRead && chosen.position > 0;
        byId(prefix + '-file-name').textContent = chosen.folder || 'Chosen photos';
        byId(prefix + '-file-size').textContent = isReading ? 'Reading photo ' + chosen.position.toLocaleString('en-US') + ' of ' +
          chosen.files.length.toLocaleString('en-US') + '…' : count(chosen.isRead ? chosen.pictures.length : chosen.files.length, 'photo');
      }
      options.onChange();
    }

    function showFileError(text) {
      webui.setAlertText(byId(prefix + '-file-error'), text);
    }

    // Takes the place of the photos chosen before, whose reading ends.
    function choose(files, folder) {
      if (files.length === 0) {
        return;
      }
      showFileError('');
      chosen = { folder: folder, files: files, isRead: false, position: 0, pictures: [], unread: [] };
      render();
      if (document.activeElement === document.body || !document.activeElement.offsetWidth) {
        byId(prefix + '-choose-other').focus({ preventScroll: true });
      }
      startReading();
    }

    // Leaves out hidden files and folders, such as the small copies that systems keep in .thumbnails.
    function chooseFolder(files) {
      var pictures = files.filter(function (file) {
        return !/\/\./.test(file.webkitRelativePath) && (/^image\//.test(file.type) || PICTURE_NAME.test(file.name));
      });
      if (pictures.length === 0) {
        showFileError('This folder has no photos. Choose another one.');
      }
      choose(pictures, pictures.length > 0 ? pictures[0].webkitRelativePath.split('/')[0] : '');
    }

    // Promises the photo as the request has it.
    function readPhoto(file, limits) {
      return imageChoice.readPicture(file, false).then(function (picture) {
        var bitmap = picture.bitmap;
        try {
          return Object.assign({ name: nameToSend(file, limits.max_name_chars), width: bitmap.width, height: bitmap.height,
            bytes: file.size }, options.copyOf(bitmap, limits));
        } finally {
          bitmap.close();
        }
      });
    }

    // One photo at a time, because an open one takes 4 bytes per pixel.
    async function startReading() {
      var limits = options.limits();
      var own = chosen;
      if (!own || !limits || own.position > 0 || own.files.length > limits.max_pictures) {
        return;
      }
      while (own.position < own.files.length) {
        var file = own.files[own.position];
        own.position++;
        render();
        try {
          own.pictures.push(await readPhoto(file, limits));
        } catch (error) {
          own.unread.push(file.name);
        }
        if (own !== chosen) {
          return;
        }
      }
      own.isRead = true;
      render();
      webui.announce(count(own.pictures.length, 'photo') + ' ' + (own.pictures.length === 1 ? 'was' : 'were') + ' read.');
      if (own.unread.length > 0) {
        showFileError(imageChoice.leftOutText(own.unread));
      }
    }

    function wireInput(input, buttonIds, takeFiles) {
      buttonIds.forEach(function (id) {
        byId(prefix + id).addEventListener('click', function () { input.click(); });
      });
      input.addEventListener('change', function () {
        var files = Array.from(input.files);
        input.value = '';
        takeFiles(files);
      });
    }

    wireInput(fileInput, ['-choose', '-choose-other'], function (files) { choose(files, ''); });
    wireInput(folderInput, ['-choose-folder', '-choose-other-folder'], chooseFolder);
    if (!('webkitdirectory' in folderInput)) {
      byId(prefix + '-choose-folder').hidden = byId(prefix + '-choose-other-folder').hidden = true;
    }
    webui.fileChoice.wireFileDrop(byId('screen-' + prefix), drop, function () { return true; }, function (event) {
      if (hasFolder(event)) {
        showFileError('Use "Choose a folder" for a folder.');
      } else {
        choose(Array.from(event.dataTransfer.files), '');
      }
    });

    return {
      render: render,
      // Reads photos chosen before the limits were known.
      startReading: startReading,
      // The submit reason of the choice, or ''.
      problem: problem,
      folder: function () { return chosen.folder; },
      pictures: function () { return chosen.pictures; }
    };
  }

  function hasFolder(event) {
    return Array.from(event.dataTransfer.items || []).some(function (item) {
      var entry = item.webkitGetAsEntry && item.webkitGetAsEntry();
      return Boolean(entry) && entry.isDirectory;
    });
  }

  // The server refuses a longer name; its end tells the photo.
  function nameToSend(file, maxChars) {
    var chars = Array.from(file.webkitRelativePath || file.name);
    return chars.length > maxChars ? '…' + chars.slice(1 - maxChars).join('') : chars.join('');
  }

  // ---------------------------------------------------------------- a photo of a result

  // thumbnail: a JPEG in base64, or ''.
  function thumbnailElement(thumbnail) {
    var box = newElement('div', 'similar-photos-thumbnail', '');
    if (thumbnail) {
      var image = newElement('img', '', '');
      image.alt = '';
      image.src = imageChoice.JPEG_URL_START + thumbnail;
      box.append(image);
    } else {
      box.innerHTML = '<svg class="icon" aria-hidden="true"><use href="#icon-image"/></svg>';
    }
    return box;
  }

  // The name of a photo and its place inside folder, which the detail line of the result already names.
  function namePartsOf(photo, folder) {
    var whole = folder && photo.name.indexOf(folder + '/') === 0 ? photo.name.slice(folder.length + 1) : photo.name;
    var nameStart = whole.lastIndexOf('/') + 1;
    return { whole: whole, name: whole.slice(nameStart), place: whole.slice(0, nameStart) };
  }

  // The name, the place, the size and the bytes of photo.
  function wordsElement(photo, folder) {
    var words = newElement('div', 'similar-photos-words', '');
    var parts = namePartsOf(photo, folder);
    words.title = parts.whole;
    words.append(newElement('p', 'similar-photos-name', parts.name));
    if (parts.place) {
      words.append(newElement('p', 'result-detail similar-photos-place', parts.place));
    }
    words.append(newElement('p', 'result-detail mb-0', imageChoice.sizeText(photo.width, photo.height) + ' · ' +
      imageChoice.fileSizeText(photo.bytes)));
    return words;
  }

  webui.photoList = { create: create, thumbnailElement: thumbnailElement, namePartsOf: namePartsOf, wordsElement: wordsElement };
})();
