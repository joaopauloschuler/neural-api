/*
 * similar-photos.js -- the Find Similar Photos screen (no model from Models): the photos of a choice, a folder or a drop are read
 * one by one in the page, and only small copies go to a job that groups those that look alike (POST /api/similar-photos). The
 * user ticks the ones to drop and saves a list; the page deletes no photo. webui.tableJob follows the job and shows the saved
 * results. All names are inserted as text. See docs/CLIENT.md "Find Similar Photos".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var newElement = webui.csvTable.newElement;
  var csvFile = webui.csvFile;
  var imageChoice = webui.imageChoice;

  var PATH = '/api/similar-photos';
  var THUMBNAIL_SIDE = 160;
  // The first copy within the server's limit goes.
  var THUMBNAIL_TRIES = [{ side: THUMBNAIL_SIDE, quality: 0.7 }, { side: THUMBNAIL_SIDE, quality: 0.5 }, { side: 120, quality: 0.5 }];
  var JPEG_URL_START = 'data:image/jpeg;base64,';
  // For the files of a folder: a system may not know the type of a picture that the page then reports as not readable.
  var PICTURE_NAME = /\.(avif|bmp|gif|heic|heif|jpe?g|jfif|png|tiff?|webp)$/i;
  var MAX_LISTED_NAMES = 5;
  var MATCH_NAMES = { same: 'same picture', similar: 'very similar' };

  var drop = byId('similar-photos-drop');
  var fileInput = byId('similar-photos-file');
  var folderInput = byId('similar-photos-folder');
  var groupList = byId('similar-photos-rows');
  // {folder, files, isRead, position of the file being read, pictures as the request has them, unread names}
  var chosen = null;
  var ticksByOutput = new Map();   // output id -> Set of the ticked positions in table.pictures; a reload loses them
  var shown = null;                // {table, ticks} of the drawn result

  var job = webui.tableJob.create('similar-photos', {
    jobKind: 'similar_photos',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The photos were not compared.',
      partlyDone: 'The photos were not compared.',
      heading: 'Similar photos',
      headingBefore: 'Similar photos from before'
    },
    // Photos chosen before the limits were known wait for them.
    onLimits: startReading,
    problem: formProblem,
    request: photosRequest,
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return foundText(shownJob.result.output.info); },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      noun: 'result',
      hasNoUseIn: true,
      automaticName: function (info) { return info.preview; },
      draw: drawResult,
      savedRows: savedRows,
      csvName: function () { return 'similar-photos'; },
      deleteText: function () { return 'The list and its small copies are deleted from the server. Your photos stay where they are.'; }
    }
  });

  // ---------------------------------------------------------------- the choice

  function formProblem(limits) {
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
    return chosen.pictures.length < limits.min_pictures ? 'Choose at least ' + limits.min_pictures + ' photos.' : '';
  }

  function renderChoice() {
    drop.setAttribute('data-state', chosen ? 'chosen' : 'empty');
    if (chosen) {
      var isReading = !chosen.isRead && chosen.position > 0;
      byId('similar-photos-file-name').textContent = chosen.folder || 'Chosen photos';
      byId('similar-photos-file-size').textContent = isReading ? 'Reading photo ' + chosen.position.toLocaleString('en-US') + ' of ' +
        chosen.files.length.toLocaleString('en-US') + '…' : count(chosen.isRead ? chosen.pictures.length : chosen.files.length, 'photo');
    }
    job.renderForm();
  }

  function showFileError(text) {
    webui.setAlertText(byId('similar-photos-file-error'), text);
  }

  // Takes the place of the photos chosen before, whose reading ends.
  function choose(files, folder) {
    if (files.length === 0) {
      return;
    }
    showFileError('');
    chosen = { folder: folder, files: files, isRead: false, position: 0, pictures: [], unread: [] };
    renderChoice();
    if (document.activeElement === document.body || !document.activeElement.offsetWidth) {
      byId('similar-photos-choose-other').focus({ preventScroll: true });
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

  function hasFolder(event) {
    return Array.from(event.dataTransfer.items || []).some(function (item) {
      var entry = item.webkitGetAsEntry && item.webkitGetAsEntry();
      return Boolean(entry) && entry.isDirectory;
    });
  }

  // ---------------------------------------------------------------- reading the photos

  // The server refuses a longer name; its end tells the photo.
  function nameToSend(file, maxChars) {
    var chars = Array.from(file.webkitRelativePath || file.name);
    return chars.length > maxChars ? '…' + chars.slice(1 - maxChars).join('') : chars.join('');
  }

  // canvas on white, stretched to side x side grey pixels, in base64.
  function greyCopy(canvas, side) {
    var pixels = imageChoice.canvasOfSize(canvas, side, side, '#fff').getContext('2d').getImageData(0, 0, side, side).data;
    var grey = '';
    for (var pixelPos = 0; pixelPos < pixels.length; pixelPos += 4) {
      grey += String.fromCharCode(Math.round(0.299 * pixels[pixelPos] + 0.587 * pixels[pixelPos + 1] + 0.114 * pixels[pixelPos + 2]));
    }
    return window.btoa(grey);
  }

  // A JPEG in base64 of at most maxBytes, or ''.
  function thumbnailOf(canvas, maxBytes) {
    for (var tryPos = 0; tryPos < THUMBNAIL_TRIES.length; tryPos++) {
      var url = imageChoice.scaledCanvas(canvas, THUMBNAIL_TRIES[tryPos].side, '#fff')
        .toDataURL('image/jpeg', THUMBNAIL_TRIES[tryPos].quality);
      if (url.indexOf(JPEG_URL_START) === 0 && (url.length - JPEG_URL_START.length) * 3 / 4 <= maxBytes) {
        return url.slice(JPEG_URL_START.length);
      }
    }
    return '';
  }

  // Promises the photo as the request has it. Both copies come from the small canvas, because a browser that shrinks a large
  // photo to 32 pixels in one step takes samples and not means.
  function readPhoto(file, limits) {
    return imageChoice.readPicture(file, false).then(function (picture) {
      var bitmap = picture.bitmap;
      try {
        var canvas = imageChoice.scaledCanvas(bitmap, THUMBNAIL_SIDE, '#fff');
        return { name: nameToSend(file, limits.max_name_chars), width: bitmap.width, height: bitmap.height, bytes: file.size,
          grey: greyCopy(canvas, limits.side), thumbnail: thumbnailOf(canvas, limits.max_thumbnail_bytes) };
      } finally {
        bitmap.close();
      }
    });
  }

  function unreadText(names) {
    var leftCount = names.length - MAX_LISTED_NAMES;
    return count(names.length, 'file') + ' could not be read and ' + (names.length === 1 ? 'is' : 'are') + ' left out: ' +
      names.slice(0, MAX_LISTED_NAMES).map(function (name) { return webui.taskScreen.excerpt(name, 60); }).join(', ') +
      (leftCount > 0 ? ' and ' + leftCount.toLocaleString('en-US') + ' more.' : '.');
  }

  // One photo at a time, because an open one takes 4 bytes per pixel.
  async function startReading() {
    var limits = job.limits();
    var own = chosen;
    if (!own || !limits || own.position > 0 || own.files.length > limits.max_pictures) {
      return;
    }
    while (own.position < own.files.length) {
      var file = own.files[own.position];
      own.position++;
      renderChoice();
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
    renderChoice();
    webui.announce(count(own.pictures.length, 'photo') + ' ' + (own.pictures.length === 1 ? 'was' : 'were') + ' read.');
    if (own.unread.length > 0) {
      showFileError(unreadText(own.unread));
    }
  }

  function photosRequest() {
    return webui.tableJob.sizedRequest(PATH, {
      match: document.querySelector('input[name="similar-photos-match"]:checked').value,
      name: chosen.folder,
      pictures: chosen.pictures
    }, job.limits().max_body_bytes, function (maxText) {
      return 'The small copies of these photos are larger than ' + maxText + '. Choose fewer photos.';
    });
  }

  // ---------------------------------------------------------------- the groups

  function foundText(info) {
    return info.group_count === 0 ? 'No similar photos were found among ' + count(info.picture_count, 'photo') + '.'
      : count(info.group_count, 'group') + ' of similar photos ' + (info.group_count === 1 ? 'was' : 'were') + ' found among ' +
        count(info.picture_count, 'photo') + '.';
  }

  function thumbnailElement(picture) {
    var box = newElement('div', 'similar-photos-thumbnail', '');
    if (picture.thumbnail) {
      var image = newElement('img', '', '');
      image.alt = '';
      image.src = JPEG_URL_START + picture.thumbnail;
      box.append(image);
    } else {
      box.innerHTML = '<svg class="icon" aria-hidden="true"><use href="#icon-image"/></svg>';
    }
    return box;
  }

  function cardElement(member, memberPos) {
    var picture = shown.table.pictures[member.picture];
    var id = 'similar-photos-picture-' + member.picture;
    var card = newElement('li', 'similar-photos-card', '');
    var words = newElement('div', 'similar-photos-words', '');
    // The detail line already names the chosen folder.
    var shownName = shown.table.name && picture.name.indexOf(shown.table.name + '/') === 0
      ? picture.name.slice(shown.table.name.length + 1) : picture.name;
    var nameStart = shownName.lastIndexOf('/') + 1;
    words.id = id + '-words';
    words.title = shownName;
    words.append(newElement('p', 'similar-photos-name', shownName.slice(nameStart)));
    if (nameStart > 0) {
      words.append(newElement('p', 'result-detail similar-photos-place', shownName.slice(0, nameStart)));
    }
    words.append(newElement('p', 'result-detail mb-0', imageChoice.sizeText(picture.width, picture.height) + ' · ' + bytesText(picture.bytes)),
      memberPos === 0 ? newElement('p', 'similar-photos-keep', 'Suggested to keep')
        : newElement('p', 'result-detail mb-0', webui.csvTable.alikeText(member.similarity)));
    card.append(thumbnailElement(picture), words,
      webui.csvTable.createTick(id, 'Drop', member.picture, shown.ticks.has(member.picture), shownName.slice(nameStart)));
    return card;
  }

  // "3.2 MB" on one line; the sizes of a group are compared, so a few MB have a decimal.
  function bytesText(bytes) {
    var megabytes = bytes / 1024 / 1024;
    var text = megabytes >= 0.95 && megabytes < 9.95 ? megabytes.toFixed(1) + ' MB' : webui.formatFileBytes(bytes);
    return text.replace(' ', '\u00a0');
  }

  function groupElement(group, groupPos) {
    var element = newElement('section', 'find-duplicates-group', '');
    var heading = newElement('h3', 'find-duplicates-group-heading', 'Group ' + (groupPos + 1).toLocaleString('en-US') + ' · ' +
      count(group.pictures.length, 'photo'));
    var cards = newElement('ul', 'similar-photos-cards', '');
    heading.id = 'similar-photos-group-' + groupPos;
    element.setAttribute('aria-labelledby', heading.id);
    cards.append.apply(cards, group.pictures.map(cardElement));
    element.append(heading, cards, newElement('p', 'find-duplicates-warning', 'Every photo of this group is ticked.'));
    return element;
  }

  function isWholeGroupTicked(group) {
    return group.pictures.every(function (member) { return shown.ticks.has(member.picture); });
  }

  function renderTicks() {
    var groups = shown.table.groups;
    var wholeCount = groups.filter(isWholeGroupTicked).length;
    groupList.querySelectorAll('input').forEach(function (box) {
      box.checked = shown.ticks.has(Number(box.dataset.row));
    });
    groupList.querySelectorAll('.find-duplicates-warning').forEach(function (warning, groupPos) {
      warning.hidden = !isWholeGroupTicked(groups[groupPos]);
    });
    webui.setTextIfChanged(byId('similar-photos-ticked'), shown.ticks.size.toLocaleString('en-US') + ' of ' +
      count(shown.table.pictures.length, 'photo') + ' ' + (shown.ticks.size === 1 ? 'is' : 'are') + ' ticked to drop.');
    webui.setTextIfChanged(byId('similar-photos-whole-groups'), !wholeCount ? '' : 'In ' + count(wholeCount, 'group') +
      ' every photo is ticked.');
  }

  function drawResult(table, canCorrect, isReread, output) {
    var info = output.info;
    var hasGroups = table.groups.length > 0;
    if (!ticksByOutput.has(output.id)) {
      ticksByOutput.set(output.id, new Set());
    }
    shown = { table: table, ticks: ticksByOutput.get(output.id) };
    byId('similar-photos-none').hidden = hasGroups;
    byId('similar-photos-none').textContent = hasGroups ? '' : foundText(info);
    ['found', 'save', 'save-excel', 'save-note'].forEach(function (idPart) {
      byId('similar-photos-' + idPart).hidden = !hasGroups;
    });
    groupList.replaceChildren.apply(groupList, table.groups.map(groupElement));
    renderTicks();
    if (!isReread) {
      byId('similar-photos-box').scrollTo(0, 0);
    }
    return [table.name, hasGroups && count(info.group_count, 'group'), count(info.picture_count, 'photo'), MATCH_NAMES[table.match]]
      .filter(Boolean).join(' · ');
  }

  // ---------------------------------------------------------------- the saved file

  // One row per grouped photo. The ticks do not show in Results, so a save there has no column for them.
  function savedRows(table, output, isFromResults) {
    var ticks = ticksByOutput.get(output.id) || new Set();
    var names = ['Group', 'File', 'Width', 'Height', 'Bytes', 'Alike (%)', 'Suggested'].concat(isFromResults ? [] : ['Drop']);
    function wholeNumber(value) { return csvFile.numberCell(String(value), value); }
    return [names.map(csvFile.textCell)].concat(table.groups.flatMap(function (group, groupPos) {
      return group.pictures.map(function (member, memberPos) {
        var picture = table.pictures[member.picture];
        return [wholeNumber(groupPos + 1), csvFile.textCell(picture.name), wholeNumber(picture.width), wholeNumber(picture.height),
          wholeNumber(picture.bytes),
          memberPos === 0 ? csvFile.plainCell('') : wholeNumber(webui.csvTable.alikePercent(member.similarity)),
          csvFile.plainCell(memberPos === 0 ? 'Keep' : '')]
          .concat(isFromResults ? [] : [csvFile.plainCell(ticks.has(member.picture) ? 'Yes' : 'No')]);
      });
    }));
  }

  // ---------------------------------------------------------------- start

  function wireInput(input, buttonIds, takeFiles) {
    buttonIds.forEach(function (id) {
      byId(id).addEventListener('click', function () { input.click(); });
    });
    input.addEventListener('change', function () {
      var files = Array.from(input.files);
      input.value = '';
      takeFiles(files);
    });
  }

  wireInput(fileInput, ['similar-photos-choose', 'similar-photos-choose-other'], function (files) { choose(files, ''); });
  wireInput(folderInput, ['similar-photos-choose-folder', 'similar-photos-choose-other-folder'], chooseFolder);
  if (!('webkitdirectory' in folderInput)) {
    byId('similar-photos-choose-folder').hidden = byId('similar-photos-choose-other-folder').hidden = true;
  }
  webui.fileChoice.wireFileDrop(byId('screen-similar-photos'), drop, function () { return true; }, function (event) {
    if (hasFolder(event)) {
      showFileError('Use "Choose a folder" for a folder.');
    } else {
      choose(Array.from(event.dataTransfer.files), '');
    }
  });
  groupList.addEventListener('change', function (event) {
    var picturePos = Number(event.target.dataset.row);
    if (event.target.checked) {
      shown.ticks.add(picturePos);
    } else {
      shown.ticks.delete(picturePos);
    }
    renderTicks();
  });
  byId('similar-photos-tick-others').addEventListener('click', function () {
    shown.table.groups.forEach(function (group) {
      group.pictures.forEach(function (member, memberPos) {
        shown.ticks[memberPos === 0 ? 'delete' : 'add'](member.picture);
      });
    });
    renderTicks();
  });
  byId('similar-photos-clear').addEventListener('click', function () {
    shown.ticks.clear();
    renderTicks();
  });

  renderChoice();
  job.start();
})();
