/*
 * similar-photos.js -- the Find Similar Photos screen (no model from Models): webui.photoList reads the photos in the page, and
 * only small copies go to a job that groups those that look alike (POST /api/similar-photos). The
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
  var MATCH_NAMES = { same: 'same picture', similar: 'very similar' };

  var groupList = byId('similar-photos-rows');
  var ticksByOutput = new Map();   // output id -> Set of the ticked positions in table.pictures; a reload loses them
  var shown = null;                // {table, ticks} of the drawn result

  var photoList = webui.photoList.create('similar-photos', {
    limits: function () { return job.limits(); },
    copyOf: smallCopies,
    onChange: function () { job.renderForm(); }
  });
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
    onLimits: photoList.startReading,
    problem: photoList.problem,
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

  // ---------------------------------------------------------------- the copies of a photo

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
      var jpeg = imageChoice.jpegBase64(imageChoice.scaledCanvas(canvas, THUMBNAIL_TRIES[tryPos].side, '#fff'),
        THUMBNAIL_TRIES[tryPos].quality, maxBytes);
      if (jpeg) {
        return jpeg;
      }
    }
    return '';
  }

  // Both copies come from the small canvas, because a browser that shrinks a large photo to 32 pixels in one step takes samples
  // and not means.
  function smallCopies(bitmap, limits) {
    var canvas = imageChoice.scaledCanvas(bitmap, THUMBNAIL_SIDE, '#fff');
    return { grey: greyCopy(canvas, limits.side), thumbnail: thumbnailOf(canvas, limits.max_thumbnail_bytes) };
  }

  function photosRequest() {
    return webui.tableJob.sizedRequest(PATH, {
      match: document.querySelector('input[name="similar-photos-match"]:checked').value,
      name: photoList.folder(),
      pictures: photoList.pictures()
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

  function cardElement(member, memberPos) {
    var picture = shown.table.pictures[member.picture];
    var id = 'similar-photos-picture-' + member.picture;
    var card = newElement('li', 'similar-photos-card', '');
    var words = webui.photoList.wordsElement(picture, shown.table.name);
    words.id = id + '-words';
    words.append(memberPos === 0 ? newElement('p', 'similar-photos-keep', 'Suggested to keep')
      : newElement('p', 'result-detail mb-0', webui.csvTable.alikeText(member.similarity)));
    card.append(webui.photoList.thumbnailElement(picture.thumbnail), words, webui.csvTable.createTick(id, 'Drop', member.picture,
      shown.ticks.has(member.picture), webui.photoList.namePartsOf(picture, shown.table.name).name));
    return card;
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

  photoList.render();
  job.start();
})();
