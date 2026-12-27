/*
 * find-photos.js -- the Find Photos by Words screen: webui.photoList reads the photos in the page, and only the middle square of
 * each goes to a job that ranks them by how well they fit the words (POST /api/find-photos). webui.tableJob follows the job and
 * shows the saved results. All names are inserted as text. See docs/CLIENT.md "Find Photos by Words".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var count = webui.textList.count;
  var newElement = webui.csvTable.newElement;
  var numberCell = webui.csvFile.numberCell;
  var textCell = webui.csvFile.textCell;
  var outputSource = webui.taskScreen.outputSource;

  var PATH = '/api/find-photos';
  var TASK = 'photo-search';
  // The first copy within the server's limit goes.
  var JPEG_QUALITIES = [0.9, 0.75, 0.5, 0.25];

  var wordsInput = byId('find-photos-words');
  var photoList = webui.photoList.create('find-photos', {
    limits: function () { return job.limits(); },
    copyOf: function (bitmap, limits) { return { jpeg: jpegOf(middleSquare(bitmap, limits.side), limits.max_jpeg_bytes) }; },
    onChange: function () { job.renderForm(); }
  });
  var job = webui.tableJob.create('find-photos', {
    jobKind: 'photo_search',
    path: PATH,
    words: {
      lost: 'The program was restarted before the end. Start again.',
      notDone: 'The photos were not searched.',
      partlyDone: 'The photos were not searched.',
      heading: 'Best matches',
      headingBefore: 'Best matches from before'
    },
    // Photos chosen before the limits were known wait for them.
    onLimits: photoList.startReading,
    // Without a model the download panel of checkpoints.js shows.
    idleState: function () { return webui.checkpoints.reply ? webui.checkpoints.availability(TASK).state : 'missing'; },
    problem: function (limits) {
      return !words() ? 'Type what is in the photo first.'
        : limits && webui.textList.charCount(words()) > limits.max_words_chars
          ? 'The words are longer than ' + limits.max_words_chars + ' characters. Shorten them.' : photoList.problem(limits);
    },
    request: function () {
      var entry = webui.checkpoints.selected(TASK);
      return (entry ? webui.checkpoints.confirmMemory(entry) : Promise.resolve(true)).then(function (isAccepted) {
        return isAccepted ? photosRequest(entry) : null;
      });
    },
    hasRows: function (shownJob) { return Boolean(shownJob.result && shownJob.result.output); },
    loadingText: function (shownJob) {
      return shownJob.state === 'running' && shownJob.result.stage !== 'generating' ? 'Loading ' + shownJob.result.checkpoint.name : '';
    },
    stoppedText: function () { return 'Stopped. Nothing was kept.'; },
    doneText: function (shownJob) { return 'The search is done: ' + hitsText(shownJob.result.output.info) + '.'; },
    isOutputOfRun: function () { return true; },
    isWhole: function () { return true; },
    keptTable: {
      noun: 'result',
      hasNoUseIn: true,
      automaticName: function (info, output) { return [info.preview, outputSource(output).name].filter(Boolean).join(' · '); },
      draw: drawResult,
      savedRows: savedRows,
      csvName: function () { return 'found-photos'; },
      deleteText: function () { return 'The words, the list and its small copies are deleted from the server. Your photos stay where they are.'; }
    }
  });

  function words() {
    return wordsInput.value.trim();
  }

  // The middle square of bitmap on white, side x side pixels.
  function middleSquare(bitmap, side) {
    var canvas = document.createElement('canvas');
    var context = canvas.getContext('2d');
    var cropSide = Math.min(bitmap.width, bitmap.height);
    canvas.width = canvas.height = side;
    context.imageSmoothingQuality = 'high';
    context.fillStyle = '#fff';
    context.fillRect(0, 0, side, side);
    context.drawImage(bitmap, (bitmap.width - cropSide) / 2, (bitmap.height - cropSide) / 2, cropSide, cropSide, 0, 0, side, side);
    return canvas;
  }

  function jpegOf(canvas, maxBytes) {
    for (var tryPos = 0; tryPos < JPEG_QUALITIES.length; tryPos++) {
      var jpeg = webui.imageChoice.jpegBase64(canvas, JPEG_QUALITIES[tryPos], maxBytes);
      if (jpeg) {
        return jpeg;
      }
    }
    throw new Error('The small copy is too large.');
  }

  // The same photos go again with the next words; the server knows them by their bytes and computes only the words.
  function photosRequest(entry) {
    return webui.tableJob.sizedRequest(PATH, Object.assign(entry ? { model: entry.id } : {}, {
      words: words(),
      name: photoList.folder(),
      pictures: photoList.pictures()
    }), job.limits().max_body_bytes, function (maxText) {
      return 'The small copies of these photos are larger than ' + maxText + '. Choose fewer photos.';
    });
  }

  // "12 photos", or "the 50 best of 340 photos".
  function hitsText(info) {
    return info.hit_count < info.picture_count ? 'the ' + info.hit_count + ' best of ' + count(info.picture_count, 'photo')
      : count(info.hit_count, 'photo');
  }

  function cardElement(hit, hitPos, folder) {
    var card = newElement('li', 'similar-photos-card', '');
    var thumbnail = webui.photoList.thumbnailElement(hit.thumbnail);
    thumbnail.prepend(newElement('span', 'find-photos-rank', String(hitPos + 1)));
    card.append(thumbnail, webui.photoList.wordsElement(hit, folder));
    return card;
  }

  function drawResult(table, canCorrect, isReread, output) {
    var list = byId('find-photos-rows');
    byId('find-photos-asked').textContent = table.words;
    list.replaceChildren.apply(list, table.hits.map(function (hit, hitPos) { return cardElement(hit, hitPos, table.name); }));
    if (!isReread) {
      byId('find-photos-box').scrollTo(0, 0);
    }
    var text = [hitsText(output.info), table.name].filter(Boolean).join(' · ');
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  function savedRows(table) {
    return [['Rank', 'File', 'Width', 'Height', 'Bytes', 'Score'].map(textCell)].concat(table.hits.map(function (hit, hitPos) {
      function wholeNumber(value) { return numberCell(String(value), value); }
      return [wholeNumber(hitPos + 1), textCell(hit.name), wholeNumber(hit.width), wholeNumber(hit.height), wholeNumber(hit.bytes),
        numberCell(hit.score.toFixed(4), Number(hit.score.toFixed(4)))];
    }));
  }

  wordsInput.addEventListener('input', job.renderForm);
  photoList.render();
  job.start();
})();
