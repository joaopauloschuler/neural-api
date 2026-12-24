/*
 * picture-several.js -- 2 to 20 pictures at once on Image Enlarge, Cut Out, Colorize and Blur
 * Background (picture-screen.js): the
 * list under the drop area, and the entries from which the task screen (taskscreen.js, a named run)
 * uploads and starts them one after another. See docs/CLIENT.md "Picture screens".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var pictures = webui.imageChoice;

  var MAX_PICTURES = 20;

  function imagesText(count) {
    return count + (count === 1 ? ' image' : ' images');
  }

  // config: prefix, words (of the picture screen), limits(), resultSize(width, height), canMakeSmaller,
  // busyText() (why no picture can be taken now, or ''), onOpen() (the single choice gives way), onChange().
  function createPictureSeveral(config) {
    var prefix = config.prefix;
    var block = byId(prefix + '-several');
    var list = byId(prefix + '-several-list');
    var submitButton = byId(prefix + '-submit');
    var chooseButton = byId(prefix + '-choose');
    // {file, pos, name, sentName, isReading, width, height, isSentAsIs, problem, element} per picture; pos: its place in the choice.
    var rows = [];
    var chooseSerial = 0;
    var prepared = null;   // {body, entries}: the first body of the list and the pictures of its run
    var isRefusalForBusy = false;

    // ------------------------------------------------------------ the list

    function isAboveLimits(row) {
      return pictures.tooLargeText(row.width, row.height, config.limits()) !== '';
    }

    // The refusal of a row that was read, by the limits known now; '' when it can go.
    function problemText(row) {
      var limits = config.limits();
      if (row.isReading || row.problem) {
        return row.problem;
      }
      if (isAboveLimits(row)) {
        return config.canMakeSmaller ? '' : pictures.tooLargeText(row.width, row.height, limits);
      }
      return pictures.tooManyBytesText(row.isSentAsIs ? row.file.size : 0, limits);
    }

    function isSendable(row) {
      return !row.isReading && !problemText(row);
    }

    // "640 × 480 → 1280 × 960"; "2508 × 1672 · made smaller from 6000 × 4000" for a picture above the limits.
    function detailText(row) {
      if (row.isReading) {
        return 'Reading the image…';
      }
      var size = pictures.sizeText(row.width, row.height);
      var problem = problemText(row);
      if (problem) {
        return problem;
      }
      if (isAboveLimits(row)) {
        var smaller = pictures.sizeWithinLimits(row.width, row.height, config.limits());
        return pictures.sizeText(smaller.width, smaller.height) + ' · made smaller from ' + size;
      }
      var result = config.resultSize(row.width, row.height);
      return size + (result ? ' → ' + pictures.sizeText(result.width, result.height) : '');
    }

    // The label counts the pictures that can go, also those still being read.
    function render() {
      var goodCount = rows.filter(function (row) {
        return !problemText(row);
      }).length;
      block.hidden = rows.length === 0;
      webui.setTextIfChanged(byId(prefix + '-several-heading'), imagesText(rows.length));
      webui.setTextIfChanged(webui.field(submitButton, 'label'),
        goodCount ? (config.words.severalLabel || config.words.submitLabel) + ' ' + imagesText(goodCount) : config.words.submitLabel);
      rows.forEach(function (row) {
        row.element.setAttribute('data-state', problemText(row) ? 'refused' : 'chosen');
        webui.fillFields(row.element, { name: row.name, detail: detailText(row) });
      });
      webui.placeRows(list, rows.map(function (row) {
        return row.element;
      }));
    }

    function setRows(newRows) {
      rows = newRows;
      render();
      config.onChange();
    }

    function clear() {
      chooseSerial += 1;
      setRows([]);
    }

    // Why a result sent here does not join the open list.
    function refuseOutput() {
      showRefusal('This image was not added, because ' + imagesText(rows.length) + (rows.length === 1 ? ' is' : ' are') +
        ' already chosen. Clear the list first.');
    }

    function reason() {
      if (rows.some(function (row) { return row.isReading; })) {
        return 'Wait until the images have been read.';
      }
      return rows.some(isSendable) ? '' : 'None of these images can be used. Choose other images.';
    }

    function showRefusal(text, isForBusy) {
      isRefusalForBusy = isForBusy === true;
      webui.setAlertText(byId(prefix + '-several-refusal'), text);
    }

    // ------------------------------------------------------------ choosing

    async function readRow(row) {
      try {
        var picture = await pictures.readPicture(row.file);
        row.width = picture.bitmap.width;
        row.height = picture.bitmap.height;
        row.isSentAsIs = picture.isSentAsIs;
        picture.bitmap.close();
      } catch (error) {
        row.problem = pictures.unreadableText(row.sentName);
      }
      row.isReading = false;
    }

    async function readRows(ownRows, serial, wasChooseFocused) {
      for (var rowPos = 0; rowPos < ownRows.length; rowPos += 1) {
        await readRow(ownRows[rowPos]);
        if (serial !== chooseSerial) {
          return;
        }
        render();
      }
      config.onChange();
      // Another screen or mode may show by now.
      if (chooseButton.closest('[data-screen-state]').hidden) {
        return;
      }
      var refusedCount = rows.filter(problemText).length;
      webui.announce(imagesText(rows.length) + ' chosen.' + (refusedCount ? ' ' + refusedCount + ' cannot be used.' : ''));
      if (wasChooseFocused && !submitButton.disabled &&
          (document.activeElement === chooseButton || document.activeElement === document.body)) {
        submitButton.focus();
      }
    }

    function open(files) {
      var focused = document.activeElement;
      var wasChooseFocused = focused === chooseButton || focused === byId(prefix + '-choose-other');
      config.onOpen();
      if (wasChooseFocused) {
        chooseButton.focus();
      }
      chooseSerial += 1;
      setRows(files.map(function (file, filePos) {
        var sentName = webui.fileChoice.displayName(file.name);
        return { file: file, pos: filePos, name: sentName || 'Image ' + (filePos + 1), sentName: sentName, isReading: true,
          width: 0, height: 0, isSentAsIs: false, problem: '', element: webui.cloneTemplate('tpl-picture-several-row') };
      }));
      list.scrollTop = 0;
      readRows(rows, chooseSerial, wasChooseFocused);
    }

    // The files of one choice, drop or paste: true when they are taken or refused here;
    // one file is left to the single choice.
    function takeFiles(files) {
      var busyText = config.busyText();
      if (busyText) {
        showRefusal(busyText, true);
        return true;
      }
      if (files.length > MAX_PICTURES) {
        showRefusal('Choose up to ' + MAX_PICTURES + ' images at once. You chose ' + files.length + '.');
        return true;
      }
      showRefusal('');
      if (files.length === 1) {
        clear();
        return false;
      }
      open(files);
      return true;
    }

    // ------------------------------------------------------------ sending

    // The upload of one picture, read again at its turn: a promise of its request body with the fields of the run.
    async function makeBody(row, fields) {
      var problem = problemText(row);
      if (problem) {
        throw new Error(problem);
      }
      var picture = null;
      try {
        picture = await pictures.readPicture(row.file);
      } catch (error) {
        throw new Error(pictures.unreadableText(''));
      }
      try {
        var blob = await pictures.blobWithinLimits(row.file, picture, config.limits());
      } finally {
        picture.bitmap.close();
      }
      var reply = await webui.fileChoice.uploadBlob('/api/uploads', blob);
      return Object.assign(row.sentName ? { upload: reply.upload.id, name: row.sentName } : { upload: reply.upload.id },
        fields);
    }

    function removeRow(row) {
      setRows(rows.filter(function (other) {
        return other !== row;
      }));
    }

    // A busy program says nothing about the picture, which can be sent again.
    function refuseRow(row, error) {
      row.problem = error.code === 'busy' ? '' : error.message;
      setRows(rows);
    }

    // The first accepted picture also takes the refused ones off the list; a stopped one returns to its
    // place, unless the user chose other pictures meanwhile.
    function entryOf(row, rowPos, fields) {
      var serial = chooseSerial;
      return { name: row.name, makeBody: function () {
        return makeBody(row, fields);
      }, onEnd: function (error) {
        if (error) {
          refuseRow(row, error);
          return;
        }
        if (rowPos === 0) {
          rows = rows.filter(isSendable);
        }
        removeRow(row);
      }, onStopped: function () {
        if (serial === chooseSerial) {
          setRows(rows.concat(row).sort(function (first, second) {
            return first.pos - second.pos;
          }));
        }
      } };
    }

    // The body of the first picture that can go; the others follow through batchBodies.
    // fields: the screen's own request fields, the same for every picture of the run.
    async function firstBody(fields) {
      var sentRows = rows.filter(isSendable);
      var sendStatus = byId(prefix + '-send-status');
      showRefusal('');
      webui.setTextIfChanged(sendStatus, 'Sending the image…');
      try {
        var body = await makeBody(sentRows[0], fields);
        prepared = { body: body, entries: sentRows.map(function (row, rowPos) {
          return entryOf(row, rowPos, fields);
        }) };
        return body;
      } catch (error) {
        if (webui.pictureScreens.isRefusalForAll(error)) {
          throw error;
        }
        refuseRow(sentRows[0], error);
        throw new webui.ApiError(error.status, '"' + sentRows[0].name + '": ' + error.message, false, error.code);
      } finally {
        webui.setTextIfChanged(sendStatus, '');
      }
    }

    // The entries of the list for the body that firstBody made; any other body (Enlarge again) stays one job.
    function batchBodies(body) {
      var entries = prepared && prepared.body === body ? prepared.entries : [body];
      prepared = null;
      return entries;
    }

    byId(prefix + '-several-clear').addEventListener('click', function () {
      var busyText = config.busyText();
      showRefusal(busyText, true);
      if (busyText) {
        return;
      }
      clear();
      chooseButton.focus();
    });
    webui.jobs.subscribe(function () {
      if (isRefusalForBusy && !config.busyText()) {
        showRefusal('');
      }
    });

    return {
      takeFiles: takeFiles,
      isOpen: function () {
        return rows.length > 0;
      },
      reason: reason,
      render: render,
      refuseOutput: refuseOutput,
      firstBody: firstBody,
      batchBodies: batchBodies
    };
  }

  webui.createPictureSeveral = createPictureSeveral;
})();
