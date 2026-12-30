// Adds pictures to a ready image dataset, one after another: the sender, its progress, Stop and result for View
// pictures (dataset-pictures.js) and for the table of Classify (classify-batch.js). See docs/CLIENT.md "Datasets".
(function () {
  'use strict';

  var webui = window.webui;
  var classifiers = webui.classifiers;
  var LISTED_REFUSALS_MAX = 10;
  // Waits between the reads that tell whether the last picture arrived, about a minute in all.
  var CONTACT_WAITS_MS = [1000, 2000, 4000, 8000, 15000, 15000, 15000];
  // The server can still be saving a picture at the first read.
  var SAVE_WAIT_MS = 1000;
  var DELETED_TEXT = 'This dataset was deleted.';
  var LOST_TEXT = 'This page lost contact with the program, so the other pictures were not added.';

  function lostContactError() {
    return new webui.ApiError(0, LOST_TEXT);
  }

  // The run's part of a panel, added to host. config: hasDatasetName (the result names the dataset),
  // onAdded(picture, dataset), onEnd(result).
  // result: {datasetId, addedCount, isUnknown (the last picture may have been added), error (null after a whole run)}.
  webui.createDatasetAdd = function (host, config) {
    var element = webui.cloneTemplate('tpl-dataset-add-run');
    var running = webui.field(element, 'running');
    var stopButton = webui.field(element, 'stop');
    var summary = webui.field(element, 'summary');
    var refusedList = webui.field(element, 'refused');
    var run = null;   // {datasetId, dataset, part, total, addedCount, refused, isUnknown, stopSignal}

    host.appendChild(element);

    function isStopped() {
      return run.stopSignal.signal.aborted;
    }

    function wait(milliseconds) {
      return webui.waitOrAbort(milliseconds, run.stopSignal.signal);
    }

    function showProgress(position, text) {
      webui.setTextIfChanged(webui.field(element, 'progress-text'), isStopped() ? 'Stopping…' : text ||
        'Adding picture ' + (position + 1) + ' of ' + run.total);
      webui.setProgress(webui.field(element, 'progress'), position / run.total);
    }

    function clear() {
      running.hidden = summary.hidden = refusedList.hidden = true;
      summary.textContent = refusedList.textContent = '';
      classifiers.showListAlert(webui.field(element, 'error'), '');
    }

    function pictureCount(dataset, classIndex) {
      var category = dataset.categories[classIndex];
      return category.training + category.held_out;
    }

    // The file of a picture; one of the server is fetched now. A file that is gone refuses only this picture.
    async function readFile(picture) {
      if (picture.file) {
        return picture.file;
      }
      try {
        return await webui.fileChoice.fetchFile(picture.url, picture.name);
      } catch (error) {
        if (error.status) {
          return null;
        }
        throw lostContactError();
      }
    }

    function accept(picture, dataset) {
      run.dataset = dataset;
      run.addedCount++;
      config.onAdded(picture, dataset);
    }

    // After lost contact: true when the picture is in its class. Nothing is sent again. Throws what ends the run.
    async function settleLostPicture(position, picture) {
      showProgress(position, 'No contact with the program. Trying again…');
      webui.announce('No contact with the program. Trying again…');
      var answerCount = 0;
      var waitCount = 0;
      while (answerCount < 2 && waitCount < CONTACT_WAITS_MS.length && !isStopped()) {
        try {
          var dataset = (await webui.api.get(classifiers.datasetPath(run.datasetId))).dataset;
          if (dataset.revision > run.dataset.revision &&
            pictureCount(dataset, picture.classIndex) > pictureCount(run.dataset, picture.classIndex)) {
            accept(picture, dataset);
            return true;
          }
          answerCount++;
          if (answerCount < 2) {
            await wait(SAVE_WAIT_MS);
          }
        } catch (error) {
          if (!webui.isUploadRetryable(error)) {
            throw error;
          }
          await wait(CONTACT_WAITS_MS[waitCount]);
          waitCount++;
        }
      }
      run.isUnknown = answerCount < 2;
      return false;
    }

    async function add(position, picture) {
      showProgress(position);
      var file = await readFile(picture);
      var prepared = file ? await classifiers.preparePicture({ getFile: function () { return file; } })
        : { problem: 'it could not be read from the server.' };
      if (prepared.problem) {
        run.refused.push(picture.name + ': ' + prepared.problem);
        return;
      }
      if (isStopped()) {
        return;
      }
      var path = '/api/datasets/pictures/' + encodeURIComponent(run.datasetId) + '/' + picture.classIndex +
        '?add=' + run.part;
      try {
        var reply = await webui.datasetPictureChange.retryOnce(function () {
          return webui.fileChoice.uploadBlob(path, prepared.blob);
        });
        accept(picture, reply.dataset);
      } catch (error) {
        if (classifiers.isPictureRefusal(error)) {
          run.refused.push(picture.name + ': ' + error.message);
        } else if (webui.isUploadRetryable(error) && error.status !== 429) {
          var isAdded = await settleLostPicture(position, picture);
          if (!isAdded || position < run.total - 1) {
            throw new webui.ApiError(0, run.isUnknown ? LOST_TEXT + ' It is not known whether ' +
              classifiers.quoted(picture.name) + ' was added: look in View pictures before you add it again.' : LOST_TEXT);
          }
        } else {
          throw error;
        }
      }
    }

    function showRefused() {
      refusedList.textContent = '';
      run.refused.slice(0, LISTED_REFUSALS_MAX).concat(run.refused.length > LISTED_REFUSALS_MAX
        ? 'and ' + (run.refused.length - LISTED_REFUSALS_MAX) + ' more.' : []).forEach(function (text) {
        var item = document.createElement('li');
        item.textContent = text;
        refusedList.appendChild(item);
      });
      refusedList.hidden = !run.refused.length;
    }

    // "Added 7 of 20 pictures.", "Added 12 pictures to "Pets"."
    // The focus moves to it with takesFocus; a screen reader then reads it there, so only the rest is announced.
    function showSummary(takesFocus) {
      summary.textContent = 'Added ' + (run.addedCount < run.total ? run.addedCount + ' of ' : '') +
        classifiers.count(run.total, 'picture') + (config.hasDatasetName && run.dataset
        ? ' to ' + classifiers.quoted(run.dataset.name) : '') + '.';
      summary.hidden = false;
      if (takesFocus) {
        summary.focus();
      }
      var announcement = [takesFocus ? '' : summary.textContent, run.refused.length
        ? classifiers.count(run.refused.length, 'picture') + ' not taken.' : ''].join(' ').trim();
      if (announcement) {
        webui.announce(announcement);
      }
    }

    // pictures: [{name, classIndex, file or url}]; part: 'auto', 'training' or 'held-out'.
    async function start(datasetId, part, pictures) {
      if (run) {
        return;
      }
      clear();
      run = { datasetId: datasetId, dataset: null, part: part, total: pictures.length, addedCount: 0, refused: [],
        isUnknown: false, stopSignal: new window.AbortController() };
      var failure = null;
      webui.setDisabledReason(stopButton, 'stopping', null);
      running.hidden = false;
      showProgress(0);
      stopButton.focus();
      try {
        run.dataset = (await webui.api.get(classifiers.datasetPath(datasetId))).dataset;
        if (!classifiers.limits()) {
          await classifiers.refreshList();
        }
        for (var position = 0; position < pictures.length && !isStopped(); position++) {
          await add(position, pictures[position]);
        }
      } catch (error) {
        failure = error;
      }
      var hadFocus = element.contains(document.activeElement) || document.activeElement === document.body;
      running.hidden = true;
      showSummary(hadFocus && host.getClientRects().length > 0);
      showRefused();
      classifiers.showListAlert(webui.field(element, 'error'), !failure ? ''
        : failure.code === 'dataset_not_found' ? DELETED_TEXT : classifiers.failureText(failure));
      var result = { datasetId: datasetId, addedCount: run.addedCount, isUnknown: run.isUnknown, error: failure };
      run = null;
      if (result.addedCount || result.isUnknown) {
        document.dispatchEvent(new CustomEvent('webui:dataset-changed'));
      }
      config.onEnd(result);
    }

    // The picture on its way arrives first; the pictures added so far stay.
    function stop() {
      if (run) {
        run.stopSignal.abort();
        webui.setDisabledReason(stopButton, 'stopping', true);
        webui.setTextIfChanged(webui.field(element, 'progress-text'), 'Stopping…');
      }
    }

    stopButton.onclick = stop;

    return {
      start: start,
      stop: stop,
      clear: clear,
      isRunning: function () {
        return run !== null;
      }
    };
  };
})();
