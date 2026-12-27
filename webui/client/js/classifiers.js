// Classifiers selects an existing dataset. Only Datasets creates image import dialogs.
window.webui.createImageDatasetForm = function (dialog) {
  'use strict';

  var webui = window.webui;
  var byId = dialog ? dialog.byId : webui.byId;
  var dialogHub;

  var imageChoice = webui.imageChoice;

  var NEW_ROUTE = 'new';
  var START_ROUTE = 'start';
  var NETWORK_ROUTE = 'network';
  var TRAIN_ROUTE = 'train';
  var CLASSIFY_ROUTE = 'classify';
  var DETAILS_ROUTE = 'details';
  var MIN_CLASS_PICTURES = 2;
  // The server's categories_min, for the plan shown before GET /api/datasets has answered.
  var MIN_CLASSES = 2;
  var BUSY_RETRY_MS = 1000;
  var BUSY_RETRIES_MAX = 3;
  // Waits between the tries of one request without contact (webui.isUploadRetryable), about a minute in all.
  var CONTACT_WAITS_MS = [1000, 2000, 4000, 8000, 15000, 15000, 15000];
  var NO_CONTACT_TEXT = 'No contact with the program. Trying again…';
  // The longest a lost finish reply is followed up, also while the program answers.
  var FINISH_FOLLOW_MAX_MS = 10 * 60 * 1000;
  var NAMED_FILES_MAX = 3;
  var LISTED_REFUSALS_MAX = 10;
  // The server refuses a delete with dataset_busy while a picture is being written.
  var DELETE_RETRY_MS = 500;
  var DELETE_RETRIES_MAX = 6;
  var LIST_RETRY_MS = 5000;
  var RECENT_ITEMS = 3;
  // Picture files by name; one the browser cannot open is refused when it is read.
  var PICTURE_NAME = /\.(png|jpe?g|jfif|gif|bmp|webp|avif|tiff?|heic|heif)$/i;
  // Server refusals of one picture (as POST /api/uploads); the send goes on without it.
  var PICTURE_REFUSAL_CODES = ['upload_empty', 'not_an_image', 'image_format_not_accepted', 'image_damaged',
    'too_many_pixels'];
  var NO_FOLDER_INPUT_TEXT = 'This browser cannot open a folder from a page. Use a recent Chrome, Edge, Firefox or Safari.';
  var NO_FOLDER_DROP_TEXT = 'This browser does not give the page a dropped folder. Press "Choose a folder" instead.';
  var ONE_FOLDER_TEXT = 'Drop one folder: the folder that holds a folder for each class.';
  var NO_FILES_TEXT = 'The folder holds no files. Choose the folder that holds a folder for each class.';
  var SOURCE_WORDS = { server: 'Server folder', folder: 'Your folder', huggingface: 'Hugging Face', well_known: 'Well-known set' };
  // The import state with nothing chosen yet, by source.
  var IDLE_STATES = { folder: 'empty', huggingface: 'hub' };

  var screen = null;
  var listReply = null;     // the last GET /api/datasets: {now_ms, datasets, limits}
  var listError = '';
  var listQueue = Promise.resolve();
  var listRetryTimer = 0;
  var listListeners = [];
  var folder = null;        // {name, classes: [{name, records}], strayCount, deeperCount, otherNames}
  var plan = null;          // planFolder(folder) for the limits known
  var send = null;          // the send in progress (startSend)
  var readSerial = 0;

  // ---------------------------------------------------------------- words

  function count(number, singular, plural) {
    return number.toLocaleString('en-US') + ' ' + (number === 1 ? singular : plural || singular + 's');
  }

  function quoted(text) {
    return '"' + text + '"';
  }

  // An accuracy (0 to 1) as "95.8%".
  function percentText(rate) {
    return (Math.round(rate * 1000) / 10) + '%';
  }

  // "a, b and c", "a, b, c and 4 more".
  function namedList(names, namedMax) {
    var shown = names.slice(0, namedMax).map(quoted);
    var restCount = names.length - shown.length;
    if (restCount > 0) {
      return shown.join(', ') + ' and ' + restCount.toLocaleString('en-US') + ' more';
    }
    return shown.length > 1 ? shown.slice(0, -1).join(', ') + ' and ' + shown[shown.length - 1] : shown.join('');
  }

  // "today", "yesterday", or the date, by the server's clock.
  function addedText(addedMs, nowMs) {
    var added = new Date(addedMs);
    var dayMs = 24 * 60 * 60 * 1000;
    var startOfToday = new Date(nowMs);
    startOfToday.setHours(0, 0, 0, 0);
    if (addedMs >= startOfToday.getTime()) {
      return 'today';
    }
    if (addedMs >= startOfToday.getTime() - dayMs) {
      return 'yesterday';
    }
    return added.toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' });
  }

  // The refusal of a dataset or class name by the server's rule, '' when it is taken.
  function nameProblem(name, charsMax) {
    var trimmed = name.trim();
    var charCount = Array.from(trimmed).length;
    if (!trimmed) {
      return 'empty';
    }
    if (charCount > charsMax) {
      return 'long';
    }
    return webui.fileChoice.displayName(trimmed) === trimmed ? '' : 'characters';
  }

  // ---------------------------------------------------------------- reading a folder

  // records: [{parts (path below the chosen folder), getFile()}]; subfolders are the classes.
  function sortFolder(folderName, records) {
    var classByName = Object.create(null);
    var result = { name: folderName, classes: [], strayCount: 0, deeperCount: 0, otherNames: [] };
    function classOf(className) {
      if (!classByName[className]) {
        classByName[className] = { name: className, records: [] };
        result.classes.push(classByName[className]);
      }
      return classByName[className];
    }
    records.forEach(function (record) {
      // Every subfolder is a class, also one without pictures (it gets its left-out sentence).
      if (record.isFolder || record.parts.length > 1) {
        classOf(record.parts[0]);
      }
      if (record.isFolder) {
        return;
      }
      var fileName = record.parts[record.parts.length - 1];
      if (!PICTURE_NAME.test(fileName)) {
        result.otherNames.push(fileName);
      } else if (record.parts.length === 1) {
        result.strayCount += 1;
      } else if (record.parts.length > 2) {
        result.deeperCount += 1;
      } else {
        classOf(record.parts[0]).records.push(record);
      }
    });
    result.classes.sort(function (a, b) {
      return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
    });
    result.classes.forEach(function (folderClass) {
      folderClass.records.sort(function (a, b) {
        return a.parts[1] < b.parts[1] ? -1 : a.parts[1] > b.parts[1] ? 1 : 0;
      });
    });
    return result;
  }

  // The files of <input webkitdirectory>: webkitRelativePath is "folder/class/file".
  function folderFromInput(files) {
    var records = Array.prototype.map.call(files, function (file) {
      var parts = (file.webkitRelativePath || file.name).split('/');
      return {
        folderName: parts.length > 1 ? parts[0] : '',
        parts: parts.length > 1 ? parts.slice(1) : parts,
        getFile: function () {
          return Promise.resolve(file);
        }
      };
    });
    return sortFolder(records.length ? records[0].folderName : '', records);
  }

  // Every entry of a dropped directory; readEntries answers in batches until an empty one.
  function directoryEntries(directory) {
    var reader = directory.createReader();
    var entries = [];
    return new Promise(function (resolve, reject) {
      function readBatch() {
        reader.readEntries(function (batch) {
          if (!batch.length) {
            resolve(entries);
            return;
          }
          entries = entries.concat(Array.prototype.slice.call(batch));
          readBatch();
        }, reject);
      }
      readBatch();
    });
  }

  function walkDirectory(directory, parts, records) {
    return directoryEntries(directory).then(function (entries) {
      return Promise.all(entries.map(function (entry) {
        var entryParts = parts.concat(entry.name);
        if (entry.isDirectory) {
          // An empty class folder still shows (with input webkitdirectory it is not listed at all).
          if (!parts.length) {
            records.push({ parts: entryParts, isFolder: true });
          }
          return walkDirectory(entry, entryParts, records);
        }
        records.push({
          parts: entryParts,
          getFile: function () {
            return new Promise(function (resolve, reject) {
              entry.file(resolve, reject);
            });
          }
        });
        return null;
      }));
    });
  }

  // The one folder of a drop as a FileSystemDirectoryEntry, or {problem}; read while the event lasts.
  function droppedDirectory(event) {
    var items = event.dataTransfer.items;
    if (!items || !items.length || typeof items[0].webkitGetAsEntry !== 'function') {
      return { problem: NO_FOLDER_DROP_TEXT };
    }
    var entries = Array.prototype.map.call(items, function (item) {
      return item.kind === 'file' ? item.webkitGetAsEntry() : null;
    }).filter(Boolean);
    if (entries.length !== 1 || !entries[0].isDirectory) {
      return { problem: ONE_FOLDER_TEXT };
    }
    return { directory: entries[0] };
  }

  // ---------------------------------------------------------------- the plan

  // What is sent, what is left out and why, and the refusal of the whole folder ('' when none);
  // limits null (the server has not answered): only the page's own rules are applied.
  function planFolder(chosen, limits) {
    var result = { classes: [], leftOut: [], pictureCount: 0, refusal: '' };
    var takenNames = Object.create(null);
    var nameCharsMax = limits ? limits.category_name_chars_max : Infinity;
    var categoriesMin = limits ? limits.categories_min : MIN_CLASSES;
    chosen.classes.forEach(function (folderClass) {
      var name = folderClass.name.trim();
      var problem = nameProblem(folderClass.name, nameCharsMax);
      var pictureCount = folderClass.records.length;
      var start = 'The folder ' + quoted(folderClass.name) + ' is left out: ';
      if (problem === 'long') {
        result.leftOut.push(start + 'a class name may have at most ' + limits.category_name_chars_max +
          ' characters. Rename the folder to use it.');
      } else if (problem) {
        result.leftOut.push(start + 'a class name may not hold line breaks, control characters or text-direction' +
          ' marks. Rename the folder to use it.');
      } else if (takenNames[name]) {
        result.leftOut.push(start + 'its name is the same as ' + quoted(name) + ' once the spaces at its ends are' +
          ' removed.');
      } else if (!pictureCount) {
        result.leftOut.push(start + 'it holds no pictures.');
      } else if (pictureCount < MIN_CLASS_PICTURES) {
        result.leftOut.push(start + 'it holds ' + count(pictureCount, 'picture') + ', and a class needs at least ' +
          MIN_CLASS_PICTURES + '.');
      } else {
        takenNames[name] = true;
        result.classes.push({ name: name, records: folderClass.records });
        result.pictureCount += pictureCount;
      }
    });
    if (chosen.strayCount) {
      result.leftOut.push(count(chosen.strayCount, 'picture') + ' directly in ' + quoted(chosen.name) +
        (chosen.strayCount === 1 ? ' is' : ' are') + ' left out: only pictures inside a class folder are used.');
    }
    if (chosen.deeperCount) {
      result.leftOut.push(count(chosen.deeperCount, 'picture') + ' in folders inside the class folders ' +
        (chosen.deeperCount === 1 ? 'is' : 'are') + ' left out: only pictures directly inside a class folder are' +
        ' used. If the classes are one level down, choose that folder.');
    }
    if (chosen.otherNames.length) {
      result.leftOut.push(count(chosen.otherNames.length, 'file') + ' that ' +
        (chosen.otherNames.length === 1 ? 'is not a picture is' : 'are not pictures are') + ' left out: ' +
        namedList(chosen.otherNames, NAMED_FILES_MAX) + '.');
    }
    var classCount = result.classes.length;
    if (classCount < categoriesMin) {
      result.refusal = 'A classifier needs at least ' + categoriesMin + ' classes with ' +
        MIN_CLASS_PICTURES + ' or more pictures each, and this folder has ' + (classCount ? classCount : 'none') +
        '. Choose a folder with a subfolder of pictures for each class.';
    } else if (!limits) {
      return result;
    } else if (classCount > limits.categories_max) {
      result.refusal = 'This folder has ' + count(classCount, 'class', 'classes') + '; this program takes at most ' +
        limits.categories_max.toLocaleString('en-US') + '. Choose a folder with fewer subfolders.';
    } else if (result.pictureCount > limits.pictures_max) {
      result.refusal = 'The classes of this folder hold ' + count(result.pictureCount, 'picture') +
        '; this program keeps at most ' + limits.pictures_max.toLocaleString('en-US') +
        ' in one dataset. Choose a folder with fewer pictures.';
    }
    return result;
  }

  // ---------------------------------------------------------------- image import: render

  function pictures() {
    return byId('classifiers-pictures');
  }

  function setStep(state) {
    pictures().setAttribute('data-state', state);
  }

  function step() {
    return pictures().getAttribute('data-state');
  }

  function limits() {
    return listReply ? listReply.limits : null;
  }

  function showSendError(title, text) {
    byId('classifiers-send-error').hidden = !title;
    byId('classifiers-send-error-title').textContent = title || '';
    byId('classifiers-send-error-text').textContent = text || '';
  }

  function showSendNote(text) {
    var note = byId('classifiers-send-note');
    note.hidden = !text;
    webui.setTextIfChanged(note, text || '');
  }

  function fillList(listId, sentences) {
    var list = byId(listId);
    list.textContent = '';
    sentences.forEach(function (sentence) {
      var item = document.createElement('li');
      item.textContent = sentence;
      list.appendChild(item);
    });
  }

  // A row of texts: the first a row header, the others numbers (right-aligned).
  function appendTableRow(body, cells) {
    var row = document.createElement('tr');
    cells.forEach(function (text, cellPos) {
      var cell = document.createElement(cellPos === 0 ? 'th' : 'td');
      if (cellPos === 0) {
        cell.scope = 'row';
      } else {
        cell.className = 'text-end';
      }
      cell.textContent = text;
      row.appendChild(cell);
    });
    body.appendChild(row);
  }

  function fillRows(tbodyId, rows) {
    var body = byId(tbodyId);
    body.textContent = '';
    rows.forEach(function (cells) {
      appendTableRow(body, cells);
    });
  }

  // The reason Save waits; '' when the pictures can go.
  function saveReason() {
    return plan.refusal || newDatasetReason(byId('classifiers-name').value);
  }

  // Why no new dataset named name can be made now (the store's limits and name rule); '' when it can.
  function newDatasetReason(name, reply) {
    reply = reply || listReply;
    var datasetLimits = reply && reply.limits;
    if (!datasetLimits) {
      return 'The program\'s limits for datasets are not known yet, so the pictures wait. ' +
        (listError ? listError + ' The page asks again every few seconds.' : 'Wait until the program has answered.');
    }
    if (reply.datasets.length >= datasetLimits.datasets_max) {
      return 'This program keeps at most ' + datasetLimits.datasets_max + ' datasets, and there are ' +
        reply.datasets.length + '. Delete a dataset you no longer need on the Datasets screen, then try again.';
    }
    var problem = nameProblem(name, datasetLimits.name_chars_max);
    if (problem === 'empty') {
      return 'Type a name for the dataset.';
    }
    if (problem === 'long') {
      return webui.tooLongReason('The dataset name', Array.from(name.trim()).length, datasetLimits.name_chars_max);
    }
    if (problem) {
      return 'The dataset name may not hold line breaks, control characters or text-direction marks.';
    }
    return '';
  }

  function renderSaveReason() {
    webui.setDisabledReason(byId('classifiers-save'), 'pictures', folder && plan ? saveReason() : true);
  }

  // The table of classes and the left-out sentences for the chosen folder and the known limits.
  function renderPlan() {
    if (!folder) {
      renderSaveReason();
      return;
    }
    plan = planFolder(folder, limits());
    webui.setTextIfChanged(byId('classifiers-found-heading'), 'Found in the folder ' + quoted(folder.name));
    webui.setTextIfChanged(byId('classifiers-found-summary'), count(plan.classes.length, 'class', 'classes') +
      ' · ' + count(plan.pictureCount, 'picture'));
    fillRows('classifiers-class-list', plan.classes.map(function (folderClass) {
      return [folderClass.name, folderClass.records.length.toLocaleString('en-US')];
    }));
    fillList('classifiers-left-out', plan.leftOut);
    renderSaveReason();
  }

  function setReadStatus(text) {
    webui.setTextIfChanged(byId('classifiers-read-status'), text);
  }

  function showDropError(text) {
    webui.setAlertText(byId('classifiers-drop-error'), text);
  }

  // A folder read: the table shows, the summary or the refusal is spoken, the focus goes on.
  function takeFolder(chosen) {
    setReadStatus('');
    if (!chosen.classes.length && !chosen.strayCount && !chosen.otherNames.length) {
      setStep('empty');
      showDropError(NO_FILES_TEXT);
      return;
    }
    folder = chosen;
    plan = null;
    showSendError('');
    showSendNote('');
    byId('classifiers-name').value = chosen.name;
    setStep('chosen');
    renderPlan();
    var save = byId('classifiers-save');
    webui.announce(plan.refusal || chosen.name + ': ' + count(plan.classes.length, 'class', 'classes') + ', ' +
      count(plan.pictureCount, 'picture') + '.');
    (save.disabled ? byId('classifiers-found-heading') : save).focus();
  }

  // records: a promise of the folder; a newer choice drops an older read.
  function readFolder(folderPromise) {
    if (send) {
      return;
    }
    readSerial += 1;
    var serial = readSerial;
    chooseSource('folder');
    showDropError('');
    setReadStatus('Reading the folder…');
    setStep('reading');
    folderPromise.then(function (chosen) {
      if (serial === readSerial) {
        takeFolder(chosen);
      }
    }).catch(function (error) {
      if (serial === readSerial) {
        window.console.error('Classifiers: the folder could not be read', error);
        clearFolder();
        showDropError('The folder could not be read. Choose it again, or press "Choose a folder".');
      }
    });
  }

  function clearFolder() {
    readSerial += 1;
    folder = null;
    plan = null;
    setReadStatus('');
    showDropError('');
    showSendError('');
    showSendNote('');
    setStep(IDLE_STATES[source()]);
    renderSaveReason();
  }

  // ---------------------------------------------------------------- image import: the source

  function source() {
    return byId('classifiers-source-hub').checked ? 'huggingface' : 'folder';
  }

  function chooseSource(sourceName) {
    byId(sourceName === 'huggingface' ? 'classifiers-source-hub' : 'classifiers-source-folder').checked = true;
    if (send || step() === 'reading' || step() === 'saved' || step() === 'downloading') {
      return;
    }
    setStep(sourceName === 'huggingface' ? 'hub' : folder ? 'chosen' : 'empty');
  }

  // ---------------------------------------------------------------- image import: sending

  function datasetPath(datasetId) {
    return '/api/datasets/' + encodeURIComponent(datasetId);
  }

  // Keep the original dimensions, converting only when the server needs an upright PNG.
  // record: {getFile()}. Resolves {blob}, with problem when the picture cannot be sent.
  async function preparePicture(record) {
    var picture;
    try {
      var file = await record.getFile();
      var imageLimits = Object.assign({ taker: 'this program' }, limits());
      picture = await imageChoice.readPicture(file);
      var bitmap = picture.bitmap;
      var problem = imageChoice.tooLargeText(bitmap.width, bitmap.height, imageLimits);
      if (problem) {
        return { problem: problem };
      }
      var blob = await imageChoice.fileToSend({
        file: file, isSentAsIs: picture.isSentAsIs, bitmap: bitmap, width: bitmap.width, height: bitmap.height
      });
      return { blob: blob, problem: imageChoice.tooManyBytesText(blob.size, imageLimits) };
    } catch (error) {
      return { problem: 'this browser cannot open it as a picture.' };
    } finally {
      if (picture) {
        picture.bitmap.close();
      }
    }
  }

  function wait(milliseconds) {
    return new Promise(function (resolve) {
      window.setTimeout(resolve, milliseconds);
    });
  }

  function stoppedError() {
    return new Error('stopped');
  }

  // The server refused only this picture.
  function isPictureRefusal(error) {
    return error.status === 400 && PICTURE_REFUSAL_CODES.indexOf(error.code) >= 0;
  }

  // Waits before the next try of a request without contact; an outage is announced at its first wait.
  function waitForContact(retryCount) {
    webui.setTextIfChanged(byId('classifiers-send-text'), NO_CONTACT_TEXT);
    if (retryCount === 0) {
      webui.announce(NO_CONTACT_TEXT);
    }
    return wait(CONTACT_WAITS_MS[retryCount]);
  }

  // Whether the server holds one picture more in this class than its last known count.
  async function isPictureStored(current, classPos) {
    var reply = await webui.api.get(datasetPath(current.datasetId), { signal: current.controller.signal });
    var storedCount = reply.dataset.categories[classPos].training;
    if (storedCount <= current.storedCounts[classPos]) {
      return false;
    }
    current.storedCounts[classPos] = storedCount;
    return true;
  }

  // One picture into its class; resolves 'sent', 'refused' or 'full' (the dataset reached a limit).
  // After lost contact it is sent again only when the server did not store it.
  async function postPicture(current, pos, blob) {
    var item = current.queue[pos];
    var path = '/api/datasets/pictures/' + encodeURIComponent(current.datasetId) + '/' + item.classPos;
    var busyRetryCount = 0;
    var contactRetryCount = 0;
    while (!current.isStopped) {
      try {
        if (contactRetryCount) {
          if (await isPictureStored(current, item.classPos)) {
            return 'sent';
          }
          if (current.isStopped) {
            break;
          }
          renderSendProgress(current, pos);
        }
        var reply = await webui.api.postFile(path, blob, { signal: current.controller.signal, timeoutMs: 0 });
        current.storedCounts[item.classPos] = reply.picture.category_pictures;
        return 'sent';
      } catch (error) {
        if (current.isStopped) {
          break;
        }
        if (isPictureRefusal(error)) {
          current.refused.push(item.label + ': ' + error.message);
          return 'refused';
        }
        if (error.code === 'dataset_full') {
          current.fullText = error.message;
          return 'full';
        }
        if (error.status === 429 && busyRetryCount < BUSY_RETRIES_MAX) {
          // Another tab's picture, or this one after lost contact, holds the server's one picture slot.
          await wait(BUSY_RETRY_MS);
          busyRetryCount += 1;
        } else if (webui.isUploadRetryable(error) && (error.status !== 429 || contactRetryCount) &&
          !error.isAborted && contactRetryCount < CONTACT_WAITS_MS.length) {
          await waitForContact(contactRetryCount);
          contactRetryCount += 1;
        } else {
          throw error;
        }
      }
    }
    throw stoppedError();
  }

  function renderSendProgress(current, sentPos) {
    var total = current.queue.length;
    var fraction = total ? sentPos / total : 0;
    var elapsedMs = Date.now() - current.startedMs;
    webui.setTextIfChanged(byId('classifiers-send-text'), sentPos < total
      ? 'Sending picture ' + (sentPos + 1).toLocaleString('en-US') + ' of ' + total.toLocaleString('en-US')
      : 'Finishing the dataset');
    webui.setTextIfChanged(byId('classifiers-send-eta'), sentPos < total
      ? webui.formatEta(webui.estimateSecondsLeft(elapsedMs, fraction)) : '');
    webui.setProgress(byId('classifiers-send-bar'), sentPos < total ? fraction : null);
    // A Stop during the finish could not take back a dataset the server has made ready.
    webui.setDisabledReason(byId('classifiers-stop'), 'finishing', sentPos < total ? null
      : 'Every picture has arrived; the program is putting the dataset in order.');
  }

  // Sends the queue from pos; the browser reads the next picture while this one is on its way.
  function sendFrom(current, pos, prepared) {
    if (current.isStopped) {
      return Promise.reject(stoppedError());
    }
    if (pos >= current.queue.length) {
      return Promise.resolve();
    }
    renderSendProgress(current, pos);
    var item = current.queue[pos];
    var nextPrepared = null;
    return prepared.then(function (result) {
      if (current.isStopped) {
        throw stoppedError();
      }
      nextPrepared = pos + 1 < current.queue.length ? preparePicture(current.queue[pos + 1].record) : null;
      if (result.problem) {
        current.refused.push(item.label + ': ' + result.problem);
        return 'refused';
      }
      return postPicture(current, pos, result.blob);
    }).then(function (outcome) {
      if (outcome === 'full') {
        current.unsentCount = current.queue.length - pos;
        return null;
      }
      return sendFrom(current, pos + 1, nextPrepared);
    });
  }

  function unknownOutcomeError(message) {
    var error = new Error(message);
    error.isOutcomeUnknown = true;
    return error;
  }

  // Resolves the finished dataset. After a lost reply the dataset's state decides whether to ask again;
  // without an answer it rejects with isOutcomeUnknown, and the dataset must not be deleted.
  async function finishDataset(current) {
    var path = datasetPath(current.datasetId);
    var contactRetryCount = 0;
    var followEndMs = 0;
    for (;;) {
      try {
        if (followEndMs) {
          var dataset = (await webui.api.get(path)).dataset;
          contactRetryCount = 0;
          renderSendProgress(current, current.queue.length);
          if (dataset.state === 'ready') {
            return dataset;
          }
        }
        // A broken dataset is refused here with the server's reason.
        return (await webui.api.post(path + '/finish', {}, { timeoutMs: 0 })).dataset;
      } catch (error) {
        // After a lost reply these say that the first finish, or a picture, is still being worked on.
        var isStillWorking = followEndMs > 0 &&
          (error.code === 'dataset_not_receiving' || error.code === 'dataset_busy');
        if (!webui.isUploadRetryable(error) && !isStillWorking) {
          throw error;
        }
        followEndMs = followEndMs || Date.now() + FINISH_FOLLOW_MAX_MS;
        if (contactRetryCount >= CONTACT_WAITS_MS.length || Date.now() >= followEndMs) {
          throw unknownOutcomeError((isStillWorking ? 'The program has not finished it yet.'
            : 'The program could not be reached.') +
            ' Look for it on the Datasets screen later, before you save these pictures again.');
        }
        if (isStillWorking) {
          await wait(CONTACT_WAITS_MS[0]);
        } else {
          await waitForContact(contactRetryCount);
          contactRetryCount += 1;
        }
      }
    }
  }

  // The server leaves out a class whose pictures were refused below 2; its reason in words.
  function serverLeftOutText(leftOut) {
    var start = 'The class ' + quoted(leftOut.name) + ' is left out: ';
    if (leftOut.reason === 'no_training_pictures') {
      return start + 'it has no picture for training.';
    }
    return start + 'the program took ' + count(leftOut.pictures, 'picture') + ' of it, and a class needs at least ' +
      MIN_CLASS_PICTURES + '.';
  }

  // Show the class counts before returning to the saved row on Datasets.
  function showSaved(dataset, leftOut, refused) {
    webui.setTextIfChanged(byId('classifiers-saved-heading'), 'The dataset ' + quoted(dataset.name) + ' is saved.');
    dialog.saved(dataset.id);
    byId('classifiers-again').hidden = source() !== 'folder';
    fillRows('classifiers-result-list', (dataset.categories || []).map(function (category) {
      return [category.name, category.training.toLocaleString('en-US'), category.held_out.toLocaleString('en-US')];
    }));
    fillList('classifiers-result-left-out', leftOut.concat((dataset.left_out || []).map(serverLeftOutText)));
    var refusedTitle = byId('classifiers-refused-title');
    var refusedList = byId('classifiers-refused-list');
    refusedTitle.hidden = !refused.length;
    refusedList.hidden = !refused.length;
    refusedTitle.textContent = refused.length ? count(refused.length, 'picture') + (refused.length === 1
      ? ' was' : ' were') + ' not taken:' : '';
    fillList('classifiers-refused-list', refused.slice(0, LISTED_REFUSALS_MAX).concat(refused.length >
      LISTED_REFUSALS_MAX ? ['and ' + (refused.length - LISTED_REFUSALS_MAX).toLocaleString('en-US') + ' more.'] : []));
    setStep('saved');
    var pictureCount = (dataset.categories || []).reduce(function (sum, category) {
      return sum + category.training + category.held_out;
    }, 0);
    webui.announce('The dataset ' + quoted(dataset.name) + ' is saved: ' + count((dataset.categories || []).length,
      'class', 'classes') + ', ' + count(pictureCount, 'picture') + '.');
    byId('classifiers-saved-heading').focus();
  }

  // Deletes an unfinished dataset ('' = none was made); resolves true when the server has no such
  // dataset any more. Asked again without contact, or while a picture being written answers dataset_busy.
  function deleteUnfinished(datasetId, retryCount) {
    if (!datasetId) {
      return Promise.resolve(true);
    }
    return webui.api.del(datasetPath(datasetId)).then(function () {
      return true;
    }, function (error) {
      if ((error.code === 'dataset_busy' || webui.isUploadRetryable(error)) && (retryCount || 0) < DELETE_RETRIES_MAX) {
        return wait(DELETE_RETRY_MS).then(function () {
          return deleteUnfinished(datasetId, (retryCount || 0) + 1);
        });
      }
      window.console.error('Classifiers: the unfinished dataset was not deleted', error);
      return false;
    });
  }

  var IDLE_DELETE_TEXT = 'The server could not delete it now. It removes unfinished datasets after an hour of inactivity.';

  function endSend() {
    send = null;
    webui.setDisabledReason(byId('classifiers-stop'), 'finishing', null);
    byId('classifiers-name').readOnly = false;
    refreshList();
  }

  // Ends a send that has not reached its finish: stops the pictures and deletes the dataset,
  // also one whose create answer comes only now. Resolves the delete's outcome.
  function cutSend(current) {
    if (!current.isFinishing) {   // after the finish began, the dialog may be sending something else
      dialog.guard.setSending(false);
    }
    current.isStopped = true;
    current.controller.abort();
    return current.created.then(function (datasetId) {
      return deleteUnfinished(datasetId).then(function (isDeleted) {
        return { isMade: Boolean(datasetId), isDeleted: isDeleted };
      });
    });
  }

  // A failure or a Stop on image import: the choice stays for another try.
  function abandonSend(title, text) {
    var abandoned = send;
    return cutSend(abandoned).then(function (outcome) {
      if (send !== abandoned) {
        return;
      }
      endSend();
      setStep('chosen');
      renderPlan();
      var deletedText = !outcome.isMade ? '' : outcome.isDeleted ? 'The pictures sent so far were deleted.'
        : 'The pictures sent so far were not deleted. ' + IDLE_DELETE_TEXT;
      if (title) {
        showSendError(title, deletedText ? text + ' ' + deletedText : text);
        webui.announce(title + ' ' + text);
      } else {
        showSendNote(deletedText ? 'Sending stopped. ' + deletedText : 'Sending stopped.');
        webui.announce('Sending stopped.');
      }
      byId('classifiers-save').focus();
    });
  }

  function failureText(error) {
    return error && error.message ? error.message : webui.api.INTERNAL_ERROR_TEXT;
  }

  // The end of a send the user left during its finish: told on the lists, not on the step.
  function settleLeftSend(current, dataset, error) {
    endSend();
    clearFolder();
    var text = dataset ? 'The dataset ' + quoted(current.name) + ' was saved in Datasets after you closed the dialog.' : 'The pictures of ' + quoted(current.name) + ' were not saved. ' + failureText(error);
    dialog.refresh(dataset && dataset.id);
    webui.announce(text);
  }

  // The server may have finished the dataset, so nothing is deleted; the choice stays.
  function endUnknownSend(current, text) {
    var title = 'It is not known whether the dataset ' + quoted(current.name) + ' was saved.';
    endSend();
    setStep('chosen');
    renderPlan();
    showSendError(title, text);
    webui.announce(title + ' ' + text);
    if (current.isLeft) {
      dialog.refresh();
    } else {
      byId('classifiers-save').focus();
    }
  }

  function startSend() {
    if (send || !plan || saveReason()) {
      return;
    }
    var name = byId('classifiers-name').value.trim();
    var queue = [];
    plan.classes.forEach(function (folderClass, classPos) {
      folderClass.records.forEach(function (record) {
        queue.push({ classPos: classPos, record: record, label: folderClass.name + '/' + record.parts[1] });
      });
    });
    var current = {
      name: name, datasetId: '', queue: queue, refused: [], fullText: '', unsentCount: 0,
      storedCounts: plan.classes.map(function () { return 0; }),   // the server's picture count, by class position
      controller: new window.AbortController(), isStopped: false, isFinishing: false, isLeft: false,
      startedMs: Date.now(), created: null
    };
    send = current;
    dialog.guard.setSending(true);
    showSendError('');
    showSendNote('');
    setStep('sending');
    byId('classifiers-name').readOnly = true;
    webui.setTextIfChanged(byId('classifiers-send-text'), 'Making the dataset');
    webui.setTextIfChanged(byId('classifiers-send-eta'), '');
    webui.setProgress(byId('classifiers-send-bar'), 0);
    webui.announce('Sending ' + count(queue.length, 'picture') + '.');
    byId('classifiers-stop').focus();
    // The create is never aborted: a Stop meanwhile deletes the dataset once its id is known.
    var createRequest = webui.api.post('/api/datasets', {
      name: name,
      categories: plan.classes.map(function (folderClass) {
        return folderClass.name;
      })
    });
    current.created = createRequest.then(function (reply) {
      current.datasetId = reply.dataset.id;
      return current.datasetId;
    }, function () {
      return '';
    });
    createRequest.then(function () {
      return sendFrom(current, 0, preparePicture(queue[0].record));
    }).then(function () {
      renderSendProgress(current, queue.length);
      current.isFinishing = true;
      dialog.guard.setSending(false);
      return finishDataset(current);
    }).then(function (dataset) {
      if (current.isLeft) {
        settleLeftSend(current, dataset, null);
      } else if (send === current) {
        endSend();
        showSaved(dataset, plan.leftOut.concat(current.fullText ? [count(current.unsentCount, 'picture') +
          ' could not be sent: ' + current.fullText] : []), current.refused);
      }
    }).catch(function (error) {
      if (error.isOutcomeUnknown) {
        endUnknownSend(current, error.message);
        return;
      }
      if (current.isLeft && current.isFinishing) {
        cutSend(current).then(function () {
          settleLeftSend(current, null, error);
        });
        return;
      }
      if (send !== current || current.isStopped) {
        return;
      }
      if (error.code === 'too_few_categories') {
        var reason = current.fullText || current.refused[0] || 'Choose a folder with more pictures.';
        abandonSend('The pictures were not saved.', 'Fewer than ' + (limits() ? limits().categories_min : MIN_CLASSES) +
          ' classes kept ' + MIN_CLASS_PICTURES + ' or more pictures that the program could take. ' + reason);
      } else {
        abandonSend('The pictures were not saved.', failureText(error));
      }
    });
  }

  // ---------------------------------------------------------------- Datasets list

  function datasetStateText(dataset) {
    if (dataset.state === 'receiving') {
      return 'Receiving pictures';
    }
    if (dataset.state === 'broken') {
      return 'Incomplete. Delete this dataset and add it again.';
    }
    return dataset.in_use ? 'In use' : 'Ready';
  }

  function hasUniformResolution(dataset) {
    var size = dataset.resolution;
    return Boolean(size && size.kind === 'uniform' && size.width && size.height);
  }

  function datasetResolutionText(dataset) {
    var size = dataset.resolution || {};
    if (hasUniformResolution(dataset)) {
      return imageChoice.sizeText(size.width, size.height);
    }
    return size.kind === 'mixed' ? 'Mixed' : 'Unknown';
  }

  function datasetResolutionDetails(dataset) {
    var size = dataset.resolution || {};
    var details = [];
    function range(min, max) {
      return (min === max ? min : min + '–' + max) + ' px';
    }
    if (size.kind === 'mixed') {
      details.push('Width ' + range(size.min_width, size.max_width), 'height ' + range(size.min_height, size.max_height));
    }
    ['landscape', 'portrait', 'square'].forEach(function (orientation) {
      if (size[orientation]) {
        details.push(size[orientation].toLocaleString('en-US') + ' ' + orientation);
      }
    });
    return details.join(' · ');
  }

  function datasetTransformText(dataset) {
    var source = dataset.source;
    if (!source || source.kind !== 'transform') {
      return '';
    }
    var settings = source.settings || {};
    var parts = ['From ' + quoted(source.source_name || source.address)];
    if (settings.aspect === 'center_crop') {
      parts.push('center crop');
    } else if (settings.aspect === 'make_square') {
      parts.push(settings.padding + ' padding');
    }
    if (settings.size === 'resize') {
      parts.push(settings.filter + ' resize');
    } else if (settings.size === 'model_2x') {
      parts.push('2× with ' + settings.model);
    }
    return parts.concat(source.backend).filter(Boolean).join(' · ');
  }

  function datasetTrainingReason(dataset) {
    if (dataset.state !== 'ready') {
      return 'Choose a finished image dataset.';
    }
    if (dataset.resolution && dataset.resolution.kind === 'mixed') {
      return 'Training needs one resolution. Choose Transform and resize all pictures to the same width and height.';
    }
    return hasUniformResolution(dataset) ? '' :
      'WebUI could not check the picture sizes. Check the files and restart the server to scan them again.';
  }

  function canTrainDataset(dataset) {
    return !datasetTrainingReason(dataset);
  }

  function setDatasetActions(row, dataset, prefix) {
    var train = webui.field(row, 'classifier');
    var transform = webui.field(row, 'transform');
    var view = webui.field(row, 'view');
    var reason = webui.field(row, 'train-reason');
    var ready = dataset.state === 'ready';
    reason.id = prefix + dataset.id + '-train-reason';
    reason.textContent = ready ? datasetTrainingReason(dataset) : '';
    train.hidden = transform.hidden = view.hidden = !ready;
    train.setAttribute('aria-label', 'Train with ' + dataset.name);
    train.classList.toggle('disabled', Boolean(reason.textContent));
    if (reason.textContent) {
      train.removeAttribute('href');
      train.setAttribute('aria-disabled', 'true');
      train.setAttribute('aria-describedby', reason.id);
    } else {
      train.href = startHash(dataset.id);
      train.removeAttribute('aria-disabled');
      train.removeAttribute('aria-describedby');
    }
    transform.setAttribute('aria-label', 'Transform ' + dataset.name);
    transform.href = webui.datasetTransformHash(dataset.id);
    view.textContent = dataset.external ? 'View classes' : 'View pictures';
    view.setAttribute('aria-label', view.textContent + ' of ' + dataset.name);
    view.onclick = function () {
      webui.openDatasetPictures(dataset, view);
    };
  }

  function setDatasetDeleteReason(row, button, dataset, prefix) {
    var reason = webui.field(row, 'delete-reason');
    reason.id = prefix + dataset.id + '-delete-reason';
    reason.textContent = dataset.in_use ? 'A training run, transform or check uses this dataset.'
      : dataset.state === 'receiving' ? 'The server removes unfinished datasets after an hour of inactivity.' : '';
    button.setAttribute('aria-describedby', reason.id);
    button.title = reason.textContent;
    webui.setDisabledReason(button, 'busy', reason.textContent);
  }

  function confirmDeleteDataset(dataset) {
    return webui.confirm({
      title: dataset.external ? 'Remove from library?' : 'Delete this dataset?',
      text: dataset.external ? 'Remove ' + quoted(dataset.name) + '? The original files will stay in their folder.'
        : 'Delete ' + quoted(dataset.name) + ' and its files from the server? This cannot be undone.',
      acceptLabel: dataset.external ? 'Remove' : 'Delete'
    });
  }

  function deleteDataset(dataset, button) {
    var row = button.closest('li');
    row.setAttribute('data-deleting', '');
    confirmDeleteDataset(dataset).then(function (isAccepted) {
      if (!isAccepted || !button.isConnected || button.disabled || screen.hidden || byId('classifiers-lists').hidden) {
        return null;
      }
      var focusNext = focusAfterRowDelete(row, 'data-dataset-id', byId('classifiers-datasets-heading'));
      webui.setDisabledReason(button, 'deleting', 'Removing this dataset…');
      return webui.api.del(datasetPath(dataset.id)).then(function () {
        webui.announce('Dataset ' + quoted(dataset.name) + (dataset.external ? ' removed.' : ' deleted.'));
        return refreshList().then(focusNext);
      }, function (error) {
        webui.setDisabledReason(button, 'deleting', null);
        showListError(failureText(error));
      });
    }).finally(function () {
      row.removeAttribute('data-deleting');
    });
  }

  // Called before a row's delete: gives the function that, once the list is drawn again, focuses the
  // Delete of the row below (else above) by its attribute, else the list's heading.
  function focusAfterRowDelete(row, attribute, heading) {
    var nextRow = row.nextElementSibling || row.previousElementSibling;
    var nextId = nextRow ? nextRow.getAttribute(attribute) : '';
    var list = row.parentNode;
    return function () {
      var nextButton = nextId ? list.querySelector('[' + attribute + '="' + nextId + '"] [data-action="delete"]') : null;
      (nextButton && !nextButton.disabled ? nextButton : heading).focus();
    };
  }

  // A list's role="alert" box: every sentence is spoken again, also the same failure twice; '' hides it.
  function showListAlert(alert, text) {
    alert.hidden = !text;
    webui.setAlertText(alert, text);
  }

  function showListError(text) {
    if (!dialog) {
      showListAlert(byId('classifiers-datasets-error'), text);
    }
  }

  // Keep the queue and recent entries, plus any row the user is still working with.
  function placeDashboardRows(buttonId, items, noun, render, rowForItem, activeCount) {
    var button = byId(buttonId);
    var list = byId(button.getAttribute('aria-controls'));
    var focused = document.activeElement;
    var focusedRow = list.contains(focused) && focused.closest('tr, li');
    var limit = (activeCount || 0) + RECENT_ITEMS;
    var expanded = button.getAttribute('aria-expanded') === 'true';
    var shown = items;
    if (!expanded && items.length > limit) {
      var keptIds = new Set();
      Array.from(list.children).forEach(function (row) {
        if (row === focusedRow || row.dataset.state === 'renaming' || row.hasAttribute('data-deleting')) {
          keptIds.add(row.dataset.datasetId || row.dataset.checkpointId || row.dataset.jobId);
        }
      });
      shown = keptIds.size ? items.filter(function (item, position) {
        return position < limit || keptIds.has(String(item.id));
      }) : items.slice(0, limit);
    }
    button.hidden = expanded ? items.length <= limit : shown.length === items.length;
    webui.setTextIfChanged(button, expanded ? 'Show recent ' + noun : 'Show all ' + items.length + ' ' + noun);
    button.onclick = function () {
      button.setAttribute('aria-expanded', String(!expanded));
      render();
    };
    webui.placeRows(list, shown.map(rowForItem));
    // WebKit can lose focus when a queued run moves to the front.
    if (focusedRow && focusedRow.isConnected) {
      if (focused.dataset.action === 'cancel' && !focused.getClientRects().length) {
        focusedRow.querySelector('[data-action="open"]').focus({ preventScroll: true });
      } else if (document.activeElement === document.body) {
        focused.focus({ preventScroll: true });
      }
    }
  }

  // Keep the same controls when jobs change during a confirmation or a request.
  function datasetRows(list) {
    return new Map(Array.from(list.children, function (row) {
      return [row.dataset.datasetId, row];
    }));
  }

  function renderDatasetRow(dataset, previous) {
    var row = previous || webui.cloneTemplate('tpl-dataset-row');
    row.setAttribute('data-dataset-id', dataset.id);
    row.setAttribute('data-dataset-state', dataset.state);
    webui.fillFields(row, {
      name: dataset.name,
      state: dataset.state === 'ready' && !dataset.in_use ? '' : datasetStateText(dataset),
      summary: [count(dataset.category_count, 'class', 'classes'), count(dataset.picture_count, 'picture'),
        datasetResolutionText(dataset), datasetResolutionDetails(dataset),
        datasetTransformText(dataset) || SOURCE_WORDS[dataset.source && dataset.source.kind]].filter(Boolean).join(' · '),
      added: 'Added ' + addedText(dataset.added_ms, listReply.now_ms),
      'delete-label': dataset.external ? 'Remove from library' : 'Delete',
      'delete-name': ' ' + dataset.name
    });
    webui.field(row, 'name').href = webui.datasetHash('image', dataset.id);
    setDatasetActions(row, dataset, 'classifiers-dataset-');
    var button = row.querySelector('[data-action="delete"]');
    setDatasetDeleteReason(row, button, dataset, 'classifiers-dataset-');
    button.onclick = function () {
      deleteDataset(dataset, button);
    };
    return row;
  }

  function renderDatasetChoices(datasets, loading) {
    var choices = byId('classifiers-ready-datasets');
    var links = datasetRows(choices);
    webui.placeRows(choices, datasets.map(function (dataset) {
      var link = links.get(dataset.id) || document.createElement('a');
      link.dataset.datasetId = dataset.id;
      link.className = 'list-group-item list-group-item-action text-break';
      link.href = startHash(dataset.id);
      webui.setTextIfChanged(link, dataset.name + ' · ' + count(dataset.category_count, 'class', 'classes') +
        ' · ' + count(dataset.picture_count, 'picture') + ' · ' + datasetResolutionText(dataset));
      return link;
    }));
    var status = byId('classifiers-choice-status');
    status.textContent = loading ? 'Reading image datasets…' :
      listError || (choices.childElementCount ? '' : 'Training needs a dataset with one known resolution. ' +
        'Use Transform in Datasets to resize pictures of different sizes.');
    status.hidden = !status.textContent;
  }

  function renderList(loading) {
    var datasets = !loading && !listError && listReply ? listReply.datasets : [];
    var trainable = datasets.filter(canTrainDataset);
    renderDatasetChoices(trainable, loading);
    var body = byId('classifiers-dataset-list');
    var previous = datasetRows(body);
    placeDashboardRows('classifiers-all-datasets', datasets, 'datasets', renderList, function (dataset) {
      return renderDatasetRow(dataset, previous.get(dataset.id));
    });
    body.hidden = !datasets.length;
    var stateCounts = { ready: 0, receiving: 0, broken: 0 };
    datasets.forEach(function (dataset) {
      stateCounts[dataset.state] = (stateCounts[dataset.state] || 0) + 1;
    });
    var needsDataset = !loading && !listError && !trainable.length;
    var empty = byId('classifiers-datasets-empty');
    empty.hidden = !loading && !needsDataset;
    webui.setTextIfChanged(empty, loading ? 'Reading image datasets…' : stateCounts.ready ?
      'Training needs a dataset with one known resolution.' :
      'To start training, add a folder of pictures or download an image dataset in Datasets.');
    byId('classifiers-new-link').href = needsDataset ? webui.datasetHash('image') : '#classifiers/new';
    webui.setTextIfChanged(byId('classifiers-new-label'), needsDataset ?
      (stateCounts.ready ? 'Open Datasets' : 'Add an image dataset') : 'Train a new classifier');
    var countParts = [];
    if (stateCounts.ready) {
      countParts.push(trainable.length + ' ready for training');
    }
    if (stateCounts.receiving) {
      countParts.push(stateCounts.receiving + ' receiving pictures');
    }
    if (stateCounts.broken) {
      countParts.push(stateCounts.broken + ' broken');
    }
    webui.setTextIfChanged(byId('classifiers-datasets-count'), countParts.join(' · '));
  }

  function fetchList() {
    return webui.api.get('/api/datasets').then(function (reply) {
      listReply = reply;
      listError = '';
      showListError('');
    }, function (error) {
      listError = 'WebUI could not read the image datasets. ' + failureText(error);
      showListError(listError);
      // Step 1 waits for the limits: asked again while the screen shows.
      if (!listRetryTimer && (!dialog || !listReply)) {
        listRetryTimer = window.setTimeout(function () {
          listRetryTimer = 0;
          if (listError && (dialog ? dialog.isOpen() : !screen.hidden)) {
            refreshList();
          }
        }, LIST_RETRY_MS);
      }
    }).then(function () {
      if (!dialog) {
        renderList();
      } else {
        renderPlan();
      }
      listListeners.forEach(function (listener) {
        webui.callListener('datasets', listener, []);
      });
    });
  }

  // GET /api/datasets after the request on its way, so a change made before this call is in the answer.
  function refreshList() {
    listQueue = listQueue.then(fetchList);
    return listQueue;
  }

  // ---------------------------------------------------------------- route and wiring

  // Closing the dialog during a send ends it and deletes the unfinished dataset; a finish under way
  // cannot be taken back, so it ends by itself and its outcome is told on the lists.
  function leaveSend() {
    var current = send;
    if (!current || current.isLeft) {
      return;
    }
    if (current.isFinishing) {
      current.isLeft = true;
      return;
    }
    endSend();
    setStep('chosen');
    renderPlan();
    cutSend(current).then(function (outcome) {
      var text = 'Sending the pictures of ' + quoted(current.name) + ' stopped when you closed the dialog. ' +
        (!outcome.isMade || outcome.isDeleted ? 'Nothing of it was kept.' : IDLE_DELETE_TEXT);
      dialog.refresh();
      webui.announce(text);
      refreshList();
    });
  }

  // An absent id or a malformed escape does not identify a dataset or model.
  function routeId(subPath, routeName, position) {
    var id = subPath[position || 1];
    try {
      return subPath[0] === routeName && id ? decodeURIComponent(id) : '';
    } catch (malformedError) {
      return '';
    }
  }

  function trainingRoute(subPath) {
    var datasetId = routeId(subPath, START_ROUTE);
    var modelId = routeId(subPath, 'continue');
    if (modelId && subPath.length === 2) {
      return { mode: 'continue', modelId: modelId };
    }
    if (datasetId) {
      modelId = routeId(subPath, START_ROUTE, 3);
      if (subPath.length === 4 && subPath[2] === 'reuse' && modelId) {
        return { mode: 'start', datasetId: datasetId, modelId: modelId, isReuse: true };
      }
      modelId = routeId(subPath, START_ROUTE, 2);
      return subPath.length === 2 || (subPath.length === 3 && modelId)
        ? { mode: 'start', datasetId: datasetId, modelId: modelId } : null;
    }
    datasetId = routeId(subPath, TRAIN_ROUTE);
    if (!datasetId) {
      return null;
    }
    // Older links to the form have only a dataset. Never infer a model from browser storage.
    if (subPath.length === 2 || (subPath.length === 3 && subPath[2] === 'fresh')) {
      return { mode: 'fresh', datasetId: datasetId };
    }
    if (subPath.length === 3 && /^\d+$/.test(subPath[2])) {
      return { mode: 'job', datasetId: datasetId, jobId: subPath[2] };
    }
    modelId = routeId(subPath, TRAIN_ROUTE, 3);
    return subPath.length === 4 && (subPath[2] === 'continue' || subPath[2] === 'reuse') && modelId
      ? { mode: subPath[2], datasetId: datasetId, modelId: modelId } : null;
  }

  function routeView(subPath, training) {
    if (subPath[0] === NEW_ROUTE && subPath.length === 1) {
      return 'new';
    }
    if (routeId(subPath, NETWORK_ROUTE)) {
      return 'network';
    }
    if (subPath[0] === CLASSIFY_ROUTE && (!subPath[1] || routeId(subPath, CLASSIFY_ROUTE))) {
      return 'classify';
    }
    if (routeId(subPath, DETAILS_ROUTE) && subPath.length === 2) {
      return 'details';
    }
    return training ? (training.mode === 'start' ? 'start' : 'train') : 'lists';
  }

  function shownView() {
    if (!byId('classifiers-new').hidden) {
      return 'new';
    }
    if (!byId('screen-classify').hidden) {
      return 'classify';
    }
    if (!byId('classifiers-network').hidden) {
      return 'network';
    }
    if (!byId('classifiers-details').hidden) {
      return 'details';
    }
    if (byId('classifiers-train').hidden) {
      return 'lists';
    }
    return byId('classifiers-step-pictures').hasAttribute('aria-current') ? 'start' : 'train';
  }

  var VIEW_HEADINGS = { lists: 'Train Image Classifiers', new: 'Train a new classifier',
    start: 'Choose a starting point', network: 'Train a new classifier', train: 'Train a classifier',
    classify: 'Classify pictures', details: 'Training details' };

  function applyRoute(subPath, isScreenChange) {
    if (subPath[0] === NEW_ROUTE && subPath[1]) {
      window.location.replace('#datasets');
      return;
    }
    var training = trainingRoute(subPath);
    var view = routeView(subPath, training);
    var isNew = view === 'new';
    var isStep = isNew || view === 'network' || Boolean(training);
    var wasView = shownView();
    byId('classifiers-lists').hidden = view !== 'lists';
    byId('classifiers-steps').hidden = !isStep;
    byId('classifiers-new').hidden = !isNew;
    byId('classifiers-network').hidden = view !== 'network';
    byId('classifiers-train').hidden = !training;
    byId('classifiers-new-link').hidden = view !== 'lists';
    byId('classifiers-back-link').hidden = view === 'lists';
    markStep(byId('classifiers-step-pictures'), isNew || view === 'start');
    markStep(byId('classifiers-step-network'), view === 'network');
    markStep(byId('classifiers-step-train'), view === 'train');
    webui.setTextIfChanged(byId('classifiers-heading'), VIEW_HEADINGS[view]);
    if (view === 'network') {
      webui.classifierNetwork.open(routeId(subPath, NETWORK_ROUTE));
    } else {
      webui.classifierNetwork.close();
    }
    if (training) {
      webui.classifierTraining.open(training);
    } else {
      webui.classifierTraining.close();
    }
    if (view === 'classify') {
      webui.classifyView.open(routeId(subPath, CLASSIFY_ROUTE));
    } else {
      webui.classifyView.close(view === 'lists');
    }
    byId('classifiers-details').hidden = view !== 'details';
    if (view === 'details') {
      webui.classifierDetails.open(routeId(subPath, DETAILS_ROUTE));
    } else {
      webui.classifierDetails.close();
    }
    if (view !== wasView && !isScreenChange) {
      byId('app-main').scrollTop = 0;
      byId('classifiers-heading').focus({ preventScroll: true });
    }
    if (!training && view !== 'network') {
      showListError('');
      renderList(true);
      refreshList();
    }
  }

  function markStep(item, isCurrent) {
    if (isCurrent) {
      item.setAttribute('aria-current', 'step');
    } else {
      item.removeAttribute('aria-current');
    }
  }

  // isReuse: the model gives its layers; otherwise its training continues.
  function startHash(datasetId, modelId, isReuse) {
    return '#classifiers/' + START_ROUTE + '/' + encodeURIComponent(datasetId) +
      (modelId ? (isReuse ? '/reuse/' : '/') + encodeURIComponent(modelId) : '');
  }

  function trainHash(datasetId, modelId, isReuse) {
    return '#classifiers/' + TRAIN_ROUTE + '/' + encodeURIComponent(datasetId) +
      (modelId ? (isReuse ? '/reuse/' : '/continue/') + encodeURIComponent(modelId) : '/fresh');
  }

  function networkHash(datasetId) {
    return '#classifiers/' + NETWORK_ROUTE + '/' + encodeURIComponent(datasetId);
  }

  function isTakingDrops() {
    return !byId('classifiers-image-import').hidden && !send && (step() === 'empty' || step() === 'chosen' || step() === 'hub');
  }

  // Why a folder dropped now is not taken.
  function refusedDropText() {
    if (byId('classifiers-image-import').hidden) {
      return 'Choose a folder on this computer and Image classification first.';
    }
    if (send) {
      return 'Wait until the pictures have been sent.';
    }
    if (step() === 'reading') {
      return 'Wait until the folder has been read.';
    }
    if (step() === 'downloading') {
      return 'Wait until the download from Hugging Face has ended.';
    }
    return 'Press "' + byId('classifiers-again').textContent + '" first.';
  }

  function wireDrop() {
    webui.fileChoice.wireFileDrop(screen, byId('classifiers-drop'), function () {
      return !screen.hidden && isTakingDrops();
    }, function (event) {
      var dropped = droppedDirectory(event);
      if (dropped.problem) {
        // The drop error shows with the folder card.
        chooseSource('folder');
        if (step() === 'chosen') {
          clearFolder();
        }
        showDropError(dropped.problem);
        return;
      }
      var records = [];
      readFolder(walkDirectory(dropped.directory, [], records).then(function () {
        return sortFolder(dropped.directory.name, records);
      }));
    }, function () {
      // The Classify view's picture choice takes a drop while the view can classify; else it is refused here.
      if (dialog || byId('screen-classify').hidden) {
        webui.announce(refusedDropText());
      } else if (byId('classify-main').hidden) {
        webui.announce('No picture can be classified here. ' + (byId('classify-unavailable-text').textContent ||
          byId('classify-status').textContent));
      }
    });
  }

  function startImageImport() {
    screen = dialog.element;
    var folderInput = byId('classifiers-folder');
    var chooseButton = byId('classifiers-choose');
    if (!('webkitdirectory' in folderInput)) {
      webui.setDisabledReason(chooseButton, 'browser', NO_FOLDER_INPUT_TEXT);
    }
    chooseButton.addEventListener('click', function () {
      folderInput.click();
    });
    byId('classifiers-choose-other').addEventListener('click', function () {
      clearFolder();
      chooseButton.focus();
    });
    folderInput.addEventListener('change', function () {
      var files = folderInput.files;
      if (!files.length) {
        showDropError(NO_FILES_TEXT);
      } else {
        readFolder(Promise.resolve(folderFromInput(files)));
      }
      folderInput.value = '';
    });
    if (!dialog.catalogue) {
      wireDrop();
    }
    byId('classifiers-name').addEventListener('input', renderSaveReason);
    byId('classifiers-save').addEventListener('click', startSend);
    byId('classifiers-stop').addEventListener('click', function () {
      if (send && !send.isStopped && !send.isFinishing) {
        webui.setTextIfChanged(byId('classifiers-send-text'), 'Stopping…');
        abandonSend('', '');
      }
    });
    byId('classifiers-again').addEventListener('click', function () {
      clearFolder();
      chooseButton.focus();
    });
    ['classifiers-source-folder', 'classifiers-source-hub'].forEach(function (radioId) {
      byId(radioId).addEventListener('change', function () {
        chooseSource(byId(radioId).value);
      });
    });
    renderSaveReason();
    // Best effort: a reload or a closed tab deletes the unfinished dataset; a finish under way
    // ends by itself.
    window.addEventListener('pagehide', function () {
      if (send && send.datasetId && !send.isFinishing) {
        window.fetch(datasetPath(send.datasetId), {
          method: 'DELETE', keepalive: true, headers: { 'Content-Type': 'application/json' }
        }).catch(function () {});
      }
    });
  }

  function start() {
    screen = byId('screen-classifiers');
    document.addEventListener('webui:route', function (event) {
      var isHere = event.detail.screenName === 'classifiers';
      if (isHere) {
        applyRoute(event.detail.subPath, event.detail.isScreenChange);
      } else {
        webui.classifierTraining.close();
        webui.classifierNetwork.close();
        webui.classifyView.close(false);
        webui.classifierDetails.close();
      }
    });
    document.addEventListener('webui:server-restart', function () {
      if (!screen.hidden) {
        refreshList();
      }
    });
    if (!screen.hidden) {
      applyRoute(screen.dataset.route ? screen.dataset.route.split('/') : [], true);
    }
  }

  // The parts step 3 and the Trainings list (classifiers-train.js) share.
  var form = {
    count: count,
    quoted: quoted,
    percentText: percentText,
    namedList: namedList,
    addedText: addedText,
    appendTableRow: appendTableRow,
    focusAfterRowDelete: focusAfterRowDelete,
    showListAlert: showListAlert,
    placeDashboardRows: placeDashboardRows,
    hasDataset: function (id) {
      return listReply && listReply.datasets.some(function (dataset) { return dataset.id === id; });
    },
    listedDataset: function (id) {
      return listReply && listReply.datasets.find(function (dataset) { return dataset.id === id; });
    },
    preparePicture: preparePicture,
    isPictureRefusal: isPictureRefusal,
    hasUniformResolution: hasUniformResolution,
    failureText: failureText,
    datasetPath: datasetPath,
    datasetStateText: datasetStateText,
    datasetResolutionText: datasetResolutionText,
    datasetResolutionDetails: datasetResolutionDetails,
    datasetTransformText: datasetTransformText,
    datasetTrainingReason: datasetTrainingReason,
    canTrainDataset: canTrainDataset,
    setDatasetActions: setDatasetActions,
    setDatasetDeleteReason: setDatasetDeleteReason,
    confirmDeleteDataset: confirmDeleteDataset,
    startHash: startHash,
    trainHash: trainHash,
    networkHash: networkHash,
    refreshList: refreshList,
    fillRows: fillRows,
    fillList: fillList,
    setStep: setStep,
    step: step,
    limits: limits,
    newDatasetReason: newDatasetReason,
    showSaved: showSaved,
    chooseSource: chooseSource,
    // True while a folder is being read, is chosen or is being sent: a download does not take over the dialog then.
    isFolderBusy: function () {
      return Boolean(send) || step() === 'reading' || step() === 'chosen' || step() === 'sending';
    },
    // listener() after every read of GET /api/datasets (the limits and the count of datasets).
    onList: function (listener) {
      listListeners.push(listener);
    },
    // Refresh continuation choices if a dataset changes, including a rescan of picture sizes.
    readyDatasetsKey: function () {
      return (listReply ? listReply.datasets : []).filter(function (dataset) {
        return dataset.state === 'ready';
      }).map(function (dataset) {
        return [dataset.id, dataset.category_count, dataset.finished_ms, datasetResolutionText(dataset)].join(':');
      }).join(',');
    },
    isDatasetListShown: function () {
      return screen && !screen.hidden && (shownView() === 'lists' || shownView() === 'new');
    }
  };

  if (dialog) {
    dialogHub = webui.createClassifierHub(form, dialog);
    startImageImport();
    return {
      open: function (repo, config) {
        if (!send) {
          clearFolder();
          chooseSource(repo ? 'huggingface' : 'folder');
        }
        refreshList();
        dialogHub.open(repo, config);
      },
      close: function () {
        dialogHub.close();
        leaveSend();
        if (!send && (step() === 'reading' || step() === 'saved')) {
          clearFolder();
        }
      }
    };
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
  return form;
};

window.webui.classifiers = window.webui.createImageDatasetForm();
