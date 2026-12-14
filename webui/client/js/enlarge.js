/*
 * enlarge.js -- the Image Enlarge screen: one image chosen (button, drop or
 * paste), sent with POST /api/uploads, then POST /api/upscale; results from
 * GET /api/outputs/upscale with a before / after slider. The limits come from
 * "limits" of the upscale model in GET /api/checkpoints/<id>.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var PREVIEW_SIDE_MAX = 1024;
  // Bytes read from the start of a JPEG to find its Exif orientation.
  var EXIF_SEARCH_BYTES = 64 * 1024;
  var PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  var JPEG_SIGNATURE = [0xff, 0xd8, 0xff];
  // Control characters and text-direction marks the server refuses in a name (IsWebUIDisplayText).
  var BAD_NAME_CHARS = /[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/;

  var screen = byId('screen-enlarge');
  var drop = byId('enlarge-drop');
  var fileInput = byId('enlarge-file');
  var chooseButton = byId('enlarge-choose');
  var chooseOtherButton = byId('enlarge-choose-other');
  var submitButton = byId('enlarge-submit');
  var sendStatus = byId('enlarge-send-status');
  var compare = byId('enlarge-compare');
  var compareRange = byId('enlarge-compare-range');
  var resultImage = byId('enlarge-result-image');
  var inputImage = byId('enlarge-input-image');
  var againButton = byId('enlarge-again');
  var limits = null;           // "limits" of the upscale model
  // The chosen image: {file, name, width, height, bitmap (only while a PNG
  // conversion needs it), isSentAsIs, isReading, problem}.
  var chosen = null;
  var chooseSerial = 0;
  var isUploading = false;     // the chosen file is on its way; a new choice waits
  var taskScreen = null;

  // ------------------------------------------------------------ words

  function sizeText(width, height) {
    return width + ' × ' + height;
  }

  function scale() {
    return (limits && limits.scale) || 2;
  }

  // "640 × 480 → 1280 × 960".
  function enlargeText(width, height) {
    return sizeText(width, height) + ' → ' + sizeText(width * scale(), height * scale());
  }

  // The refusal for an image above the limits, in pixels; '' when it fits.
  function tooLargeText(width, height) {
    if (!limits) {
      return '';
    }
    if (Math.max(width, height) > limits.side_max) {
      return 'This image is ' + sizeText(width, height) + ' pixels; a side may be at most ' +
        limits.side_max.toLocaleString('en-US') + ' pixels. Choose a smaller image, or make this one smaller first.';
    }
    if (width * height > limits.pixels_max) {
      var side = Math.round(Math.sqrt(limits.pixels_max));
      return 'This image is ' + sizeText(width, height) + ' pixels, more than the ' +
        limits.pixels_max.toLocaleString('en-US') + ' pixels' + (side * side === limits.pixels_max
          ? ' (' + sizeText(side, side) + ')' : '') + ' Image Enlarge takes. Choose a smaller image, or make this one smaller first.';
    }
    return '';
  }

  function tooManyBytesText(bytes) {
    return limits && bytes > limits.upload_bytes_max ? 'This file is larger than ' +
      webui.formatBytes(limits.upload_bytes_max) + '; Image Enlarge takes files up to that size.' +
      ' Choose a smaller image, for example one saved as JPEG.' : '';
  }

  // The file name as the server takes it for display (1 to 255 characters), else ''.
  function displayName(fileName) {
    var name = Array.from((fileName || '').trim()).slice(0, 255).join('');
    return BAD_NAME_CHARS.test(name) ? '' : name;
  }

  // ------------------------------------------------------------ the chosen image

  function startsWith(bytes, signature) {
    return signature.every(function (value, bytePos) {
      return bytes[bytePos] === value;
    });
  }

  // The Exif orientation (tag 0x0112) of a JPEG's first bytes; 1 when absent or unreadable.
  function jpegOrientation(bytes) {
    var view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    var markerPos = 2;
    try {
      while (markerPos + 4 <= bytes.length && bytes[markerPos] === 0xff && bytes[markerPos + 1] !== 0xda) {
        var segmentLength = view.getUint16(markerPos + 2);
        if (bytes[markerPos + 1] === 0xe1 && view.getUint32(markerPos + 4) === 0x45786966) {
          var tiffPos = markerPos + 10;
          var isLittle = view.getUint16(tiffPos) === 0x4949;
          var ifdPos = tiffPos + view.getUint32(tiffPos + 4, isLittle);
          var entryCount = view.getUint16(ifdPos, isLittle);
          for (var entryPos = 0; entryPos < entryCount; entryPos += 1) {
            var tagPos = ifdPos + 2 + entryPos * 12;
            if (view.getUint16(tagPos, isLittle) === 0x0112) {
              return view.getUint16(tagPos + 8, isLittle);
            }
          }
          return 1;
        }
        markerPos += 2 + segmentLength;
      }
    } catch (rangeError) {
      // A cut or damaged Exif block reads as no orientation.
    }
    return 1;
  }

  // True when the file goes as it is: a PNG, or a JPEG the server shows upright.
  function isSentAsIs(file) {
    return file.slice(0, EXIF_SEARCH_BYTES).arrayBuffer().then(function (buffer) {
      var bytes = new Uint8Array(buffer);
      return startsWith(bytes, PNG_SIGNATURE) || (startsWith(bytes, JPEG_SIGNATURE) && jpegOrientation(bytes) === 1);
    });
  }

  // A small copy for the preview (img-src allows data: URLs, not blob: URLs).
  function previewUrl(bitmap) {
    var shrink = Math.min(1, PREVIEW_SIDE_MAX / Math.max(bitmap.width, bitmap.height));
    var canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(bitmap.width * shrink));
    canvas.height = Math.max(1, Math.round(bitmap.height * shrink));
    canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/png');
  }

  function forgetChosen() {
    if (chosen && chosen.bitmap) {
      chosen.bitmap.close();
    }
    chosen = null;
  }

  // While the chosen file is on its way, the choice stays: both Choose buttons wait.
  function setUploading(isOn) {
    isUploading = isOn;
    [chooseButton, chooseOtherButton].forEach(function (button) {
      webui.setDisabledReason(button, 'uploading', isOn ? 'Wait until the image has been sent.' : null);
    });
  }

  function chooseFile(file) {
    if (!file || isUploading) {
      return;
    }
    var serial = chooseSerial + 1;
    chooseSerial = serial;
    forgetChosen();
    chosen = { file: file, name: displayName(file.name), width: 0, height: 0, bitmap: null,
      isSentAsIs: false, isReading: true, problem: '' };
    var wasChooseFocused = document.activeElement === chooseButton || document.activeElement === chooseOtherButton;
    renderChoice();
    var image = chosen;
    Promise.all([
      isSentAsIs(file),
      window.createImageBitmap(file, { imageOrientation: 'from-image' })
    ]).then(function (results) {
      var bitmap = results[1];
      if (serial !== chooseSerial) {
        bitmap.close();
        return;
      }
      image.isSentAsIs = results[0];
      image.width = bitmap.width;
      image.height = bitmap.height;
      byId('enlarge-choice-image').src = previewUrl(bitmap);
      // The full-size bitmap is kept only for the PNG conversion of an image that fits.
      if (image.isSentAsIs || tooLargeText(bitmap.width, bitmap.height)) {
        bitmap.close();
      } else {
        image.bitmap = bitmap;
      }
    }, function () {
      image.problem = 'This browser cannot open ' + (image.name ? '"' + image.name + '"' : 'this file') +
        ' as an image. Choose a PNG or JPEG image.';
    }).then(function () {
      if (serial !== chooseSerial) {
        return;
      }
      image.isReading = false;
      renderChoice();
      taskScreen.validate();
      var reason = validate();
      webui.announce(reason || (image.name ? image.name + ': ' : '') + sizeText(image.width, image.height) +
        ' pixels, enlarged to ' + sizeText(image.width * scale(), image.height * scale()) + '.');
      // The Choose button went away with the choice: the focus goes on.
      if (wasChooseFocused || document.activeElement === document.body) {
        (submitButton.disabled ? chooseOtherButton : submitButton).focus();
      }
    });
  }

  function renderChoice() {
    var choiceImage = byId('enlarge-choice-image');
    drop.setAttribute('data-state', chosen ? 'chosen' : 'empty');
    if (!chosen) {
      choiceImage.removeAttribute('src');
      return;
    }
    if (chosen.isReading || chosen.problem) {
      choiceImage.removeAttribute('src');
    }
    choiceImage.alt = chosen.name ? 'Chosen image: ' + chosen.name : 'Chosen image';
    webui.setTextIfChanged(byId('enlarge-choice-name'), chosen.name);
    webui.setTextIfChanged(byId('enlarge-choice-size'), chosen.isReading ? 'Reading the image…'
      : chosen.problem ? '' : enlargeText(chosen.width, chosen.height));
  }

  // The bytes to send: the file as it is, or the upright image drawn into a PNG.
  function fileToSend(image) {
    if (image.isSentAsIs) {
      return Promise.resolve(image.file);
    }
    return new Promise(function (resolve, reject) {
      var canvas = document.createElement('canvas');
      canvas.width = image.width;
      canvas.height = image.height;
      canvas.getContext('2d').drawImage(image.bitmap, 0, 0);
      canvas.toBlob(function (blob) {
        if (blob) {
          resolve(blob);
        } else {
          reject(new Error('This browser could not convert the image to PNG. Save it as PNG or JPEG, then choose it again.'));
        }
      }, 'image/png');
    });
  }

  function showSendStatus(text) {
    webui.setTextIfChanged(sendStatus, text);
  }

  // Uploads the chosen image, then answers the body of POST /api/upscale.
  function requestBody() {
    var image = chosen;
    setUploading(true);
    showSendStatus(image.isSentAsIs ? 'Sending the image…' : 'Preparing the image…');
    return fileToSend(image).then(function (blob) {
      var problem = tooManyBytesText(blob.size);
      if (problem) {
        throw new Error(problem);
      }
      showSendStatus('Sending the image…');
      return webui.api.postFile('/api/uploads', blob, { timeoutMs: 0 });
    }).then(function (reply) {
      var body = { upload: reply.upload.id };
      if (image.name) {
        body.name = image.name;
      }
      return body;
    }).finally(function () {
      setUploading(false);
      showSendStatus('');
    });
  }

  function validate() {
    if (!chosen) {
      return 'Choose an image first.';
    }
    if (chosen.isReading) {
      return true;
    }
    return chosen.problem || tooManyBytesText(chosen.isSentAsIs ? chosen.file.size : 0) ||
      tooLargeText(chosen.width, chosen.height);
  }

  // ------------------------------------------------------------ results

  // settings.source of an output: {kind: 'upload', name} or {kind: 'image' | 'upscale', id}.
  function outputSource(output) {
    return (output.settings && output.settings.source) || {};
  }

  function sourceName(output) {
    var source = outputSource(output);
    if (source.kind === 'upload') {
      return source.name || 'Image';
    }
    return source.kind === 'image' ? 'From the Image screen' : 'Enlarged again';
  }

  // "photo.jpg" -> "photo-enlarged.png".
  function fileName(output) {
    var source = outputSource(output);
    var base = source.kind === 'upload' && source.name ? source.name.replace(/\.[^.]*$/, '') : '';
    return (base || 'enlarged-' + output.id) + (base ? '-enlarged' : '') + '.png';
  }

  // "640 × 480 → 1280 × 960 · took 2 s".
  function detailText(output) {
    var info = output.info || {};
    var parts = [];
    if (info.input_width && info.width) {
      parts.push(sizeText(info.input_width, info.input_height) + ' → ' + sizeText(info.width, info.height));
    }
    if (typeof info.elapsed_seconds === 'number') {
      parts.push(webui.taskScreen.tookText(info.elapsed_seconds));
    }
    return parts.join(' · ');
  }

  // The refusal when an output (of Image or of this screen) is above the input limits, else ''.
  function sourceTooLargeText(output) {
    var info = output.info || {};
    return info.width ? tooLargeText(info.width, info.height) : '';
  }

  function setWipe() {
    var value = Number(compareRange.value);
    compare.style.setProperty('--enlarge-wipe', value + '%');
    compareRange.setAttribute('aria-valuetext', value + '% original, ' + (100 - value) + '% enlarged');
  }

  function renderResult(output) {
    var info = output.info || {};
    var name = sourceName(output);
    if (resultImage.getAttribute('src') !== output.url) {
      resultImage.width = info.width || 0;
      resultImage.height = info.height || 0;
      resultImage.src = output.url;
      if (output.input_url) {
        inputImage.src = output.input_url;
      } else {
        inputImage.removeAttribute('src');
      }
    }
    compare.setAttribute('data-compare', output.input_url ? 'on' : 'off');
    byId('enlarge-compare-control').hidden = !output.input_url;
    resultImage.alt = 'Enlarged: ' + name;
    webui.setTextIfChanged(byId('enlarge-result-name'), name);
    webui.setTextIfChanged(byId('enlarge-result-detail'), detailText(output));
    webui.setDisabledReason(againButton, 'size', sourceTooLargeText(output) || null);
  }

  // The card shows the input (a quarter of the pixels); the large view shows the result.
  function renderItem(output) {
    var card = webui.cloneTemplate('tpl-enlarge-card');
    var info = output.info || {};
    var name = sourceName(output);
    card.setAttribute('data-image-id', output.id);
    webui.field(card, 'thumbnail').src = output.input_url || output.url;
    webui.fillFields(card, { name: name, size: info.width ? sizeText(info.width, info.height) : '' });
    card.querySelector('[data-action="open"]').setAttribute('aria-label',
      'Show this image large: ' + webui.taskScreen.excerpt(name, 60));
    var cardAgain = card.querySelector('[data-action="enlarge-again"]');
    cardAgain.hidden = sourceTooLargeText(output) !== '';
    cardAgain.addEventListener('click', function () {
      enlargeOutput('upscale', output);
    });
    return card;
  }

  // Sends an output of Image or of this screen to be enlarged; shows the job here.
  function enlargeOutput(kind, output) {
    if (window.location.hash !== '#enlarge') {
      window.location.hash = '#enlarge';
    }
    var problem = sourceTooLargeText(output);
    if (problem && taskScreen.isBusy()) {
      // The error area would hide the progress and Stop of the running job.
      webui.announce(problem);
    } else if (problem) {
      taskScreen.showError('The image was not enlarged.', problem);
    } else {
      taskScreen.sendBody({ output: { kind: kind, id: output.id } });
    }
  }

  // ------------------------------------------------------------ choosing

  chooseButton.addEventListener('click', function () {
    fileInput.click();
  });
  chooseOtherButton.addEventListener('click', function () {
    fileInput.click();
  });
  fileInput.addEventListener('change', function () {
    chooseFile(fileInput.files[0]);
    fileInput.value = '';
  });
  // A file dropped anywhere on the screen is chosen; the drop area lights up meanwhile.
  ['dragenter', 'dragover'].forEach(function (eventName) {
    screen.addEventListener(eventName, function (event) {
      event.preventDefault();
      drop.setAttribute('data-drop-over', 'true');
    });
  });
  screen.addEventListener('dragleave', function (event) {
    if (!event.relatedTarget || !screen.contains(event.relatedTarget)) {
      drop.removeAttribute('data-drop-over');
    }
  });
  screen.addEventListener('drop', function (event) {
    event.preventDefault();
    drop.removeAttribute('data-drop-over');
    chooseFile(event.dataTransfer && event.dataTransfer.files[0]);
  });
  // A pasted image while this screen shows.
  document.addEventListener('paste', function (event) {
    if (screen.hidden || !event.clipboardData) {
      return;
    }
    var file = Array.prototype.filter.call(event.clipboardData.files || [], function (item) {
      return /^image\//.test(item.type);
    })[0];
    if (file) {
      event.preventDefault();
      chooseFile(file);
    }
  });
  compareRange.addEventListener('input', setWipe);
  againButton.addEventListener('click', function () {
    var output = taskScreen.currentOutput();
    if (output) {
      enlargeOutput('upscale', output);
    }
  });

  taskScreen = webui.createTaskScreen({
    screen: 'enlarge',
    task: 'upscale',
    kind: 'upscale',
    endpoint: '/api/upscale',
    submitLabel: 'Enlarge',
    failureTitle: 'The image was not enlarged.',
    doneAnnouncement: 'The enlarged image is ready.',
    deleteTitle: 'Delete this enlarged image?',
    deleteText: function (output) {
      var source = outputSource(output);
      return (source.kind === 'upload' && source.name ? 'The enlarged image of "' +
        webui.taskScreen.excerpt(source.name) + '"' : 'The enlarged image') +
        ' and the copy of its original kept with it are deleted from this computer.';
    },
    deletedAnnouncement: 'Image deleted.',
    deleteFailureTitle: 'The image was not deleted.',
    keptText: function (maxKept) {
      return 'This computer keeps your newest ' + maxKept + ' enlarged images; older ones are deleted automatically.';
    },
    fileName: fileName,
    // "Reading the image", "Enlarging part 12 of 48", "Saving the image".
    progressText: function (job) {
      return job.state === 'running' ? job.detail || '' : '';
    },
    readForm: function () {
      return {};
    },
    writeForm: function () {},
    validate: validate,
    requestBody: requestBody,
    formFocus: function () {
      return chosen ? chooseOtherButton : chooseButton;
    },
    resultBodyId: 'enlarge-result-figure',
    recentListId: 'enlarge-gallery',
    resultActionIds: { remove: 'enlarge-delete' },
    focusAfterDoneId: 'enlarge-download',
    renderResult: renderResult,
    renderItem: renderItem
  });

  screen.addEventListener('webui:checkpoint', function (event) {
    var entry = event.detail.entry;
    if (entry && entry.limits) {
      limits = entry.limits;
      renderChoice();
      taskScreen.validate();
      var output = taskScreen.currentOutput();
      if (output) {
        webui.setDisabledReason(againButton, 'size', sourceTooLargeText(output) || null);
      }
    }
  });
  setWipe();

  webui.enlarge = { enlargeOutput: enlargeOutput };
})();
