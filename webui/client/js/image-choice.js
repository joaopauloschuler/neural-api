/*
 * image-choice.js -- the picture a task starts from, shared by Image Enlarge
 * and the Image screen's editing: one image chosen (button, drop or paste) or
 * an earlier result, read in the page, checked against the limits, converted
 * to PNG when needed and sent with POST /api/uploads; and the before / after
 * view of a result with its original. See docs/CLIENT.md "Picture choice".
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

  // ------------------------------------------------------------ words

  function sizeText(width, height) {
    return width + ' × ' + height;
  }

  // The refusal for an image above limits {side_max, pixels_max, taker}, in pixels; '' when it fits.
  function tooLargeText(width, height, limits) {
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
          ? ' (' + sizeText(side, side) + ')' : '') + ' ' + limits.taker +
        ' takes. Choose a smaller image, or make this one smaller first.';
    }
    return '';
  }

  function tooManyBytesText(bytes, limits) {
    return limits && bytes > limits.upload_bytes_max ? 'This file is larger than ' +
      webui.formatBytes(limits.upload_bytes_max) + '; ' + limits.taker + ' takes files up to that size.' +
      ' Choose a smaller image, for example one saved as JPEG.' : '';
  }

  // The file name as the server takes it for display (1 to 255 characters), else ''.
  function displayName(fileName) {
    var name = Array.from((fileName || '').trim()).slice(0, 255).join('');
    return BAD_NAME_CHARS.test(name) ? '' : name;
  }

  // ------------------------------------------------------------ reading a file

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

  // ------------------------------------------------------------ the choice

  // config: see docs/CLIENT.md "Picture choice"; ids are <prefix>-drop, -file, -choose,
  // -choose-other, -choose-reason, -choice-image, -choice-name, -choice-size, -send-status.
  function createImageChoice(config) {
    var prefix = config.prefix;
    var drop = byId(prefix + '-drop');
    var fileInput = byId(prefix + '-file');
    var chooseButton = byId(prefix + '-choose');
    var chooseOtherButton = byId(prefix + '-choose-other');
    var choiceImage = byId(prefix + '-choice-image');
    var sendStatus = byId(prefix + '-send-status');
    var waitingButtons = [chooseButton, chooseOtherButton].concat(config.waitingButtons || []);
    // {file, output ({kind, id} of an earlier result, no file), name, width, height,
    // bitmap (only while a PNG conversion needs it), isSentAsIs, isReading, problem}.
    var chosen = null;
    var chooseSerial = 0;
    var isUploading = false;

    function isAccepting() {
      return !config.screen.hidden && (!config.isAccepting || config.isAccepting());
    }

    // The refusal for the chosen picture; '' when it can go or none is chosen.
    function pictureReason() {
      if (!chosen) {
        return '';
      }
      if (chosen.isReading) {
        return 'Wait until the image has been read.';
      }
      var limits = config.limits();
      return chosen.problem || tooManyBytesText(chosen.file && chosen.isSentAsIs ? chosen.file.size : 0, limits) ||
        tooLargeText(chosen.width, chosen.height, limits) ||
        (config.shapeText ? config.shapeText(chosen.width, chosen.height) : '');
    }

    function resultSizeText(width, height) {
      var result = config.resultSize(width, height);
      if (!width || !height) {
        return '';
      }
      return result ? sizeText(width, height) + ' → ' + sizeText(result.width, result.height) : sizeText(width, height);
    }

    function render() {
      drop.setAttribute('data-state', chosen ? 'chosen' : 'empty');
      if (!chosen) {
        choiceImage.removeAttribute('src');
        return;
      }
      if (chosen.isReading || chosen.problem) {
        choiceImage.removeAttribute('src');
      }
      choiceImage.alt = chosen.name ? 'Chosen image: ' + chosen.name : 'Chosen image';
      webui.setTextIfChanged(byId(prefix + '-choice-name'), chosen.name);
      webui.setTextIfChanged(byId(prefix + '-choice-size'), chosen.isReading ? 'Reading the image…'
        : chosen.problem ? '' : resultSizeText(chosen.width, chosen.height));
    }

    function forgetChosen() {
      if (chosen && chosen.bitmap) {
        chosen.bitmap.close();
      }
      chosen = null;
    }

    // While the chosen file is on its way, the choice stays: the Choose buttons wait.
    function setUploading(isOn) {
      isUploading = isOn;
      waitingButtons.forEach(function (button) {
        webui.setDisabledReason(button, 'uploading', isOn ? 'Wait until the image has been sent.' : null);
      });
    }

    // The choice is made: the screen checks its form, the sentence is spoken, the focus goes on.
    function settle(image, wasChooseFocused) {
      render();
      config.onChange();
      if (!isAccepting()) {
        return;
      }
      var reason = pictureReason();
      var result = config.resultSize(image.width, image.height);
      webui.announce(reason || (image.name ? image.name + ': ' : '') + sizeText(image.width, image.height) +
        ' pixels' + (result ? ', ' + config.resultWords + ' ' + sizeText(result.width, result.height) : '') + '.');
      if (wasChooseFocused || document.activeElement === document.body) {
        config.focusAfterChoice().focus();
      }
    }

    // reservedSerial: from reserve(); the file is dropped when another choice came meanwhile.
    function choose(file, reservedSerial) {
      if (!file || isUploading || isStale(reservedSerial)) {
        return;
      }
      var serial = chooseSerial + 1;
      chooseSerial = serial;
      forgetChosen();
      chosen = { file: file, output: null, name: displayName(file.name), width: 0, height: 0, bitmap: null,
        isSentAsIs: false, isReading: true, problem: '' };
      var wasChooseFocused = document.activeElement === chooseButton || document.activeElement === chooseOtherButton;
      render();
      config.onChange();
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
        choiceImage.src = previewUrl(bitmap);
        // The full-size bitmap is kept only for the PNG conversion of an image that fits.
        if (image.isSentAsIs || tooLargeText(bitmap.width, bitmap.height, config.limits())) {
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
        settle(image, wasChooseFocused);
      });
    }

    function isStale(reservedSerial) {
      return reservedSerial !== undefined && reservedSerial !== chooseSerial;
    }

    // A picture on its way (Reuse settings reads it from the server): shown as being read;
    // returns the serial to pass to choose, chooseOutput or fail, 0 while an upload runs.
    function reserve(name) {
      if (isUploading) {
        return 0;
      }
      chooseSerial += 1;
      forgetChosen();
      chosen = { file: null, output: null, name: name, width: 0, height: 0, bitmap: null,
        isSentAsIs: true, isReading: true, problem: '' };
      render();
      config.onChange();
      return chooseSerial;
    }

    // The reserved picture could not be had: the sentence shows as its refusal and is spoken.
    function fail(reservedSerial, text) {
      if (isStale(reservedSerial) || !chosen) {
        return;
      }
      chosen.isReading = false;
      chosen.problem = text;
      render();
      config.onChange();
      webui.announce(text);
    }

    // An earlier result as the picture: the server copies it, nothing is uploaded.
    function chooseOutput(kind, output, name, reservedSerial) {
      if (isUploading || isStale(reservedSerial)) {
        return;
      }
      chooseSerial += 1;
      forgetChosen();
      var info = output.info || {};
      chosen = { file: null, output: { kind: kind, id: output.id }, name: name, width: info.width || 0,
        height: info.height || 0, bitmap: null, isSentAsIs: true, isReading: false, problem: '' };
      choiceImage.src = output.url;
      render();
      config.onChange();
    }

    function clear() {
      if (isUploading) {
        return;
      }
      chooseSerial += 1;
      forgetChosen();
      render();
      config.onChange();
    }

    function showSendStatus(text) {
      webui.setTextIfChanged(sendStatus, text);
    }

    // The source fields of the request: {output} of a result, else the upload of the file.
    function sourceBody() {
      var image = chosen;
      if (image.output) {
        return Promise.resolve({ output: { kind: image.output.kind, id: image.output.id } });
      }
      setUploading(true);
      showSendStatus(image.isSentAsIs ? 'Sending the image…' : 'Preparing the image…');
      return fileToSend(image).then(function (blob) {
        var problem = tooManyBytesText(blob.size, config.limits());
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

    chooseButton.addEventListener('click', function () {
      fileInput.click();
    });
    chooseOtherButton.addEventListener('click', function () {
      fileInput.click();
    });
    fileInput.addEventListener('change', function () {
      choose(fileInput.files[0]);
      fileInput.value = '';
    });
    // Only a dragged file is taken; dragged text still goes into a text box.
    function isFileDrag(event) {
      return Boolean(event.dataTransfer) && Array.prototype.indexOf.call(event.dataTransfer.types || [], 'Files') >= 0;
    }

    // A file dropped anywhere on the screen is chosen; the drop area lights up meanwhile.
    ['dragenter', 'dragover'].forEach(function (eventName) {
      config.screen.addEventListener(eventName, function (event) {
        if (isAccepting() && isFileDrag(event)) {
          event.preventDefault();
          drop.setAttribute('data-drop-over', 'true');
        }
      });
    });
    config.screen.addEventListener('dragleave', function (event) {
      if (!event.relatedTarget || !config.screen.contains(event.relatedTarget)) {
        drop.removeAttribute('data-drop-over');
      }
    });
    config.screen.addEventListener('drop', function (event) {
      drop.removeAttribute('data-drop-over');
      if (isAccepting() && isFileDrag(event)) {
        event.preventDefault();
        choose(event.dataTransfer.files[0]);
      }
    });
    // A pasted image while the screen shows.
    document.addEventListener('paste', function (event) {
      if (!isAccepting() || !event.clipboardData) {
        return;
      }
      // Text pasted into a text box stays text, even when the clipboard also holds an image.
      var target = event.target;
      var isTextTarget = target && (target.isContentEditable || /^(INPUT|TEXTAREA)$/.test(target.tagName));
      if (isTextTarget && Array.prototype.indexOf.call(event.clipboardData.types || [], 'text/plain') >= 0) {
        return;
      }
      var file = Array.prototype.filter.call(event.clipboardData.files || [], function (item) {
        return /^image\//.test(item.type);
      })[0];
      if (file) {
        event.preventDefault();
        choose(file);
      }
    });

    return {
      choose: choose,
      chooseOutput: chooseOutput,
      reserve: reserve,
      fail: fail,
      clear: clear,
      render: render,
      reason: pictureReason,
      sourceBody: sourceBody,
      chosen: function () {
        return chosen;
      },
      isUploading: function () {
        return isUploading;
      }
    };
  }

  // ------------------------------------------------------------ before / after

  // The result <prefix>-result-image with its original <prefix>-input-image over it, cut
  // at --compare-wipe by <prefix>-compare-range; resultWord names the result's end.
  function createCompareView(prefix, resultWord) {
    var compare = byId(prefix + '-compare');
    var range = byId(prefix + '-compare-range');
    var resultImage = byId(prefix + '-result-image');
    var inputImage = byId(prefix + '-input-image');

    function setWipe() {
      var value = Number(range.value);
      compare.style.setProperty('--compare-wipe', value + '%');
      range.setAttribute('aria-valuetext', value + '% original, ' + (100 - value) + '% ' + resultWord);
    }

    // The width and height attributes keep the page still while the files load.
    function show(output) {
      var info = output.info || {};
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
      byId(prefix + '-compare-control').hidden = !output.input_url;
    }

    range.addEventListener('input', setWipe);
    setWipe();
    return { show: show };
  }

  webui.createImageChoice = createImageChoice;
  webui.createCompareView = createCompareView;
  webui.imageChoice = { sizeText: sizeText, tooLargeText: tooLargeText };
})();
