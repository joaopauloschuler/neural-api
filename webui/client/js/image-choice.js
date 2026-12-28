/*
 * image-choice.js -- the picture a task starts from, shared by Image Enlarge,
 * Cut Out, Colorize, Blur Background, Moving 3D Photo, Find Objects, Erase, Describe Pictures, Classify and the Image screen's editing: the file choice of file-choice.js for an
 * image (read in the page, checked against the limits, converted to PNG when
 * needed, made smaller, turned or mirrored when the user asks, cropped with crop-dialog.js, sent with POST /api/uploads); and the before / after view of a
 * result with its original, also at its actual size in a dialog; the picture
 * reading, checks, thumbnail and conversion are shared with Chat (webui.imageChoice). See docs/CLIENT.md "Picture choice".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var PREVIEW_SIDE_MAX = 1024;
  var THUMBNAIL_SIDE_MAX = 96;
  var THUMBNAIL_QUALITY = 0.8;
  var JPEG_URL_START = 'data:image/jpeg;base64,';
  var MAX_LISTED_NAMES = 5;
  var SAVED_JPEG_QUALITY = 0.92;
  // Bytes read from the start of a PNG or JPEG to find its Exif orientation.
  var EXIF_SEARCH_BYTES = 64 * 1024;
  var PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  var JPEG_SIGNATURE = [0xff, 0xd8, 0xff];
  var PNG_FAILURE_TEXT = 'This browser could not convert the image to PNG. Save it as PNG or JPEG, then choose it again.';

  var CHANGE_FAILURE_TEXT = 'The browser could not write the changed picture, so the picture stays as it was.';

  // The buttons "Turn left", "Turn right" and "Mirror": idPart is the end of the button's id, transform(width, height)
  // the canvas transform of a picture of that size, isSideways whether width and height swap.
  var TURNS = [
    { idPart: 'turn-left', label: 'Turn left', doneText: 'Turned left.', isSideways: true,
      transform: function (width) {
        return [0, -1, 1, 0, 0, width];
      } },
    { idPart: 'turn-right', label: 'Turn right', doneText: 'Turned right.', isSideways: true,
      transform: function (width, height) {
        return [0, 1, -1, 0, height, 0];
      } },
    { idPart: 'mirror', label: 'Mirror', doneText: 'Mirrored.', isSideways: false,
      transform: function (width) {
        return [-1, 0, 0, 1, width, 0];
      } }
  ];

  // ------------------------------------------------------------ words

  function sizeText(width, height) {
    return width + ' × ' + height;
  }

  // "3.2 MB" on one line, with a decimal for a few MB, so that the sizes of pictures can be compared.
  function fileSizeText(bytes) {
    var megabytes = bytes / 1024 / 1024;
    var text = megabytes >= 0.95 && megabytes < 9.95 ? megabytes.toFixed(1) + ' MB' : webui.formatFileBytes(bytes);
    return text.replace(' ', '\u00a0');
  }

  // "2 files could not be read and are left out: a.heic, b.heic."
  function leftOutText(names) {
    var unlistedCount = names.length - MAX_LISTED_NAMES;
    return webui.textList.count(names.length, 'file') + ' could not be read and ' + (names.length === 1 ? 'is' : 'are') + ' left out: ' +
      names.slice(0, MAX_LISTED_NAMES).map(function (name) { return webui.taskScreen.excerpt(name, 60); }).join(', ') +
      (unlistedCount > 0 ? ' and ' + unlistedCount.toLocaleString('en-US') + ' more.' : '.');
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

  // The largest size of the same shape within limits {side_max, pixels_max}, for an image above them.
  function sizeWithinLimits(width, height, limits) {
    var longSide = Math.max(width, height);
    var shortSide = Math.min(width, height);
    var newLong = Math.floor(Math.min(limits.side_max, Math.sqrt(limits.pixels_max * longSide / shortSide)));
    var exactShort = shortSide * newLong / longSide;
    var newShort = Math.round(exactShort);
    if (newLong * newShort > limits.pixels_max) {
      newShort = Math.floor(exactShort);
    }
    newShort = Math.max(1, newShort);
    return width >= height ? { width: newLong, height: newShort } : { width: newShort, height: newLong };
  }

  function tooManyBytesText(bytes, limits) {
    return limits && bytes > limits.upload_bytes_max ? 'This file is larger than ' +
      webui.formatBytes(limits.upload_bytes_max) + '; ' + limits.taker + ' takes files up to that size.' +
      ' Choose a smaller image, for example one saved as JPEG.' : '';
  }

  // ------------------------------------------------------------ reading a file

  function startsWith(bytes, signature) {
    return signature.every(function (value, bytePos) {
      return bytes[bytePos] === value;
    });
  }

  // Tag 0x0112 in the first TIFF directory. An absent orientation means upright.
  function exifOrientation(view, tiffPos) {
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

  // The server ignores Exif. Use the browser's bitmap if the header scan is incomplete.
  function isUprightPngOrJpeg(bytes) {
    var view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    try {
      if (startsWith(bytes, PNG_SIGNATURE)) {
        var chunkPos = PNG_SIGNATURE.length;
        while (chunkPos + 8 <= bytes.length) {
          var chunkType = view.getUint32(chunkPos + 4);
          if (chunkType === 0x49444154) { // IDAT
            return true;
          }
          if (chunkType === 0x65584966) { // eXIf
            return exifOrientation(view, chunkPos + 8) === 1;
          }
          chunkPos += 12 + view.getUint32(chunkPos);
        }
      } else if (startsWith(bytes, JPEG_SIGNATURE)) {
        var markerPos = 2;
        while (markerPos + 4 <= bytes.length && bytes[markerPos] === 0xff) {
          if (bytes[markerPos + 1] === 0xda) { // Start of scan
            return true;
          }
          if (bytes[markerPos + 1] === 0xe1 && view.getUint32(markerPos + 4) === 0x45786966) {
            return exifOrientation(view, markerPos + 10) === 1;
          }
          markerPos += 2 + view.getUint16(markerPos + 2);
        }
      }
    } catch (rangeError) {
      return false;
    }
    return false;
  }

  function isSentAsIs(file) {
    return file.slice(0, EXIF_SEARCH_BYTES).arrayBuffer().then(function (buffer) {
      return isUprightPngOrJpeg(new Uint8Array(buffer));
    });
  }

  // Fills the canvas with the bitmap, cropped at its centre, as CSS "center / cover" does.
  function drawCover(context, bitmap) {
    var canvas = context.canvas;
    var scale = Math.max(canvas.width / bitmap.width, canvas.height / bitmap.height);
    var width = canvas.width / scale;
    var height = canvas.height / scale;
    context.drawImage(bitmap, (bitmap.width - width) / 2, (bitmap.height - height) / 2, width, height,
      0, 0, canvas.width, canvas.height);
  }

  // A canvas of width × height with the whole bitmap (or canvas); background (a CSS colour, or a bitmap
  // for drawCover) is painted first when given.
  function canvasOfSize(bitmap, width, height, background) {
    var canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    var context = canvas.getContext('2d');
    context.imageSmoothingQuality = 'high';
    if (background && typeof background !== 'string') {
      drawCover(context, background);
    } else if (background) {
      context.fillStyle = background;
      context.fillRect(0, 0, canvas.width, canvas.height);
    }
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return canvas;
  }

  // A promise of the picture at url, full size, as a PNG over background (an item of background-choice.js).
  function pngOverBackground(url, background) {
    return pictureOverBackground(url, background, bitmapToPng);
  }

  // pngOverBackground as a JPEG, white where the background leaves the picture see-through.
  function jpegOverBackground(url, background) {
    return pictureOverBackground(url, background, bitmapToJpeg);
  }

  // bitmapToBlob: bitmapToPng or bitmapToJpeg. An error with isUnread tells that url could not be fetched.
  function pictureOverBackground(url, background, bitmapToBlob) {
    return webui.fileChoice.fetchFile(url, '').catch(function (error) {
      error.isUnread = true;
      throw error;
    }).then(function (file) {
      return readPicture(file, false);
    }).then(function (picture) {
      var bitmap = picture.bitmap;
      return (background.file ? blobOverPicture(bitmap, background.file, bitmapToBlob)
        : bitmapToBlob(bitmap, bitmap.width, bitmap.height, background.color)).finally(function () {
        bitmap.close();
      });
    });
  }

  // A promise of the bitmap over the picture in file, which is read again at its full size.
  function blobOverPicture(bitmap, file, bitmapToBlob) {
    return readPicture(file, false).then(function (picture) {
      return bitmapToBlob(bitmap, bitmap.width, bitmap.height, picture.bitmap).finally(function () {
        picture.bitmap.close();
      });
    });
  }

  // "photo-cutout.png" saved over background: "photo-cutout-white" and the extension.
  function fileNameOver(fileName, background, extension) {
    return webui.taskScreen.baseName(fileName) + (background.name ? '-' + background.name : '') + extension;
  }

  // The CSS background of an item of background-choice.js; '' leaves the checkerboard.
  function backgroundCss(background) {
    return background.previewUrl ? 'url("' + background.previewUrl + '") center / cover' : background.color || '';
  }

  // canvasOfSize with the bitmap at most sideMax pixels on its long side.
  function scaledCanvas(bitmap, sideMax, background) {
    var shrink = Math.min(1, sideMax / Math.max(bitmap.width, bitmap.height));
    return canvasOfSize(bitmap, Math.max(1, Math.round(bitmap.width * shrink)),
      Math.max(1, Math.round(bitmap.height * shrink)), background);
  }

  // A small copy for the preview (img-src allows data: URLs, not blob: URLs).
  function previewUrl(bitmap) {
    return scaledCanvas(bitmap, PREVIEW_SIDE_MAX).toDataURL('image/png');
  }

  // A thumbnail small enough to keep in localStorage: a JPEG data: URL of a few KB.
  function thumbnailUrl(bitmap) {
    return scaledCanvas(bitmap, THUMBNAIL_SIDE_MAX, '#fff').toDataURL('image/jpeg', THUMBNAIL_QUALITY);
  }

  // canvas as a JPEG in base64, or '' when it is larger than maxBytes.
  function jpegBase64(canvas, quality, maxBytes) {
    var url = canvas.toDataURL('image/jpeg', quality);
    return url.indexOf(JPEG_URL_START) === 0 && (url.length - JPEG_URL_START.length) * 3 / 4 <= maxBytes
      ? url.slice(JPEG_URL_START.length) : '';
  }

  // Opens a picture file: a promise of {isSentAsIs, bitmap} (upright), rejected when the browser cannot;
  // isSendingFile false skips the read of the file's first bytes (isSentAsIs is then false).
  function readPicture(file, isSendingFile) {
    var bitmapRead = window.createImageBitmap(file, { imageOrientation: 'from-image' });
    return Promise.all([
      isSendingFile === false ? false : isSentAsIs(file),
      bitmapRead
    ]).then(function (results) {
      return { isSentAsIs: results[0], bitmap: results[1] };
    }, function (error) {
      bitmapRead.then(function (bitmap) {
        bitmap.close();
      }, function () {});
      throw error;
    });
  }

  function unreadableText(name) {
    return 'This browser cannot open ' + (name ? '"' + name + '"' : 'this file') +
      ' as an image. Choose a PNG or JPEG image.';
  }

  // A browser that cannot write type gives no blob, or a PNG.
  function canvasToBlob(canvas, type, failureText, quality) {
    return new Promise(function (resolve, reject) {
      canvas.toBlob(function (blob) {
        if (blob && blob.type === type) {
          resolve(blob);
        } else {
          reject(new Error(failureText));
        }
      }, type, quality);
    });
  }

  // A promise of canvasOfSize as a PNG; a drawing error rejects instead of throwing.
  function bitmapToPng(bitmap, width, height, background) {
    return Promise.resolve().then(function () {
      return canvasToBlob(canvasOfSize(bitmap, width, height, background), 'image/png', PNG_FAILURE_TEXT);
    });
  }

  // A promise of the whole bitmap as a PNG, turned as an item of TURNS says.
  function bitmapToTurnedPng(bitmap, turn) {
    return Promise.resolve().then(function () {
      var canvas = document.createElement('canvas');
      canvas.width = turn.isSideways ? bitmap.height : bitmap.width;
      canvas.height = turn.isSideways ? bitmap.width : bitmap.height;
      var context = canvas.getContext('2d');
      context.setTransform.apply(context, turn.transform(bitmap.width, bitmap.height));
      context.drawImage(bitmap, 0, 0);
      return canvasToBlob(canvas, 'image/png', PNG_FAILURE_TEXT);
    });
  }

  // As bitmapToPng, a JPEG: what is still see-through, also in a background picture, becomes white.
  function bitmapToJpeg(bitmap, width, height, background) {
    return Promise.resolve().then(function () {
      var canvas = canvasOfSize(bitmap, width, height, background);
      var context = canvas.getContext('2d');
      context.globalCompositeOperation = 'destination-over';
      context.fillStyle = '#fff';
      context.fillRect(0, 0, width, height);
      return canvasToBlob(canvas, 'image/jpeg', 'The browser did not write a JPEG.', SAVED_JPEG_QUALITY);
    });
  }

  // The bytes to send: the file as it is, or the upright image drawn into a PNG.
  function fileToSend(image) {
    if (image.isSentAsIs) {
      return Promise.resolve(image.file);
    }
    return bitmapToPng(image.bitmap, image.width, image.height);
  }

  // A promise of the bytes to send for a readPicture result, a picture above the pixel limits made smaller.
  // Rejects with the sentence when they are above the byte limit; the caller closes the bitmap.
  function blobWithinLimits(file, picture, limits) {
    var bitmap = picture.bitmap;
    var isTooLarge = tooLargeText(bitmap.width, bitmap.height, limits) !== '';
    var size = isTooLarge ? sizeWithinLimits(bitmap.width, bitmap.height, limits) : bitmap;
    return fileToSend({ file: file, isSentAsIs: picture.isSentAsIs && !isTooLarge, bitmap: bitmap,
      width: size.width, height: size.height }).then(function (blob) {
      var problem = tooManyBytesText(blob.size, limits);
      if (problem) {
        throw new Error(problem);
      }
      return blob;
    });
  }

  // ------------------------------------------------------------ the choice

  // config: see docs/CLIENT.md "Picture choice"; the ids of the file choice (file-choice.js)
  // and <prefix>-choice-image, the preview, and <prefix>-choice-notice; with canMakeSmaller also <prefix>-choice-shrink,
  // with canCrop also <prefix>-choice-crop and <prefix>-choice-uncrop, after which the buttons of TURNS are added.
  function createImageChoice(config) {
    var choiceImage = byId(config.prefix + '-choice-image');
    var shrinkButton = config.canMakeSmaller ? byId(config.prefix + '-choice-shrink') : null;
    // The size {width, height} of the user's own picture, by the File made smaller from it.
    var firstSizeOfFile = new window.WeakMap();
    var cropButton = config.canCrop ? byId(config.prefix + '-choice-crop') : null;
    var uncropButton = config.canCrop ? byId(config.prefix + '-choice-uncrop') : null;
    // {original: {file, width, height, previewUrl}, area: {left, top, width, height}} by the File cropped from it.
    var cropOfFile = new window.WeakMap();
    var turnButtons = config.canCrop ? addTurnButtons() : [];
    var changeButtons = [].concat(shrinkButton || [], cropButton || [], uncropButton || [], turnButtons);
    var croppingItem = null;      // the item shown in the crop dialog
    var noticeLine = byId(config.prefix + '-choice-notice');
    var shownNotice = '';

    function resultSizeText(width, height) {
      var result = config.resultSize(width, height);
      if (!width || !height) {
        return '';
      }
      return result ? sizeText(width, height) + ' → ' + sizeText(result.width, result.height) : sizeText(width, height);
    }

    // An item's image fields: width, height, isSentAsIs, and bitmap (kept only while a PNG
    // conversion needs it; closed here when the item is replaced).
    function forgetBitmap(item) {
      if (item.bitmap) {
        item.bitmap.close();
        item.bitmap = null;
      }
    }

    // The size the button offers for a chosen file above the pixel limits; null without an offer.
    function offeredSize(item) {
      var limits = config.limits();
      if (!item || !item.file || item.isReading || item.problem || !tooLargeText(item.width, item.height, limits)) {
        return null;
      }
      var size = sizeWithinLimits(item.width, item.height, limits);
      return config.shapeText && config.shapeText(size.width, size.height) ? null : size;
    }

    function renderShrinkButton(item) {
      var size = offeredSize(item);
      shrinkButton.hidden = !size;
      if (size) {
        webui.setTextIfChanged(shrinkButton, 'Use it at ' + sizeText(size.width, size.height));
      }
    }

    // An item's "notice", once its picture is read; the next choice or change is another item, without one.
    function renderNotice(item) {
      var notice = item && !item.isReading && !item.problem && item.notice || '';
      if (notice !== shownNotice) {
        shownNotice = notice;
        webui.setAlertText(noticeLine, notice);
      }
    }

    // Moves the focus off a button that hides; choose() moves it on from here.
    function focusChooseOther() {
      byId(config.prefix + '-choose-other').focus();
    }

    // Decodes sourceFile again and chooses the PNG of makePng(bitmap), a promise, in place of item; onMade(file) gets
    // the new file first. A PNG that cannot be made brings item back with a notice. turned: optional, see turnTo.
    function replaceFile(item, sourceFile, makePng, onMade, turned) {
      if (!turned) {
        focusChooseOther();
      }
      var serial = fileChoice.reserve(item.name, turned);
      if (!serial) {
        return;
      }
      readPicture(sourceFile, false).then(function (picture) {
        return makePng(picture.bitmap).finally(function () {
          picture.bitmap.close();
        }).then(function (blob) {
          var newFile = new File([blob], sourceFile.name, { type: 'image/png' });
          onMade(newFile);
          fileChoice.choose(newFile, serial);
        }).catch(function (error) {
          window.console.error('Picture choice: the picture could not be changed', error);
          if (turned) {
            turned.doneText = '';
          }
          var restoredItem = fileChoice.restore(item, serial);
          if (restoredItem) {
            restoredItem.notice = CHANGE_FAILURE_TEXT;
          }
        });
      }, function () {
        fileChoice.fail(serial, unreadableText(item.name));
        if (document.activeElement === document.body) {
          focusChooseOther();
        }
      });
    }

    // Chooses the chosen file at the offered size in its place.
    function makeSmaller() {
      var item = fileChoice.chosen();
      var size = offeredSize(item);
      if (!size) {
        return;
      }
      var file = item.file;
      var firstSize = firstSizeOfFile.get(file) || { width: item.width, height: item.height };
      replaceFile(item, file, function (bitmap) {
        return bitmapToPng(bitmap, size.width, size.height);
      }, function (smallerFile) {
        firstSizeOfFile.set(smallerFile, firstSize);
        if (cropOfFile.has(file)) {
          cropOfFile.set(smallerFile, cropOfFile.get(file));
        }
        if (config.onMadeSmaller) {
          config.onMadeSmaller(file, smallerFile);
        }
      });
    }

    function addTurnButtons() {
      return TURNS.map(function (turn) {
        var button = document.createElement('button');
        button.type = 'button';
        button.className = 'text-button';
        button.id = config.prefix + '-choice-' + turn.idPart;
        button.setAttribute('aria-describedby', config.prefix + '-choose-reason');
        button.textContent = turn.label;
        button.addEventListener('click', function () {
          turnTo(button, turn);
        });
        uncropButton.parentNode.insertBefore(button, byId(config.prefix + '-choose-other'));
        return button;
      });
    }

    // The turned picture is a new original: no crop to undo and no earlier size.
    function turnTo(button, turn) {
      var item = fileChoice.chosen();
      notifyPictureChanged();
      replaceFile(item, item.file, function (bitmap) {
        return bitmapToTurnedPng(bitmap, turn);
      }, function () {}, { button: button, doneText: turn.doneText });
    }

    // While the turned picture is made its buttons stay in place, disabled: a second press must not hit another one.
    function isBeingTurned(item) {
      return Boolean(item && item.isReading && item.turned);
    }

    // The crop of the chosen file; undefined for a picture that was not cropped.
    function chosenCrop(item) {
      return item && item.file ? cropOfFile.get(item.file) : undefined;
    }

    // A refused picture can be cropped too, since a crop can fix its size or shape.
    function renderCropButtons(item) {
      var isCroppable = Boolean(item && item.file) && !item.isReading && !item.problem;
      cropButton.hidden = !isCroppable;
      uncropButton.hidden = !isCroppable || !chosenCrop(item);
      turnButtons.forEach(function (button) {
        button.hidden = !isCroppable;
      });
    }

    // Opens the dialog; a cropped picture opens uncropped with its area, so crops never add up.
    function openCrop() {
      var item = fileChoice.chosen();
      var crop = chosenCrop(item);
      var original = crop ? crop.original
        : { file: item.file, width: item.width, height: item.height, previewUrl: choiceImage.src };
      croppingItem = item;
      webui.cropDialog.open(cropButton, original, crop ? crop.area : null, function (area) {
        croppingItem = null;
        if (area) {
          cropTo(item, original, area);
        }
      });
    }

    function cropTo(item, original, area) {
      notifyPictureChanged();
      replaceFile(item, original.file, function (bitmap) {
        return window.createImageBitmap(bitmap, area.left, area.top, area.width, area.height).then(function (part) {
          return bitmapToPng(part, area.width, area.height).finally(function () {
            part.close();
          });
        });
      }, function (croppedFile) {
        cropOfFile.set(croppedFile, { original: original, area: area });
      });
    }

    function undoCrop() {
      var crop = chosenCrop(fileChoice.chosen());
      notifyPictureChanged();
      focusChooseOther();
      fileChoice.choose(crop.original.file);
    }

    function notifyPictureChanged() {
      if (config.onPictureChanged) {
        config.onPictureChanged();
      }
    }

    // "made smaller from 5000 × 4000" and "cropped from 6000 × 4000", each after separator; '' for the user's own file.
    function changesText(item, separator) {
      var firstSize = item.file && firstSizeOfFile.get(item.file);
      var crop = chosenCrop(item);
      return (firstSize ? separator + 'made smaller from ' + sizeText(firstSize.width, firstSize.height) : '') +
        (crop ? separator + 'cropped from ' + sizeText(crop.original.width, crop.original.height) : '');
    }

    var fileChoice = webui.createFileChoice({
      prefix: config.prefix,
      screen: config.screen,
      isAccepting: config.isAccepting,
      takeFiles: config.takeFiles,
      waitingButtons: (config.waitingButtons || []).concat(changeButtons),
      onChange: config.onChange,
      onSettled: function (item) {
        if (item.turned && item.turned.doneText && !config.screen.hidden) {
          webui.announce(item.turned.doneText);
        }
      },
      focusAfterChoice: function (item) {
        return item.turned && !item.turned.button.hidden ? item.turned.button : config.focusAfterChoice();
      },
      uploadPath: '/api/uploads',
      secondUpload: config.secondUpload,
      onRestored: config.onRestored,
      pasteType: /^image\//,
      words: {
        waitRead: 'Wait until the image has been read.',
        reading: 'Reading the image…',
        waitSent: 'Wait until the image has been sent.',
        preparing: 'Preparing the image…',
        sending: 'Sending the image…'
      },
      read: readPicture,
      take: function (item, picture) {
        var bitmap = picture.bitmap;
        item.isSentAsIs = picture.isSentAsIs;
        item.width = bitmap.width;
        item.height = bitmap.height;
        choiceImage.src = previewUrl(bitmap);
        // The full-size bitmap is kept only for the PNG conversion of an image that fits.
        if (item.isSentAsIs || tooLargeText(bitmap.width, bitmap.height, config.limits())) {
          bitmap.close();
        } else {
          item.bitmap = bitmap;
        }
      },
      discard: function (picture) {
        picture.bitmap.close();
      },
      forget: forgetBitmap,
      takeOutput: function (item, output) {
        var info = output.info || {};
        item.width = info.width || 0;
        item.height = info.height || 0;
        item.isSentAsIs = true;
        choiceImage.src = output.url;
      },
      unreadableText: function (item) {
        return unreadableText(item.name);
      },
      problemText: function (item) {
        var limits = config.limits();
        return tooManyBytesText(item.file && item.isSentAsIs ? item.file.size : 0, limits) ||
          tooLargeText(item.width, item.height, limits) ||
          (config.shapeText ? config.shapeText(item.width, item.height) : '');
      },
      detailText: function (item) {
        return resultSizeText(item.width, item.height) + changesText(item, ' · ');
      },
      chosenText: function (item) {
        var result = config.resultSize(item.width, item.height);
        var resultWords = typeof config.resultWords === 'function' ? config.resultWords() : config.resultWords;
        return (item.name ? item.name + ': ' : '') + sizeText(item.width, item.height) + ' pixels' +
          changesText(item, ', ') +
          (result ? ', ' + resultWords + ' ' + sizeText(result.width, result.height) : '') + '.';
      },
      renderChosen: function (item) {
        var isTurning = isBeingTurned(item);
        if (!item || item.isReading && !isTurning || item.problem) {
          choiceImage.removeAttribute('src');
        }
        if (item) {
          choiceImage.alt = item.name ? 'Chosen image: ' + item.name : 'Chosen image';
        }
        renderNotice(item);
        // An image pasted over the open dialog.
        if (croppingItem && item !== croppingItem) {
          webui.cropDialog.close();
        }
        changeButtons.forEach(function (button) {
          webui.setDisabledReason(button, 'turning', isTurning);
        });
        if (isTurning) {
          return;
        }
        if (shrinkButton) {
          renderShrinkButton(item);
        }
        if (cropButton) {
          renderCropButtons(item);
        }
      },
      isConverted: function (item) {
        return !item.isSentAsIs;
      },
      fileToSend: fileToSend,
      sentProblemText: function (blob) {
        return tooManyBytesText(blob.size, config.limits());
      }
    });
    if (shrinkButton) {
      shrinkButton.addEventListener('click', makeSmaller);
    }
    if (cropButton) {
      cropButton.addEventListener('click', openCrop);
      uncropButton.addEventListener('click', undoCrop);
    }
    return fileChoice;
  }

  // ------------------------------------------------------------ before / after

  // A result with its original over it, cut by <prefix>-compare-range; resultWord names the result's end.
  // pictures, for #<prefix>-actual-size: the results its dialog steps through, {ids(), find(id), alt(output), resultWord(output), optional}.
  function createCompareView(prefix, resultWord, pictures) {
    var compare = byId(prefix + '-compare');
    var range = byId(prefix + '-compare-range');
    var resultImage = byId(prefix + '-result-image');
    var inputImage = byId(prefix + '-input-image');
    var compareControl = byId(prefix + '-compare-control');
    var actualSizeButton = byId(prefix + '-actual-size');
    var shownOutput = null;
    var shownBackground = null;

    function setWipe() {
      var value = Number(range.value);
      compare.style.setProperty('--compare-wipe', value + '%');
      range.setAttribute('aria-valuetext', value + '% original, ' + (100 - value) + '% ' + resultWord);
    }

    // The width and height attributes keep the page still while the files load.
    // word, optional: this output's name for the result's end ("marked", labelled "Marked").
    function show(output, word) {
      var info = output.info || {};
      if (word) {
        setResultWords(word, word.charAt(0).toUpperCase() + word.slice(1));
      }
      shownOutput = output;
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
      compareControl.hidden = !output.input_url;
    }

    // An item of background-choice.js behind the result's see-through pixels; null or "See-through": the checkerboard.
    function setBackground(background) {
      shownBackground = background;
      resultImage.style.background = background ? backgroundCss(background) : '';
    }

    // Names the result's end of the range: the word in its value text, and the visible label.
    function setResultWords(word, endLabel) {
      resultWord = word;
      compareControl.querySelector('.compare-ends').lastElementChild.textContent = endLabel;
      setWipe();
    }

    // Moves the range to the result's end: nothing of the original shows.
    function showWholeResult() {
      range.value = 0;
      setWipe();
    }

    // Takes another view's comparison ({resultWord, resultEnd, wipe, background}).
    function setComparison(comparison) {
      setResultWords(comparison.resultWord, comparison.resultEnd);
      range.value = comparison.wipe;
      setBackground(comparison.background);
      setWipe();
    }

    range.addEventListener('input', setWipe);
    setWipe();
    // The dialog's own view has no such button.
    if (actualSizeButton) {
      actualSizeButton.addEventListener('click', function () {
        openPictureView(actualSizeButton, shownOutput, pictures, {
          resultWord: resultWord,
          resultEnd: compareControl.querySelector('.compare-ends').lastElementChild.textContent,
          wipe: range.value,
          background: shownBackground
        });
      });
    }
    return { show: show, setResultWords: setResultWords, setComparison: setComparison, setBackground: setBackground,
      showWholeResult: showWholeResult };
  }

  // ------------------------------------------------------------ actual size

  // The Bootstrap modal of a picture dialog: it hides on another address, and the focus returns to opener().
  function createPictureModal(element, opener) {
    var modal = window.bootstrap.Modal.getOrCreateInstance(element);
    // A running job or another screen can have hidden the button meanwhile.
    element.addEventListener('hidden.bs.modal', function () {
      var button = opener();
      var target = button.offsetParent ? button : document.querySelector('[data-screen]:not([hidden]) h1');
      target.focus({ preventScroll: true });
    });
    document.addEventListener('webui:route', function () {
      modal.hide();
    });
    return modal;
  }

  // The dialog "Actual size", one for all screens: open(opener, output, pictures, comparison).
  function createPictureView() {
    var element = byId('picture-view-dialog');
    var scroller = byId('picture-view-scroller');
    var actualRadio = byId('picture-view-actual');
    var resultImage = byId('picture-view-result-image');
    var inputImage = byId('picture-view-input-image');
    var steps = byId('picture-view-steps');
    var previousButton = byId('picture-view-previous');
    var nextButton = byId('picture-view-next');
    var compareView = createCompareView('picture-view', '');
    var openerButton = null;
    var pictures = null;          // of the screen that opened the dialog, see createCompareView
    var stepIds = [];             // the results listed at the opening, in list order
    var shownId = null;
    var modal = createPictureModal(element, function () {
      return openerButton;
    });

    function centre() {
      scroller.scrollLeft = (scroller.scrollWidth - scroller.clientWidth) / 2;
      scroller.scrollTop = (scroller.scrollHeight - scroller.clientHeight) / 2;
    }

    function applySize() {
      scroller.setAttribute('data-size', actualRadio.checked ? 'actual' : 'fit');
      centre();
    }

    function showPicture(output) {
      var info = output.info || {};
      // The browser would show the previous picture, stretched, until the new one has loaded.
      if (output.id !== shownId) {
        resultImage.removeAttribute('src');
        inputImage.removeAttribute('src');
      }
      shownId = output.id;
      byId('picture-view-title').textContent = 'Image' +
        (info.width && info.height ? ' · ' + sizeText(info.width, info.height) : '');
      compareView.show(output, pictures.resultWord ? pictures.resultWord(output) : '');
      resultImage.alt = pictures.alt(output);
      renderSteps();
    }

    // The results still in the list, and the shown one also when it was deleted meanwhile.
    function availableIds() {
      return stepIds.filter(function (id) {
        return id === shownId || pictures.find(id) !== null;
      });
    }

    function renderSteps() {
      var ids = availableIds();
      var shownPos = ids.indexOf(shownId);
      var focused = document.activeElement;
      steps.hidden = ids.length < 2;
      previousButton.disabled = shownPos <= 0;
      nextButton.disabled = shownPos === ids.length - 1;
      webui.setTextIfChanged(byId('picture-view-count'), steps.hidden ? '' : (shownPos + 1) + ' of ' + ids.length);
      if ((focused === previousButton || focused === nextButton) && (steps.hidden || focused.disabled)) {
        var otherButton = focused === nextButton ? previousButton : nextButton;
        (steps.hidden || otherButton.disabled ? scroller : otherButton).focus();
      }
    }

    // offset: -1 or 1. A list being deleted can lose the neighbour before webui:outputs tells.
    function step(offset) {
      var ids = availableIds();
      var output = pictures.find(ids[ids.indexOf(shownId) + offset]);
      if (output) {
        showPicture(output);
      } else {
        renderSteps();
      }
    }

    previousButton.addEventListener('click', function () {
      step(-1);
    });
    nextButton.addEventListener('click', function () {
      step(1);
    });
    document.addEventListener('webui:outputs', function () {
      if (pictures) {
        renderSteps();
      }
    });
    [actualRadio, byId('picture-view-fit')].forEach(function (radio) {
      radio.addEventListener('change', applySize);
    });
    // The picture can load before or after the dialog shows: centre at both.
    resultImage.addEventListener('load', centre);
    element.addEventListener('shown.bs.modal', function () {
      applySize();
      scroller.focus();
    });

    return function (opener, output, openerPictures, comparison) {
      openerButton = opener;
      pictures = openerPictures;
      stepIds = pictures.ids();
      showPicture(output);
      compareView.setComparison(comparison);
      actualRadio.checked = true;
      modal.show();
    };
  }

  var openPictureView = createPictureView();

  webui.createImageChoice = createImageChoice;
  webui.createCompareView = createCompareView;
  webui.imageChoice = {
    JPEG_URL_START: JPEG_URL_START,
    canvasToBlob: canvasToBlob,
    sizeText: sizeText,
    fileSizeText: fileSizeText,
    leftOutText: leftOutText,
    jpegBase64: jpegBase64,
    tooLargeText: tooLargeText,
    tooManyBytesText: tooManyBytesText,
    readPicture: readPicture,
    sizeWithinLimits: sizeWithinLimits,
    canvasOfSize: canvasOfSize,
    scaledCanvas: scaledCanvas,
    bitmapToPng: bitmapToPng,
    pngOverBackground: pngOverBackground,
    jpegOverBackground: jpegOverBackground,
    fileNameOver: fileNameOver,
    backgroundCss: backgroundCss,
    previewUrl: previewUrl,
    thumbnailUrl: thumbnailUrl,
    createPictureModal: createPictureModal,
    fileToSend: fileToSend,
    blobWithinLimits: blobWithinLimits,
    unreadableText: unreadableText
  };
})();
