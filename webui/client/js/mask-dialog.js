/*
 * mask-dialog.js -- the marking dialog of the Image screen ("Change only a part") and of
 * Erase ("Mark what to erase"): the user paints over a part of the picture with the
 * mouse, a finger or the keyboard. See docs/CLIENT.md "Marking dialog".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var UNDO_MAX = 50;
  // The marking on the canvas is this colour (webui.css makes it see-through); unmarked is transparent.
  var MARK_RED = 230;
  var MARK_GREEN = 0;
  var MARK_BLUE = 122;
  var MARK_COLOR = 'rgb(' + MARK_RED + ', ' + MARK_GREEN + ', ' + MARK_BLUE + ')';
  // The least opacity (and, in a mask file, brightness) of a marked pixel, as on the server.
  var MARKED_FROM = 128;

  var element = byId('mask-dialog');
  var frame = byId('mask-frame');
  var canvas = byId('mask-canvas');
  // Read after every stroke, so the browser keeps the pixels in main memory.
  var context = canvas.getContext('2d', { willReadFrequently: true });
  var cursorElement = byId('mask-cursor');
  var unmarkRadio = byId('mask-unmark');
  var sizeSlider = byId('mask-size');
  var undoButton = byId('mask-undo');
  var clearButton = byId('mask-clear');
  var submitButton = byId('mask-submit');
  var openerButton = null;
  var onClosed = null;
  var picture = null;           // {width, height, previewUrl}, upright and in full size
  var words = null;             // {title, hint, markFirst} of the screen that opened the dialog
  var usedPart = null;          // {left, top, width, height}: what the centred crop of the chosen size keeps
  var baseCanvas = null;        // the marking before the first of operations; null = nothing marked
  var operations = [];          // {kind: 'stroke', isUnmarking, size, points}, {kind: 'clear'} or {kind: 'invert'}
  var stroke = null;            // the stroke being painted, with pointerId (null: the Space key)
  var cursor = null;            // {x, y} of the brush, in picture pixels
  var acceptedFile = null;
  var openSerial = 0;

  var modal = webui.imageChoice.createPictureModal(element, function () {
    return openerButton;
  });

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  // The brush's diameter in picture pixels; the slider holds a percentage of the long side.
  function brushSize() {
    return Math.max(1, Math.round(Number(sizeSlider.value) / 100 * Math.max(picture.width, picture.height)));
  }

  // ------------------------------------------------------------ painting

  function drawStroke(target, points, size, isUnmarking) {
    target.save();
    target.globalCompositeOperation = isUnmarking ? 'destination-out' : 'source-over';
    target.fillStyle = MARK_COLOR;
    target.strokeStyle = MARK_COLOR;
    target.lineWidth = size;
    target.lineCap = 'round';
    target.lineJoin = 'round';
    target.beginPath();
    if (points.length === 1) {
      target.arc(points[0].x, points[0].y, size / 2, 0, 2 * Math.PI);
      target.fill();
    } else {
      target.moveTo(points[0].x, points[0].y);
      points.slice(1).forEach(function (point) {
        target.lineTo(point.x, point.y);
      });
      target.stroke();
    }
    target.restore();
  }

  function drawOperation(target, operation) {
    if (operation.kind === 'stroke') {
      drawStroke(target, operation.points, operation.size, operation.isUnmarking);
    } else if (operation.kind === 'clear') {
      target.clearRect(0, 0, picture.width, picture.height);
    } else {
      // What was marked becomes transparent, and the other way round.
      target.save();
      target.globalCompositeOperation = 'source-out';
      target.fillStyle = MARK_COLOR;
      target.fillRect(0, 0, picture.width, picture.height);
      target.restore();
    }
  }

  function newCanvas(size) {
    var made = document.createElement('canvas');
    made.width = size.width;
    made.height = size.height;
    return made;
  }

  // Keeps operation for Undo; the oldest one above UNDO_MAX becomes part of baseCanvas.
  function remember(operation) {
    operations.push(operation);
    if (operations.length > UNDO_MAX) {
      baseCanvas = baseCanvas || newCanvas(picture);
      drawOperation(baseCanvas.getContext('2d'), operations.shift());
    }
  }

  function redraw() {
    context.clearRect(0, 0, picture.width, picture.height);
    if (baseCanvas) {
      context.drawImage(baseCanvas, 0, 0);
    }
    operations.forEach(function (operation) {
      drawOperation(context, operation);
    });
  }

  function countMarked(part) {
    var data = context.getImageData(part.left, part.top, part.width, part.height).data;
    var count = 0;
    for (var alphaPos = 3; alphaPos < data.length; alphaPos += 4) {
      if (data[alphaPos] >= MARKED_FROM) {
        count += 1;
      }
    }
    return count;
  }

  // "12% of the image is marked."; at least 1% and at most 99% unless none or all of it is.
  function markedText(markedCount) {
    var pixelCount = usedPart.width * usedPart.height;
    if (markedCount === pixelCount) {
      return 'The whole image is marked.';
    }
    var percent = clamp(Math.round(markedCount / pixelCount * 100), 1, 99);
    return (markedCount / pixelCount < 0.01 ? 'Less than 1' : percent) + '% of the image is marked.';
  }

  // Shows how much is marked, why "Use the marking" waits and which buttons do something; announces word with it.
  function showState(word) {
    var markedCount = countMarked(usedPart);
    var isMarkedOutside = markedCount === 0 && isCut() &&
      countMarked({ left: 0, top: 0, width: picture.width, height: picture.height }) > 0;
    var reason = markedCount > 0 ? '' : isMarkedOutside
      ? 'Mark something in the bright part; the dark part of the image is cut off.' : words.markFirst;
    var stateText = markedCount > 0 ? markedText(markedCount) : '';
    webui.setTextIfChanged(byId('mask-state'), stateText);
    webui.setDisabledReason(submitButton, 'marking', reason || null);
    setUsable(undoButton, operations.length > 0);
    setUsable(clearButton, markedCount > 0 || isMarkedOutside);
    if (word) {
      announce(word + ' ' + (stateText || (isMarkedOutside ? reason : 'Nothing is marked.')));
    }
  }

  // A focused button that becomes disabled would lose the focus.
  function setUsable(button, isUsable) {
    if (!isUsable && document.activeElement === button) {
      canvas.focus({ preventScroll: true });
    }
    button.disabled = !isUsable;
  }

  function announce(text) {
    webui.setTextIfChanged(byId('mask-spoken'), text);
  }

  function startStroke(place, pointerId) {
    stroke = { kind: 'stroke', isUnmarking: unmarkRadio.checked, size: brushSize(), points: [place], pointerId: pointerId };
    drawStroke(context, stroke.points, stroke.size, stroke.isUnmarking);
  }

  function extendStroke(place) {
    var last = stroke.points[stroke.points.length - 1];
    // A canvas path draws nothing for a line without length: a tap that stays in place would be lost at Undo.
    if (last.x === place.x && last.y === place.y) {
      return;
    }
    drawStroke(context, [last, place], stroke.size, stroke.isUnmarking);
    stroke.points.push(place);
  }

  function endStroke() {
    if (!stroke) {
      return;
    }
    var ended = stroke;
    stroke = null;
    remember(ended);
    showState(ended.isUnmarking ? 'Unmarked.' : 'Painted.');
  }

  function applyOperation(kind, word) {
    endStroke();
    var operation = { kind: kind };
    drawOperation(context, operation);
    remember(operation);
    showState(word);
  }

  function undo() {
    endStroke();
    if (operations.length === 0) {
      return;
    }
    operations.pop();
    redraw();
    showState('Undone.');
  }

  // ------------------------------------------------------------ the brush

  function showCursor() {
    cursorElement.style.left = cursor.x / picture.width * 100 + '%';
    cursorElement.style.top = cursor.y / picture.height * 100 + '%';
    cursorElement.style.width = brushSize() / picture.width * 100 + '%';
    cursorElement.style.height = brushSize() / picture.height * 100 + '%';
  }

  function showBrushSize() {
    var text = brushSize() + (brushSize() === 1 ? ' pixel' : ' pixels');
    byId('mask-size-value').textContent = text;
    sizeSlider.setAttribute('aria-valuetext', text);
    showCursor();
  }

  // direction: -1 or 1; a step grows with the size, so that a large brush changes as visibly as a small one.
  function changeBrushSize(direction) {
    var value = Number(sizeSlider.value);
    sizeSlider.value = value + direction * Math.max(1, Math.round(value / 5));
    showBrushSize();
    announce('Brush size: ' + byId('mask-size-value').textContent + '.');
  }

  // The pointer's place in picture pixels; the canvas is shown smaller or larger than the picture.
  function pointerPlace(event) {
    var box = canvas.getBoundingClientRect();
    return { x: (event.clientX - box.left) / box.width * picture.width,
      y: (event.clientY - box.top) / box.height * picture.height };
  }

  canvas.addEventListener('pointerdown', function (event) {
    if (stroke || event.button !== 0) {
      return;
    }
    cursor = pointerPlace(event);
    showCursor();
    canvas.setPointerCapture(event.pointerId);
    startStroke(cursor, event.pointerId);
  });

  canvas.addEventListener('pointermove', function (event) {
    // A second finger, or the mouse during a stroke of the Space key.
    if (!picture || (stroke && stroke.pointerId !== event.pointerId)) {
      return;
    }
    cursor = pointerPlace(event);
    showCursor();
    if (stroke) {
      extendStroke(cursor);
    }
  });

  // Also after pointerup and pointercancel, which release the capture.
  canvas.addEventListener('lostpointercapture', function (event) {
    if (stroke && stroke.pointerId === event.pointerId) {
      endStroke();
    }
  });

  var ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

  // A quarter of the brush, or one pixel with Shift; while Space is held the brush paints on its way.
  function moveCursor(arrow, isFine) {
    var step = isFine ? 1 : Math.max(1, Math.round(brushSize() / 4));
    cursor = { x: clamp(cursor.x + arrow[0] * step, 0, picture.width),
      y: clamp(cursor.y + arrow[1] * step, 0, picture.height) };
    showCursor();
    if (stroke) {
      extendStroke(cursor);
      return;
    }
    announce('Brush at ' + Math.round(cursor.x / picture.width * 100) + '% from the left, ' +
      Math.round(cursor.y / picture.height * 100) + '% from the top.');
  }

  canvas.addEventListener('keydown', function (event) {
    if (event.ctrlKey || event.metaKey || event.altKey || (stroke && stroke.pointerId !== null)) {
      return;
    }
    if (ARROWS[event.key]) {
      event.preventDefault();
      moveCursor(ARROWS[event.key], event.shiftKey);
    } else if (event.key === ' ') {
      event.preventDefault();
      if (!stroke) {
        // The mouse may have left the brush outside the picture.
        cursor = { x: clamp(cursor.x, 0, picture.width), y: clamp(cursor.y, 0, picture.height) };
        showCursor();
        startStroke(cursor, null);
      }
    }
  });

  function endKeyStroke() {
    if (stroke && stroke.pointerId === null) {
      endStroke();
    }
  }

  canvas.addEventListener('keyup', function (event) {
    if (event.key === ' ') {
      endKeyStroke();
    }
  });
  canvas.addEventListener('blur', endKeyStroke);

  element.addEventListener('keydown', function (event) {
    if ((event.ctrlKey || event.metaKey) && !event.shiftKey && !event.altKey && event.key.toLowerCase() === 'z') {
      event.preventDefault();
      undo();
    } else if (!stroke && (event.key === '[' || event.key === ']')) {
      // Also with AltGr or Option, which some keyboards need for these two.
      event.preventDefault();
      changeBrushSize(event.key === '[' ? -1 : 1);
    }
  });

  sizeSlider.addEventListener('input', showBrushSize);
  undoButton.addEventListener('click', undo);
  clearButton.addEventListener('click', function () {
    applyOperation('clear', 'Cleared.');
  });
  byId('mask-invert').addEventListener('click', function () {
    applyOperation('invert', 'Inverted.');
  });

  // ------------------------------------------------------------ the marking as a file

  function canvasToFile(maskCanvas) {
    return webui.imageChoice.bitmapToPng(maskCanvas, maskCanvas.width, maskCanvas.height).then(function (blob) {
      return new File([blob], 'marking.png', { type: 'image/png' });
    });
  }

  // The marking as an opaque PNG of the picture's size: white where marked, black elsewhere.
  function makeFile() {
    var image = context.getImageData(0, 0, picture.width, picture.height);
    var data = image.data;
    for (var pixelPos = 0; pixelPos < data.length; pixelPos += 4) {
      var value = data[pixelPos + 3] >= MARKED_FROM ? 255 : 0;
      data[pixelPos] = value;
      data[pixelPos + 1] = value;
      data[pixelPos + 2] = value;
      data[pixelPos + 3] = 255;
    }
    var maskCanvas = newCanvas(picture);
    maskCanvas.getContext('2d').putImageData(image, 0, 0);
    return canvasToFile(maskCanvas);
  }

  // A promise of the file makeFile gives, for a picture of this size with these boxes {x, y, width, height} marked.
  function fileOfBoxes(width, height, boxes) {
    var maskCanvas = newCanvas({ width: width, height: height });
    var target = maskCanvas.getContext('2d');
    target.fillStyle = '#000';
    target.fillRect(0, 0, width, height);
    target.fillStyle = '#fff';
    boxes.forEach(function (box) {
      target.fillRect(box.x, box.y, box.width, box.height);
    });
    return canvasToFile(maskCanvas);
  }

  // baseCanvas from an earlier marking: bright pixels get the marking's colour, the others no colour.
  function takeStartMarking(bitmap) {
    baseCanvas = newCanvas(picture);
    var target = baseCanvas.getContext('2d', { willReadFrequently: true });
    target.drawImage(bitmap, 0, 0, picture.width, picture.height);
    bitmap.close();
    var image = target.getImageData(0, 0, picture.width, picture.height);
    var data = image.data;
    for (var pixelPos = 0; pixelPos < data.length; pixelPos += 4) {
      data[pixelPos + 3] = data[pixelPos] >= MARKED_FROM ? 255 : 0;
      data[pixelPos] = MARK_RED;
      data[pixelPos + 1] = MARK_GREEN;
      data[pixelPos + 2] = MARK_BLUE;
    }
    target.putImageData(image, 0, 0);
  }

  // ------------------------------------------------------------ open and close

  function isCut() {
    return usedPart.width < picture.width || usedPart.height < picture.height;
  }

  byId('mask-form').addEventListener('submit', function (event) {
    event.preventDefault();
    // First, since a stroke that still erases can leave nothing marked.
    endStroke();
    if (submitButton.disabled) {
      return;
    }
    var serial = openSerial;
    webui.setDisabledReason(submitButton, 'saving', true);
    makeFile().then(function (file) {
      if (serial === openSerial) {
        acceptedFile = file;
        modal.hide();
      }
    }, function (error) {
      if (serial === openSerial) {
        webui.setDisabledReason(submitButton, 'saving', null);
        window.console.error('Marking: the PNG could not be made', error);
        webui.setTextIfChanged(byId('mask-state'), 'This browser could not save the marking. Press Use the marking again.');
      }
    });
  });

  element.addEventListener('shown.bs.modal', function () {
    canvas.focus({ preventScroll: true });
  });

  // After the listener of createPictureModal: the focus is back on the opener.
  element.addEventListener('hidden.bs.modal', function () {
    openSerial += 1;
    stroke = null;
    operations = [];
    baseCanvas = null;
    picture = null;
    // Frees the pixels.
    canvas.width = 0;
    canvas.height = 0;
    byId('mask-image').removeAttribute('src');
    onClosed(acceptedFile);
  });

  function show(original, part) {
    picture = original;
    usedPart = part;
    canvas.width = picture.width;
    canvas.height = picture.height;
    byId('mask-image').src = picture.previewUrl;
    frame.style.setProperty('--crop-ratio', picture.width / picture.height);
    frame.style.setProperty('--crop-left', part.left / picture.width * 100 + '%');
    frame.style.setProperty('--crop-top', part.top / picture.height * 100 + '%');
    frame.style.setProperty('--crop-width', part.width / picture.width * 100 + '%');
    frame.style.setProperty('--crop-height', part.height / picture.height * 100 + '%');
    byId('mask-title').textContent = words.title;
    byId('mask-hint').textContent = words.hint;
    byId('mask-cut-note').hidden = !isCut();
    byId('mask-brush').checked = true;
    cursor = { x: picture.width / 2, y: picture.height / 2 };
    announce('');
    webui.setDisabledReason(submitButton, 'saving', null);
  }

  // opener: the button that gets the focus back. startFile: an earlier marking, or null. part: the area of
  // original the image is made from. dialogWords: {title, hint, markFirst}. onClose(file) runs once the dialog has closed, with null when it was
  // cancelled. A promise, rejected when startFile cannot be read.
  function open(opener, original, startFile, part, dialogWords, onClose) {
    openSerial += 1;
    var serial = openSerial;
    return (startFile ? window.createImageBitmap(startFile) : Promise.resolve(null)).then(function (bitmap) {
      if (serial !== openSerial) {
        if (bitmap) {
          bitmap.close();
        }
        return;
      }
      openerButton = opener;
      onClosed = onClose;
      words = dialogWords;
      acceptedFile = null;
      show(original, part);
      if (bitmap) {
        takeStartMarking(bitmap);
      }
      redraw();
      showBrushSize();
      showState('');
      modal.show();
    });
  }

  webui.maskDialog = {
    open: open,
    fileOfBoxes: fileOfBoxes,
    // Also ends an open() that is still reading.
    close: function () {
      if (!picture) {
        openSerial += 1;
      }
      modal.hide();
    }
  };
})();
