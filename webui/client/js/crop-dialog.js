/*
 * crop-dialog.js -- the dialog "Crop the image", one for all picture choices
 * (image-choice.js): an area of the picture, moved and sized with the mouse or a
 * finger, or entered in pixels. See docs/CLIENT.md "Picture choice".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var element = byId('crop-dialog');
  var frame = byId('crop-frame');
  var areaElement = byId('crop-area');
  var submitButton = byId('crop-submit');
  var boxes = { left: byId('crop-left'), top: byId('crop-top'), width: byId('crop-width'), height: byId('crop-height') };
  var openerButton = null;
  var onClosed = null;
  var picture = null;           // {width, height, previewUrl}, upright and in full size
  var area = null;              // {left, top, width, height} in whole pixels of the picture, always inside it
  var acceptedArea = null;
  var drag = null;              // {pointerId, edges, startArea, startX, startY} while the area is dragged

  var modal = webui.imageChoice.createPictureModal(element, function () {
    return openerButton;
  });

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function showArea() {
    frame.style.setProperty('--crop-left', area.left / picture.width * 100 + '%');
    frame.style.setProperty('--crop-top', area.top / picture.height * 100 + '%');
    frame.style.setProperty('--crop-width', area.width / picture.width * 100 + '%');
    frame.style.setProperty('--crop-height', area.height / picture.height * 100 + '%');
  }

  // Shows the result's size and why Crop waits; wrongBox is the box that problem is about, null without one.
  function showState(problem, wrongBox) {
    var isWhole = area.width === picture.width && area.height === picture.height;
    Object.keys(boxes).forEach(function (name) {
      boxes[name].setAttribute('aria-invalid', String(boxes[name] === wrongBox));
      boxes[name].classList.toggle('is-invalid', boxes[name] === wrongBox);
    });
    webui.setTextIfChanged(byId('crop-result'),
      problem ? '' : 'Result: ' + webui.imageChoice.sizeText(area.width, area.height));
    webui.setDisabledReason(submitButton, 'area', problem || (isWhole ? 'Choose a smaller area.' : null));
  }

  function setArea(newArea) {
    area = newArea;
    Object.keys(boxes).forEach(function (name) {
      boxes[name].value = area[name];
    });
    showArea();
    showState('', null);
  }

  // The area of the boxes shows once all four fit; until then the last one stays with the reason.
  function takeBoxes() {
    var entered = {};
    var problem = '';
    var wrongBox = null;
    function check(name, label, min, max, maxText) {
      var value = boxes[name].value === '' ? NaN : Number(boxes[name].value);
      entered[name] = value;
      if (problem === '' && !(Number.isInteger(value) && value >= min && value <= max)) {
        problem = Number.isInteger(value) && value > max && maxText ? maxText
          : label + ' must be a whole number from ' + min + ' to ' + max + '.';
        wrongBox = boxes[name];
      }
    }
    check('left', 'Left', 0, picture.width - 1);
    check('top', 'Top', 0, picture.height - 1);
    check('width', 'Width', 1, picture.width - (entered.left || 0),
      entered.left > 0 ? 'Width can be at most ' + (picture.width - entered.left) + ' with this Left.' : '');
    check('height', 'Height', 1, picture.height - (entered.top || 0),
      entered.top > 0 ? 'Height can be at most ' + (picture.height - entered.top) + ' with this Top.' : '');
    if (problem === '') {
      area = entered;
      showArea();
    }
    showState(problem, wrongBox);
  }

  // ------------------------------------------------------------ dragging

  // The pointer's place in picture pixels, measured against the frame as it is now.
  function pointerPlace(event) {
    var box = frame.getBoundingClientRect();
    return { x: (event.clientX - box.left) / box.width * picture.width,
      y: (event.clientY - box.top) / box.height * picture.height };
  }

  // One axis {start, size} moved by offset: the whole area without an edge, else the named edge.
  function draggedAxis(start, size, offset, isStartEdge, isEndEdge, sizeMax) {
    var end = start + size;
    if (isStartEdge) {
      start = clamp(Math.round(start + offset), 0, end - 1);
    } else if (isEndEdge) {
      end = clamp(Math.round(end + offset), start + 1, sizeMax);
    } else {
      start = clamp(Math.round(start + offset), 0, sizeMax - size);
      end = start + size;
    }
    return { start: start, size: end - start };
  }

  areaElement.addEventListener('pointerdown', function (event) {
    if (drag || event.button !== 0) {
      return;
    }
    var place = pointerPlace(event);
    drag = { pointerId: event.pointerId, edges: (event.target.getAttribute('data-crop-edges') || '').split(' '),
      startArea: area, startX: place.x, startY: place.y };
    // On the pressed handle, so that its cursor stays during the drag.
    event.target.setPointerCapture(event.pointerId);
  });

  areaElement.addEventListener('pointermove', function (event) {
    if (!drag || event.pointerId !== drag.pointerId) {
      return;
    }
    var place = pointerPlace(event);
    var edges = drag.edges;
    var isMove = edges[0] === '';
    var isHorizontal = isMove || edges.indexOf('left') >= 0 || edges.indexOf('right') >= 0;
    var isVertical = isMove || edges.indexOf('top') >= 0 || edges.indexOf('bottom') >= 0;
    var start = drag.startArea;
    var across = draggedAxis(start.left, start.width, isHorizontal ? place.x - drag.startX : 0,
      edges.indexOf('left') >= 0, edges.indexOf('right') >= 0, picture.width);
    var down = draggedAxis(start.top, start.height, isVertical ? place.y - drag.startY : 0,
      edges.indexOf('top') >= 0, edges.indexOf('bottom') >= 0, picture.height);
    setArea({ left: across.start, top: down.start, width: across.size, height: down.size });
  });

  // Also after pointerup and pointercancel, which release the capture.
  areaElement.addEventListener('lostpointercapture', function () {
    drag = null;
  });

  // ------------------------------------------------------------ open and close

  Object.keys(boxes).forEach(function (name) {
    boxes[name].addEventListener('input', takeBoxes);
  });

  byId('crop-form').addEventListener('submit', function (event) {
    event.preventDefault();
    if (!submitButton.disabled) {
      acceptedArea = area;
      modal.hide();
    }
  });

  // After the listener of createPictureModal: the focus is back on the opener.
  element.addEventListener('hidden.bs.modal', function () {
    drag = null;
    byId('crop-image').removeAttribute('src');
    onClosed(acceptedArea);
  });

  // opener: the button that gets the focus back. startArea null: the whole picture.
  // onClose(area) runs once the dialog has closed, with null when it was cancelled.
  function open(opener, original, startArea, onClose) {
    openerButton = opener;
    onClosed = onClose;
    picture = original;
    acceptedArea = null;
    byId('crop-image').src = picture.previewUrl;
    frame.style.setProperty('--crop-ratio', picture.width / picture.height);
    boxes.left.max = picture.width - 1;
    boxes.top.max = picture.height - 1;
    boxes.width.max = picture.width;
    boxes.height.max = picture.height;
    setArea(startArea || { left: 0, top: 0, width: picture.width, height: picture.height });
    modal.show();
  }

  webui.cropDialog = {
    open: open,
    close: function () {
      modal.hide();
    }
  };
})();
