/*
 * line-chart.js -- a chart of a number column and its forecast as inline SVG (webui.lineChart), as wide as its box. Used by
 * Forecast a Column; its colours are classes of webui.css. table-chart.js uses its axis, text widths and drawing at each
 * width. See docs/CLIENT.md "Forecast a Column".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var svgElement = webui.svgElement;

  var HEIGHT = 240;
  var MARGIN = { top: 10, right: 14, bottom: 30 };
  var LABEL_GAP = 6;                // between a number of the value axis and the plot
  var ROW_LABEL_GAP = 16;           // the least between two row labels
  var VALUE_STEPS = 5;              // about so many steps on the value axis
  var ROW_LABELS_MAX = 6;
  var ROUND_ROW_LABELS_MAX = 9;     // the round step can be twice as long
  var UNITS = [{ size: 1e12, letter: 'T' }, { size: 1e9, letter: 'B' }, { size: 1e6, letter: 'M' }, { size: 1e3, letter: 'K' }];
  // From here on numbers are written as 2e+29, and below as 2e-8.
  var EXPONENT_FROM = 1e15;
  var EXPONENT_BELOW = 1e-6;
  // A smaller part of the largest number is not told apart on the axis.
  var LEAST_SPAN_PART = 1e-10;

  // The smallest of 1, 2 and 5 times a power of ten that is not below least.
  function roundStep(least) {
    var power = Math.pow(10, Math.floor(Math.log10(least)));
    return [1, 2, 5, 10].find(function (factor) { return factor * power >= least * (1 - 1e-9); }) * power;
  }

  // The digits after the decimal mark that a multiple of step needs.
  function decimalsOf(step) {
    return Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  }

  // Round numbers around all of values: {numbers, textOf(number)}, with mark as the decimal mark.
  function valueAxis(values, mark) {
    var lowest = values.reduce(function (least, value) { return Math.min(least, value); });
    var highest = values.reduce(function (most, value) { return Math.max(most, value); });
    var largest = Math.max(Math.abs(lowest), Math.abs(highest));
    var leastSpan = largest * LEAST_SPAN_PART;
    if (highest - lowest <= leastSpan) {
      var padding = highest === lowest ? largest / 10 || 1 : leastSpan;
      lowest -= padding;
      highest += padding;
    }
    var step = roundStep((highest - lowest) / VALUE_STEPS);
    var firstCount = Math.floor(lowest / step + 1e-9);
    var lastCount = Math.ceil(highest / step - 1e-9);
    var numbers = Array.from({ length: lastCount - firstCount + 1 }, function (unused, place) { return (firstCount + place) * step; });
    var unit = largest < 10000 ? undefined : UNITS.find(function (candidate) { return largest >= candidate.size; });
    if (!unit || decimalsOf(step / unit.size) > 2) {
      unit = { size: 1, letter: '' };
    }
    return {
      numbers: numbers,
      textOf: function (number) {
        var text = number === 0 ? '0'
          : largest >= EXPONENT_FROM || step < EXPONENT_BELOW
            ? number.toExponential(Math.max(0, Math.round(Math.floor(Math.log10(Math.abs(number)) + 1e-9) - Math.floor(Math.log10(step) + 1e-9))))
            : (number / unit.size).toFixed(decimalsOf(step / unit.size)) + unit.letter;
        return text.replace('.', mark);
      }
    };
  }

  // The width of a text in pixels, for a text of the axes without fontStart, such as '600 16px'.
  function textMeasure(box, fontStart) {
    var context = document.createElement('canvas').getContext('2d');
    context.font = (fontStart || '12px') + ' ' + window.getComputedStyle(box).fontFamily;
    return function (text) { return context.measureText(text).width; };
  }

  // Draws data (see create) into box.
  function render(box, width, data) {
    var historyCount = data.values.length;
    var pointCount = historyCount + data.forecast.length;
    var known = data.values.filter(function (value) { return value !== null; });
    var axis = valueAxis(known.concat(data.forecast, data.low, data.high), data.mark);
    var textWidth = textMeasure(box);
    var left = Math.ceil(Math.max.apply(null, axis.numbers.map(function (number) { return textWidth(axis.textOf(number)); }))) + LABEL_GAP + 2;
    var bottom = HEIGHT - MARGIN.bottom;
    var rowWidth = (width - left - MARGIN.right) / (pointCount - 1);
    var lowest = axis.numbers[0];
    var span = axis.numbers[axis.numbers.length - 1] - lowest;

    function xOf(pointPos) {
      return left + pointPos * rowWidth;
    }
    function yOf(value) {
      return bottom - (value - lowest) / span * (bottom - MARGIN.top);
    }
    function pointText(pointPos, value) {
      return xOf(pointPos).toFixed(1) + ',' + yOf(value).toFixed(1);
    }
    // The edge of the range; half a row more on both sides shows the range of a single row too.
    function rangeEdge(values) {
      return [pointText(historyCount - 0.5, values[0])].concat(values.map(function (value, step) {
        return pointText(historyCount + step, value);
      }), pointText(pointCount - 0.5, values[values.length - 1]));
    }

    var svg = svgElement('svg', { viewBox: '0 0 ' + width + ' ' + HEIGHT, width: width, height: HEIGHT, role: 'img', 'aria-label': data.label });
    function append(name, attributes, text) {
      svg.appendChild(svgElement(name, attributes, text));
    }

    axis.numbers.forEach(function (number) {
      append('line', { class: 'line-chart-grid', x1: left, x2: width - MARGIN.right, y1: yOf(number), y2: yOf(number) });
      append('text', { class: 'line-chart-axis', x: left - LABEL_GAP, y: yOf(number) + 4, 'text-anchor': 'end' }, axis.textOf(number));
    });

    // Row labels at equal steps, only where the widest one stays inside the chart; row numbers are round.
    var labelWidth = Math.max.apply(null, data.rowLabels.map(textWidth));
    var firstPos = Math.max(0, Math.ceil((labelWidth / 2 - left) / rowWidth));
    var lastPos = pointCount - 1 - Math.max(0, Math.ceil((labelWidth / 2 - MARGIN.right) / rowWidth));
    var rowStep = Math.max(1, Math.ceil((labelWidth + ROW_LABEL_GAP) / rowWidth), Math.ceil((lastPos - firstPos) /
      ((data.firstRowNumber ? ROUND_ROW_LABELS_MAX : ROW_LABELS_MAX) - 1)));
    if (data.firstRowNumber) {
      rowStep = roundStep(rowStep);
      firstPos += (rowStep - (data.firstRowNumber + firstPos) % rowStep) % rowStep;
    }
    for (var labelPos = firstPos; labelPos <= lastPos; labelPos += rowStep) {
      append('text', { class: 'line-chart-axis', x: xOf(labelPos), y: HEIGHT - 10, 'text-anchor': 'middle' }, data.rowLabels[labelPos]);
    }

    append('polygon', { class: 'line-chart-range', points: rangeEdge(data.low).concat(rangeEdge(data.high).reverse()).join(' ') });
    append('line', { class: 'line-chart-start', x1: xOf(historyCount - 1), x2: xOf(historyCount - 1), y1: MARGIN.top, y2: bottom });
    // Each run of numbers is a line of its own; a single number is a dot.
    function isKnown(rowPos) {
      return rowPos >= 0 && rowPos < historyCount && data.values[rowPos] !== null;
    }
    append('path', { class: 'line-chart-line', d: data.values.map(function (value, rowPos) {
      return value === null ? '' : (isKnown(rowPos - 1) ? 'L' : 'M') + pointText(rowPos, value);
    }).join('') });
    data.values.forEach(function (value, rowPos) {
      if (value !== null && !isKnown(rowPos - 1) && !isKnown(rowPos + 1)) {
        append('circle', { class: 'line-chart-dot', cx: xOf(rowPos), cy: yOf(value), r: 3 });
      }
    });
    // The forecast starts at the last number of the history, so the lines meet.
    var lastValue = data.values[historyCount - 1];
    append('polyline', { class: 'line-chart-line', 'data-series': 'forecast', points: (lastValue === null ? []
      : [pointText(historyCount - 1, lastValue)]).concat(data.forecast.map(function (value, step) {
      return pointText(historyCount + step, value);
    })).join(' ') });
    append('circle', { class: 'line-chart-dot', 'data-series': 'forecast', cx: xOf(pointCount - 1),
      cy: yOf(data.forecast[data.forecast.length - 1]), r: 4 });
    box.replaceChildren(svg);
  }

  // draw(data) calls drawInto(box, width, data), and again when the width of box changes, also from hidden to shown.
  function drawAtEachWidth(box, drawInto) {
    var data = null;
    var drawnWidth = 0;

    function redraw() {
      var width = Math.floor(box.clientWidth);
      if (data && width && width !== drawnWidth) {
        drawnWidth = width;
        drawInto(box, width, data);
      }
    }

    new ResizeObserver(redraw).observe(box);
    return {
      draw: function (newData) {
        data = newData;
        drawnWidth = 0;
        box.replaceChildren();
        redraw();
      }
    };
  }

  // The chart in box. draw(data) shows data: {values (null: missing), forecast, low, high, rowLabels of values and forecast,
  // firstRowNumber when they are row numbers, mark, label for a screen reader}.
  function create(box) {
    return drawAtEachWidth(box, render);
  }

  webui.lineChart = { create: create, drawAtEachWidth: drawAtEachWidth, valueAxis: valueAxis, roundStep: roundStep, textMeasure: textMeasure };
})();
