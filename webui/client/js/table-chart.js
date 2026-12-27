/*
 * table-chart.js -- the chart of a table as inline SVG (webui.tableChart): bars, horizontal bars, lines or points for up to four
 * columns, as wide as its box, with its title and legend inside the svg, and the same chart as a picture to save.
 * Used by Chart from a Table; its colours are classes of webui.css. See docs/CLIENT.md "Chart from a Table".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var svgElement = webui.svgElement;
  var lineChart = webui.lineChart;
  var excerpt = webui.taskScreen.excerpt;

  var PLOT_HEIGHT = 300;
  var EDGE = 2;                     // free at the edges of the chart
  var LABEL_GAP = 6;                // between a text and the plot
  var AXIS_TEXT_HEIGHT = 24;        // of a line of texts below the plot
  var VALUE_LABEL_HEIGHT = 18;      // of a number above or below a bar
  var ROW_LABEL_GAP = 16;           // the least between two labels beside each other
  var MAX_LABEL_WIDTH = 130;
  var LABEL_PART = 0.35;            // of the width of the chart, for the labels beside horizontal bars
  var MAX_TILTED_ROWS = 60;         // more labels are left out instead of tilted
  var TILTED_LABEL_WIDTH = 17;      // along the axis, that one tilted label needs
  var TILTED_EDGE = 6;              // the height of a tilted text reaches so far to the left
  var TILT = Math.SQRT1_2;          // 45 degrees
  var ORDERED_LABELS_MAX = 9;
  var MAX_MEASURED_CHARS = 120;     // no longer text fits anywhere
  var TITLE_LINE_HEIGHT = 22;
  var MAX_TITLE_LINES = 3;
  var LEGEND_LINE_HEIGHT = 22;
  var LEGEND_KEY_WIDTH = 28;
  var LEGEND_GAP = 20;
  var MAX_BAR_WIDTH = 24;
  var BAR_GAP = 2;
  var BAR_CORNER = 4;
  var BARS_PART = 0.8;              // of the room of a row, the rest is free
  var MIN_ROW_HEIGHT = 24;          // of a row of horizontal bars
  var MIN_BAR_HEIGHT = 9;
  var TALL_PLOT = 600;              // from this height on the numbers stand above horizontal bars too
  var DENSE_ROOM = 6;               // points nearer to each other are smaller and have no edge
  var POINT_ROOM = 14;              // a line has a shape at each point from this distance on
  var MAX_TIP_CHARS = 200;
  var SAVED_WIDTH = 960;            // of a saved picture, whatever the width of the page
  var SAVED_MARGIN = 16;
  var SHAPE_STYLES = ['fill', 'stroke', 'stroke-width', 'stroke-dasharray', 'stroke-linejoin', 'stroke-linecap'];
  var TEXT_STYLES = ['font-family', 'font-size', 'font-weight'];
  // Characters that an XML file cannot have, also half a surrogate pair.
  var NO_XML_CHARS = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\ud800-\udfff\ufffe\uffff]/gu;

  // The path of a shape with the middle x, y, another one for each series.
  var SHAPES = {
    1: function (x, y, size) { return 'M' + (x - size) + ',' + y + 'a' + size + ',' + size + ' 0 1 0 ' + 2 * size + ',0a' + size + ',' + size + ' 0 1 0 ' + -2 * size + ',0z'; },
    2: function (x, y, size) { return 'M' + (x - 0.9 * size) + ',' + (y - 0.9 * size) + 'h' + 1.8 * size + 'v' + 1.8 * size + 'h' + -1.8 * size + 'z'; },
    3: function (x, y, size) { return 'M' + x + ',' + (y - 1.2 * size) + 'l' + 1.2 * size + ',' + 2.1 * size + 'h' + -2.4 * size + 'z'; },
    4: function (x, y, size) { return 'M' + x + ',' + (y - 1.3 * size) + 'l' + 1.3 * size + ',' + 1.3 * size + 'l' + -1.3 * size + ',' + 1.3 * size + 'l' + -1.3 * size + ',' + -1.3 * size + 'z'; }
  };

  function rounded(position) {
    return Math.round(position * 10) / 10;
  }

  function largest(numbers) {
    return numbers.reduce(function (most, number) { return Math.max(most, number); }, 0);
  }

  // text, shortened with "…" to maxWidth pixels.
  function fittedText(text, maxWidth, textWidth) {
    var fitted = excerpt(text, MAX_MEASURED_CHARS);
    if (textWidth(fitted) <= maxWidth) {
      return fitted;
    }
    var characters = Array.from(fitted);
    var fittingCount = 0;
    var tooManyCount = characters.length;
    while (tooManyCount - fittingCount > 1) {
      var middle = Math.floor((fittingCount + tooManyCount) / 2);
      if (textWidth(characters.slice(0, middle).join('') + '…') <= maxWidth) {
        fittingCount = middle;
      } else {
        tooManyCount = middle;
      }
    }
    return characters.slice(0, fittingCount).join('').trimEnd() + '…';
  }

  // The lines of a title, at most MAX_TITLE_LINES; the last one is shortened.
  function titleLines(title, maxWidth, textWidth) {
    var lines = [];
    title.split(/\s+/).filter(Boolean).forEach(function (word) {
      var longer = lines.length > 0 ? lines[lines.length - 1] + ' ' + word : word;
      if (lines.length > 0 && (lines.length === MAX_TITLE_LINES || textWidth(longer) <= maxWidth)) {
        lines[lines.length - 1] = longer;
      } else {
        lines.push(word);
      }
    });
    return lines.map(function (line) { return fittedText(line, maxWidth, textWidth); });
  }

  // A bar from the zero line to its value: x, y are of its corner at the zero line, length has the sign of the direction on the
  // screen. Only the end at the value has round corners.
  function barPath(x, y, thickness, length, isHorizontal) {
    var direction = Math.sign(length);
    var corner = Math.min(BAR_CORNER, thickness / 3, Math.abs(length));
    var straight = length - direction * corner;
    // From the zero line to the value, across the bar, and back.
    return isHorizontal
      ? 'M' + x + ',' + y + 'h' + straight + 'q' + direction * corner + ',0 ' + direction * corner + ',' + corner + 'v' + (thickness - 2 * corner) +
        'q0,' + corner + ' ' + -direction * corner + ',' + corner + 'h' + -straight + 'z'
      : 'M' + x + ',' + y + 'v' + straight + 'q0,' + direction * corner + ' ' + corner + ',' + direction * corner + 'h' + (thickness - 2 * corner) +
        'q' + corner + ',0 ' + corner + ',' + -direction * corner + 'v' + -straight + 'z';
  }

  // The svg of data, {svg, rowAt(x, y), place(rowPos), the middle of a row and its size along the axis of the rows}, width pixels
  // wide. measures: {text, title, legend}, the functions that give the width of a text.
  function drawChart(data, width, measures) {
    var isHorizontal = data.kind === 'horizontal';
    var hasBars = isHorizontal || data.kind === 'bars';
    var rowCount = data.labels.length;
    var seriesCount = data.series.length;
    var known = data.series.reduce(function (all, series) {
      return all.concat(series.values.filter(function (value) { return value !== null; }));
    }, []);
    var axis = lineChart.valueAxis(hasBars ? known.concat(0) : known, data.mark);
    var axisTexts = axis.numbers.map(axis.textOf);
    var lowest = axis.numbers[0];
    var span = axis.numbers[axis.numbers.length - 1] - lowest;
    var svg = svgElement('svg', { width: width, role: 'img', 'aria-label': data.label });
    var y = EDGE;

    function append(name, attributes, text) {
      return svg.appendChild(svgElement(name, attributes, text));
    }
    function appendLine(className, x1, y1, x2, y2) {
      return append('line', { class: className, x1: rounded(x1), y1: rounded(y1), x2: rounded(x2), y2: rounded(y2) });
    }
    function appendMark(series, x, middleY, size) {
      append('path', { class: 'table-chart-mark', 'data-shape': 'point', 'data-series': series.slot, d: SHAPES[series.slot](x, middleY, size) });
    }

    titleLines(data.title, width - 2 * EDGE, measures.title).forEach(function (line) {
      append('text', { class: 'table-chart-title', x: EDGE, y: y + 15 }, line);
      y += TITLE_LINE_HEIGHT;
    });

    if (seriesCount > 1) {
      var legendX = EDGE;
      data.series.forEach(function (series) {
        var name = fittedText(series.name, Math.min(260, width - 2 * EDGE - LEGEND_KEY_WIDTH), measures.legend);
        var itemWidth = LEGEND_KEY_WIDTH + measures.legend(name);
        if (legendX > EDGE && legendX + itemWidth > width - EDGE) {
          legendX = EDGE;
          y += LEGEND_LINE_HEIGHT;
        }
        var middleY = y + LEGEND_LINE_HEIGHT / 2;
        if (hasBars) {
          append('rect', { class: 'table-chart-mark', 'data-series': series.slot, x: legendX + 8, y: middleY - 6, width: 12, height: 12, rx: 2 });
        } else {
          if (data.kind === 'line') {
            append('path', { class: 'table-chart-line', 'data-series': series.slot, d: 'M' + (legendX + 1) + ',' + middleY + 'h21' });
          }
          appendMark(series, legendX + 12, middleY, 4);
        }
        append('text', { class: 'table-chart-legend', x: legendX + LEGEND_KEY_WIDTH, y: middleY + 4.5 }, name);
        legendX += itemWidth + LEGEND_GAP;
      });
      y += LEGEND_LINE_HEIGHT;
    }
    y += 14;

    // The numbers at the ends of the bars: of one series, and all or none.
    var valueWidth = hasBars && seriesCount === 1 ? largest(data.series[0].texts.map(function (text, rowPos) {
      return data.series[0].values[rowPos] === null ? 0 : measures.text(excerpt(text, MAX_MEASURED_CHARS));
    })) : Infinity;
    var isAnyNegative = known.some(function (value) { return value < 0; });
    var labelWidths = data.labels.map(function (label) { return measures.text(fittedText(label, MAX_LABEL_WIDTH, measures.text)); });
    var plot = isHorizontal ? horizontalPlot(y) : uprightPlot(y);
    var rowRoom = (isHorizontal ? plot.bottom - plot.top : plot.right - plot.left) / rowCount;

    function horizontalPlot(top) {
      var hasValues = (isAnyNegative ? 2 : 1) * valueWidth <= 0.2 * width;
      var labelWidth = largest(data.labels.map(function (label) { return measures.text(fittedText(label, LABEL_PART * width, measures.text)); }));
      var rowHeight = Math.max(MIN_ROW_HEIGHT, (seriesCount * (MIN_BAR_HEIGHT + BAR_GAP)) / BARS_PART);
      var isTall = rowCount * rowHeight >= TALL_PLOT;
      var plotTop = top + (isTall ? AXIS_TEXT_HEIGHT - LABEL_GAP : 0);
      return {
        left: EDGE + labelWidth + LABEL_GAP + (hasValues && isAnyNegative ? valueWidth + 2 * LABEL_GAP : 0),
        right: width - EDGE - Math.max(hasValues ? valueWidth + LABEL_GAP : 0, measures.text(axisTexts[axisTexts.length - 1]) / 2),
        top: plotTop, bottom: plotTop + rowCount * rowHeight,
        labelWidth: labelWidth, isTall: isTall, hasValues: hasValues
      };
    }

    // The labels below stand beside each other, all of them or at equal steps, or are tilted.
    function uprightPlot(top) {
      var axisWidth = largest(axisTexts.map(measures.text)) + LABEL_GAP + EDGE;
      var room = (width - axisWidth - EDGE) / rowCount;
      var labelWidth = largest(labelWidths);
      var isTilted = labelWidth + LABEL_GAP > room && rowCount <= MAX_TILTED_ROWS && !(data.areLabelsOrdered && !hasBars);
      var maxTiltedWidth = Math.min(MAX_LABEL_WIDTH, 0.28 * width);
      var tiltedWidth = Math.min(labelWidth, maxTiltedWidth);
      var hasValues = valueWidth + LABEL_GAP <= room;
      var valueHeight = hasValues ? VALUE_LABEL_HEIGHT : 0;
      var plotTop = top + valueHeight;
      return {
        // The first tilted label reaches to the left of the middle of its row, which is half a row from the plot's edge.
        left: Math.max(axisWidth, isTilted ? (EDGE + TILTED_EDGE + tiltedWidth * TILT - (width - EDGE) / rowCount / 2) / (1 - 0.5 / rowCount) : 0),
        right: width - EDGE,
        top: plotTop, bottom: plotTop + PLOT_HEIGHT, valueSpace: hasValues && isAnyNegative ? valueHeight : 0,
        isTilted: isTilted, maxTiltedWidth: maxTiltedWidth, hasValues: hasValues,
        labelHeight: isTilted ? tiltedWidth * TILT + AXIS_TEXT_HEIGHT : AXIS_TEXT_HEIGHT
      };
    }

    function middleOf(rowPos) {
      return (isHorizontal ? plot.top : plot.left) + (rowPos + 0.5) * rowRoom;
    }
    function positionOf(value) {
      var part = (value - lowest) / span;
      return isHorizontal ? plot.left + part * (plot.right - plot.left) : plot.bottom - part * (plot.bottom - plot.top);
    }

    // The value axis; of a horizontal one only the numbers that have room, always with 0.
    var numberStep = 1;
    var zeroPos = axis.numbers.indexOf(0);
    if (isHorizontal) {
      var numberRoom = (plot.right - plot.left) / (axis.numbers.length - 1);
      numberStep = Math.ceil((largest(axisTexts.map(measures.text)) + LABEL_GAP) / numberRoom);
    }
    axis.numbers.forEach(function (number, numberPos) {
      var position = positionOf(number);
      var className = hasBars && number === 0 ? 'table-chart-zero' : 'table-chart-grid';
      if (isHorizontal) {
        if ((numberPos - zeroPos) % numberStep === 0) {
          appendLine(className, position, plot.top, position, plot.bottom);
          (plot.isTall ? [plot.top - LABEL_GAP, plot.bottom + 16] : [plot.bottom + 16]).forEach(function (textY) {
            append('text', { x: rounded(position), y: rounded(textY), 'text-anchor': 'middle' }, axisTexts[numberPos]);
          });
        }
      } else {
        appendLine(className, plot.left, position, plot.right, position);
        append('text', { x: rounded(plot.left - LABEL_GAP), y: rounded(position + 4), 'text-anchor': 'end' }, axisTexts[numberPos]);
      }
    });

    drawLabels();
    data.series.forEach(hasBars ? drawBars : drawPoints);
    if (hasBars) {
      // Above the bars, so that their ends do not cover it.
      appendLine('table-chart-zero', isHorizontal ? positionOf(0) : plot.left, isHorizontal ? plot.top : positionOf(0),
        isHorizontal ? positionOf(0) : plot.right, isHorizontal ? plot.bottom : positionOf(0));
    }
    var height = Math.ceil(isHorizontal ? plot.bottom + AXIS_TEXT_HEIGHT : plot.bottom + plot.valueSpace + plot.labelHeight);
    svg.setAttribute('height', height);
    svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);

    function drawLabels() {
      if (isHorizontal) {
        data.labels.forEach(function (label, rowPos) {
          append('text', { x: rounded(EDGE + plot.labelWidth), y: rounded(middleOf(rowPos) + 4), 'text-anchor': 'end' },
            fittedText(label, LABEL_PART * width, measures.text));
        });
        return;
      }
      var labelTop = plot.bottom + plot.valueSpace;
      if (plot.isTilted) {
        for (var tiltedPos = 0; tiltedPos < rowCount; tiltedPos += Math.ceil(TILTED_LABEL_WIDTH / rowRoom)) {
          var x = rounded(middleOf(tiltedPos) + 4);
          append('text', { x: x, y: rounded(labelTop + 12), 'text-anchor': 'end', transform: 'rotate(-45 ' + x + ' ' + rounded(labelTop + 12) + ')' },
            fittedText(data.labels[tiltedPos], plot.maxTiltedWidth, measures.text));
        }
        return;
      }
      var labelStep = largest(labelWidths) + LABEL_GAP <= rowRoom ? 1
        : Math.max(Math.ceil((largest(labelWidths) + ROW_LABEL_GAP) / rowRoom), Math.ceil(rowCount / ORDERED_LABELS_MAX));
      var firstLabelPos = 0;
      if (data.firstRowNumber) {
        labelStep = lineChart.roundStep(labelStep);
        firstLabelPos = (labelStep - data.firstRowNumber % labelStep) % labelStep;
      }
      for (var labelPos = firstLabelPos; labelPos < rowCount; labelPos += labelStep) {
        // The first and the last label stay inside the chart.
        var half = labelWidths[labelPos] / 2;
        append('text', { x: rounded(Math.max(EDGE + half, Math.min(width - EDGE - half, middleOf(labelPos)))), y: rounded(labelTop + 17),
          'text-anchor': 'middle' }, fittedText(data.labels[labelPos], MAX_LABEL_WIDTH, measures.text));
      }
    }

    function drawBars(series, seriesPos) {
      var gap = rowRoom * BARS_PART / seriesCount >= 4 * BAR_GAP ? BAR_GAP : 0;
      var thickness = Math.min(MAX_BAR_WIDTH, rowRoom * BARS_PART / seriesCount - gap);
      var groupWidth = seriesCount * (thickness + gap) - gap;
      var zero = positionOf(0);
      var path = '';
      series.values.forEach(function (value, rowPos) {
        if (value === null) {
          return;
        }
        var start = middleOf(rowPos) - groupWidth / 2 + seriesPos * (thickness + gap);
        var end = positionOf(value);
        if (value !== 0) {
          path += isHorizontal ? barPath(rounded(zero), rounded(start), thickness, end - zero, true)
            : barPath(rounded(start), rounded(zero), thickness, end - zero, false);
        }
        if (plot.hasValues) {
          append('text', Object.assign({ class: 'table-chart-value' }, isHorizontal
            ? { x: rounded(end + (value < 0 ? -LABEL_GAP : LABEL_GAP)), y: rounded(middleOf(rowPos) + 4), 'text-anchor': value < 0 ? 'end' : 'start' }
            : { x: rounded(middleOf(rowPos)), y: rounded(value < 0 ? end + 14 : end - LABEL_GAP), 'text-anchor': 'middle' }), series.texts[rowPos]);
        }
      });
      append('path', { class: 'table-chart-mark', 'data-series': series.slot, d: path });
    }

    function drawPoints(series) {
      function isKnown(rowPos) {
        return rowPos >= 0 && rowPos < rowCount && series.values[rowPos] !== null;
      }
      function pointText(rowPos) {
        return rounded(middleOf(rowPos)) + ',' + rounded(positionOf(series.values[rowPos]));
      }
      var isLine = data.kind === 'line';
      if (isLine) {
        append('path', { class: 'table-chart-line', 'data-density': rowRoom < 2 ? 'dense' : 'open', 'data-series': series.slot, d: series.values.map(function (value, rowPos) {
          return value === null ? '' : (isKnown(rowPos - 1) ? 'L' : 'M') + pointText(rowPos);
        }).join('') });
      }
      // A number between two gaps has no line, so it always shows as a point.
      var size = isLine || rowRoom >= DENSE_ROOM ? 4 : rowRoom >= 1.5 ? 3 : 2;
      append('path', { class: 'table-chart-mark', 'data-shape': size === 4 ? 'point' : 'small-point', 'data-series': series.slot, d: series.values.map(function (value, rowPos) {
        return value === null || (isLine && rowRoom < POINT_ROOM && (isKnown(rowPos - 1) || isKnown(rowPos + 1))) ? ''
          : SHAPES[series.slot](rounded(middleOf(rowPos)), rounded(positionOf(value)), size);
      }).join('') });
    }

    // Shows which row the pointer or the keyboard is at; behind the marks. rowPos null: none.
    var pointed = svg.insertBefore(hasBars ? svgElement('rect', { class: 'table-chart-pointed' }) : svgElement('line', { class: 'table-chart-pointed' }),
      svg.firstChild);
    function point(rowPos) {
      pointed.setAttribute('visibility', rowPos === null ? 'hidden' : 'visible');
      if (rowPos === null) {
        return;
      }
      var middle = middleOf(rowPos);
      var attributes = isHorizontal ? { x: 0, y: middle - rowRoom / 2, width: width, height: rowRoom }
        : hasBars ? { x: middle - rowRoom / 2, y: plot.top, width: rowRoom, height: plot.bottom - plot.top }
          : { x1: middle, x2: middle, y1: plot.top, y2: plot.bottom };
      Object.keys(attributes).forEach(function (name) { pointed.setAttribute(name, attributes[name]); });
    }
    point(null);

    return {
      svg: svg,
      point: point,
      middleOf: middleOf,
      isHorizontal: isHorizontal,
      // The row at a place of the svg, null outside the rows and their labels.
      rowAt: function (x, pointerY) {
        var rowPos = Math.floor(((isHorizontal ? pointerY - plot.top : x - plot.left)) / rowRoom);
        return pointerY < plot.top || rowPos < 0 || rowPos >= rowCount ? null : rowPos;
      },
      plotTop: plot.top
    };
  }

  function measuresIn(box) {
    return { text: lineChart.textMeasure(box), title: lineChart.textMeasure(box, '600 16px'), legend: lineChart.textMeasure(box, '13px') };
  }

  // Writes the style that webui.css gives to an element of a chart on the element itself, in words that office programs know too:
  // no rgba(), no px, and an edge behind the fill is an element of its own in place of paint-order.
  function writeStyle(element) {
    var style = window.getComputedStyle(element);
    var isEdgeBehind = style.stroke !== 'none' && style.getPropertyValue('paint-order').indexOf('stroke') === 0;
    (element.tagName === 'text' ? SHAPE_STYLES.concat(TEXT_STYLES) : SHAPE_STYLES).forEach(function (name) {
      var value = style.getPropertyValue(name);
      if (/^rgba\(/.test(value)) {
        // As it looks on white.
        var parts = value.match(/[\d.]+/g).map(Number);
        value = 'rgb(' + parts.slice(0, 3).map(function (part) { return Math.round(255 + (part - 255) * parts[3]); }).join(', ') + ')';
      }
      element.setAttribute(name, name === 'font-family' ? value : value.replace(/px/g, ''));
    });
    ['class', 'data-series', 'data-shape', 'data-density'].forEach(function (name) { element.removeAttribute(name); });
    if (isEdgeBehind) {
      var edge = element.cloneNode(true);
      edge.setAttribute('fill', 'none');
      element.setAttribute('stroke', 'none');
      element.before(edge);
    }
  }

  // The chart of data as a picture that needs no style sheet, in the light theme on white: {width, height, svgText(scale)}.
  function savedPicture(data) {
    // In the page only while this runs, for the styles, so it never shows.
    var box = webui.csvTable.newElement('div', 'table-chart', '');
    box.setAttribute('data-bs-theme', 'light');
    document.body.append(box);
    try {
      var svg = drawChart(data, SAVED_WIDTH - 2 * SAVED_MARGIN, measuresIn(box)).svg;
      var height = Number(svg.getAttribute('height')) + 2 * SAVED_MARGIN;
      svg.querySelector('.table-chart-pointed').remove();
      box.append(svg);
      Array.from(svg.children).forEach(writeStyle);
      svg.setAttribute('viewBox', [-SAVED_MARGIN, -SAVED_MARGIN, SAVED_WIDTH, height].join(' '));
      svg.prepend(svgElement('rect', { x: -SAVED_MARGIN, y: -SAVED_MARGIN, width: SAVED_WIDTH, height: height, fill: '#ffffff' }));
      return {
        width: SAVED_WIDTH,
        height: height,
        svgText: function (scale) {
          svg.setAttribute('width', scale * SAVED_WIDTH);
          svg.setAttribute('height', scale * height);
          return new window.XMLSerializer().serializeToString(svg).replace(NO_XML_CHARS, '');
        }
      };
    } finally {
      box.remove();
    }
  }

  // The chart in frame, an element of class table-chart. draw(data) shows data: {kind ('bars', 'horizontal', 'line' or 'points'),
  // title, labels of the rows, areLabelsOrdered (dates or numbers, so some can be left out), firstRowNumber when they are row numbers, series [{slot, its colour and
  // shape, 1 to 4, name, values (null: missing), texts, the numbers as written}], mark, label for a screen reader}. The pointer
  // and the arrow keys show the numbers of a row. savedPicture() is the same chart to save.
  function create(frame) {
    var box = document.createElement('div');
    var tip = webui.csvTable.newElement('div', 'table-chart-tip', '');
    var data = null;
    var chart = null;
    var pointedRow = null;

    function rowTexts(rowPos) {
      return data.series.map(function (series) {
        return { slot: series.slot, name: series.name, value: series.values[rowPos] === null ? '–' : series.texts[rowPos] };
      });
    }

    function pointAt(rowPos) {
      if (rowPos === pointedRow || !chart) {
        return;
      }
      pointedRow = rowPos;
      chart.point(rowPos);
      tip.hidden = rowPos === null;
      if (rowPos === null) {
        return;
      }
      tip.replaceChildren(webui.csvTable.newElement('div', 'table-chart-tip-label', excerpt(data.labels[rowPos], MAX_TIP_CHARS)));
      rowTexts(rowPos).forEach(function (text) {
        var line = webui.csvTable.newElement('div', 'table-chart-tip-row', '');
        line.setAttribute('data-series', text.slot);
        line.append(webui.csvTable.newElement('strong', '', excerpt(text.value, MAX_TIP_CHARS)),
          webui.csvTable.newElement('span', 'table-chart-tip-name', excerpt(text.name, 80)));
        tip.append(line);
      });
      placeTip(chart.middleOf(rowPos));
    }

    // Beside the row, on the side with more room; below or above a horizontal bar.
    function placeTip(middle) {
      if (chart.isHorizontal) {
        var isBelow = middle + 16 + tip.offsetHeight <= box.clientHeight;
        tip.style.top = (isBelow ? middle + 16 : middle - 16 - tip.offsetHeight) + 'px';
        tip.style.left = Math.max(0, (box.clientWidth - tip.offsetWidth) / 2) + 'px';
      } else {
        var left = middle < box.clientWidth / 2 ? middle + 12 : middle - 12 - tip.offsetWidth;
        tip.style.top = chart.plotTop + 'px';
        tip.style.left = Math.max(0, Math.min(box.clientWidth - tip.offsetWidth, left)) + 'px';
      }
    }

    var drawing = lineChart.drawAtEachWidth(box, function (unused, width, newData) {
      pointAt(null);
      chart = drawChart(newData, width, measuresIn(box));
      box.replaceChildren(chart.svg);
    });

    function onPointer(event) {
      var place = box.getBoundingClientRect();
      pointAt(chart && chart.rowAt(event.clientX - place.left, event.clientY - place.top));
    }

    function onKey(event) {
      var lastRow = data.labels.length - 1;
      var step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
      var rowPos = event.key === 'Home' ? 0 : event.key === 'End' ? lastRow
        : !step ? null : pointedRow === null ? (step > 0 ? 0 : lastRow) : Math.max(0, Math.min(lastRow, pointedRow + step));
      if (event.key === 'Escape') {
        pointAt(null);
      } else if (rowPos !== null && !event.ctrlKey && !event.altKey && !event.metaKey) {
        event.preventDefault();
        pointAt(rowPos);
        webui.announce(excerpt(data.labels[rowPos], MAX_TIP_CHARS) + ': ' + rowTexts(rowPos).map(function (text) {
          return text.name + ' ' + text.value;
        }).join(', ') + '.');
      }
    }

    tip.hidden = true;
    tip.setAttribute('aria-hidden', 'true');
    frame.append(box, tip);
    box.addEventListener('pointermove', onPointer);
    box.addEventListener('pointerdown', onPointer);
    box.addEventListener('pointerleave', function () { pointAt(null); });
    frame.addEventListener('keydown', onKey);
    frame.addEventListener('blur', function () { pointAt(null); });
    return {
      draw: function (newData) {
        pointAt(null);
        data = newData;
        drawing.draw(newData);
      },
      savedPicture: function () { return savedPicture(data); }
    };
  }

  webui.tableChart = { create: create };
})();
