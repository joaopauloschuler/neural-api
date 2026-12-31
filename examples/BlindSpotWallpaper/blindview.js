// Shows an eye with a hole and what a network reports of it: blindView.show(element, data) is the only entry.
// data is what BlindSpotWallpaper.lpr writes. The walls, the doll, the hole and the network follow blindspot.pas.
var blindView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var KINDS = ['plain', 'stripes', 'checks', 'dots'], BUTTON_KINDS = [1, 2, 3];
  var SKIN = [1, 0.56, 0.21], COAT = [0.62, -0.62, -0.5], TRIM = [0.95, 0.85, 0.55], HAT = [0.5, -0.75, -0.3];
  var RADIUS = 11, HEAD_LOW = 6;                  // of the head; how far its middle is below that of the hole when it rests there
  var OWN_RADIUS = 7, OWN_LOW = 2;                // the same for the visitor's eye: small enough to fit into the hole of most people
  var SLICE = 8, LONG_SLICE = 40;                 // milliseconds that the network works before the page may move again: at the visitor's hand, otherwise
  var FINE = 2;                                   // so many places in a pixel, across and down, give its colour
  var FIRST_WALLS = [
    { kind: 1, a: [0.3, 0.8, 0.9], b: [-0.1, -0.3, 0.6], period: 16, share: 0.5, angle: 0, u: 0.5, v: 0 },
    { kind: 2, a: [0.75, 0.9, 0.55], b: [-0.6, 0.15, -0.1], period: 11, share: 0.5, angle: 0, u: 0.2, v: 0.4 },
    { kind: 3, a: [-0.45, -0.5, 0.2], b: [0.95, 0.7, -0.3], period: 15, share: 0.3, angle: Math.PI / 4, u: 0.1, v: 0.3 }];
  var WALK = 3.2, REST = 5, PAUSE = 1;            // seconds on the way to the hole, in the hole, and back at the start
  var WALK_FROM = 34;
  var CLOSE = 2;                                  // pixels: the report still fits when the doll has moved no farther than this

  // ---- the world ----

  // A picture holds red, green and blue from -1 to 1 for each pixel, one row after the other.
  function makePicture(width, height) { return { width: width, height: height, values: new Float32Array(width * height * 3) }; }

  // Mean difference of the colours at pixel p, from 0 to 2.
  function difference(one, other, p) {
    return (Math.abs(one[p] - other[p]) + Math.abs(one[p + 1] - other[p + 1]) + Math.abs(one[p + 2] - other[p + 2])) / 3;
  }

  function paintWall(wall, picture) {
    var ONE = 65536, cx = Math.cos(wall.angle) / wall.period * ONE, cy = Math.sin(wall.angle) / wall.period * ONE;
    var du = Math.round(cx / FINE), dv = -Math.round(cy / FINE), share = Math.round(wall.share * ONE), hits = new Int32Array(picture.width), at = 0;
    var x, y, s, n, c, u, v, du2, dv2, part;
    for (y = 0; y < picture.height; y++) {
      hits.fill(0);
      for (s = 0; s < FINE && wall.kind; s++) {
        u = Math.round(0.5 / FINE * cx + (y + (s + 0.5) / FINE) * cy + (wall.u + 64) * ONE);
        v = Math.round((y + (s + 0.5) / FINE) * cx - 0.5 / FINE * cy + (wall.v + 64) * ONE);
        for (x = 0; x < picture.width; x++) {
          for (n = 0; n < FINE; n++, u += du, v += dv) {
            if (wall.kind === 1) hits[x] += (u & (ONE - 1)) < share;
            else if (wall.kind === 2) hits[x] += (u ^ v) >> 16 & 1;
            else {
              du2 = (u & (ONE - 1)) / ONE - 0.5;
              dv2 = (v & (ONE - 1)) / ONE - 0.5;
              hits[x] += du2 * du2 + dv2 * dv2 < wall.share * wall.share;
            }
          }
        }
      }
      for (x = 0; x < picture.width; x++) {
        part = hits[x] / (FINE * FINE);
        for (c = 0; c < 3; c++) picture.values[at++] = wall.a[c] + part * (wall.b[c] - wall.a[c]);
      }
    }
  }

  // shape: { x, y, rx, ry, colour, isBox }
  function paintShape(shape, picture) {
    var reach = 1.5 * Math.max(shape.rx, shape.ry) + 1, x, y, sx, sy, u, v, hits, c, p;
    for (y = Math.max(0, Math.floor(shape.y - reach)); y <= Math.min(picture.height - 1, Math.ceil(shape.y + reach)); y++) {
      for (x = Math.max(0, Math.floor(shape.x - reach)); x <= Math.min(picture.width - 1, Math.ceil(shape.x + reach)); x++) {
        hits = 0;
        for (sy = 0; sy < FINE; sy++) for (sx = 0; sx < FINE; sx++) {
          u = (x + (sx + 0.5) / FINE - shape.x) / shape.rx;
          v = (y + (sy + 0.5) / FINE - shape.y) / shape.ry;
          hits += shape.isBox ? Math.abs(u) < 1 && Math.abs(v) < 1 : u * u + v * v < 1;
        }
        if (!hits) continue;
        p = (y * picture.width + x) * 3;
        for (c = 0; c < 3; c++) picture.values[p + c] += hits / (FINE * FINE) * (shape.colour[c] - picture.values[p + c]);
      }
    }
  }

  // The doll of the program, with colours of its own, a smile and the brim of a hat. x, y: the middle of the head; r: its radius.
  function dollBody(x, y, r) {
    return [{ x: x, y: y + 5.4 * r, rx: 1.9 * r, ry: 3.6 * r, colour: COAT }, { x: x, y: y + 1.95 * r, rx: 1.36 * r, ry: 0.5 * r, colour: TRIM }];
  }
  function dollHead(x, y, r) {
    var eyes = [-0.35, 0.35].map(function (side) { return { x: x + side * r, y: y - 0.1 * r, rx: 0.14 * r, ry: 0.14 * r, colour: [-0.8, -0.8, -0.8] }; });
    return [{ x: x, y: y, rx: r, ry: r, colour: [-0.3, -0.67, -0.8] }, { x: x, y: y, rx: 0.92 * r, ry: 0.92 * r, colour: SKIN },
      { x: x, y: y + 0.32 * r, rx: 0.44 * r, ry: 0.36 * r, colour: [-0.1, -0.7, -0.7] }, { x: x, y: y + 0.18 * r, rx: 0.48 * r, ry: 0.36 * r, colour: SKIN }].concat(eyes,
      { x: x, y: y - 1.1 * r, rx: 0.8 * r, ry: 0.4 * r, colour: HAT, isBox: true }, { x: x, y: y - 0.78 * r, rx: 1.05 * r, ry: 0.13 * r, colour: TRIM, isBox: true });
  }

  // A wall as those of the training, but not in the colour of the doll's face.
  function randomWall(kind) {
    function colour() { return [0, 1, 2].map(function () { return 2 * Math.random() - 1; }); }
    function between(low, high) { return low + (high - low) * Math.random(); }
    var wall = { kind: kind, u: Math.random(), v: Math.random() };
    do { wall.a = colour(); } while (difference(wall.a, SKIN, 0) < 0.45);
    do { wall.b = colour(); } while (difference(wall.b, SKIN, 0) < 0.45 || difference(wall.a, wall.b, 0) <= 0.35);
    wall.period = kind === 1 ? between(8, 24) : kind === 2 ? between(5, 13) : between(8, 18);
    wall.share = kind === 1 ? between(0.3, 0.7) : kind === 2 ? 0.5 : between(0.25, 0.4);
    wall.angle = Math.random() < 0.5 ? (Math.random() < 0.5 ? 0 : Math.PI / 2) : between(0, Math.PI);
    return wall;
  }

  // ---- the network ----

  function hardSwish(x) { return x > 3 ? x : x < -3 ? 0 : x * (x + 3) / 6; }

  // A 1x1 convolution: every point on its own. weights: one neuron after the other, each with its bias at the end.
  // Numbers of 64 bits and four neurons at a time, a multiple of four in every layer, make it fast enough to follow a hand.
  function mixDepth(inputs, weights, neurons, isCurved) {
    var each = weights.length / neurons, depth = each - 1, outputs = new Float64Array(inputs.length / depth * neurons), out = 0, from, n, i, at, input, a, b, c, d;
    for (from = 0; from < inputs.length; from += depth) {
      for (n = 0; n < neurons; n += 4) {
        at = n * each;
        a = b = c = d = 0;
        for (i = from; i < from + depth; i++, at++) {
          input = inputs[i];
          a += weights[at] * input;
          b += weights[at + each] * input;
          c += weights[at + 2 * each] * input;
          d += weights[at + 3 * each] * input;
        }
        outputs[out++] = a + weights[at];
        outputs[out++] = b + weights[at + each];
        outputs[out++] = c + weights[at + 2 * each];
        outputs[out++] = d + weights[at + 3 * each];
      }
    }
    if (isCurved) for (i = 0; i < outputs.length; i++) outputs[i] = hardSwish(outputs[i]);
    return outputs;
  }

  // Adds the place of every point, from -1 to 1 across and down, as two more depth values.
  function addPlace(inputs, across, down) {
    var depth = inputs.length / across / down, outputs = new Float64Array(across * down * (depth + 2)), x, y, from = 0, to = 0;
    for (y = 0; y < down; y++) for (x = 0; x < across; x++, from += depth, to += depth + 2) {
      outputs.set(inputs.subarray(from, from + depth), to);
      outputs[to + depth] = 2 * x / (across - 1) - 1;
      outputs[to + depth + 1] = 2 * y / (down - 1) - 1;
    }
    return outputs;
  }

  // Waves of a square grid. re and im hold size x size points with all depth values side by side; sign: -1 to waves, 1 back. No scaling.
  function transform(re, im, size, depth, sign) {
    fourier(re, im, size, depth, size * depth, depth, sign);
    fourier(re, im, size, depth, depth, size * depth, sign);
  }
  // The fast Fourier transform of many lines at once. lineStep: from line to line; step: from point to point of a line.
  function fourier(re, im, size, depth, lineStep, step, sign) {
    var line, i, j, bit, half, k, d, wr, wi, a, b, tr, ti;
    for (line = 0; line < size; line++) {
      for (i = 1, j = 0; i < size; i++) {
        for (bit = size >> 1; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) for (d = 0; d < depth; d++) {
          a = line * lineStep + i * step + d;
          b = line * lineStep + j * step + d;
          tr = re[a]; re[a] = re[b]; re[b] = tr;
          ti = im[a]; im[a] = im[b]; im[b] = ti;
        }
      }
      for (half = 1; half < size; half *= 2) for (k = 0; k < half; k++) {
        wr = Math.cos(Math.PI * k / half);
        wi = sign * Math.sin(Math.PI * k / half);
        for (i = k; i < size; i += 2 * half) for (d = 0; d < depth; d++) {
          a = line * lineStep + i * step + d;
          b = a + half * step;
          tr = wr * re[b] - wi * im[b];
          ti = wr * im[b] + wi * re[b];
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
  }
  // Turns the points of a square grid into waves; the other half of the waves would say the same again.
  function toWaves(inputs, size) {
    var depth = inputs.length / size / size, across = size / 2 + 1, re = Float64Array.from(inputs), im = new Float64Array(inputs.length);
    var outputs = new Float64Array(size * across * depth * 2), out = 0, x, y, d, at;
    transform(re, im, size, depth, -1);
    for (y = 0; y < size; y++) for (x = 0; x < across; x++) for (d = 0; d < depth; d++) {
      at = (y * size + x) * depth + d;
      outputs[out++] = re[at] / size;
      outputs[out++] = im[at] / size;
    }
    return outputs;
  }
  function fromWaves(waves, size) {
    var across = size / 2 + 1, depth = waves.length / size / across / 2, re = new Float64Array(size * size * depth), im = new Float64Array(re.length);
    var from = 0, x, y, d, at, scale;
    for (y = 0; y < size; y++) for (x = 0; x < across; x++) {
      scale = (x === 0 || x === size / 2 ? 1 : 2) / size;
      for (d = 0; d < depth; d++) {
        at = (y * size + x) * depth + d;
        re[at] = waves[from++] * scale;
        im[at] = waves[from++] * scale;
      }
    }
    transform(re, im, size, depth, 1);
    return re;
  }

  function addTo(known, found) {
    for (var i = 0; i < known.length; i++) known[i] += found[i];
    return known;
  }

  // The network after one stage of its training. see(glance) returns what it reports, as the layers of TEye.Create do; think(glance)
  // does the same in short steps, a generator whose last value is the report.
  // map: for every number of the picture how much it paints over what the eye sees there; 0 copies the eye.
  function makeNetwork(data, layers) {
    var ready = layers.map(function (layer) {
      var weights = Float64Array.from(exampleNet.fromSteps(layer));
      return { weights: weights, neurons: examplePage.singles(layer.steps).length };
    });
    var side = data.side, size = data.patch, grid = side / size, brushes = data.brushes, tints = ready[ready.length - 2].weights, map = ready[ready.length - 1].weights.subarray(0, side * side * 3);
    var place = patchOrder();

    // Where the pixels of the patches are in the picture: patch by patch, in each of them column by column.
    function patchOrder() {
      var order = new Int32Array(side * side), at = 0, x, y, column, row;
      for (y = 0; y < side; y += size) for (x = 0; x < side; x += size) for (column = 0; column < size; column++) for (row = 0; row < size; row++) order[at++] = (y + row) * side + x + column;
      return order;
    }
    function toPatches(glance) {
      var outputs = new Float64Array(glance.length), i;
      for (i = 0; i < place.length; i++) {
        outputs[3 * i] = glance[3 * place[i]];
        outputs[3 * i + 1] = glance[3 * place[i] + 1];
        outputs[3 * i + 2] = glance[3 * place[i] + 2];
      }
      return outputs;
    }
    // votes: how much each brush wants each pixel, patch by patch. One exp for each vote serves both softmaxes of the program:
    // where a brush is surest it takes its colour from the glance, and the brushes share each pixel.
    function paint(votes, glance) {
      var sums = new Float64Array(brushes), palette = new Float64Array(3 * brushes), report = new Float32Array(glance.length), at, i, b, c, p, vote, sum, red, green, blue;
      for (i = 0, at = 0; i < place.length; i++) {
        p = 3 * place[i];
        for (b = 0; b < brushes; b++, at++) {
          vote = votes[at] = Math.exp(votes[at]);
          sums[b] += vote;
          palette[b] += vote * glance[p];
          palette[brushes + b] += vote * glance[p + 1];
          palette[2 * brushes + b] += vote * glance[p + 2];
        }
      }
      for (c = 0; c < palette.length; c++) palette[c] = palette[c] / sums[c % brushes] + tints[c];
      for (i = 0, at = 0; i < place.length; i++) {
        p = 3 * place[i];
        sum = red = green = blue = 0;
        for (b = 0; b < brushes; b++, at++) {
          vote = votes[at];
          sum += vote;
          red += vote * palette[b];
          green += vote * palette[brushes + b];
          blue += vote * palette[2 * brushes + b];
        }
        report[p] = glance[p] + map[p] * (red / sum - glance[p]);
        report[p + 1] = glance[p + 1] + map[p + 1] * (green / sum - glance[p + 1]);
        report[p + 2] = glance[p + 2] + map[p + 2] * (blue / sum - glance[p + 2]);
      }
      return report;
    }
    function* think(glance) {
      var next = 0, known, found, round;
      function mix(inputs, isCurved) {
        var layer = ready[next++];
        return mixDepth(inputs, layer.weights, layer.neurons, isCurved);
      }
      known = mix(addPlace(toPatches(glance), grid, grid), false);
      for (round = 0; round < 2; round++) {
        yield;
        found = addPlace(toWaves(known, grid), grid / 2 + 1, grid);
        yield;
        found = mix(found, true);
        yield;
        found = mix(found, false);
        yield;
        addTo(known, fromWaves(found, grid));
        yield;
        addTo(known, mix(mix(known, true), false));
      }
      yield;
      found = mix(known, true);
      yield;
      found = mix(found, false);
      yield;
      return paint(found, glance);
    }
    function see(glance) {
      var thinking = think(glance), step;
      do step = thinking.next(); while (!step.done);
      return step.value;
    }
    return { see: see, think: think, map: map };
  }

  // ---- pictures on the page ----

  function inHole(hole, x, y) {
    var u = (x - hole.x) / hole.rx, v = (y - hole.y) / hole.ry;
    return u * u + v * v < 1;
  }

  // Colours from -1 to 1 into a canvas of the same number of pixels.
  function drawPicture(canvas, picture) {
    var pen = canvas.getContext('2d'), image, i, p;
    if (canvas.width !== picture.width || canvas.height !== picture.height) {
      canvas.width = picture.width;
      canvas.height = picture.height;
    }
    image = pen.createImageData(picture.width, picture.height);
    for (i = p = 0; p < picture.values.length; i++) image.data[i] = i % 4 === 3 ? 255 : Math.round((picture.values[p++] + 1) * 127.5);
    pen.putImageData(image, 0, 0);
  }

  // A square picture with room for marks on it. Returns the canvas and the marks, an svg in pixels of the glance.
  function addFrame(parent, side, name) {
    var box = html(parent, 'div', 'blind-frame'), canvas = html(box, 'canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', name);
    return { box: box, canvas: canvas, marks: svg(box, 'svg', { viewBox: '0 0 ' + side + ' ' + side, 'aria-hidden': 'true' }) };
  }
  function markHole(frame, hole) {
    ['blind-ring-back', 'blind-ring'].forEach(function (name) {
      svg(frame.marks, 'ellipse', { cx: hole.x + 0.5, cy: hole.y + 0.5, rx: hole.rx, ry: hole.ry, 'class': name });
    });
  }

  function shareText(value) { return value > 0 && value < 0.5 ? '< 1 %' : Math.round(value) + ' %'; }
  // Keeps a number and its percent sign on one line.
  function whole(text) { return text.replace(/ %/g, '\xa0%'); }
  function percentText(value) { return value < 100 && value >= 99.5 ? '> 99 %' : shareText(value); }

  // ---- the page ----

  function show(root, data) {
    var side = data.side, hole = data.hole, isStill = examplePage.prefersStillness(), networks = [], last = data.stages.length - 1, stage = last;
    var kind = 0, walls = FIRST_WALLS.slice(), wallOnly = makePicture(side, side), limits = data.limits;
    var live = makeMoment(), asked = makeMoment(), report = makePicture(side, side), headless = makePicture(side, side);
    var rest = { x: hole.x, y: hole.y + HEAD_LOW }, doll = { x: WALK_FROM, y: rest.y }, clock = 0, aim = null;
    // shown: the moment of the first two pictures and how much of the head the eye sees then; told: the moment of the third one and what the report is worth.
    var thinking = null, isStale = false, isByHand = false, shown = null, told = null;
    var player, intoHole, wallButtons, frames, numbers, paintNote, lesson, next, wakeGlide, stageButtons, mapFrame, stageFrame, stageText, stageTest, eyeButtons, own;

    function makeMoment() { return { x: 0, y: 0, behind: makePicture(side, side), truth: makePicture(side, side), glance: makePicture(side, side) }; }
    function network(n) { return networks[n] || (networks[n] = makeNetwork(data, data.stages[n].layers)); }
    function makeHole(from, to) {
      var x, y;
      to.values.set(from.values);
      for (y = 0; y < side; y++) for (x = 0; x < side; x++) if (inHole(hole, x, y)) to.values.fill(0, (y * side + x) * 3, (y * side + x) * 3 + 3);
    }
    function keep(values, to) {
      for (var i = 0; i < values.length; i++) to.values[i] = Math.max(-1, Math.min(1, values[i]));
    }

    // ---- the doll and the eye ----

    function paintDoll() {
      live.x = doll.x;
      live.y = doll.y;
      live.behind.values.set(wallOnly.values);
      dollBody(doll.x, doll.y, RADIUS).forEach(function (shape) { paintShape(shape, live.behind); });
      live.truth.values.set(live.behind.values);
      dollHead(doll.x, doll.y, RADIUS).forEach(function (shape) { paintShape(shape, live.truth); });
      makeHole(live.truth, live.glance);
    }
    // How much of the head the eye sees, in percent. A pixel of the head counts more the more it differs from what is behind it.
    function headSeen(moment) {
      var p = 0, x, y, change, head = 0, seen = 0;
      for (y = 0; y < side; y++) for (x = 0; x < side; x++, p += 3) {
        change = difference(moment.truth.values, moment.behind.values, p);
        head += change;
        if (!inHole(hole, x, y)) seen += change;
      }
      return 100 * (seen / head);
    }
    // How much of the head is in the report, and how wrong the report is in the hole and elsewhere, in percent.
    function judge(moment) {
      var p = 0, x, y, change, head = 0, reported = 0, off = 0, offCount = 0, outside = 0, outsideCount = 0;
      for (y = 0; y < side; y++) for (x = 0; x < side; x++, p += 3) {
        change = difference(moment.truth.values, moment.behind.values, p);
        head += change;
        if (change && difference(report.values, moment.truth.values, p) < Math.min(0.15, change / 2)) reported += change;
        if (inHole(hole, x, y)) { off += difference(report.values, moment.behind.values, p) * 50; offCount++; }
        else { outside += difference(report.values, moment.truth.values, p) * 50; outsideCount++; }
      }
      return { x: moment.x, y: moment.y, eye: headSeen(moment), head: 100 * (reported / head), off: off / offCount, outside: outside / outsideCount };
    }
    function isReportLate() { return !told || Math.hypot(shown.x - told.x, shown.y - told.y) > CLOSE || !shown.eye !== !told.eye; }
    function lessonText() {
      if (told && told.outside > limits.repainted) return 'This network has not learned where the hole is: it also paints over what the eye sees well.';
      if (shown.eye === 0) {
        if (isReportLate()) return 'The head is in the hole. The eye sends nothing of it.';
        if (told.head >= limits.headGone) return 'The eye sends nothing of the head. What looks a little like it in the report is only a guess of the network.';
        return told.off < limits.wellPainted ?
          'The head is still there, but the network reports only wall. It cannot do better: with the head and without it, the eye sends the same picture.' :
          'The head is still there, but the eye sends the same picture with it and without it. This network has not learned to paint this wall well.';
      }
      if (shown.eye < 98) return 'A part of the head is in the hole. The network paints the hole from what the eye sees around it.';
      if (told && told.head < 90) return 'The eye sees the head, but this network does not report all of it.';
      return 'The eye sees the head, and so the network reports it. Now put the head into the hole.';
    }
    function showTexts() {
      var isLate = isReportLate();
      setText(numbers[0], percentText(shown.eye));
      setText(numbers[1], isLate ? '…' : told.eye ? percentText(told.head) : Math.round(told.head) + ' %');   // unseen, it is only a chance likeness
      setText(paintNote, isLate || told.eye ? '' : whole('The wall in the hole is wrong by ' + told.off.toFixed(1) + ' %. 0 is perfect; one average colour is wrong by about ' +
        Math.round(data.average[BUTTON_KINDS[kind]]) + ' %.'));
      setText(lesson, lessonText());
    }
    // The first two pictures, always of the same moment.
    function showEye(moment) {
      drawPicture(frames[0].canvas, moment.truth);
      drawPicture(frames[1].canvas, moment.glance);
      shown = { x: moment.x, y: moment.y, eye: headSeen(moment) };
    }
    function isInHole() { return Math.abs(doll.x - rest.x) < 1 && Math.abs(doll.y - rest.y) < 1; }
    // At the visitor's hand the first two pictures come at once and the report catches up. Otherwise all three wait for the report and change together.
    function draw() {
      setText(intoHole, isInHole() ? 'Take the head out' : 'Put the head into the hole');
      if (isByHand) {
        paintDoll();
        showEye(live);
        showTexts();
      }
      if (thinking) isStale = true; else ask();
    }
    // The network needs longer than a frame of the screen. It works in slices, so that the page stays quick.
    function ask() {
      if (!isByHand) paintDoll();
      asked.x = live.x;
      asked.y = live.y;
      ['behind', 'truth', 'glance'].forEach(function (name) { asked[name].values.set(live[name].values); });
      thinking = network(last).think(asked.glance.values);
      isStale = false;
      setTimeout(goOn, 0);
    }
    function goOn() {
      var end = performance.now() + (isByHand ? SLICE : LONG_SLICE), step;
      do step = thinking.next(); while (!step.done && performance.now() < end);
      if (!step.done) { setTimeout(goOn, 0); return; }
      thinking = null;
      keep(step.value, report);
      told = judge(asked);
      if (!isByHand) showEye(asked);
      drawPicture(frames[2].canvas, report);
      showTexts();
      if (isStale) ask();
    }
    // The doll walks to the hole, rests there and walks back, again and again.
    function walk(seconds) {
      var part;
      clock = (clock + seconds) % (2 * WALK + REST + PAUSE);
      part = Math.max(0, Math.min(1, clock / WALK, (2 * WALK + REST - clock) / WALK));
      part = part * part * (3 - 2 * part);
      doll.x = WALK_FROM + part * (rest.x - WALK_FROM);
      doll.y = rest.y - (part % 1 ? 1.2 * Math.abs(Math.sin(clock * 7)) * Math.min(1, 8 * part * (1 - part)) : 0);
      aim = null;
      isByHand = false;
    }
    function moveTo(x, y) {
      doll.x = Math.max(RADIUS + 2, Math.min(side - RADIUS - 2, x));
      doll.y = Math.max(1.6 * RADIUS, Math.min(side - RADIUS - 2, y));
    }
    function takeOver() {
      aim = null;
      isByHand = false;
      if (player.isPlaying()) player.pause();
      clock = isInHole() ? WALK : 0;
    }
    function glideTo(x, y) {
      takeOver();
      if (isStill) { moveTo(x, y); player.draw(); return; }
      aim = { x: x, y: y };
      wakeGlide();
    }
    function glide(seconds) {
      var dx = aim.x - doll.x, dy = aim.y - doll.y, far = Math.hypot(dx, dy), step = 90 * seconds;
      if (far <= step) { moveTo(aim.x, aim.y); aim = null; clock = isInHole() ? WALK : 0; } else moveTo(doll.x + dx / far * step, doll.y + dy / far * step);
      player.draw();
      wakeGlide();
    }
    function addDragging(frame) {
      var from = null, isMoved;
      function scale() { return side / frame.box.clientWidth; }
      frame.box.onpointerdown = function (event) {
        if (event.button) return;
        takeOver();
        from = { x: event.clientX, y: event.clientY, doll: { x: doll.x, y: doll.y } };
        isMoved = false;
        frame.box.setPointerCapture(event.pointerId);
      };
      frame.box.onpointermove = function (event) {
        if (!from) return;
        isMoved = isMoved || Math.hypot(event.clientX - from.x, event.clientY - from.y) > 5;
        if (!isMoved) return;
        moveTo(from.doll.x + (event.clientX - from.x) * scale(), from.doll.y + (event.clientY - from.y) * scale());
        requestDraw();
      };
      frame.box.onpointerup = function (event) {
        var place = frame.box.getBoundingClientRect();
        if (from && !isMoved) glideTo((event.clientX - place.left) * scale(), (event.clientY - place.top) * scale());
        from = null;
      };
      frame.box.onpointercancel = function () { from = null; };
    }
    // However many movements arrive, there is one picture for each frame of the screen.
    var isRequested = false;
    function requestDraw() {
      isByHand = true;
      if (isRequested) return;
      isRequested = true;
      requestAnimationFrame(function () { isRequested = false; player.draw(); });
    }

    // ---- the wall ----

    function chooseWall(n, isNew) {
      if (isNew) walls[n] = randomWall(BUTTON_KINDS[n]);
      kind = n;
      isByHand = false;
      paintWall(walls[kind], wallOnly);
      examplePage.press(wallButtons, kind);
      drawStage();
      drawOwn();
      player.draw();
    }

    // ---- how it learned ----

    // How much of the hole and of the rest the network paints over, in percent.
    function paintShares(map) {
      var inside = 0, insideCount = 0, outside = 0, outsideCount = 0, x, y, p, share;
      for (y = 0; y < side; y++) for (x = 0; x < side; x++) {
        p = (y * side + x) * 3;
        share = 100 * Math.max(0, Math.min(1, (map[p] + map[p + 1] + map[p + 2]) / 3));
        if (inHole(hole, x, y)) { inside += share; insideCount++; } else { outside += share; outsideCount++; }
      }
      return { inside: inside / insideCount, outside: outside / outsideCount };
    }
    function drawStage() {
      var map = network(stage).map, shares = paintShares(map), picture = makePicture(side, side), errors = data.stages[stage].errors;
      picture.values.forEach(function (unused, i) { picture.values[i] = Math.max(-1, Math.min(1, 2 * map[i] - 1)); });
      drawPicture(mapFrame.canvas, picture);
      makeHole(wallOnly, headless);
      keep(network(stage).see(headless.values), picture);
      drawPicture(stageFrame.canvas, picture);
      examplePage.press(stageButtons, stage);
      setText(stageText, whole((stage === 0 ? 'Before the training it paints over everything: ' :
        (shares.inside > limits.found && shares.outside < limits.elsewhere ? 'It has found the hole: ' : 'It has not found the hole yet: ') + 'it paints over ') +
        shareText(shares.inside) + ' of the hole and ' + shareText(shares.outside) + ' of the rest.'));
      setText(stageTest, whole('On ' + data.tests + ' new walls with ' + KINDS[BUTTON_KINDS[kind]] + ', the wall in the hole was wrong by ' + errors[BUTTON_KINDS[kind]].toFixed(1) +
        ' % on average' + (stage ? ' (before the training: ' + data.stages[0].errors[BUTTON_KINDS[kind]].toFixed(1) + ' %)' : '') + '. 0 is perfect.'));
    }

    // ---- the visitor's own eye ----

    function drawOwn() {
      var wide = own.box.clientWidth, ratio = window.devicePixelRatio || 1, isLeftEye = own.eye === 1, apart = wide * (wide < 500 ? 0.8 : 0.62), scale = apart / (hole.x - data.star.x);
      var high = Math.round(apart * 0.6), picture, wall = Object.assign({}, walls[kind]), crossX = wide * (wide < 500 ? 0.06 : 0.15), crossY = high * 0.4, x, y, size = ratio * scale, mark;
      if (!wide) return;
      wall.period *= size;
      picture = makePicture(Math.round(wide * ratio), Math.round(high * ratio));
      x = (isLeftEye ? wide - crossX - apart : crossX + apart) * ratio;
      y = (crossY + (hole.y - data.star.y + OWN_LOW) * scale) * ratio;
      paintWall(wall, picture);
      dollBody(x, y, OWN_RADIUS * size).concat(dollHead(x, y, OWN_RADIUS * size)).forEach(function (shape) { paintShape(shape, picture); });
      drawPicture(own.canvas, picture);
      own.canvas.style.height = high + 'px';
      mark = own.cross.style;
      mark.left = (isLeftEye ? wide - crossX : crossX) + 'px';
      mark.top = crossY + 'px';
      examplePage.press(eyeButtons, own.eye);
      setText(own.steps[0], 'Cover your ' + (isLeftEye ? 'right' : 'left') + ' eye.');
      setText(own.steps[1], 'Look at the cross with your ' + (isLeftEye ? 'left' : 'right') + ' eye, and keep looking at it. You still notice the doll beside it.');
    }

    // ---- the parts of the page ----

    function addResult(panel, text) {
      var row = html(panel, 'p', 'blind-result'), number = html(row, 'b');
      html(row, 'span', '', text);
      return number;
    }
    function addFirstPart() {
      var group, panels, row;
      player = examplePage.endlessPlayer(root, { advance: walk, draw: draw });
      group = html(root.querySelector('.page-bar'), 'div');
      intoHole = html(group, 'button', 'blind-into', 'Put the head into the hole');
      intoHole.onclick = function () { if (isInHole()) glideTo(WALK_FROM, rest.y); else glideTo(rest.x, rest.y); };
      wallButtons = examplePage.buttons(root.querySelector('.page-bar'), 'Wall', ['Stripes', 'Checks', 'Dots'], function (n) { chooseWall(n, false); });
      html(wallButtons[0].parentNode, 'button', '', '↻ New wall').onclick = function () { chooseWall(kind, true); };
      player.panels.classList.add('blind-three');
      panels = [examplePage.panel(player.panels, 'var(--green)', 'What is there', 'Drag the doll, or press ← →. The ring is the hole.'),
        examplePage.panel(player.panels, 'var(--orange)', 'What the eye sees', 'The eye sends nothing from the hole.'),
        examplePage.panel(player.panels, 'var(--blue)', 'What the network reports', 'It gets only what the eye sees.')];
      frames = panels.map(function (panel, n) { return addFrame(panel, side, ['A doll in front of a wall', 'The same, with a grey hole', 'The same, as the network paints it'][n]); });
      frames.forEach(addDragging);
      html(panels[0], 'p', 'blind-result', 'The head is always there.');
      numbers = [addResult(panels[1], 'of the head is seen'), addResult(panels[2], 'of the head is reported')];
      paintNote = html(panels[2], 'p', 'blind-note blind-worth');
      markHole(frames[0], hole);
      setText(svg(frames[1].marks, 'text', { x: hole.x + 0.5, y: hole.y + 3 }), 'hole');
      row = html(root, 'div', 'blind-next');
      lesson = examplePage.lesson(row);
      next = html(row, 'button', '', 'Next: find the hole in your own eye\xa0↓');
    }
    function addSecondPart() {
      var row = html(root, 'div', 'page-panels blind-two'), isFirstTime = true, panel, pair, list;
      // Nothing may move while the visitor stares at the cross.
      function standStill() { if (player.isPlaying()) player.pause(); }
      panel = examplePage.panel(row, 'var(--blue)', 'Does the network find the hole?',
        'Nobody told it where the hole is. In training it got one picture and had to predict the next one, after a jump of the eye. ' +
        'The hole jumps with the eye, so the next picture often shows what the hole had covered.');
      stageButtons = examplePage.buttons(html(panel, 'div', 'blind-choice'), 'After this many jumps', data.stages.map(function (one) { return one.jumps.toLocaleString('en-US'); }),
        function (n) { stage = n; drawStage(); });
      pair = html(panel, 'div', 'blind-pair');
      mapFrame = addFrame(html(pair, 'div'), side, 'White where the network paints over what the eye sees, black where it copies it');
      markHole(mapFrame, hole);
      html(mapFrame.box.parentNode, 'p', 'blind-note', 'White: it paints over what the eye sees. Black: it copies what the eye sees.');
      stageFrame = addFrame(html(pair, 'div'), side, 'The wall as the network reports it');
      html(stageFrame.box.parentNode, 'p', 'blind-note', 'What it reports of the wall above without the doll.');
      stageText = html(panel, 'p', 'blind-found');
      stageTest = html(panel, 'p', 'blind-note');

      panel = examplePage.panel(row, 'var(--orange)', 'Now find the hole in your own eye', 'Each of your eyes has one. Here it can swallow the head of the doll.');
      list = html(panel, 'ol', 'blind-steps');
      own = { eye: 0, steps: [0, 1, 2].map(function () { return html(list, 'li'); }) };
      setText(own.steps[2], 'Start at arm’s length and come closer, slowly. At some distance the head vanishes, and the wall seems to go on.');
      own.box = html(panel, 'div', 'blind-own');
      panel.onpointerenter = standStill;
      new IntersectionObserver(function (changes) {
        if (!isFirstTime && changes[changes.length - 1].isIntersecting) standStill();
        isFirstTime = false;
      }, { threshold: 0.8 }).observe(own.box);
      next.onclick = function () {
        standStill();
        panel.scrollIntoView({ behavior: isStill ? 'auto' : 'smooth' });
        eyeButtons[own.eye].focus({ preventScroll: true });
      };
      own.canvas = html(own.box, 'canvas');
      own.canvas.setAttribute('role', 'img');
      own.canvas.setAttribute('aria-label', 'A wall with a cross at one side and the doll at the other');
      own.cross = html(own.box, 'span', 'blind-cross', '+');
      own.cross.setAttribute('aria-hidden', 'true');
      eyeButtons = examplePage.buttons(html(panel, 'div', 'blind-choice'), 'Test your', ['Right eye', 'Left eye'], function (n) { own.eye = n; standStill(); drawOwn(); });
      html(panel, 'p', 'blind-note blind-phone', 'On a phone, turn it sideways: a larger picture is easier.');
      html(panel, 'p', 'blind-note', 'The distance differs from person to person. Often it is three to four times the way from the cross to the head. If the head comes back, you are too close, or you have looked at the doll. If only a part of it vanishes, tilt your head a little.');
      html(panel, 'p', 'blind-note', 'This is normal: where the nerve leaves the eye, there are no cells that sense light. With both eyes open, each eye sees what the other one misses.');
    }

    examplePage.heading(root, data.title, data.problem,
      'The eye below has such a hole, too. A small neural network had to learn to paint it over, and nobody told it where the hole is. Drag the doll’s head into the hole.');
    addFirstPart();
    addSecondPart();
    examplePage.reference(root, ['Networks that also paint over holes, but are told where they are: Suvorov et al. (2021), ',
      ['Resolution-robust Large Mask Inpainting with Fourier Convolutions', 'https://arxiv.org/abs/2109.07161'],
      '. A paper about how the brain may fill its blind spot: Raman and Sarkar (2016), ',
      ['Predictive Coding: A Possible Explanation of Filling-In at the Blind Spot', 'https://doi.org/10.1371/journal.pone.0151194'], '.']);
    wakeGlide = examplePage.frameLoop(function () { return aim !== null; }, glide);
    document.addEventListener('keydown', function (event) {
      var way = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (!way || event.altKey || event.ctrlKey || event.metaKey) return;
      event.preventDefault();
      takeOver();
      moveTo(doll.x + 3 * way, doll.y);
      requestDraw();
    });
    window.addEventListener('resize', drawOwn);
    chooseWall(0, false);
  }

  return { show: show };
}());
