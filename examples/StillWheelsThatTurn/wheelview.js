// Wheels that stand still, the blue eye, a network that sees movement in them, and the painter, a network that learns to fool it:
// wheelView.show(element, data) is the only entry. data is what StillWheelsThatTurn.lpr writes.
var wheelView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var RINGS = 7, TILES = 48, SLOTS = 8, RING_STEP = 0.8;    // a wheel; the pattern repeats after 4 or 8 tiles; from a ring to the next one inside
  var LOOK = 0, ORDINARY = 1, FOOLED = 2, PAINTER = 3, YOU = 4;   // the steps of the story
  var FORWARDS = 0, REVERSED = 1, SYMMETRIC_BUTTON = 3, ALL = 0, SOFT = 2;    // buttons
  var SYMMETRIC = [0, 0.5, 1, 0.5];
  var MOST = 15;                                            // %, the end of the scale
  var DRIFT = 40;                                           // points in a second, how fast the page moves a picture of the fastest movement
  var FIRST_LOOKS = 30, WORK_MS = 12;                       // looks before a new number appears; work in each frame

  // ---- the eye and the painter, as in the program

  // The random numbers of the program, 64 bits in two halves, so that the eye makes the same jumps here.
  function makeDice() {
    var high = 0, low = 0;
    function one() {
      high ^= high << 13 | low >>> 19; low ^= low << 13;
      low ^= low >>> 7 | high << 25; high ^= high >>> 7;
      high ^= high << 17 | low >>> 15; low ^= low << 17;
      return ((high >>> 0) * 2097152 + (low >>> 11)) / 9007199254740992;
    }
    return {
      start: function (seed) {
        var state = BigInt.asUintN(64, 88172645463325252n ^ BigInt(seed) * 11400714819323198485n), i;
        high = Number(state >> 32n) | 0;
        low = Number(state & 0xffffffffn) | 0;
        for (i = 0; i < 20; i++) one();
      },
      one: one,
      within: function (from, to) { return from + (to - from) * one(); },
      bell: function () { var size = Math.sqrt(-2 * Math.log(1 - one())); return size * Math.cos(2 * Math.PI * one()); }
    };
  }

  // Returns look(grays, tile width, dice, slopes): the eye lands on a still row of tiles, and its answer comes back, from -1, left, to 1, right.
  // slopes, if given, grows by how the answer changes with each gray.
  function makeEye(eye) {
    var TINY = 0.002, network = exampleNet.load(eye.net), field = examplePage.singles(eye.field), moments = eye.looksAt.length;
    var seen = new Float32Array(eye.side * eye.side * moments), inputs = new Float32Array(seen.length);

    // How much of the picture before the jump is left at a look: strong contrast lets the new one in sooner.
    function left(contrast, look) {
      return Math.pow(1 - eye.step / (eye.slow + (eye.fast - eye.slow) * Math.min(1, Math.abs(contrast))), eye.looksAt[look] / eye.step);
    }
    // How much of each gray is in each point, less its mean: contrast.
    function shares(start, count, tile) {
      var share = new Float64Array(eye.wide * count), q, i, s, mean;
      for (i = 0; i < eye.wide; i++) for (s = 0; s < 4; s++) {
        q = Math.floor((start + i + (s + 0.5) / 4) / tile) % count;
        share[i * count + (q + count) % count] += 0.5;
      }
      for (q = 0; q < count; q++) {
        mean = 0;
        for (i = 0; i < eye.wide; i++) mean += share[i * count + q] / eye.wide;
        for (i = 0; i < eye.wide; i++) share[i * count + q] -= mean;
      }
      return share;
    }
    function contrasts(share, grays) {
      return Float64Array.from({ length: eye.wide }, function (_, i) { return grays.reduce(function (sum, gray, q) { return sum + gray * share[i * grays.length + q]; }, 0); });
    }
    // The first look as it is, then what differs from one look to the next; mirrored or not.
    function ask(isMirrored) {
      var at = 0, y, x, m, from;
      for (y = 0; y < eye.side; y++) for (x = 0; x < eye.side; x++) {
        from = (y * eye.side + (isMirrored ? eye.side - 1 - x : x)) * moments;
        for (m = 0; m < moments; m++) inputs[at++] = m ? 5 * (seen[from + m] - seen[from + m - 1]) : 2 * seen[from];
      }
      return network(inputs)[0];
    }
    // Backwards through the frozen network: how its answer grows with each look of each column of fields.
    function askBack(isMirrored, slopes) {
      var wanted = network.learn([1, 0], 0), sign = isMirrored ? -1 : 1, at = 0, y, x, m, to;
      for (y = 0; y < eye.side; y++) for (x = 0; x < eye.side; x++) {
        to = (isMirrored ? eye.side - 1 - x : x) * moments;
        for (m = 0; m < moments; m++, at++) {
          slopes[to + m] += sign * (m ? 5 : 2) * wanted[at];
          if (m) slopes[to + m - 1] -= sign * 5 * wanted[at];
        }
      }
    }

    function lookAt(grays, tile, dice, slopes) {
      var count = grays.length, start = dice.within(0, count * tile), jump = dice.within(-eye.jump, eye.jump), isShut = dice.one() < 0.5;
      var shareNow = shares(start, count, tile), shareBefore = isShut ? new Float64Array(shareNow.length) : shares(start + jump, count, tile);
      var now = contrasts(shareNow, grays), before = contrasts(shareBefore, grays), fieldSlopes = slopes && new Float64Array(eye.side * moments);
      var m, x, y, k, i, q, sum, old, change, push, mirrored, straight;
      for (m = 0; m < moments; m++) {
        var line = now.map(function (value, i) { return value + (before[i] - value) * left(value, m); }), row = new Float64Array(eye.side);
        for (x = 0; x < eye.side; x++) for (k = 0; k < field.length; k++) row[x] += field[k] * line[x * eye.fine + k];
        for (y = 0; y < eye.side; y++) for (x = 0; x < eye.side; x++) seen[(y * eye.side + x) * moments + m] = row[x] + eye.noise * dice.bell();
      }
      mirrored = ask(true);
      if (slopes) askBack(true, fieldSlopes);
      straight = ask(false);
      if (slopes) {
        askBack(false, fieldSlopes);
        // On through the blur and the delay to the grays.
        for (m = 0; m < moments; m++) {
          line = new Float64Array(eye.wide);
          for (x = 0; x < eye.side; x++) for (k = 0; k < field.length; k++) line[x * eye.fine + k] += field[k] * fieldSlopes[x * moments + m];
          for (i = 0; i < eye.wide; i++) {
            old = left(now[i], m);
            change = 1 - old + (before[i] - now[i]) * (left(now[i] + TINY, m) - old) / TINY;
            for (q = 0; q < count; q++) slopes[q] += line[i] * (change * shareNow[i * count + q] + old * shareBefore[i * count + q]);
          }
        }
      }
      return (straight - mirrored) / 2 / eye.fastest;
    }
    // The grays as far as they have reached the eye at a look, when it was shut before.
    lookAt.arrived = function (grays, m) {
      var mean = grays.reduce(function (sum, gray) { return sum + gray; }, 0) / grays.length;
      return grays.map(function (gray) { var contrast = 2 * (gray - mean); return mean + contrast * (1 - left(contrast, m)) / 2; });
    };
    return lookAt;
  }

  // A tiny network: the place of a tile within the four goes in, a gray comes out. It starts with random weights.
  function makePainter() {
    var STEP = 0.01, KEEP = 0.9, KEEP_SQUARES = 0.999, PLACES = 4, sizes = [2, 12, 12, 1], rounds = 0, places = [];
    var layers = sizes.slice(1).map(function (outputs, n) {
      var inputs = sizes[n], count = outputs * (inputs + 1);
      return { inputs: inputs, outputs: outputs, mean: new Float64Array(count), squares: new Float64Array(count), slopes: new Float64Array(count),
        weights: Float64Array.from({ length: count }, function (_, i) { return i % (inputs + 1) === inputs ? 0 : (2 * Math.random() - 1) * Math.sqrt(3 / inputs); }) };
    });
    // Returns the grays and remembers what every layer said for every place.
    function paint() {
      places = Array.from({ length: PLACES }, function (_, place) {
        var angle = 2 * Math.PI * place / PLACES, said = [[1.5 * Math.cos(angle), 1.5 * Math.sin(angle)]];
        layers.forEach(function (layer, n) {
          said.push(Array.from({ length: layer.outputs }, function (_, o) {
            var at = o * (layer.inputs + 1), sum = said[n].reduce(function (sum, value, i) { return sum + value * layer.weights[at + i]; }, layer.weights[at + layer.inputs]);
            return n === layers.length - 1 ? 1 / (1 + Math.exp(-sum)) : Math.tanh(sum);
          }));
        });
        return said;
      });
      return places.map(function (said) { return said[layers.length][0]; });
    }
    // One round: every weight goes a little to where the grays grow by changes (the method is called Adam).
    function learn(changes) {
      rounds++;
      places.forEach(function (said, place) {
        var gray = said[layers.length][0], wanted = [changes[place] * gray * (1 - gray)];
        for (var n = layers.length - 1; n >= 0; n--) {
          var layer = layers[n], wantedBefore = said[n].map(function () { return 0; });
          wanted.forEach(function (push, o) {
            var at = o * (layer.inputs + 1);
            said[n].forEach(function (value, i) { layer.slopes[at + i] += push * value; wantedBefore[i] += push * layer.weights[at + i]; });
            layer.slopes[at + layer.inputs] += push;
          });
          wanted = wantedBefore.map(function (push, i) { return push * (1 - said[n][i] * said[n][i]); });
        }
      });
      layers.forEach(function (layer) {
        layer.slopes.forEach(function (slope, i) {
          layer.mean[i] = KEEP * layer.mean[i] + (1 - KEEP) * slope;
          layer.squares[i] = KEEP_SQUARES * layer.squares[i] + (1 - KEEP_SQUARES) * slope * slope;
          layer.weights[i] += STEP * layer.mean[i] / (1 - Math.pow(KEEP, rounds)) / (Math.sqrt(layer.squares[i] / (1 - Math.pow(KEEP_SQUARES, rounds))) + 1e-8);
        });
        layer.slopes.fill(0);
      });
    }
    return { paint: paint, learn: learn, layers: layers };
  }

  // ---- the wheels

  // One wheel. Tiles of the same place in the pattern are one shape with the colour var(--tile0) to var(--tile7), clockwise.
  function drawWheel(parent) {
    var wheel = svg(svg(parent, 'svg', { viewBox: '-101 -101 202 202', 'aria-hidden': 'true' }), 'g', {}), shapes = [], ring, tile, n;
    for (n = 0; n < SLOTS; n++) shapes.push('');
    for (ring = 0; ring < RINGS; ring++) for (tile = 0; tile < TILES; tile++) shapes[(tile + 2 * (ring % 2)) % SLOTS] += tileShape(ring, tile);
    shapes.forEach(function (shape, n) { svg(wheel, 'path', { d: shape, style: 'fill:var(--tile' + n + ')' }); });
  }
  function tileShape(ring, tile) {
    var inner = 100 * Math.pow(RING_STEP, RINGS - ring), outer = inner / RING_STEP, from = 2 * Math.PI * tile / TILES, to = 2 * Math.PI * (tile + 1) / TILES;
    function point(radius, angle) { return (radius * Math.sin(angle)).toFixed(2) + ' ' + (-radius * Math.cos(angle)).toFixed(2); }
    return 'M' + point(inner, from) + 'L' + point(outer, from) + 'A' + outer.toFixed(2) + ' ' + outer.toFixed(2) + ' 0 0 1 ' + point(outer, to) +
      'L' + point(inner, to) + 'A' + inner.toFixed(2) + ' ' + inner.toFixed(2) + ' 0 0 0 ' + point(inner, from) + 'Z';
  }
  // The shape that covers all but two tiles of each ring.
  function drawCover(parent) {
    var ring, shape = '', cover = svg(svg(svg(parent, 'svg', { width: 0, height: 0, 'aria-hidden': 'true' }), 'defs', {}), 'clipPath', { id: 'wheel-few' });
    for (ring = 0; ring < RINGS; ring++) shape += tileShape(ring, ring * 13 % TILES) + tileShape(ring, (ring * 13 + TILES / 2) % TILES);
    svg(cover, 'path', { d: shape });
  }

  function grayColour(gray) { return 'rgb(' + [gray, gray, gray].map(function (part) { return Math.round(255 * part); }) + ')'; }
  // Blue for dark grays and gold for light ones, as bright as the gray: green makes up for what red and blue add in light.
  function blueOrGold(gray) {
    var blue = 0.6 * limit((0.5 - gray) / 0.1, -1, 1) * Math.min(1, 4 * gray, 4 * (1 - gray)), parts = [gray - 0.34 * blue, gray, gray + blue].map(function (part) { return limit(part, 0, 1); });
    parts[1] = fromLight(limit((toLight(gray) - 0.2126 * toLight(parts[0]) - 0.0722 * toLight(parts[2])) / 0.7152, 0, 1));
    return 'rgb(' + parts.map(function (part) { return Math.round(255 * part); }) + ')';
  }
  // The light that a screen gives for a value of red, green or blue, and back (sRGB).
  function toLight(value) { return value <= 0.04045 ? value / 12.92 : Math.pow((value + 0.055) / 1.055, 2.4); }
  function fromLight(light) { return light <= 0.0031308 ? 12.92 * light : 1.055 * Math.pow(light, 1 / 2.4) - 0.055; }

  // ---- words

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function percentText(answer) { return Math.abs(answer).toFixed(1) + ' %'; }
  function signedText(answer) { return (answer <= -0.05 ? '−' : '') + Math.abs(answer).toFixed(1); }
  function isSame(some, others) { return some.every(function (gray, n) { return Math.abs(gray - others[n]) < 0.005; }); }
  function indexOfDarkest(grays) { return grays.indexOf(Math.min.apply(null, grays)); }
  // Black, dark gray, white, light gray, beginning anywhere.
  function isSnakeOrder(grays) {
    var first = indexOfDarkest(grays), next = [0, 1, 2, 3].map(function (n) { return grays[(first + n) % 4]; });
    return next[0] < 0.15 && next[0] < next[1] && next[1] < next[3] && next[3] < next[2] && next[2] > 0.85;
  }
  function isItsOwnMirrorImage(tiles) {
    return tiles.some(function (_, shift) {
      return isSame(tiles, tiles.map(function (_, n) { return tiles[(shift - n + 2 * tiles.length) % tiles.length]; }));
    });
  }

  // ---- the page

  // Draws the eye, the flat row that it gets, and an arrow. Returns draw(answer in %).
  function makeGauge(parent) {
    var picture = svg(parent, 'svg', { 'class': 'wheel-gauge', viewBox: '0 0 420 92', 'aria-hidden': 'true' }), arrow, n;
    for (n = 0; n < 12; n++) svg(picture, 'rect', { x: 35 * n, y: 0, width: 35.4, height: 30, style: 'fill:var(--gray' + n % SLOTS + ')' });
    svg(picture, 'path', { d: 'M10 56H410M10 48V64M410 48V64M210 42V70', stroke: 'var(--line)', 'stroke-width': 3 });
    [[10, 'start', MOST + ' % left'], [210, 'middle', 'still'], [410, 'end', MOST + ' % right']].forEach(function (label) {
      setText(svg(picture, 'text', { x: label[0], y: 88, 'text-anchor': label[1] }), label[2]);
    });
    arrow = svg(picture, 'path', { fill: 'var(--own)' });
    return function (answer) {
      var end = 210 + 200 * limit(answer / MOST, -1, 1), side = answer < 0 ? -1 : 1, neck = side * Math.max(0, side * (end - 210) - 18);
      arrow.setAttribute('d', 'M210 50H' + (210 + neck) + 'V42L' + end + ' 56L' + (210 + neck) + ' 70V62H210Z');
    };
  }
  function makeEyePicture(parent) {
    var picture = svg(parent, 'svg', { 'class': 'wheel-eye', viewBox: '-50 -32 100 64', 'aria-hidden': 'true' }), pupil;
    svg(picture, 'path', { d: 'M-48 0Q0 -58 48 0Q0 58 -48 0Z', fill: '#fff', stroke: 'var(--own)', 'stroke-width': 4 });
    pupil = svg(picture, 'g', {});
    svg(pupil, 'circle', { r: 17, fill: 'var(--own)' });
    svg(pupil, 'circle', { r: 8, fill: '#14171a' });
    return function (answer) { pupil.setAttribute('transform', 'translate(' + (18 * limit(answer / 10, -1, 1)).toFixed(1) + ' 0)'); };
  }

  // The first looks after a jump, one below the other: what has reached the eye of the row of tiles. Returns draw(row, whether to mark the dark and the bright place).
  function makeArrival(parent, look, looksAt) {
    var SHOWN = [0, 1, 3, 5], TILE = 42, LEFT = 84, picture = svg(parent, 'svg', { 'class': 'wheel-arrival', viewBox: '0 0 420 118', 'aria-hidden': 'true' }), marks;
    var strips = SHOWN.map(function (m, line) {
      setText(svg(picture, 'text', { x: 0, y: 24 * line + 16 }), 'after ' + looksAt[m] + ' ms');
      return Array.from({ length: 8 }, function (_, n) { return svg(picture, 'rect', { x: LEFT + TILE * n, y: 24 * line, width: TILE + 0.4, height: 22 }); });
    });
    marks = svg(picture, 'g', {});
    [0, 2, 4, 6].forEach(function (n) {
      var x = LEFT + TILE * n + 8;
      svg(marks, 'path', { d: 'M' + x + ' 106h58m-9 -8l10 8l-10 8', fill: 'none', stroke: 'var(--own)', 'stroke-width': 4 });
    });
    return function (row, hasMarks) {
      strips.forEach(function (strip, line) {
        var seen = look.arrived(row, SHOWN[line]);
        strip.forEach(function (tile, n) { tile.setAttribute('fill', grayColour(seen[n % seen.length])); });
      });
      marks.setAttribute('visibility', hasMarks ? 'visible' : 'hidden');
    };
  }

  // A picture of the test, which repeats at its edges. Returns move(seconds).
  function makeOrdinary(parent, example, wayText) {
    var box = html(parent, 'div', 'wheel-ordinary'), view = html(box, 'div', 'wheel-photo'), canvas = document.createElement('canvas'), line, place = 0;
    var context = canvas.getContext('2d'), points = examplePage.bytes(example.points), image = context.createImageData(example.side, example.side), isMoving = example.speed !== 0;
    canvas.width = canvas.height = example.side;
    points.forEach(function (value, n) { image.data.set([value, value, value, 255], 4 * n); });
    context.putImageData(image, 0, 0);
    view.style.backgroundImage = 'url(' + canvas.toDataURL() + ')';
    view.setAttribute('role', 'img');
    view.setAttribute('aria-label', isMoving ? 'A random picture that moves' : 'A random picture that stands still');
    html(box, 'p', '', isMoving ? 'This picture really moves:' : 'This picture stands still:');
    html(box, 'b', '', isMoving ? wayText(example.speed) : '0 %');
    line = html(box, 'div', 'wheel-number');
    makeEyePicture(line)(example.answer);
    html(line, 'span', '', 'The blue eye says: ' + wayText(example.answer));
    return function (seconds) {
      place += DRIFT * example.speed / 100 * seconds;
      view.style.backgroundPosition = 100 * place / example.side + 'cqw 0';
    };
  }

  // Every order that all the eyes of the program judged, as tiles and numbers.
  function drawRows(parent, rows) {
    var table = html(parent, 'table', 'wheel-table'), head = html(table, 'tr');
    html(head, 'th', '', 'Still row');
    rows[0].answers.forEach(function (_, n) { html(head, 'th', '', n ? 'Eye ' + (n + 1) : 'Blue eye'); });
    rows.forEach(function (row) {
      var line = html(table, 'tr'), cell = html(line, 'td'), picture = svg(cell, 'svg', { viewBox: '0 0 160 20', 'aria-hidden': 'true' }), n;
      for (n = 0; n < 8; n++) svg(picture, 'rect', { x: 20 * n, y: 0, width: 20.4, height: 20, fill: grayColour(row.grays[n % row.grays.length]) });
      html(cell, 'small', '', row.name + ': ' + row.verdict);
      row.answers.forEach(function (answer) { html(line, 'td', '', signedText(answer)); });
    });
  }

  function show(root, data) {
    var dice = makeDice(), look = makeEye(data.eye), clear = data.nearlyStill, ordinary = data.ordinary, painted = data.painted[0], grays = painted.grays, first = indexOfDarkest(grays);
    var step = LOOK, order = FORWARDS, view = examplePage.prefersStillness() ? SOFT : ALL, isColoured = true;
    var best = null, isByHand = false;                       // the visitor's best answer; painted is the last painter that finished
    var judged = null, answer = painted.answer, learning = null, outcome = '';
    var words, next, story, layout, side, picture, ordinaryBox, moving, eyeBox, whyBox, whyText, graysBox, more, orderBar, colourBar, orderButtons, viewButtons, colourButtons;
    var stage, status, number, way, meaning, drawGauge, drawEye, drawArrival, sliders, painterBest, yourBest, box, wake;

    function wayText(value) { return percentText(value) + (value >= clear ? ' to the right →' : value <= -clear ? ' to the left ←' : ', nearly still'); }

    // The tiles that repeat, from the darkest: the four grays forwards, reversed, or forwards and reversed in turn.
    function row() {
      var forwards = grays.map(function (_, n) { return grays[(first + n) % 4]; }), reversed = [forwards[0], forwards[3], forwards[2], forwards[1]];
      return order === FORWARDS ? forwards : order === REVERSED ? reversed : forwards.concat(reversed);
    }
    // The same row, beginning where the painter's network begins, so that the eye gets the picture of the program.
    function tiles() { return row().map(function (_, n, all) { return all[(n - first + all.length) % all.length]; }); }
    function tileWidth() { return dice.within(data.eye.tiles[0], data.eye.tiles[1]); }

    // The mean answer of the eye to the same jumps as in the program, a few at a time.
    function judge() {
      judged = { tiles: tiles(), looks: 0, sum: 0 };
      dice.start(77);
    }
    function lookOnce() {
      judged.sum += 100 * look(judged.tiles, tileWidth(), dice);
      if (++judged.looks < data.judge) { if (judged.looks >= FIRST_LOOKS) answer = judged.sum / judged.looks; return; }
      answer = judged.sum / judged.looks;
      judged = null;
      if (learning && learning.round === 0) learning.before = answer;
      else if (learning) finish();
      else if (isByHand && answer > (best || 0)) best = answer;
    }
    function finish() {
      outcome = 'At the start the blue eye said ' + signedText(learning.before) + ' %, now ' + signedText(answer) + ' %. ' + (answer < clear ? 'This time the painter hardly fools the eye.'
        : isSnakeOrder(grays) ? 'The painter found black, dark gray, white, light gray. Nobody told it, and in this order many people see such wheels turn.' : 'The painter found other grays this time, and they fool the blue eye, too.');
      painted = { grays: grays.slice(), answer: answer };
      learning = null;
    }
    // One look of a painter that learns, and after each round of looks new grays.
    function practiseOnce() {
      if (learning.look === 0) dice.start(1000000 + learning.seed * 100000 + learning.round);
      learning.sum += 100 * look(grays, tileWidth(), dice, learning.slopes);
      if (++learning.look < data.jumps) return;
      learning.painter.learn(learning.slopes.map(function (slope) { return slope / data.jumps; }));
      grays = learning.painter.paint();
      first = indexOfDarkest(grays);
      learning.answers = learning.answers.concat(learning.sum / data.jumps).slice(-10);
      answer = learning.answers.reduce(function (sum, value) { return sum + value; }, 0) / learning.answers.length;
      learning.look = learning.sum = 0;
      learning.slopes = [0, 0, 0, 0];
      if (++learning.round === data.practice) judge();
    }

    function startPainter() {
      var painter = makePainter();
      learning = { painter: painter, seed: Math.floor(1e6 * Math.random()), round: 0, look: 0, sum: 0, slopes: [0, 0, 0, 0], answers: [] };
      choose(painter.paint(), FORWARDS, false);
    }
    // While the visitor moves a slider, the row keeps its beginning.
    function choose(newGrays, newOrder, isHand) {
      grays = newGrays.slice();
      if (!isHand) first = indexOfDarkest(grays);
      order = newOrder;
      isByHand = isHand;
      judge();
      draw();
    }
    function pressNext() {
      step = step === YOU ? PAINTER : step + 1;
      if (step === PAINTER) startPainter(); else draw();
      story.scrollIntoView({ block: innerWidth > 820 ? 'nearest' : 'start' });
    }

    function seesOrdinaryPicturesWell() { return ordinary.correctWays >= 0.9 * ordinary.pictures && ordinary.stillError < clear; }
    function storyText() {
      if (step === LOOK) return 'Look beside the wheels and let your eyes jump about. Do the wheels turn? Not everybody sees it. To check that they stand still, cover most of the tiles.';
      if (step === ORDINARY) return 'The blue eye is a neural network. It learned to see movement from random pictures and never saw a wheel. ' + (seesOrdinaryPicturesWell() ? 'It sees which ordinary pictures move, and that the others stand nearly still.' : 'It is not a good judge of ordinary pictures.');
      if (step === FOOLED) return 'Now the blue eye looks at the still wheels. The right answer is 0 %. ' + (Math.abs(answer) < clear ? 'This time it is hardly fooled.' : 'But it says that they turn!');
      if (step === PAINTER) return outcome && !learning ? outcome : 'A second network, the painter, chooses the four grays. It starts with random ones and learns only one thing: to make the blue eye say “this moves to the right”.';
      return yourText();
    }
    function yourText() {
      var painterText = signedText(painted.answer) + ' %';
      if (judged) return 'The blue eye is looking …';
      if (isItsOwnMirrorImage(tiles())) return 'This row looks the same in a mirror. The blue eye is built to say 0 to it, apart from chance. Do the wheels stop for you, too?';
      if (order === REVERSED) return 'The same four grays, reversed.' + (Math.abs(answer) >= clear ? ' The blue eye sees movement to the ' + (answer > 0 ? 'right' : 'left') + '. Do the wheels turn the other way for you, too?' : '');
      if (!isByHand) return 'Your turn: reverse the order of the grays, or move the sliders. Can you fool the blue eye more than the painter does?';
      return answer <= -clear ? 'The blue eye sees movement to the left. Only “to the right” counts, and there the painter has ' + painterText + '.'
        : signedText(answer) === signedText(painted.answer) ? 'You fool the blue eye as much as the painter does. Can you do better?'
        : answer > painted.answer ? 'You fool the blue eye more than the painter does: ' + signedText(answer) + ' % against ' + painterText + '!' : 'The painter fools the blue eye more: ' + painterText + '. Can you do better?';
    }
    function nextText() {
      return ['Ask a network that sees movement', 'Show it the still wheels', 'Who found these four grays?', 'Now change the grays yourself', 'Let a new painter try'][step];
    }

    function draw() {
      var shown = row(), wheel = tiles(), isFooledRight = isSnakeOrder(grays) && order === FORWARDS, n;
      for (n = 0; n < SLOTS; n++) {
        setColour('--tile' + n, (isColoured ? blueOrGold : grayColour)(wheel[n % wheel.length]));
        setColour('--gray' + n, grayColour(shown[n % shown.length]));
      }
      sliders.forEach(function (slider, n) {
        var gray = grays[(first + n) % 4];
        if (+slider.input.value !== Math.round(100 * gray)) slider.input.value = Math.round(100 * gray);
        setText(slider.value, Math.round(100 * gray) + ' %');
        if (slider.swatch.style.background !== grayColour(gray)) slider.swatch.style.background = grayColour(gray);
      });
      layout.classList.toggle('wheel-alone', step === LOOK);
      picture.hidden = step === ORDINARY;
      ordinaryBox.hidden = step !== ORDINARY;
      eyeBox.hidden = step < FOOLED;
      whyBox.hidden = step !== FOOLED;
      graysBox.hidden = orderBar.hidden = colourBar.hidden = more.hidden = step !== YOU;
      setText(status, learning ? 'Round ' + learning.round + ' of ' + data.practice + ': the painter changes the grays. The wheels never turn.' : 'Nothing moves here.' + (isColoured ? ' Blue stands for dark gray, gold for light gray.' : ''));
      stage.className = 'wheel-stage ' + ['', 'wheel-covered', 'wheel-soft'][view];
      examplePage.press(orderButtons, isByHand ? -1 : isSame(grays, SYMMETRIC) ? SYMMETRIC_BUTTON : order);
      examplePage.press(viewButtons, view);
      examplePage.press(colourButtons, isColoured ? 0 : 1);
      setText(number, percentText(answer));
      setText(way, answer >= clear ? 'to the right →' : answer <= -clear ? '← to the left' : 'nearly still');
      setText(meaning, (answer >= clear ? 'That is clockwise on the wheels. ' : answer <= -clear ? 'That is anticlockwise on the wheels. ' : '') + 'To ordinary still pictures it says ' + percentText(ordinary.stillError) + ' on average.');
      drawGauge(answer);
      drawEye(answer);
      drawArrival(shown, isFooledRight);
      setText(whyText, isFooledRight ? 'So dark grows from black into the dark gray, and bright from white into the light gray: both to the right.' : '');
      setText(painterBest, signedText(painted.answer) + ' %');
      setText(yourBest, best === null ? '–' : signedText(best) + ' %');
      setText(words, storyText());
      setText(next, nextText());
      next.classList.toggle('wheel-waiting', !!learning);
      next.disabled = !!learning;
      wake();
    }
    function setColour(name, colour) { if (root.style.getPropertyValue(name) !== colour) root.style.setProperty(name, colour); }
    function note(parent, text) { return html(parent, 'p', 'wheel-note', text); }

    examplePage.heading(root, data.title, 'Nothing in this picture moves, and yet many people see the wheels turn.',
      painted.answer >= clear ? 'A neural network that learned to see movement, the blue eye, makes the same mistake. This page shows one possible reason.' : 'Does a neural network that learned to see movement, the blue eye, make the same mistake?');
    layout = html(root, 'div', 'wheel-layout');

    picture = examplePage.panel(layout, 'var(--orange)', 'The still wheels', '');
    picture.classList.add('wheel-picture');
    status = picture.lastChild;
    drawCover(picture);
    stage = html(picture, 'div');
    stage.setAttribute('role', 'img');
    stage.setAttribute('aria-label', 'Six wheels of rings of tiles in four shades that repeat. They stand still.');
    for (var wheel = 0; wheel < 6; wheel++) drawWheel(stage);
    orderBar = html(picture, 'div', 'page-bar');
    orderButtons = examplePage.buttons(orderBar, 'Order', ['the painter’s', 'reversed', 'every second four reversed', 'black, gray, white, gray'], function (n) {
      choose(n === SYMMETRIC_BUTTON ? SYMMETRIC : painted.grays, n === SYMMETRIC_BUTTON ? FORWARDS : n, false);
    });
    box = html(picture, 'div', 'page-bar');
    viewButtons = examplePage.buttons(box, 'Show', ['all tiles', 'cover most tiles', 'softer'], function (n) { view = n; draw(); });
    colourButtons = examplePage.buttons(box, 'In', ['colour', 'gray'], function (n) { isColoured = n === 0; draw(); });
    colourBar = colourButtons[0].parentNode;

    ordinaryBox = examplePage.panel(layout, 'var(--orange)', 'Two ordinary pictures', '100 % is the fastest movement that the blue eye knows. The page moves the first picture more slowly than the blue eye saw it.');
    ordinaryBox.classList.add('wheel-picture');
    box = html(ordinaryBox, 'div', 'wheel-pair');
    moving = ordinary.examples.map(function (example) { return makeOrdinary(box, example, wayText); })[0];
    note(ordinaryBox, 'The test: ' + ordinary.pictures + ' new pictures that move and ' + ordinary.pictures + ' that stand still. The blue eye was right about right or left for ' + ordinary.correctWays + ' of ' + ordinary.pictures +
      ', and its speed was wrong by ' + percentText(ordinary.speedError) + ' on average. To still pictures it said ' + percentText(ordinary.stillError) + ' on average.');

    side = html(layout, 'div', 'wheel-side');
    story = html(side, 'section', 'wheel-story');
    words = examplePage.lesson(story);
    next = html(story, 'button', 'page-next page-next-fixed');
    next.onclick = pressNext;

    eyeBox = examplePage.panel(side, 'var(--blue)', 'What the blue eye says', '');
    eyeBox.classList.add('wheel-answer');
    eyeBox.lastChild.remove();
    box = html(eyeBox, 'div', 'wheel-number');
    drawEye = makeEyePicture(box);
    number = html(box, 'b');
    way = html(box, 'span');
    meaning = html(eyeBox, 'p', 'wheel-meaning');
    drawGauge = makeGauge(eyeBox);

    whyBox = examplePage.panel(side, 'var(--blue)', 'One possible reason', 'The blue eye gets black and white first, the grays a little later: this delay is built in. What it has got after a jump:');
    whyBox.classList.add('wheel-why');
    drawArrival = makeArrival(whyBox, look, data.eye.looksAt);
    whyText = html(whyBox, 'p');

    graysBox = examplePage.panel(side, 'var(--green)', 'Can you fool it more?', 'Four grays repeat. 0 % is black, 100 % is white.');
    graysBox.classList.add('wheel-grays');
    sliders = grays.map(function (_, n) {
      var line = html(graysBox, 'label', 'wheel-slider'), swatch = html(line, 'i'), input = html(line, 'input');
      input.type = 'range';
      input.max = 100;
      input.setAttribute('aria-label', 'Gray of tile ' + (n + 1));
      input.oninput = function () { choose(grays.map(function (gray, k) { return k === (first + n) % 4 ? input.value / 100 : gray; }), FORWARDS, true); };
      return { swatch: swatch, input: input, value: html(line, 'span') };
    });
    box = html(graysBox, 'div', 'wheel-best');
    html(box, 'span', '', 'The painter');
    painterBest = html(box, 'b');
    html(box, 'span', '', 'Your best');
    yourBest = html(box, 'b');

    more = html(root, 'div', 'page-panels wheel-more');
    box = examplePage.panel(more, 'var(--line)', 'How it works', 'The blue eye gets no wheel, but the flat row of gray tiles above its arrow. To the right in the row is clockwise on the wheels.');
    note(box, 'It has ' + data.eyeWeights.toLocaleString('en-US') + ' weights and learned from ' + data.lessons.toLocaleString('en-US') + ' looks at random clouds, mosaics, bars and leaves, moving or still. Each number is the average of ' + data.judge + ' looks, each after a jump of the eye.');
    note(box, 'Three things are built in, not learned: black and white arrive sooner than grays, because the brains of monkeys answer them sooner; the picture is then blurred; and a row that looks the same in a mirror gets 0, apart from chance. Which order of the grays wins was not built in.');
    note(box, 'So the delay may be a reason in people, too, but this page cannot prove it.');
    note(box, 'The colours are decoration, each as bright as its gray. The painter has ' + data.painterWeights + ' weights and learns here, in your browser.');
    box = examplePage.panel(more, 'var(--line)', 'Is it luck?', 'Three more eyes learned from other random pictures. Their answers in %; − is to the left.');
    drawRows(box, data.rows);
    note(box, 'Two painters practised with each eye: ' + data.painted.filter(function (painter) { return isSnakeOrder(painter.grays); }).length + ' of ' + data.painted.length + ' found black, dark gray, white, light gray.');
    examplePage.reference(root, ['Akiyoshi Kitaoka’s ', ['Rotating Snakes', 'http://www.psy.ritsumei.ac.jp/akitaoka/rotsnakee.html'], ' made this kind of picture famous. Two papers behind the blue eye: Conway, Kitaoka, Yazdanbakhsh, Pack and Livingstone (2005) measured that ',
      ['strong contrast is answered sooner', 'https://doi.org/10.1523/JNEUROSCI.1084-05.2005'], '; Backus and Oruç (2005) explain ', ['why that can look like movement', 'https://doi.org/10.1167/5.11.10'], '.']);

    wake = examplePage.frameLoop(function () { return !!(judged || learning) || step === ORDINARY && !examplePage.prefersStillness(); }, function (seconds) {
      var end = performance.now() + WORK_MS;
      if (step === ORDINARY) moving(seconds);
      while ((judged || learning) && performance.now() < end) { if (judged) lookOnce(); else practiseOnce(); }
      draw();
    });
    draw();
  }

  return { show: show };
}());
