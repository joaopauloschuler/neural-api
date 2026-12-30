// Wheels that stand still, a network that sees movement in them, and a painter that learns to fool it:
// wheelView.show(element, data) is the only entry. data is what StillWheelsThatTurn.lpr writes.
var wheelView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var RINGS = 7, TILES = 48, SLOTS = 8, RING_STEP = 0.8;    // a wheel; the pattern repeats after 4 or 8 tiles; from a ring to the next one inside
  var FORWARDS = 0, MIRRORED = 1, ALL = 0, SOFT = 2;        // buttons
  var SYMMETRIC = [0, 0.5, 1, 0.5];
  var CLEAR = 1.5, MOST = 15;                               // %: less can be chance; the end of the scale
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

    return function (grays, tile, dice, slopes) {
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
        // On through the fields and the gate to the grays.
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
    };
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
  function wayText(answer) { return answer >= CLEAR ? 'to the right →' : answer <= -CLEAR ? '← to the left' : 'hardly any movement'; }
  function isSame(some, others) { return some.every(function (gray, n) { return Math.abs(gray - others[n]) < 0.005; }); }
  // Black, dark gray, white, light gray, beginning anywhere.
  function isSnakeOrder(grays) {
    var first = grays.indexOf(Math.min.apply(null, grays)), next = [0, 1, 2, 3].map(function (n) { return grays[(first + n) % 4]; });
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

  // Every order that all the eyes of the program judged, as tiles and numbers.
  function drawRows(parent, rows) {
    var table = html(parent, 'table', 'wheel-table'), head = html(table, 'tr');
    html(head, 'th', '', 'Tiles');
    rows[0].answers.forEach(function (_, n) { html(head, 'th', '', 'Eye ' + (n + 1)); });
    rows.forEach(function (row) {
      var line = html(table, 'tr'), picture = svg(html(line, 'td'), 'svg', { viewBox: '0 0 160 20', role: 'img', 'aria-label': row.name }), n;
      for (n = 0; n < 8; n++) svg(picture, 'rect', { x: 20 * n, y: 0, width: 20.4, height: 20, fill: grayColour(row.grays[n % row.grays.length]) });
      row.answers.forEach(function (answer) { html(line, 'td', '', signedText(answer)); });
    });
  }

  function show(root, data) {
    var dice = makeDice(), look = makeEye(data.eye), painted = data.painted[0], grays = painted.grays, order = FORWARDS, view = examplePage.prefersStillness() ? SOFT : ALL, isColoured = true;
    var best = null, isByHand = false;                       // the visitor's best answer; painted is the last painter that finished
    var judged = null, answer = painted.answer, learning = null, story = '';
    var play, orderButtons, viewButtons, colourButtons, grayButtons, stage, status, number, way, meaning, drawGauge, drawEye, sliders, painterBest, yourBest, lesson, box, bar, wake;

    // The tiles that repeat: the four grays forwards, mirrored, or forwards and mirrored in turn.
    function tiles() {
      return order === FORWARDS ? grays : order === MIRRORED ? grays.slice().reverse() : grays.concat([grays[0], grays[3], grays[2], grays[1]]);
    }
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
      story = 'From ' + signedText(learning.before) + ' % to ' + signedText(answer) + ' %. ' + (answer < CLEAR ? 'This time the painter hardly fools the eye.'
        : isSnakeOrder(grays) ? 'The painter found black, dark gray, white, light gray: in this order many people see such wheels turn.' : 'The painter found other grays this time, and they fool the eye, too.');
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
      learning.answers = learning.answers.concat(learning.sum / data.jumps).slice(-10);
      answer = learning.answers.reduce(function (sum, value) { return sum + value; }, 0) / learning.answers.length;
      learning.look = learning.sum = 0;
      learning.slopes = [0, 0, 0, 0];
      if (++learning.round === data.practice) judge();
    }

    function startOrStop() {
      if (learning) { learning = null; story = 'You stopped the painter.'; judge(); draw(); return; }
      var painter = makePainter();
      learning = { painter: painter, seed: Math.floor(1e6 * Math.random()), round: 0, look: 0, sum: 0, slopes: [0, 0, 0, 0], answers: [] };
      grays = painter.paint();
      order = FORWARDS;
      isByHand = false;
      story = '';
      judge();
      draw();
    }
    function choose(newGrays, newOrder, isHand) {
      learning = null;
      grays = newGrays.slice();
      order = newOrder;
      isByHand = isHand;
      story = '';
      judge();
      draw();
    }

    function lessonText() {
      var painterText = signedText(painted.answer) + ' %';
      if (learning) return 'The painter tries grays and asks the eye, again and again. It wants to hear only one thing: this moves to the right.';
      if (story) return story;
      if (judged) return 'The eye is looking …';
      if (isItsOwnMirrorImage(tiles())) return 'These tiles look the same in a mirror, so the eye says nearly 0. The small rest is chance. Do the wheels stop for you, too?';
      if (order === MIRRORED) return 'The same four grays, the other way round.' + (Math.abs(answer) >= CLEAR ? ' The eye sees movement to the ' + (answer > 0 ? 'right' : 'left') + '. Do the wheels turn the other way for you, too?' : '');
      if (isByHand) return answer <= -CLEAR ? 'The eye sees movement to the left. Only “to the right” counts, and there the painter has ' + painterText + '.'
        : signedText(answer) === signedText(painted.answer) ? 'You fool the eye as much as the painter does. Can you do better?'
        : answer > painted.answer ? 'You fool the eye more than the painter does: ' + signedText(answer) + ' % against ' + painterText + '!' : 'The painter still fools the eye more: ' + painterText + '. Can you do better?';
      if (isSame(grays, painted.grays)) return answer >= CLEAR ? 'The tiles stand still, and yet the eye says that they move, a little. The painter found these four grays by itself, only by trying to fool the eye.' : 'The painter tried to find four grays that fool the eye. This time it hardly worked.';
      return Math.abs(answer) < CLEAR ? 'These grays hardly fool the eye.' : 'These grays fool the eye.';
    }

    function draw() {
      var row = tiles(), n;
      for (n = 0; n < SLOTS; n++) {
        setColour('--tile' + n, (isColoured ? blueOrGold : grayColour)(row[n % row.length]));
        setColour('--gray' + n, grayColour(row[n % row.length]));
      }
      sliders.forEach(function (slider, n) {
        if (+slider.input.value !== Math.round(100 * grays[n])) slider.input.value = Math.round(100 * grays[n]);
        setText(slider.value, Math.round(100 * grays[n]) + ' %');
        if (slider.swatch.style.background !== grayColour(grays[n])) slider.swatch.style.background = grayColour(grays[n]);
      });
      setText(play, learning ? '■ Stop' : '▶ Let the painter learn');
      setText(status, learning && learning.round === data.practice ? 'The new grays are ready. The eye looks once more.' : learning && learning.round ? 'The grays are changing: round ' + learning.round + ' of ' + data.practice + '. Judge the wheels when it is over.'
        : learning ? 'It starts from random grays.' : 'They stand still. Look beside them and let your eyes jump about. Not everybody sees them turn.');
      stage.className = 'wheel-stage ' + ['', 'wheel-covered', 'wheel-soft'][view];
      examplePage.press(orderButtons, order);
      examplePage.press(viewButtons, view);
      examplePage.press(colourButtons, isColoured ? 0 : 1);
      examplePage.press(grayButtons, isSame(grays, painted.grays) ? 0 : isSame(grays, SYMMETRIC) ? 1 : -1);
      setText(number, percentText(answer));
      setText(way, wayText(answer));
      setText(meaning, (answer >= CLEAR ? 'Clockwise on the wheels. ' : answer <= -CLEAR ? 'Anticlockwise on the wheels. ' : '') + '100 % is the fastest movement that it knows, 0 % is standing still.');
      drawGauge(answer);
      drawEye(answer);
      setText(painterBest, signedText(painted.answer) + ' %');
      setText(yourBest, best === null ? '–' : signedText(best) + ' %');
      setText(lesson, lessonText());
      wake();
    }
    function setColour(name, colour) { if (root.style.getPropertyValue(name) !== colour) root.style.setProperty(name, colour); }
    function note(parent, text) { html(parent, 'p', 'wheel-note', text); }

    examplePage.heading(root, 'Still wheels that turn', 'These wheels stand still, and yet many people see them turn. Two neural networks play with them: an eye that sees movement, and a painter that tries to fool it.');
    bar = html(root, 'div', 'page-bar');
    play = html(html(bar, 'div'), 'button', 'page-play');
    play.onclick = startOrStop;
    orderButtons = examplePage.buttons(bar, 'Order of the tiles', ['Forwards', 'Mirrored', 'Every second group mirrored'], function (n) { choose(grays, n, isByHand); });

    lesson = examplePage.lesson(root);

    bar = html(root, 'div', 'page-panels wheel-panels');
    box = examplePage.panel(bar, 'var(--blue)', 'What the eye says', '');
    box.classList.add('wheel-answer');
    box.lastChild.remove();
    stage = html(box, 'div', 'wheel-number');
    drawEye = makeEyePicture(stage);
    number = html(stage, 'b');
    way = html(stage, 'span');
    meaning = html(box, 'p', 'wheel-meaning');
    drawGauge = makeGauge(box);

    box = examplePage.panel(bar, 'var(--orange)', 'What you see', '');
    box.classList.add('wheel-picture');
    status = box.lastChild;
    drawCover(box);
    stage = html(box, 'div');
    stage.setAttribute('role', 'img');
    stage.setAttribute('aria-label', 'Six wheels of rings of tiles in four shades that repeat. They stand still.');
    for (var wheel = 0; wheel < 6; wheel++) drawWheel(stage);
    box = html(box, 'div', 'page-bar');
    viewButtons = examplePage.buttons(box, 'Show', ['All', 'A few tiles', 'Softer'], function (n) { view = n; draw(); });
    colourButtons = examplePage.buttons(box, 'In', ['colour', 'gray'], function (n) { isColoured = n === 0; draw(); });

    box = examplePage.panel(bar, 'var(--green)', 'Can you fool it more?', 'Choose four grays that make the eye see as much movement to the right as you can. 0 % is black, 100 % is white.');
    box.classList.add('wheel-grays');
    sliders = grays.map(function (_, n) {
      var line = html(box, 'label', 'wheel-slider'), swatch = html(line, 'i'), input = html(line, 'input');
      input.type = 'range';
      input.max = 100;
      input.setAttribute('aria-label', 'Gray of tile ' + (n + 1));
      input.oninput = function () { choose(grays.map(function (gray, k) { return k === n ? input.value / 100 : gray; }), FORWARDS, true); };
      return { swatch: swatch, input: input, value: html(line, 'span') };
    });
    grayButtons = examplePage.buttons(html(box, 'div', 'page-bar'), 'Start from', ['the painter’s', 'black, gray, white, gray'], function (n) { choose(n ? SYMMETRIC : painted.grays, FORWARDS, false); });
    box = html(box, 'div', 'wheel-best');
    html(box, 'span', '', 'The painter');
    painterBest = html(box, 'b');
    html(box, 'span', '', 'Your best');
    yourBest = html(box, 'b');

    bar = html(root, 'div', 'page-panels wheel-more');
    box = examplePage.panel(bar, 'var(--line)', 'Is it true that they stand still?', 'Put a finger or the mouse pointer on the edge of a tile, or show only a few tiles. The page draws the wheels anew only when their colours change. If they make you dizzy, take “Softer”.');
    note(box, 'The eye is a network of ' + data.eyeWeights.toLocaleString('en-US') + ' weights. It learned from ' + data.lessons.toLocaleString('en-US') + ' looks at random clouds, mosaics, bars and leaves, moving or still, and never got anything that repeats. Here it gets no wheel, but the flat row of gray tiles above its arrow, right after a jump of the eye. To the right in the row is clockwise on the wheels. The number is the mean of ' + data.judge + ' jumps.');
    note(box, 'Two things are built in, not learned: strong contrast reaches the network sooner than weak contrast, as in the brains of monkeys, and behind that it sees the tiles blurred. Which order of the grays wins was not built in.');
    note(box, 'The colours are decoration, each as bright as its gray. Both networks know only the grays. The painter has ' + data.painterWeights + ' weights and learns here, in your browser, from new random grays each time.');
    box = examplePage.panel(bar, 'var(--line)', 'All ' + data.rows[0].answers.length + ' eyes of the program', 'Each learned from other random pictures. Their answers in %; − is to the left.');
    drawRows(box, data.rows);
    note(box, data.painted.filter(function (painter) { return isSnakeOrder(painter.grays); }).length + ' of ' + data.painted.length + ' painters of the program arrived at black, dark gray, white, light gray. The page uses eye 1.');
    examplePage.reference(root, ['Akiyoshi Kitaoka’s ', ['Rotating Snakes', 'http://www.psy.ritsumei.ac.jp/akitaoka/rotsnakee.html'], ' made this kind of picture famous. Two papers behind the eye: Conway, Kitaoka, Yazdanbakhsh, Pack and Livingstone (2005) measured that ',
      ['strong contrast is answered sooner', 'https://doi.org/10.1523/JNEUROSCI.1084-05.2005'], '; Backus and Oruç (2005) explain ', ['why that can look like movement', 'https://doi.org/10.1167/5.11.10'], '.']);

    wake = examplePage.frameLoop(function () { return !!(judged || learning); }, function () {
      var end = performance.now() + WORK_MS;
      while ((judged || learning) && performance.now() < end) { if (judged) lookOnce(); else practiseOnce(); }
      draw();
    });
    draw();
  }

  return { show: show };
}());
