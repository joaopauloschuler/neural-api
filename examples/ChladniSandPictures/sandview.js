// Shows sand that hops into a picture on a shaking plate: sandView.show(element, data) is the only entry.
// data is what WritePage in ChladniSandPictures.lpr writes. makePlate, makeNetwork and makeSand follow Shake, Think and Gather there.
var sandView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var WIDE = 640, HIGH = 540;                                // the scene; all lengths below are in its units
  var PLATE = { middle: 320, front: 408, width: 580, height: 334, narrowing: 0.3 }, BED = { middle: 378, front: 524, width: 430, height: 84, narrowing: 0.3 };
  var EDGE = 9, GRAIN = 2.7, STROKE = 14;                     // the thickness of the plate, the size of a grain, how far a shaker moves
  var QUIET = [30, 44, 58], LOUD = [205, 62, 52], LOUDEST = 1.7;     // colours of the plate, and the shaking that gets the second one
  var SLOW_HOPS = 20, FAST_HOPS = 100, SLOW_SECONDS = 3;     // hops in a second: first slow enough to watch, then faster
  var NOTE_TURNS = [0.9, 1.2, 1.6];                          // how often a shaker goes up and down in a second for each note, slowed down
  var THINK_SECONDS = 0.12;                                  // so often the network answers while the visitor draws
  var DRAWINGS = ['A heart', 'A fish', 'Fine stripes', 'Empty'];

  // ---- the plate, the network and the sand ----

  // drive: for each of the three notes the real parts of all shakers, then the imaginary parts.
  function makePlate(data) {
    var ripples = examplePage.singles(data.ripples), side = data.side, grid = data.grid, shakers = side * side, places = grid * grid, cell = grid / side;
    var far = new Uint16Array(places * shakers), p, s, across, down;
    for (p = 0; p < places; p++) for (s = 0; s < shakers; s++) {
      across = Math.floor(Math.abs(p % grid + 0.5 - (s % side + 0.5) * cell));
      down = Math.floor(Math.abs(Math.floor(p / grid) + 0.5 - (Math.floor(s / side) + 0.5) * cell));
      far[p * shakers + s] = down * grid + across;
    }
    // The power of the shaking at every place, divided by its mean over the plate.
    return function shake(drive) {
      var power = new Float64Array(places), mean = 0, v, re, im, real, imaginary, a, b, at;
      for (v = 0; v < data.chord.length; v++) for (p = 0; p < places; p++) {
        re = 0; im = 0;
        for (s = 0; s < shakers; s++) {
          at = 2 * v * places + far[p * shakers + s];
          real = ripples[at]; imaginary = ripples[at + places];
          a = drive[2 * v * shakers + s]; b = drive[(2 * v + 1) * shakers + s];
          re += real * a - imaginary * b;
          im += real * b + imaginary * a;
        }
        power[p] += re * re + im * im;
      }
      for (p = 0; p < places; p++) mean += power[p] / places;
      return power.map(function (value) { return value / mean; });
    };
  }

  // The layers of NewNet in the program. Returns a function that turns a picture into a drive.
  function makeNetwork(data) {
    var side = data.side, cell = data.grid / side, seenDepth = cell * cell + data.notes, layers = data.layers.slice(), blocks = [], first, corner, last, k;
    function next(depth, size, outputs, activation) {
      return exampleNet.load([Object.assign({ kind: 'convolution', activation: activation, width: side, height: side, depth: depth, size: size, padding: (size - 1) / 2, stride: 1,
        outputs: side * side * outputs }, layers.shift())]);
    }
    first = next(seenDepth, 3, data.width, 'linear');
    corner = exampleNet.fromSteps(layers.shift());
    for (k = 0; k < data.blocks; k++) blocks.push([next(data.width, 3, data.width, 'relu'), next(data.width, 1, data.width, 'linear')]);
    last = next(data.width, 1, 2 * data.notes, 'linear');
    return function think(picture) {
      var seen = new Float32Array(side * side * seenDepth), drive = new Float32Array(2 * data.chord.length * side * side), way, outputs;
      picture.forEach(function (value, p) {
        var x = p % data.grid, y = Math.floor(p / data.grid);
        seen[(Math.floor(y / cell) * side + Math.floor(x / cell)) * seenDepth + y % cell * cell + x % cell] = value - 0.15;
      });
      for (k = 0; k < side * side; k++) data.chord.forEach(function (note) { seen[k * seenDepth + cell * cell + note] = 1; });
      way = first(seen).map(function (value, n) { return value + corner[n]; });
      blocks.forEach(function (block) {
        block[1](block[0](way)).forEach(function (value, n) { way[n] += value; });
      });
      outputs = last(way.map(function (value) { return Math.max(0, value); }));
      data.chord.forEach(function (note, v) {
        for (k = 0; k < side * side; k++) {
          drive[2 * v * side * side + k] = outputs[k * 2 * data.notes + 2 * note];
          drive[(2 * v + 1) * side * side + k] = outputs[k * 2 * data.notes + 2 * note + 1];
        }
      });
      return drive;
    };
  }

  function makeSand(data) {
    var grid = data.grid, count = data.grains, sand = { x: new Float64Array(count), y: new Float64Array(count), oldX: new Float64Array(count), oldY: new Float64Array(count) };
    var onPlace = new Int32Array(grid * grid);
    function placeOf(k) { return Math.floor(sand.y[k] * grid) * grid + Math.floor(sand.x[k] * grid); }
    function inside(value) { return 0.9999 - Math.abs(0.9999 - Math.abs(value)); }   // the edges throw a grain back
    sand.strew = function () {
      onPlace.fill(0);
      for (var k = 0; k < count; k++) {
        sand.x[k] = sand.oldX[k] = Math.random();
        sand.y[k] = sand.oldY[k] = Math.random();
        onPlace[placeOf(k)]++;
      }
    };
    sand.hop = function (power) {
      var k, p, way, far;
      sand.oldX.set(sand.x);
      sand.oldY.set(sand.y);
      for (k = 0; k < count; k++) {
        p = placeOf(k);
        if (power[p] < data.still && onPlace[p] <= data.full) continue;
        way = 2 * Math.PI * Math.random();
        far = data.hop * Math.max(0.15, Math.min(1.5, Math.sqrt(power[p]))) * (0.4 + 1.2 * Math.random());
        sand.x[k] = inside(sand.x[k] + far * Math.cos(way));
        sand.y[k] = inside(sand.y[k] + far * Math.sin(way));
        onPlace[p]--;
        onPlace[placeOf(k)]++;
      }
    };
    // How many of 100 grains lie on the picture.
    sand.share = function (picture) { return onPlace.reduce(function (sum, grains, p) { return sum + grains * picture[p]; }, 0) * 100 / count; };
    return sand;
  }

  // The same settings, but every shaker gets those of another one.
  function mixedUp(drive, shakers) {
    var order = Array.from({ length: shakers }, function (_, s) { return s; }), s, other, kept;
    for (s = shakers - 1; s > 0; s--) { other = Math.floor(Math.random() * s); kept = order[s]; order[s] = order[other]; order[other] = kept; }
    return drive.map(function (_, n) { return drive[n - n % shakers + order[n % shakers]]; });
  }

  // How many times as strongly the plate shakes around the picture as on it.
  function louderAround(power, picture) {
    var sums = [0, 0], counts = [0, 0];
    power.forEach(function (value, p) { sums[picture[p]] += value; counts[picture[p]]++; });
    return Math.sqrt(sums[0] / counts[0] / (sums[1] / counts[1]));
  }

  // ---- pictures of the visitor ----

  function brush(picture, grid, x, y, radius) {
    picture.forEach(function (_, p) {
      if (Math.hypot(p % grid + 0.5 - x, Math.floor(p / grid) + 0.5 - y) <= radius) picture[p] = 1;
    });
  }
  function drawing(number, grid) {
    var picture = new Uint8Array(grid * grid), n, t;
    for (n = 0; n < 200; n++) {
      t = n / 200 * 2 * Math.PI;
      if (number === 0) brush(picture, grid, 24 + 1.05 * 16 * Math.pow(Math.sin(t), 3), 22 - 1.05 * (13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)), 2);
      if (number === 1) brush(picture, grid, 26 + 16 * (Math.cos(t) - Math.sin(t) * Math.sin(t) / Math.SQRT2), 24 + 23 * Math.cos(t) * Math.sin(t), 1.9);
      if (number === 1 && n === 0) brush(picture, grid, 33, 21, 1.8);
    }
    if (number === 2) picture = picture.map(function (_, p) { return p % grid > 7 && p % grid < 40 && p > 7 * grid && p < 40 * grid && p % 3 === 0 ? 1 : 0; });
    return picture;
  }

  // ---- drawings ----

  // From a place (0 to 1, seen from above, 0 at the back) to the scene. size: how large things look there.
  function project(view, x, y) {
    var back = 1 - y, size = 1 / (1 + view.narrowing * back);
    return { x: view.middle + (x - 0.5) * view.width * size, y: view.front - view.height * back * (1 + view.narrowing) * size, size: size };
  }

  // The plate with its colours: dark where it is quiet, red where it shakes. Drawn once for each setting of the shakers.
  function paintPlate(canvas, scale, power, grid) {
    var small = document.createElement('canvas'), flat = document.createElement('canvas'), brushOf = canvas.getContext('2d'), pen = small.getContext('2d'), pixels, row, up, back, size, left, right;
    small.width = small.height = grid;
    flat.width = flat.height = 480;
    pixels = pen.createImageData(grid, grid);
    for (row = 0; row < grid * grid; row++) {
      size = power ? Math.min(1, Math.sqrt(power[row]) / LOUDEST) : 0;
      [0, 1, 2].forEach(function (n) { pixels.data[4 * row + n] = QUIET[n] + (LOUD[n] - QUIET[n]) * size; });
      pixels.data[4 * row + 3] = 255;
    }
    pen.putImageData(pixels, 0, 0);
    flat.getContext('2d').drawImage(small, 0, 0, 480, 480);
    brushOf.clearRect(0, 0, canvas.width, canvas.height);
    for (row = 0; row < PLATE.height * scale; row++) {
      up = (row + 0.5) / (PLATE.height * scale);
      back = up / (1 + PLATE.narrowing - PLATE.narrowing * up);
      size = 1 / (1 + PLATE.narrowing * back);
      brushOf.drawImage(flat, 0, Math.min(479, Math.floor((1 - back) * 480)), 480, 1, (PLATE.middle - PLATE.width / 2 * size) * scale, PLATE.front * scale - row - 1, PLATE.width * size * scale, 1.5);
    }
    left = (PLATE.middle - PLATE.width / 2) * scale;
    right = PLATE.width * scale;
    brushOf.fillStyle = '#9aa7b3';
    brushOf.fillRect(left, PLATE.front * scale, right, EDGE * scale);
    brushOf.fillStyle = '#d4dce3';
    brushOf.fillRect(left, PLATE.front * scale, right, 1.5 * scale);
  }

  function drawCat(parent) {
    var cat = svg(parent, 'g', { transform: 'translate(320 50)' }), parts = {}, side;
    svg(cat, 'path', { d: 'M70 24C120 24 104 -14 130 -20C146 -24 152 -10 142 -4', fill: 'none', stroke: '#e8893a', 'stroke-width': 13, 'stroke-linecap': 'round' });
    svg(cat, 'path', { d: 'M-78 26C-70 -6 70 -6 78 26Z', fill: '#d9772b' });
    parts.head = svg(cat, 'g', {});
    svg(parts.head, 'path', { d: 'M-47 -8L-46 -46L-18 -30Q0 -34 18 -30L46 -46L47 -8C47 14 26 25 0 25S-47 14 -47 -8Z', fill: '#e8893a' });
    svg(parts.head, 'path', { d: 'M-40 -24L-40 -37L-29 -30ZM40 -24L40 -37L29 -30Z', fill: '#f7b9b0' });
    svg(parts.head, 'path', { d: 'M0 -31V-20M-10 -30V-22M10 -30V-22M-46 -2L-37 0M46 -2L37 0', stroke: '#b35c16', 'stroke-width': 4, 'stroke-linecap': 'round' });
    svg(parts.head, 'ellipse', { cx: 0, cy: 14, rx: 21, ry: 11, fill: '#fbe6cf' });
    parts.eyes = svg(parts.head, 'g', {});
    for (side = -1; side <= 1; side += 2) {
      svg(parts.eyes, 'ellipse', { cx: 19 * side, cy: -6, rx: 11, ry: 11, fill: '#fff' });
      svg(parts.eyes, 'circle', { cx: 17 * side, cy: -1, r: 5.5, fill: '#15171a' });
    }
    parts.glad = svg(parts.head, 'path', { d: 'M-29 -2Q-19 -15 -9 -2M9 -2Q19 -15 29 -2', fill: 'none', stroke: '#15171a', 'stroke-width': 4, 'stroke-linecap': 'round' });
    svg(parts.head, 'path', { d: 'M-5 7H5L0 12Z', fill: '#c2255c' });
    svg(parts.head, 'path', { d: 'M-9 16Q-4 20 0 13Q4 20 9 16', fill: 'none', stroke: '#15171a', 'stroke-width': 2, 'stroke-linecap': 'round' });
    svg(parts.head, 'path', { d: 'M-24 12L-58 7M-24 16L-57 19M24 12L58 7M24 16L57 19', stroke: '#fff', 'stroke-width': 1.4 });
    svg(cat, 'path', { d: 'M-82 33a16 11 0 0 1 32 0zM50 33a16 11 0 0 1 32 0z', fill: '#fbe6cf', stroke: '#b35c16', 'stroke-width': 1.5 });
    parts.hearts = svg(cat, 'path', { d: 'M-92 -18c-7 -12 -23 -2 0 14c23 -16 7 -26 0 -14zM-66 -36c-4 -7 -14 -1 0 9c14 -10 4 -16 0 -9z', fill: '#ff6b81' });
    parts.puzzled = svg(cat, 'text', { x: -92, y: 4, 'font-size': 44, 'font-weight': 700, fill: '#ffd23e' });
    parts.puzzled.textContent = '?';
    return parts;
  }

  function drawMouse(parent) {
    var mouse = svg(parent, 'g', { transform: 'translate(66 474)' }), parts = {}, n;
    svg(mouse, 'path', { d: 'M-18 48C-60 52 -58 20 -46 14', fill: 'none', stroke: '#d99aa5', 'stroke-width': 4, 'stroke-linecap': 'round' });
    svg(mouse, 'path', { d: 'M-26 52C-32 14 -14 2 0 2S32 14 26 52Z', fill: '#a9b1bb' });
    svg(mouse, 'path', { d: 'M-20 24Q0 34 20 24L28 52H-28Z', fill: '#4d7fd1' });
    svg(mouse, 'circle', { cx: -20, cy: -24, r: 15, fill: '#a9b1bb' });
    svg(mouse, 'circle', { cx: -20, cy: -24, r: 9, fill: '#e6aab4' });
    svg(mouse, 'circle', { cx: 16, cy: -28, r: 15, fill: '#a9b1bb' });
    svg(mouse, 'circle', { cx: 16, cy: -28, r: 9, fill: '#e6aab4' });
    svg(mouse, 'path', { d: 'M-22 -6C-22 -26 14 -28 26 -10L38 2C36 10 12 12 0 12S-22 6 -22 -6Z', fill: '#bcc3cc' });
    svg(mouse, 'circle', { cx: 38, cy: 1, r: 4, fill: '#e2687c' });
    svg(mouse, 'circle', { cx: 14, cy: -9, r: 5.5, fill: '#15171a' });
    svg(mouse, 'circle', { cx: 15.5, cy: -11, r: 1.8, fill: '#fff' });
    svg(mouse, 'path', { d: 'M38 52V28L82 20V52Z', fill: '#59636d', stroke: '#2b3138', 'stroke-width': 2 });
    parts.levers = [48, 60, 72].map(function (x) { return svg(mouse, 'path', { stroke: '#ffd23e', 'stroke-width': 4, 'stroke-linecap': 'round', transform: 'translate(' + x + ' ' + (28 - (x - 38) * 0.18) + ')', d: 'M0 0V-14' }); });
    for (n = 0; n < 3; n++) svg(mouse, 'circle', { cx: 48 + 12 * n, cy: 40, r: 3, fill: ['#ff6b6b', '#ffd23e', '#69db7c'][n] });
    svg(mouse, 'path', { d: 'M12 26Q30 30 46 16', fill: 'none', stroke: '#a9b1bb', 'stroke-width': 8, 'stroke-linecap': 'round' });
    return parts;
  }

  // ---- the page ----

  function show(root, data) {
    var page = examplePage, grid = data.grid, shakers = data.side * data.side, shake = makePlate(data), think = makeNetwork(data), sand = makeSand(data);
    var cat = Uint8Array.from({ length: grid * grid }, function (_, p) { return data.cat[p / grid / 2 | 0][p % grid] === '#' ? 1 : 0; });
    var scene = 0, scenes, drive = null, power = null, own = drawing(0, grid), hops = data.hops, partOfHop = 0, seconds = 0, clock = 0, isChanged = false, sinceThought = 0, drawnFrom = null, cursor = { x: 24, y: 24 };
    var scale = Math.max(1, Math.min(2, window.devicePixelRatio || 1)), plate = document.createElement('canvas'), canvas, pen, stage, box, sceneBox, top, catParts, mouse, state;
    var story, title, texts, test, next, padBox, pad, padName, padHelp, drawingButtons, wake;

    function part(picture) { return 100 * picture.reduce(function (sum, value) { return sum + value; }, 0) / picture.length; }
    function percent(value) { return value.toFixed(0) + ' of 100 grains'; }
    function isHopping() { return hops < data.hops; }
    function wanted() { return scenes[scene].isOwn ? own : cat; }

    // null: the shakers stand still.
    function setShakers(newDrive) {
      drive = newDrive;
      power = drive && shake(drive);
      hops = drive ? 0 : data.hops;
      seconds = partOfHop = 0;
      paintPlate(plate, scale, power, grid);
    }
    function corners() {
      return new Float32Array(2 * data.chord.length * shakers).map(function (_, n) { return [0, data.side - 1, shakers - data.side, shakers - 1].indexOf(n) >= 0 ? 1 : 0; });
    }
    function hop() { sand.hop(power); hops++; }

    function drawShakers() {
      var heights = new Float32Array(shakers), most = 1e-9, s, v, re, im, size, turn, at, y;
      for (s = 0; s < shakers && drive; s++) {
        for (v = 0, size = 0; v < data.chord.length; v++) {
          re = drive[2 * v * shakers + s];
          im = drive[(2 * v + 1) * shakers + s];
          turn = 2 * Math.PI * NOTE_TURNS[v] * clock;
          heights[s] += re * Math.cos(turn) + im * Math.sin(turn);
          size += Math.hypot(re, im);
        }
        most = Math.max(most, size);
      }
      for (s = 0; s < shakers; s++) {
        at = project(BED, (s % data.side + 0.5) / data.side, (Math.floor(s / data.side) + 0.5) / data.side);
        y = at.y - 10 - STROKE * heights[s] / most;
        pen.fillStyle = '#5b6570';
        pen.fillRect(at.x - 2.5 * at.size, y, 5 * at.size, at.y + 6 - y);
        pen.fillStyle = '#c9771a';
        pen.beginPath(); pen.ellipse(at.x, y + 3 * at.size, 12 * at.size, 4 * at.size, 0, 0, 7); pen.fill();
        pen.fillStyle = '#ffb347';
        pen.beginPath(); pen.ellipse(at.x, y, 12 * at.size, 4 * at.size, 0, 0, 7); pen.fill();
      }
    }

    function drawScene() {
      var k, at, x, y, far, size;
      pen.setTransform(1, 0, 0, 1, 0, 0);
      pen.clearRect(0, 0, canvas.width, canvas.height);
      pen.setTransform(scale, 0, 0, scale, 0, 0);
      drawShakers();
      pen.drawImage(plate, 0, 0, WIDE, HIGH);
      pen.fillStyle = '#ffe6ae';
      for (k = 0; k < data.grains; k++) {
        x = sand.oldX[k] + (sand.x[k] - sand.oldX[k]) * partOfHop;
        y = sand.oldY[k] + (sand.y[k] - sand.oldY[k]) * partOfHop;
        far = Math.abs(sand.x[k] - sand.oldX[k]) + Math.abs(sand.y[k] - sand.oldY[k]);
        at = project(PLATE, x, y);
        size = GRAIN * at.size;
        pen.fillRect(at.x - size / 2, at.y - size / 2 - far * 900 * partOfHop * (1 - partOfHop), size, size);
      }
    }

    function drawPad() {
      var ink = pad.getContext('2d'), cell = pad.width / grid, picture = wanted(), p, isOwn = scenes[scene].isOwn;
      ink.fillStyle = '#15171a';
      ink.fillRect(0, 0, pad.width, pad.height);
      ink.fillStyle = '#ffe6ae';
      for (p = 0; p < picture.length; p++) if (picture[p]) ink.fillRect(p % grid * cell, Math.floor(p / grid) * cell, cell, cell);
      if (isOwn && document.activeElement === pad) {
        ink.strokeStyle = '#9ec5fe';
        ink.lineWidth = 2;
        ink.strokeRect((cursor.x - 1.5) * cell, (cursor.y - 1.5) * cell, 3 * cell, 3 * cell);
      }
    }

    // Everything but the pad, which changes only with the picture.
    function draw() {
      var current = scenes[scene], share = sand.share(wanted()), isCat = current.isCat && !isHopping() && share >= data.clear, lines = current.text(share, !isHopping());
      drawScene();
      setText(title, current.title);
      texts.forEach(function (e, n) { setText(e, lines[n] || ''); });
      setText(next, isHopping() && !current.isOwn && !current.isTest ? 'Skip' : current.next);
      setText(state, !drive ? 'The plate is still.' : (current.isPattern ? (isHopping() ? 'Hop ' + hops + ' of ' + data.hops : 'After ' + data.hops + ' hops') : (isHopping() ? 'Hop ' + hops + ': ' : '') + percent(share) + ' lie ' + (current.isOwn ? 'on your picture' : 'where the cat should be') + ' (strewn evenly: ' + part(wanted()).toFixed(0) + ')'));
      catParts.eyes.style.display = isCat ? 'none' : '';
      catParts.glad.style.display = catParts.hearts.style.display = isCat ? '' : 'none';
      catParts.puzzled.style.display = drive && !isHopping() && !isCat && !current.isOwn ? '' : 'none';
      mouse.levers.forEach(function (lever, n) { lever.setAttribute('d', 'M0 0L' + (drive ? 7 * Math.sin(5 * clock + 2 * n) : 0).toFixed(1) + ' -14'); });
      top.setAttribute('aria-label', 'A cat looks down on a steel plate with sand. A mouse below the plate moves levers. ' + state.textContent);
    }

    function goTo(number) {
      var current;
      scene = number;
      current = scenes[scene];
      isChanged = false;
      if (scene === 0) sand.strew();
      setShakers(current.drive());
      padBox.hidden = !current.hasPad;
      drawingButtons[0].parentNode.hidden = padHelp.hidden = !current.isOwn;
      setText(padName, current.isOwn ? 'Draw here' : 'The wanted picture');
      pad.classList.toggle('sand-pad-open', !!current.isOwn);
      if (current.isOwn) pad.tabIndex = 0; else pad.removeAttribute('tabindex');
      pad.setAttribute('aria-label', current.isOwn ? 'Your picture. Arrow keys move, the space bar draws.' : 'The wanted picture: the face of a cat.');
      test.hidden = !current.isTest;
      drawPad();
      draw();
      wake();
    }

    function move(passed) {
      sinceThought += passed;
      if (isChanged && sinceThought > THINK_SECONDS) {
        isChanged = false;
        sinceThought = 0;
        setShakers(part(own) > 0 ? think(own) : null);
      }
      if (isHopping()) {
        clock += passed;
        seconds += passed;
        partOfHop += passed * (seconds < SLOW_SECONDS ? SLOW_HOPS : FAST_HOPS);
        while (partOfHop >= 1 && isHopping()) { hop(); partOfHop--; }
        if (!isHopping()) partOfHop = 1;
      }
      draw();
      wake();
    }
    function skip() {
      while (isHopping()) hop();
      partOfHop = 1;
      draw();
    }

    function changeOwn() { isChanged = true; drawPad(); wake(); }
    function padPoint(event) {
      var frame = pad.getBoundingClientRect();
      return { x: (event.clientX - frame.left) / frame.width * grid, y: (event.clientY - frame.top) / frame.height * grid };
    }
    function drawTo(point) {
      var steps = Math.ceil(Math.hypot(point.x - drawnFrom.x, point.y - drawnFrom.y)) + 1, n;
      for (n = 1; n <= steps; n++) brush(own, grid, drawnFrom.x + (point.x - drawnFrom.x) * n / steps, drawnFrom.y + (point.y - drawnFrom.y) * n / steps, 1.6);
      drawnFrom = point;
      changeOwn();
    }

    page.heading(root, data.title, data.problem, 'How must she shake it, so that the sand becomes a cat?');
    stage = html(root, 'div', 'sand-stage');
    box = page.panel(stage, 'var(--orange)', 'The plate with the sand', 'Dark: quiet. Red: it shakes. The shakers in truth touch the plate, and move much faster.');
    sceneBox = html(box, 'div', 'sand-scene');
    canvas = html(sceneBox, 'canvas');
    canvas.width = plate.width = WIDE * scale;
    canvas.height = plate.height = HIGH * scale;
    pen = canvas.getContext('2d');
    top = svg(sceneBox, 'svg', { viewBox: '0 0 ' + WIDE + ' ' + HIGH, role: 'img' });
    catParts = drawCat(top);
    mouse = drawMouse(top);
    state = html(box, 'p', 'sand-state');

    story = html(stage, 'section', 'page-panel sand-story');
    story.style.setProperty('--own', '#ffd23e');
    title = html(story, 'h2');
    padBox = html(story, 'div', 'sand-wish');
    pad = html(padBox, 'canvas');
    pad.width = pad.height = 480;
    pad.onpointerdown = function (event) {
      if (!scenes[scene].isOwn) return;
      pad.setPointerCapture(event.pointerId);
      drawnFrom = padPoint(event);
      drawTo(drawnFrom);
    };
    pad.onpointermove = function (event) { if (drawnFrom) drawTo(padPoint(event)); };
    pad.onpointerup = pad.onpointercancel = function () { drawnFrom = null; };
    pad.onfocus = pad.onblur = drawPad;
    pad.onkeydown = function (event) {
      var step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1], ' ': [0, 0] }[event.key];
      if (!step || !scenes[scene].isOwn) return;
      event.preventDefault();
      cursor = { x: Math.max(1, Math.min(grid - 1, cursor.x + step[0])), y: Math.max(1, Math.min(grid - 1, cursor.y + step[1])) };
      if (event.key === ' ') { brush(own, grid, cursor.x, cursor.y, 1.6); changeOwn(); } else drawPad();
    };
    top = html(padBox, 'div');
    padName = html(top, 'h3');
    drawingButtons = page.buttons(top, 'Begin with', DRAWINGS, function (n) { own = drawing(n, grid); changeOwn(); });
    padHelp = html(top, 'p', 'sand-ruler');
    html(padHelp, 'i');
    padHelp.append('4 cm of the plate');
    top = sceneBox.lastChild;
    test = html(story, 'table', 'sand-test');
    (function () {
      var row = html(test, 'tr');
      ['Sand on the wanted picture, in %', 'a cat', data.cases + ' new scribbles'].forEach(function (text) { html(row, 'th', '', text); });
      data.table.forEach(function (line) {
        row = html(test, 'tr');
        html(row, 'th', '', line.name);
        html(row, 'td', '', line.cat.toFixed(1));
        html(row, 'td', '', line.scribbles.toFixed(1));
      });
    }());
    texts = html(story, 'div', 'sand-texts');
    texts.setAttribute('aria-live', 'polite');
    texts = [0, 1, 2].map(function () { return html(texts, 'p'); });
    next = html(story, 'button', 'page-next');

    scenes = [
      { drive: function () { return null; }, isPattern: true, title: 'The sand lies still', next: 'Shake the four corners', text: function () {
        return [data.grains.toLocaleString('en-US') + ' grains of sand are strewn evenly. Below the plate stand ' + shakers + ' small shakers. The mouse can set how strongly each of them pushes, and when.', 'First she tries only the four in the corners.'];
      } },
      { drive: corners, isPattern: true, title: 'Four shakers push alike', next: 'Ask a neural network', text: function (share, isOver) {
        return ['All four push with the same deep note and send waves across the plate. Where the waves add up, the plate shakes (red). Where they cancel each other, it is quiet (dark).', 'The sand hops about until it finds a quiet place.',
          isOver ? 'A pretty pattern, but no cat. How must all ' + shakers + ' shakers push, so that the quiet places form a cat?' : ''];
      } },
      { drive: function () { return think(cat); }, isCat: true, hasPad: true, title: 'A small neural network sets all shakers', next: 'Mix the settings up', text: function (share, isOver) {
        return ['It gets the wanted picture and sets all ' + shakers + ' shakers, for three notes at once. It has practised with ' + data.practised.toLocaleString('en-US') + ' random scribbles, never with a cat.',
          louderAround(power, cat) > 2 ? 'Look at the colours: it keeps the plate quiet where the cat should be, and lets everything around it shake. So the sand leaves the red places and stays on the dark ones.' :
            'Look at the colours: the plate is at most a little quieter where the cat should be.',
          !isOver ? '' : share >= data.clear ? 'There is the cat, and nobody has touched the sand.' : 'No clear cat: in this run the network did not practise enough.'];
      } },
      { drive: function () { return mixedUp(think(cat), shakers); }, isCat: true, hasPad: true, title: 'The same settings, mixed up', next: 'Draw a picture of your own', text: function (share, isOver) {
        return ['Every shaker now gets the settings of another one. The settings themselves are the same as before.',
          !isOver ? 'Will the cat stay?' : shareOfTest() >= data.clear && 2 * share < shareOfTest() ? 'No cat any more: only ' + percent(share) + ' lie where it should be. It matters which shaker gets which setting.' : percent(share) + ' lie where the cat should be.'];
      } },
      { drive: function () { return part(own) > 0 ? think(own) : null; }, isOwn: true, hasPad: true, title: 'Your own picture', next: 'Show me the test', text: function () {
        return ['Draw something. The network sets the shakers at once, here in your browser. ' + (shareOfTest() >= data.clear ? 'Then watch the sand.' : 'But in this run it did not practise enough, so do not expect much.'),
          'Lines that are closer together than about 4 cm run into one another: the waves on this plate are too long for finer pictures. Try the fine stripes.'];
      } },
      { drive: function () { return think(cat); }, isCat: true, isTest: true, title: 'The test', next: 'From the beginning', text: function () {
        return ['Each number is the average of ' + data.cases + ' trials with random notes. Large is good.', data.follows];
      } }
    ];
    function shareOfTest() { return data.table[data.table.length - 1].cat; }
    next.onclick = function () {
      if (next.textContent === 'Skip') { skip(); return; }
      goTo((scene + 1) % scenes.length);
      if (window.matchMedia('(max-width:820px)').matches) story.scrollIntoView();   // on a small screen the plate stands below the story
    };
    wake = page.frameLoop(function () { return isHopping() || isChanged; }, move);
    page.reference(root, ['The plate and the sand are simulated, and here the waves run out over the edges; a real plate throws them back. Real plates of this kind can move things about: Zhou, Sariola, Latifi and Liimatainen (2016), ',
      ['Controlling the motion of multiple objects on a Chladni plate', 'https://doi.org/10.1038/ncomms12764'], '.']);
    goTo(0);
  }

  return { show: show };
}());
