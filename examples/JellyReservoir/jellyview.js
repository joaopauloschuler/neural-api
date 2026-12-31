// Draws the page of JellyReservoir: a finger pokes a block of wood, then a jelly, and a pen that feels the block draws. Then the visitor pokes.
// jellyView.show(element, data) is the entry; data is what JellyReservoir.lpr writes.
var jellyView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;

  // The world of JellyReservoir.lpr.
  var READ_RATE = 300, PRESS_READS = 90, DRAW_READS = 300, READS = PRESS_READS + DRAW_READS;      // readings, and the length of a drawing
  var PRESSURE = 8160, TYPICAL_AREA = 0.00466, PRESS_TIME = 0.3, FINGER = 0.4, TOUCH = 5714;
  var MATERIALS = [
    { stiffness: 1, airDrag: 0.7, springDrag: 2, stepsPerRead: 9 },
    { stiffness: 100, airDrag: 40, springDrag: 80, stepsPerRead: 60 }];
  var POKE = { height: 0.72, heightSpread: 0.06, depth: 0.45, depthSpread: 0.12, angle: 0.35, angleSpread: 0.1 };
  var GOOD_ERROR = 0.05, GOOD_PEN = 0.95;
  var X = 0, Y = 1, DOWN = 2, OUTPUTS = 3;

  // ---- the block ----

  // A block of masses and springs at rest. read() moves it on by one reading, with the fingers of poke().
  function makeBlock(data, material) {
    var home = examplePage.singles(data.home), count = home.length / 2, columns = data.columns, links = examplePage.singles(data.springs);
    var corners = Uint16Array.from(examplePage.singles(data.triangles)), springs = links.length / 3, triangles = corners.length / 3;
    var x = new Float64Array(count), y = new Float64Array(count), vx = new Float64Array(count), vy = new Float64Array(count);
    var fx = new Float64Array(count), fy = new Float64Array(count), beforeX = new Float64Array(count), beforeY = new Float64Array(count);
    var from = new Uint16Array(springs), to = new Uint16Array(springs), rest = new Float64Array(springs), stiffness = new Float64Array(springs);
    var area = new Float64Array(triangles), stretch = new Float64Array(springs), dt = 1 / (READ_RATE * material.stepsPerRead);
    var block = { columns: columns, rows: data.rows, home: home, x: x, y: y, beforeX: beforeX, beforeY: beforeY, from: from, to: to, rest: rest,
      stretch: stretch, fingers: [], motion: 0 };

    function areaOf(a, b, c) { return 0.5 * ((x[b] - x[a]) * (y[c] - y[a]) - (x[c] - x[a]) * (y[b] - y[a])); }
    function calm() {
      for (var i = 0; i < count; i++) {
        x[i] = beforeX[i] = home[2 * i];
        y[i] = beforeY[i] = home[2 * i + 1];
      }
      vx.fill(0);
      vy.fill(0);
      stretch.fill(0);
      block.fingers = [];
      block.motion = 0;
    }
    function pushMasses(finger) {
      var tip = fingerTip(finger, finger.time), i, dx, dy, d, push;
      for (i = columns; i < count; i++) {
        dx = x[i] - tip.x;
        dy = y[i] - tip.y;
        d = Math.sqrt(dx * dx + dy * dy);
        if (d >= FINGER) continue;
        push = TOUCH * (FINGER - d) / d;
        fx[i] += push * dx;
        fy[i] += push * dy;
      }
    }
    function step() {
      var i, a, b, c, dx, dy, d, force, spring = material.stiffness, drag = material.springDrag, pressure = -0.5 * spring * PRESSURE / TYPICAL_AREA;
      for (i = 0; i < count; i++) {
        fx[i] = -material.airDrag * vx[i];
        fy[i] = -material.airDrag * vy[i];
      }
      for (i = 0; i < springs; i++) {
        a = from[i];
        b = to[i];
        dx = x[b] - x[a];
        dy = y[b] - y[a];
        d = Math.sqrt(dx * dx + dy * dy);
        dx /= d;
        dy /= d;
        force = spring * stiffness[i] * (d - rest[i]) + drag * ((vx[b] - vx[a]) * dx + (vy[b] - vy[a]) * dy);
        dx *= force;
        dy *= force;
        fx[a] += dx; fy[a] += dy;
        fx[b] -= dx; fy[b] -= dy;
      }
      // Each triangle keeps its area, as watery things do.
      for (i = 0; i < triangles; i++) {
        a = corners[3 * i];
        b = corners[3 * i + 1];
        c = corners[3 * i + 2];
        force = pressure * (areaOf(a, b, c) - area[i]);
        fx[a] += force * (y[b] - y[c]); fy[a] += force * (x[c] - x[b]);
        fx[b] += force * (y[c] - y[a]); fy[b] += force * (x[a] - x[c]);
        fx[c] += force * (y[a] - y[b]); fy[c] += force * (x[b] - x[a]);
      }
      block.fingers.forEach(function (finger) {
        if (finger.time < PRESS_TIME) pushMasses(finger);
        finger.time += dt;
      });
      for (i = columns; i < count; i++) {                  // the bottom row is glued to the plate
        vx[i] += dt * fx[i]; vy[i] += dt * fy[i];
        x[i] += dt * vx[i]; y[i] += dt * vy[i];
      }
    }
    function isActive(finger) { return finger.time < PRESS_TIME + 0.1; }
    function read() {
      var i;
      beforeX.set(x);
      beforeY.set(y);
      if (block.motion < 1e-14 && !block.fingers.some(isActive)) return;       // it has come to rest
      for (i = 0; i < material.stepsPerRead; i++) step();
      for (i = 0; i < springs; i++) stretch[i] = Math.hypot(x[from[i]] - x[to[i]], y[from[i]] - y[to[i]]) - rest[i];
      block.motion = 0;
      for (i = 0; i < count; i++) block.motion += vx[i] * vx[i] + vy[i] * vy[i];
    }

    links.forEach(function (value, n) { [from, to, stiffness][n % 3][Math.floor(n / 3)] = value; });
    calm();
    rest.forEach(function (unused, i) { rest[i] = Math.hypot(x[from[i]] - x[to[i]], y[from[i]] - y[to[i]]); });
    area.forEach(function (unused, i) { area[i] = areaOf(corners[3 * i], corners[3 * i + 1], corners[3 * i + 2]); });
    block.calm = calm;
    block.read = read;
    return block;
  }

  // The middle of a fingertip, seconds after it started to move. finger: x, y on the surface, dx, dy its way in, depth.
  function fingerTip(finger, seconds) {
    var reach = Math.pow(Math.sin(Math.PI * Math.min(seconds, PRESS_TIME) / PRESS_TIME), 2) * (finger.depth + 0.03) - (FINGER + 0.03);
    return { x: finger.x + finger.dx * reach, y: finger.y + finger.dy * reach };
  }

  // A finger from the left (side 0) or the right (side 1). height: where on the side, in heights of the block.
  function sideFinger(block, side, height, depth, angle) {
    var row = Math.min(block.rows - 1.001, height * (block.rows - 1)), share = row % 1, m = Math.floor(row) * block.columns + side * (block.columns - 1), up = m + block.columns;
    return { side: side, height: height, x: block.home[2 * m] * (1 - share) + block.home[2 * up] * share, y: block.home[2 * m + 1] * (1 - share) + block.home[2 * up + 1] * share,
      dx: (1 - 2 * side) * Math.cos(angle), dy: -Math.sin(angle), depth: depth, time: 0 };
  }
  // A finger straight down from above; x: where.
  function topFinger(block, x, depth) {
    var first = (block.rows - 1) * block.columns, m = first, share;
    while (m < first + block.columns - 2 && block.home[2 * (m + 1)] < x) m++;
    share = (x - block.home[2 * m]) / (block.home[2 * m + 2] - block.home[2 * m]);
    return { side: null, x: x, y: block.home[2 * m + 1] * (1 - share) + block.home[2 * m + 3] * share, dx: 0, dy: -1, depth: depth, time: 0 };
  }

  // ---- the pen ----

  // Gaussian noise, a value at each call.
  function randomGauss() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }

  // The trained layer with its noisy sensors: returns pen x, y and down for the springs as they are now.
  function makeReadout(arm) {
    var layer = exampleNet.load(arm.net), signals = null;
    return function (stretch) {
      var i, s, half = stretch.length;
      signals = signals || new Float32Array(2 * half);
      for (i = 0; i < half; i++) {
        s = (stretch[i] + arm.noise * randomGauss()) * arm.scale;
        signals[i] = Math.max(s, 0);
        signals[half + i] = Math.max(-s, 0);
      }
      return layer(signals);
    };
  }

  // Compares a drawing with both animals, as the program does. add(pen, reading) takes the pen at each reading after the press.
  function makeJudge(wanted) {
    var sums = [0, 0], downs = [0, 0], rights = [0, 0], count = 0;
    return {
      add: function (pen, reading) {
        count++;
        [0, 1].forEach(function (side) {
          var at = (side * DRAW_READS + reading) * OUTPUTS, isDown = wanted[at + DOWN] > 0.5;
          if (pen[DOWN] > 0.5 === isDown) rights[side]++;
          if (!isDown) return;
          sums[side] += Math.hypot(pen[X] - wanted[at + X], pen[Y] - wanted[at + Y]);
          downs[side]++;
        });
      },
      // The mean distance to each animal, as a share of the width of a drawing, and the share of the time with the pen rightly up or down.
      result: function () {
        return [0, 1].map(function (side) { return { error: sums[side] / Math.max(1, downs[side]), penRight: rights[side] / Math.max(1, count) }; });
      }
    };
  }
  function isGood(results, side) {
    return results[side].error < results[1 - side].error && results[side].error < GOOD_ERROR && results[side].penRight >= GOOD_PEN;
  }

  // ---- the pictures ----

  var WIDE = 3.9, HIGH = 1.98, GROUND = 0.2, SHEET_WIDE = 1.36, SHEET_HIGH = 1.18, SHEET_LOW = 0.55;      // in units of the block and of a drawing
  var LEVELS = 12, STRONGEST = 2.4;                      // shades of the springs, and the stretch that gets the last one
  var STEP_BACK = 0.24;                                  // how far a waiting finger is from the block

  // A canvas as wide as its parent. pen() returns its pen in units of the picture, after a new size if there is one.
  function makeCanvas(parent, name, wide, high) {
    var canvas = html(parent, 'canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', name);
    canvas.style.aspectRatio = wide + '/' + high;
    return { canvas: canvas, scale: 1, pen: function () {
      var ratio = Math.min(2, window.devicePixelRatio || 1), width = Math.round(canvas.clientWidth * ratio), pen = canvas.getContext('2d');
      if (canvas.width !== width) {
        canvas.width = width;
        canvas.height = Math.round(width * high / wide);
      }
      this.scale = width / wide;
      pen.setTransform(1, 0, 0, 1, 0, 0);
      pen.clearRect(0, 0, canvas.width, canvas.height);
      pen.setTransform(this.scale, 0, 0, this.scale, 0, 0);
      pen.lineCap = pen.lineJoin = 'round';
      return pen;
    } };
  }

  // Draws the block, part 0 to 1 of the way from the last reading to the one before it, on its plate. isWood changes the paint only.
  function drawBlock(pen, block, part, typical, isWood) {
    var columns = block.columns, rows = block.rows, edge = [], lines = [], i, level;
    function placeX(m) { return WIDE / 2 + block.beforeX[m] + (block.x[m] - block.beforeX[m]) * part; }
    function placeY(m) { return HIGH - GROUND - block.beforeY[m] - (block.y[m] - block.beforeY[m]) * part; }
    function mass(column, row) { return row * columns + column; }
    // A soft line through masses, given as [column, row].
    function trace(masses) {
      masses.forEach(function (m, n) {
        var next = masses[n + 1];
        if (n === 0 || next === undefined) pen.lineTo(placeX(m), placeY(m));
        else pen.quadraticCurveTo(placeX(m), placeY(m), (placeX(m) + placeX(next)) / 2, (placeY(m) + placeY(next)) / 2);
      });
    }
    function line(masses, width, colour) {
      pen.beginPath();
      trace(masses);
      pen.lineWidth = width;
      pen.strokeStyle = colour;
      pen.stroke();
    }
    function along(row, first, last) {
      var masses = [];
      for (var c = first; c <= last; c++) masses.push(mass(c, row));
      return masses;
    }
    function up(column, first, last) {
      var masses = [];
      for (var r = first; r <= last; r++) masses.push(mass(column, r));
      return masses;
    }
    function fill() {
      var paint = pen.createLinearGradient(0, HIGH - GROUND - 1.35, 0, HIGH - GROUND);
      (isWood ? ['#d9a566', '#b87b3d', '#8a5526'] : ['rgba(255,92,128,.86)', 'rgba(232,30,84,.86)', 'rgba(150,6,52,.93)']).forEach(function (colour, n) { paint.addColorStop(n / 2, colour); });
      pen.beginPath();
      trace(edge);
      pen.closePath();
      pen.fillStyle = paint;
      pen.fill();
    }

    edge = up(0, 0, rows - 1).concat(along(rows - 1, 1, columns - 1), up(columns - 1, 0, rows - 2).reverse());
    fill();
    if (isWood) for (i = 1; i < rows - 1; i += 2) line(along(i, 0, columns - 1), i % 4 === 1 ? 0.022 : 0.01, 'rgba(84,45,14,.5)');
    // Springs of about the same stretch are one path. The middle levels are the springs that are nearly at rest: not drawn.
    for (i = 0; i < block.stretch.length; i++) {
      level = Math.round(Math.max(-1, Math.min(1, block.stretch[i] / typical / STRONGEST)) * LEVELS / 2);
      if (level) (lines[level + LEVELS / 2] = lines[level + LEVELS / 2] || []).push(i);
    }
    lines.forEach(function (springs, n) {
      var strength = Math.abs(n * 2 / LEVELS - 1);
      pen.beginPath();
      springs.forEach(function (s) {
        pen.moveTo(placeX(block.from[s]), placeY(block.from[s]));
        pen.lineTo(placeX(block.to[s]), placeY(block.to[s]));
      });
      pen.lineWidth = n * 2 > LEVELS ? 0.008 : 0.01 + 0.016 * strength;
      pen.strokeStyle = (n * 2 > LEVELS ? 'rgba(255,240,170,' : 'rgba(60,0,60,') + (0.1 + 0.8 * strength) + ')';
      pen.stroke();
    });
    if (isWood) line(along(rows - 1, 1, columns - 2), 0.03, 'rgba(255,226,176,.55)');
    else {
      line(edge, 0.018, 'rgba(255,170,190,.75)');
      line(along(rows - 2, 3, 8), 0.085, 'rgba(255,255,255,.62)');
      line(along(rows - 2, 10, 11), 0.085, 'rgba(255,255,255,.62)');
      line(up(1, 4, 9), 0.05, 'rgba(255,255,255,.28)');
      line(along(1, 3, columns - 4), 0.09, 'rgba(255,140,170,.22)');
    }
  }

  function drawPlate(pen) {
    var y = HIGH - GROUND;
    pen.fillStyle = 'rgba(0,0,0,.35)';
    pen.beginPath();
    pen.ellipse(WIDE / 2, y + 0.1, 1.5, 0.08, 0, 0, 7);
    pen.fill();
    pen.fillStyle = '#aeb9c4';
    pen.beginPath();
    pen.ellipse(WIDE / 2, y + 0.045, 1.42, 0.085, 0, 0, 7);
    pen.fill();
    pen.fillStyle = '#eef2f6';
    pen.beginPath();
    pen.ellipse(WIDE / 2, y + 0.015, 1.42, 0.08, 0, 0, 7);
    pen.fill();
  }

  // Where a finger waits: beside the block, or above the picture.
  function waitingFinger(block, finger) {
    return finger.side === null ? Object.assign({}, finger, { y: finger.y + 0.4 }) : sideFinger(block, finger.side, POKE.height, POKE.depth, POKE.angle);
  }
  // away: from 0, at its poke, to 1, where it waits.
  function drawFinger(pen, block, finger, seconds, away) {
    var tip = fingerTip(finger, seconds), waits = waitingFinger(block, finger), waitingTip = fingerTip(waits, 0), skin = pen.createLinearGradient(0, -FINGER, 0, FINGER);
    function between(here, there) { return here + (there - here) * away; }
    pen.save();
    pen.translate(WIDE / 2 + between(tip.x, waitingTip.x - waits.dx * STEP_BACK), HIGH - GROUND - between(tip.y, waitingTip.y - waits.dy * STEP_BACK));
    pen.rotate(Math.atan2(between(finger.dy, waits.dy), -between(finger.dx, waits.dx)));
    ['#ffd9bd', '#f3b48d', '#c9805a'].forEach(function (colour, n) { skin.addColorStop(n / 2, colour); });
    pen.fillStyle = skin;
    pen.strokeStyle = '#8a4b2d';
    pen.lineWidth = 0.018;
    pen.beginPath();
    pen.moveTo(4, -FINGER);
    pen.lineTo(0, -FINGER);
    pen.arc(0, 0, FINGER, -Math.PI / 2, Math.PI / 2, true);
    pen.lineTo(4, FINGER);
    pen.fill();
    pen.stroke();
    pen.fillStyle = '#ffe9df';
    pen.beginPath();
    pen.ellipse(-0.07, 0, 0.23, 0.2, 0, 0, 7);
    pen.fill();
    pen.stroke();
    pen.beginPath();
    pen.moveTo(0.52, -0.16);
    pen.quadraticCurveTo(0.56, 0, 0.52, 0.16);
    pen.moveTo(0.6, -0.12);
    pen.quadraticCurveTo(0.63, 0, 0.6, 0.12);
    pen.stroke();
    pen.restore();
  }

  function sheetX(x) { return x + SHEET_WIDE / 2; }
  function sheetY(y) { return SHEET_HIGH - SHEET_LOW - y; }

  // ink: pen x, y, down, one reading after the other. count: how many readings of it.
  function drawInk(pen, ink, count, width, colour) {
    pen.beginPath();
    for (var at = 0; at + OUTPUTS < count * OUTPUTS; at += OUTPUTS) {
      if (!(ink[at + DOWN] > 0.5 && ink[at + OUTPUTS + DOWN] > 0.5)) continue;
      pen.moveTo(sheetX(ink[at + X]), sheetY(ink[at + Y]));
      pen.lineTo(sheetX(ink[at + OUTPUTS + X]), sheetY(ink[at + OUTPUTS + Y]));
    }
    pen.lineWidth = width;
    pen.strokeStyle = colour;
    pen.stroke();
  }
  // Drawing, held above the paper, or put down below the drawing.
  function drawPencil(pen, x, y, isDown, isResting) {
    pen.save();
    pen.translate(sheetX(x), sheetY(y));
    if (!isResting) {
      pen.fillStyle = 'rgba(0,0,0,.25)';
      pen.beginPath();
      pen.ellipse(isDown ? 0.01 : 0.03, isDown ? 0.004 : 0.02, 0.022, 0.012, 0, 0, 7);
      pen.fill();
      if (!isDown) pen.translate(0.03, -0.07);
      pen.rotate(-0.95);
    }
    [['#2b2b33', 0, 0.035], ['#f1d3a8', 0.035, 0.11], ['#f2b233', 0.11, 0.48], ['#c9ced6', 0.48, 0.52], ['#ef7f8f', 0.52, 0.58]].forEach(function (piece) {
      pen.fillStyle = piece[0];
      pen.beginPath();
      pen.moveTo(piece[1], -Math.min(0.034, piece[1] * 0.31));
      pen.lineTo(piece[2], -Math.min(0.034, piece[2] * 0.31));
      pen.lineTo(piece[2], Math.min(0.034, piece[2] * 0.31));
      pen.lineTo(piece[1], Math.min(0.034, piece[1] * 0.31));
      pen.fill();
    });
    pen.restore();
  }

  // ---- the page ----

  var ANIMALS = ['cat', 'fish'], SIDES = ['left', 'right'], BLOCKS = ['jelly', 'wood'];
  var START = 0, WITH_WOOD = 1, WITH_JELLY = 2, RIGHT_SIDE = 3, VISITOR = 4;      // the steps of the story
  var STORY = [null, { material: 1, side: 0 }, { material: 0, side: 0 }, { material: 0, side: 1 }];
  var CALM_SECONDS = 0.35, READING_SECONDS = 1.6;        // for the finger's way to the block, and before it in the story
  var STILL_MOMENT = 60;                                 // the reading that visitors without movement see: deep in the poke
  var MOST_POKES = 6;                                    // into one drawing
  var FRAME_BUDGET = 25;                                 // milliseconds of computing for one frame
  var VISIBLE_MOTION = 1e-5;                             // the sum of the squared speeds
  var TOP = 1.25, INK = '#1d3f8f';                       // the height of the block, the colour of the pen
  var KEPT = 8;                                          // drawings on the wall
  var RECOGNISED = 0.15;                                 // above this error the page does not call it its animal

  function capital(text) { return text.charAt(0).toUpperCase() + text.slice(1); }
  function percent(share) { return (100 * share).toFixed(1) + ' %'; }

  function show(root, data) {
    var wanted = examplePage.singles(data.drawings), noise = data.arms[0].noise, typical = 1 / data.arms[0].scale, prefersStill = examplePage.prefersStillness();
    var blocks = MATERIALS.map(function (material) { return makeBlock(data, material); }), readouts = [0, 1].map(function (n) { return makeReadout(data.arms[n]); });
    var act = START, hasPoked = false, material = 1, force = 1, speed = prefersStill ? 0 : 0.25, waiting = 0, run = null;
    var speeds = prefersStill ? [0, 0.25, 1] : [0.25, 1], blockButtons, speedButtons, stageTitle, stageRule, stage, meter, slider, forceText, paper, paperRule, number, numberText;
    var isSmall = window.matchMedia('(max-width:820px)').matches, top, panels, verdict, dots, news, next, again, pokes, extras, wall, notes, wake;

    function block() { return blocks[material]; }
    function wandered(middle, spread) { return middle + spread * (2 * Math.random() - 1); }
    function depth() { return POKE.depth * wandered(1, POKE.depthSpread) * force; }
    function pokeSide(side, height) {
      return sideFinger(block(), side, height || wandered(POKE.height, POKE.heightSpread), depth(), wandered(POKE.angle, POKE.angleSpread));
    }
    function heightName(finger) {
      return isWithin(finger.height, POKE.height, POKE.heightSpread) ? '' : finger.height < POKE.height ? ', low' : ', high';
    }
    // Whether the training had pokes like this one.
    function isPractised(finger) {
      return finger.side !== null && !heightName(finger) && isWithin(finger.depth, POKE.depth, POKE.depth * POKE.depthSpread);
    }
    function isWithin(value, middle, spread) { return Math.abs(value - middle) <= spread + 1e-9; }

    // ---- one drawing ----

    // The block starts from rest, except while the visitor's own drawing goes on: then the new fingers disturb it.
    function poke(fingers) {
      var isMore = run && !run.isDone, side = fingers.length === 1 ? fingers[0].side : null;
      if (isMore && (!hasPoked || run.calming > 0 || run.pokes === MOST_POKES)) return;
      if (isMore) fingers.forEach(function (finger) { block().fingers.push(finger); });
      else run = { ink: [], calming: CALM_SECONDS + (act === VISITOR ? 0 : READING_SECONDS), fingers: fingers, pokes: 0, isDone: false };
      run.pokes++;
      run.isPractised = !isMore && fingers.length === 1 && isPractised(fingers[0]);
      run.finger = fingers[0];
      run.name = isMore ? run.pokes + ' pokes' : fingers.length > 1 ? 'both sides' : side === null ? 'the top' : SIDES[side] + heightName(run.finger);
      run.force = forceName();
      run.side = side;
      run.reading = 0;
      run.judge = makeJudge(wanted);
      if (speed === 0) finishAtOnce();
      draw();
    }
    function startFromRest() {
      block().calm();
      block().fingers = run.fingers;
      waiting = 0;
    }
    // One reading of the sensors: the pen moves, then the block moves on.
    function readOnce() {
      var pen;
      if (run && !run.isDone) {
        pen = readouts[material](block().stretch);
        run.ink.push(pen[X], pen[Y], pen[DOWN]);
        if (run.reading >= PRESS_READS) run.judge.add(pen, run.reading - PRESS_READS);
        run.reading++;
        if (run.reading === READS) finish();
      }
      block().read();
    }
    function results() {
      var both = run.judge.result();
      return run.side === null ? null : { animal: ANIMALS[run.side], error: both[run.side].error, isGood: isGood(both, run.side) };
    }
    function finish() {
      run.isDone = true;
      run.result = results();
      if (act === VISITOR) hasPoked = true;
      hang();
    }
    // Without movement: the whole drawing at once, and the block as it was in the middle of the poke.
    function finishAtOnce() {
      var b = block(), kept;
      if (run.calming > 0) startFromRest();
      run.calming = 0;
      while (!run.isDone) {
        if (run.reading === STILL_MOMENT) kept = { x: b.x.slice(), y: b.y.slice(), stretch: b.stretch.slice(), seconds: b.fingers.map(function (finger) { return finger.time; }) };
        readOnce();
      }
      if (!kept) return;
      b.x.set(kept.x);
      b.y.set(kept.y);
      b.stretch.set(kept.stretch);
      b.fingers.forEach(function (finger, n) { finger.time = kept.seconds[n]; });
    }

    // ---- time ----

    function isMoving() { return speed > 0 && ((run && !run.isDone) || block().motion > VISIBLE_MOTION); }
    function advance(seconds) {
      var began = performance.now(), b = block(), i, share;
      if (run && run.calming > 0) {
        share = Math.min(1, seconds / run.calming);
        for (i = 0; i < b.x.length; i++) {
          b.x[i] = b.beforeX[i] = b.x[i] + (b.home[2 * i] - b.x[i]) * share;
          b.y[i] = b.beforeY[i] = b.y[i] + (b.home[2 * i + 1] - b.y[i]) * share;
        }
        for (i = 0; i < b.stretch.length; i++) b.stretch[i] *= 1 - share;
        run.calming -= seconds;
        if (run.calming <= 0) startFromRest();
      } else {
        // A slow machine drops the time it cannot follow, so that the picture slows down and does not stop.
        for (waiting += seconds * speed * READ_RATE; waiting >= 1; waiting--) {
          if (performance.now() - began > FRAME_BUDGET) { waiting = 0; break; }
          readOnce();
        }
      }
      draw();
    }

    // ---- what the visitor sees ----

    function drawStage() {
      var pen = stage.pen(), b = block(), busy = [false, false];
      drawPlate(pen);
      (run && run.calming > 0 ? run.fingers : b.fingers).forEach(function (finger) {
        var away = run.calming > 0 ? run.calming / CALM_SECONDS : Math.max(0, (finger.time - PRESS_TIME) * 6);
        if (away >= 1) return;
        if (finger.side !== null) busy[finger.side] = true;
        drawFinger(pen, b, finger, finger.time, away);
      });
      [0, 1].forEach(function (side) { if (!busy[side]) drawFinger(pen, b, { side: side, x: 0, y: 0, dx: 0, dy: 0, depth: 0 }, 0, 1); });
      drawBlock(pen, b, speed ? waiting : 1, typical, material === 1);
    }
    function drawPaper() {
      var pen = paper.pen(), ink = run ? run.ink : [], count = ink.length / OUTPUTS, last = ink.length - OUTPUTS;
      if (run && run.isDone && run.side !== null) {
        pen.setLineDash([0.001, 0.022]);
        drawInk(pen, wanted.subarray(run.side * DRAW_READS * OUTPUTS, (run.side + 1) * DRAW_READS * OUTPUTS), DRAW_READS, 0.009, '#8b95a1');
        pen.setLineDash([]);
      }
      drawInk(pen, ink, count, 0.015, INK);
      if (count && !run.isDone) drawPencil(pen, ink[last + X], ink[last + Y], ink[last + DOWN] > 0.5, false);
      else drawPencil(pen, 0, -0.5, false, true);
    }
    function drawMeter() {
      var stretch = block().stretch, sum = 0, i, times;
      for (i = 0; i < stretch.length; i++) sum += stretch[i] * stretch[i];
      times = Math.sqrt(sum / stretch.length) / noise;
      meter.style.width = 100 * Math.max(0, Math.min(1, Math.log(times) / Math.log(300))) + '%';
    }
    function draw() {
      var hasBegun = run && (run.isDone || run.reading > PRESS_READS + 10), now = hasBegun && (run.result || results());
      drawStage();
      drawPaper();
      drawMeter();
      setText(number, now ? percent(now.error) : '');
      setText(numberText, now ? 'of the drawing’s width away from the ' + now.animal + ', on average' : '');
      setText(verdict, verdictText());
      setText(dots, run && run.isDone && run.side !== null ? 'Grey dots: the ' + ANIMALS[run.side] + ' that was wanted.' : '');
      drawStory();
      wake();
    }
    function verdictText() {
      if (!run) return 'The pen waits for a poke.';
      if (!run.isDone) return run.reading < PRESS_READS ? 'The pen waits for the poke.' : 'The pen draws …' + (run.side === null ? '' : ' Below ' + 100 * GOOD_ERROR + ' % is good.');
      if (run.side === null) return 'The network practised no animal for this poke.';
      if (run.result.isGood) return '✓ A good drawing';
      if (run.result.error >= RECOGNISED) return '✗ Not a ' + run.result.animal;
      return run.result.error >= GOOD_ERROR ? '✗ A ' + run.result.animal + ', but not within ' + 100 * GOOD_ERROR + ' %' : '✗ The pen was up or down at the wrong moments';
    }
    function strangeness() {
      if (run.pokes > 1) return 'A new poke into the old wobble.';
      if (run.side === null) return 'The network never practised ' + (run.finger.side === null ? 'a poke from above.' : 'two fingers at once.');
      if (run.finger.depth > POKE.depth * (1 + POKE.depthSpread)) return 'Harder than every practised poke.';
      if (run.finger.depth < POKE.depth * (1 - POKE.depthSpread)) return 'Softer than every practised poke.';
      return (run.finger.height < POKE.height ? 'Lower' : 'Higher') + ' than every practised poke.';
    }
    function testText() { return 'In the test, ' + data.arms[material].good + ' of ' + data.testPokes + ' drawings with the ' + BLOCKS[material] + ' were good.'; }
    function newsText() {
      var animal = run && run.side !== null ? ANIMALS[run.side] : '', isGoodOne = run && run.isDone && run.result && run.result.isGood;
      if (act === START) return 'First, the block is wood. A finger pokes it on the left, so the pen should draw a cat. Can it?';
      if (!run) {
        if (material) return 'The same pokes, but wood. Its network practised as much as the one of the jelly. Poke it.';
        return hasPoked ? 'The jelly again. Poke it.' : 'Your turn! Click one of the two fingers. The left one should give a cat, the right one a fish.';
      }
      if (!run.isDone) {
        if (act === WITH_WOOD) return 'A poke on the left: the pen should draw a cat. Nobody tells it which side was poked.';
        if (act === WITH_JELLY) return 'Now a jelly, poked on the left, too. Its network practised in the same way. Watch the jelly while the pen draws.';
        if (act === RIGHT_SIDE) return 'The same jelly and the same network, but a poke on the right. Now the pen should draw a fish.';
        if (material) return 'What does the pen feel now?';
        return run.isPractised ? 'Watch the wobble. It is all that the pen can feel.' : strangeness() + ' What will the pen do?';
      }
      if (material) {
        return isGoodOne ? 'A good drawing, even with wood. ' + testText() :
          'A scribble. The wood is still again almost at once. Then left and right, early and late all feel the same, so the pen cannot know what to draw.';
      }
      if (!run.isPractised) return strangeness() + (isGoodOne ? ' The pen got it right all the same.' : ' Such a wobble is new to the pen.');
      if (!isGoodOne) return 'This ' + animal + ' is not good. ' + testText() + (act === VISITOR ? '' : ' You can let the pen try once more.');
      if (act === WITH_JELLY) return 'A cat! The pen still remembers nothing. But the jelly goes on wobbling, and the wobble tells the pen which side was poked, and how long ago.';
      if (act === RIGHT_SIDE) return 'A fish! A poke on the right makes another wobble. So the pen needs no memory of its own: the jelly is its memory.';
      return 'A ' + animal + '! Now try to confuse the pen: poke harder, or from above, or again while it draws.';
    }
    function nextText() { return ['Poke the wood', 'Next: poke a jelly', 'Next: poke the right side', 'Next: poke it yourself', ''][act]; }
    // The text of this step, and only the controls that it needs.
    function drawStory() {
      var isWaiting = act === START || act !== VISITOR && run && run.isDone, wasHidden = next.style.visibility === 'hidden';
      setText(news, newsText());
      setText(next, nextText());
      next.hidden = act === VISITOR;
      again.hidden = act === START || act === VISITOR;
      next.style.visibility = isWaiting ? '' : 'hidden';
      again.style.visibility = isWaiting ? '' : 'hidden';
      if (wasHidden && isWaiting && document.activeElement === document.body) next.focus({ preventScroll: true });
      pokes[0].parentNode.hidden = notes.hidden = act !== VISITOR;
      pokes[1].hidden = pokes[2].hidden = extras.hidden = !hasPoked;
      stage.canvas.style.cursor = act === START || act === VISITOR ? '' : 'default';
      wall.hidden = !wall.children.length;
    }
    function playStep() { poke([pokeSide(STORY[act].side)]); }
    function leadOn() {
      act++;
      if (isSmall) top.scrollIntoView();      // so that a small screen shows the block and the drawing
      if (act === VISITOR) {
        chooseBlock(0);
        pokes[0].focus({ preventScroll: true });
        return;
      }
      if (material !== STORY[act].material) chooseBlock(STORY[act].material);
      playStep();
    }

    // Hangs the finished drawing on the wall, the newest first.
    function hang() {
      var box = html(wall, 'figure'), picture = makeCanvas(box, capital(BLOCKS[material]) + ', ' + run.name, SHEET_WIDE, SHEET_HIGH), mark = !run.result ? '' : run.result.isGood ? '✓ ' : '✗ ';
      wall.hidden = false;                               // a hidden canvas has no width
      wall.prepend(box);
      if (wall.children.length > KEPT) wall.lastChild.remove();
      drawInk(picture.pen(), run.ink, run.ink.length / OUTPUTS, 0.022, INK);
      html(box, 'figcaption', '', mark + capital(BLOCKS[material]) + ', ' + run.name + run.force);
    }
    function forceName() { return force === 1 ? '' : ', ' + Math.round(Math.abs(force - 1) * 100) + ' % ' + (force > 1 ? 'harder' : 'softer'); }

    // ---- the controls ----

    function chooseBlock(n) {
      material = n;
      block().calm();
      run = null;
      setForce(1);
      setText(stageTitle, n ? 'A block of wood' : 'A jelly');
      setText(stageRule, n ? 'Simulated: ' + block().x.length + ' small weights, joined by ' + block().rest.length + ' stiff springs.' :
        'The same weights and springs, but 100 times softer. Bright springs are stretched, dark ones squashed.');
      setText(paperRule, 'A network with one layer moves it. It practised with ' + data.trainPokes + (data.trainPokes === 1 ? ' poke' : ' pokes') + '. Only this network was trained, not the ' + BLOCKS[n] + '.');
      examplePage.press(blockButtons, n);
      draw();
    }
    function setForce(value) {
      force = value;
      slider.value = value;
      setText(forceText, forceName().slice(2) || 'as practised');
      slider.setAttribute('aria-valuetext', forceText.textContent);
    }
    function chooseSpeed(value) {
      if (speed === 0 && value) block().calm();
      speed = value;
      if (speed === 0 && run && !run.isDone) finishAtOnce();
      examplePage.press(speedButtons, speeds.indexOf(speed));
      draw();
    }
    // A click on the block pokes the nearest place of its surface; a click beside it, and the visitor's first click, uses the finger that waits there.
    function pokeAt(event) {
      if (act === START) leadOn();
      else if (act === VISITOR) pokePlace(event);
    }
    function pokePlace(event) {
      var place = stage.canvas.getBoundingClientRect(), b = block();
      var x = ((event.clientX - place.left) / place.width - 0.5) * WIDE, y = HIGH - GROUND - (event.clientY - place.top) / place.height * HIGH;
      var row = Math.max(0, Math.min(b.rows - 1, Math.round(y / TOP * (b.rows - 1)))), inside = b.home[2 * (row * b.columns + b.columns - 1)] - Math.abs(x);
      if (inside < 0 || !hasPoked) poke([pokeSide(x < 0 ? 0 : 1)]);
      else if (TOP - y < inside) poke([topFinger(b, x, depth())]);
      else poke([pokeSide(x < 0 ? 0 : 1, Math.max(0.15, Math.min(0.95, y / TOP)))]);
    }
    function addStage(parent) {
      var panel = examplePage.panel(parent, 'var(--orange)', ' ', ' '), box, row;
      stageTitle = panel.querySelector('h2');
      stageRule = panel.querySelector('p');
      box = html(panel, 'div', 'jelly-stage');
      stage = makeCanvas(box, 'The block on its plate, with a finger on each side', WIDE, HIGH);
      stage.canvas.onclick = pokeAt;
      row = html(box, 'p', 'jelly-meter');
      html(row, 'span', '', 'Wobble that the pen can feel');
      meter = html(html(row, 'i'), 'i');
      row = html(panel, 'div', 'jelly-pokes');
      pokes = [['← Poke left', function () { poke([pokeSide(0)]); }], ['Poke the top', function () { poke([topFinger(block(), wandered(0, 0.1), depth())]); }],
        ['Poke both sides', function () { poke([pokeSide(0), pokeSide(1)]); }], ['Poke right →', function () { poke([pokeSide(1)]); }]].map(function (choice) {
        var button = html(row, 'button', '', choice[0]);
        button.onclick = choice[1];
        return button;
      });
      extras = html(panel, 'div', 'jelly-extras');
      row = html(extras, 'label', 'jelly-force');
      html(row, 'span', '', 'How hard');
      slider = html(row, 'input');
      slider.type = 'range';
      slider.min = 0.5;
      slider.max = 1.5;
      slider.step = 0.1;
      forceText = html(row, 'b');
      slider.oninput = function () { setForce(+slider.value); };
      slider.onpointerup = function () { slider.blur(); };       // the arrow keys poke again after the mouse let it go
      row = html(extras, 'div', 'page-bar');
      blockButtons = examplePage.buttons(row, 'Block', ['Jelly', 'Wood'], chooseBlock);
      speedButtons = examplePage.buttons(row, 'Speed', speeds.map(function (value) { return value === 0 ? 'No movement' : value === 1 ? 'Real time' : 'Slow motion'; }), function (n) { chooseSpeed(speeds[n]); });
    }
    function addPaper(parent) {
      var panel = examplePage.panel(parent, 'var(--blue)', 'The pen without a memory', ' '), side;
      paperRule = panel.querySelector('p');
      panel.classList.add('jelly-paper');
      paper = makeCanvas(panel, 'The drawing of the pen', SHEET_WIDE, SHEET_HIGH);
      side = html(panel, 'div');
      verdict = html(side, 'p', 'jelly-verdict');
      number = html(html(side, 'p', 'jelly-number'), 'b');
      numberText = html(number.parentNode, 'span');
      dots = html(side, 'p', 'jelly-dots');
    }

    function addNotes(parent) {
      notes = html(parent, 'div');
      html(notes, 'p', 'jelly-note', 'The test: ' + data.testPokes + ' new pokes for each block. The pen made ' + data.arms[0].good + ' good drawings with the jelly and ' + data.arms[1].good +
        ' with the wood. With sensors that feel even the tiny bends of the wood it made ' + data.arms[2].good + '. A drawing is good if the pen is on average less than ' + 100 * GOOD_ERROR +
        ' % of the drawing’s width away from the wanted animal, nearer to it than to the other one, and up or down at the right moments (' + 100 * GOOD_PEN + ' % of the time).');
      html(notes, 'p', 'jelly-note', 'The keys ← and → poke, too. No two pokes are quite the same, as in the practice, and every drawing begins with a block at rest. Slow motion is four times slower than real time.');
    }

    examplePage.heading(root, data.title, data.problem, data.task);
    top = html(root, 'div', 'jelly-top');
    news = examplePage.lesson(top);
    again = html(top, 'button', '', 'Once more');
    again.onclick = playStep;
    next = html(top, 'button', 'page-next page-next-fixed');
    next.onclick = leadOn;
    panels = html(root, 'div', 'page-panels jelly-panels');
    addStage(panels);
    addPaper(panels);
    if (isSmall) root.appendChild(extras);               // below the drawing, which stays in view
    wall = html(root, 'div', 'jelly-wall');
    addNotes(root);
    examplePage.reference(root, ['After two papers on bodies that compute: Hauser, Ijspeert, Füchslin, Pfeifer and Maass (2011), ',
      ['Towards a theoretical foundation for morphological computation with compliant bodies', 'https://doi.org/10.1007/s00422-012-0471-0'],
      '; Nakajima, Hauser, Li and Pfeifer (2015), ', ['Information processing via physical soft body', 'https://doi.org/10.1038/srep10487'], '.']);
    wake = examplePage.frameLoop(isMoving, advance);
    document.addEventListener('keydown', function (event) {
      var side = { ArrowLeft: 0, ArrowRight: 1 }[event.key];
      if (side === undefined || event.repeat || event.altKey || event.ctrlKey || event.metaKey || event.target.type === 'range' || act !== VISITOR) return;
      event.preventDefault();
      poke([pokeSide(side)]);
    });
    window.addEventListener('resize', draw);
    chooseBlock(1);
    chooseSpeed(speed);
  }

  return { show: show };
}());
