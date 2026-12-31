// Shows a mouse that carries a burning match through heavy rain, steered in four ways one after the other: rainView.show(element, data) is the only entry.
// data is what DodgingTheRain.lpr writes. The rain, what the network sees and the motion are those of that program.
var rainView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText, f32 = Math.fround;
  var STEP = 0.02, YARD = 3, TOP = 1, GRIP = 4, HALF = 0.4, LONGEST = 500, FLAME = 0.005, TALL = 0.020;    // seconds, metres, m/s, m/s2
  var AHEAD = 0.3, SLICES = 5, SIDE = 7, SOON = [0.04, 0.08, 0.13, 0.20, 0.30].map(f32), CELL = [0.005, 0.0075, 0.012, 0.020, 0.030].map(f32);
  var TILE = 0.04, TICK = 0.05, NX = 64, NY = 32, NT = 80;                // the rain lies in boxes of 4 x 4 cm and 0.05 s, again and again
  var VISITOR_STEP = 0.004;                                               // a hand is obeyed at once; the network decides every 0.02 s

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function wrap(value, size) { return (value % size + size) % size; }

  // ---- the rain: x and y in the box, t the moment at which the drop is as high as the flame, d its width, v its speed
  function makeRain(count, sizes) {
    var rain = { first: new Int32Array(NX * NY * NT + 1) }, n, i;
    ['x', 'y', 't', 'd', 'v'].forEach(function (key) { rain[key] = new Float32Array(count); });
    for (n = 0; n < count; n++) rain.first[1 + Math.floor(Math.random() * NX * NY * NT)]++;
    for (i = 0; i < NX * NY * NT; i++) rain.first[i + 1] += rain.first[i];
    for (n = 0; n < count; n++) {
      rain.x[n] = Math.random() * TILE;
      rain.y[n] = Math.random() * TILE;
      rain.t[n] = Math.random() * TICK;
      rain.d[n] = sizes[Math.floor(Math.random() * sizes.length)];
      rain.v[n] = 9.65 - 10.3 * Math.exp(-600 * rain.d[n]);
    }
    return rain;
  }

  // Calls visit(x, y, t, d, v) for every drop in the boxes that this part of the yard touches during one tick.
  function eachDrop(rain, tick, left, right, near, far, visit) {
    var bx, by, box, i;
    for (by = Math.floor(near / TILE); by <= Math.floor(far / TILE); by++) {
      for (bx = Math.floor(left / TILE); bx <= Math.floor(right / TILE); bx++) {
        box = (wrap(tick, NT) * NY + wrap(by, NY)) * NX + wrap(bx, NX);
        for (i = rain.first[box]; i < rain.first[box + 1]; i++) visit(bx * TILE + rain.x[i], by * TILE + rain.y[i], tick * TICK + rain.t[i], rain.d[i], rain.v[i]);
      }
    }
  }

  // Where the drops will be, seen from the place at which the flame will be then if the mouse just goes on as it does.
  function look(rain, at, off, view) {
    var tick, k, m, reach, px, py;
    function add(x, y, t, d) {
      var tau = t - at.t, k = 0, u, w, cx, cy, p, q, much = (FLAME + 1.5 * d) / 0.007;
      if (tau <= 0 || tau >= AHEAD) return;
      while (k < SLICES - 1 && SOON[k] < tau) k++;
      u = (x - at.x - at.vx * tau) / CELL[k] + 3;
      w = (y - at.y - at.vy * tau) / CELL[k] + 3;
      cx = Math.floor(u);
      cy = Math.floor(w);
      for (p = 0; p < 2; p++) for (q = 0; q < 2; q++) if (cx + p >= 0 && cx + p < SIDE && cy + q >= 0 && cy + q < SIDE) {
        view[(k * SIDE + cy + q) * SIDE + cx + p] += much * Math.abs(1 - p - (u - cx)) * Math.abs(1 - q - (w - cy));
      }
    }
    view.fill(0);
    view.set([at.vx / TOP, at.vy / TOP, off / HALF], SLICES * SIDE * SIDE);
    for (tick = Math.floor(at.t / TICK); tick <= Math.floor((at.t + AHEAD) / TICK); tick++) {
      m = Math.min(AHEAD, (tick + 1) * TICK - at.t);
      k = 0;
      while (k < SLICES - 1 && SOON[k] < m) k++;
      reach = CELL[k] * (SIDE + 1) / 2 + TICK / 2 * TOP;
      m = (tick + 0.5) * TICK - at.t;
      px = at.x + at.vx * m;
      py = at.y + at.vy * m;
      eachDrop(rain, tick, px - reach, px + reach, py - reach, py + reach, add);
    }
    return view;
  }

  // After how many seconds of this step a drop puts the flame out, or null.
  function findHit(rain, at, ax, ay, seconds) {
    var tick, first = null;
    function check(x, y, t, d, v) {
      var tau = t - at.t, w = (TALL + d) / 2 / v, from = Math.max(0, tau - w), to = Math.min(seconds, tau + w), x0, y0, dx, dy, u, s, l;
      if (from > to || (first !== null && first <= from)) return;
      x0 = at.x + at.vx * from + 0.5 * ax * from * from;
      y0 = at.y + at.vy * from + 0.5 * ay * from * from;
      dx = at.x + at.vx * to + 0.5 * ax * to * to - x0;                     // the way of the flame while the drop falls past it
      dy = at.y + at.vy * to + 0.5 * ay * to * to - y0;
      u = x - x0;
      s = y - y0;
      l = dx * dx + dy * dy;
      if (l > 1e-14) l = limit((u * dx + s * dy) / l, 0, 1);
      if (Math.pow(u - l * dx, 2) + Math.pow(s - l * dy, 2) < Math.pow(FLAME + 1.5 * d, 2)) first = from;
    }
    for (tick = Math.floor((at.t - 0.004) / TICK); tick <= Math.floor((at.t + seconds + 0.004) / TICK); tick++) {
      eachDrop(rain, tick, at.x - 0.05, at.x + 0.05, at.y - 0.05, at.y + 0.05, check);
    }
    return first;
  }

  // ---- one crossing. driver.push(run) returns two numbers: on or back, left or right
  var OUT = 'out', HOME = 'home', LATE = 'late';
  function newStart() { return { x: Math.random() * NX * TILE, y: Math.random() * NY * TILE, t: Math.random() * NT * TICK }; }

  // A start at which nothing falls on the flame in the first moment, for a hand that has just begun.
  function dryStart(rain) {
    var start;
    do start = newStart(); while (findHit(rain, Object.assign({ vx: 0, vy: 0 }, start), 0, 0, 0.25) !== null);
    return start;
  }

  function makeRun(rain, start, driver) {
    var run = { rain: rain, start: start, x: 0, y: 0, vx: 0, vy: 0, seconds: 0, verdict: null }, step = null;
    // Everything in the coordinates of the rain.
    run.at = function () { return { x: start.x + run.x, y: start.y + run.y, vx: run.vx, vy: run.vy, t: start.t + run.seconds }; };
    function plan() {
      var push = driver.push(run), l = Math.max(1, Math.hypot(push[0], push[1])), length = driver.step;
      var vx = limit(run.vx + GRIP * push[0] / l * length, -TOP, TOP), vy = limit(run.vy + GRIP * push[1] / l * length, -TOP, TOP);
      if (Math.abs(run.y + (run.vy + vy) / 2 * length) > HALF) vy = run.vy = 0;                             // the walls
      step = { x: run.x, y: run.y, fromX: run.vx, fromY: run.vy, vx: vx, vy: vy, ax: (vx - run.vx) / length, ay: (vy - run.vy) / length, began: run.seconds, passed: 0, length: length };
      step.hit = findHit(rain, run.at(), step.ax, step.ay, length);
    }
    function moveTo(passed) {
      step.passed = passed;
      run.x = step.x + step.fromX * passed + 0.5 * step.ax * passed * passed;
      run.y = step.y + step.fromY * passed + 0.5 * step.ay * passed * passed;
      run.vx = step.fromX + step.ax * passed;
      run.vy = step.fromY + step.ay * passed;
      run.seconds = step.began + passed;
    }
    run.advance = function (seconds) {
      while (seconds > 1e-9 && run.verdict === null) {
        if (step === null) plan();
        var end = step.hit === null ? step.length : step.hit, part = Math.min(seconds, end - step.passed);
        seconds -= part;
        moveTo(step.passed + part);
        if (step.passed < end - 1e-9) return;
        if (step.hit !== null) { run.verdict = OUT; return; }
        run.vx = step.vx;
        run.vy = step.vy;
        step = null;
        if (run.x >= YARD) run.verdict = HOME;
        else if (run.seconds > driver.longest - 1e-6) run.verdict = LATE;
      }
    };
    return run;
  }

  function makeNetworkDriver(network) {
    var view = new Float32Array(SLICES * SIDE * SIDE + 3);
    return { step: STEP, longest: LONGEST * STEP, push: function (run) { return network(look(run.rain, run.at(), run.y, view)); } };
  }
  var runner = { step: STEP, longest: LONGEST * STEP, push: function () { return [1, 0]; } };
  var waiter = { step: STEP, longest: LONGEST * STEP, push: function () { return [0, 0]; } };

  // A start at which the mouse that just runs and the one that waits both lose the flame, neither at once nor late, and the
  // network brings it home. null if there is none among many: then nothing is chosen.
  function findTellingStart(rain, networkDriver) {
    var n, start;
    function ended(driver) { var run = makeRun(rain, start, driver); run.advance(LONGEST * STEP + 1); return run; }
    function isTelling() {
      var ran = ended(runner), waited = ended(waiter);
      return ran.verdict === OUT && ran.x > 0.2 && ran.x < 0.9 && waited.verdict === OUT && waited.seconds > 0.3 && waited.seconds < 1.2 && ended(networkDriver).verdict === HOME;
    }
    for (n = 0; n < 300; n++) { start = newStart(); if (isTelling()) return start; }
    return null;
  }
  // wish() returns the speed that the visitor wants, in two numbers. The legs are those of the other mice.
  function makeVisitorDriver(wish) {
    return { step: VISITOR_STEP, longest: Infinity, push: function (run) {
      var speed = wish(run), much = 1 / (GRIP * VISITOR_STEP);
      return [(speed[0] - run.vx) * much, (speed[1] - run.vy) * much];
    } };
  }

  // ---- the picture. The eye looks down at 45 degrees: heights and depths both shrink by TILT
  var TILT = Math.SQRT1_2, HIGH = 0.045, WIDE_VIEW = 0.40, NARROW_VIEW = 0.26, DRY_FROM = -0.02, DRY_TO = 3.02;   // metres
  var WARNED = 0.2, NEAR = 0.12, SPLASH = 0.03, STREAK = 0.045;                                              // s, m, s, m
  var GOAL_CANDLES = [-0.36, -0.27, -0.18, -0.09, 0, 0.09, 0.18, 0.27, 0.36], CANDLE_AT = 3.085;
  var RED = '#ff5a3c', BLUE = '#7fc4ff';

  // The same number from 0 to 1 for the same two numbers.
  function chance(n, kind) { return Math.abs(Math.sin(n * 12.9898 + kind * 78.233) * 43758.5453) % 1; }
  function colour(red, green, blue, alpha) { return 'rgba(' + red + ',' + green + ',' + blue + ',' + alpha + ')'; }

  // Wet stones, 320 mm wide and 240 mm deep, that fit to themselves on every side.
  function makeStones(scale) {
    var tile = document.createElement('canvas'), pen, row, n, x, wide, sum, widths, tone, shift;
    tile.width = Math.round(0.32 * scale);
    tile.height = Math.round(0.24 * TILT * scale);
    pen = tile.getContext('2d');
    pen.scale(tile.width / 320, tile.height / 170);
    pen.fillStyle = '#0f1826';
    pen.fillRect(0, 0, 320, 170);
    for (row = 0; row < 10; row++) {
      widths = [];
      for (n = 0; n < 12; n++) widths.push(20 + 12 * chance(n, row));
      sum = widths.reduce(function (a, b) { return a + b; });
      x = 40 * chance(row, 9);
      for (n = 0; n < 12; n++) {
        wide = widths[n] * 320 / sum;
        tone = 14 * chance(n, row + 20);
        for (shift = -320; shift <= 0; shift += 320) {
          pen.fillStyle = 'rgb(' + [34 + tone, 47 + tone, 68 + tone].map(Math.round) + ')';
          pen.beginPath();
          pen.ellipse(x + shift + wide / 2, row * 17 + 8.5, wide / 2 - 0.6, 8 - chance(n, row + 60), 0.16 * (chance(n, row + 80) - 0.5), 0, 7);
          pen.fill();
          pen.strokeStyle = colour(150, 185, 225, 0.16 + 0.2 * chance(n, row + 40));
          pen.lineWidth = 1.2;
          pen.beginPath();
          pen.ellipse(x + shift + wide / 2, row * 17 + 8.5, wide / 2 - 3, 5.5, 0, 3.6, 5.2);
          pen.stroke();
        }
        x += wide;
      }
    }
    return tile;
  }

  // Draws the mouse in millimetres of the picture; the ground below the flame is 0, 0. mood: OUT, HOME or null. seconds: since the end.
  function drawMouse(pen, run, mood, seconds, clock) {
    var stride = 7 * Math.sin(run.x * 95 + run.y * 60) * Math.min(1, 4 * Math.hypot(run.vx, run.vy)), hop = mood === HOME ? 7 * Math.abs(Math.sin(7 * seconds)) * Math.max(0, 1 - seconds / 4) : 0;
    var droop = mood === OUT ? Math.min(1, 3 * seconds) : 0, wave = 3 * Math.sin(5 * clock);
    function line(path, stroke, width) { pen.strokeStyle = stroke; pen.lineWidth = width; pen.stroke(new Path2D(path)); }
    function fill(path, paint) { pen.fillStyle = paint; pen.fill(new Path2D(path)); }
    function oval(x, y, rx, ry, paint, turn) { pen.fillStyle = paint; pen.beginPath(); pen.ellipse(x, y, rx, ry, turn || 0, 0, 7); pen.fill(); }
    pen.save();
    pen.lineCap = pen.lineJoin = 'round';
    oval(-52, 1, 19, 5, 'rgba(0,0,0,.4)');
    pen.translate(0, -hop);
    line('M-62 -9C-76 -2 -84 ' + (-16 + wave) + ' -100 ' + (-12 - wave), '#d79c96', 2.6);
    line('M-50 -9L' + (-48 - stride) + ' 0h5', '#7d8796', 4);
    oval(-47, -58 + 7 * droop, 8.5, 9 - 4 * droop, '#7d8796');
    line('M-57 -9L' + (-55 + stride) + ' 0h5', '#a9b2c0', 4.4);
    oval(-54, -20, 13, 16.5, '#a9b2c0', 0.25);
    oval(-48, -18, 8, 12, '#dfe3ea', 0.3);
    line('M-46 -34Q-62 ' + (-37 + wave) + ' -72 ' + (-31 - wave), '#c0282d', 5);
    fill('M-49 -43C-49 -55 -36 -57 -30 -49C-27 -45 -22 -43.5 -19 -41C-18 -39 -20 -37.5 -23 -37C-30 -33 -49 -30 -49 -43Z', '#b4bcca');
    oval(-19.5, -40.6, 2.2, 1.9, '#e58a8e');
    line('M-24 -38.5l6 3.5M-25 -38l3 5', 'rgba(255,255,255,.5)', 0.5);
    line('M-47 -33Q-41 -29 -34 -33', '#e0383d', 5.5);
    oval(-31.5, -45.5, 2.1, 2.5 - 1.5 * droop, '#15181d');
    if (!droop) oval(-30.8, -46.4, 0.7, 0.7, '#fff');
    oval(-44, -56 + 8 * droop, 9, 9.5 - 4 * droop, '#b4bcca');
    oval(-43.5, -55.5 + 8 * droop, 6, 6.5 - 3 * droop, '#e9a9a6');
    line('M-27 -19L-1 -26', '#e3c188', 2.2);
    line('M-5 -25L0 -26.2', '#2b211b', 2.6);
    line('M-49 -28Q-38 -20 -24 -20', '#a9b2c0', 4.2);
    oval(-23, -20.2, 2.6, 2.4, '#e9b3ac');
    pen.restore();
    return hop;
  }

  function drawFlame(pen, x, y, size, clock) {
    var lean = 1.6 * Math.sin(11 * clock) + Math.sin(17 * clock);
    pen.save();
    pen.translate(x, y);
    pen.scale(size, size);
    [['#ff8a1f', 1], ['#ffd23e', 0.68], ['#fff7d6', 0.36]].forEach(function (layer) {
      var s = layer[1];
      pen.fillStyle = layer[0];
      pen.beginPath();
      pen.moveTo(0, 1);
      pen.bezierCurveTo(-7 * s, 0, -6 * s, -9 * s, lean * s, -20 * s);
      pen.bezierCurveTo(5 * s, -10 * s, 7 * s, 0, 0, 1);
      pen.fill();
    });
    pen.restore();
  }

  function drawSmoke(pen, seconds) {
    var n, k, y, fade = Math.max(0, 1 - seconds / 3.5);
    pen.lineCap = 'round';
    for (n = 0; n < 2; n++) {
      pen.beginPath();
      for (k = 0; k <= 24; k++) {
        y = Math.min(1, seconds) * 75 * k / 24;
        pen.lineTo((2 + y * 0.12) * Math.sin(y * 0.11 - 3 * seconds + 2 * n), -27 - y);
      }
      pen.strokeStyle = colour(214, 222, 233, (0.6 - 0.25 * n) * fade);
      pen.lineWidth = 2 + 2.5 * n;
      pen.stroke();
    }
  }

  // The close picture of the mouse. draw(run, shown, clock) needs the seconds since the end; aim(event) says where a finger is, in metres from the flame.
  function makeCloseUp(parent) {
    var canvas = html(parent, 'canvas', 'rain-close'), pen = canvas.getContext('2d'), camera = { x: 0, y: 0 }, wide = 0, high = 0, scale = 1, stones, flameAt = [0, 0];
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'A mouse with a burning match in the rain');

    function fit() {
      var density = Math.min(2, window.devicePixelRatio || 1), isNarrow = canvas.clientWidth < 480;
      if (canvas.clientWidth === wide && canvas.density === density) return;
      wide = canvas.clientWidth;
      high = Math.round(wide * (isNarrow ? 0.86 : 0.57));
      canvas.density = density;
      canvas.style.height = high + 'px';
      canvas.width = wide * density;
      canvas.height = high * density;
      scale = wide / (isNarrow ? NARROW_VIEW : WIDE_VIEW);
      stones = makeStones(scale * density);
    }
    function across(x) { return (x - camera.x) * scale + wide * 0.5; }
    function down(y, height) { return high * 0.62 - ((y - camera.y) + (height || 0)) * TILT * scale; }
    // The frame runs with the mouse and gives way a little when it swerves.
    function target(run) {
      var lead = run.verdict === null ? 0.1 : 0;
      return { x: run.x + lead * run.vx + 0.12 * wide / scale, y: run.y + lead * run.vy };
    }

    function drawGround(run) {
      var pattern = pen.createPattern(stones, 'repeat'), density = canvas.density, x, n, light = run.verdict === HOME ? 0.42 : 0.28, warm;
      pattern.setTransform(new DOMMatrix([1 / density, 0, 0, 1 / density, across(0), down(0)]));
      pen.fillStyle = pattern;
      pen.fillRect(0, 0, wide, high);
      [[HALF + 0.03, 1], [-HALF - 0.03, -1]].forEach(function (wall) {        // a hedge on both sides
        var edge = down(wall[0]);
        pen.fillStyle = '#16301f';
        pen.fillRect(0, wall[1] > 0 ? edge - high * 2 : edge, wide, high * 2);
        pen.fillStyle = '#25502f';
        for (n = Math.floor((camera.x - 0.3) / 0.02); n < (camera.x + 0.3) / 0.02; n++) {
          pen.beginPath();
          pen.arc(across(n * 0.02), edge - wall[1] * 0.004 * scale, (0.012 + 0.005 * chance(n, 3)) * scale, 0, 7);
          pen.fill();
        }
      });
      [[-9, DRY_FROM], [YARD, YARD + 9]].forEach(function (floor) {           // the wooden floors, where it is dry
        var left = Math.max(0, across(floor[0])), right = Math.min(wide, across(floor[1]));
        if (right <= left) return;
        pen.fillStyle = '#6b4a2e';
        pen.fillRect(left, 0, right - left, high);
        pen.strokeStyle = '#4d3420';
        pen.lineWidth = 2;
        for (n = -12; n <= 12; n++) { pen.beginPath(); pen.moveTo(left, down(n * 0.05)); pen.lineTo(right, down(n * 0.05)); pen.stroke(); }
        pen.fillStyle = '#9a7048';
        pen.fillRect(floor[0] < 0 ? right - 0.008 * scale : left, 0, 0.008 * scale, high);
      });
      x = across(YARD);
      if (x < wide * 1.6) {
        warm = pen.createLinearGradient(x - 0.25 * scale, 0, x + 0.05 * scale, 0);
        warm.addColorStop(0, colour(255, 180, 80, 0));
        warm.addColorStop(1, colour(255, 180, 80, light));
        pen.fillStyle = warm;
        pen.fillRect(0, 0, wide, high);
      }
    }

    // The light of the flame on the stones.
    function drawLight(run, clock) {
      var x = across(run.x), y = down(run.y), size = 0.15 * scale * (1 + 0.03 * Math.sin(13 * clock)), glow = pen.createRadialGradient(x, y, 0, x, y, size);
      glow.addColorStop(0, colour(255, 170, 70, 0.62));
      glow.addColorStop(0.35, colour(255, 140, 50, 0.24));
      glow.addColorStop(1, colour(255, 120, 40, 0));
      pen.globalCompositeOperation = 'lighter';
      pen.fillStyle = glow;
      pen.fillRect(0, 0, wide, high);
      pen.globalCompositeOperation = 'source-over';
    }

    function eachVisible(run, from, to, visit) {
      var start = run.start, now = start.t + run.seconds, half = wide / scale / 2 + 0.01, tick;
      for (tick = Math.floor((now + from) / TICK); tick <= Math.floor((now + to) / TICK); tick++) {
        eachDrop(run.rain, tick, start.x + camera.x - half, start.x + camera.x + half, start.y + camera.y - high / scale, start.y + camera.y + high / scale, function (x, y, t, d, v) {
          x -= start.x;
          y -= start.y;
          t -= now;
          if (x > DRY_FROM && x < DRY_TO && t > from && t < to) visit(x, y, t, d, v);
        });
      }
    }
    // Does this drop hit if the mouse goes on as it does? As in findHit, the drop takes a moment to fall past the flame.
    function isOnCourse(run, x, y, t, d, v) {
      var w = (TALL + d) / 2 / v, aside = x - run.x - run.vx * t, beside = y - run.y - run.vy * t, speed = run.vx * run.vx + run.vy * run.vy, shift;
      if (run.verdict !== null || t < -w || t > AHEAD) return false;
      shift = speed > 0 ? limit((aside * run.vx + beside * run.vy) / speed, Math.max(-w, -t), w) : 0;
      return Math.hypot(aside - run.vx * shift, beside - run.vy * shift) < FLAME + 1.5 * d;
    }
    function ring(x, y, radius, part) {
      pen.beginPath();
      pen.ellipse(across(x), down(y), radius * scale, radius * TILT * scale, 0, 0, 7);
      if (part === undefined) pen.stroke(); else pen.fill();
    }
    // The spot below the flame, and where the next drops come down. A mark stays until its drop has landed.
    function drawMarks(run) {
      pen.fillStyle = '#ffe08a';
      if (run.verdict === null) ring(run.x, run.y, FLAME, 1);
      eachVisible(run, -HIGH / 4, AHEAD, function (x, y, t, d, v) {
        var size = 1.5 * d, isRed = isOnCourse(run, x, y, t, d, v), late = Math.min(1, 1 - t / (isRed ? AHEAD : WARNED));
        if (!isRed && (t < -HIGH / v || run.verdict !== null || t > WARNED || Math.hypot(x - run.x, y - run.y) > NEAR)) return;
        pen.strokeStyle = pen.fillStyle = isRed ? RED : BLUE;
        pen.lineWidth = isRed ? 2.5 : 1.2;
        pen.globalAlpha = isRed ? 1 : 0.75 * late;
        ring(x, y, size);
        if (isRed) ring(x, y, size + 0.03 * (1 - late));
        pen.globalAlpha = isRed ? 0.35 + 0.5 * late : 0.4 * late;
        ring(x, y, size * Math.max(0, late), 1);
      });
      pen.globalAlpha = 1;
    }
    // All drops in the air, behind or in front of the mouse, and their splashes.
    function drawDrops(run, isBehind) {
      eachVisible(run, -HIGH / 5 - SPLASH, 0.09, function (x, y, t, d, v) {
        var height = HIGH + v * t, since = -height / v, left = across(x), foot = down(y), isRed;
        if (y > run.y !== isBehind) return;
        if (since > 0) {
          if (since > SPLASH) return;
          pen.strokeStyle = colour(190, 215, 240, 0.55 * (1 - since / SPLASH));
          pen.lineWidth = 1.2;
          ring(x, y, d + 0.35 * since);
          pen.beginPath();
          pen.moveTo(left - (0.5 * d + 0.12 * since) * scale, foot - 0.008 * scale * Math.sin(Math.PI * since / SPLASH));
          pen.lineTo(left - 0.4 * d * scale, foot);
          pen.moveTo(left + (0.5 * d + 0.12 * since) * scale, foot - 0.008 * scale * Math.sin(Math.PI * since / SPLASH));
          pen.lineTo(left + 0.4 * d * scale, foot);
          pen.stroke();
          return;
        }
        isRed = isOnCourse(run, x, y, t, d, v);
        pen.strokeStyle = isRed ? RED : colour(165, 200, 240, isBehind ? 0.5 : 0.7);
        pen.lineWidth = Math.max(1, d * scale * 0.7);
        pen.lineCap = 'round';
        pen.beginPath();
        pen.moveTo(left, down(y, height));
        pen.lineTo(left, down(y, height + STREAK));
        pen.stroke();
      });
    }
    function drawCandles(run, shown) {
      GOAL_CANDLES.forEach(function (y, n) {
        var x = across(CANDLE_AT), foot = down(y), isLit = run.verdict === HOME && shown > 0.5 + 2.5 * Math.abs(y - run.y), glow;
        if (x > wide + 90) return;
        pen.fillStyle = '#e9dcc0';
        pen.fillRect(x - 0.006 * scale, foot - 0.024 * scale, 0.012 * scale, 0.024 * scale);
        pen.fillStyle = '#c9b48c';
        pen.fillRect(x + 0.002 * scale, foot - 0.024 * scale, 0.004 * scale, 0.024 * scale);
        if (!isLit) return;
        glow = pen.createRadialGradient(x, foot - 0.03 * scale, 0, x, foot - 0.03 * scale, 0.07 * scale);
        glow.addColorStop(0, colour(255, 190, 90, 0.55));
        glow.addColorStop(1, colour(255, 150, 50, 0));
        pen.fillStyle = glow;
        pen.fillRect(x - 0.07 * scale, foot - 0.1 * scale, 0.14 * scale, 0.14 * scale);
        drawFlame(pen, x, foot - 0.025 * scale, 0.0008 * scale, shown + n);
      });
    }

    return {
      canvas: canvas,
      // The frame jumps to a new mouse, and follows the one it knows.
      jump: function (run) { fit(); camera = target(run); },
      follow: function (run, seconds) {
        var goal = target(run), part = 1 - Math.exp(-seconds / 0.1);
        camera.x += (goal.x - camera.x) * part;
        camera.y += (goal.y - camera.y) * part;
      },
      aim: function (event) {
        var box = canvas.getBoundingClientRect();
        return [(event.clientX - box.left - flameAt[0]) / scale, (flameAt[1] - event.clientY + box.top) / scale / TILT];
      },
      draw: function (run, shown, clock) {
        var glide = run.verdict === HOME ? Object.assign({}, run, { x: run.x + 0.055 * (1 - Math.exp(-3 * shown)) }) : run, hop;
        fit();
        pen.setTransform(canvas.density, 0, 0, canvas.density, 0, 0);
        flameAt = [across(run.x), down(run.y, HIGH)];
        drawGround(run);
        if (run.verdict !== OUT) drawLight(glide, clock);
        drawMarks(run);
        drawDrops(run, true);
        drawCandles(run, shown);
        pen.save();
        pen.translate(across(glide.x), down(glide.y));
        pen.scale(scale / 1000, scale / 1000);
        hop = drawMouse(pen, glide, run.verdict, shown, clock);
        if (run.verdict === OUT) drawSmoke(pen, shown);
        else drawFlame(pen, 0, -26 - hop, 1, clock);
        pen.restore();
        drawDrops(run, false);
      }
    };
  }

  // The whole yard from far away: the way so far, and where the last flames went out.
  function makeYard(parent) {
    var picture = svg(parent, 'svg', { 'class': 'rain-yard', viewBox: '0 0 720 64', role: 'img', 'aria-label': 'The whole yard, three metres long' }), windows, dot, way, crosses;
    function place(x) { return 60 + 580 * x / YARD; }
    function shape(path, fill) { return svg(picture, 'path', { d: path, fill: fill }); }
    svg(picture, 'rect', { width: 720, height: 64, fill: '#101a2b' });
    svg(picture, 'rect', { y: 50, width: 720, height: 14, fill: '#26364d' });
    shape('M8 50V30L4 32L30 12L56 32L52 30V50Z', '#4a3a30');
    shape('M36 50V32h14v18Z', '#17110d');
    shape('M640 50V26H636L678 4L720 26H716V50Z', '#5a4334');
    windows = [shape('M644 50V32h13v18Z', ''), shape('M668 30h12v11h-12ZM692 30h12v11h-12Z', '')];
    [1, 2].forEach(function (metre) { svg(picture, 'path', { d: 'M' + place(metre) + ' 50v14', stroke: '#8fa3bd', 'stroke-width': 2 }); });
    way = svg(picture, 'path', { stroke: '#ffb347', 'stroke-width': 3, fill: 'none' });
    crosses = svg(picture, 'path', { stroke: '#a9b8cb', 'stroke-width': 2.5, 'stroke-linecap': 'round', fill: 'none' });
    dot = svg(picture, 'g', {});
    svg(dot, 'circle', { r: 11, fill: '#ff9d3c', opacity: 0.35 });
    svg(dot, 'path', { d: 'M0 7C-7 5 -5 -3 0 -10C5 -3 7 5 0 7Z', fill: '#ffd23e' });
    return function (run, lost) {
      var x = place(limit(run.x, 0, YARD));
      windows.forEach(function (part, n) { part.setAttribute('fill', run.verdict === HOME ? '#ffd76a' : n ? '#2a2019' : '#c98a3a'); });
      way.setAttribute('d', 'M60 57H' + x.toFixed(1));
      dot.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 38)');
      dot.setAttribute('visibility', run.verdict === OUT ? 'hidden' : 'visible');
      crosses.setAttribute('d', lost.map(function (metres) { return 'M' + (place(metres) - 4).toFixed(1) + ' 38l8 8m0 -8l-8 8'; }).join(''));
    };
  }

  // ---- the game
  var SPEEDS = [0.1, 0.2, 1], SPEED_NAMES = ['10× slower', '5× slower', 'Real time'];
  var SLOW = 0, BRISK = 1;                                                    // the first is for watching, the second for the visitor
  // The order of the story: the button "Next" leads from one to the following.
  var STRAIGHT = 0, WAITING = 1, NETWORK = 2, VISITOR = 3, SHOW_SECONDS = 4, READY_SECONDS = 0.8, REMEMBERED = 12;
  var VISITOR_RAIN = 0.25;                                                    // the part of the drops that falls on the visitor

  // Crossings one after the other. hand: { keys: {}, aim: null or metres from the flame }, what the visitor wants.
  // story: how far the visitor has come in the story. seen: whose first try has ended. burned: for how many seconds the flame burned.
  function makeGame(network, data) {
    var sizes = examplePage.singles(data.sizes), rain = makeRain(data.drops, sizes), visitorRain = makeRain(Math.round(data.drops * VISITOR_RAIN), sizes);
    var game = { who: STRAIGHT, story: STRAIGHT, seen: [], tries: 0, home: 0, best: 0, hand: { keys: {}, aim: null } }, held = 0, hasBegun = [];
    var drivers = [runner, waiter, makeNetworkDriver(network), makeVisitorDriver(wish)], tellingStart = findTellingStart(rain, drivers[NETWORK]);
    function wish() {
      var keys = game.hand.keys, aim = game.hand.aim, way, speed;
      if (aim === null) return [(keys.ArrowRight || 0) - (keys.ArrowLeft || 0), (keys.ArrowUp || 0) - (keys.ArrowDown || 0)];
      way = Math.hypot(aim[0], aim[1]);
      if (way < 0.004) return [0, 0];
      speed = Math.min(TOP, Math.sqrt(GRIP * way));                          // slow enough to stop there
      return [speed * aim[0] / way, speed * aim[1] / way];
    }
    function begin() {
      game.isChosen = game.who !== VISITOR && !hasBegun[game.who] && tellingStart !== null;       // the first try of each is in the same rain
      hasBegun[game.who] = true;
      if (game.who === VISITOR) game.run = makeRun(visitorRain, dryStart(visitorRain), drivers[VISITOR]);
      else game.run = makeRun(rain, game.isChosen ? tellingStart : newStart(), drivers[game.who]);
      game.isWaiting = game.who === VISITOR;
      game.shown = held = 0;
    }
    function finish() {
      var run = game.run;
      game.burned = run.seconds;
      if (run.verdict === OUT) game.lost = game.lost.concat(limit(run.x, 0, YARD)).slice(-REMEMBERED);
      if (game.who !== VISITOR) return;
      game.tries++;
      if (run.verdict === HOME) game.home++;
      game.best = Math.max(game.best, limit(run.x, 0, YARD));
    }
    game.choose = function (who) {
      if (who !== game.who) game.lost = [];
      game.who = who;
      begin();
    };
    // A key or a finger of the visitor: takes the match, and starts the rain that waits.
    game.take = function () {
      if (game.who !== VISITOR || (game.run.verdict !== null && game.shown > READY_SECONDS)) game.choose(VISITOR);
      else game.isWaiting = false;
    };
    function isPushing() { var keys = game.hand.keys; return game.hand.aim !== null || !!(keys.ArrowRight || keys.ArrowLeft || keys.ArrowUp || keys.ArrowDown); }
    // seconds: those of the rain; real: those of the visitor.
    game.advance = function (seconds, real) {
      if (game.isWaiting) {
        held = isPushing() ? held + real : 0;                                 // a key that is still down starts the next try, too
        if (held > READY_SECONDS) game.isWaiting = false;
        return;
      }
      if (game.run.verdict === null) {
        game.run.advance(seconds);
        if (game.run.verdict !== null) finish();
      } else {
        game.run.seconds += seconds;                                          // the rain goes on
        game.shown += real;
        if (game.shown > READY_SECONDS) game.seen[game.who] = true;
        if (game.shown > SHOW_SECONDS && (game.who >= NETWORK || game.who < game.story)) game.choose(game.who);     // before that, the button leads on
      }
    };
    game.lost = [];
    begin();
    return game;
  }

  function metresText(metres) { return metres.toFixed(2) + '\xa0m'; }
  function statusText(game, isPlaying) {
    var run = game.run;
    if (run.verdict === OUT) return 'Out. A drop hit the flame.';
    if (run.verdict === HOME) return 'Home! The flame is still burning.';
    if (run.verdict === LATE) return 'Time is up. It did not get across.';
    if (!isPlaying) return 'Press Play.';
    if (game.isWaiting) return 'Your turn. The rain waits for you.';
    return 'Burning.';
  }
  function percent(score) { return score.home + ' %'; }
  function lessonText(game, data) {
    var run = game.run, isOut = run.verdict === OUT, isHome = run.verdict === HOME, inTest = 'In the test it brought ' + percent(data.network) + ' of the flames home';
    if (game.who === STRAIGHT) {
      if (isOut) return 'The flame ran into a drop after ' + metresText(run.x) + '. In the test it came ' + metresText(data.straight.metres) + ' far on average when the mouse just ran.';
      return isHome ? 'This time no drop was in the way. In the test that happened in ' + percent(data.straight) + ' of the tries.' :
        'The simple way: the mouse runs straight on, as fast as it can, and does not look at the drops.';
    }
    if (game.who === WAITING) {
      if (isOut) return 'A drop fell on the flame after ' + examplePage.secondsText(game.burned) + '. In the test that took ' + examplePage.secondsText(data.waiting.seconds) + ' on average. So waiting does not help.';
      return (game.isChosen ? 'The first rain again. ' : '') + 'What if the mouse waits, and stays where it is?';
    }
    if (game.who === NETWORK) {
      if (isHome) return 'Home! Nobody told the network that drops are bad. In ' + data.tries.toLocaleString('en-US') + ' practice tries its only reward was how far the flame came.';
      if (run.verdict !== null) return 'The network fails, too. ' + inTest + '. It tries again by itself.';
      if (!data.hasLearned) return 'Now a network steers the mouse, but it has learned little. ' + inTest + '.' + (game.isChosen ? ' The page picked this rain because the network gets home in it.' : '');
      if (game.isChosen) return 'Now the network, in the first rain again. The page picked this rain: only the network gets home in it. In the test it brought ' + percent(data.network) + ' home.';
      return 'A new rain, not chosen. The network steers. ' + inTest + ', so it can fail.';
    }
    if (isHome) return 'You did it! And you knew what a drop does. The network had to find out.';
    if (isOut) return 'Out after ' + metresText(run.x) + '. Step up or down as soon as you see a red ring, then run on. Your best: ' + metresText(game.best) + '.';
    return 'Hold the right arrow key, or drag to the right in the picture. When a red ring appears, step up or down, away from it, or stop.';
  }
  function yardText(game) {
    if (game.who === VISITOR) return 'Easier for you than for the network: only a quarter of the drops, and none hits the flame in the first moment. Too fast? Press “10× slower”.';
    return 'Yellow spot: below the flame. Red ring: this drop will hit the flame unless the mouse changes its way. Blue: drops nearby.';
  }

  function show(root, data) {
    var game = makeGame(exampleNet.load(data.net), data), clock = 0, player, left, right, scene, drawYard, lesson, number, unit, status, choice, next, note, crossNote, result, heads;
    var shownRun = null, isDragging = false, narrow = window.matchMedia('(max-width:820px)');

    function draw() {
      var run = game.run, isWait = game.who === WAITING;
      if (scene.canvas.clientWidth) {                                       // without a width the page is not laid out now
        if (run !== shownRun) { scene.jump(run); shownRun = run; }
        scene.draw(run, game.shown, clock);
      }
      drawYard(run, game.lost);
      crossNote.style.visibility = game.lost.length ? 'visible' : 'hidden';
      setText(number, isWait ? (run.verdict === null ? run.seconds : game.burned).toFixed(1) : limit(run.x, 0, YARD).toFixed(2));
      setText(unit, isWait ? 'seconds in the rain' : 'of 3 metres');
      setText(status, statusText(game, player.isPlaying()));
      status.className = 'rain-status' + (run.verdict === null ? '' : run.verdict === HOME ? ' rain-good' : ' rain-bad');
      setText(lesson, lessonText(game, data));
      setText(left.querySelector('.page-rule'), yardText(game));
      examplePage.press(choice.buttons, game.who);
      choice.buttons.forEach(function (button, n) { button.hidden = n > game.story; });
      [data.straight, data.waiting, data.network].forEach(function (score, n) { setText(choice.results[n], game.seen[n] ? percent(score) : ''); });
      setText(choice.results[VISITOR], game.tries ? game.home + ' of ' + game.tries : '–');
      setText(heads, game.seen.length ? 'Flames that got home, of ' + data.exam + ' test tries:' : 'Who steers the mouse?');
      note.hidden = !game.seen[NETWORK];
      next.hidden = game.story === VISITOR || !game.seen[game.story];
      setText(next, ['Next: the mouse waits', 'Next: the network steers', 'Next: carry the match yourself'][game.story] || '');
      scene.canvas.classList.toggle('rain-held', game.who === VISITOR);
    }
    // Does what may change who steers; the visitor gets a speed of his own.
    function change(action) {
      var wasVisitor = game.who === VISITOR;
      action();
      if ((game.who === VISITOR) !== wasVisitor) player.setSpeed(SPEEDS[wasVisitor ? SLOW : BRISK]);
      player.draw();
    }
    function choose(who) { change(function () { game.choose(who); }); }
    function leadOn() {
      game.story++;
      choose(game.story);
      player.play();
      if (narrow.matches) lesson.scrollIntoView();                          // the lesson and the picture in one view
    }
    // On a small screen the metres stand in the picture, so that everything is in sight.
    function placeResult() { if (narrow.matches) scene.canvas.before(result); else right.insertBefore(result, next); }
    function letGo() { isDragging = false; game.hand.aim = null; }

    examplePage.heading(root, data.title, data.problem, 'First the mouse just runs, then it waits. Then a small neural network steers it, and then you.');
    player = examplePage.endlessPlayer(root, { speeds: SPEEDS, speedNames: SPEED_NAMES, speed: SPEEDS[SLOW], draw: draw, advance: function (seconds, real) {
      clock += real;
      game.advance(seconds, real);
      scene.follow(game.run, seconds);
    } });
    lesson = examplePage.lesson(root.querySelector('.page-bar'));
    player.panels.classList.add('rain-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', 'The yard', ' ');
    right = examplePage.panel(player.panels, 'var(--green)', 'The flame', 'One drop puts it out. The house is 3 metres away.');
    scene = makeCloseUp(left);
    drawYard = makeYard(left);
    crossNote = html(left, 'p', 'rain-note', '× A flame went out here.');
    result = html(right, 'div', 'rain-result');
    number = html(result, 'p', 'rain-number');
    unit = html(number, 'span');
    number = number.insertBefore(document.createElement('b'), unit);
    status = html(result, 'p', 'rain-status');
    next = html(right, 'button', 'page-next page-next-fixed');
    next.onclick = leadOn;
    heads = html(right, 'p', 'rain-who');
    choice = examplePage.cards(right, 'Who steers the mouse', [
      { name: 'The mouse just runs', rule: 'Straight on, as fast as it can.', colour: 'var(--orange)', result: '' },
      { name: 'The mouse waits', rule: 'It stays where it is.', colour: 'var(--orange)', result: '' },
      { name: 'The network steers', rule: 'It sees the drops of the next 0.3 seconds.', colour: 'var(--green)', result: '' },
      { name: 'You steer', rule: 'Arrow keys, or drag. Your own tries:', colour: 'var(--blue)', result: '' }
    ], function (who) { choose(who); if (who === VISITOR) scene.canvas.scrollIntoView({ block: 'nearest' }); });
    note = html(root, 'p', 'rain-note', 'In the test the flame came ' + metresText(data.network.metres) + ' far on average with the network, and ' + metresText(data.straight.metres) +
      ' when the mouse just ran. The network decides 50 times a second where to push: on, back, left or right.');
    examplePage.reference(root, ['In this rain ' + data.flux.toLocaleString('en-US') + ' drops wider than 1 mm fall on each square metre every second. Their sizes follow Marshall and Palmer (1948), their speeds Atlas, Srivastava and Sekhon (1973).']);

    scene.canvas.onpointerdown = function (event) {
      if (event.button !== 0 || game.who !== VISITOR) return;
      isDragging = true;
      scene.canvas.setPointerCapture(event.pointerId);
      game.hand.aim = scene.aim(event);
      change(game.take);
    };
    scene.canvas.onpointermove = function (event) { if (isDragging) game.hand.aim = scene.aim(event); };
    scene.canvas.onpointerup = scene.canvas.onpointercancel = letGo;
    scene.canvas.onclick = function () { if (game.story === VISITOR && game.who !== VISITOR) choose(VISITOR); };
    document.addEventListener('keydown', function (event) {
      var isSideways = event.key === 'ArrowLeft' || event.key === 'ArrowRight';
      if (event.ctrlKey || event.altKey || event.metaKey || event.shiftKey || game.story !== VISITOR) return;
      if (!isSideways && (game.who !== VISITOR || !/^Arrow(Up|Down)$/.test(event.key))) return;     // up and down scroll the page until the visitor plays
      event.preventDefault();
      if (event.repeat) return;
      game.hand.keys[event.key] = 1;
      change(game.take);
    });
    document.addEventListener('keyup', function (event) { game.hand.keys[event.key] = 0; });
    window.addEventListener('blur', function () { game.hand.keys = {}; letGo(); });
    narrow.addEventListener('change', placeResult);
    placeResult();
    window.addEventListener('resize', function () { player.draw(); });
    player.draw();
  }

  return { show: show };
}());
