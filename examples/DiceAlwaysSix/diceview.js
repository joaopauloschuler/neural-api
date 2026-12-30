// Two hands throw a die: diceView.show(element, data) is the only entry. data is what PageData of DiceAlwaysSix.lpr writes.
// Every throw is computed here with the rules of that program. Metres, seconds, kilograms. World: y is the way to the mark, z up, x to the visitor.
var diceView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var GRAVITY = 9.81, EDGE = 0.016, ROUND_BY = 0.002, INNER = EDGE / 2 - ROUND_BY, AROUND = INNER * Math.sqrt(3) + ROUND_BY;
  var MASS = 0.00469, INERTIA = 1.917e-7, SPRING = 9000, STICK = 0.7 * SPRING, RUBBING = 1.5, DENT = 0.0005, STEP = 2e-5, LONGEST = 3;
  var INPUTS = 4, FASTEST = 2, UPWARDS = 1, MOST_SPIN = 60 * Math.PI, SHAKY = 0.03, SHAKY_SPIN = 0.1, SHAKY_HOLD = 3 * Math.PI / 180;
  var CORNERS = [0, 1, 2, 3, 4, 5, 6, 7].map(function (k) { return [k & 1 ? INNER : -INNER, k & 2 ? INNER : -INNER, k & 4 ? INNER : -INNER]; });

  function mix(a, b, part) { return a + (b - a) * part; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function add(a, b, times) { return [a[0] + times * b[0], a[1] + times * b[1], a[2] + times * b[2]]; }
  function length(a) { return Math.sqrt(dot(a, a)); }
  function smooth(part) { part = Math.max(0, Math.min(1, part)); return part * part * (3 - 2 * part); }

  // Quaternions are [w, x, y, z].
  function unit4(q) { var size = Math.max(1e-9, Math.hypot(q[0], q[1], q[2], q[3])); return q.map(function (value) { return value / size; }); }
  function turned(axis, angle) { var s = Math.sin(angle / 2) / Math.max(1e-12, length(axis)); return [Math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s]; }
  function times(a, b) {
    return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
  }
  function axes(q) {
    var w = q[0], x = q[1], y = q[2], z = q[3];
    return [[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
      [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]];
  }
  function inWorld(frame, v) { return add(add(add([0, 0, 0], frame[0], v[0]), frame[1], v[1]), frame[2], v[2]); }

  function gauss() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }
  function anyTurn() { return unit4([gauss(), gauss(), gauss(), gauss()]); }

  function newTask() {
    return { far: 0.2 + 0.35 * Math.random(), high: 0.025 + 0.035 * Math.random(), grip: 0.2 + 0.2 * Math.random(), bounce: 0.1 + 0.25 * Math.random() };
  }

  // How the trained hand holds the die (q), how fast it throws (v) and how it spins the die (w). The network answers for a row of throws; only the first is used.
  function networkHand(network, rowLength, task) {
    var row = new Float32Array(rowLength), out;
    row.set([(task.far - 0.375) / 0.1, (task.high - 0.0425) / 0.01, (task.grip - 0.3) / 0.06, (task.bounce - 0.225) / 0.07]);
    out = network(row);
    return { q: unit4([out[0], out[1], out[2], out[3]]), v: [out[4] * FASTEST, out[5] * FASTEST, (out[6] + 1) / 2 * UPWARDS],
      w: [out[7] * MOST_SPIN, out[8] * MOST_SPIN, out[9] * MOST_SPIN] };
  }

  // The same speed and as many turns a second, but held any way and turning about any axis.
  function ordinaryHand(hand) {
    var q = anyTurn(), z = 2 * Math.random() - 1, angle = 2 * Math.PI * Math.random(), spin = length(hand.w), flat = Math.sqrt(1 - z * z);
    return { q: q, v: hand.v, w: [spin * flat * Math.cos(angle), spin * flat * Math.sin(angle), spin * z] };
  }

  function shaken(hand) {
    var r = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(function (axis) { return turned(axis, SHAKY_HOLD * gauss()); }).reduce(times), k = 1 + SHAKY_SPIN * gauss();
    var w = inWorld(axes(r), hand.w).map(function (value) { return value * k; }), rough = SHAKY * length(hand.v);
    return { q: unit4(times(r, hand.q)), w: w, v: hand.v.map(function (value) { return value + rough * gauss(); }) };
  }

  // The loss of the felt's spring that sends a corner back with the part bounce of 0.7 m/s (Hunt and Crossley, 1975).
  function lossFor(bounce) {
    var a = 1e-6, b = 1 / bounce - 1e-9, middle, i;
    for (i = 0; i < 60; i++) {
      middle = (a + b) / 2;
      if (middle * (1 + bounce) > Math.log((1 + middle) / (1 - bounce * middle))) a = middle; else b = middle;
    }
    return middle / 0.7;
  }

  function startDie(hand, task) {
    return { p: [0, 0, task.high], v: [hand.v[0], hand.v[1], hand.v[2] + GRAVITY * STEP / 2], w: hand.w.slice(), q: hand.q.slice(), axes: axes(hand.q),
      grip: task.grip, loss: lossFor(task.bounce), time: 0, quiet: 0, held: CORNERS.map(function () { return { touching: false, x: 0, y: 0 }; }) };
  }

  // One step of TDie.Move in DiceAlwaysSix.lpr.
  function moveDie(die) {
    var p = die.p, v = die.v, w = die.w, q = die.q, a = die.axes[0], b = die.axes[1], c = die.axes[2], spin = Math.sqrt(dot(w, w));
    var fx = 0, fy = 0, fz = -MASS * GRAVITY, tx = 0, ty = 0, tz = 0, k, s, held, low, ax, ay, az, vx, vy, press, sx, sy, px, py, most, pull, h = STEP / 2, n0, n1, n2, n3;
    for (k = 0; k < 8; k++) {
      s = CORNERS[k]; held = die.held[k];
      az = a[2] * s[0] + b[2] * s[1] + c[2] * s[2];
      low = ROUND_BY - p[2] - az;                                  // how deep in the felt
      if (low <= 0) { held.touching = false; continue; }
      if (!held.touching) { held.touching = true; held.x = held.y = 0; }
      ax = a[0] * s[0] + b[0] * s[1] + c[0] * s[2]; ay = a[1] * s[0] + b[1] * s[1] + c[1] * s[2]; az -= ROUND_BY;
      vx = v[0] + w[1] * az - w[2] * ay; vy = v[1] + w[2] * ax - w[0] * az;
      press = SPRING * low * (1 - die.loss * (v[2] + w[0] * ay - w[1] * ax));
      if (press <= 0) { held.x = held.y = 0; continue; }
      sx = held.x + vx * STEP; sy = held.y + vy * STEP;
      px = -STICK * sx - RUBBING * vx; py = -STICK * sy - RUBBING * vy;
      most = die.grip * press; pull = Math.sqrt(px * px + py * py);
      if (pull > most) {                                           // it slides
        px *= most / pull; py *= most / pull;
        pull = STICK * Math.sqrt(sx * sx + sy * sy);
        if (pull > most) { sx *= most / pull; sy *= most / pull; }
      }
      held.x = sx; held.y = sy;
      fx += px; fy += py; fz += press;
      pull = press * DENT / (spin + 2);
      tx += ay * press - az * py - w[0] * pull; ty += az * px - ax * press - w[1] * pull; tz += ax * py - ay * px - w[2] * pull;
    }
    v[0] += fx * STEP / MASS; v[1] += fy * STEP / MASS; v[2] += fz * STEP / MASS;
    w[0] += tx * STEP / INERTIA; w[1] += ty * STEP / INERTIA; w[2] += tz * STEP / INERTIA;
    p[0] += v[0] * STEP; p[1] += v[1] * STEP; p[2] += v[2] * STEP;
    n0 = q[0] - h * (w[0] * q[1] + w[1] * q[2] + w[2] * q[3]); n1 = q[1] + h * (w[0] * q[0] + w[1] * q[3] - w[2] * q[2]);
    n2 = q[2] + h * (w[1] * q[0] + w[2] * q[1] - w[0] * q[3]); n3 = q[3] + h * (w[2] * q[0] + w[0] * q[2] - w[1] * q[1]);
    s = (3 - n0 * n0 - n1 * n1 - n2 * n2 - n3 * n3) / 2;           // length 1 again
    q[0] = n0 * s; q[1] = n1 * s; q[2] = n2 * s; q[3] = n3 * s;
    die.axes = axes(q); die.time += STEP;
    die.quiet = dot(v, v) + dot(w, w) * EDGE * EDGE / 4 < 4e-5 ? die.quiet + STEP : 0;
  }

  // How far up each side looks: +x -x +y -y +z -z. The side that is wanted is always number 4.
  function heights(frame) { return [frame[0][2], -frame[0][2], frame[1][2], -frame[1][2], frame[2][2], -frame[2][2]]; }
  function topSide(frame) { var up = heights(frame); return up.indexOf(Math.max.apply(null, up)); }

  // The numbers on the sides of the die, with the wanted one on side 4. All six are the same die, only held in another way.
  var NUMBERS = { 1: [2, 5, 3, 4, 1, 6], 2: [3, 4, 1, 6, 2, 5], 3: [1, 6, 2, 5, 3, 4], 4: [2, 5, 1, 6, 4, 3], 5: [1, 6, 3, 4, 5, 2], 6: [3, 4, 2, 5, 6, 1] };
  var WORDS = ['', 'One', 'Two', 'Three', 'Four', 'Five', 'Six'], SAMPLE = 25, SAMPLES_PER_SECOND = 1 / (SAMPLE * STEP);

  // From the hand until the die lies still.
  function throwDie(hand, task, wanted) {
    var die = startDie(hand, task), samples = [], i, number;
    function keep() { samples.push({ p: die.p.slice(), q: die.q.slice() }); }
    keep();
    do {
      for (i = 0; i < SAMPLE; i++) moveDie(die);
      keep();
    } while (die.quiet <= 0.02 && die.time <= LONGEST);
    number = NUMBERS[wanted][topSide(die.axes)];
    return { samples: samples, seconds: (samples.length - 1) / SAMPLES_PER_SECOND, far: task.far, wanted: wanted, number: number, isStill: die.quiet > 0.02,
      isHit: die.quiet > 0.02 && number === wanted, miss: Math.hypot(die.p[0], die.p[1] - task.far) };
  }

  // The die at a time of its throw, between two samples.
  function dieAt(thrown, seconds) {
    var at = Math.max(0, Math.min(thrown.samples.length - 1, seconds * SAMPLES_PER_SECOND)), n = Math.min(thrown.samples.length - 2, Math.floor(at)), part = at - n;
    var a = thrown.samples[n], b = thrown.samples[n + 1];
    return { p: a.p.map(function (value, i) { return mix(value, b.p[i], part); }), axes: axes(unit4(a.q.map(function (value, i) { return mix(value, b.q[i], part); }))) };
  }

  // ---- The picture ----
  var TILT = 0.68, DEEP = 2.4, MAX_PIXEL_RATIO = 2, SMALLEST_DIE = 27, WIND_UP = 1, ZOOM_IN = 0.5;
  var LIGHT = [0.33, -0.42, 0.846], IVORY = [250, 245, 232], RED = [224, 40, 48];
  var FORWARD = [-Math.cos(TILT), 0, -Math.sin(TILT)], UP = [-Math.sin(TILT), 0, Math.cos(TILT)];
  var PIPS = { 1: [[0, 0]], 2: [[-1, -1], [1, 1]], 3: [[-1, -1], [0, 0], [1, 1]], 4: [[-1, -1], [1, -1], [-1, 1], [1, 1]],
    5: [[-1, -1], [1, -1], [0, 0], [-1, 1], [1, 1]], 6: [[-1, -1], [-1, 0], [-1, 1], [1, -1], [1, 0], [1, 1]] };
  var ROBOT = { skin: '#c3ccd6', edge: '#5c6773', joint: '#5c6773', sleeve: '#e76624' }, PERSON = { skin: '#f2b98f', edge: '#a8693f', joint: null, sleeve: '#338ced' };

  function scatter(n) { var x = Math.sin(n * 12.9898 + 4.1) * 43758.5453; return x - Math.floor(x); }
  function lit(colour, normal) {
    var light = 0.7 + 0.34 * dot(normal, LIGHT);
    return 'rgb(' + colour.map(function (value) { return Math.min(255, Math.round(value * light)); }) + ')';
  }

  // Looks at the place target from the front and above; wide is how much of the table fits into the picture there.
  function makeCamera(canvas, target, wide) {
    var width = canvas.clientWidth || 560, height = canvas.clientHeight || 300, ratio = Math.min(MAX_PIXEL_RATIO, window.devicePixelRatio || 1), far, zoom;
    wide = Math.min(wide, EDGE * width / SMALLEST_DIE);
    far = DEEP * wide; zoom = DEEP * width;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    return { width: width, height: height, ratio: ratio, target: target, wide: wide, eye: add(target, FORWARD, -far),
      point: function (p) {
        var from = add(p, target, -1), size = zoom / Math.max(0.01, far + dot(from, FORWARD));
        return { x: width / 2 + from[1] * size, y: height / 2 - dot(from, UP) * size, size: size };
      } };
  }

  function outline(pen, camera, places) {
    places.forEach(function (place, n) { var p = camera.point(place); if (n) pen.lineTo(p.x, p.y); else pen.moveTo(p.x, p.y); });
    pen.closePath();
  }
  function area(pen, camera, places, colour) { pen.beginPath(); outline(pen, camera, places); pen.fillStyle = colour; pen.fill(); }
  function circleAt(centre, u, v, radius) {
    var places = [], n;
    for (n = 0; n < 40; n++) places.push(add(add(centre, u, radius * Math.cos(n * Math.PI / 20)), v, radius * Math.sin(n * Math.PI / 20)));
    return places;
  }

  // The six sides of a die: the direction in which each looks and the two directions along it.
  function sides(die) {
    return [0, 1, 2, 3, 4, 5].map(function (n) {
      var axis = n >> 1, sign = n % 2 ? -1 : 1, normal = die.axes[axis].map(function (value) { return sign * value; });
      var u = die.axes[(axis + 1) % 3], v = die.axes[(axis + 2) % 3];
      return { normal: normal, u: u, v: v, square: function (out, half) {
        var middle = add(die.p, normal, out);
        return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(function (c) { return add(add(middle, u, c[0] * half), v, c[1] * half); });
      } };
    });
  }

  // A cube with round edges is a smaller cube with a thick round line about it.
  function drawDie(pen, camera, die, wanted) {
    var visible = [];
    sides(die).forEach(function (side, n) { side.n = n; if (dot(side.normal, add(camera.eye, add(die.p, side.normal, EDGE / 2), -1)) > 0) visible.push(side); });
    pen.beginPath();
    visible.forEach(function (side) { outline(pen, camera, side.square(INNER, INNER)); });
    pen.lineJoin = 'round'; pen.lineWidth = 2 * ROUND_BY * camera.point(die.p).size;
    pen.fillStyle = pen.strokeStyle = '#d9d0b8';
    pen.fill(); pen.stroke();
    visible.forEach(function (side) {
      var isWanted = side.n === 4, middle = add(die.p, side.normal, EDGE / 2);
      pen.lineWidth = 0.0016 * camera.point(die.p).size;
      pen.strokeStyle = lit(isWanted ? RED : IVORY, side.normal);
      area(pen, camera, side.square(EDGE / 2, INNER), pen.strokeStyle);
      pen.stroke();
      pen.beginPath();
      PIPS[NUMBERS[wanted][side.n]].forEach(function (pip) {
        outline(pen, camera, circleAt(add(add(middle, side.u, 0.0039 * pip[0]), side.v, 0.0039 * pip[1]), side.u, side.v, 0.00145));
      });
      pen.fillStyle = isWanted ? '#fff' : '#22262b';
      pen.fill();
    });
  }

  function drawShadow(pen, camera, die) {
    pen.beginPath();
    sides(die).forEach(function (side) {
      if (dot(side.normal, LIGHT) > 0) outline(pen, camera, side.square(EDGE / 2, EDGE / 2).map(function (p) { return add(p, LIGHT, -p[2] / LIGHT[2]); }));
    });
    pen.fillStyle = 'rgba(0,25,12,' + (0.55 - Math.min(0.3, 7 * Math.max(0, die.p[2] - EDGE / 2))) + ')';
    pen.fill();
  }

  // The felt with a ruler along the way, the mark, and the wooden edge of the table at x = rail.
  function drawTable(pen, camera, far, rail) {
    var reach = 0.75 * camera.wide + 0.03, from = camera.target[1] - reach, to = camera.target[1] + reach, first, light, n, k, p, y;
    light = pen.createRadialGradient(camera.width / 2, camera.height * 0.55, 10, camera.width / 2, camera.height / 2, camera.width * 0.7);
    light.addColorStop(0, '#1f8a5b'); light.addColorStop(1, '#0d5236');
    pen.fillStyle = light;
    pen.fillRect(0, 0, camera.width, camera.height);
    pen.fillStyle = 'rgba(190,255,215,.13)';
    first = Math.round(camera.target[0] / 0.008) - 13;
    for (n = Math.floor(from / 0.008); n < to / 0.008; n++) for (k = first; k < first + 27; k++) {
      p = camera.point([0.008 * (k + scatter(31 * n + k)), 0.008 * (n + scatter(17 * n + 57 * k)), 0]);
      pen.fillRect(p.x, p.y, Math.max(1, 0.0006 * p.size), Math.max(1, 0.0005 * p.size));
    }
    pen.textAlign = 'center'; pen.textBaseline = 'top';
    for (n = Math.max(0, Math.ceil(from / 0.01)); n < to / 0.01; n++) {
      y = 0.01 * n;
      area(pen, camera, [[0.032, y - 0.0003, 0], [0.032, y + 0.0003, 0], [n % 5 ? 0.035 : 0.039, y + 0.0003, 0], [n % 5 ? 0.035 : 0.039, y - 0.0003, 0]], 'rgba(255,255,255,.55)');
      if (n % 5) continue;
      p = camera.point([0.041, y, 0]);
      pen.fillStyle = 'rgba(255,255,255,.75)';
      pen.font = '600 ' + Math.max(11, Math.min(15, 0.006 * p.size)).toFixed(1) + 'px system-ui,sans-serif';
      pen.fillText(n + ' cm', p.x, p.y);
    }
    [[0.02, '#ffd43b'], [0.0175, '#17734a'], [0.004, '#ffd43b']].forEach(function (ring) { area(pen, camera, circleAt([0, far, 0], [1, 0, 0], [0, 1, 0], ring[0]), ring[1]); });
    if (camera.point([rail, camera.target[1], 0]).y > 0) {
      area(pen, camera, [[rail, from - 1, 0], [rail, to + 1, 0], [rail, to + 1, 0.02], [rail, from - 1, 0.02]], '#5b331c');
      area(pen, camera, [[rail, from - 1, 0.02], [rail, to + 1, 0.02], [rail - 0.2, to + 1, 0.02], [rail - 0.2, from - 1, 0.02]], '#8a5230');
    }
  }

  // Round thick lines through places, each with a rim: { places, width, colour }.
  function drawLimbs(pen, camera, limbs, edge) {
    pen.lineCap = pen.lineJoin = 'round';
    [1.18, 1].forEach(function (more, isInside) {
      limbs.forEach(function (limb) {
        pen.beginPath();
        limb.places.forEach(function (place) { var p = camera.point(place); pen.lineTo(p.x, p.y); });
        pen.lineWidth = more * limb.width * camera.point(limb.places[0]).size;
        pen.strokeStyle = isInside ? limb.colour : edge;
        pen.stroke();
      });
    });
  }

  // The hand about the die. open goes from 0, holding, to 1, spread. Returns what is behind the die and what is before it.
  function handLimbs(look, at, open) {
    function place(x, y, z) { return add(at, [x, y, z], 1); }
    function finger(x, y, z, width) {
      return { width: width, colour: look.skin, places: [place(x, -0.05, 0.016 + z), place(x * 1.1, -0.022 + y, 0.024 + z + 0.008 * open), place(x, 0.003 + y + 0.012 * open, 0.004 + z + 0.022 * open)] };
    }
    var back = [{ width: 0.036, colour: look.sleeve, places: [place(-0.004, -0.112, 0.045), place(-0.004, -0.2, 0.085)] },
      { width: 0.03, colour: look.skin, places: [place(-0.003, -0.066, 0.02), place(-0.004, -0.095, 0.034)] },
      finger(-0.017, -0.006, 0.002, 0.0125), finger(-0.0145, 0.002, -0.002, 0.0125)];
    var front = [{ width: 0.0135, colour: look.skin, places: [place(0.012, -0.058, 0.01), place(0.017 + 0.006 * open, -0.026, 0.004 + 0.006 * open), place(0.0145 + 0.012 * open, -0.004, -0.001 + 0.008 * open)] }];
    return { back: back, front: front };
  }

  function drawHand(pen, camera, look, limbs) {
    drawLimbs(pen, camera, limbs, look.edge);
    if (!look.joint) return;
    limbs.forEach(function (limb) {
      if (limb.places.length < 3) return;
      limb.places.slice(0, 2).forEach(function (place) {
        var p = camera.point(place);
        pen.beginPath(); pen.arc(p.x, p.y, 0.28 * limb.width * p.size, 0, 7); pen.fillStyle = look.joint; pen.fill();
      });
    });
  }

  // Draws a throw at a time: from -WIND_UP to 0 in the hand, then on its way. passed is the time since the last picture, for the blur.
  // rested says how long, in seconds of the visitor, everything lies still.
  function drawThrow(panel, thrown, time, passed, isSlow, rested) {
    var end = dieAt(thrown, thrown.seconds).p, die = dieAt(thrown, time), start = thrown.samples[0].p, swing = time < 0 ? smooth(-time / WIND_UP) : 0;
    var lift = [0, -0.02 * swing, 0.012 * swing], settled = smooth(rested / ZOOM_IN), isNear = thrown.miss < 0.1, final, seen, target, wide, camera, pen = panel.canvas.getContext('2d'), hand, copies, n, ghost, gone = Math.max(0, time);
    die.p = add(die.p, lift, 1);
    final = isNear ? [end[0] / 2, (end[1] + thrown.far) / 2, 0.008] : [end[0], end[1], 0.008];      // with the mark, when it is close
    seen = isSlow ? die.p : dieAt(thrown, time - 0.05).p;                 // at normal speed the camera is a little late
    target = [seen[0], seen[1] - 0.012 * smooth(1 - gone / 0.06), mix(0.012, 0.035, smooth(1 - gone / 0.12))];
    target = target.map(function (value, i) { return mix(value, final[i], settled); });
    wide = mix(mix(0.18, isSlow ? 0.13 : 0.27, smooth(gone / 0.08)), isNear ? 0.085 + thrown.miss : 0.1, settled);
    camera = makeCamera(panel.canvas, target, wide);
    pen.setTransform(camera.ratio, 0, 0, camera.ratio, 0, 0);
    drawTable(pen, camera, thrown.far, Math.min(0, end[0]) - 0.085);
    hand = handLimbs(panel.look, add(add(start, lift, 1), [0, 0.12, 0.3], 0.5 * smooth(gone / 0.25)), smooth(gone / 0.03));
    drawShadow(pen, camera, die);
    drawHand(pen, camera, panel.look, hand.back);
    copies = isSlow || time <= 0 || time >= thrown.seconds ? 1 : 7;
    for (n = copies - 1; n >= 0; n--) {
      ghost = n ? dieAt(thrown, Math.max(0, time - passed * n / copies)) : die;
      pen.globalAlpha = 1 / (copies - n);
      drawDie(pen, camera, ghost, thrown.wanted);
    }
    pen.globalAlpha = 1;
    drawHand(pen, camera, panel.look, hand.front);
    setText(panel.state, stateText(thrown, time, die));
  }

  function stateText(thrown, time, die) {
    var name = WORDS[thrown.wanted] + ' ', up = heights(die.axes), top = topSide(die.axes);
    if (time < thrown.seconds) return (time < 0 ? 'In the hand: ' + name.toLowerCase() : name) + (top === 4 ? 'on top' : up[4] === Math.min.apply(null, up) ? 'underneath' : 'on the side');
    if (!thrown.isStill) return '✕ Not still in time';
    return (thrown.isHit ? '✓ ' : '✕ ') + WORDS[thrown.number] + ', ' + Math.round(100 * thrown.miss) + ' cm from the mark';
  }

  // ---- The page ----
  var TRAY = 100, NORMAL = 1, SLOW = 0.08, SPEEDS = [NORMAL, SLOW], BEFORE_REPLAY = 1.8, WORK = 0.012;

  // A place for each of the last throws.
  function addTray(parent) {
    var tray = html(parent, 'div', 'dice-tray'), n, places = [], picture;
    tray.setAttribute('aria-hidden', 'true');
    for (n = 0; n < TRAY; n++) {
      picture = svg(tray, 'svg', { viewBox: '0 0 20 20' });
      svg(picture, 'rect', { x: 1, y: 1, width: 18, height: 18, rx: 4 });
      places.push({ picture: picture, pips: svg(picture, 'path', { d: '' }) });
    }
    return places;
  }

  function makePanel(parent, colour, title, rule, look, tested) {
    var box = examplePage.panel(parent, colour, title, rule), panel = { look: look, last: [] }, row;
    box.classList.add('dice-panel');
    panel.canvas = html(box, 'canvas', 'dice-picture');
    panel.canvas.setAttribute('role', 'img');
    panel.canvas.setAttribute('aria-label', 'A hand throws a die across a green table. The line below says how it lies.');
    panel.state = html(box, 'p', 'dice-state');
    row = html(box, 'div', 'dice-number');
    panel.number = html(row, 'b');
    panel.count = html(row, 'span');
    panel.tray = addTray(box);
    html(box, 'p', 'dice-tested', tested);
    return panel;
  }

  function drawResults(panel) {
    setText(panel.number, panel.last.filter(function (thrown) { return thrown.isHit; }).length);
    setText(panel.count, 'of ' + panel.last.length + (panel.last.length === 1 ? ' throw' : ' throws') + ' as wanted');
    panel.tray.forEach(function (place, n) {
      var thrown = panel.last[n];
      if (place.thrown === thrown) return;
      place.thrown = thrown;
      place.picture.setAttribute('class', !thrown ? '' : thrown.isHit ? 'dice-hit' : 'dice-other');
      place.pips.setAttribute('d', !thrown ? '' : PIPS[thrown.number].map(function (pip) { return 'M' + (10 + 4.6 * pip[0]) + ' ' + (10 + 4.6 * pip[1]) + 'h0'; }).join(''));
    });
  }

  function percent(part, all) { return (100 * part / all).toFixed(1) + ' %'; }

  // What the tests of the program show. A network that found another way, or none, gets another sentence.
  function lessonText(tests) {
    var sixes = tests.network.sixes / tests.throws, kept = tests.network.kept / tests.throws, plain = tests.noSpin.sixes / tests.throws;
    if (sixes < 0.3) return 'This network has not found out how to throw a six: chance alone gives about 17 %. It needs more rounds of practice.';
    if (kept < 0.5 || kept < 0.8 * sixes) return percent(tests.network.sixes, tests.throws) + ' sixes is more than chance, which gives about 17 %. But in only ' + percent(tests.network.kept, tests.throws) + ' of the test throws the six stayed on top from the hand to the table. More rounds of practice may help.';
    return 'The network does not make sixes, it keeps them: in ' + percent(tests.network.kept, tests.throws) + ' of the test throws the six was on top from the hand to the table. ' +
      (plain < sixes - 0.05 ? 'The spin helps, as it helps a top: without it, only ' + percent(tests.noSpin.sixes, tests.throws) + ' were sixes. ' : '') +
      'Choose another number: held that way up, the same throw keeps it.';
  }

  function show(root, data) {
    var network = exampleNet.load(data.net), rowLength = data.rowLength * INPUTS, tests = data.tests, wanted = 6, speed = NORMAL, panels, bar, speedButtons, wantedButtons, box, lesson;
    var pair, time = -WIND_UP, passed = 0, rested = 0, isMoving = false, isCounted = false, willReplay = false, toThrow = 0, wake;

    function newPair() {
      var task = newTask(), hand = networkHand(network, rowLength, task);
      return [throwDie(shaken(hand), task, wanted), throwDie(shaken(ordinaryHand(hand)), task, wanted)];
    }
    function longest() { return Math.max(pair[0].seconds, pair[1].seconds); }
    function count() {
      if (isCounted) return;
      isCounted = true;
      panels.forEach(function (panel, n) { panel.last.push(pair[n]); if (panel.last.length > TRAY) panel.last.shift(); });
    }
    function draw() {
      panels.forEach(function (panel, n) { drawThrow(panel, pair[n], time, passed, speed === SLOW, rested); drawResults(panel); });
      examplePage.press(speedButtons, SPEEDS.indexOf(speed));
      examplePage.press(wantedButtons, wanted - 1);
      wake();
    }
    function play() { time = -WIND_UP; rested = passed = 0; isMoving = true; draw(); }
    function throwOnce() {
      if (time > 0) count();                                       // a throw that was cut short counts too
      toThrow = 0; willReplay = false;
      pair = newPair(); isCounted = false;
      play();
    }
    function throwMany() {
      panels.forEach(function (panel) { panel.last = []; });
      toThrow = TRAY; willReplay = false; isMoving = true;
      draw();
    }
    // As many throws as fit into one picture of the screen; the last pair stays on the table.
    function throwSome() {
      var began = performance.now();
      do { pair = newPair(); isCounted = false; count(); toThrow--; } while (toThrow && performance.now() - began < 1000 * WORK);
      time = longest(); rested = ZOOM_IN; passed = 0;
      if (!toThrow) isMoving = false;
      draw();
    }
    function advance(seconds) {
      if (toThrow) { throwSome(); return; }
      passed = 0;
      if (time < 0) time = Math.min(0, time + seconds);
      else if (time < longest()) { passed = seconds * speed; time = Math.min(longest(), time + passed); }
      else {
        count();
        rested += seconds;
        if (willReplay && rested > BEFORE_REPLAY) { willReplay = false; speed = SLOW; play(); return; }
        if (!willReplay && rested > ZOOM_IN) isMoving = false;
      }
      draw();
    }
    // At rest, a click on a speed shows the same throw again at that speed.
    function chooseSpeed(n) { speed = SPEEDS[n]; willReplay = false; if (toThrow || isMoving && time < longest()) draw(); else play(); }

    wake = examplePage.frameLoop(function () { return isMoving; }, advance);
    examplePage.heading(root, 'How to throw a six', 'A small neural network throws an honest die. It was paid for every six, and more for one near the yellow mark. Nobody told it how.');
    bar = html(root, 'div', 'page-bar');
    box = html(bar, 'div');
    html(box, 'button', 'page-play', 'Throw').onclick = throwOnce;
    html(box, 'button', '', 'Throw ' + TRAY + ' times').onclick = throwMany;
    speedButtons = examplePage.buttons(bar, 'Speed', ['Normal', 'Slow motion'], chooseSpeed);
    wantedButtons = examplePage.buttons(bar, 'Number wanted', ['1', '2', '3', '4', '5', '6'], function (n) { wanted = n + 1; throwOnce(); });
    wantedButtons[0].parentNode.classList.add('dice-wanted');
    box = html(root, 'div', 'page-panels');
    panels = [
      makePanel(box, 'var(--orange)', 'The network', 'It decides how to hold, throw and spin the die.', ROBOT, 'Sixes in ' + tests.throws + ' test throws: ' + percent(tests.network.sixes, tests.throws)),
      makePanel(box, 'var(--blue)', 'An ordinary throw', 'Just as fast, but held and spun any way.', PERSON, 'Sixes in ' + tests.throws + ' test throws: ' + percent(tests.ordinary.sixes, tests.throws))
    ];
    lesson = examplePage.lesson(root);
    setText(lesson, lessonText(tests));
    examplePage.reference(root, ['Gamblers know a throw that keeps the die from rolling as a ', ['whip shot', 'https://www.merriam-webster.com/dictionary/whip%20shot'],
      '. A scientific paper about how dice fall: Kapitaniak and others (2012), ', ['The three-dimensional dynamics of the die throw', 'https://doi.org/10.1063/1.4746038'],
      '. The dice are simulated; the hands are only drawn.']);
    window.addEventListener('resize', draw);
    pair = newPair();
    if (examplePage.prefersStillness()) draw();
    else { willReplay = true; play(); }
  }

  return { show: show };
}());
