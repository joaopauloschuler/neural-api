// A human hand and a robot hand throw a die: diceView.show(element, data) is the only entry. data is what PageData of DiceAlwaysSix.lpr writes.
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

  // The human hand: the same speed and as many turns a second, but held any way and turning about any axis.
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
    var die = startDie(hand, task), samples = [], isKept = true, spin = length(hand.w), i, number;
    function keep() { samples.push({ p: die.p.slice(), q: die.q.slice() }); isKept = isKept && topSide(die.axes) === 4; }
    keep();
    do {
      for (i = 0; i < SAMPLE; i++) moveDie(die);
      keep();
    } while (die.quiet <= 0.02 && die.time <= LONGEST);
    number = NUMBERS[wanted][topSide(die.axes)];
    return { samples: samples, seconds: (samples.length - 1) / SAMPLES_PER_SECOND, far: task.far, wanted: wanted, isKept: isKept, isFlat: spin > 10 * Math.PI && Math.abs(hand.w[2]) > 0.85 * spin, number: number, isStill: die.quiet > 0.02,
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
  var ROBOT = { skin: '#c3ccd6', edge: '#5c6773', joint: '#5c6773', sleeve: '#e76624', isAiming: true }, PERSON = { skin: '#f2b98f', edge: '#a8693f', joint: null, sleeve: '#338ced', isAiming: false };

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

  // The felt with a ruler along the way, the mark (not if far is null), and the wooden edge of the table at x = rail.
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
    if (far !== null) [[0.02, '#ffd43b'], [0.0175, '#17734a'], [0.004, '#ffd43b']].forEach(function (ring) { area(pen, camera, circleAt([0, far, 0], [1, 0, 0], [0, 1, 0], ring[0]), ring[1]); });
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
    var lift = [0, -0.02 * swing, 0.012 * swing], settled = smooth(rested / ZOOM_IN), isNear = panel.look.isAiming && thrown.miss < 0.1, final, seen, target, wide, camera, pen = panel.canvas.getContext('2d'), hand, copies, n, ghost, gone = Math.max(0, time);
    die.p = add(die.p, lift, 1);
    final = isNear ? [end[0] / 2, (end[1] + thrown.far) / 2, 0.008] : [end[0], end[1], 0.008];      // with the mark, when it is close
    seen = isSlow ? die.p : dieAt(thrown, time - 0.05).p;                 // at normal speed the camera is a little late
    target = [seen[0], seen[1] - 0.012 * smooth(1 - gone / 0.06), mix(0.012, 0.035, smooth(1 - gone / 0.12))];
    target = target.map(function (value, i) { return mix(value, final[i], settled); });
    wide = mix(mix(0.18, isSlow ? 0.13 : 0.27, smooth(gone / 0.08)), isNear ? 0.085 + thrown.miss : 0.1, settled);
    camera = makeCamera(panel.canvas, target, wide);
    pen.setTransform(camera.ratio, 0, 0, camera.ratio, 0, 0);
    drawTable(pen, camera, panel.look.isAiming ? thrown.far : null, Math.min(0, end[0]) - 0.085);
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
    setText(panel.state, stateText(thrown, time, die, panel.look.isAiming));
  }

  function stateText(thrown, time, die, isAiming) {
    var name = WORDS[thrown.wanted] + ' ', up = heights(die.axes), top = topSide(die.axes);
    if (time < thrown.seconds) return (time < 0 ? 'In the hand: ' + name.toLowerCase() : name) + (top === 4 ? 'on top' : up[4] === Math.min.apply(null, up) ? 'underneath' : 'on the side');
    if (!thrown.isStill) return '✕ Not still in time';
    return (thrown.isHit ? '✓ ' : '✕ ') + WORDS[thrown.number] + (isAiming ? ', ' + Math.round(100 * thrown.miss) + ' cm from the yellow mark' : '');
  }

  // ---- The page ----
  var TRAY = 100, SLOW = 0.08, HUMAN = 0, ROBOT_HAND = 1;
  var HANDS = [
    { name: 'The human hand', rule: 'It holds any side up and spins the die in any direction.', colour: 'var(--blue)', look: PERSON },
    { name: 'The robot hand', rule: 'The die must stop near the yellow mark, so it cannot just be put down.', colour: 'var(--orange)', look: ROBOT }
  ];

  // The box for the last throws of one hand: how many gave the number wanted, and a place for each.
  function makeTray(parent, hand) {
    var box = html(parent, 'section', 'page-panel'), tray = { box: box, last: [], places: [] }, row, n, picture;
    box.style.setProperty('--own', hand.colour);
    html(box, 'h2', '', hand.name);
    row = html(box, 'div', 'dice-number');
    tray.number = html(row, 'b');
    tray.count = html(row, 'span');
    row = html(box, 'div', 'dice-tray');
    row.setAttribute('aria-hidden', 'true');
    for (n = 0; n < TRAY; n++) {
      picture = svg(row, 'svg', { viewBox: '0 0 20 20' });
      svg(picture, 'rect', { x: 1, y: 1, width: 18, height: 18, rx: 4 });
      tray.places.push({ picture: picture, pips: svg(picture, 'path', { d: '' }) });
    }
    return tray;
  }

  function hits(tray) { return tray.last.filter(function (thrown) { return thrown.isHit; }).length; }
  function countText(tray, wanted) { return 'of ' + tray.last.length + (tray.last.length === 1 ? ' throw' : ' throws') + ' gave a ' + WORDS[wanted].toLowerCase(); }

  function drawTray(tray, wanted) {
    setText(tray.number, hits(tray));
    setText(tray.count, countText(tray, wanted));
    tray.places.forEach(function (place, n) {
      var thrown = tray.last[n];
      if (place.thrown === thrown) return;
      place.thrown = thrown;
      place.picture.setAttribute('class', !thrown ? '' : thrown.isHit ? 'dice-hit' : 'dice-other');
      place.pips.setAttribute('d', !thrown ? '' : PIPS[thrown.number].map(function (pip) { return 'M' + (10 + 4.6 * pip[0]) + ' ' + (10 + 4.6 * pip[1]) + 'h0'; }).join(''));
    });
  }

  // What one sees in the slow throw, one sentence after the other.
  function slowTexts(thrown, time) {
    var texts = [topSide(dieAt(thrown, 0).axes) === 4 ? 'The robot hand holds the six up.' : 'The robot hand does not hold the six up.'];
    if (time > 0) texts.push(thrown.isFlat ? 'It spins the die flat, like a coin that lies on a table and turns.' : 'It does not spin the die flat.');
    if (thrown.isKept ? time > 0.35 * thrown.seconds : time >= thrown.seconds) texts.push(thrown.isKept ? (thrown.isFlat ? 'So the die slides and turns, but it does not roll over.' : 'The die does not roll over.') : 'The six does not stay on top: the die rolls over.');
    return texts;
  }

  function show(root, data) {
    var network = exampleNet.load(data.net), rowLength = data.rowLength * INPUTS, tests = data.tests, scenes, scene = 0, hand = HUMAN, wanted = 6;
    var thrown, time, passed = 0, rested = 0, isSlow = false, isMoving = false, isCounted = true, toThrow = 0, wake;
    var stage, panel, story, title, texts, table, choice, numberButtons, next, again, trays;

    function percent(marks) { return (100 * marks / tests.throws).toFixed(1) + ' %'; }
    function newThrow() {
      var task = newTask(), own = networkHand(network, rowLength, task);
      thrown = throwDie(shaken(hand === ROBOT_HAND ? own : ordinaryHand(own)), task, wanted);
      isCounted = false;
    }
    function count() {
      var last = trays[hand].last;
      if (isCounted) return;
      isCounted = true;
      last.push(thrown);
      if (last.length > TRAY) last.shift();
    }
    function empty() { trays.forEach(function (tray) { tray.last = []; }); }

    // The ways in which a scene starts. A new die waits in the hand until somebody lets it throw.
    function wait() { isSlow = false; newThrow(); isCounted = true; time = -WIND_UP; rested = 0; }
    function play() { time = -WIND_UP; rested = passed = 0; isMoving = true; }
    function throwOnce() { isSlow = false; newThrow(); play(); }
    function throwMany() { isSlow = false; trays[hand].last = []; toThrow = TRAY; isMoving = true; }
    function throwSlowly() {
      var kept = trays[ROBOT_HAND].last.filter(function (one) { return one.isKept; });
      if (!isSlow) thrown = (kept.length ? kept : trays[ROBOT_HAND].last).slice(-1)[0];
      isSlow = isCounted = true;
      play();
    }
    function throwNext() { newThrow(); count(); toThrow--; time = thrown.seconds; rested = ZOOM_IN; passed = 0; isMoving = toThrow > 0; }
    function skip() {
      while (toThrow) throwNext();
      time = thrown.seconds; rested = ZOOM_IN; isMoving = false;
      count();
    }
    function advance(seconds) {
      if (toThrow) throwNext();
      else if (time < 0) { passed = 0; time = Math.min(0, time + seconds); }
      else if (time < thrown.seconds) { passed = seconds * (isSlow ? SLOW : 1); time = Math.min(thrown.seconds, time + passed); }
      else {
        passed = 0;
        rested += seconds;
        if (rested > ZOOM_IN) { isMoving = false; count(); }
      }
      draw();
    }

    function chooseNumber(number) { goTo(scenes.findIndex(function (one) { return one.isChoice; }), number); }
    function goTo(n, number) {
      scene = n;
      if (n === 0) empty();
      if (scenes[n].isChoice) { empty(); wanted = number || 3; } else if (n === 0) wanted = 6;
      hand = scenes[n].hand;
      isMoving = false; toThrow = 0;
      if (scenes[n].start) scenes[n].start();
      draw();
    }

    function draw() {
      var current = scenes[scene], own = HANDS[hand], lines = isMoving ? current.text() : current.results();
      panel.look = own.look;
      panel.box.style.setProperty('--own', own.colour);
      setText(panel.name, own.name);
      setText(panel.rule, own.rule);
      drawThrow(panel, thrown, time, passed, isSlow, rested);
      setText(title, current.title);
      texts.forEach(function (line, n) { setText(line, lines[n] || ''); });
      table.hidden = !current.isTest;
      choice.hidden = !current.hasNumbers;
      examplePage.press(numberButtons, wanted - 1);
      setText(next, isMoving ? 'Skip' : current.next);
      again.hidden = isMoving || !current.again;
      setText(again, current.again || '');
      trays.forEach(function (tray, n) {
        tray.box.hidden = !tray.last.length || !!current.isTest;
        if (!tray.box.hidden) drawTray(tray, wanted);
      });
      wake();
    }

    examplePage.heading(root, data.title, data.problem, 'A fair die weighs the same on all sides. When it rolls over often enough, each side has the same chance.');
    stage = html(root, 'div', 'dice-stage');
    panel = { box: examplePage.panel(stage, HANDS[HUMAN].colour, HANDS[HUMAN].name, HANDS[HUMAN].rule) };
    panel.name = panel.box.children[0]; panel.rule = panel.box.children[1];
    panel.canvas = html(panel.box, 'canvas', 'dice-picture');
    panel.canvas.setAttribute('role', 'img');
    panel.canvas.setAttribute('aria-label', 'A hand throws a die across a green table. The line below says how it lies.');
    panel.state = html(panel.box, 'p', 'dice-state');
    story = html(stage, 'section', 'page-panel dice-story');
    story.style.setProperty('--own', '#ffd23e');
    title = html(story, 'h2');
    texts = html(story, 'div', 'dice-texts');
    texts.setAttribute('aria-live', 'polite');
    table = html(texts, 'div', 'dice-test');
    [['By chance', 100 / 6 * tests.throws / 100], ['The human hand', tests.human.sixes], ['The robot hand', tests.robot.sixes], ['The robot hand, without spin', tests.noSpin.sixes]].forEach(function (row) {
      html(table, 'span', '', row[0]); html(table, 'b', '', percent(row[1]));
    });
    texts = [0, 1, 2, 3].map(function () { return html(texts, 'p'); });
    choice = html(story, 'div', 'page-bar dice-choice');
    numberButtons = examplePage.buttons(choice, 'Number', ['1', '2', '3', '4', '5', '6'], function (n) { chooseNumber(n + 1); });
    next = html(story, 'button', 'page-next');
    again = html(story, 'button', 'dice-again');
    trays = html(root, 'div', 'dice-trays');
    trays = HANDS.map(function (own) { return makeTray(trays, own); });

    function always(lines) { return function () { return lines; }; }
    scenes = [
      { hand: HUMAN, start: wait, title: 'First, an ordinary throw', next: 'Throw the die',
        results: always(['A human hand throws the die. Will it be a six?']) },
      { hand: HUMAN, start: throwOnce, title: 'First, an ordinary throw', next: 'Throw it 100 times', again: 'Throw it once more',
        text: always(['Nobody controls how the die rolls, so any side can come up.']),
        results: function () { return [thrown.isHit ? 'A six, but was it luck?' : 'No six.', 'How often does a six come?']; } },
      { hand: HUMAN, start: throwMany, title: '100 throws of the human hand', next: 'Now the robot hand', again: 'Throw it once more', text: always(['Each red die is a six.']),
        results: function () { return [hits(trays[HUMAN]) + ' ' + countText(trays[HUMAN], wanted) + '. By chance it is about one in six.']; } },
      { hand: ROBOT_HAND, start: throwOnce, title: 'A robot hand throws the same fair die', next: 'Throw it 100 times', again: 'Throw it once more',
        text: always(['A small neural network decides how the robot hand holds, throws and spins the die.', 'In practice it got a reward for each six, and a higher one near the yellow mark. Nobody told it how to throw.']),
        results: function () { return this.text().concat(thrown.isHit ? 'A six! Was it luck?' : 'No six this time. How often does it get one?'); } },
      { hand: ROBOT_HAND, start: throwMany, title: '100 throws of the robot hand', next: 'Show me in slow motion', again: 'Throw it once more', text: always(['Each red die is a six.']),
        results: function () {
          var sixes = hits(trays[ROBOT_HAND]);
          return [sixes + ' ' + countText(trays[ROBOT_HAND], wanted) + '. The human hand got ' + hits(trays[HUMAN]) + ', though it throws as fast and spins the die as much.',
            sixes >= 30 ? 'It is the same fair die. How does the robot hand do it?' : 'That is not much more than chance. What does the die do?'];
        } },
      { hand: ROBOT_HAND, start: throwSlowly, title: 'One of these throws in slow motion', next: 'And another number?', again: '↺ Once more',
        text: function () { return slowTexts(thrown, time); },
        results: function () {
          return slowTexts(thrown, thrown.seconds).concat('In a test of ' + tests.throws + ' throws, the six stayed on top all the way in ' + percent(tests.robot.kept) + ' of all throws.');
        } },
      { hand: ROBOT_HAND, start: wait, isChoice: true, hasNumbers: true, title: 'Which number do you need?', next: 'Throw it 100 times',
        results: always(['The robot hand has practised only sixes. For another number, the die is only turned in the hand until that number is up. The throw is the same.']) },
      { hand: ROBOT_HAND, start: throwMany, hasNumbers: true, title: '100 throws for another number', next: 'The test', again: 'Throw it once more', text: always(['Each red die shows the number that you need.']),
        results: function () {
          return [hits(trays[ROBOT_HAND]) + ' ' + countText(trays[ROBOT_HAND], wanted) + '.', tests.robot.kept >= 0.5 * tests.throws ? 'In most throws the side that was up in the hand stays on top.' : ''];
        } },
      { hand: ROBOT_HAND, start: function () { wanted = 6; wait(); }, isTest: true, title: 'The test: how many of ' + tests.throws + ' throws gave a six?', next: 'From the beginning', results: always([data.follows]) }
    ];
    // A robot hand that has not learned to throw a six is not asked for other numbers.
    if (tests.robot.sixes < 0.3 * tests.throws) { scenes.splice(6, 2); scenes[5].next = 'The test'; }

    next.onclick = function () { if (isMoving) { skip(); draw(); } else goTo((scene + 1) % scenes.length); };
    again.onclick = function () { if (isSlow) throwSlowly(); else throwOnce(); draw(); };
    wake = examplePage.frameLoop(function () { return isMoving; }, advance);
    examplePage.reference(root, ['Gamblers know a throw that keeps the die from rolling as a ', ['whip shot', 'https://www.merriam-webster.com/dictionary/whip%20shot'],
      '. A scientific paper about how dice fall: Kapitaniak and others (2012), ', ['The three-dimensional dynamics of the die throw', 'https://doi.org/10.1063/1.4746038'],
      '. The dice are simulated; the hands are only drawn.']);
    window.addEventListener('resize', draw);
    goTo(0);
  }

  return { show: show };
}());
