// Tells step by step how a moth flies home by the moon, what a lamp does to her, and how another moth passes it: mothView.show(element, data) is the only entry.
// data is what GoodbyeAnHourAgo.lpr writes. The moths and the lights are those of its functions Night and Fly_.
var mothView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;
  var RATE = 50, DT = 1 / RATE, G = 9.81;                                 // steps in a second; metres and seconds everywhere
  var POWER = 1.02, DRAG = [1.5, 3, 1.5], VANE = 5, LAG = 0.06, TURN = 5, GUST = 0.5, SHAKE = 0.25, EYE = 0.02;
  var START = [0, 0, 2], HOME = [30, 0, 2], NEAR = 3, HOME_LAMP = [30, 0, 2.6];
  var MOON_LUX = 0.25, LUMEN = 800;

  // ---- the flight ---------------------------------------------------------------------------------------------------

  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function plus(a, k, b) { return [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]]; }
  function minus(a, b) { return plus(a, -1, b); }
  function times(k, a) { return [k * a[0], k * a[1], k * a[2]]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function size(a) { return Math.sqrt(dot(a, a)); }
  function unit(a) { return times(1 / Math.max(1e-9, size(a)), a); }
  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }

  var chance = {
    flat: Math.random,
    bell: function () { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }
  };

  function newNight(random) {
    var height = (25 + 4 * random.bell()) * Math.PI / 180, side = 40 * Math.PI / 180;
    return { moon: [Math.cos(height) * Math.cos(side), Math.cos(height) * Math.sin(side), Math.sin(height)], weight: 1 + 0.05 * random.bell(), lamp: null, homeLamp: false };
  }

  function newMoth(network, isBlue, random) {
    var angle = Math.PI / 3 * (2 * random.flat() - 1), nose = [Math.cos(angle), Math.sin(angle), 0];
    var left = unit([-Math.sin(angle), Math.cos(angle), 0.5 * random.bell()]);
    nose = unit(cross(left, [0, 0, 1]));
    return { network: network, isBlue: isBlue, inputs: new Float32Array(16), place: START, speed: [Math.cos(angle), Math.sin(angle), 0],
      nose: nose, left: left, back: cross(nose, left), turn: [0, 0, 0], gust: [0, 0, 0], light: [0, 0, 1], isDown: false, homeStep: -1, steps: 0 };
  }

  // The direction of all the light at a place: the moon, and lamps that count more the nearer they are.
  function lightAt(place, night) {
    var light = times(MOON_LUX, night.moon);
    [night.lamp, night.homeLamp && HOME_LAMP].forEach(function (lamp) {
      var way, r;
      if (!lamp) return;
      way = minus(lamp, place);
      r = Math.max(0.05, size(way));
      light = plus(light, LUMEN / (4 * Math.PI * r * r * r), way);
    });
    return unit(light);
  }

  function step(moth, night, random) {
    var f = moth.nose, l = moth.left, u = moth.back, v = moth.speed, light = lightAt(moth.place, night), wind = [dot(v, f), dot(v, l), dot(v, u)], turn = moth.turn;
    var inputs = moth.inputs, orders, change;
    moth.light = [dot(light, f), dot(light, l), dot(light, u)];
    moth.light.forEach(function (part, i) {
      inputs[i] = part + EYE * random.bell();
      inputs[3 + i] = turn[i] / 3;
      inputs[6 + i] = wind[i];
    });
    if (moth.isBlue) [f[2], l[2], u[2], f[0], l[0], u[0]].forEach(function (part, i) { inputs[9 + i] = part; });
    inputs[15] = 4 * v[2];
    orders = moth.network(inputs);
    turn = [0, 1].map(function (i) { return turn[i] + (TURN * Math.tanh(orders[i]) - turn[i]) * DT / LAG + SHAKE * random.bell() * 0.3; });
    turn.push(VANE * wind[1] / Math.max(0.4, size(v)));
    moth.turn = turn;
    moth.gust = moth.gust.map(function (part) { return 0.98 * part + 0.2 * GUST * random.bell(); });
    change = plus(moth.gust, POWER * (1 + 0.4 * Math.tanh(orders[2])) * G, u);
    change[2] -= night.weight * G;
    [f, l, u].forEach(function (axis, i) { change = plus(change, -DRAG[i] * wind[i], axis); });
    moth.speed = plus(v, DT, change);
    moth.place = plus(moth.place, DT, moth.speed);
    change = plus(plus(times(turn[0] * DT, f), turn[1] * DT, l), turn[2] * DT, u);
    f = moth.nose = unit(plus(f, 1, cross(change, f)));
    u = plus(u, 1, cross(change, u));
    u = moth.back = unit(plus(u, -dot(u, f), f));
    moth.left = cross(u, f);
    moth.steps++;
    if (size(minus(HOME, moth.place)) < NEAR && moth.homeStep < 0) moth.homeStep = moth.steps;
    if (moth.place[2] < 0) moth.isDown = true;
  }

  function distance(a, b) { return size(minus(a, b)); }

  // ---- the garden ---------------------------------------------------------------------------------------------------

  var LAMP_HEIGHT = 2.6, AT_LAMP = 4;                                     // closer than this she is at the lamp
  var SILLS = [[31.3, 0.75, 1.62], [31.3, -0.75, 1.62]], LANDING = 1.2;    // where they sit at home, and the seconds to get there
  var BEHIND = 10, EYE_HEIGHT = 5.4, HORIZON = 0.27, ZOOM = 1.02;         // the camera, behind her and above
  var COLOURS = ['255,150,70', '110,185,255'];
  var WING = [[0.55, 0.05], [0.62, 0.75], [0.35, 1.05], [-0.05, 0.85], [-0.2, 0.45], [-0.62, 0.6], [-0.75, 0.3], [-0.4, 0.05]];   // nose, side

  // The same number between 0 and 1 for the same k, to spread the plants.
  function scatter(k) { var n = Math.sin(k * 127.1) * 43758.5453; return n - Math.floor(n); }

  var PLANTS = [];
  (function () {
    var k, side;
    for (k = 0; k < 150; k++) {
      side = k % 2 ? 1 : -1;
      if (k < 46) PLANTS.push({ kind: 'tree', place: [k * 1.15 - 2, side * (10.5 + 9 * scatter(k)), 0], size: 2.6 + 2.2 * scatter(k + 0.3) });
      else if (k < 80) PLANTS.push({ kind: 'bush', place: [(k - 46) * 1.2 - 6, side * (7.6 + 2.5 * scatter(k)), 0], size: 0.6 + 0.6 * scatter(k + 0.3) });
      else PLANTS.push({ kind: 'flower', place: [scatter(k) * 38 - 7, side * (1.6 + 6 * scatter(k + 0.5)), 0], size: 0.35 + 0.3 * scatter(k + 0.3), hue: scatter(k + 0.7) });
    }
  }());

  // The night on a canvas. look moves the camera and the wings; draw shows the night as it is.
  function makeScene(parent) {
    var canvas = html(parent, 'canvas', 'moth-garden'), ctx = canvas.getContext('2d'), camera = null, beat = 0, width, height, zoom;

    // Screen place and pixels per metre of a place in the garden, or null behind the camera.
    function seen(place) {
      var far = place[0] - camera[0];
      if (far < 0.8) return null;
      return { x: width / 2 - zoom * (place[1] - camera[1]) / far, y: HORIZON * height + zoom * (EYE_HEIGHT - place[2]) / far, metre: zoom / far };
    }
    function outline(places) {
      var isWhole = true;
      ctx.beginPath();
      places.forEach(function (place) { var s = seen(place); if (s) ctx.lineTo(s.x, s.y); else isWhole = false; });
      return isWhole;
    }
    function area(places, colour) { if (outline(places)) { ctx.fillStyle = colour; ctx.fill(); } }
    function stroke(places, colour, metres) {
      var s = seen(places[0]);
      if (!s || !outline(places)) return;
      ctx.strokeStyle = colour;
      ctx.lineWidth = Math.max(1, metres * s.metre);
      ctx.stroke();
    }
    function oval(x, y, wide, high, colour) {
      ctx.beginPath();
      ctx.ellipse(x, y, Math.max(0, wide), Math.max(0, high), 0, 0, 7);
      ctx.fillStyle = colour;
      ctx.fill();
    }
    function glow(place, metres, colour, strength, flat) {
      var s = seen(place), light;
      if (!s) return;
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      ctx.translate(s.x, s.y);
      ctx.scale(1, flat);
      light = ctx.createRadialGradient(0, 0, 0, 0, 0, metres * s.metre);
      light.addColorStop(0, 'rgba(' + colour + ',' + strength + ')');
      light.addColorStop(0.35, 'rgba(' + colour + ',' + strength * 0.35 + ')');
      light.addColorStop(1, 'rgba(' + colour + ',0)');
      oval(0, 0, metres * s.metre, metres * s.metre, light);
      ctx.restore();
    }

    function drawSky() {
      var sky = ctx.createLinearGradient(0, 0, 0, HORIZON * height), k, size = width / 26, moon = [width * 0.1 + size, HORIZON * height * 0.42], ground;
      sky.addColorStop(0, '#0b1230');
      sky.addColorStop(1, '#2b3a6b');
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, width, HORIZON * height + 1);
      for (k = 0; k < 70; k++) oval(scatter(k + 0.1) * width, scatter(k + 0.2) * HORIZON * height, width * (0.0006 + 0.0012 * scatter(k)), width * (0.0006 + 0.0012 * scatter(k)), 'rgba(255,255,255,' + (0.3 + 0.6 * scatter(k + 0.4)) + ')');
      sky = ctx.createRadialGradient(moon[0], moon[1], size * 0.8, moon[0], moon[1], size * 6);
      sky.addColorStop(0, 'rgba(200,215,255,.5)');
      sky.addColorStop(1, 'rgba(200,215,255,0)');
      oval(moon[0], moon[1], size * 6, size * 6, sky);
      oval(moon[0], moon[1], size, size, '#f4f1dc');
      [[-0.3, -0.25, 0.2], [0.35, 0.1, 0.26], [-0.15, 0.45, 0.14]].forEach(function (c) { oval(moon[0] + c[0] * size, moon[1] + c[1] * size, c[2] * size, c[2] * size, 'rgba(190,190,170,.55)'); });
      ground = ctx.createLinearGradient(0, HORIZON * height, 0, height);
      ground.addColorStop(0, '#1d3345');
      ground.addColorStop(1, '#16301f');
      ctx.fillStyle = ground;
      ctx.fillRect(0, HORIZON * height, width, height);
    }
    function drawGround() {
      var x, y, k;
      for (x = Math.ceil(camera[0] + 1.5); x < 40; x++) for (k = 0; k < 7; k++) {
        y = (scatter(x * 7 + k) - 0.5) * 24;
        stroke([[x, y, 0], [x, y + 0.06, 0.28]], 'rgba(120,165,140,.35)', 0.035);
      }
      for (x = -6; x < 31; x += 1.3) {
        y = seen([x, 0.35 * Math.sin(x), 0]);
        if (y) oval(y.x, y.y, 0.5 * y.metre, 0.5 * y.metre * EYE_HEIGHT / (x - camera[0]), 'rgba(150,165,190,.34)');
      }
    }
    function drawPlant(plant) {
      var s = seen(plant.place), r;
      if (!s) return;
      r = plant.size * s.metre;
      if (plant.kind === 'flower') {
        ctx.strokeStyle = '#2f5a3a';
        ctx.lineWidth = Math.max(1, 0.04 * s.metre);
        ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(s.x, s.y - r); ctx.stroke();
        oval(s.x, s.y - r, 0.13 * s.metre, 0.1 * s.metre, plant.hue < 0.4 ? '#b9c3ec' : plant.hue < 0.7 ? '#a88bd0' : '#d0a2c0');
        return;
      }
      if (plant.kind === 'tree') { ctx.fillStyle = '#101c22'; ctx.fillRect(s.x - 0.05 * r, s.y - r, 0.1 * r, r); }
      [[-0.32, 0.5, 0.36], [0.32, 0.5, 0.36], [0, 0.8, 0.42]].forEach(function (leaf) {
        var up = plant.kind === 'tree' ? 0.45 : -0.2;
        oval(s.x + leaf[0] * r, s.y - (leaf[1] + up) * r, leaf[2] * r, leaf[2] * r, '#12262b');
        oval(s.x + (leaf[0] - 0.07) * r, s.y - (leaf[1] + up + 0.07) * r, leaf[2] * 0.8 * r, leaf[2] * 0.8 * r, '#1b3639');
      });
    }

    function drawHouse(isLit) {
      var front = 31.6, window = isLit ? '#ffd27a' : '#26324e', side;
      function box(y1, y2, z1, z2, colour) { area([[front, y1, z1], [front, y2, z1], [front, y2, z2], [front, y1, z2]], colour); }
      box(-3.4, 3.4, 0, 3, '#4a5677');
      area([[front, -3.9, 2.9], [front, 3.9, 2.9], [front, 2.4, 5.2], [front, -2.4, 5.2]], '#2a2f49');
      box(-1.9, -1.3, 4.8, 6.1, '#3a3f5c');
      box(-0.55, 0.55, 0, 2.1, '#6d4632');
      for (side = -1; side < 2; side += 2) {
        box(side * 1.95 - 0.75, side * 1.95 + 0.75, 1.05, 2.25, '#cdd3e6');
        box(side * 1.95 - 0.65, side * 1.95 + 0.65, 1.15, 2.15, window);
        box(side * 1.95 - 0.04, side * 1.95 + 0.04, 1.15, 2.15, '#cdd3e6');
        box(side * 1.95 - 0.65, side * 1.95 + 0.65, 1.62, 1.7, '#cdd3e6');
      }
      stroke([[front, 0, 3], HOME_LAMP], '#8a90a8', 0.05);
      if (isLit) drawLight(HOME_LAMP);
      drawBulb(HOME_LAMP, isLit);
    }
    function drawLight(place) {
      glow([place[0], place[1], 0], 4.5, '255,190,90', 0.4, EYE_HEIGHT / (place[0] - camera[0]));
      glow(place, 3.2, '255,196,100', 0.6, 1);
    }
    function drawBulb(place, isLit) {
      var s = seen(place);
      if (!s) return;
      oval(s.x, s.y, Math.max(2, 0.15 * s.metre), Math.max(2.4, 0.19 * s.metre), isLit ? '#fff6d8' : '#59617c');
    }
    function drawLamp(place, isLit) {
      stroke([[place[0], place[1], 0], [place[0], place[1], place[2] - 0.15]], '#0c1218', 0.09);
      stroke([[place[0], place[1] + 0.22, place[2] + 0.2], [place[0], place[1], place[2] + 0.38], [place[0], place[1] - 0.22, place[2] + 0.2]], '#0c1218', 0.07);
      drawBulb(place, isLit);
    }

    // The way she came: the last seconds bright, the rest faint.
    function drawTrail(moth, colour) {
      var trail = moth.trail, k, before = null, s, age;
      ctx.lineCap = 'butt';                                                // round ends would show as beads
      for (k = 0; k < trail.length; k++) {
        s = seen(trail[k]);
        age = (trail.length - k) / trail.length;
        if (s && before) {
          ctx.strokeStyle = 'rgba(' + colour + ',' + (0.12 + 0.75 * Math.pow(1 - age, 3)).toFixed(3) + ')';
          ctx.lineWidth = Math.max(1, 0.035 * s.metre);
          ctx.beginPath(); ctx.moveTo(before.x, before.y); ctx.lineTo(s.x, s.y); ctx.stroke();
        }
        before = s;
      }
      ctx.lineCap = 'round';
    }

    // Her real position in the air, with her nose, her left wing and her back where the simulation has them; only much larger.
    function drawMoth(moth, number) {
      var isResting = moth.isDown || moth.rest >= LANDING, lift = isResting ? 0.12 : 0.95 * Math.sin(beat + number), big = 0.48 * Math.max(1, 620 / canvas.clientWidth), colour = COLOURS[number];
      var place = moth.isHome ? mixed(moth.place, SILLS[number], limit(moth.rest / LANDING, 0, 1)) : moth.place, s = seen(place), shade = seen([place[0], place[1], 0]);
      var axes = moth.isDown ? [[moth.nose[0], moth.nose[1], 0], [0, 0, 1]] : moth.isHome && isResting ? [[0, 0, 1], [-1, 0, 0]] : [moth.nose, moth.back], left;
      function at(along, aside, up) { return plus(plus(plus(place, big * along, axes[0]), big * aside, left), big * up, axes[1]); }
      if (!s) return;
      axes[0] = unit(axes[0]);
      left = cross(axes[1], axes[0]);
      if (!moth.isHome) oval(shade.x, shade.y, 0.35 * shade.metre, 0.35 * shade.metre * EYE_HEIGHT / (place[0] - camera[0]), 'rgba(0,0,0,.4)');
      glow(place, 1.1, colour, 0.35, 1);
      [1, -1].forEach(function (side) {
        area(WING.map(function (p) { return at(p[0], side * p[1] * Math.cos(lift), p[1] * Math.sin(lift)); }), 'rgb(' + colour + ')');
        area(WING.map(function (p) { return at(0.1 + 0.55 * (p[0] - 0.1), side * (0.12 + 0.62 * p[1]) * Math.cos(lift), (0.12 + 0.62 * p[1]) * Math.sin(lift)); }), 'rgba(255,255,255,.4)');
        stroke([at(0.62, 0, 0.05), at(0.95, side * 0.18, 0.15), at(1.15, side * 0.4, 0.2)], '#f7ead2', 0.02);
      });
      stroke([at(-0.6, 0, 0), at(0.55, 0, 0)], '#f7ead2', 0.1);
    }
    function mixed(a, b, part) { return plus(a, part, minus(b, a)); }

    // The camera steps back when she is low, so that the grass below her stays in the picture.
    function look(moths, seconds) {
      var goal = moths[0].place, back = BEHIND + 1.6 * Math.max(0, START[2] - goal[2]), part = camera ? 1 - Math.exp(-seconds / 1.5) : 1;
      if (!camera) camera = [0, 0];
      camera[0] += part * (goal[0] - back - camera[0]);
      camera[1] += part * (0.7 * goal[1] - camera[1]);
      beat += seconds * 42;
    }

    function draw(night, moths) {
      var dense = window.devicePixelRatio || 1, items = PLANTS.map(function (plant) { return { x: plant.place[0], draw: function () { drawPlant(plant); } }; });
      width = Math.round(canvas.clientWidth * dense);
      height = Math.round(canvas.clientHeight * dense);
      zoom = ZOOM * Math.max(width, 0.95 * height);
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      if (!width || !camera) return;
      ctx.lineJoin = ctx.lineCap = 'round';
      drawSky();
      drawGround();
      items.push({ x: 31.6, draw: function () { drawHouse(night.homeLamp); } });
      // The light comes before a moth behind the lamp, so that it does not bleach her.
      if (night.lamp) items.push({ x: night.lamp[0] + 1, draw: function () { drawLight(night.lamp); } });
      if (night.post) items.push({ x: night.post[0], draw: function () { drawLamp(night.post, !!night.lamp); } });
      moths.forEach(function (moth, number) { items.push({ x: Math.min(moth.isHome ? 31.3 : 1e9, moth.place[0]), draw: function () { drawTrail(moth, COLOURS[number]); drawMoth(moth, number); } }); });
      items.sort(function (a, b) { return b.x - a.x; }).forEach(function (item) { item.draw(); });
    }

    return { canvas: canvas, look: look, draw: draw, reset: function (moths) { camera = null; look(moths, 0); },
      // Where a lamp hangs that the visitor sees under this point of the screen.
      lampAt: function (clientX, clientY) {
        var box = canvas.getBoundingClientRect(), scale = width / box.width, down = (clientY - box.top) * scale - HORIZON * height;
        var far = down > 0 ? zoom * (EYE_HEIGHT - LAMP_HEIGHT) / down : 1e3;
        far = Math.min(far, 45);
        return [camera[0] + far, camera[1] - ((clientX - box.left) * scale - width / 2) * far / zoom];
      } };
  }

  // ---- what she sees: herself from above, her nose up, and the light around her --------------------------------------

  function makeDial(parent, number) {
    var canvas = html(parent, 'canvas', 'moth-dial'), ctx = canvas.getContext('2d');
    canvas.setAttribute('aria-hidden', 'true');
    return function (moth) {
      var dense = window.devicePixelRatio || 1, wide = Math.round(canvas.clientWidth * dense), r = wide * 0.41;
      function dot(light, size, colour) {
        ctx.beginPath();
        ctx.arc(-light[1] * r, -light[0] * r, size * r, 0, 7);
        ctx.fillStyle = colour;
        ctx.fill();
      }
      if (canvas.width !== wide) canvas.width = canvas.height = wide;
      ctx.setTransform(1, 0, 0, 1, wide / 2, wide / 2);
      ctx.clearRect(-wide, -wide, 2 * wide, 2 * wide);
      dot([0, 0], 1.1, '#101a30');
      ctx.fillStyle = 'rgb(' + COLOURS[number] + ')';
      [1, -1].forEach(function (side) {
        ctx.beginPath();
        WING.forEach(function (p) { ctx.lineTo(side * p[1] * r * 0.42, -p[0] * r * 0.42); });
        ctx.fill();
      });
      ctx.fillStyle = '#f7ead2';
      ctx.beginPath(); ctx.ellipse(0, 0, 0.05 * r, 0.26 * r, 0, 0, 7); ctx.fill();
      moth.lights.forEach(function (light, k) { dot(light, 0.06, 'rgba(255,214,110,' + (0.6 * k / moth.lights.length).toFixed(2) + ')'); });
      ctx.shadowColor = '#ffd66e';
      ctx.shadowBlur = 0.3 * r;
      dot(moth.light, 0.13, '#fff1c2');
      ctx.shadowBlur = 0;
    };
  }

  // ---- the page -----------------------------------------------------------------------------------------------------

  var PACE = 2;                                                           // the page runs faster than the flight
  var MOON_NIGHT = 28, LAMP_NIGHT = 45, LOST = 60, TRAIL_EVERY = 4, TRAIL_LONG = 500, LIGHTS_LONG = 40, REST = 4;
  var MOON = 0, LAMP = 1, OFF = 2, BOTH = 3, FREE = 4;                    // the steps of the story; in the last one the visitor hangs up the lamps
  var TITLES = ['A night with only the moon', 'A lamp hangs on her way', 'The lamp is off', 'The blue moth comes, too', 'Now you hang up the lamp'];

  function show(root, data) {
    var networks = [exampleNet.load(data.orange.net), exampleNet.load(data.blue.net)], act = MOON, isTold = false, moonSide = '', offStep = 0;
    var night, moths, waiting, rest, scene, game, title, lesson, next, free, lampButton, pair, cards, panel;

    function begin(lamp) {
      night = newNight(chance);
      moths = networks.slice(0, act < BOTH ? 1 : 2).map(function (network, n) {
        var moth = newMoth(network, n === 1, chance);
        moth.trail = [];
        moth.lights = [];
        moth.isHome = false;
        moth.rest = moth.angle = 0;
        moth.steadyLeft = 0;
        moth.light = lightBody(moth);
        return moth;
      });
      waiting = rest = 0;
      if (lamp) hang(lamp);
      scene.reset(moths);
    }
    function lightBody(moth) { return [moth.nose, moth.left, moth.back].map(function (axis) { return dot(axis, night.moon); }); }
    function hang(place) {
      night.lamp = night.post = [limit(place[0], 2, 27), limit(place[1], -7, 7), LAMP_HEIGHT];
      night.homeLamp = true;
    }
    function isLost(moth) { return distance(moth.place, HOME) > LOST; }
    function isDone(moth) { return moth.isDown || moth.isHome || isLost(moth); }
    function isAtLamp(moth) { return !!night.lamp && !isDone(moth) && distance(moth.place, night.lamp) < AT_LAMP; }
    // With a lamp beside the house, the nearer of the two lights is the one she flies around.
    function isAtHomeLamp(moth) {
      var away = distance(moth.place, HOME_LAMP);
      return night.homeLamp && moth.homeStep > 0 && !isDone(moth) && away < AT_LAMP && !(night.lamp && distance(moth.place, night.lamp) < away);
    }
    function sideOf(moth) { return Math.abs(moth.steadyLeft) > 0.2 ? (moth.steadyLeft > 0 ? 'left' : 'right') : ''; }

    function fly(moth) {
      var wasAt = night.lamp && minus(moth.place, night.lamp), isAt;
      if (isDone(moth)) return;
      step(moth, night, chance);
      isAt = night.lamp && minus(moth.place, night.lamp);
      if (isAtLamp(moth)) moth.angle += Math.atan2(wasAt[0] * isAt[1] - wasAt[1] * isAt[0], wasAt[0] * isAt[0] + wasAt[1] * isAt[1]);
      moth.steadyLeft += (moth.light[1] - moth.steadyLeft) / (2 * RATE);
      // The blue moth goes in. So does the orange one, when no light at home keeps her outside.
      moth.isHome = moth.homeStep > 0 && (moth.isBlue || !night.homeLamp);
      if (moth.steps % TRAIL_EVERY) return;
      moth.trail.push(moth.place);
      moth.lights.push(moth.light);
      if (moth.trail.length > TRAIL_LONG) moth.trail.shift();
      if (moth.lights.length > LIGHTS_LONG) moth.lights.shift();
    }
    function isOver() { return moths.every(isDone) && rest > REST; }
    function testedLamp() { return [12, 1.5 * chance.bell()]; }
    function advance(seconds) {
      for (waiting += PACE * seconds * RATE; waiting >= 1; waiting--) moths.forEach(fly);
      moths.forEach(function (moth) { if (isDone(moth)) moth.rest += seconds; });
      if (moths.every(isDone)) rest += seconds;
      scene.look(moths, seconds);
    }

    // The visitor has seen what this step of the story shows, or it does not come this time.
    function isShown() {
      var orange = moths[0], seconds = orange.steps / RATE;
      if (act === BOTH) return isDone(moths[1]) || seconds > LAMP_NIGHT;
      if (isDone(orange)) return true;
      if (act === MOON) return seconds > MOON_NIGHT;
      if (isAtHomeLamp(orange) && orange.steps - orange.homeStep > 4 * RATE) return true;
      return act === LAMP ? roundsOf(orange) >= 3 || seconds > LAMP_NIGHT : orange.steps - offStep > LAMP_NIGHT * RATE;
    }
    // She fell or got lost before she could show what a lamp usually does to her.
    function isAccident() { return act === LAMP && (moths[0].isDown || isLost(moths[0])) && roundsOf(moths[0]) < 2 && data.orange.caught > data.nights / 2; }
    function nextText() {
      if (act === MOON) return 'Hang up a lamp on her way';
      if (isAccident()) return 'Try another night';
      if (act === LAMP && isAtLamp(moths[0])) return 'Turn the lamp off';
      return act === BOTH ? 'Now hang up a lamp yourself' : 'Let another moth try';
    }
    function leadOn() {
      if (act === LAMP && isAtLamp(moths[0])) {
        act = OFF;
        offStep = moths[0].steps;
        night.lamp = null;
      } else {
        if (act === MOON) moonSide = moths[0].isHome ? sideOf(moths[0]) : '';
        if (!isAccident()) act = act === LAMP ? BOTH : act + 1;
        begin(act === FREE ? null : testedLamp());
      }
      isTold = false;
      game.play();
      if (matchMedia('(max-width: 820px)').matches) panel.scrollIntoView();
    }

    // Hangs the lamp where the visitor wants it. If the orange moth is home already, the next night begins with it.
    function placeLamp(place) {
      if (act !== FREE) return;
      if (isDone(moths[0])) begin(place); else hang(place);
      game.draw();
    }
    function switchLamp() {
      var place = moths[0].place, isNear = night.post && distance(place, night.post) < 2 * AT_LAMP;
      if (night.lamp && !isDone(moths[0])) night.lamp = null;
      else if (isDone(moths[0]) || place[0] > 20) begin(testedLamp());
      else hang(isNear ? night.post : [Math.max(12, place[0] + 5), 0.7 * place[1]]);
      game.draw();
    }

    function roundsOf(moth) { return Math.floor(Math.abs(moth.angle) / (2 * Math.PI)); }
    function roundsText(rounds) { return rounds + (rounds === 1 ? ' round' : ' rounds'); }

    function lessonText() {
      var moth = moths[0], blue = moths[1], side = sideOf(moth), name = act < BOTH ? 'She' : 'The orange moth', isCircling = isAtLamp(moth) && roundsOf(moth) >= 2;
      if (act === BOTH) {
        if (blue.isHome) return 'The blue moth is home. ' + data.conclusion;
        if (isDone(blue)) return 'This time the blue moth does not get home.';
        return isCircling ? 'The orange moth circles the lamp again. And the blue one?' : 'The same night and the same lamp for both. Who gets home?';
      }
      if (moth.isDown) return name + ' came down in the grass.' + (blue && blue.isHome ? ' The blue moth is home.' : '');
      if (isLost(moth)) return name + ' flew away and does not find home.';
      if (act === FREE && !night.post) {
        return moth.isHome && blue.isHome ? 'Both are home. Tap in the garden to hang up a lamp for the next night.' : 'Tap in the garden, and a lamp hangs there. Can you stop the orange moth? And the blue one?';
      }
      if (act === MOON) {
        if (moth.isHome) return 'She is home! ' + (side ? 'She kept the moon on her ' + side + '. It is so far away that it stays on that side when she flies straight on.' : '');
        if (moth.steps > MOON_NIGHT * RATE) return 'She is not home yet.';
        return side && moth.steps > 5 * RATE ? 'She keeps the moon on her ' + side + '.' : 'On which side does she have the moon?';
      }
      if (isAtHomeLamp(moth)) {
        if (act === OFF) return 'She has come home. But a lamp hangs here, too, and now she flies around this one! In the test she ended here on ' + data.orange.atHomeLamp + ' of ' + data.orange.caught + ' nights.';
        return name + (night.lamp ? ' passed the lamp and came home. But now she' : ' is home, but she') + ' flies around the lamp at the door.';
      }
      if (!night.lamp) return 'The lamp is off. Now ' + (blue ? 'the orange moth' : 'she') + ' has the moon again, and another lamp: the one at home.';
      if (!isAtLamp(moth)) {
        if (moth.place[0] > night.lamp[0] + AT_LAMP) return 'This lamp is behind ' + (act === FREE ? 'the orange moth. Does she turn back? If not, hang it nearer to her.' : 'her. Does she turn back?');
        return act === FREE ? 'A lamp! Watch the orange moth.' : 'The same moth on a new night. Close to the lamp, its light is much brighter than the moon.';
      }
      if (!isCircling) return name + ' has reached the lamp.';
      if (act === FREE) return 'The orange moth flies round and round the lamp. Tap beside it to move it: does she come along? Or turn it off.';
      return side && side === moonSide ? 'See the yellow dot: the light is on her ' + side + ', as before. The far moon stayed there when she flew straight. For the near lamp she has to turn all the time.' : 'She flies round and round the lamp.';
    }
    function wayText(moth) {
      var rounds = roundsOf(moth);
      if (moth.isDown) return ['Down', 'in the grass' + (rounds ? ', after ' + roundsText(rounds) : '')];
      if (isLost(moth)) return ['Lost', 'far from home'];
      if (moth.isHome) return ['Home', 'after ' + examplePage.secondsText(moth.homeStep / RATE)];
      if (isAtHomeLamp(moth) && !moth.isBlue) return ['Outside', 'around the lamp at home'];
      if (rounds && isAtLamp(moth)) return [rounds, rounds === 1 ? 'round around the lamp' : 'rounds around the lamp'];
      return [Math.round(distance(moth.place, HOME)) + ' m', 'to home'];
    }
    // The results of the test, as soon as the visitor has seen the same in the garden.
    function testText(n) {
      var test = n ? data.blue : data.orange, hasMoon = act > (n ? BOTH : MOON) || isTold, hasLamp = act > (n ? BOTH : LAMP) || isTold && act !== MOON;
      if (!hasMoon) return '';
      return 'Test: she got home on ' + test.moon + ' of ' + data.nights + ' nights with only the moon' + (hasLamp ? ', on ' + test.past + ' of ' + data.nights + ' with a lamp close to her way.' : '.');
    }
    function draw() {
      isTold = isTold || isShown();
      scene.draw(night, moths);
      cards.forEach(function (card, n) {
        var words;
        card.box.hidden = !moths[n];
        if (!moths[n]) return;
        words = wayText(moths[n]);
        card.dial(moths[n]);
        setText(card.number, words[0]);
        setText(card.unit, words[1]);
        setText(card.test, testText(n));
      });
      setText(title, TITLES[act]);
      setText(lesson, lessonText());
      setText(next, nextText());
      next.hidden = act === FREE || !isTold;
      free.hidden = act !== FREE;
      scene.canvas.classList.toggle('moth-free', act === FREE);
      scene.canvas.tabIndex = act === FREE ? 0 : -1;
      setText(lampButton, night.lamp && !isDone(moths[0]) ? 'Turn off the lamp' : 'Hang up a lamp');
    }

    function addCard(colour, name, rule) {
      var box = examplePage.panel(pair, 'rgb(' + colour + ')', name, rule), row = html(box, 'div', 'moth-row'), dial = makeDial(row, cards.length), words = html(row, 'p');
      cards.push({ box: box, dial: dial, number: html(words, 'b'), unit: html(words, 'span'), test: html(box, 'p', 'moth-test') });
      html(words, 'small', '', 'The yellow dot: where she sees the light. Her head is at the top.');
    }

    examplePage.heading(root, data.title, data.problem, 'A small neural network steers her. It practised by trial and error, on many nights with only the moon.');
    game = examplePage.endlessPlayer(root, { advance: advance, draw: draw, isOver: isOver, restart: function () {
      if (act === OFF) act = LAMP;
      isTold = false;
      begin(night.post);
    } });
    free = html(root.querySelector('.page-bar'), 'div');
    lampButton = html(free, 'button', 'moth-switch');
    lampButton.onclick = switchLamp;
    html(free, 'button', '', 'New night, no lamp').onclick = function () { begin(null); game.draw(); };

    panel = examplePage.panel(game.panels, '#ffd66e', '', '');
    title = panel.querySelector('h2');
    panel.querySelector('p').remove();
    lesson = examplePage.lesson(panel);
    scene = makeScene(panel);
    pair = html(game.panels, 'div', 'moth-pair');
    cards = [];
    addCard(COLOURS[0], 'The orange moth', 'She practised only under the moon, always on the same side of the way home. She never met a lamp.');
    addCard(COLOURS[1], 'The blue moth', 'She practised with the moon in a different place every night, and often with a lamp: no light showed her the way. But she can feel in which direction home is.');
    next = html(pair, 'button', 'page-next page-next-fixed');
    next.onclick = leadOn;
    examplePage.reference(root, ['These moths are a model. Why real moths come to lamps is another question: near a lamp, many real insects turn their backs to the light, and so they circle it (',
      ['Fabian et al., Nature Communications, 2024', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10827719'], '). The moths are drawn far too large, the moon lower and closer to the house than it is, and the page runs at twice their speed.']);

    scene.canvas.setAttribute('role', 'img');
    scene.canvas.setAttribute('aria-label', 'A garden at night with a house. At the end of the story the arrow keys move the lamp.');
    scene.canvas.addEventListener('click', function (event) { placeLamp(scene.lampAt(event.clientX, event.clientY)); });
    scene.canvas.addEventListener('mousedown', function (event) { event.preventDefault(); });   // no focus frame after a click
    scene.canvas.addEventListener('keydown', function (event) {
      var way = { ArrowLeft: [0, 2], ArrowRight: [0, -2], ArrowUp: [2, 0], ArrowDown: [-2, 0] }[event.key];
      if (!way || act !== FREE) return;
      event.preventDefault();
      if (night.lamp) placeLamp([night.lamp[0] + way[0], night.lamp[1] + way[1]]); else switchLamp();
    });
    addEventListener('resize', draw);
    begin(null);
    game.draw();
  }

  return { show: show };
}());
