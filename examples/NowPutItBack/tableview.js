// A rabbit jumps across a laid table with the tablecloth, and the table throws the dinner up: tableView.show(element, data) is the only entry. data is what PageData of
// NowPutItBack.lpr writes. The trick is computed here with the rules of that program. Metres, seconds, newtons; x along the table, y to the back.
var tableView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var GRAVITY = 9.81, END_X = 0.6, SIDE_Y = 0.4, BOARD = 8, LEG_X = 0.5, LEG_Y = 0.32, STRONGEST = 250, LOWEST = -0.3, HIGHEST = 0.35;
  var STEP = 0.002, TICK = 5, LATE = 2, STEPS = 700, FIRM = 170, THINGS = 12, FRAGILE = 1;
  var ENTER = 0.42, FAST = 6, BODY = 0.3, HALF = 0.06, TOP = 0.22, THROWN = 0.15, LEAVE = ENTER + (2 * END_X + BODY) / FAST;       // the rabbit
  var LEGS = [[-LEG_X, -LEG_Y], [LEG_X, -LEG_Y], [LEG_X, LEG_Y], [-LEG_X, LEG_Y]];

  function clamp(value, least, most) { return Math.max(least, Math.min(most, value)); }
  function mix(a, b, part) { return a + (b - a) * part; }

  function newDinner() {
    var dinner = [], k;
    for (k = 0; k < THINGS; k++) dinner.push([0.54 * (2 * Math.random() - 1), 0.34 * (2 * Math.random() - 1), k ? 0.3 + 0.5 * Math.random() : 1.9]);
    return dinner;
  }

  // Nose and middle height of the rabbit.
  function rabbitAt(t) { return { nose: -END_X + FAST * (t - ENTER), height: TOP - GRAVITY / 2 * Math.pow(t - ENTER - (END_X + BODY / 2) / FAST, 2) }; }

  // Height of the table above or below its first place, at a point of its top.
  function surface(table, x, y) { return table.z + y * table.a - x * table.b; }
  function surfaceSpeed(table, x, y) { return table.vz + y * table.wa - x * table.wb; }

  // A trick at its first moment. frames gets one entry for each step.
  function startTrick(dinner, network) {
    var weight = BOARD * GRAVITY, turnA = 0, turnB = 0, trick = { network: network, step: 0, table: { z: 0, vz: 0, a: 0, b: 0, wa: 0, wb: 0 }, touchedAt: Infinity, frames: [] };
    trick.things = dinner.map(function (d) {
      weight += d[2] * GRAVITY; turnA += d[2] * GRAVITY * d[1]; turnB += d[2] * GRAVITY * d[0];
      return { x: d[0], y: d[1], m: d[2], h: 0, v: 0, air: 0, hard: 0, landed: false, hitAt: Infinity, brokenAt: Infinity, landings: [] };
    });
    trick.load = LEGS.map(function (leg) { return weight / 4 + turnA * leg[1] / (4 * LEG_Y * LEG_Y) + turnB * leg[0] / (4 * LEG_X * LEG_X); });
    trick.orders = [trick.load, trick.load, trick.load];
    keepFrame(trick);
    return trick;
  }

  function keepFrame(trick) {
    trick.frames.push([trick.table.z, trick.table.a, trick.table.b].concat(trick.things.map(function (thing) { return thing.h; })));
  }

  // What each leg is to do. The network sees its own corner, the load that rested on it and how close the clock is to seven moments.
  function networkOrders(trick, t) {
    return LEGS.map(function (leg, j) {
      var input = new Float32Array(10), k;
      input[0] = surface(trick.table, leg[0], leg[1]) / 0.15;
      input[1] = surfaceSpeed(trick.table, leg[0], leg[1]) / 2;
      input[2] = trick.load[j] / 40 - 1;
      for (k = 0; k < 7; k++) input[3 + k] = Math.exp(-Math.pow((t - 0.05 - 0.15 * k) / 0.09, 2));
      return STRONGEST * Math.tanh(trick.network(input)[0]);
    });
  }

  // One step of Play in NowPutItBack.lpr.
  function advance(trick) {
    var t = trick.step * STEP, table = trick.table, rabbit = rabbitAt(t), force = -BOARD * GRAVITY, turnA = 0, turnB = 0;
    if (trick.step % TICK === 0) trick.orders = [networkOrders(trick, t)].concat(trick.orders.slice(0, LATE));
    LEGS.forEach(function (leg, j) {
      var c = surface(table, leg[0], leg[1]), push = trick.orders[LATE][j];
      if (c > HIGHEST) push -= 2e4 * (c - HIGHEST) + 200 * surfaceSpeed(table, leg[0], leg[1]);
      else if (c < LOWEST) push += 2e4 * (LOWEST - c) - 200 * surfaceSpeed(table, leg[0], leg[1]);
      force += push; turnA += push * leg[1]; turnB -= push * leg[0];
    });
    if (rabbit.nose > -END_X && rabbit.nose - BODY < END_X &&
      table.z + SIDE_Y * Math.abs(table.a) - clamp(rabbit.nose - BODY / 2, -END_X, END_X) * table.b > rabbit.height - HALF) trick.touchedAt = Math.min(trick.touchedAt, t);
    trick.things.forEach(function (thing) {
      var c = surface(table, thing.x, thing.y), speed = surfaceSpeed(table, thing.x, thing.y), depth = c - thing.h, push = 0;
      thing.air++;
      if (depth > 0) {
        if (thing.air > 10) land(thing, t, speed);
        thing.air = 0;
        push = Math.max(0, thing.m * FIRM * (FIRM * depth + 0.8 * (speed - thing.v)));
        force -= push; turnA -= push * thing.y; turnB += push * thing.x;
      }
      thing.v += STEP * (push / thing.m - GRAVITY);
      thing.h += STEP * thing.v;
      if (rabbit.nose > -END_X && rabbit.nose + 0.05 > thing.x && rabbit.nose - BODY - 0.05 < thing.x && rabbit.height + HALF > thing.h) thing.hitAt = Math.min(thing.hitAt, t);
    });
    table.vz += STEP * force / BOARD;
    table.wa += STEP * turnA * 3 / (BOARD * SIDE_Y * SIDE_Y);
    table.wb += STEP * turnB * 3 / (BOARD * END_X * END_X);
    table.z += STEP * table.vz; table.a += STEP * table.wa; table.b += STEP * table.wb;
    trick.step++;
    keepFrame(trick);
  }

  function land(thing, t, tableSpeed) {
    var hard = tableSpeed - thing.v;
    thing.landed = true;
    thing.hard = Math.max(thing.hard, hard);
    thing.landings.push({ t: t, hard: hard, thing: thing.v, table: tableSpeed });
    if (hard > FRAGILE) thing.brokenAt = Math.min(thing.brokenAt, t);
  }

  // The whole trick. It ends a moment after the last thing got lost or landed.
  function playTrick(dinner, network) {
    var trick = startTrick(dinner, network), last = 0;
    while (trick.step < STEPS) advance(trick);
    trick.things.forEach(function (thing) {
      if (thing.hitAt < Infinity) last = Math.max(last, thing.hitAt);
      else if (!thing.landed) last = STEPS * STEP;
      thing.landings.forEach(function (landing) { last = Math.max(last, landing.t); });
    });
    trick.seconds = clamp(last + 0.2, LEAVE + 0.2, STEPS * STEP);
    trick.high = trick.frames.reduce(function (most, frame) { return Math.max(most, frame[3]); }, 0);
    trick.highest = Math.max(0.4, trick.high) + 0.1;
    trick.lowestFrame = trick.frames.slice(0, Math.round(ENTER / STEP)).reduce(function (lowest, frame, n) { return frame[3] < trick.frames[lowest][3] - 0.01 ? n : lowest; }, 0);
    trick.marks = judge(trick);
    return trick;
  }

  // What became of the dinner, counted like in the program: when the rabbit touches the table, nothing counts.
  function judge(trick) {
    var marks = { hit: 0, hard: 0, inTheAir: 0, unbroken: 0, touched: trick.touchedAt < Infinity };
    trick.things.forEach(function (thing) { marks[thing.hitAt < Infinity ? 'hit' : !thing.landed ? 'inTheAir' : thing.hard > FRAGILE ? 'hard' : 'unbroken']++; });
    if (marks.touched) marks.unbroken = 0;
    return marks;
  }

  // The picture is in centimetres, seen from the front and a little from above: what stands further back is drawn higher.
  var BACK = 18, FLOOR = 62, COLUMNS = 24, ROWS = 6, SLAB = 4;

  function px(x) { return 100 * x; }
  function py(h, y) { return -100 * h - BACK * y; }
  function polygon(points) { return 'M' + points.map(function (p) { return p[0].toFixed(1) + ' ' + p[1].toFixed(1); }).join('L') + 'Z'; }
  function path(parent, d, fill, more) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, more)); }
  function circle(parent, x, y, r, fill) { return svg(parent, 'circle', { cx: x, cy: y, r: r, fill: fill }); }
  function oval(parent, x, y, rx, ry, fill) { return svg(parent, 'ellipse', { cx: x, cy: y, rx: rx, ry: ry, fill: fill }); }
  function box(parent, x, y, width, height, fill, round) { return svg(parent, 'rect', { x: x, y: y, width: width, height: height, fill: fill, rx: round || 0 }); }
  function line(parent, d, stroke, width) { return path(parent, d, 'none', { stroke: stroke, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function plate(g) { oval(g, 0, -1.6, 10, 2.8, '#dfe7ee'); oval(g, 0, -2, 7, 1.7, '#fff'); }
  function wine(g, colour) {
    oval(g, 0, -1, 4.2, 1.3, '#d5eaf5'); line(g, 'M0 -1V-9', '#d5eaf5', 1.2);
    path(g, 'M-4.6 -18C-5 -11 -2.6 -8.5 0 -8.5S5 -11 4.6 -18Z', 'rgba(224,242,252,.75)'); path(g, 'M-4.6 -14.5C-4.4 -11 -2.4 -9.2 0 -9.2S4.4 -11 4.6 -14.5Z', colour);
  }

  // What stands on the table. Each is drawn upwards from its foot at 0, 0; the first one is the chicken.
  var DISHES = [
    { colour: '#dfe7ee', draw: function (g) {
      oval(g, 0, -2, 16, 3.6, '#dfe7ee'); oval(g, 0, -2.6, 12.5, 2.4, '#fff');
      path(g, 'M-11 -6C-12 -14 -3 -17 4 -15C11 -13 13 -7 9 -4C4 -2 -8 -2 -11 -6Z', '#d98a36'); path(g, 'M-7 -11C-4 -14 1 -15 5 -13.5', 'none', { stroke: '#f0b566', 'stroke-width': 1.6, 'stroke-linecap': 'round' });
      line(g, 'M9 -8L16 -13', '#fff3dd', 2.2); circle(g, 16.4, -14.2, 1.6, '#fff3dd'); circle(g, 17.4, -12.4, 1.6, '#fff3dd'); oval(g, 7, -7, 5.6, 4, '#c27328');
      [-13, -10].forEach(function (x) { circle(g, x, -3.4, 1.7, '#5fae4e'); });
    } },
    { colour: '#fff3c4', draw: function (g) {
      oval(g, 0, -1.4, 5.5, 1.8, '#c9a227'); box(g, -1.8, -18, 3.6, 16.5, '#fff3c4', 1); line(g, 'M0 -18V-19.5', '#343a40', 0.7);
      path(g, 'M0 -27C3.4 -22.5 2.6 -19.4 0 -19.2C-2.6 -19.4 -3.4 -22.5 0 -27Z', '#ffa94d', { 'class': 'flame' });
    } },
    { colour: '#d5eaf5', draw: function (g) { wine(g, '#b02a4c'); } },
    { colour: '#dfe7ee', draw: function (g) { plate(g); [[-3, -4], [1, -5], [4, -3.6], [-0.5, -3]].forEach(function (p) { circle(g, p[0], p[1], 2.2, '#6bbf59'); }); circle(g, 2.4, -3, 1.7, '#e5484d'); } },
    { colour: '#3f9b66', draw: function (g) { path(g, 'M-3.6 0V-14C-3.6 -17 -1.5 -17.5 -1.5 -20V-26H1.5V-20C1.5 -17.5 3.6 -17 3.6 -14V0Z', '#2f7d4b'); box(g, -3.6, -11.5, 7.2, 7, '#fff3dd'); box(g, -1.7, -27.5, 3.4, 3, '#b02a4c', 0.6); } },
    { colour: '#d5eaf5', draw: function (g) { wine(g, '#ffe066'); } },
    { colour: '#5c9ded', draw: function (g) {
      path(g, 'M7 -8C11 -8 10 -13 13.5 -14', 'none', { stroke: '#4a86d0', 'stroke-width': 2.6 }); path(g, 'M-7 -11C-13 -13 -13 -4 -6 -4', 'none', { stroke: '#4a86d0', 'stroke-width': 1.8 });
      oval(g, 0, -7, 8.4, 6.8, '#5c9ded'); oval(g, 0, -13, 4, 1.3, '#4a86d0'); circle(g, 0, -15, 1.4, '#ffd43b'); circle(g, -2.6, -7.6, 1.5, '#fff'); circle(g, 2.4, -6, 1.5, '#fff');
    } },
    { colour: '#ff8fab', draw: function (g) { oval(g, 0, -1, 6.5, 1.6, '#fff'); path(g, 'M-4.4 -8.5H4.4C4.4 -3.4 2.6 -1.4 0 -1.4S-4.4 -3.4 -4.4 -8.5Z', '#ff8fab'); path(g, 'M4.2 -7.4C8 -7.6 7 -3.4 3.4 -3.6', 'none', { stroke: '#ff8fab', 'stroke-width': 1.3 }); oval(g, 0, -8.5, 4.4, 1, '#6b4226'); } },
    { colour: '#fff', draw: function (g) {
      oval(g, 0, -1, 4.5, 1.3, '#ced4da'); box(g, -0.9, -5, 1.8, 4, '#ced4da'); oval(g, 0, -5.4, 10, 1.9, '#fff');
      path(g, 'M-7.5 -6V-12.5H7.5V-6Q0 -4 -7.5 -6Z', '#8a5a3c'); path(g, 'M-7.5 -12.5Q0 -15.5 7.5 -12.5V-10.6Q5.6 -8.6 3.8 -10.8Q1.8 -8.4 0 -10.8Q-2 -8.6 -3.8 -10.8Q-5.6 -8.6 -7.5 -10.6Z', '#ffe3ec'); circle(g, 0, -15.4, 2, '#e5484d');
    } },
    { colour: '#dfe7ee', draw: function (g) { plate(g); [-4, 0, 4].forEach(function (x) { path(g, 'M' + (x - 2) + ' -3L' + (x + 2.6) + ' -5.4L' + (x + 1.4) + ' -2.2Z', '#ff922b'); }); } },
    { colour: '#bfe3f5', draw: function (g) { path(g, 'M4 -13C10 -13 9 -4 4.4 -4.4', 'none', { stroke: '#bfe3f5', 'stroke-width': 1.6 }); path(g, 'M-5.6 -17L-4.4 -14L-5.2 0H5.2L4.4 -16Z', 'rgba(191,227,245,.8)'); path(g, 'M-4.8 -9L-5.2 0H5.2L4.8 -9Z', '#74c0fc'); } },
    { colour: '#c58b4e', draw: function (g) { circle(g, -4, -7.4, 3.6, '#e5484d'); circle(g, 3.6, -7.4, 3.6, '#94d82d'); circle(g, 0, -9.4, 3.6, '#ffa94d'); path(g, 'M-9 -7H9Q7 0 0 0T-9 -7Z', '#a86f3a'); path(g, 'M-7.6 -4.4H7.6', 'none', { stroke: '#c58b4e', 'stroke-width': 1 }); } }
  ];

  function addShards(g, colour) {
    [[-9, 0, 5], [-4, -1, 6], [2, 0, 7], [7, 0.4, 5], [0, 2, 4]].forEach(function (s, n) {
      path(g, polygon([[s[0] - s[2] / 2, s[1]], [s[0] + (n % 2 ? 1.6 : -1.2), s[1] - s[2]], [s[0] + s[2] / 2, s[1] - 0.6]]), colour, { stroke: 'rgba(20,24,28,.35)', 'stroke-width': 0.5 });
    });
  }

  function addRoom(scene) {
    var n;
    box(scene, -115, -100, 230, 200, '#2c4a5e');
    for (n = 0; n < 12; n++) box(scene, -115 + 20 * n, -100, 9, 160, '#304f64');
    box(scene, -115, 30, 230, 12, '#233c4d'); box(scene, -115, 42, 230, 50, '#6d4a35');
    for (n = 0; n < 5; n++) box(scene, -115, 47 + 7 * n, 230, 0.8, '#5c3d2b');
    [[-46, -82, 30, 24], [19, -82, 30, 24]].forEach(function (p, k) {
      box(scene, p[0], p[1], p[2], p[3], '#c9a227', 1.5); box(scene, p[0] + 2.4, p[1] + 2.4, p[2] - 4.8, p[3] - 4.8, k ? '#ffd8a8' : '#a5d8ff');
      path(scene, 'M' + (p[0] + 2.4) + ' ' + (p[1] + 21.6) + 'L' + (p[0] + 11) + ' ' + (p[1] + 9) + 'L' + (p[0] + 18) + ' ' + (p[1] + 17) + 'L' + (p[0] + 22) + ' ' + (p[1] + 13) + 'L' + (p[0] + 27.6) + ' ' + (p[1] + 21.6) + 'Z', k ? '#e8590c' : '#5fae4e');
    });
  }

  // Three guests behind the table: a fox, a bear and an owl.
  function addGuests(scene) {
    return [{ x: -64, fur: '#e8793a', light: '#fff3e6', coat: '#364fc7' }, { x: 2, fur: '#8d6346', light: '#d9b48f', coat: '#2b8a3e' }, { x: 66, fur: '#9a86b8', light: '#efe7fa', coat: '#c2255c' }].map(function (look, n) {
      var g = svg(scene, 'g', { transform: 'translate(' + look.x + ' -40)' }), guest = { look: look, eyes: [] };
      path(g, 'M-20 82L-22 44C-22 24 -14 17 0 17S22 24 22 44L20 82Z', look.coat);
      if (n === 1) [-12, 12].forEach(function (x) { circle(g, x, -13, 5.6, look.fur); circle(g, x, -13, 3, look.light); });
      else [-1, 1].forEach(function (s) { path(g, polygon([[s * 15, n ? -22 : -26], [s * 16, -6], [s * 4, -13]]), look.fur); });
      circle(g, 0, 0, 17, look.fur);
      if (n === 0) path(g, 'M-16 5C-9 1 -4 3 0 8C4 3 9 1 16 5C13 14 6 17.5 0 17.5S-13 14 -16 5Z', look.light);
      if (n === 1) oval(g, 0, 7, 9, 7.4, look.light);
      if (n === 2) [-7, 7].forEach(function (x) { circle(g, x, -2, 7.6, look.light); });
      guest.cheeks = [-1, 1].map(function (s) { return oval(g, s * 10.5, 8, 6, 5, n === 2 ? '#c7b2e0' : '#ffb3a0'); });
      [-7, 7].forEach(function (x) { circle(g, x, -3, 4.6, '#fff'); guest.eyes.push(circle(g, x, -3, 2.3, '#212529')); });
      path(g, n === 2 ? 'M-3 2H3L0 7.5Z' : 'M-2.8 3H2.8L0 6Z', n === 2 ? '#ffa94d' : '#212529');
      guest.mouth = path(g, '', 'none', { stroke: '#212529', 'stroke-width': 1.5, 'stroke-linecap': 'round' });
      path(g, 'M-9 18H9L0 31Z', '#fff');
      return guest;
    });
  }

  // The legs are drawn one metre long and stretched to where the table is; the feet stay on the floor.
  function addLegs(scene, back) {
    return LEGS.filter(function (foot) { return foot[1] > 0 === back; }).map(function (foot) {
      var floor = FLOOR - BACK * foot[1], g = svg(scene, 'g'), n, side = foot[0] < 0 ? -1 : 1;
      box(g, -4, -100, 8, 100, '#f8f9fa');
      for (n = 0; n < 10; n++) box(g, -4, -100 + 10 * n, 8, 5, '#e03131');
      path(scene, 'M-5 -5H5C6 -2 15 -3 15 3H-5Z', '#212529', { transform: 'translate(' + px(foot[0]) + ' ' + (floor + 1) + ') scale(' + side + ' 1)' });
      return { g: g, foot: foot, floor: floor };
    });
  }

  function addRabbit(scene) {
    var turn = svg(scene, 'g'), g = svg(turn, 'g'), roll, fur = '#d2b08c', dark = '#a98660';
    line(g, 'M-9 2L-17 4', dark, 3.4); line(g, 'M-8 3.4L-15 6', fur, 3.4); line(g, 'M3 3L10 6', dark, 2.8); line(g, 'M1 3.4L7 6.2', fur, 2.8);
    circle(g, -13, -2, 3, '#fff'); oval(g, -3, 0.4, 10.5, 5.4, fur); oval(g, -2, 3, 7.5, 2.4, '#fff3e6');
    path(g, 'M6 -3C2 -8 -6 -9.6 -10 -7.4C-6 -4.6 0 -3 6 -1Z', dark); path(g, 'M6 -3C2 -8 -6 -9.6 -10 -5.4C-6 -4.6 0 -3 6 -1Z', fur);
    path(g, 'M3 -3.4C0 -6 -4 -7 -7.6 -5.6', 'none', { stroke: '#ffb3c6', 'stroke-width': 1.3, 'stroke-linecap': 'round' });
    circle(g, 8, -1, 4.9, fur); circle(g, 9.4, -2.4, 1.2, '#212529'); circle(g, 12.6, -0.6, 0.9, '#d9486e');
    roll = path(g, '', '#e5484d', { stroke: '#fff', 'stroke-width': 0.8 });
    return { g: turn, body: g, roll: roll };
  }

  function addScene(parent) {
    var scene = svg(parent, 'svg', { viewBox: '-96 -90 192 158', 'class': 'table-scene', role: 'img' }), parts = { scene: scene };
    addRoom(scene);
    parts.guests = addGuests(scene);
    parts.backLegs = addLegs(scene, true);
    parts.frontLegs = addLegs(scene, false);
    parts.edge = path(scene, '', '#7a4b2a'); parts.top = path(scene, '', '#b07845');
    parts.cloth = ['#fff', '#e5484d', '#f4a3a5'].map(function (colour) { return path(scene, '', colour); });
    parts.shadows = svg(scene, 'g');
    parts.back = svg(scene, 'g');
    parts.rabbit = addRabbit(scene);
    parts.front = svg(scene, 'g');
    return parts;
  }

  // The things that stand further back come first, and the rabbit leaps along the middle.
  function layTable(parts, trick) {
    [parts.shadows, parts.back, parts.front].forEach(function (g) { g.replaceChildren(); });
    parts.dishes = [];
    trick.things.map(function (thing, k) { return k; }).sort(function (a, b) { return trick.things[b].y - trick.things[a].y; }).forEach(function (k) {
      var thing = trick.things[k], g = svg(thing.y > 0 ? parts.back : parts.front, 'g'), dish = { thing: thing, g: g };
      dish.shadow = oval(parts.shadows, 0, 0, k ? 7 : 14, k ? 1.6 : 3, 'rgba(40,16,8,.35)');
      dish.whole = svg(g, 'g'); dish.shards = svg(g, 'g');
      DISHES[k].draw(dish.whole);
      dish.flame = dish.whole.querySelector('.flame');
      addShards(dish.shards, DISHES[k].colour);
      parts.dishes[k] = dish;
    });
  }

  // Table and dinner at a time, between two steps.
  function stateAt(trick, seconds) {
    var at = Math.min(trick.frames.length - 1, seconds / STEP), n = Math.floor(at), from = trick.frames[n], to = trick.frames[Math.min(n + 1, trick.frames.length - 1)];
    var s = from.map(function (value, i) { return mix(value, to[i], at - n); });
    return { table: { z: s[0], a: s[1], b: s[2] }, heights: s.slice(3) };
  }

  // The cloth leaves the mouth of the rabbit, falls and stays on the table.
  function clothHeight(table, x, y, t) {
    var left = ENTER + (x + END_X) / FAST, fall = Math.max(0, t - left);
    return Math.max(surface(table, x, y), rabbitAt(left).height - GRAVITY / 2 * fall * fall);
  }

  function drawCloth(parts, table, t) {
    var last = clamp(rabbitAt(t).nose, -END_X, END_X), d = ['', '', ''], n, row, from, to, y, next, drop;
    function corner(x, y) { return [px(x), py(clothHeight(table, x, y, t), y)]; }
    if (t > ENTER) for (n = 0; n < COLUMNS; n++) {
      from = -END_X + 2 * END_X * n / COLUMNS; to = Math.min(last, from + 2 * END_X / COLUMNS);
      if (from >= last) break;
      for (row = 0; row < ROWS; row++) {
        y = SIDE_Y - 2 * SIDE_Y * row / ROWS; next = y - 2 * SIDE_Y / ROWS;
        d[n % 2 + row % 2] += polygon([corner(from, y), corner(to, y), corner(to, next), corner(from, next)]);
      }
      drop = [corner(from, -SIDE_Y), corner(to, -SIDE_Y)];                  // what hangs down in front
      d[n % 2] += polygon([drop[0], drop[1], [drop[1][0], drop[1][1] + 9], [drop[0][0], drop[0][1] + 9]]);
    }
    d.forEach(function (text, n) { parts.cloth[[0, 2, 1][n]].setAttribute('d', text); });
  }

  function drawTable(parts, table) {
    var corners = [[-END_X, SIDE_Y], [END_X, SIDE_Y], [END_X, -SIDE_Y], [-END_X, -SIDE_Y]].map(function (p) { return [px(p[0]), py(surface(table, p[0], p[1]), p[1])]; });
    parts.top.setAttribute('d', polygon(corners));
    parts.edge.setAttribute('d', polygon([corners[3], corners[2], [corners[2][0], corners[2][1] + SLAB], [corners[3][0], corners[3][1] + SLAB]]));
    parts.backLegs.concat(parts.frontLegs).forEach(function (leg) {
      var top = py(surface(table, leg.foot[0], leg.foot[1]), leg.foot[1]) + 2;
      leg.g.setAttribute('transform', 'translate(' + px(leg.foot[0]) + ' ' + leg.floor + ') scale(1 ' + ((leg.floor - top) / 100).toFixed(4) + ')');
    });
  }

  // How a thing flies away with the rabbit, how it breaks and how the rabbit stumbles is only drawn.
  function drawDishes(parts, trick, state, t) {
    parts.dishes.forEach(function (dish, k) {
      var thing = dish.thing, h = state.heights[k], x = thing.x, spin = 0, gone = t - thing.hitAt, isBroken = t >= thing.brokenAt && gone < 0, floor = surface(state.table, thing.x, thing.y);
      if (gone >= 0) {
        h = stateAt(trick, thing.hitAt).heights[k] + 1.6 * gone - GRAVITY / 2 * gone * gone;
        x += 4.5 * gone; spin = 900 * gone;
      }
      dish.g.setAttribute('transform', 'translate(' + px(x).toFixed(2) + ' ' + py(h, thing.y).toFixed(2) + ') rotate(' + spin.toFixed(0) + ')');
      dish.shards.style.display = isBroken ? '' : 'none';
      dish.whole.setAttribute('transform', isBroken ? k ? 'translate(4 -1) rotate(' + (thing.x > 0 ? 82 : -82) + ') scale(.8)' : 'rotate(14) translate(0 -2)' : '');
      dish.shadow.setAttribute('cx', px(thing.x)); dish.shadow.setAttribute('cy', py(floor, thing.y) - 0.6);
      dish.shadow.style.display = gone >= 0 ? 'none' : '';
      if (dish.flame) dish.flame.style.display = isBroken || gone >= 0 ? 'none' : '';
    });
  }

  function drawRabbit(parts, trick, t) {
    var rabbit = rabbitAt(t), size = 5 * (1 - 0.7 * clamp((rabbit.nose + END_X) / (2 * END_X), 0, 1)), stumble = Math.max(0, t - trick.touchedAt);
    var slope = -Math.atan2(-GRAVITY * (t - ENTER - (END_X + BODY / 2) / FAST), FAST) * 180 / Math.PI;
    parts.rabbit.g.setAttribute('transform', 'translate(' + px(rabbit.nose - BODY / 2 + 0.015) + ' ' + py(rabbit.height, 0) + ') rotate(' + (slope + 700 * stumble).toFixed(1) + ')');
    parts.rabbit.roll.setAttribute('d', size > 1.6 ? 'M11 -1L' + (13 + size) + ' ' + (-size / 2 - 5) + 'V' + (size / 2 - 1) + 'L12 5Z' : '');
  }

  function drawGuests(parts, chicken, t, ending) {
    var puff = ending ? 0 : clamp(t / 0.25, 0, 1);
    parts.guests.forEach(function (guest) {
      var dx = px(chicken.x) - guest.look.x, dy = py(chicken.h, chicken.y) + 40, far = Math.hypot(dx, dy) || 1;
      guest.eyes.forEach(function (eye, n) { eye.setAttribute('cx', (n ? 7 : -7) + 2 * dx / far); eye.setAttribute('cy', -3 + 2 * dy / far); });
      guest.cheeks.forEach(function (cheek) { cheek.setAttribute('rx', 6 * puff); cheek.setAttribute('ry', 5 * puff); });
      guest.mouth.setAttribute('d', ending === 'good' ? 'M-6 9Q0 17 6 9' : ending ? 'M-3 12A3 3.4 0 1 0 3 12A3 3.4 0 1 0 -3 12' : 'M-2 11H2');
    });
  }

  // Height over time: the chicken, the table below it, and where the rabbit passes between them.
  var CHART = { width: 300, height: 120, lowest: -0.35 };

  function addChart(parent) {
    var picture = svg(parent, 'svg', { viewBox: '0 0 300 120', 'class': 'table-chart', role: 'img', 'aria-label': 'Height of the chicken and of the table over time. The rabbit passes between them.' });
    var chart = { others: line(picture, '', 'var(--blue)', 0.6) };
    chart.rabbit = path(picture, '', '#f8f9fa'); chart.name = svg(picture, 'text', { 'text-anchor': 'middle' });
    setText(chart.name, 'rabbit');
    chart.table = line(picture, '', 'var(--orange)', 2.6); chart.chicken = line(picture, '', '#5cb0ff', 2.6);
    chart.others.setAttribute('opacity', 0.6);
    chart.now = line(picture, '', 'var(--line)', 1);
    return chart;
  }

  function drawChart(chart, trick, t) {
    function chartX(at) { return CHART.width * at / trick.seconds; }
    function chartY(h) { return CHART.height * (trick.highest - h) / (trick.highest - CHART.lowest); }
    var chicken = trick.things[0], from = ENTER + (chicken.x - 0.05 + END_X) / FAST, to = from + (BODY + 0.1) / FAST, last = Math.min(trick.frames.length - 1, Math.floor(t / STEP + 1e-6));
    var table = '', dinner = '', others = '', bottom = [], top = [], n, k, frame;
    function point(n, h) { return (n ? 'L' : 'M') + chartX(n * STEP).toFixed(1) + ' ' + chartY(h).toFixed(1); }
    for (n = 0; n <= 8; n++) {
      frame = mix(from, to, n / 8);
      top.push([chartX(frame), chartY(rabbitAt(frame).height + HALF)]); bottom.unshift([chartX(frame), chartY(rabbitAt(frame).height - HALF)]);
    }
    chart.rabbit.setAttribute('d', polygon(top.concat(bottom)));
    chart.name.setAttribute('x', chartX((from + to) / 2)); chart.name.setAttribute('y', chartY(rabbitAt((from + to) / 2).height - HALF) + 10);
    for (n = 0; n <= last; n += 2) {
      frame = trick.frames[n];
      table += point(n, surface({ z: frame[0], a: frame[1], b: frame[2] }, chicken.x, chicken.y));
      if (n * STEP <= chicken.hitAt) dinner += point(n, frame[3]);
    }
    for (k = 1; k < THINGS; k++) for (n = 0; n <= last && n * STEP <= trick.things[k].hitAt; n += 4) others += point(n, trick.frames[n][3 + k]);
    chart.table.setAttribute('d', table); chart.chicken.setAttribute('d', dinner); chart.others.setAttribute('d', others);
    chart.now.setAttribute('d', 'M' + chartX(t).toFixed(1) + ' 0V' + CHART.height);
  }

  function counted(number, words) { return (number === 1 ? 'One thing ' : number + ' things ') + words; }

  // What became of the dinner of this trick.
  function endText(marks) {
    var parts = [];
    if (marks.touched) return 'The rabbit stumbled over the table. Nothing of this dinner counts as unbroken.';
    if (marks.unbroken === THINGS) return 'All 12 things are unbroken, and the cloth is under the dinner!';
    if (marks.hit === THINGS) return 'The dinner is gone: all 12 things were in the rabbit’s way.';
    parts.push(marks.unbroken ? marks.unbroken + ' of 12 things are unbroken.' : 'Nothing is unbroken.');
    if (marks.hit) parts.push(counted(marks.hit, marks.hit === 1 ? 'was in the rabbit’s way.' : 'were in the rabbit’s way.'));
    if (marks.hard) parts.push(counted(marks.hard, 'landed too hard.'));
    if (marks.inTheAir) parts.push(counted(marks.inTheAir, marks.inTheAir === 1 ? 'is still in the air.' : 'are still in the air.'));
    return parts.join(' ');
  }

  // One decimal; two for a landing that is only just too hard, which would look like 1.0.
  function speedText(speed) {
    speed = Math.abs(speed);
    return speed.toFixed(speed > FRAGILE && speed < FRAGILE + 0.05 ? 2 : 1) + ' m/s';
  }

  // The two speeds that make the landing, upwards.
  function landingText(landing) {
    var table = landing.table;
    if (Math.abs(table) < 0.05) return 'The chicken came down at ' + speedText(landing.thing) + ', and the table hardly moved.';
    return 'The chicken ' + (landing.thing < 0 ? 'came down' : 'went up') + ' at ' + speedText(landing.thing) + ' while the table ' + (table < 0 ? 'went down' : 'came up') + ' at ' + speedText(table) +
      ', so they met at ' + (landing.hard > FRAGILE ? '' : 'only ') + speedText(landing.hard) + '.';
  }

  // The hardest landing of the chicken so far. The small hops before the rabbit comes are left out, unless they break the chicken.
  function hardestLanding(trick, seconds) {
    return trick.things[0].landings.reduce(function (hardest, one) {
      return one.t <= seconds && (one.t > ENTER || one.hard > FRAGILE) && (!hardest || one.hard > hardest.hard) ? one : hardest;
    }, null);
  }

  // What table and dinner do at this moment of the slow motion.
  function slowText(trick, seconds) {
    var chicken = trick.things[0], n = Math.min(trick.frames.length - 1, Math.floor(seconds / STEP)), from = Math.max(0, n - 10), to = Math.min(trick.frames.length - 1, n + 10);
    function gap(at) { var f = trick.frames[at]; return f[3] - surface({ z: f[0], a: f[1], b: f[2] }, chicken.x, chicken.y); }
    var space = gap(n), dinnerRises = trick.frames[to][3] > trick.frames[from][3], tableRises = trick.frames[to][3] - gap(to) > trick.frames[from][3] - gap(from);
    var hits = trick.things.filter(function (thing) { return thing.hitAt <= seconds; }).length, landing = hardestLanding(trick, seconds);
    if (trick.touchedAt <= seconds) return 'The rabbit stumbles over the table.';
    if (hits) return 'The rabbit takes ' + (hits === 1 ? 'one thing' : hits + ' things') + ' along.';
    if (landing) return landingText(landing);
    if (seconds >= ENTER && seconds < LEAVE) return space > 0.2 ? 'The dinner is high up and the table is low. The rabbit passes in between.' : 'Here comes the rabbit.';
    if (seconds < ENTER) {
      if (trick.high < THROWN) return 'The rabbit is about to jump.';
      if (n < trick.lowestFrame) return 'First the table goes down, and the dinner with it.';
      return space > 0.02 && !tableRises ? 'The table goes down again, and the dinner flies on upwards.' : 'The table pushes the dinner up.';
    }
    if (trick.high < THROWN) return 'The rabbit is gone.';
    if (dinnerRises) return 'The rabbit is gone, and the dinner is still flying up.';
    return tableRises ? 'The dinner falls. The table comes up to meet it.' : 'The dinner falls, and the table goes down, too.';
  }

  // Why the landing was soft or hard, after the slow motion.
  function reasons(trick) {
    var landing = hardestLanding(trick, Infinity), still = Math.sqrt(2 * GRAVITY * trick.high);
    if (trick.marks.touched || trick.things[0].hitAt < Infinity) return ['The rabbit needs free space between the table and the dinner. This time there was not enough.'];
    if (!landing) return ['The chicken did not land in this time.'];
    if (landing.hard > FRAGILE) return [landingText(landing), 'That is too hard: up to 1 m/s nothing breaks.'];
    return [landingText(landing), 'Up to 1 m/s nothing breaks.'].concat(still > FRAGILE ?
      ['If the table stood still, the chicken would hit it at ' + still.toFixed(1) + ' m/s and break.'] : []);
  }

  function addTest(parent, data) {
    var table = html(parent, 'table', 'table-test'), row = html(table, 'tr');
    ['', 'unbroken things', 'dinners with nothing broken'].forEach(function (name) { html(row, 'th', '', name); });
    [['before the practice', data.held], ['after the practice', data.learned]].forEach(function (one) {
      row = html(table, 'tr');
      html(row, 'th', '', one[0]);
      one[1].forEach(function (percent) { html(row, 'td', '', Math.round(percent) + ' %'); });
    });
    return table;
  }

  function show(root, data) {
    var trained = exampleNet.load(data.network), beginner = exampleNet.load(data.beginner), page = examplePage, scenes, scene = 0, seconds = 0, isMoving = false;
    var trick, stage, box, name, parts, state, story, title, texts, test, next, again, heights, chart, wake;

    function always(lines) { return function () { return lines; }; }
    function goTo(n) {
      scene = n;
      if (scenes[n].dinner) {
        trick = playTrick(scenes[n].dinner(), scenes[n].network);
        layTable(parts, trick);
        seconds = 0;
      }
      isMoving = !!scenes[n].speed;
      draw();
    }
    function advanceTime(passed) {
      seconds = Math.min(trick.seconds, seconds + passed * scenes[scene].speed);
      if (seconds >= trick.seconds) isMoving = false;
      draw();
    }

    function stateText(now) {
      var chicken = trick.things[0], landing = hardestLanding(trick, seconds), space;
      if (seconds >= chicken.hitAt) return 'The rabbit took the chicken along.';
      if (landing) return 'The chicken met the table at ' + speedText(landing.hard) + (landing.hard > FRAGILE ? ': too hard (up to 1 m/s is good).' : ': soft (up to 1 m/s is good).');
      space = Math.round(100 * Math.max(0, now.heights[0] - surface(now.table, chicken.x, chicken.y)));
      return space ? space + ' cm of free space under the chicken' : 'The chicken stands on the table.';
    }

    function draw() {
      var current = scenes[scene], now = stateAt(trick, seconds), chicken = trick.things[0], isEnd = seconds >= trick.seconds, lines = (isMoving ? current.text : current.results)();
      drawTable(parts, now.table);
      drawCloth(parts, now.table, seconds);
      drawDishes(parts, trick, now, seconds);
      drawRabbit(parts, trick, seconds);
      drawGuests(parts, { x: chicken.x, y: chicken.y, h: now.heights[0] }, seconds, isEnd && (trick.marks.unbroken > THINGS / 2 ? 'good' : 'bad'));
      setText(name, trick.network === beginner ? 'The table before the practice' : 'The table after the practice');
      setText(state, stateText(now));
      heights.hidden = !current.isSlow;
      if (current.isSlow) drawChart(chart, trick, seconds);
      setText(title, current.title);
      texts.forEach(function (line, n) { setText(line, lines[n] || ''); });
      test.hidden = !current.isTest;
      setText(next, isMoving ? 'Skip' : current.next);
      again.hidden = isMoving || !current.speed;
      setText(again, '↺ ' + (current.again || 'Once more'));
      wake();
    }

    page.heading(root, data.title, data.problem, 'A small neural network controls the four legs of the table. How can it save the dinner?');
    stage = html(root, 'div', 'table-stage');
    box = page.panel(stage, 'var(--orange)', 'The table', 'The network decides 100 times a second how hard each leg pushes or pulls.');
    name = box.firstChild;
    parts = addScene(box);
    parts.scene.setAttribute('aria-label', 'A laid table on four legs, three guests behind it, and a rabbit that jumps across the table with a tablecloth.');
    state = html(box, 'p', 'table-state');
    story = html(stage, 'section', 'page-panel table-story');
    story.style.setProperty('--own', '#ffd23e');
    title = html(story, 'h2');
    test = addTest(story, data);
    texts = html(story, 'div', 'table-texts');
    texts.setAttribute('aria-live', 'polite');
    texts = [0, 1, 2].map(function () { return html(texts, 'p'); });
    next = html(story, 'button', 'page-next');
    again = html(story, 'button', 'table-again');
    heights = page.panel(stage, 'var(--blue)', 'Height over time', 'The white shape is the rabbit. It needs the space between the two lines.');
    heights.classList.add('table-heights');
    chart = addChart(heights);
    [['Chicken', '#5cb0ff'], ['Table below it', 'var(--orange)']].forEach(function (one) { html(this, 'span', '', one[0]).style.setProperty('--line-colour', one[1]); }, html(heights, 'p', 'table-legend'));

    function sameDinner() { return data.dinner; }
    // What the table did in the trick that has just ended.
    function trickText() {
      if (trick.high < THROWN) return 'The table did not throw the dinner up.';
      return 'The table threw the dinner up' + (trick.marks.hit || trick.marks.touched ? ', but the rabbit did not get through.' : ', and the rabbit passed below it.');
    }
    scenes = [
      { title: 'First, the table stands still', next: 'Let the rabbit jump', dinner: sameDinner, network: beginner,
        results: always(['The network has not practised yet. It can only hold the table still.', 'What will happen to the dinner?']) },
      { title: 'First, the table stands still', next: 'Let the network practise', dinner: sameDinner, network: beginner, speed: 0.2,
        text: always(['Here comes the rabbit with the tablecloth.']),
        results: function () { return [endText(trick.marks), 'What could the table do to save the dinner?']; } },
      { title: 'Then the network practises', next: 'Show me what it has learned', dinner: sameDinner, network: trained,
        results: always(['It tries many dinners and gets bad marks when the rabbit hits something, when something lands hard, and when the table ends in the wrong place.',
          'Nobody tells it what to do instead.']) },
      { title: 'The same dinner after the practice', next: 'Show me in slow motion', dinner: sameDinner, network: trained, speed: 0.2, text: always(['Watch the table.']),
        results: function () {
          return [trickText(), endText(trick.marks), trick.high < THROWN ? '' : 'Nobody told the network to throw. It only got bad marks.'];
        } },
      { title: 'The same dinner in slow motion', next: 'Lay another dinner', dinner: sameDinner, network: trained, speed: 0.05, isSlow: true,
        text: function () { return [slowText(trick, seconds)]; }, results: function () { return reasons(trick); } },
      { title: 'Another dinner', next: 'And with ' + data.tests + ' dinners?', again: 'Lay another dinner', dinner: newDinner, network: trained, speed: 0.2,
        text: always(['The things stand in other places and have other weights.']), results: function () { return [endText(trick.marks)]; } },
      { title: 'The test with ' + data.tests + ' new dinners', next: 'From the beginning', isTest: true, results: always(['Unbroken: the rabbit did not hit it, and it met the table at 1 m/s at most.', data.follows]) }
    ];
    next.onclick = function () { if (isMoving) advanceTime(1e9); else goTo((scene + 1) % scenes.length); };
    again.onclick = function () { goTo(scene); };
    wake = page.frameLoop(function () { return isMoving; }, advanceTime);
    page.reference(root, ['On stage the trick exists: Emmerich Toerek did it, and Mat Ricardo does it today (',
      ['International Jugglers’ Association', 'https://www.juggle.org/table-cloth-pull-trick/'], '). This is not their method, but what the network found. Here the things only move up and down; how they break or fly away is only drawn.']);
    goTo(0);
  }

  return { show: show };
}());
