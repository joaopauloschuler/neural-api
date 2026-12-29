// Shows a dog that brings giraffes to bed: giraffeView.show(element, data) is the only entry.
// data is what GiraffesToBed.lpr writes. The dog, the giraffes and the walls move as in its function Play.
var giraffeView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;
  var RATE = 10, DT = 1 / RATE;                                           // steps in a second
  var SEE = 32, ROOM = 4.5, CLOSE = 0.4, LONELY = 8, RUN = 5.5, STROLL = 0.5, LAG = 0.35;    // the giraffes: metres and seconds
  var APART = 2, TOGETHER = 1.05, AWAY = 1, ONWARD = 0.5, WOBBLE = 0.3, BODY = 0.85;
  var SPRINT = 9, DOG_LAG = 0.12;
  var DOOR = 3, WIDE = 7, DEEP = 16, WING_X = 20, WING_Y = -17, INSIDE = 2;                  // the barn and its fences
  var HERD = 40;
  var ACTS = [{ count: HERD, isFriend: false, long: 120 }, { count: 1, isFriend: true, long: 60 }, { count: 1, isFriend: true, walksHome: true, long: 60 }];
  var CHASE = 1, STORY_CHASE = 30;                                        // the act that would not end, and its seconds in the story
  var WALK_TO_BED = 1.6, REST = 4;                                        // seconds
  var TRAIL_SEEN = 60;                                                    // steps of the trail that the camera keeps in the picture

  // ---- the evening --------------------------------------------------------------------------------------------------

  function point(x, y) { return { x: x, y: y }; }
  function plus(a, b) { return point(a.x + b.x, a.y + b.y); }
  function minus(a, b) { return point(a.x - b.x, a.y - b.y); }
  function times(k, a) { return point(k * a.x, k * a.y); }
  function size(a) { return Math.sqrt(a.x * a.x + a.y * a.y); }
  function unit(a) { return times(1 / Math.max(1e-9, size(a)), a); }
  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function mix(a, b, part) { return plus(a, times(part, minus(b, a))); }

  // Random numbers that start again with the same dice, so that an evening can be repeated.
  function randomFrom(dice) {
    return function () {
      dice ^= dice << 13; dice ^= dice >>> 17; dice ^= dice << 5;
      return (dice >>> 0) / 4294967296;
    };
  }
  function around(random) { return 2 * random() - 1; }
  function smallPush(random) {
    var push;
    do push = point(around(random), around(random)); while (push.x * push.x + push.y * push.y >= 1);
    return push;
  }
  function bell(random) {
    var push = smallPush(random), s = push.x * push.x + push.y * push.y;
    return s > 0 ? Math.sqrt(-2 * Math.log(s) / s) * push.x : 0;
  }

  function newEvening(act, dice) {
    var random = randomFrom(dice), n = act.count, isHerd = n > 1, wide = 2.4 * Math.sqrt(n) + 2, middle, near = isHerd ? 18 : 10, dog, giraffes = [], i, place, angle;
    middle = isHerd ? point(9 * around(random), -26 - 20 * random()) : point(10 * around(random), -14 - 10 * random());
    dog = plus(middle, point(near * around(random), near * around(random)));
    dog.y = Math.min(-2, dog.y);
    for (i = 0; i < n; i++) {
      place = plus(middle, point(wide * bell(random) / 2, wide * bell(random) / 2));
      if (isHerd && random() < 0.12) place = point(24 * around(random), -18 - 36 * random());
      if (isHerd && place.y > WING_Y - 1.5) place.y = WING_Y - 1.5 - 4 * random();
      angle = 2 * Math.PI * random();
      giraffes.push({ place: place, before: place, speed: point(0, 0), look: point(Math.cos(angle), Math.sin(angle)), bedStep: -1 });
    }
    return { act: act, random: random, step: 0, dog: dog, dogBefore: dog, dogSpeed: point(0, 0), giraffes: giraffes, outside: giraffes.slice(), bedsTaken: 0, trail: [dog] };
  }

  // Keeps a round body off the fence from a to b.
  function offFence(place, a, b) {
    var way = minus(b, a), part = limit(((place.x - a.x) * way.x + (place.y - a.y) * way.y) / (way.x * way.x + way.y * way.y), 0, 1);
    var nearest = plus(a, times(part, way)), distance = size(minus(place, nearest));
    return distance < BODY ? plus(nearest, times(BODY / Math.max(1e-6, distance), minus(place, nearest))) : place;
  }
  function side(a, b, c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }
  function crosses(p, q, a, b) { return side(p, q, a) * side(p, q, b) < 0 && side(a, b, p) * side(a, b, q) < 0; }

  function offBarn(q, r, fitsThroughDoor) {
    if (q.y < -r || Math.abs(q.x) > WIDE + r || q.y > DEEP + r) return q;
    if (fitsThroughDoor && Math.abs(q.x) < DOOR) return point(limit(q.x, r - DOOR, DOOR - r), q.y);
    if (q.y < 1.5) return point(q.x, -r);
    if (Math.abs(q.x) > WIDE - 2) return point(Math.sign(q.x) * (WIDE + r), q.y);
    return q.y > DEEP - 2 ? point(q.x, DEEP + r) : q;
  }

  var FENCES = [-1, 1].map(function (s) { return [point(s * DOOR, 0), point(s * WING_X, WING_Y), point(s * 300, WING_Y)]; });
  function keepOut(giraffe) {
    FENCES.forEach(function (f) {
      giraffe.place = offFence(offFence(giraffe.place, f[0], f[1]), f[1], f[2]);
      if (crosses(giraffe.before, giraffe.place, f[0], f[1]) || crosses(giraffe.before, giraffe.place, f[1], f[2])) giraffe.place = giraffe.before;
    });
    giraffe.place = offBarn(giraffe.place, BODY, true);
  }

  function middleOf(giraffes) {
    return times(1 / giraffes.length, giraffes.reduce(function (sum, giraffe) { return plus(sum, giraffe.place); }, point(0, 0)));
  }

  // What the dog sees: the way to the middle, to the giraffe furthest from it, and to the door. He says where to run.
  function networkGoal(evening, network) {
    var middle = middleOf(evening.outside), furthest, most = -1, inputs = [], goal;
    evening.outside.forEach(function (giraffe) {
      var distance = size(minus(giraffe.place, middle));
      if (distance > most) { most = distance; furthest = giraffe.place; }
    });
    [middle, furthest, point(0, 0)].forEach(function (target) {
      var way = minus(target, evening.dog), direction = unit(way);
      inputs.push(way.x / 20, way.y / 20, direction.x, direction.y);
    });
    goal = network(inputs);
    goal = point(goal[0], goal[1]);
    return times(SPRINT / Math.max(1, size(goal)), goal);
  }
  function homeGoal(dog) { return times(0.35 * SPRINT, unit(minus(dog.y < -1 ? point(0, -0.5) : point(0, INSIDE + 6), dog))); }

  function moveDog(evening, network) {
    var goal = evening.act.walksHome ? homeGoal(evening.dog) : networkGoal(evening, network);
    evening.dogBefore = evening.dog;
    evening.dogSpeed = plus(evening.dogSpeed, times(1 - Math.exp(-DT / DOG_LAG), minus(goal, evening.dogSpeed)));
    evening.dog = plus(evening.dog, times(DT, evening.dogSpeed));
    if (!evening.act.walksHome) evening.dog = offBarn(evening.dog, 0.5, false);
    evening.trail.push(evening.dog);
  }

  function friendWish(evening, giraffe) {
    var way = minus(evening.dog, giraffe.place), distance = size(way);
    return times(RUN * limit((distance - 1.6) / 2, 0, 1), unit(plus(times(1 / Math.max(0.1, distance), way), times(0.3 * WOBBLE, smallPush(evening.random)))));
  }

  // The rules of Stroembom and others: away from the dog, towards the others, not too near to anybody, and on in the old direction.
  function shyWish(evening, giraffe) {
    var away = minus(giraffe.place, evening.dog), r = size(away), fear = limit(1.3 * (SEE - r) / SEE, 0, 1), room = ROOM * (1 - CLOSE * fear);
    var push = point(0, 0), together = point(0, 0), others = evening.outside.length - 1, alone, pull, crowd, wish, length;
    evening.outside.forEach(function (other) {
      var distance;
      if (other === giraffe) return;
      distance = size(minus(giraffe.before, other.before)) + 1e-6;
      if (distance < room) push = plus(push, times((room - distance) / room / distance, minus(giraffe.place, other.place)));
      together = plus(together, other.place);
    });
    if (others > 0) together = minus(times(1 / others, together), giraffe.place);
    length = size(together);
    alone = limit((length - LONELY) / LONELY, 0, 1);
    pull = Math.max(fear, alone);
    together = times(1 / Math.max(3, length), together);
    crowd = size(push);
    push = times(1 / Math.max(1, crowd), push);
    wish = [times(TOGETHER * pull, together), times(AWAY * fear * (1 + 2 * Math.max(0, 1 - r / 5)), unit(away)), times(ONWARD * pull, giraffe.look),
      times(WOBBLE, smallPush(evening.random))].reduce(plus, times(APART, push));
    wish = times(1 / Math.max(1, size(wish)), wish);
    return times(Math.max(STROLL, RUN * Math.max(fear, 0.7 * alone, Math.min(1, 1.2 * crowd))), wish);
  }

  // Nobody walks through anybody.
  function separate(outside) {
    outside.forEach(function (a, i) {
      outside.slice(i + 1).forEach(function (b) {
        var way, r;
        if (size(minus(a.before, b.before)) + 1e-6 >= 2 * BODY + 1.5) return;
        way = minus(a.place, b.place);
        r = size(way);
        if (r >= 2 * BODY || r <= 1e-6) return;
        way = times((BODY - r / 2) / r, way);
        a.place = plus(a.place, way);
        b.place = minus(b.place, way);
        keepOut(a);
        keepOut(b);
      });
    });
  }

  function advance(evening, network) {
    moveDog(evening, network);
    evening.outside.forEach(function (giraffe) { giraffe.before = giraffe.place; });
    evening.outside.forEach(function (giraffe) {
      var wish = evening.act.isFriend ? friendWish(evening, giraffe) : shyWish(evening, giraffe);
      giraffe.speed = plus(giraffe.speed, times(1 - Math.exp(-DT / LAG), minus(wish, giraffe.speed)));
      giraffe.place = plus(giraffe.place, times(DT, giraffe.speed));
      if (size(giraffe.speed) > 0.3) giraffe.look = unit(plus(giraffe.look, times(3 * DT, giraffe.speed)));
      keepOut(giraffe);
    });
    separate(evening.outside);
    evening.step++;
    evening.outside = evening.outside.filter(function (giraffe) {
      var isInBed = giraffe.place.y > INSIDE && Math.abs(giraffe.place.x) < WIDE;
      if (isInBed) {
        giraffe.bedStep = evening.step;
        giraffe.bed = bedPlace(evening.bedsTaken++);
      }
      return !isInBed;
    });
  }

  // ---- the picture --------------------------------------------------------------------------------------------------

  var FLAT = 0.8;                                                         // seen at an angle: a metre away is shorter than a metre aside
  var LEGS = [[-0.8, 0], [-0.55, 2.6], [0.55, 1.3], [0.8, 3.9]];
  var HIDE = '#f2c15f', SPOT = '#9a5522', DARK = '#5a3216', LINE = 'rgba(60,30,10,.75)';
  var BODY_SHAPE = new Path2D('M-1.1 -2.2C-1.15 -2.75 -.5 -2.8 .2 -2.95C.5 -3.05 .75 -3.3 .9 -3.6L1.4 -5L1.75 -4.9L1.4 -3C1.35 -2.2 1.1 -1.75 .6 -1.75L-.6 -1.7C-.95 -1.7 -1.05 -1.9 -1.1 -2.2Z');
  var HEAD_SHAPE = new Path2D('M1.35 -5.05C1.4 -5.4 1.75 -5.45 2 -5.25L2.45 -4.95C2.55 -4.75 2.4 -4.65 2.2 -4.68L1.7 -4.75C1.5 -4.75 1.35 -4.85 1.35 -5.05Z');
  var HORNS = new Path2D('M1.55 -5.3L1.48 -5.65M1.75 -5.32L1.75 -5.67');
  var SPOTS = new Path2D('M-.95 -2.45l.35 -.2l.2 .3l-.25 .25ZM-.4 -2.65l.45 -.1l.05 .35l-.4 .1ZM.25 -2.8l.4 -.2l.15 .4l-.4 .15ZM-.75 -2l.4 -.1l.1 .3l-.4 0ZM-.1 -2.2l.4 -.05l.05 .35l-.4 .05ZM.55 -2.4l.4 -.1l.05 .4l-.4 .05Z' +
    'M.95 -3.35l.35 0l-.1 .4l-.35 -.05ZM1.1 -3.9l.35 .05l-.1 .35l-.32 -.05ZM1.28 -4.4l.32 .05l-.08 .33l-.32 -.05Z');
  var LYING = new Path2D('M-1.1 -.45C-1.1 -1 -.4 -1.15 .3 -1.05L.7 -1.35L.95 -2.1L1.25 -2L1.15 -1C1.1 -.2 .8 0 .3 0L-.7 0C-1 0 -1.1 -.15 -1.1 -.45Z');
  var LYING_SPOTS = new Path2D('M-.85 -.65l.35 -.15l.15 .3l-.3 .15ZM-.3 -.85l.4 -.05l.05 .3l-.4 .05ZM.3 -.75l.35 -.1l.1 .35l-.4 .05ZM-.45 -.35l.35 -.05l.05 .25l-.35 0ZM.8 -1.45l.3 .05l-.08 .3l-.3 -.05Z');
  var DOG_BODY = new Path2D('M-1.15 -.75C-1.25 -1.25 -.8 -1.35 0 -1.25C.5 -1.2 .7 -1.4 .85 -1.55L1.25 -.8C1.2 -.35 .9 -.35 .5 -.35L-.8 -.35C-1.05 -.4 -1.1 -.5 -1.15 -.75Z');
  var DOG_CHEST = new Path2D('M.55 -1.1L1.2 -1.1C1.3 -.6 1.15 -.35 .75 -.33C.55 -.5 .5 -.8 .55 -1.1Z');
  var DOG_HEAD = new Path2D('M.7 -1.95L.75 -2.55L1.1 -2.1L1.25 -2.1L1.6 -2.5L1.55 -1.85L2 -1.5C2.05 -1.25 1.85 -1.2 1.6 -1.2L1.05 -1.15C.7 -1.2 .6 -1.6 .7 -1.95Z');
  var HEART = new Path2D('M0 .5C-.9 -.1 -.6 -.75 -.25 -.7C-.1 -.68 0 -.55 0 -.45C0 -.55 .1 -.68 .25 -.7C.6 -.75 .9 -.1 0 .5Z');

  // The beds in the barn, the back row first and each row from its middle.
  function bedPlace(n) { return point([0, -2.2, 2.2, -4.4, 4.4][n % 5] + (n % 10 > 4 ? 0.5 : -0.5), 14.2 - 1.55 * Math.floor(n / 5)); }

  // The same number between 0 and 1 for the same place, to spread flowers and trees.
  function scatter(x, y, k) {
    var n = Math.sin(x * 127.1 + y * 311.7 + k * 74.7) * 43758.5453;
    return n - Math.floor(n);
  }

  function shape(ctx, path, fill, stroke, width) {
    if (fill) { ctx.fillStyle = fill; ctx.fill(path); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(path); }
  }
  function line(ctx, colour, width, points) {
    ctx.beginPath();
    points.forEach(function (p, i) { ctx[i ? 'lineTo' : 'moveTo'](p[0], p[1]); });
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.stroke();
  }
  function oval(ctx, colour, x, y, rx, ry, turned) {
    ctx.beginPath();
    ctx.ellipse(x, y, rx, ry, turned || 0, 0, 2 * Math.PI);
    ctx.fillStyle = colour;
    ctx.fill();
  }

  // The low sun is on the left, so every shadow is long and points to the right.
  function drawGiraffe(ctx, stride, isRunning) {
    var bob = isRunning ? 0.12 * Math.abs(Math.sin(stride)) : 0;
    LEGS.forEach(function (leg) {
      var swing = isRunning ? 0.55 * Math.sin(stride + leg[1]) : 0;
      line(ctx, '#d69f45', 0.24, [[leg[0], -2], [leg[0] + swing * 0.4, -1], [leg[0] + swing, 0]]);
    });
    ctx.translate(0, -bob);
    line(ctx, DARK, 0.12, [[-1.05, -2.4], [-1.4, -1.7], [-1.35, -1.35]]);
    shape(ctx, BODY_SHAPE, HIDE, LINE, 0.09);
    shape(ctx, SPOTS, SPOT);
    line(ctx, DARK, 0.14, [[0.75, -3.5], [1.35, -5]]);
    drawHead(ctx, false);
  }
  function drawHead(ctx, isAsleep) {
    shape(ctx, HORNS, null, DARK, 0.13);
    shape(ctx, HEAD_SHAPE, HIDE, LINE, 0.09);
    oval(ctx, '#fff0cf', 2.25, -4.83, 0.2, 0.13);
    if (isAsleep) line(ctx, DARK, 0.08, [[1.7, -5.1], [1.9, -5.05]]); else oval(ctx, '#20130a', 1.82, -5.1, 0.1, 0.1);
  }
  function drawSleeper(ctx) {
    shape(ctx, LYING, HIDE, LINE, 0.09);
    shape(ctx, LYING_SPOTS, SPOT);
    ctx.translate(-0.42, 2.85);
    drawHead(ctx, true);
  }

  function drawDog(ctx, stride, isRunning) {
    [[-0.85, 0], [-0.6, 3.1], [0.55, 3.1], [0.85, 0]].forEach(function (leg) {
      var swing = isRunning ? 0.35 * Math.sin(stride + leg[1]) : 0;
      line(ctx, '#fff', 0.24, [[leg[0], -0.45], [leg[0] + swing, 0]]);
    });
    if (isRunning) ctx.translate(0, -0.15 * Math.abs(Math.sin(stride)));
    oval(ctx, '#fff', -1.15, -0.95, 0.2, 0.2);
    shape(ctx, DOG_BODY, '#ef7f2c', '#5d2c0c', 0.09);
    shape(ctx, DOG_CHEST, '#fff');
    shape(ctx, DOG_HEAD, '#ef7f2c', '#5d2c0c', 0.09);
    oval(ctx, '#fff', 1.65, -1.38, 0.28, 0.16);
    oval(ctx, '#20130a', 1.98, -1.5, 0.12, 0.1);
    oval(ctx, '#20130a', 1.4, -1.75, 0.1, 0.1);
  }

  function drawTree(ctx, x, y) {
    oval(ctx, 'rgba(24,34,40,.25)', x + 4.5, y + 0.8, 5, 1.3, 0.1);
    line(ctx, '#5b4030', 0.5, [[x, y], [x + 0.2, y - 3], [x - 1.6, y - 5]]);
    line(ctx, '#5b4030', 0.4, [[x + 0.2, y - 3], [x + 1.8, y - 5]]);
    oval(ctx, '#3f5a33', x, y - 5.2, 4.4, 1.3);
    oval(ctx, '#5c7a3d', x - 0.6, y - 5.7, 3.4, 0.9);
  }

  function drawGround(ctx, view) {
    var x, y, cell = 5, px, py, kind;
    ctx.fillStyle = '#76904a';
    ctx.fillRect(view.left, view.top, view.wide, view.high);
    for (x = Math.floor(view.left / cell); x * cell < view.left + view.wide; x++) for (y = Math.floor(view.top / cell); y * cell < view.top + view.high; y++) {
      if ((x + y) & 1) { ctx.fillStyle = 'rgba(255,240,150,.05)'; ctx.fillRect(x * cell, y * cell, cell, cell); }
      px = (x + scatter(x, y, 1)) * cell;
      py = (y + scatter(x, y, 2)) * cell;
      kind = scatter(x, y, 3);
      if (kind < 0.7) line(ctx, '#5d7a3a', 0.16, [[px - 0.35, py - 0.6], [px, py], [px + 0.05, py - 0.8], [px + 0.1, py], [px + 0.45, py - 0.55]]);
      else if (kind < 0.85) oval(ctx, kind < 0.78 ? '#f7e08a' : '#e9b8d8', px, py, 0.25, 0.22);
    }
  }

  function drawBarnBack(ctx) {
    var back = -DEEP * FLAT, x;
    ctx.fillStyle = '#7c2f26';
    ctx.beginPath();
    [[-WIDE, back], [-WIDE, back - 4.5], [0, back - 8.5], [WIDE, back - 4.5], [WIDE, back]].forEach(function (p) { ctx.lineTo(p[0], p[1]); });
    ctx.fill();
    for (x = -WIDE + 1; x < WIDE; x++) line(ctx, 'rgba(0,0,0,.2)', 0.08, [[x, back], [x, back - 8.5 + 4 * Math.abs(x) / WIDE]]);
    line(ctx, '#4b5563', 0.8, [[-WIDE - 0.8, back - 4.1], [0, back - 8.7], [WIDE + 0.8, back - 4.1]]);
    ctx.fillStyle = '#d9a84e';
    ctx.fillRect(-WIDE, back, 2 * WIDE, -back);
    for (x = 0; x < 90; x++) {
      var sx = (scatter(x, 1, 5) * 2 - 1) * (WIDE - 0.8), sy = back * scatter(x, 2, 5);
      line(ctx, x % 2 ? '#f0cb78' : '#b98a38', 0.1, [[sx, sy], [sx + 0.7, sy - 0.25 + 0.5 * scatter(x, 3, 5)]]);
    }
    [-1, 1].forEach(function (s) { line(ctx, '#97392d', 0.6, [[s * WIDE, back], [s * WIDE, 0]]); });
  }
  function drawBarnFront(ctx) {
    [-1, 1].forEach(function (s) {
      ctx.fillStyle = '#b5483a';
      ctx.fillRect(s > 0 ? DOOR : -WIDE - 0.3, -1.3, WIDE - DOOR + 0.3, 1.3);
      line(ctx, '#fff', 0.2, [[s * DOOR, -1.3], [s * (WIDE + 0.3), -1.3]]);
      line(ctx, '#fff', 0.35, [[s * DOOR, 0], [s * DOOR, -2.6]]);
    });
  }
  function drawLight(ctx) {
    var light = ctx.createLinearGradient(0, 0, 0, 9);
    light.addColorStop(0, 'rgba(255,214,110,.6)');
    light.addColorStop(1, 'rgba(255,214,110,0)');
    ctx.fillStyle = light;
    ctx.beginPath();
    [[-DOOR, 0], [DOOR, 0], [DOOR + 4, 9], [-DOOR - 4, 9]].forEach(function (p) { ctx.lineTo(p[0], p[1]); });
    ctx.fill();
  }

  // The last sun comes from the left, and then it gets dark.
  function drawDusk(ctx, view, part) {
    var dusk = ctx.createLinearGradient(view.left, 0, view.left + view.wide, 0);
    dusk.addColorStop(0, 'rgba(255,136,46,' + (0.32 - 0.14 * part).toFixed(3) + ')');
    dusk.addColorStop(1, 'rgba(52,30,104,' + (0.3 + 0.15 * part).toFixed(3) + ')');
    ctx.fillStyle = dusk;
    ctx.fillRect(view.left, view.top, view.wide, view.high);
  }

  // The fences as short pieces, so that a giraffe can stand before one piece and behind another.
  var FENCE_PIECES = [];
  FENCES.forEach(function (f) {
    [[f[0], f[1], 8], [f[1], f[2], 93]].forEach(function (part) {
      for (var k = 0; k < part[2]; k++) FENCE_PIECES.push([mix(part[0], part[1], k / part[2]), mix(part[0], part[1], (k + 1) / part[2])]);
    });
  });
  function drawFence(ctx, piece) {
    var ax = piece[0].x, ay = -FLAT * piece[0].y, bx = piece[1].x, by = -FLAT * piece[1].y;
    [0.55, 1.15].forEach(function (height) { line(ctx, '#e9dcc3', 0.2, [[ax, ay - height], [bx, by - height]]); });
    line(ctx, '#cbb893', 0.32, [[bx, by], [bx, by - 1.5]]);
  }

  // The meadow on a canvas. look moves the camera and the legs; draw shows the evening between two steps.
  function makeScene(parent) {
    var canvas = html(parent, 'canvas', 'giraffe-meadow'), ctx = canvas.getContext('2d'), camera = null, strides = [], sides = [], dogStride = 0, dogSide = 1;

    function aspect() { return canvas.clientWidth / canvas.clientHeight || 1.4; }

    // All that matters, with the barn. Animals far away from it are followed instead, and without the dog when he has left the giraffes.
    function wanted(evening) {
      var giraffes = evening.outside.map(function (giraffe) { return giraffe.place; }), animals = giraffes.concat(evening.dog);
      var all = frame(animals.concat(plus(evening.dog, evening.dogSpeed), evening.act.count > 1 ? evening.trail.slice(-TRAIL_SEEN).filter(Boolean) : [],
        point(-WIDE - 2, DEEP + 10), point(WIDE + 2, -4)), 38), together = frame(animals, 42), far = evening.act.count > 1 ? 95 : 65;
      if (!giraffes.length) return all;
      return blend(all, blend(together, frame(giraffes, 42), limit((together.wide - 80) / 30, 0, 1)), limit((all.wide - far) / 30, 0, 1));
    }
    // The part of the meadow, not smaller than least, that shows all these places.
    function frame(places, least) {
      var xs = places.map(function (p) { return p.x; }), ys = places.map(function (p) { return -FLAT * p.y; });
      var left = Math.min.apply(null, xs) - 3, right = Math.max.apply(null, xs) + 3, top = Math.min.apply(null, ys) - 7, bottom = Math.max.apply(null, ys) + 2.5;
      return { x: (left + right) / 2, y: (top + bottom) / 2, wide: Math.max(least, right - left, (bottom - top) * aspect()) };
    }
    function blend(a, b, part) { return { x: a.x + part * (b.x - a.x), y: a.y + part * (b.y - a.y), wide: a.wide + part * (b.wide - a.wide) }; }

    function look(evening, seconds) {
      var goal = wanted(evening), part = camera && seconds >= 0 ? 1 - Math.exp(-seconds / 0.7) : 1, key;
      if (!camera) camera = {};
      for (key in goal) camera[key] = part === 1 ? goal[key] : camera[key] + part * (goal[key] - camera[key]);
      if (seconds < 0) return;
      evening.giraffes.forEach(function (giraffe, i) {
        strides[i] = (strides[i] || i) + seconds * (giraffe.bedStep < 0 ? 2 + 1.7 * size(giraffe.speed) : 6);
        sides[i] = turned(sides[i], giraffe.look.x, seconds);
      });
      dogStride += seconds * (4 + 2.4 * size(evening.dogSpeed));
      dogSide = turned(dogSide, evening.dogSpeed.x / 4, seconds);
    }
    // From -1, to the left, to 1, to the right. Somebody who runs up or down keeps his side.
    function turned(now, direction, seconds) {
      if (now === undefined) return direction < 0 ? -1 : 1;
      if (Math.abs(direction) < 0.25) direction = now;
      return limit(now + Math.sign(direction) * 6 * seconds, -1, 1);
    }

    function figure(place, sideways, big, paint) {
      var wide = Math.abs(sideways) < 0.35 ? 0.35 * (sideways < 0 ? -1 : 1) : sideways;
      ctx.save();
      ctx.translate(place.x, -FLAT * place.y);
      ctx.scale(big * wide, big);
      paint();
      ctx.restore();
    }

    function drawTrail(trail, dog) {
      var from = Math.max(0, trail.length - 260), i;
      for (i = from + 1; i < trail.length; i++) if (trail[i] && trail[i - 1]) {
        var next = i === trail.length - 1 ? dog : trail[i];
        line(ctx, 'rgba(255,122,30,' + (0.25 + 0.7 * (i - from) / (trail.length - from)).toFixed(2) + ')', 0.45, [[trail[i - 1].x, -FLAT * trail[i - 1].y], [next.x, -FLAT * next.y]]);
      }
    }

    // An arrow at the rim of the picture to something that is outside of it.
    function drawSign(view, unitSize, place, name, colour) {
      var x = place.x - camera.x, y = -FLAT * place.y - camera.y, halfX = view.wide / 2 - 38 * unitSize, halfY = view.high / 2 - 34 * unitSize, part = Math.max(Math.abs(x) / halfX, Math.abs(y) / halfY);
      if (part < 1.2) return;
      ctx.save();
      ctx.translate(camera.x + x / part, camera.y + y / part);
      ctx.scale(unitSize, unitSize);
      ctx.fillStyle = colour;
      ctx.beginPath();
      ctx.arc(0, 0, 24, 0, 7);
      ctx.fill();
      ctx.save();
      ctx.rotate(Math.atan2(y, x));
      ctx.beginPath();
      [[22, -10], [35, 0], [22, 10]].forEach(function (p) { ctx.lineTo(p[0], p[1]); });
      ctx.fill();
      ctx.restore();
      ctx.fillStyle = '#fff';
      ctx.font = '700 15px system-ui,sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(name, 0, 5);
      ctx.restore();
    }

    function draw(evening, part, now) {
      var dense = window.devicePixelRatio || 1, width = Math.round(canvas.clientWidth * dense), height = Math.round(canvas.clientHeight * dense), scale, big, view, items = [], dog;
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      if (!width || !camera) return;
      scale = width / camera.wide;
      big = limit(8.5 * dense / scale, 1, 1.5);                             // on a small screen the animals are a little larger
      view = { wide: camera.wide, high: height / scale, left: camera.x - camera.wide / 2, top: camera.y - height / scale / 2 };
      function isSeen(p, margin) { return Math.abs(p.x - camera.x) < view.wide / 2 + margin && Math.abs(-FLAT * p.y - camera.y) < view.high / 2 + margin; }
      ctx.setTransform(scale, 0, 0, scale, -view.left * scale, -view.top * scale);
      ctx.lineJoin = ctx.lineCap = 'round';
      dog = mix(evening.dogBefore, evening.dog, part);
      drawGround(ctx, view);
      drawLight(ctx);
      drawTrail(evening.trail, dog);
      if (isSeen(point(0, DEEP / 2), 20)) {
        items.push({ y: DEEP, draw: function () { drawBarnBack(ctx); } });
        items.push({ y: 0, draw: function () { drawBarnFront(ctx); } });
      }
      FENCE_PIECES.forEach(function (piece) {
        if (isSeen(piece[0], 4)) items.push({ y: (piece[0].y + piece[1].y) / 2, draw: function () { drawFence(ctx, piece); } });
      });
      for (var tx = Math.floor((view.left - 6) / 18); tx * 18 < view.left + view.wide + 6; tx++) for (var ty = Math.floor(view.top / 18); ty * 18 < view.top + view.high + 25; ty++) {
        addTree(tx, ty);
      }
      function addTree(column, row) {
        var x = (column + scatter(column, row, 7)) * 18, y = (row + scatter(column, row, 8)) * 18, isBehind = y < 8 && Math.abs(x) > 17;
        if (isBehind || scatter(column, row, 9) < 0.3 && Math.hypot(x, y) > 75) items.push({ y: -y / FLAT, draw: function () { drawTree(ctx, x, y); } });
      }
      evening.giraffes.forEach(function (giraffe, i) {
        var place = mix(giraffe.before, giraffe.place, part), isInside = giraffe.bedStep >= 0, inBed = isInside ? (evening.step + part + RATE * now - giraffe.bedStep) / RATE : 0;
        if (isInside) place = mix(giraffe.place, giraffe.bed, limit(inBed / WALK_TO_BED, 0, 1));
        if (!isSeen(place, 9)) return;
        items.push({ y: place.y, draw: function () {
          if (!isInside) oval(ctx, 'rgba(24,34,40,.28)', place.x + 2 * big, -FLAT * place.y + 0.35, 2.7 * big, 0.55 * big, 0.12);
          figure(place, sides[i], big, function () {
            if (inBed >= WALK_TO_BED) drawSleeper(ctx); else drawGiraffe(ctx, strides[i], isInside || size(giraffe.speed) > 0.8);
          });
          if (evening.act.isFriend && !isInside && size(minus(place, dog)) < 6) {
            ctx.save();
            ctx.translate(place.x, -FLAT * place.y - 7 * big - 0.3 * Math.sin(strides[i] / 2));
            ctx.scale(1.5, 1.5);
            shape(ctx, HEART, '#ff5d7a', '#fff', 0.12);
            ctx.restore();
          }
        } });
      });
      items.push({ y: dog.y, draw: function () {
        ctx.beginPath();
        ctx.ellipse(dog.x, -FLAT * dog.y, 2 * big, 1.1 * big, 0, 0, 7);
        ctx.fillStyle = 'rgba(255,122,30,.3)';
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 0.18;
        ctx.stroke();
        figure(dog, dogSide, 1.2 * big, function () { drawDog(ctx, dogStride, size(evening.dogSpeed) > 0.8 && evening.outside.length > 0); });
      } });
      items.sort(function (a, b) { return b.y - a.y; }).forEach(function (item) { item.draw(); });
      drawDusk(ctx, view, limit(evening.step / RATE / 40, 0, 1));
      drawSign(view, dense / scale, point(0, 5), 'Barn', '#b5483a');
      drawSign(view, dense / scale, dog, 'Dog', '#b8560f');
    }

    return {
      canvas: canvas, look: look, draw: draw,
      reset: function (evening) { camera = null; strides = []; sides = []; dogSide = 1; look(evening, 0); },
      // The place on the meadow under a point of the screen.
      placeAt: function (clientX, clientY) {
        var box = canvas.getBoundingClientRect(), metres = camera.wide / box.width;
        return point(camera.x + (clientX - box.left - box.width / 2) * metres, -(camera.y + (clientY - box.top - box.height / 2) * metres) / FLAT);
      }
    };
  }

  // ---- the page -----------------------------------------------------------------------------------------------------

  function percent(part) { return Math.round(100 * part) + '\xa0%'; }

  function lessonText(evening, data, isHelped) {
    var act = evening.act, seconds = evening.step / RATE, time = examplePage.secondsText(seconds), inBed = act.count - evening.outside.length, isDone = !evening.outside.length;
    var isClearFailure = data.herd.all === 1 && data.friend.all === 0;
    var isFar = !isDone && size(evening.outside[0].place) > 45, moral = isClearFailure ? 'A skill that works every time can fail completely when one assumption is wrong: here, that giraffes fear the dog.' :
      'He practised only with giraffes that are afraid of him, and she is not.';
    if (act === ACTS[0]) {
      if (isDone) return 'All ' + act.count + ' are in bed after ' + time + '. He gets behind them, and they run away from him: home.';
      if (seconds >= act.long) return 'Time is up: ' + inBed + ' of ' + act.count + ' are in bed.';
      if (seconds > 30) return 'They are not all in bed yet. In the test he managed it on ' + percent(data.herd.all) + ' of the evenings.';
      return 'Watch his orange trail. Giraffes run away from him, so he has to get behind them to drive them home.';
    }
    if (act.walksHome) {
      if (isDone) return 'He just walked home, and she is in bed after ' + time + '. ' + moral;
      return seconds >= act.long ? 'Time is up, and she is not in bed.' : 'This time he does not herd at all. He just walks home, and she comes along.';
    }
    if (isDone) return isHelped ? 'She is in bed, with your help! In the test he managed it alone on ' + percent(data.friend.all) + ' of the evenings.' : 'She is in bed after ' + time + '.';
    if (seconds < 7) return 'The same dog, but this giraffe is not afraid of him. She likes him and follows him.';
    if (seconds >= act.long) return 'Time is up, and she is not in bed. ' + moral;
    if (isHelped && !isFar) return 'She comes to him wherever you put him. Put him into the barn quickly, again and again, and she follows him in.';
    if (!isClearFailure) return 'She tries to follow him wherever he runs. ' + (isFar ? moral : '');
    return isFar ? 'He runs behind her, and she follows him there. ' + moral : 'He tries to get behind her to drive her home. She follows him there.';
  }

  function noteTexts(data) {
    var seconds = examplePage.secondsText;
    return ['One giraffe that is afraid of him, from the same places: ' + percent(data.shy.all) + '.',
      'A simple rule, written by hand: ' + percent(data.rule.all) + ' with ' + HERD + ' giraffes, ' + percent(data.ruleFriend.all) + ' with the one that likes the dog.' +
      (data.rule.all && data.herd.all ? ' It needs ' + seconds(data.rule.time) + ' for the ' + HERD + ' on average, the network ' + seconds(data.herd.time) + '.' : '')];
  }

  function show(root, data) {
    var network = exampleNet.load(data.net), act = 0, isStory = true, isHelped = false, waiting = 0, rest = 0, dice, evening, scene, game, cards, number, unitName, clock, lesson, panel, count;

    function newDice() { dice = 1 + Math.floor(Math.random() * 0x7FFFFFFE); }
    function begin(n) {
      act = n;
      evening = newEvening(ACTS[act], dice);
      waiting = rest = 0;
      isHelped = false;
      scene.reset(evening);
    }
    function isDone() {
      return !evening.outside.length || evening.step >= RATE * (isStory && act === CHASE && !isHelped ? STORY_CHASE : ACTS[act].long);
    }
    function isLastAct() { return !isStory || act === ACTS.length - 1; }
    function isOver() { return isDone() && rest > WALK_TO_BED + 1 && isLastAct(); }
    // The three acts follow each other until the visitor chooses one.
    function advanceAll(seconds) {
      if (isDone()) {
        rest += seconds;
        waiting = 0;
        if (rest > REST && !isLastAct()) { if (act === 0) newDice(); begin(act + 1); }
      } else for (waiting += seconds * RATE; waiting >= 1 && !isDone(); waiting--) advance(evening, network);
      scene.look(evening, seconds);
    }
    function restart() {
      if (isStory) newDice();
      begin(isStory ? 0 : act);
    }
    function choose(n) {
      isStory = false;
      begin(n);
      game.draw();
    }
    function draw() {
      var isHerd = ACTS[act].count > 1, inBed = evening.giraffes.length - evening.outside.length;
      scene.draw(evening, isDone() ? 1 : waiting, rest);
      examplePage.press(cards.buttons, act);
      setText(number, isHerd ? inBed : evening.outside.length ? Math.round(size(evening.outside[0].place)) + ' m' : 'In bed');
      setText(unitName, isHerd ? 'of ' + HERD + ' in bed' : evening.outside.length ? 'from the barn door' : '');
      setText(clock, examplePage.secondsText(evening.step / RATE));
      setText(lesson, lessonText(evening, data, isHelped));
    }
    // On the meadow or, with a tap on the barn or its roof, in the barn.
    function putDog(place) {
      var isInBarn = Math.abs(place.x) < WIDE && place.y > 0 && place.y < DEEP + 10;
      if (isDone()) return;
      evening.dog = evening.dogBefore = isInBarn ? point(limit(place.x, -4, 4), limit(place.y, 3, 12)) : point(place.x, Math.min(-2, place.y));
      evening.dogSpeed = point(0, 0);
      evening.trail.push(null, evening.dog);
      isHelped = true;
      game.draw();
    }

    examplePage.heading(root, '40 giraffes. One small dog. Bedtime.', 'The dog is a small neural network. It ' + (data.herd.all < 0.5 ? 'tried to learn' : 'learned') + ' by trial and error to drive giraffes into the barn.');
    game = examplePage.endlessPlayer(root, { advance: advanceAll, draw: draw, isOver: isOver, restart: restart });
    html(html(root.querySelector('.page-bar'), 'div'), 'button', '', 'New evening').onclick = function () { newDice(); begin(act); game.draw(); };

    panel = examplePage.panel(game.panels, 'var(--orange)', 'The meadow', 'Tap the meadow or the barn to put the dog there.');
    scene = makeScene(panel);
    count = html(panel, 'p', 'giraffe-count');
    number = html(count, 'b');
    unitName = html(count, 'span');
    clock = html(count, 'span');
    lesson = examplePage.lesson(panel);

    panel = examplePage.panel(game.panels, 'var(--blue)', 'Choose an evening', 'In the test: evenings with everybody in bed, out of ' + data.evenings + '.');
    cards = examplePage.cards(panel, 'Choose an evening', [
      { name: '40 giraffes', rule: 'All of them are afraid of the dog.', colour: 'var(--orange)', result: percent(data.herd.all) },
      { name: 'One that likes the dog', rule: 'She follows him. Can you help?', colour: '#ff5d7a', result: percent(data.friend.all) },
      { name: 'The dog just walks home', rule: 'The same giraffe, but no network.', colour: 'var(--green)', result: percent(data.home.all) }], choose);
    noteTexts(data).forEach(function (text) { html(panel, 'p', 'giraffe-note', text); });
    examplePage.reference(root, ['The giraffes move by the rules of a scientific paper about dogs and sheep: Strömbom et al. (2014), ',
      ['Solving the shepherding problem', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC4191104'], '. The simple rule is the shepherd of the same paper, tuned for these giraffes.']);

    scene.canvas.setAttribute('role', 'img');
    scene.canvas.setAttribute('aria-label', 'A meadow with giraffes, a dog and a barn. The arrow keys move the dog.');
    scene.canvas.setAttribute('tabindex', 0);
    scene.canvas.addEventListener('click', function (event) { putDog(scene.placeAt(event.clientX, event.clientY)); });
    scene.canvas.addEventListener('mousedown', function (event) { event.preventDefault(); });   // no focus frame after a click
    scene.canvas.addEventListener('keydown', function (event) {
      var way = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, 8], ArrowDown: [0, -8] }[event.key];
      if (!way) return;
      event.preventDefault();
      putDog(plus(evening.dog, point(way[0], way[1])));
    });
    addEventListener('resize', function () { scene.look(evening, -1); draw(); });
    newDice();
    begin(0);
    game.draw();
  }

  return { show: show };
}());
