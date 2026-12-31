// Shows how a bicycle turns left without falling over: bicycleView.show(element, data) is the only entry.
// data is what BicycleCountersteer.lpr writes. The bicycle and its numbers are those of TBike in that program.
var bicycleView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;
  var RAD = Math.PI / 180, LEFT = 1, RIGHT = -1, QUARTER = 90 * RAD;     // angles are positive to the left
  var GRAVITY = 9.81, SPEED = 3, HEIGHT = 1, BASE = 1, AHEAD = 0.45, DT = 0.01;
  var FALLEN = 45 * RAD, BAR_LIMIT = 45 * RAD, HANDS = 60 * RAD, ARMS = 0.08, BUMPS = 0.08;
  var FACING = 15 * RAD, FACING_SECONDS = 1, GIVE_UP_SECONDS = 8;        // a turn is done after riding the new way for this time
  var SETTLE_SECONDS = 1.5;                                              // straight on before an order, as in the program
  var SLOWER = 6, SLOW_UNTIL = 0.65, SPEED_UP = 1.2;                     // times; seconds after the order; more speed per second
  var LYING_SECONDS = 2.2, FLAT = 78 * RAD;                              // seconds of the visitor
  var CLEAR_MOVE = 2 * RAD, CLEAR_LEAN = 0.5 * RAD, SHOWN_LEAN = 1.5 * RAD, TRACK_STEPS = 1400, TILE = 2, WHEEL = 0.33;  // metres
  var ORANGE = '#ff7a33', GREEN = '#14c9a4', WHITE = '#f8f9fa', STRAIGHT = 0, AWAY = 1, TOWARDS = 2;
  var TRACK_COLOURS = ['rgba(248,249,250,.5)', ORANGE, GREEN], FREE = 0, BLOCKED = 1;

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function mix(a, b, part) { return a + (b - a) * part; }
  function sideName(side) { return side > 0 ? 'left' : 'right'; }
  function gauss() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }

  // The bicycle of TBike with the network as its rider. heading counts from the way it had before the order: turn is the order, or 0.
  function makeBike(network, noise) {
    var bike = { heading: 0, lean: 0.02 * noise(), leanRate: 0.05 * noise(), bar: 0, barRate: 0, turn: 0, isBlocked: false, isDown: false };
    bike.toTurn = function () { return bike.turn - bike.heading; };
    bike.isFirstHalf = function () { return bike.turn !== 0 && Math.sign(bike.turn) * bike.heading < Math.abs(bike.turn) / 2; };
    bike.step = function () {
      var wish = network([bike.lean * 4, bike.leanRate * 2, bike.bar * 4, limit(bike.toTurn(), -1, 1)])[0];
      var side = Math.sign(bike.turn), bar, swing, curve;
      bike.barRate += DT / ARMS * (HANDS * wish - bike.barRate);
      bar = limit(bike.bar + DT * bike.barRate, -BAR_LIMIT, BAR_LIMIT);
      if (bike.isBlocked && bike.isFirstHalf()) bar = side * Math.max(side * bar, Math.min(side * bike.bar + DT * HANDS, 0));
      if ((bar - bike.bar) * bike.barRate <= 0) bike.barRate = 0;
      bike.leanRate += BUMPS * Math.sqrt(DT) * noise();
      swing = (Math.tan(bar) - Math.tan(bike.bar)) / DT;
      bike.bar = bar;
      curve = SPEED * Math.tan(bar) / BASE;
      bike.leanRate += DT * (GRAVITY * Math.sin(bike.lean) - Math.cos(bike.lean) * SPEED * (curve + AHEAD / BASE * swing)) / HEIGHT;
      bike.lean += DT * bike.leanRate;
      bike.heading += DT * curve;
      bike.isDown = Math.abs(bike.lean) > FALLEN;
    };
    // The new way becomes the way straight on.
    bike.straighten = function () {
      bike.heading -= bike.turn;
      bike.turn = 0;
    };
    return bike;
  }

  // The bicycle on the ground: places, the orders, slow motion, falls, and what happened in the last turn.
  function makeRide(network) {
    var ride = { x: 0, y: 0, way: 0, wheel: 0, track: [], last: null, now: null, before: null, setting: FREE }, bike, waiting = 0, facing = 0, straight = 0;

    function pose() {
      return { x: ride.x, y: ride.y, heading: ride.way + bike.heading, lean: bike.lean, bar: bike.bar, wheel: ride.wheel };
    }
    function begin() {
      bike = ride.bike = makeBike(network, gauss);
      ride.way = ride.now ? ride.now.heading : 0;
      ride.track = [];
      ride.turn = null;
      ride.lying = straight = 0;
      ride.before = ride.now = pose();
    }
    function move() {
      var isAway, side = Math.sign(bike.turn), front;
      bike.step();
      ride.x += DT * SPEED * Math.cos(ride.way + bike.heading);
      ride.y += DT * SPEED * Math.sin(ride.way + bike.heading);
      ride.wheel += DT * SPEED / WHEEL;
      ride.before = ride.now;
      ride.now = pose();
      isAway = bike.isFirstHalf() && side * bike.bar < 0;
      front = frontOf(ride.now);
      ride.track.push({ x: front[0], y: front[1], kind: bike.turn === 0 ? STRAIGHT : isAway ? AWAY : TOWARDS });
      if (ride.track.length > TRACK_STEPS) ride.track.shift();
      if (ride.turn) follow(ride.turn, isAway, side); else straight += DT;
    }
    function follow(turn, isAway, side) {
      turn.seconds += DT;
      if (!turn.first && Math.abs(bike.bar - turn.bar) > CLEAR_MOVE) turn.first = (bike.bar - turn.bar) * side < 0 ? AWAY : TOWARDS;
      // Remembered, so that a rider who wobbles does not switch the text back and forth.
      if (!turn.isTurningIn && turn.first === AWAY && side * bike.bar >= RAD) {
        turn.isTurningIn = true;
        turn.isLeaningIn = side * bike.lean > 0;
      }
      if (isAway) {
        turn.awaySeconds += DT;
        turn.away = Math.max(turn.away, -side * bike.bar);
      }
      facing = Math.abs(bike.toTurn()) < FACING ? facing + DT : 0;
      if (bike.isDown) { turn.result = 'fell'; turn.fellOut = side * bike.lean < 0; }
      else if (facing >= FACING_SECONDS) turn.result = 'done';
      else if (turn.seconds > GIVE_UP_SECONDS) turn.result = 'lost';
      if (!turn.result) return;
      ride.last = turn;
      if (bike.isDown) return;
      ride.way += bike.turn;
      bike.straighten();
      ride.turn = null;
      straight = 0;
    }
    // How many seconds of the bicycle pass in one second of the visitor.
    ride.pace = function () {
      return ride.turn ? limit(1 / SLOWER + SPEED_UP * (ride.turn.seconds - SLOW_UNTIL), 1 / SLOWER, 1) : 1;
    };
    ride.isReady = function () { return !ride.turn && !bike.isDown && straight >= SETTLE_SECONDS; };
    ride.order = function (side) {
      var front = frontOf(ride.now);
      bike.turn = side * QUARTER;
      bike.isBlocked = ride.setting === BLOCKED;
      facing = 0;
      ride.turn = { side: side, isBlocked: bike.isBlocked, seconds: 0, bar: bike.bar, first: 0, away: 0, awaySeconds: 0, lean: side * bike.lean, x: front[0], y: front[1], way: ride.way };
    };
    ride.advance = function (seconds) {
      if (bike.isDown) {
        ride.lying += seconds;
        if (ride.lying > LYING_SECONDS) begin();
        return;
      }
      for (waiting += seconds * ride.pace(); waiting >= DT && !bike.isDown; waiting -= DT) move();
    };
    // The pose between the last two steps, which slow motion needs; after a crash the bicycle drops to the ground.
    ride.pose = function () {
      var part = bike.isDown ? 1 : waiting / DT, shown = {}, key;
      for (key in ride.now) shown[key] = mix(ride.before[key], ride.now[key], part);
      if (bike.isDown) shown.lean = Math.sign(shown.lean) * Math.min(FLAT, Math.abs(shown.lean) + 3 * ride.lying * ride.lying);
      return shown;
    };
    begin();
    return ride;
  }

  function frontOf(pose) { return [pose.x + BASE * Math.cos(pose.heading), pose.y + BASE * Math.sin(pose.heading), 0]; }

  // A canvas that fills its box sharply. paint(context, width, height) gets sizes in pixels of the page.
  function makeCanvas(parent, className, label) {
    var canvas = html(parent, 'canvas', className), context = canvas.getContext('2d');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', label);
    return { canvas: canvas, paint: function (paint) {
      var box = canvas.getBoundingClientRect(), sharp = window.devicePixelRatio || 1;
      var width = Math.round(box.width * sharp), height = Math.round(box.height * sharp);
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      context.setTransform(sharp, 0, 0, sharp, 0, 0);
      context.lineCap = context.lineJoin = 'round';
      paint(context, box.width, box.height);
    } };
  }

  // A view is a function that turns a place [x, y, height] in metres into [x, y, pixels per metre], or null behind the camera.
  function viewFromBehind(pose, heading, width, height) {
    var DISTANCE = 3.7, EYE = 2.15, DOWN = 0.27, zoom = Math.min(1.55 * height, 1.3 * width), cos = Math.cos(heading), sin = Math.sin(heading);
    var x = pose.x + 0.5 * Math.cos(pose.heading), y = pose.y + 0.5 * Math.sin(pose.heading);
    function view(place) {
      var dx = place[0] - x, dy = place[1] - y, ahead = dx * cos + dy * sin + DISTANCE, up = place[2] - EYE;
      var depth = ahead * Math.cos(DOWN) - up * Math.sin(DOWN), scale = zoom / depth;
      return depth < 0.4 ? null : [width / 2 - scale * (dy * cos - dx * sin), height * 0.5 - scale * (ahead * Math.sin(DOWN) + up * Math.cos(DOWN)), scale];
    }
    view.horizon = height * 0.5 - zoom * Math.tan(DOWN);
    view.zoom = zoom;
    return view;
  }
  function viewFromAbove(x, y, heading, metres, width, height) {
    var scale = height / metres, cos = Math.cos(heading), sin = Math.sin(heading);
    return function (place) {
      var dx = place[0] - x, dy = place[1] - y;
      return [width / 2 - scale * (dy * cos - dx * sin), height / 2 - scale * (dx * cos + dy * sin), scale];
    };
  }

  function line(context, view, places, metres, colour) {
    var points = places.map(view);
    if (points.indexOf(null) >= 0) return;
    context.beginPath();
    points.forEach(function (point) { context.lineTo(point[0], point[1]); });
    context.lineWidth = Math.max(1, metres * points[0][2]);
    context.strokeStyle = colour;
    context.stroke();
  }
  function area(context, view, places, colour) {
    var points = places.map(view);
    if (points.indexOf(null) >= 0) return;
    context.beginPath();
    points.forEach(function (point) { context.lineTo(point[0], point[1]); });
    context.fillStyle = colour;
    context.fill();
  }

  // Every second tile of the square around x, y, paler with the distance.
  function drawTiles(context, view, x, y, reach) {
    var i, j, far, a, c;
    for (i = Math.floor((x - reach) / TILE); i * TILE < x + reach; i++) for (j = Math.floor((y - reach) / TILE); j * TILE < y + reach; j++) {
      a = i * TILE;
      c = j * TILE;
      far = Math.hypot(a - x, c - y) / reach;
      if ((i + j) % 2 === 0 && far < 1) {
        area(context, view, [[a, c, 0], [a + TILE, c, 0], [a + TILE, c + TILE, 0], [a, c + TILE, 0]], 'rgba(255,255,255,' + (0.09 * (1 - far)).toFixed(3) + ')');
      }
    }
  }

  // Sky, hills and trees that are so far away that only the heading moves them.
  function drawHorizon(context, view, heading, width, height) {
    var sky = context.createLinearGradient(0, 0, 0, view.horizon), n, x, angle, size;
    sky.addColorStop(0, '#8cc7e6');
    sky.addColorStop(1, '#f5ead0');
    context.fillStyle = sky;
    context.fillRect(0, 0, width, view.horizon + 1);
    context.fillStyle = '#8fb3a0';
    context.beginPath();
    context.moveTo(0, view.horizon + 1);
    for (x = 0; x <= width + 8; x += 8) {
      angle = heading + Math.atan((width / 2 - x) / view.zoom);
      context.lineTo(x, view.horizon - height * (0.035 + 0.018 * Math.sin(5 * angle) + 0.01 * Math.sin(13 * angle + 1)));
    }
    context.lineTo(width + 8, view.horizon + 1);
    context.fill();
    for (n = 0; n < 60; n++) {
      angle = n * Math.PI / 30 + 0.05 * Math.sin(n * 7) - heading;
      angle -= 2 * Math.PI * Math.round(angle / (2 * Math.PI));
      if (Math.abs(angle) > 0.9) continue;
      size = height * (0.02 + 0.009 * Math.sin(n * 5));
      context.fillStyle = n % 3 ? '#3f7a52' : '#559a69';
      context.beginPath();
      context.arc(width / 2 - view.zoom * Math.tan(angle), view.horizon - size * 0.8, size, 0, 7);
      context.fill();
    }
    context.fillStyle = '#56616c';
    context.fillRect(0, view.horizon, width, height);
  }

  // The way straight on from the place of the order, and the track of the front wheel.
  function drawTrack(context, view, ride) {
    var turn = ride.turn, track = ride.track, n, a, c;
    function onLine(metres) { return [turn.x + metres * Math.cos(turn.way), turn.y + metres * Math.sin(turn.way), 0]; }
    if (turn) for (n = 0; n < 24; n++) line(context, view, [onLine(n * 0.4), onLine(n * 0.4 + 0.2)], 0.025, 'rgba(255,255,255,.8)');
    for (n = 0; n + 1 < track.length; n += 3) {
      a = track[n];
      c = track[Math.min(n + 3, track.length - 1)];
      line(context, view, [[a.x, a.y, 0], [c.x, c.y, 0]], a.kind === STRAIGHT ? 0.04 : 0.065, TRACK_COLOURS[a.kind]);
    }
  }

  // The bicycle and the small robot on it, from the ground up, so that both views can paint one part over the other.
  function drawBicycle(context, view, pose, barColour) {
    var cos = Math.cos(pose.heading), sin = Math.sin(pose.heading), cosLean = Math.cos(pose.lean), sinLean = Math.sin(pose.lean);
    var cosBar = Math.cos(pose.bar), sinBar = Math.sin(pose.bar), n, angle, rear = [], front = [];
    // ahead of the rear wheel, to the left and up, in metres on an upright bicycle
    function part(ahead, left, up) {
      var side = left * cosLean + up * sinLean;
      return [pose.x + ahead * cos - side * sin, pose.y + ahead * sin + side * cos, Math.max(0, up * cosLean - left * sinLean)];
    }
    function steered(ahead, left, up) { return part(BASE + (ahead - BASE) * cosBar - left * sinBar, (ahead - BASE) * sinBar + left * cosBar, up); }
    function draw(places, metres, colour) { line(context, view, places, metres, colour); }

    area(context, view, [[0, -0.14], [0, 0.14], [1.1, 0.14], [1.1, -0.14]].map(function (corner) {
      var place = part(corner[0], 0, 0.5), side = corner[1];
      return [place[0] - side * sin, place[1] + side * cos, 0];
    }), 'rgba(0,0,0,.28)');
    for (n = 0; n <= 24; n++) {
      angle = n * Math.PI / 12;
      rear.push(part(WHEEL * Math.cos(angle), 0, WHEEL + WHEEL * Math.sin(angle)));
      front.push(steered(BASE + WHEEL * Math.cos(angle), 0, WHEEL + WHEEL * Math.sin(angle)));
    }
    draw(front, 0.06, '#15191d');
    for (n = 0; n < 3; n++) {
      angle = n * Math.PI / 3 - pose.wheel;
      draw([-1, 1].map(function (end) { return steered(BASE + end * 0.3 * Math.cos(angle), 0, WHEEL + end * 0.3 * Math.sin(angle)); }), 0.012, '#aeb8c0');
    }
    [-0.05, 0.05].forEach(function (side) { draw([steered(BASE, side, WHEEL), steered(0.97, side, 0.72)], 0.03, '#d5dbe0'); });
    draw([steered(0.97, 0, 0.7), steered(0.92, 0, 1.02)], 0.045, '#d5dbe0');
    draw([part(0.95, 0, 0.8), part(0.42, 0, 0.32), part(0.24, 0, 0.8), part(0.95, 0, 0.8)], 0.05, '#338ced');
    draw([part(0.42, 0, 0.32), part(0, 0, WHEEL), part(0.24, 0, 0.8)], 0.04, '#338ced');
    draw(rear, 0.065, '#15191d');
    draw([part(0.24, 0, 0.8), part(0.2, 0, 0.92)], 0.04, '#d5dbe0');
    draw([part(0.08, 0, 0.93), part(0.3, 0, 0.93)], 0.12, '#23292e');
    draw([steered(0.8, 0.42, 1.03), steered(0.92, 0.3, 1.05), steered(0.94, 0, 1.03), steered(0.92, -0.3, 1.05), steered(0.8, -0.42, 1.03)], 0.055, barColour);
    [1, -1].forEach(function (side) {
      draw([steered(0.8, side * 0.42, 1.03), steered(0.7, side * 0.44, 1.02)], 0.075, '#23292e');
      draw([part(0.2, side * 0.12, 1.2), part(0.42, side * 0.33, 1.08), steered(0.77, side * 0.43, 1.05)], 0.05, '#aeb8c0');
    });
    draw([part(0.18, -0.03, 1.03), part(0.18, 0.03, 1.03), part(0.2, 0.03, 1.2), part(0.2, -0.03, 1.2), part(0.18, -0.03, 1.03)], 0.2, '#eef1f3');
    draw([part(0.2, 0, 1.3), part(0.2, 0, 1.42)], 0.05, '#aeb8c0');
    draw([part(0.22, -0.06, 1.46), part(0.22, 0.06, 1.46)], 0.2, '#f6c850');
    draw([part(0.22, 0, 1.55), part(0.22, 0, 1.68)], 0.02, '#aeb8c0');
    draw([part(0.22, 0, 1.68), part(0.22, 0, 1.69)], 0.06, ORANGE);
  }

  // White until the handlebar leaves the middle, then orange away from the turn and green towards it.
  function barColour(ride, bar) {
    if (!ride.turn || Math.abs(bar) < RAD) return WHITE;
    return bar * ride.turn.side > 0 ? GREEN : ride.bike.isFirstHalf() ? ORANGE : WHITE;
  }

  function write(context, text, x, y, size, colour, align) {
    context.font = '700 ' + size + 'px system-ui, "Segoe UI", sans-serif';
    context.textAlign = align;
    context.lineWidth = size / 4;
    context.strokeStyle = 'rgba(33,37,41,.85)';
    context.strokeText(text, x, y);
    context.fillStyle = colour;
    context.fillText(text, x, y);
  }

  // What the handlebar and the bicycle do now, in the corner of the picture: [text, colour, size].
  function readout(ride, pose, wanted, isPlaying) {
    var turn = ride.turn, bar = pose.bar, lines;
    if (!isPlaying) return [['Press Play', WHITE, 1.3]];
    if (ride.bike.isDown) return [['It fell', WHITE, 1.5]];
    if (!turn) return wanted ? [['Next order: ' + sideName(wanted), WHITE, 1]] : [];
    lines = [['Order: ' + sideName(turn.side) + (wanted ? ', next: ' + sideName(wanted) : ''), WHITE, 1]];
    lines.push(['Handlebar: ' + (Math.abs(bar) < RAD ? 'straight' : sideName(bar)), barColour(ride, bar), 1.3]);
    lines.push(['Lean: ' + (Math.abs(pose.lean) < SHOWN_LEAN ? 'none' : sideName(pose.lean)), WHITE, 1.3]);
    return lines;
  }

  function drawRide(context, width, height, ride, pose, heading, wanted, isPlaying) {
    var view = viewFromBehind(pose, heading, width, height), size = Math.max(14, height / 19), y = 8;
    drawHorizon(context, view, heading, width, height);
    drawTiles(context, view, pose.x, pose.y, 24);
    drawTrack(context, view, ride);
    drawBicycle(context, view, pose, barColour(ride, pose.bar));
    readout(ride, pose, wanted, isPlaying).forEach(function (line) {
      y += 1.25 * size * line[2];
      write(context, line[0], 12, y, size * line[2], line[1], 'left');
    });
    if (isPlaying && ride.pace() < 0.9 && !ride.bike.isDown) write(context, 'slow motion', width - 12, size + 8, size * 0.8, WHITE, 'right');
  }

  // out: 0 close to the bicycle, 1 so far away that the whole turn is visible.
  function drawMap(context, width, height, ride, pose, heading, out) {
    var x = pose.x + 0.65 * Math.cos(pose.heading), y = pose.y + 0.65 * Math.sin(pose.heading), turn = ride.turn, view, front, colour, tip;
    if (turn) { x = mix(x, (x + turn.x) / 2, out); y = mix(y, (y + turn.y) / 2, out); }
    view = viewFromAbove(x, y, heading, mix(2.3, 9, out), width, height);
    context.fillStyle = '#56616c';
    context.fillRect(0, 0, width, height);
    drawTiles(context, view, x, y, 14);
    drawTrack(context, view, ride);
    front = frontOf(pose);
    function ray(angle, metres) { return [front[0] + metres * Math.cos(pose.heading + angle), front[1] + metres * Math.sin(pose.heading + angle), 0]; }
    function wedge(from, to, metres, colour) {
      var places = [front], n;
      for (n = 0; n <= 8; n++) places.push(ray(mix(from, to, n / 8), metres));
      area(context, view, places, colour);
    }
    colour = barColour(ride, pose.bar);
    context.globalAlpha = 1 - out;
    if (turn && turn.isBlocked && ride.bike.isFirstHalf()) {
      wedge(0, -turn.side * BAR_LIMIT, 0.6, 'rgba(231,60,60,.55)');
      tip = view(ray(-turn.side * 0.7, 0.75));
      write(context, 'blocked', tip[0], tip[1], 15, WHITE, turn.side > 0 ? 'left' : 'right');
    }
    wedge(0, pose.bar, 0.7, colour);
    context.globalAlpha = 1;
    drawBicycle(context, view, pose, colour);
    context.globalAlpha = 1 - out;
    if (turn && Math.abs(pose.bar) >= RAD) {
      tip = view(ray(pose.bar, 0.55));
      write(context, Math.round(Math.abs(pose.bar) / RAD) + '° ' + sideName(pose.bar), tip[0] + (pose.bar > 0 ? -16 : 16), tip[1], 20, colour, pose.bar > 0 ? 'right' : 'left');
    }
    context.globalAlpha = 1;
  }

  // What happens in this turn and why, chosen from the ride.
  function storyText(ride, wanted) {
    var turn = ride.turn || ride.last, side, other, isAwayFirst;
    if (!turn || (!ride.turn && wanted)) return wanted ? 'Watch the handlebar.' : 'It rides straight on. Which way will the handlebar go first?';
    side = sideName(turn.side);
    other = sideName(-turn.side);
    isAwayFirst = !turn.isBlocked && turn.first === AWAY && turn.away >= CLEAR_MOVE;
    if (!turn.result) {
      if (turn.isBlocked) return 'The order is ' + side + ', but the handlebar cannot go ' + other + ' first.';
      if (!isAwayFirst) return 'The order is ' + side + '. Watch the handlebar.';
      if (!turn.isTurningIn) return 'The order is ' + side + ', but the handlebar goes ' + other + ' first. That tips the bicycle to the ' + side + '.';
      return turn.isLeaningIn ? 'Now the bicycle leans ' + side + ', and the handlebar can go ' + side + '.' : 'Now the handlebar goes ' + side + '.';
    }
    if (turn.isBlocked) {
      if (turn.result === 'done') return turn.lean > CLEAR_LEAN ? 'It got round: the bicycle already leaned a little to the ' + side + ' when the order came.' : 'It got round this time, without the first move.';
      if (turn.result === 'fell' && !turn.fellOut) return 'It fell over to the ' + side + ', to the inside of the turn. The first move was blocked.';
      return (turn.result === 'fell' ? 'It fell over to the ' + other : 'It did not get round') + '. The handlebar could not go ' + other + ' first, so it could not tip the bicycle to the ' + side + '.';
    }
    if (turn.result !== 'done') return turn.result === 'fell' ? 'It fell. That happens to this rider too.' : 'It did not get round this time.';
    if (!isAwayFirst) return 'It turned ' + side + '. This time it did not clearly steer ' + other + ' first.';
    return 'To turn ' + side + ', it steered ' + other + ' first: by ' + Math.round(turn.away / RAD) + '° for ' + turn.awaySeconds.toFixed(1) + ' s. That tipped the bicycle to the ' + side + ', so it could turn ' + side + ' without falling.';
  }

  function show(root, data) {
    var ride = makeRide(exampleNet.load(data.net)), wanted = 0, eye = 0, up = 0, out = 0, isSeen = [false, false];
    var game, left, right, scene, map, orderBox, orders, story, go, question, lesson, choice, note;

    // An order during a turn waits; the same order once more is an impatient press and changes nothing.
    function order(side) {
      var turn = ride.turn;
      wanted = turn && turn.side === side && turn.isBlocked === (ride.setting === BLOCKED) ? 0 : side;
      if (game.isPlaying()) game.draw(); else game.play();
    }
    function choose(setting) {
      ride.setting = setting;
      order(LEFT);
    }
    // The next step of the story: block the first move once the bicycle got round, and free the handlebar when that failed.
    function nextSetting() { return ride.last && ride.last.result === 'done' ? BLOCKED : FREE; }
    function goText() {
      var last = ride.last, next = nextSetting();
      if ((ride.turn || wanted) && ride.setting === next) return 'Watch the handlebar …';
      if (!last) return '◀ Turn left';
      if (next === BLOCKED) return last.isBlocked ? 'Once more with the first move blocked' : 'Next: block the first move';
      return last.isBlocked ? 'Again with a free handlebar' : '◀ Turn left once more';
    }
    function advance(seconds) {
      var pace = ride.pace(), far = ride.turn && ride.turn.seconds > SLOW_UNTIL ? 1 : 0;
      if (wanted && ride.isReady()) {
        ride.order(wanted);
        wanted = 0;
      }
      ride.advance(seconds);
      eye += (ride.now.heading - eye) * Math.min(1, 2.5 * seconds * pace);
      if (!ride.turn) up += (ride.way - up) * Math.min(1, 4 * seconds);
      out += (far - out) * Math.min(1, 3 * seconds);
    }
    function draw() {
      var pose = ride.pose(), isPlaying = game.isPlaying(), side = ride.turn ? ride.turn.side : wanted, isAllSeen;
      if (ride.last) isSeen[+ride.last.isBlocked] = true;
      isAllSeen = isSeen[FREE] && isSeen[BLOCKED];
      scene.paint(function (context, width, height) { drawRide(context, width, height, ride, pose, eye, wanted, isPlaying); });
      map.paint(function (context, width, height) { drawMap(context, width, height, ride, pose, up, out); });
      orderBox.hidden = question.hidden = !ride.last;
      examplePage.press(orders, side === LEFT ? 0 : side === RIGHT ? 1 : -1);
      examplePage.press(choice.buttons, ride.setting);
      choice.results.forEach(function (result, n) { setText(result, isSeen[n] ? data.done[n] + ' completed' : '?'); });
      setText(story, storyText(ride, wanted));
      setText(go, goText());
      setText(lesson, isAllSeen ? data.conclusion : isSeen[FREE] ? 'Now block the first move. Does the bicycle still get round?' : 'Now watch a turn with the free handlebar.');
      note.hidden = !isAllSeen;
    }

    examplePage.heading(root, 'How does a bicycle turn left without falling over?', data.problem,
      'A small neural network moves the handlebar. It practised by trial and error, and nobody told it how to turn.');
    game = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    game.panels.classList.add('bicycle-panels');
    orderBox = html(root.querySelector('.page-bar'), 'div', 'bicycle-orders');
    orders = examplePage.buttons(orderBox, 'Order a turn, also with the arrow keys:', ['◀ Left', 'Right ▶'], function (n) { order(n === 0 ? LEFT : RIGHT); });
    left = html(game.panels, 'section', 'page-panel');
    scene = makeCanvas(left, 'bicycle-ride', 'A robot on a bicycle, seen from behind');
    story = examplePage.lesson(left);
    go = html(left, 'button', 'bicycle-go');
    go.onclick = function () { choose(nextSetting()); };
    right = examplePage.panel(game.panels, 'var(--soft)', 'The same moment from above', 'Orange: the handlebar points away from the turn. Green: into it.');
    map = makeCanvas(right, 'bicycle-map', 'The bicycle and its track, seen from above');
    question = html(right, 'div', '');
    html(question, 'h2', '', 'Is the first move needed?');
    html(question, 'p', 'page-rule', data.tests + ' test turns each. Completed: still up, riding the ordered way.');
    choice = examplePage.cards(question, 'The handlebar', [
      { name: 'Free handlebar', rule: 'It can always point both ways.', colour: 'var(--blue)' },
      { name: 'First move blocked', rule: 'At first it cannot point away from the turn.', colour: '#e73c3c' }
    ], choose);
    lesson = examplePage.lesson(question);
    note = html(question, 'p', 'bicycle-note', 'With the free handlebar, ' + data.away + ' of the ' + data.tests + ' test turns began with a move away from the turn. The network practised for ' +
      data.rounds + ' rounds: each time it got ' + data.copies + ' copies with small changes, and the best one went on. Points were given for staying up, facing the ordered way and steering gently.');
    examplePage.reference(root, ['The bicycle follows the model of Åström, Klein and Lennartsson (2005), ',
      ['Bicycle dynamics and control', 'https://doi.org/10.1109/MCS.2005.1499389'], '. More about the first move: Fajans (2000), ',
      ['Steering in bicycles and motorcycles', 'https://doi.org/10.1119/1.19504'], '.']);

    document.addEventListener('keydown', function (event) {
      var side = { ArrowLeft: LEFT, ArrowRight: RIGHT }[event.key];
      if (!side || event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      if (!event.repeat) order(side);
    });
    window.addEventListener('resize', draw);
    game.draw();
  }

  return { show: show };
}());
