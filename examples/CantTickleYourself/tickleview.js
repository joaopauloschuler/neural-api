// Shows a hippo whose belly is stroked: tickleView.show(element, data) is the only entry.
// data is what CantTickleYourself.lpr writes. makeHand and makeBody are its THand and TBody, without the learning.
var tickleView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var OWN = 0, MONKEY = 1, ROBOT = 2, VISITOR = 3;                              // who strokes the belly; the first three like TWho
  var COLOURS = ['#2fbf9b', '#d99a4e', '#9fb4c7', '#ffd23e'];

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function mix(from, to, part) { return from + (to - from) * part; }
  function smooth(part) { part = limit(part, 0, 1); return part * part * (3 - 2 * part); }

  // ---- the hands and the body, tick by tick

  function noTouch() { return { x: 0, y: 0, press: 0 }; }

  // A hand that strokes and pats for some seconds and then rests. random() is a number from 0 to 1.
  function makeHand(tick, random) {
    var hand = { now: noTouch(), step: step }, from = noTouch(), goal = noTouch(), at = 0, long = 0, stay = 0.5, bout = 0, isLifting = true;

    function next() {
      var r, a;
      from = Object.assign({}, hand.now);
      at = 0;
      if (bout < 0) { goal = Object.assign({}, hand.now, { press: 0 }); long = 0.3; stay = 0.5 + 1.5 * random(); bout = 0; isLifting = true; return; }
      if (bout === 0) bout = 2 + 4 * random();
      do {
        r = 0.85 * Math.sqrt(random());
        a = 2 * Math.PI * random();
        goal = { x: r * Math.cos(a), y: r * Math.sin(a) };
        r = Math.hypot(goal.x - hand.now.x, goal.y - hand.now.y);
      } while (r <= 0.35);
      goal.press = 0.7 + 0.3 * random();
      long = 0.2 + 0.2 * r;
      stay = 0.12 * random();
      isLifting = hand.now.press === 0 || random() < 0.35;
    }
    function step(isBusy) {
      var now = hand.now, k, s;
      if (!isBusy) {
        from = Object.assign({}, now);
        now.press = Math.max(0, now.press - tick / 0.15);
        goal = { x: now.x, y: now.y, press: 0 };
        at = 0; long = 0; stay = 0.3; bout = 0;
        return;
      }
      at += tick;
      if (bout > 0) bout -= tick;
      if (at > long + stay) next();
      if (long <= 0) return;
      k = limit(at / long, 0, 1);
      s = k * k * k * (10 + k * (6 * k - 15));
      now.x = mix(from.x, goal.x, s);
      now.y = mix(from.y, goal.y, s);
      if (!isLifting) now.press = mix(from.press, goal.press, s);
      else if (goal.press === 0) now.press = from.press * (1 - s);
      else now.press = Math.max(from.press * Math.max(0, 1 - 3 * k), goal.press * limit((k - 0.7) / 0.3, 0, 1));
    }
    return hand;
  }

  // The hand of the visitor: it follows goal, not faster than the other hands, while isDown.
  function makeVisitor(tick) {
    var hand = { now: noTouch(), goal: { x: 0, y: 0 }, isDown: false, step: function () {
      var now = hand.now, x = hand.goal.x - now.x, y = hand.goal.y - now.y, part = now.press ? Math.min(1, 8 * tick / (Math.hypot(x, y) || 1)) : 1;
      now.x += x * part;
      now.y += y * part;
      now.press = limit(now.press + (hand.isDown ? 1 : -1) * tick / 0.15, 0, 0.85);
    } };
    return hand;
  }

  // step(who, network) is one tick: the guess, and the touch that it is about. visitor: the hand of the visitor
  function makeBody(data, random, visitor) {
    var body = { own: makeHand(data.tick, random), other: makeHand(data.tick, random), touch: noTouch(), guess: new Float32Array(data.cells.length), wrong: 0, strong: 0, step: step };
    var commands = [], skins = [], inputs = new Float32Array(3 * data.memory + data.felt * data.cells.length), n;
    for (n = 0; n < data.memory; n++) commands.push(noTouch());                 // the newest first
    for (n = 0; n < data.wayOut + data.wayIn + data.felt; n++) skins.push(new Float32Array(data.cells.length));

    function step(who, network) {
      var at = 0, skin = new Float32Array(data.cells.length);
      body.own.step(who === OWN || who === ROBOT);
      body.other.step(who === MONKEY);
      visitor.step();
      commands.unshift(Object.assign({}, body.own.now));
      commands.pop();
      commands.forEach(function (command) { inputs[at++] = command.x * command.press; inputs[at++] = command.y * command.press; inputs[at++] = command.press; });
      for (n = 0; n < data.felt; n++) { inputs.set(skins[data.wayOut + data.wayIn - 1 + n], at); at += data.cells.length; }
      body.guess.set(network(inputs));
      body.touch = Object.assign({}, [body.own.now, body.other.now, commands[data.late], visitor.now][who]);
      body.wrong = 0;
      body.strong = 0;
      data.cells.forEach(function (cell, k) {
        skin[k] = body.touch.press * Math.exp(-(Math.pow(cell[0] - body.touch.x, 2) + Math.pow(cell[1] - body.touch.y, 2)) / (2 * data.width * data.width));
        body.wrong += Math.pow(body.guess[k] - skin[k], 2);
        body.strong += skin[k] * skin[k];
      });
      if (body.strong < 0.01) body.wrong = 0;
      skins.unshift(skin);
      skins.pop();
    }
    return body;
  }

  // ---- the picture

  var WIDTH = 640, HEIGHT = 420, BELLY = { x: 320, y: 268, size: 94 }, EDGE = 1.08, PAD = { x: 508, y: 342, size: 34 };
  var DARK = '#2b2740', SKIN = '#9a92cf', SHADE = '#7f77b8', MUZZLE = '#b9b2e4', PINK = '#fbdbe2';

  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function ellipse(parent, x, y, rx, ry, fill) { return svg(parent, 'ellipse', { cx: x, cy: y, rx: rx, ry: ry, fill: fill }); }
  function box(parent, x, y, width, height, fill, round) { return svg(parent, 'rect', { x: x, y: y, width: width, height: height, fill: fill, rx: round || 0 }); }
  function show(element, isVisible) { element.setAttribute('visibility', isVisible ? 'inherit' : 'hidden'); }
  function move(element, x, y, more) { element.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function both(parent, draw) { draw(parent); draw(svg(parent, 'g', { transform: 'scale(-1 1)' })); }
  // Where a touch is in the picture, on the belly or on the pad
  function placeOf(touch, disc) { return { x: disc.x + touch.x * disc.size, y: disc.y + touch.y * disc.size }; }

  function drawMeadow(parent) {
    var x;
    box(parent, 0, 0, WIDTH, HEIGHT, '#a9dcf5');
    ellipse(parent, 92, 62, 30, 30, '#ffe27a');
    [[205, 48, 1], [470, 40, 1.2]].forEach(function (cloud) {
      var puff = svg(parent, 'g', { transform: 'translate(' + cloud[0] + ' ' + cloud[1] + ') scale(' + cloud[2] + ')' });
      ellipse(puff, -22, 4, 22, 11, '#fff'); ellipse(puff, 0, -4, 22, 16, '#fff'); ellipse(puff, 24, 4, 24, 11, '#fff');
    });
    ellipse(parent, 120, 300, 250, 110, '#93cf7d');
    ellipse(parent, 540, 310, 270, 120, '#84c56f');
    box(parent, 0, 300, WIDTH, 120, '#74b761');
    for (x = 12; x < WIDTH; x += 37) line(parent, 'M' + x + ' ' + (318 + (x * 7) % 90) + 'l-3 -9m3 9l4 -8', '#5c9f4c', 2.5);
    [[34, 398], [142, 405], [250, 412], [596, 402], [448, 408]].forEach(function (flower, k) {
      ellipse(parent, flower[0], flower[1], 7, 7, k % 2 ? '#fff' : '#ffb3c7');
      ellipse(parent, flower[0], flower[1], 2.8, 2.8, '#ffc93c');
    });
    ellipse(parent, 320, 392, 190, 18, 'rgba(0,0,0,.18)');
  }

  // Returns draw(from, to, bend): an arm with a round hand
  function makeArm(parent, colour, handColour, edgeColour, width, handSize) {
    var edge = line(parent, '', edgeColour, width + 5), hand = svg(parent, 'circle', { r: handSize, fill: handColour, stroke: edgeColour, 'stroke-width': 2.5 }), limb = line(parent, '', colour, width);
    return function (from, to, bend) {
      var length = Math.hypot(to.x - from.x, to.y - from.y) || 1, x = (from.x + to.x) / 2 - (to.y - from.y) / length * bend, y = (from.y + to.y) / 2 + (to.x - from.x) / length * bend;
      [edge, limb].forEach(function (part) { part.setAttribute('d', 'M' + from.x + ' ' + from.y + 'Q' + x.toFixed(1) + ' ' + y.toFixed(1) + ' ' + to.x.toFixed(1) + ' ' + to.y.toFixed(1)); });
      hand.setAttribute('cx', to.x.toFixed(1));
      hand.setAttribute('cy', to.y.toFixed(1));
    };
  }

  // draw(tip, hand) puts the soft end at tip and turns the other end to the hand
  function makeFeather(parent, colour) {
    var feather = svg(parent, 'g', {});
    path(feather, 'M0 0C-17 6 -20 26 -13 44Q-8 52 0 56Q8 52 13 44C20 26 17 6 0 0Z', colour, { stroke: DARK, 'stroke-width': 1.5, 'stroke-opacity': 0.5 });
    line(feather, 'M0 10V74M0 24L-10 17M0 24L10 17M0 36L-12 28M0 36L12 28M0 47L-9 41M0 47L9 41', '#fff', 1.8);
    return { element: feather, draw: function (tip, hand) {
      move(feather, tip.x, tip.y, ' rotate(' + (Math.atan2(hand.y - tip.y, hand.x - tip.x) * 180 / Math.PI - 90).toFixed(1) + ')');
    } };
  }

  function makeEyes(parent, x, y, size) {
    var pupils = [-x, x].map(function (at) {
      ellipse(parent, at, y, size, size, '#fff');
      return { at: at, dot: ellipse(parent, at, y, size * 0.55, size * 0.55, DARK) };
    });
    return function (look) {
      pupils.forEach(function (pupil) {
        pupil.dot.setAttribute('cx', (pupil.at + size * 0.42 * look[0]).toFixed(2));
        pupil.dot.setAttribute('cy', (y + size * 0.42 * look[1]).toFixed(2));
      });
    };
  }

  // The body behind the belly, then the feet and the head. Returns draw(view): clock, laugh from 0 to 1, look, bored from 0 to 1, yawn from 0 to 1
  function makeHippo(parent) {
    var body = svg(parent, 'g', {}), feet, head, open, lids, closed, cheeks, mouth, tongue, teeth, tears, eyes;
    ellipse(body, 0, 0, 158, 134, SKIN);
    line(body, 'M-126 -62Q-168 -10 -138 34', SKIN, 44);
    ellipse(body, 0, 0, 120, 114, PINK);
    feet = [-1, 1].map(function (side) {
      var foot = svg(parent, 'g', {}), n;
      ellipse(foot, 0, 0, 40, 36, SKIN);
      ellipse(foot, 0, 7, 21, 17, '#f6b6c6');
      foot.toes = [];
      for (n = -1; n <= 1; n++) foot.toes.push(ellipse(foot, n * 20, -19 + 4 * Math.abs(n), 9, 8, '#f6b6c6'));
      foot.side = side;
      return foot;
    });
    head = svg(parent, 'g', {});
    both(head, function (side) {
      ellipse(side, 50, -62, 17, 18, SKIN);
      ellipse(side, 51, -60, 9, 10, '#f6b6c6');
    });
    ellipse(head, 0, -18, 66, 56, SKIN);
    open = svg(head, 'g', {});
    eyes = makeEyes(open, 23, -34, 13);
    lids = [-23, 23].map(function (x) { return path(open, '', SHADE, { transform: 'translate(' + x + ' -34)' }); });
    closed = line(head, 'M-35 -29Q-23 -45 -11 -29M11 -29Q23 -45 35 -29', DARK, 5);
    ellipse(head, 0, 26, 82, 42, MUZZLE);
    both(head, function (side) { ellipse(side, 26, 2, 7, 5, SHADE); });
    cheeks = svg(head, 'g', {});
    ellipse(cheeks, -66, 14, 15, 10, '#ff8fa8');
    ellipse(cheeks, 66, 14, 15, 10, '#ff8fa8');
    mouth = path(head, '', '#8e2f4b', { stroke: DARK, 'stroke-width': 4, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' });
    tongue = ellipse(head, 0, 0, 20, 10, '#ff8fa8');
    teeth = [-24, 14].map(function (x) { return box(head, x, 24, 11, 12, '#fff', 3); });
    tears = [-1, 1].map(function () { return path(head, 'M0 -9Q8 3 0 7Q-8 3 0 -9Z', '#4aa8ee'); });
    return function (view) {
      var laugh = view.laugh, shake = Math.sin(view.clock * 24) * laugh, isLaughing = laugh > 0.3, isYawning = view.yawn > 0;
      var wide = isYawning ? 19 : mix(26, 58, laugh), high = isYawning ? 42 * view.yawn : limit((laugh - 0.12) * 1.6, 0, 1) * (30 + 14 * Math.abs(Math.sin(view.clock * 12))), top = 24, smile = isYawning ? 0 : mix(-1, 8, limit(laugh * 4, 0, 1));
      move(body, BELLY.x, BELLY.y + 1.5 * shake, ' scale(' + (1 + 0.012 * shake + 0.008 * Math.sin(view.clock * 1.8)).toFixed(4) + ')');
      feet.forEach(function (foot) {
        var wriggle = Math.sin(view.clock * 17 + foot.side) * 26 * laugh;
        move(foot, BELLY.x + foot.side * 118, 372 - 12 * laugh * Math.abs(Math.sin(view.clock * 13 + 2 * foot.side)), ' rotate(' + (foot.side * 14 + wriggle).toFixed(1) + ')');
        foot.toes.forEach(function (toe, k) { toe.setAttribute('cy', (-19 + 4 * Math.abs(k - 1) - 5 * laugh * Math.sin(view.clock * 25 + 2 * k)).toFixed(1)); });
      });
      move(head, BELLY.x + 3 * shake, 102 + 4 * Math.sin(view.clock * 12) * laugh + 5 * view.bored, ' rotate(' + (8 * laugh * Math.sin(view.clock * 5) + 4 * view.bored * Math.sin(view.clock * 0.7)).toFixed(2) + ')');
      eyes(view.look);
      show(open, !isLaughing);
      show(closed, isLaughing);
      lids.forEach(function (lid) {
        var edge = view.blinks || isYawning ? 12.5 : mix(-9, 2, view.bored), half = Math.sqrt(13.6 * 13.6 - edge * edge).toFixed(1);
        lid.setAttribute('d', 'M-' + half + ' ' + edge.toFixed(1) + 'A13.6 13.6 0 ' + +(edge > 0) + ' 1 ' + half + ' ' + edge.toFixed(1) + 'Z');
      });
      cheeks.setAttribute('opacity', limit(laugh * 1.6, 0, 0.9).toFixed(2));
      mouth.setAttribute('d', 'M' + -wide.toFixed(1) + ' ' + (top - smile / 2).toFixed(1) + 'Q0 ' + (top + smile).toFixed(1) + ' ' + wide.toFixed(1) + ' ' + (top - smile / 2).toFixed(1) + (high > 1 ? 'C' + wide.toFixed(1) + ' ' + (top + high * 1.25).toFixed(1) + ' ' + -wide.toFixed(1) + ' ' + (top + high * 1.25).toFixed(1) + ' ' + -wide.toFixed(1) + ' ' + (top - smile / 2).toFixed(1) + 'Z' : ''));
      mouth.setAttribute('fill', high > 1 ? '#8e2f4b' : 'none');
      show(tongue, high > 16 && !isYawning);
      tongue.setAttribute('cy', (top + high * 0.72).toFixed(1));
      tongue.setAttribute('rx', (wide * 0.42).toFixed(1));
      teeth.forEach(function (tooth) { show(tooth, high > 12 && !isYawning); });
      tears.forEach(function (tear, k) {
        var fall = (view.clock * 1.4 + k * 0.5) % 1;
        show(tear, laugh > 0.55);
        move(tear, (k ? 1 : -1) * (44 + 34 * fall), -28 + 60 * fall * fall, ' scale(' + (0.6 + 0.6 * laugh).toFixed(2) + ')');
      });
    };
  }

  function makeMonkey(parent) {
    var monkey = svg(parent, 'g', { transform: 'translate(578 236)' }), eyes, head;
    box(monkey, -36, 78, 66, 46, '#8a5a35', 6);
    ellipse(monkey, -3, 78, 33, 9, '#c98f5c');
    line(monkey, 'M18 66C52 70 54 34 40 30C30 28 30 42 40 42', '#7a4a2b', 7);
    ellipse(monkey, -3, 40, 27, 36, '#7a4a2b');
    ellipse(monkey, -6, 44, 16, 24, '#e8b98a');
    ellipse(monkey, -20, 76, 14, 7, '#e8b98a'); ellipse(monkey, 12, 76, 14, 7, '#e8b98a');
    head = svg(monkey, 'g', {});
    both(head, function (side) { ellipse(side, 31, -20, 11, 12, '#7a4a2b'); ellipse(side, 31, -20, 6, 7, '#e8b98a'); });
    ellipse(head, 0, -22, 31, 30, '#7a4a2b');
    ellipse(head, -9, -24, 13, 14, '#e8b98a'); ellipse(head, 9, -24, 13, 14, '#e8b98a'); ellipse(head, 0, -9, 21, 14, '#e8b98a');
    eyes = makeEyes(head, 9, -25, 6.5);
    path(head, 'M-11 -8Q0 8 11 -8Z', '#8e2f4b', { stroke: DARK, 'stroke-width': 2, 'stroke-linejoin': 'round' });
    return function (clock, isActive) {
      move(head, -3, 0, ' rotate(' + ((isActive ? 7 : 2) * Math.sin(clock * (isActive ? 6 : 1.4))).toFixed(1) + ')');
      eyes([-0.9, 0.3]);
    };
  }

  function makeRobot(parent) {
    var robot = svg(parent, 'g', { transform: 'translate(66 252)' }), lamp, eyes;
    path(parent, 'M66 362C130 418 420 424 508 372', 'none', { stroke: '#3a4654', 'stroke-width': 5 });      // the cable to the pad
    box(robot, -26, 62, 16, 46, '#7a8c9c', 5); box(robot, 10, 62, 16, 46, '#7a8c9c', 5);
    box(robot, -36, 102, 32, 13, '#53616e', 6); box(robot, 4, 102, 32, 13, '#53616e', 6);
    box(robot, -38, -10, 76, 78, '#c3d1dd', 12);
    box(robot, -24, 6, 48, 28, '#53616e', 6);
    line(robot, 'M-18 20h9l5 -9l8 17l5 -8h9', '#7df0c2', 3);
    line(robot, 'M0 -72V-92', '#7a8c9c', 5);
    lamp = ellipse(robot, 0, -96, 8, 8, '#ff6b5e');
    box(robot, -34, -76, 68, 58, '#dbe5ed', 14);
    eyes = makeEyes(robot, 14, -50, 10);
    line(robot, 'M-14 -30H14', '#53616e', 4);
    return function (clock, isActive) {
      lamp.setAttribute('fill', isActive && clock % 0.6 < 0.3 ? '#ffe27a' : '#ff6b5e');
      eyes(isActive ? [0.8, 0.4] : [0.5, 0.1]);
    };
  }

  // A small belly on a stand: what the hippo strokes there, the robot does on the hippo
  function drawPad(parent) {
    box(parent, PAD.x - 7, PAD.y + 20, 14, 40, '#53616e', 4);
    ellipse(parent, PAD.x, PAD.y, PAD.size + 7, PAD.size + 7, '#53616e');
    ellipse(parent, PAD.x, PAD.y, PAD.size, PAD.size, PINK);
  }

  function makeClock(parent) {
    var dial = svg(parent, 'g', { transform: 'translate(574 66)' }), hand, n;
    ellipse(dial, 0, 0, 40, 40, '#fff');
    svg(dial, 'circle', { r: 40, fill: 'none', stroke: DARK, 'stroke-width': 5 });
    for (n = 0; n < 12; n++) line(dial, 'M0 -33V-29', DARK, 3).setAttribute('transform', 'rotate(' + n * 30 + ')');
    hand = line(dial, 'M0 5V-26', '#e5484d', 5);
    return function (minutes) {
      show(dial, minutes >= 0);
      hand.setAttribute('transform', 'rotate(' + (minutes * 6).toFixed(1) + ')');
    };
  }

  // Who holds a feather: the shoulder, how the arm bends, the hand and the feather at rest, and the hand as seen from the touch
  var HOLDERS = [
    { shoulder: { x: 440, y: 212 }, bend: -26, hand: { x: 466, y: 300 }, tip: { x: 500, y: 246 }, hold: [46, -34] },
    { shoulder: { x: 556, y: 262 }, bend: -18, hand: { x: 526, y: 212 }, tip: { x: 504, y: 156 }, hold: [52, -22] },
    { shoulder: { x: 102, y: 262 }, bend: 24, hand: { x: 118, y: 322 }, tip: { x: 164, y: 290 }, hold: [-50, -26] },
    { hand: { x: 420, y: 330 }, tip: { x: 386, y: 282 }, hold: [34, 48] }
  ];
  var LAUGHS = [[-104, -4, -20], [102, -14, 16], [-128, 52, -10], [126, 46, 10], [-150, -36, -8], [152, -40, 8]];

  function makeScene(parent, cells) {
    var picture = svg(parent, 'svg', { 'class': 'tickle-scene', viewBox: '0 0 ' + WIDTH + ' ' + HEIGHT, role: 'img', 'aria-label': 'A round hippo sits on a meadow, and a feather strokes its belly. A monkey sits beside it, and later a robot stands there, too.' });
    var gradient = svg(svg(picture, 'defs', {}), 'radialGradient', { id: 'tickle-glow' }), arms, feathers, clock, hippo, monkey, robot, spots, print, laughs, glove, belly, robotParts, reach = [0, 0, 0, 0], before = 0;
    [[0, 0.95], [0.45, 0.62], [1, 0]].forEach(function (stop) { svg(gradient, 'stop', { offset: stop[0], 'stop-color': '#2467e8', 'stop-opacity': stop[1] }); });
    drawMeadow(picture);
    clock = makeClock(picture);
    robotParts = [svg(picture, 'g', {})];
    robot = makeRobot(robotParts[0]);
    monkey = makeMonkey(picture);
    hippo = makeHippo(picture);
    spots = cells.map(function (cell) { var place = placeOf({ x: cell[0], y: cell[1] }, BELLY); return ellipse(picture, place.x, place.y, 33, 33, 'url(#tickle-glow)'); });
    print = svg(picture, 'circle', { r: 25, fill: 'rgba(255,122,40,.18)', stroke: '#f26a14', 'stroke-width': 6 });
    robotParts.push(svg(picture, 'g', {}));
    drawPad(robotParts[1]);
    feathers = COLOURS.map(function (colour) { return makeFeather(picture, colour); });
    robotParts.push(feathers[ROBOT].element, svg(picture, 'g', {}));
    arms = [makeArm(picture, SKIN, SKIN, SHADE, 36, 21), makeArm(picture, '#7a4a2b', '#e8b98a', '#5b3620', 13, 11), makeArm(robotParts[3], '#7a8c9c', '#53616e', '#53616e', 12, 12)];
    glove = svg(picture, 'g', {});
    box(glove, -9, 8, 24, 20, '#e5484d', 5);
    path(glove, 'M-12 -8Q-14 12 -4 13H12Q20 8 17 -4Q14 -14 4 -12L-4 -14Z', '#fff', { stroke: DARK, 'stroke-width': 2.5 });
    laughs = LAUGHS.map(function (laugh, k) { var word = svg(picture, 'text', { 'class': 'tickle-laugh' }); word.textContent = k % 3 === 1 ? 'HI!' : 'HA!'; return word; });
    belly = svg(picture, 'circle', { 'class': 'tickle-belly', cx: BELLY.x, cy: BELLY.y, r: BELLY.size * EDGE, fill: 'transparent' });

    // view: clock, who, own and touch: touches, guess, laugh, bored, yawn, minutes for the dial or -1, hasRobot
    function draw(view) {
      var passed = limit(view.clock - before, 0, 0.1), tip = placeOf(view.touch, BELLY), knob = placeOf(view.own, PAD), isSteering = view.who === ROBOT;
      before = view.clock;
      hippo({ clock: view.clock, laugh: view.laugh, bored: view.bored, yawn: view.yawn, blinks: view.clock % 3.7 < 0.13, look: view.touch.press ? [view.touch.x, 0.9] : [0.5 * Math.sin(view.clock * 0.8), 0.2] });
      robotParts.forEach(function (part) { show(part, view.hasRobot); });
      robot(view.clock, isSteering);
      monkey(view.clock, view.who === MONKEY);
      clock(view.minutes);
      spots.forEach(function (spot, k) { spot.setAttribute('opacity', limit(view.guess[k], 0, 1).toFixed(2)); });
      print.setAttribute('cx', tip.x.toFixed(1)); print.setAttribute('cy', tip.y.toFixed(1));
      print.setAttribute('opacity', limit(view.touch.press * 1.3, 0, 1).toFixed(2));
      tip.y -= 20 * (1 - Math.min(1, view.touch.press / 0.7));
      knob.y -= 14 * (1 - Math.min(1, view.own.press / 0.7));
      HOLDERS.forEach(function (holder, k) {
        var isActive = view.who === k, restHand = holder.hand, restTip = holder.tip, part, hand;
        if (k === OWN && isSteering) { restTip = knob; restHand = { x: knob.x + 20, y: knob.y - 40 }; }
        reach[k] = limit(reach[k] + (isActive ? 1 : -1) * passed / 0.3, 0, 1);
        part = smooth(reach[k]);
        hand = { x: mix(restHand.x, tip.x + holder.hold[0], part), y: mix(restHand.y, tip.y + holder.hold[1], part) };
        feathers[k].draw({ x: mix(restTip.x, tip.x, part), y: mix(restTip.y, tip.y, part) }, hand);
        if (k !== VISITOR) { arms[k](holder.shoulder, hand, holder.bend); return; }
        show(feathers[k].element, isActive);
        show(glove, isActive);
        move(glove, hand.x, hand.y);
      });
      laughs.forEach(function (word, k) {
        var age = (view.clock * 0.9 + k * 0.37) % 1, size = limit(view.laugh * 1.5 - k * 0.13, 0, 1);
        show(word, size > 0.12);
        move(word, BELLY.x + LAUGHS[k][0] * (1 + 0.35 * age), 104 + LAUGHS[k][1] - 26 * age, ' rotate(' + LAUGHS[k][2] + ') scale(' + (0.5 + 0.7 * size).toFixed(2) + ')');
        word.setAttribute('opacity', limit(3 * (1 - age), 0, 1).toFixed(2));
      });
    }
    return { picture: picture, belly: belly, draw: draw };
  }

  // ---- what the numbers say

  var NAMES = ['Its own hand', 'The monkey', 'The robot', 'You'], SOURCES = ['its own hand', 'the monkey', 'the robot', 'your hand'];
  var AN_HOUR = 4, LAST = 7;                                                    // stages: 0 grown up, to 4 with the robot, to 7 with its own hand
  var SMALL = 0.2, LARGE = 0.5;                                                 // surprise: below SMALL it does not tickle, from LARGE on it tickles

  function percent(part) { return Math.round(100 * part) + ' %'; }
  function minutesText(minutes) { return minutes === 60 ? 'an hour' : minutes + (minutes === 1 ? ' minute' : ' minutes'); }
  function secondsOf(data, ticks) { return +(ticks * data.tick).toFixed(2) + ' s'; }

  function verdictText(who, surprise) {
    var isVisitor = who === VISITOR;
    if (surprise < SMALL) return NAMES[who] + (isVisitor ? ' do' : ' does') + ' not tickle.';
    return NAMES[who] + (isVisitor ? ' tickle' : ' tickles') + (surprise < LARGE ? ' a little.' : '!');
  }
  function reasonText(data, number, who, surprise) {
    var lag = data.stages[number].lag;
    if (surprise < SMALL) return 'Each touch comes as the hippo expects it.';
    if (who === MONKEY) return 'The hippo cannot know what the monkey will do next.';
    if (who === VISITOR) return 'The hippo cannot know what you will do next.';
    if (who === ROBOT && lag === 0) return 'The hippo expects the touch at once, but it comes ' + secondsOf(data, data.late) + ' later.';
    if (who === OWN && lag > 0) return 'It comes too early: the hippo expects each touch about ' + secondsOf(data, lag) + ' later.';
    return 'The touch is not quite what the hippo expects.';
  }
  function lessonText(data, number, who, isLapse) {
    var start = data.stages[0].surprise, now = data.stages[number].surprise, hour = data.stages[AN_HOUR].surprise;
    if (isLapse) return 'Time passes, and the network goes on learning.';
    if (who === VISITOR) return 'Can you make the hippo laugh? On this page it cannot get used to you.';
    if (number === 0 && who === OWN) return 'The hippo strokes its own belly. And if somebody else does it?';
    if (number === 0 && who === MONKEY) return now[OWN] < SMALL && now[MONKEY] >= LARGE ? 'So the hippo notices what is not its own doing.' : 'Its own hand: ' + percent(now[OWN]) + '. The monkey: ' + percent(now[MONKEY]) + '.';
    if (number === 0) return 'The hippo strokes the small pink disc. The robot repeats it on the belly, ' + secondsOf(data, data.late) + ' later. Can the hippo get used to that?';
    if (number === AN_HOUR && who === ROBOT) return (start[ROBOT] >= LARGE && now[ROBOT] < SMALL ? 'The hippo is used to the robot.' : 'The robot: ' + percent(start[ROBOT]) + ' before the hour, ' + percent(now[ROBOT]) + ' now.') + ' And its own hand?';
    if (number === AN_HOUR && who === OWN) return (start[OWN] < SMALL && now[OWN] >= LARGE ? 'The same hand did not tickle before the hour with the robot!' : 'Its own hand: ' + percent(start[OWN]) + ' before the hour, ' + percent(now[OWN]) + ' now.') + ' Does it stay like this?';
    if (number === LAST && who === OWN && now[OWN] < SMALL && hour[OWN] >= LARGE) return 'So what counts is not whose hand it is. Here a touch tickles when it does not come as expected.';
    return NAMES[who] + ': ' + percent(start[who]) + ' at the start, ' + percent(hour[who]) + ' after the hour with the robot' + (number === LAST ? ', ' + percent(now[who]) + ' now.' : '.');
  }

  // ---- the page

  var STATION = 3.4, RECENT = 200;                                              // seconds at each stage of a time lapse; ticks that count for the visitor

  function showPage(root, data) {
    var networks = data.stages.map(function (stage) { return exampleNet.load(stage.net); });
    var visitor = makeVisitor(data.tick), body = makeBody(data, Math.random, visitor), stage = 0, who = OWN, clock = 0, waiting = 0, lapse = null, keysUntil = 0, seen = {}, hasRobot = false;
    var wrong = 0, strong = 0, laugh = 0, calm = 0, recent = [], last = snapshot(), player, left, right, scene, cards, part, number, verdict, reason, next, lesson;

    function snapshot() { return { own: Object.assign({}, body.own.now), touch: Object.assign({}, body.touch), guess: body.guess.slice() }; }

    function tick() {
      var fade = Math.exp(-data.tick / 0.6);
      last = snapshot();
      if (keysUntil && clock > keysUntil) { visitor.isDown = false; keysUntil = 0; }
      body.step(who, networks[stage]);
      wrong = wrong * fade + body.wrong * (1 - fade);
      strong = strong * fade + body.strong * (1 - fade);
      if (who === VISITOR && body.strong >= 0.01) {
        recent.push([body.wrong, body.strong]);
        if (recent.length > RECENT) recent.shift();
      }
    }
    function advance(seconds) {
      var level;
      clock += seconds;
      waiting += seconds;
      while (waiting >= data.tick) { tick(); waiting -= data.tick; }
      level = limit(wrong / (strong + 0.02), 0, 1) * limit(strong / 0.25, 0, 1);
      laugh += (level - laugh) * Math.min(1, seconds * 8);
      calm = laugh < 0.15 ? calm + seconds : 0;
      if (!lapse) return;
      lapse.seconds += seconds;
      if (lapse.seconds >= STATION && stage < lapse.last) { stage++; lapse.seconds = 0; }
      else if (lapse.seconds >= STATION) lapse = null;
    }

    function choose(n) {
      if (lapse) { stage = lapse.last; lapse = null; }
      if (n === VISITOR && who !== VISITOR) { recent = []; visitor.now = noTouch(); visitor.isDown = false; }
      who = n;
      hasRobot = hasRobot || who === ROBOT;
      player.play();
    }
    function pass(last) {
      choose(last === AN_HOUR ? ROBOT : OWN);
      lapse = { last: last, seconds: 0 };
      stage++;
      player.draw();
    }
    function hasSeen(n) { return !!seen[stage + ' ' + n]; }
    // The next step of the story: the words on the yellow button, and what a click does
    function nextStep() {
      if (lapse) return { text: 'After ' + minutesText(data.stages[stage].minutes) + ' …', act: function () {} };
      if (stage === 0 && !hasSeen(MONKEY)) return { text: 'Next: the monkey strokes the belly', act: function () { choose(MONKEY); } };
      if (stage === 0 && !hasRobot) return { text: 'Next: a robot repeats the hippo’s strokes', act: function () { choose(ROBOT); } };
      if (stage === 0) return { text: 'Let an hour pass with the robot', act: function () { pass(AN_HOUR); } };
      if (stage === AN_HOUR && !hasSeen(OWN)) return { text: 'Next: its own hand again', act: function () { choose(OWN); } };
      if (stage === AN_HOUR) return { text: 'Let ' + minutesText(data.stages[LAST].minutes) + ' pass with its own hand', act: function () { pass(LAST); } };
      return { text: 'Back to the start', act: function () { stage = 0; seen = {}; hasRobot = false; choose(OWN); } };
    }

    function surpriseNow() {
      if (who !== VISITOR) return data.stages[stage].surprise[who];
      if (recent.length < 20) return null;
      return recent.reduce(function (sum, one) { return sum + one[0]; }, 0) / recent.reduce(function (sum, one) { return sum + one[1]; }, 0);
    }
    function between(from, to, part) {
      return { x: from.press ? mix(from.x, to.x, part) : to.x, y: from.press ? mix(from.y, to.y, part) : to.y, press: mix(from.press, to.press, part) };
    }
    function dialMinutes() {
      var before = stage === 1 || stage === AN_HOUR + 1 ? 0 : data.stages[stage - 1].minutes;
      return mix(before, data.stages[stage].minutes, smooth(lapse.seconds / 1.2));
    }
    function draw() {
      var part = waiting / data.tick, surprise = surpriseNow(), bored = smooth((calm - 1) / 2), yawn = calm > 5 ? smooth(Math.sin(Math.PI * limit(((calm - 5) % 8) / 1.8, 0, 1)) * 1.3) : 0;
      scene.draw({ clock: clock, who: who, own: between(last.own, body.own.now, part), touch: between(last.touch, body.touch, part),
        guess: Array.from(body.guess, function (value, k) { return mix(last.guess[k], value, part); }), laugh: laugh, bored: bored, yawn: yawn, minutes: lapse ? dialMinutes() : -1, hasRobot: hasRobot });
      if (who !== VISITOR) seen[stage + ' ' + who] = true;
      scene.picture.classList.toggle('tickle-visited', who === VISITOR);
      examplePage.press(cards.buttons, who);
      cards.buttons[ROBOT].hidden = !hasRobot;
      cards.results.forEach(function (result, n) { setText(result, n !== VISITOR && hasSeen(n) ? percent(data.stages[stage].surprise[n]) : ''); });
      setText(number, surprise === null ? '?' : percent(surprise));
      setText(verdict, surprise === null ? 'Stroke the belly!' : verdictText(who, surprise));
      setText(reason, surprise === null ? 'With a finger, the mouse or the arrow keys.' : surprise > 1.05 ? 'Worse than expecting no touch: the hippo expects a different one.' : reasonText(data, stage, who, surprise));
      setText(next, nextStep().text);
      setText(lesson, lessonText(data, stage, who, !!lapse));
    }

    function pointTo(event) {
      var frame = scene.belly.getBoundingClientRect(), x = 2 * EDGE * ((event.clientX - frame.left) / frame.width - 0.5), y = 2 * EDGE * ((event.clientY - frame.top) / frame.height - 0.5);
      visitor.isDown = Math.hypot(x, y) < EDGE;
      if (visitor.isDown) visitor.goal = { x: x, y: y };
      keysUntil = 0;
    }
    function lift() { visitor.isDown = false; }
    function useKeys(event) {
      var step = { ArrowLeft: [-0.35, 0], ArrowRight: [0.35, 0], ArrowUp: [0, -0.35], ArrowDown: [0, 0.35], Enter: [0, 0], ' ': [0, 0] }[event.key], x, y, far;
      if (!step) return;
      event.preventDefault();
      if (who !== VISITOR) choose(VISITOR); else player.play();
      x = visitor.goal.x + step[0];
      y = visitor.goal.y + step[1];
      far = Math.max(1, Math.hypot(x, y) / 0.9);
      visitor.goal = { x: x / far, y: y / far };
      visitor.isDown = true;
      keysUntil = clock + 1.5;
    }

    examplePage.heading(root, 'Why can’t you tickle yourself?', 'A body is touched all day long, by itself and by others. It has to notice what is not its own doing.',
      'This hippo knows what it tells its own hand to do. From that, and from what it feels, a small neural network works out which touch to expect. The laugh stands for the surprise: the difference between the expected touch and the felt one.');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    player.panels.classList.add('tickle-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', 'The hippo', '');
    part = left.querySelector('.page-rule');
    html(part, 'span', 'tickle-touch', 'the touch');
    html(part, 'span', 'tickle-guess', 'the expected touch');
    right = examplePage.panel(player.panels, 'var(--blue)', 'Does it tickle?', '');
    scene = makeScene(left, data.cells);
    part = html(right, 'div', 'tickle-row');
    number = html(part, 'b');
    part = html(part, 'div');
    part.setAttribute('aria-live', 'polite');
    verdict = html(part, 'p', 'tickle-verdict');
    reason = html(part, 'p');
    html(right, 'p', 'tickle-scale', 'Surprise 0 %: every touch comes as expected.');
    html(right, 'p', 'tickle-scale', 'Surprise 100 %: as if the hippo had expected no touch.');
    lesson = examplePage.lesson(right);
    next = html(right, 'button', 'tickle-next');
    next.onclick = function () { nextStep().act(); };
    cards = examplePage.cards(right, 'Who strokes the belly?', [
      { name: 'Its own hand', rule: 'The hippo knows what it will do.' },
      { name: 'The monkey', rule: 'The hippo cannot know what it will do.' },
      { name: 'The robot', rule: 'Repeats the hippo’s strokes, ' + secondsOf(data, data.late) + ' late.' },
      { name: 'You', rule: 'With a finger or the mouse.' }
    ].map(function (choice, n) { return Object.assign(choice, { colour: COLOURS[n], result: '' }); }), choose);

    scene.belly.setAttribute('tabindex', 0);
    scene.belly.setAttribute('role', 'button');
    scene.belly.setAttribute('aria-label', 'The belly. The arrow keys move your feather.');
    scene.belly.onkeydown = useKeys;
    scene.belly.addEventListener('touchstart', function (event) { event.preventDefault(); }, { passive: false });   // a finger on the belly does not scroll the page
    scene.belly.onpointerdown = function (event) { if (who !== VISITOR || !player.isPlaying()) choose(VISITOR); pointTo(event); };
    scene.belly.onpointermove = function (event) { if (who === VISITOR) pointTo(event); };
    scene.belly.onpointerleave = scene.belly.onpointercancel = lift;
    scene.belly.onpointerup = function (event) { if (event.pointerType !== 'mouse') lift(); };
    examplePage.reference(root, ['The hippo is a small model; it does not explain the human brain. About people: ', ['S.-J. Blakemore, D. Wolpert and C. Frith (1998)', 'https://doi.org/10.1038/2870'], ' on the brain that predicts its own touch, ',
      ['Blakemore, Frith and Wolpert (1999)', 'https://doi.org/10.1162/089892999563607'], ' on a robot that copies the hand late, and ', ['Kilteni, Houborg and Ehrsson (2019)', 'https://doi.org/10.7554/eLife.42888'], ' on getting used to the delay.']);
    player.draw();
  }

  return { show: showPage };
}());
