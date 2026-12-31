// Shows a tortoise on its back and its friends: tortoiseView.show(element, data) is the only entry. The visitor is the tortoise.
// data is what NobodyHelps.lpr writes. chancesOf is its Look, Compute and Chance; answersOf is one call of its Test.
var tortoiseView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var FIRM = 95;                                                                                          // % of the test that makes a habit
  var LYING = 0, CALLING = 1, THINKING = 2, RUNNING = 3, LIFTING = 4, THANKING = 5, ALONE = 6, SLIPPING = 7; // the parts of a call
  var SECONDS = [Infinity, 0.8, 1.3, 0.75, 0.6, 2.2, 3.4, 0.9];                                          // of each part

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function mix(from, to, part) { return from + (to - from) * part; }
  function smooth(part) { part = limit(part, 0, 1); return part * part * (3 - 2 * part); }
  function ease(value, aim, most) { return value + limit(aim - value, -most, most); }

  // ---- one call. target: the number of the friend you point at, or -1

  // The chance to come of each friend. The network decides for a whole row of them at once.
  function chancesOf(net, friends, target) {
    var seen = new Float32Array(net.places * 3), chances = [], who, outputs;
    for (who = 0; who < friends; who++) {
      seen[3 * who] = 2 * Math.log10(friends) - 1;
      seen[3 * who + 1] = target >= 0 ? 1 : 0;
      seen[3 * who + 2] = who === target ? 1 : 0;
    }
    outputs = net.compute(seen);
    for (who = 0; who < friends; who++) chances.push(1 / (1 + Math.exp(-limit(outputs[who], -30, 30))));
    return chances;
  }

  // Everybody decides at the same moment: true for each friend who comes
  function answersOf(net, friends, target) { return chancesOf(net, friends, target).map(function (chance) { return Math.random() < chance; }); }

  // ---- the picture

  var WIDTH = 720, HEIGHT = 440, CENTRE = 360, GROUND = 338, SIZE = 1.3, DARK = '#23282d', SKIN = '#86b85a', SHADE = '#648f41';
  // Everything is drawn round the feet at 0, 0. ears, face and extras: [path, colour] or [path, colour, 'both'] for a mirrored pair
  var FRIENDS = [
    { name: 'fox', says: 'Somebody will come.', fur: '#e8843c', belly: '#fff3e4', ears: [['M-25 -74L-27 -108L-5 -90Z', '#e8843c', 'both'], ['M-22 -84L-23 -99L-12 -90Z', '#5b3324', 'both']],
      face: [['M-27 -68Q-13 -72 0 -57Q-8 -47 -14 -49Q-26 -56 -27 -68Z', '#fff3e4', 'both'], ['M-5 -63H5Q4 -56 0 -56Q-4 -56 -5 -63Z', DARK]], extras: [] },
    { name: 'rabbit', says: 'I am so late!', fur: '#ece7e1', belly: '#fff', ears: [['M-17 -84C-28 -112 -23 -134 -14 -134C-4 -134 -3 -106 -4 -88Z', '#ece7e1', 'both'], ['M-14 -90C-20 -112 -18 -126 -14 -126C-9 -126 -8 -106 -9 -90Z', '#f2b3bd', 'both']],
      face: [['M-4 -63H4L0 -58Z', '#e58aa0'], ['M-4 -51H4V-44H-4Z', '#fff']], extras: [['M-19 -53Q0 -42 19 -53L20 -45Q0 -33 -20 -45ZM8 -42L17 -44L19 -24L9 -24Z', '#e5484d']] },
    { name: 'bear', says: 'After you!', fur: '#946745', belly: '#c79b70', ears: [['M-29 -88A9 9 0 1 0 -11 -88A9 9 0 1 0 -29 -88Z', '#946745', 'both'], ['M-24 -87A5 5 0 1 0 -14 -87A5 5 0 1 0 -24 -87Z', '#c79b70', 'both']],
      face: [['M-13 -58A13 10 0 1 0 13 -58A13 10 0 1 0 -13 -58Z', '#dfc09a'], ['M-5 -65H5Q4 -58 0 -58Q-4 -58 -5 -65Z', DARK]], extras: [['M0 -44L-14 -51V-37ZM0 -44L14 -51V-37Z', '#338ced']] },
    { name: 'duck', says: 'Quack?', fur: '#ffd23e', belly: '#ffe68a', ears: [['M-2 -88Q-10 -104 1 -108Q-1 -99 9 -103Q3 -95 4 -88Z', '#ffd23e']], beak: true,
      face: [['M-15 -61Q0 -72 15 -61Q11 -49 0 -49Q-11 -49 -15 -61Z', '#ee8130'], ['M-14 -60Q0 -56 14 -60Q0 -63 -14 -60Z', '#a9521a']], extras: [] },
    { name: 'pig', says: 'I just had lunch.', fur: '#f4a6b8', belly: '#fbc9d4', ears: [['M-23 -80L-28 -100L-7 -91Z', '#e58aa0', 'both']],
      face: [['M-11 -61A11 8 0 1 0 11 -61A11 8 0 1 0 -11 -61Z', '#e58aa0'], ['M-6.5 -61A2 3 0 1 0 -2.500 -61A2 3 0 1 0 -6.500 -61Z', '#8d4157', 'both']], extras: [['M13 -92A5 5 0 1 0 23 -92A5 5 0 1 0 13 -92ZM7 -86A5 5 0 1 0 17 -86A5 5 0 1 0 7 -86ZM18 -84A5 5 0 1 0 28 -84A5 5 0 1 0 18 -84Z', '#fff'], ['M14 -87A4 4 0 1 0 22 -87A4 4 0 1 0 14 -87Z', '#eab925']] },
    { name: 'cat', says: 'It is nap time.', fur: '#6b6186', belly: '#a79fc0', ears: [['M-25 -74L-25 -104L-5 -90Z', '#6b6186', 'both'], ['M-21 -84L-21 -96L-12 -90Z', '#f2b3bd', 'both']],
      face: [['M-4 -62H4L0 -57Z', '#f2b3bd'], ['M-14 -60L-32 -64V-63ZM-14 -57L-32 -56V-55Z', '#fff', 'both']], extras: [] },
    { name: 'frog', says: 'I only do flies.', fur: '#5fae4e', belly: '#c4e29a', ears: [['M-22 -88A11 11 0 1 0 0 -88A11 11 0 1 0 -22 -88Z', '#5fae4e', 'both']], eyes: [11, -88], wide: true, face: [['M-19 -61A4 3 0 1 0 -11 -61A4 3 0 1 0 -19 -61Z', '#f2938a', 'both']], extras: [] },
    { name: 'mouse', says: 'I am too small!', fur: '#a3b3c4', belly: '#dbe4ec', ears: [['M-38 -92A15 15 0 1 0 -8 -92A15 15 0 1 0 -38 -92Z', '#a3b3c4', 'both'], ['M-33 -91A10 10 0 1 0 -13 -91A10 10 0 1 0 -33 -91Z', '#f2b3bd', 'both']],
      face: [['M-4 -61A4 3.500 0 1 0 4 -61A4 3.500 0 1 0 -4 -61Z', '#e5718a'], ['M-13 -59L-30 -62V-61ZM-13 -56L-30 -54V-53Z', '#fff', 'both']], extras: [], glasses: true },
    { name: 'owl', says: 'Not by daylight.', fur: '#8d6bb0', belly: '#cdb8e2', ears: [['M-25 -78L-28 -104L-8 -91Z', '#8d6bb0', 'both']], beak: true,
      face: [['M-22 -74A11.500 11.500 0 1 0 1 -74A11.500 11.500 0 1 0 -22 -74Z', '#efe3f7', 'both'], ['M-5 -66H5L0 -54Z', '#eab925']], extras: [] },
    { name: 'hedgehog', says: 'But I am prickly.', fur: '#edd0a8', belly: '#f7e4c8', ears: [['M0 -108L-8 -98L-19 -104L-21 -93L-33 -94L-30 -83L-41 -78L-33 -69L-41 -60L-31 -54L-39 -42L-28 -39L-36 -26L-25 -25L-29 -12L0 -8Z', '#6b4a33', 'both']],
      face: [['M-5 -63H5Q4 -56 0 -56Q-4 -56 -5 -63Z', DARK], ['M-19 -61A4 3 0 1 0 -11 -61A4 3 0 1 0 -19 -61Z', '#f2938a', 'both']], extras: [] }
  ];

  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function ellipse(parent, x, y, rx, ry, fill) { return svg(parent, 'ellipse', { cx: x, cy: y, rx: rx, ry: ry, fill: fill }); }
  function paint(parent, parts) {
    parts.forEach(function (part) {
      path(parent, part[0], part[1]);
      if (part[2]) path(parent, part[0], part[1], { transform: 'scale(-1 1)' });
    });
  }
  function show(element, isVisible) { element.setAttribute('visibility', isVisible ? 'inherit' : 'hidden'); }
  function move(element, x, y, more) { element.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }

  function makeEyes(parent, places) {
    return places.map(function (at) {
      var eye = svg(parent, 'g', {});
      ellipse(eye, 0, 0, 7.5, 7.5, '#fff');
      return { at: at, eye: eye, pupil: ellipse(eye, 0, 0, 3.8, 3.8, DARK) };
    });
  }
  // look: where the eyes look, [x, y] from -1 to 1
  function drawEyes(eyes, look, isBlinking) {
    eyes.forEach(function (part) {
      move(part.eye, part.at[0], part.at[1], isBlinking ? ' scale(1 .12)' : '');
      part.pupil.setAttribute('cx', (3.6 * look[0]).toFixed(2));
      part.pupil.setAttribute('cy', (3.6 * look[1]).toFixed(2));
    });
  }

  function makeFriend(parent, kind) {
    var friend = svg(parent, 'g', {}), shadow = ellipse(friend, 0, 0, 30, 7, 'rgba(0,0,0,.22)'), body = svg(friend, 'g', {}), feet, arms, head, eyes, mouth, whistle, sweat, points, place = kind.eyes || [10, -74];
    feet = [-11, 11].map(function (x) { return ellipse(body, x, -3, 11, 5.5, kind.beak ? '#ee8130' : kind.fur); });
    if (kind.name === 'hedgehog') paint(body, kind.ears);
    arms = [line(body, '', kind.fur, 10), line(body, '', kind.fur, 10)];
    ellipse(body, 0, -29, 24, 26, kind.fur);
    ellipse(body, 0, -25, 15, 18, kind.belly);
    head = svg(body, 'g', {});
    if (kind.name !== 'hedgehog') paint(head, kind.ears);
    ellipse(head, 0, -70, 27, 23, kind.fur);
    paint(head, kind.face);
    eyes = makeEyes(head, [[-place[0], place[1]], [place[0], place[1]]]);
    if (kind.glasses) path(head, 'M-20 -74A9.500 9.500 0 1 0 -1 -74A9.500 9.500 0 1 0 -20 -74ZM1 -74A9.500 9.500 0 1 0 20 -74A9.500 9.500 0 1 0 1 -74Z', 'none', { stroke: '#e5484d', 'stroke-width': 2.5 });
    mouth = line(head, '', DARK, 2.4);
    whistle = ellipse(head, 0, -50, 3, 3.6, DARK);
    paint(body, kind.extras);
    sweat = path(friend, 'M31 -100Q40 -87 31 -84Q22 -87 31 -100Z', '#7fd0f0');
    points = svg(friend, 'text', { y: -116, 'class': 'tortoise-points' });
    // view: x, y, size, clock, look, hop, stride, lean, arms from 0 to 1, joy from -1 to 1, whistles, sweats, points, rise
    return { group: friend, draw: function (view) {
      var smile = 5 * view.joy, half = kind.wide ? 14 : 6;
      move(friend, view.x, view.y, ' scale(' + view.size.toFixed(3) + ')');
      shadow.setAttribute('rx', (30 - view.hop / 3).toFixed(1));
      move(body, 0, -view.hop, ' rotate(' + view.lean.toFixed(2) + ')');
      feet.forEach(function (foot, k) { foot.setAttribute('cy', (-3 - 9 * Math.max(0, (k ? 1 : -1) * Math.sin(view.stride))).toFixed(1)); });
      arms.forEach(function (arm, k) {
        var side = k ? 1 : -1;
        arm.setAttribute('d', 'M' + side * 19 + ' -42Q' + side * 32 + ' ' + mix(-36, -44, view.arms).toFixed(1) + ' ' + side * mix(29, 38, view.arms).toFixed(1) + ' ' + mix(-19, -74, view.arms).toFixed(1));
      });
      head.setAttribute('transform', 'rotate(' + (5 * view.look[0]).toFixed(2) + ' 0 -50)');
      drawEyes(eyes, view.look, view.blinks);
      show(mouth, !kind.beak && !view.whistles);
      show(whistle, !kind.beak && view.whistles);
      mouth.setAttribute('d', 'M' + -half + ' ' + (-51 - smile / 3).toFixed(1) + 'Q0 ' + (-51 + smile).toFixed(1) + ' ' + half + ' ' + (-51 - smile / 3).toFixed(1));
      show(sweat, view.sweats);
      show(points, view.points !== '');
      setText(points, view.points);
      points.setAttribute('y', (-116 - view.rise).toFixed(1));
    } };
  }

  // The tortoise is drawn standing, with its head on the left. Turned by half a circle it lies on its back.
  function makeTortoise(parent) {
    var shadow = ellipse(parent, CENTRE, GROUND, 84, 12, 'rgba(0,0,0,.24)'), tortoise = svg(parent, 'g', {}), legs, far, head, eyes, mouth, hearts, n;
    function leg(x, colour) { return { x: x, line: line(tortoise, '', colour, 17) }; }
    path(tortoise, 'M50 14L72 21L46 24Z', SHADE);
    far = [leg(-24, SHADE), leg(22, SHADE)];
    head = svg(tortoise, 'g', {});
    line(head, 'M-44 6Q-58 6 -72 -8', SKIN, 17);
    ellipse(head, -80, -15, 20, 16, SKIN);
    ellipse(head, -76, -7, 4.5, 3, '#f2938a');
    eyes = makeEyes(head, [[-84, -20]]);
    mouth = line(head, '', DARK, 2.4);
    line(head, 'M-61 -8L-52 12', '#e76624', 10);
    line(head, 'M-54 9L-60 22', '#e76624', 7);
    legs = [leg(-35, SKIN), leg(33, SKIN)];
    path(tortoise, 'M-55 13C-55 -63 55 -63 55 13Z', '#a9743f');
    path(tortoise, 'M-15 -40H15L23 -19L0 -5L-23 -19ZM-29 -33L-21 -39L-29 -18L-47 -8Q-44 -22 -29 -33ZM29 -33L21 -39L29 -18L47 -8Q44 -22 29 -33ZM-27 -13L-4 0V8H-47L-47 -2ZM27 -13L4 0V8H47L47 -2Z', '#cb9559');
    svg(tortoise, 'rect', { x: -59, y: 8, width: 118, height: 13, rx: 6.5, fill: '#ecd08f' });
    hearts = svg(parent, 'g', {});
    for (n = 0; n < 4; n++) path(hearts, 'M0 8C-16 -3 -10 -15 0 -7C10 -15 16 -3 0 8Z', '#ff6b81');
    // view: turned from 0 (on its back) to 1, side: -1 or 1, rock, kick, clock, hop, look, joy, points: the direction of the foot or null, love: seconds or -1
    return { group: tortoise, hearts: hearts, draw: function (view) {
      var lift = 34 * Math.sin(Math.PI * view.turned) + view.hop, angle = 180 + view.side * 180 * view.turned + view.rock, isOver = view.turned > 0.5;
      move(tortoise, CENTRE, GROUND - SIZE * mix(44, 40, view.turned) - lift, ' rotate(' + angle.toFixed(2) + ') scale(' + SIZE + ')');
      shadow.setAttribute('rx', (84 - lift / 2).toFixed(1));
      far.concat(legs).forEach(function (leg, k) {
        var swing = view.kick * 15 * Math.sin(view.clock * (isOver ? 9 : 11) + k * 1.9), stretch = 4 * view.kick * Math.cos(view.clock * 13 + k * 2.3);
        leg.line.setAttribute('d', 'M' + leg.x + ' 14L' + (leg.x + swing).toFixed(1) + ' ' + (32 + (isOver ? 0 : stretch)).toFixed(1));
        show(leg.line, !(view.points && k === (view.points[0] > 0 ? 2 : 3)));
      });
      head.setAttribute('transform', 'rotate(' + (view.kick * 5 * Math.sin(view.clock * 5)).toFixed(2) + ' -50 6)');
      drawEyes(eyes, isOver ? view.look : [-view.look[0], -view.look[1]], view.blinks);
      mouth.setAttribute('d', 'M-95 -9Q-88 ' + (-8 + (isOver ? 6 : 4) * view.joy).toFixed(1) + ' -82 -8');
      show(hearts, view.love >= 0);
      [].forEach.call(hearts.childNodes, function (heart, k) {
        var age = limit((view.love - k * 0.2) / 1.5, 0, 1);
        move(heart, CENTRE + [-46, 40, -12, 62][k] + 6 * Math.sin(view.clock * 4 + k), GROUND - 110 - 80 * age, ' scale(' + (1.3 * Math.min(1, 5 * age)).toFixed(2) + ')');
        heart.setAttribute('opacity', limit(3 - 3 * age, 0, 1).toFixed(2));
      });
    } };
  }

  // Returns draw(text, x, y, shift): a bubble above the point x, y, moved to the side by shift
  function makeBubble(parent) {
    var bubble = svg(parent, 'g', { 'class': 'tortoise-bubble' }), shape = path(bubble, '', '#fff'), says = svg(bubble, 'text', {});
    return function (text, x, y, shift) {
      var half = text.length * 7.6 + 18, middle = limit(x + (shift || 0), half + 6, WIDTH - half - 6), top = Math.max(6, y - 58);
      show(bubble, text !== '');
      if (!text) return;
      setText(says, text);
      says.setAttribute('x', middle); says.setAttribute('y', top + 32);
      shape.setAttribute('d', 'M' + (middle - half) + ' ' + (top + 12) + 'q0 -12 12 -12h' + (2 * half - 24) + 'q12 0 12 12v20q0 12 -12 12H' + (limit(x, middle - half + 26, middle + half - 26) + 10) + 'L' + limit(x, middle - half, middle + half) + ' ' + (top + 58) + 'L' + (limit(x, middle - half + 26, middle + half - 26) - 10) + ' ' + (top + 44) + 'H' + (middle - half + 12) + 'q-12 0 -12 -12Z');
    };
  }

  function drawMeadow(parent) {
    svg(parent, 'rect', { width: WIDTH, height: HEIGHT, fill: '#a9dcf3' });
    ellipse(parent, 622, 48, 40, 40, 'rgba(255,225,120,.45)');
    ellipse(parent, 622, 48, 27, 27, '#ffd23e');
    path(parent, 'M60 62q4 -20 24 -17q12 -20 32 -8q22 -4 22 19q14 2 12 14h-94q-10 -4 4 -8zM420 40q4 -14 18 -12q10 -14 24 -5q16 -2 16 13q10 2 8 10h-68q-8 -2 2 -6z', 'rgba(255,255,255,.85)');
    path(parent, 'M0 150Q120 78 270 128Q430 66 560 118Q650 92 720 124V300H0Z', '#a8cd77');
    path(parent, 'M0 168Q200 116 400 152Q580 118 720 160V440H0Z', '#8fbf5f');
    ellipse(parent, CENTRE, GROUND + 8, 236, 78, '#a5cf72');
    path(parent, 'M38 210l5 -16l4 16l7 -11l-3 14zM676 236l5 -16l4 16l7 -11l-3 14zM210 420l5 -16l4 16l7 -11l-3 14zM540 424l5 -16l4 16l7 -11l-3 14zM120 262l5 -14l4 14z', '#6d9f42');
    [[26, 300], [70, 424], [690, 330], [642, 420], [330, 424], [436, 416]].forEach(function (at, k) {
      [0, 1, 2, 3, 4].forEach(function (n) { ellipse(parent, at[0] + 6 * Math.cos(n * 1.257), at[1] + 6 * Math.sin(n * 1.257), 4, 4, k % 2 ? '#fff' : '#ffc4d2'); });
      ellipse(parent, at[0], at[1], 3.6, 3.6, '#eab925');
    });
    path(parent, 'M246 366Q252 350 258 351L262 344L267 346L266 353Q280 360 290 376Q276 370 268 366Q268 378 260 384Q258 372 256 366Q250 366 246 366Z', '#ffd94f', { stroke: '#c99f1d', 'stroke-width': 2, 'stroke-linejoin': 'round' });
  }

  // The places of the friends, with equal steps on an arc from the left round the back to the right
  function placesOf(friends) {
    var STEPS = 400, WIDE = 122 * Math.PI / 180, arc = [], way = 0, first = friends === 1 ? 0.8 : friends < 4 ? 0.22 : friends < 6 ? 0.1 : 0, n, angle;
    function at(angle) { return { x: CENTRE + 312 * Math.cos(angle), y: GROUND - 20 - 150 * Math.sin(angle), nearX: CENTRE + 126 * Math.cos(angle), nearY: GROUND + 6 - 54 * Math.sin(angle) }; }
    for (n = 0; n <= STEPS; n++) {
      angle = Math.PI / 2 + WIDE - 2 * WIDE * n / STEPS;
      arc.push(at(angle));
      if (n) way += Math.hypot(arc[n].x - arc[n - 1].x, arc[n].y - arc[n - 1].y);
      arc[n].way = way;
    }
    return FRIENDS.slice(0, friends).map(function (kind, k) {
      var part = friends === 1 ? first : mix(first, 1 - first, k / (friends - 1));
      return arc.find(function (place) { return place.way >= part * way; });
    });
  }
  function sizeAt(y) { return 0.86 + (y - 176) * 0.0014; }

  function makeScene(parent, point) {
    var picture = svg(parent, 'svg', { 'class': 'tortoise-scene', viewBox: '0 0 ' + WIDTH + ' ' + HEIGHT, role: 'img' }), aim, stage, tortoise, leg, foot, weed, bubbles, touch, friends = [], places = [], order = '';
    drawMeadow(picture);
    aim = svg(picture, 'g', {});
    aim.ring = path(aim, '', 'none', { stroke: '#fff', 'stroke-width': 5 });
    stage = svg(picture, 'g', {});
    tortoise = makeTortoise(svg(stage, 'g', {}));
    leg = svg(tortoise.group.parentNode, 'g', {});
    foot = [line(leg, '', SKIN, 22), ellipse(leg, 0, 0, 14, 14, SKIN), line(leg, '', '#e76624', 6)];
    foot[2].setAttribute('stroke-dasharray', '1 15');
    tortoise.group.parentNode.appendChild(tortoise.hearts);
    weed = svg(picture, 'g', {});
    line(weed, 'M-20 4C-24 -26 22 -28 20 2C18 26 -16 24 -14 0C-12 -18 12 -16 11 2C10 14 -8 12 -6 0M-18 -10C0 -26 20 -8 12 12M-8 18C-28 4 -4 -22 18 -8', '#a77b43', 3);
    bubbles = [makeBubble(picture), makeBubble(picture), makeBubble(picture)];
    touch = svg(picture, 'g', {});
    return { places: function () { return places; },
      cast: function (count) {
        friends.forEach(function (friend) { friend.group.remove(); });
        touch.textContent = '';
        order = '';
        places = placesOf(count);
        friends = places.map(function (place, k) {
          var size = sizeAt(place.y), area = svg(touch, 'rect', { x: place.x - 38 * size, y: place.y - 110 * size, width: 76 * size, height: 118 * size, rx: 16 });
          area.setAttribute('class', 'tortoise-touch');
          svg(area, 'title', {}).textContent = 'Point at the ' + FRIENDS[k].name;
          area.onclick = function () { point(k); };
          return makeFriend(stage, FRIENDS[k]);
        });
        picture.setAttribute('aria-label', 'A tortoise lies on its back in a meadow. ' + (count === 1 ? 'One friend stands' : count + ' friends stand') + ' round it.');
      },
      // view: friends, tortoise, target or -1, isBusy, isLying, words: [text, x, y] for each bubble, weed: seconds or -1
      draw: function (view) {
        var sorted = friends.map(function (friend, k) { return { group: friend.group, y: view.friends[k].y, k: k }; }), target = view.friends[view.target], points = null, fromX, fromY, far, now;
        sorted.push({ group: tortoise.group.parentNode, y: GROUND, k: -1 });
        sorted.sort(function (a, b) { return a.y - b.y || a.k - b.k; });
        now = sorted.map(function (one) { return one.k; }).join();
        if (now !== order) sorted.forEach(function (one) { stage.appendChild(one.group); });                // the nearer one is drawn last
        order = now;
        friends.forEach(function (friend, k) { friend.draw(view.friends[k]); });
        if (target) {
          fromX = CENTRE + (target.x < CENTRE ? -40 : 40); fromY = GROUND - 74;
          points = [target.x - fromX, target.y - 42 * target.size - fromY];
          far = Math.hypot(points[0], points[1]);
          points = [points[0] / far, points[1] / far];
          foot[0].setAttribute('d', 'M' + fromX + ' ' + fromY + 'l' + 46 * points[0] + ' ' + 46 * points[1]);
          foot[1].setAttribute('cx', fromX + 48 * points[0]); foot[1].setAttribute('cy', fromY + 48 * points[1]);
          foot[2].setAttribute('d', 'M' + (fromX + 72 * points[0]) + ' ' + (fromY + 72 * points[1]) + 'L' + (fromX + (far - 34) * points[0]) + ' ' + (fromY + (far - 34) * points[1]));
          show(foot[2], far > 112);
          aim.ring.setAttribute('d', 'M' + (target.x - 40) + ' ' + target.y + 'a40 13 0 1 0 80 0a40 13 0 1 0 -80 0');
        }
        show(leg, !!target); show(aim, !!target);
        touch.setAttribute('pointer-events', view.isBusy ? 'none' : 'auto');
        touch.setAttribute('class', view.isLying ? 'tortoise-lying' : '');
        tortoise.draw(Object.assign({ points: points }, view.tortoise));
        show(weed, view.weed >= 0);
        move(weed, -40 + 250 * view.weed, 408 - 16 * Math.abs(Math.sin(view.weed * 6)), ' rotate(' + (view.weed * 420).toFixed(1) + ')');
        bubbles.forEach(function (bubble, k) { bubble.apply(null, view.words[k] || ['', 0, 0]); });
      } };
  }

  // ---- the page

  function count(number) { return number.toLocaleString('en-US'); }
  function friendsText(number) { return number === 1 ? '1 friend' : number + ' friends'; }
  // Small and large shares keep a decimal, so that nearly always does not read as always
  function percentText(share) {
    if (share > 0 && share < 0.1) return '<\xa00.1\xa0%';
    if (share < 100 && share > 99.9) return '>\xa099.9\xa0%';
    return (share < 1 || share > 99 ? Math.round(share * 10) / 10 : Math.round(share)) + '\xa0%';
  }
  function listText(names) { return names.length < 2 ? names.join('') : names.slice(0, -1).join(', ') + ' and ' + names[names.length - 1]; }

  // What pointing means to one network, from its tests with several friends: 1: that one comes, -1: that one stays, 0: neither
  function habitOf(tests) {
    var shares = tests.filter(function (test) { return test.friends > 1; }).map(function (test) { return test.thatOne; });
    return Math.min.apply(null, shares) >= FIRM ? 1 : Math.max.apply(null, shares) <= 100 - FIRM ? -1 : 0;
  }

  function showPage(root, data) {
    var layers = exampleNet.load(data.net), net = { compute: layers, places: data.net[0].width }, tests = data.mixed[0], habit = habitOf(tests), few = tests[0], many = tests[tests.length - 1];
    var crowds = tests.map(function (test) { return test.friends; }), friends = few.friends, part = LYING, since = 0, clock = 0, target = -1, comes = [], near = [], turned = 0, side = 1, excuse = 0, hasCalled = false, isAnswered = false, isPointing = false, isFree = false, tallies = {};
    var player, scene, story, news, more, next, again, controls, acts, crowdButtons, results, rows, box;

    function tallyOf() { var key = friends + (isPointing ? 'pointed' : 'called'); return tallies[key] || (tallies[key] = { calls: 0, alone: 0 }); }
    function isBusy() { return part >= CALLING && part <= LIFTING; }
    function helpers() { return FRIENDS.slice(0, friends).filter(function (friend, k) { return comes[k]; }); }
    function enter(next) { part = next; since = 0; }
    function gather(number) {
      friends = number; target = -1; comes = []; turned = 0; hasCalled = isAnswered = false; excuse = -3;
      near = FRIENDS.slice(0, friends).map(function () { return 0; });
      enter(LYING);
      scene.cast(friends);
    }
    function decide() {
      var own = tallyOf(), first;
      comes = answersOf(net, friends, target);
      first = comes.indexOf(true);
      own.calls++;
      if (first < 0) own.alone++; else side = scene.places()[first].x < CENTRE ? 1 : -1;
      excuse += 3;
      enter(first < 0 ? ALONE : RUNNING);
    }
    function call(whom) {
      if (isBusy()) return;
      target = whom; comes = []; hasCalled = true; isAnswered = false; isPointing = whom >= 0;
      enter(CALLING);
      if (player.isPlaying()) player.draw(); else player.play();
    }
    function pointAtAny() { call(Math.floor(Math.random() * friends)); }
    function canPoint() { return !isBusy() && (isFree || (isAnswered && !isPointing && friends === many.friends)); }
    function setFree() {
      isFree = true;
      gather(friends);
      player.draw();
      acts[0].focus({ preventScroll: true });
    }
    // The label of the yellow button and what it does, or null while the visitor watches or plays freely
    function nextStep() {
      var own = tallyOf();
      if (isFree || (hasCalled && !isAnswered)) return null;
      if (!hasCalled) return ['Call for help', function () { call(-1); }];
      if (isPointing) return ['Now choose the number of friends', setFree];
      if (friends < many.friends) return ['Call ten friends', function () { gather(many.friends); call(-1); }];
      return own.alone || own.calls > 2 ? ['Point at one friend', pointAtAny] : ['Call the ten friends again', function () { call(-1); }];
    }
    function advance(seconds) {
      clock += seconds; since += seconds;
      turned = ease(turned, part === LIFTING || part === THANKING ? 1 : 0, seconds * 1.8);
      near = near.map(function (at, k) { return ease(at, comes[k] && part >= RUNNING && part <= THANKING ? 1 : 0, seconds * 1.6); });
      if (part >= THANKING && since > 0.8) isAnswered = true;
      if (since < SECONDS[part]) return;
      if (part === THINKING) decide();
      else if (part === THANKING) enter(SLIPPING);
      else if (part === ALONE || part === SLIPPING) enter(LYING);
      else enter(part + 1);
    }

    // The direction from friend k to a point, for its eyes
    function lookAt(place, x, y) { var far = Math.hypot(x - place.x, y - place.y) || 1; return [(x - place.x) / far, (y - place.y) / far]; }
    function lookOf(k, place) {
      var other, beat = Math.floor(clock / 0.42 + k * 0.37);
      if (part === ALONE) return [(place.x < CENTRE ? -0.9 : 0.9) * Math.cos(since * 1.3), -0.7];
      if (part === THINKING && target >= 0 && k !== target) other = target;
      else if (part === THINKING && target < 0 && friends > 1) other = (k + 1 + (beat * 7 + k * 3) % (friends - 1)) % friends;
      if (other !== undefined) return lookAt(place, scene.places()[other].x, scene.places()[other].y - 20);
      return lookAt(place, CENTRE, GROUND - 10);
    }
    function pointsText(k) {
      if (part === ALONE && since > 0.4 && since < 2.4) return '0';
      return part === THANKING && since > 0.35 ? '+' + (comes[k] ? Math.round((1 - data.cost) * 10) / 10 : 1) : '';
    }
    function friendView(k) {
      var home = scene.places()[k], x = mix(home.x, home.nearX, smooth(near[k])), y = mix(home.y, home.nearY, smooth(near[k])), isRunning = near[k] > 0 && near[k] < 1, toMiddle = x < CENTRE ? 1 : -1;
      var isGlad = part === THANKING, isAlone = part === ALONE, pushes = comes[k] && part === LIFTING, isAsked = target === k && part === THINKING;
      return { x: x, y: y, size: sizeAt(y), clock: clock, look: lookOf(k, { x: x, y: y }), blinks: (clock + k * 0.77) % 3.7 < 0.13,
        hop: isRunning ? 12 * Math.abs(Math.sin(clock * 13)) : isGlad ? 20 * Math.abs(Math.sin(since * 6 + k * 0.7)) : isAsked ? 8 * Math.max(0, 1 - 4 * since) : 0.8 + 0.8 * Math.sin(clock * 2.4 + k * 1.3),
        stride: isRunning ? clock * 16 : 0, lean: isRunning || pushes ? toMiddle * 10 : 1.5 * Math.sin(clock * 1.5 + k), arms: isGlad ? 0.75 + 0.25 * Math.sin(clock * 12 + k) : pushes ? 0.7 : isAlone ? 0.35 : isAsked ? 0.5 : 0,
        joy: isGlad ? 1.6 : isRunning ? 1 : isAlone ? 0.3 : part === LYING ? 0.4 : -0.5, whistles: isAlone && k % 2 === 0, sweats: part === THINKING && (target < 0 || isAsked), points: pointsText(k), rise: 10 * limit(since, 0, 1.5) };
    }
    // The words in the bubbles, with their places
    function wordsNow() {
      var words = [], at = scene.places(), mine = [CENTRE + 112, GROUND - 68], runners;
      function above(k, text) { var view = friendView(k); words.push([text, view.x, view.y - 104 * view.size]); }
      if (part === CALLING) words.push([target < 0 ? 'Help!' : 'You!', mine[0], mine[1]]);
      else if (part === LYING && !hasCalled) words.push(['I am stuck!', mine[0], mine[1]]);
      else if (part === THINKING && target >= 0) above(target, 'Me?');
      else if (part === RUNNING) {
        runners = at.map(function (place, k) { return k; }).filter(function (k) { return comes[k]; });
        above(runners[0], 'I am coming!');
        if (runners.length > 1) above(runners[runners.length - 1], 'Me too!');
      } else if (part === THANKING) words.push(['Thank you!', CENTRE - 122, GROUND - 78, -76]);
      else if (part === SLIPPING && since < 0.7) words.push(['Whoops!', CENTRE, GROUND - 140]);
      else if (part === ALONE) {
        if (since > 0.5 && since < 2.6) above(excuse % friends, friends === 1 ? 'Not today.' : FRIENDS[excuse % friends].says);
        if (since > 1.3 && friends > 2) above((excuse + Math.ceil(friends / 2)) % friends, FRIENDS[(excuse + Math.ceil(friends / 2)) % friends].says);
      }
      return words;
    }

    // More friends, less help: is that what the test of this network shows?
    function isRising() { return tests.every(function (test, k) { return !k || test.called >= tests[k - 1].called - 1; }) && many.called > few.called + 10; }
    function newsText() {
      var those = helpers().map(function (friend) { return 'the ' + friend.name; }), that = target >= 0 && FRIENDS[target].name;
      if (!hasCalled) return isFree ? (friends === 1 ? 'One friend is' : friends + ' friends are') + ' near you. Call, or point at the friend you want.' : 'Only one friend is near you: the ' + FRIENDS[0].name + '.';
      if (part >= CALLING && part < RUNNING) return that ? 'You point at the ' + that + ' …' : friends === 1 ? 'You call. Will the ' + FRIENDS[0].name + ' come?' : 'You call. Each friend looks at the others …';
      if (that && comes[target]) return 'You pointed at the ' + that + ', and the ' + that + ' came' + (those.length > 1 ? ', and ' + (those.length - 1) + ' more' : '') + '.';
      if (that) return 'You pointed at the ' + that + ', but the ' + that + ' stayed. ' + (those.length ? (those.length === 1 ? 'T' + those[0].slice(1) : those.length + ' others') + ' came.' : 'Nobody came.');
      if (!those.length) return friends === 1 ? 'The ' + FRIENDS[0].name + ' stayed.' : 'Nobody came!';
      return listText(those).replace('t', 'T') + ' came.' + (those.length > 1 ? ' One would have been enough.' : '');
    }
    // In the story: why this happened and what the test says. Later: how often it happened to the visitor.
    function moreText() {
      var own = tallyOf(), inTest;
      if (!hasCalled && !isFree) return 'If the ' + FRIENDS[0].name + ' stays, nobody comes. Will it come?';
      if (!hasCalled || (!isAnswered && !isFree)) return '';
      if (isFree) return !own.calls ? '' : (isPointing ? 'Times that you pointed at ' + (friends === 1 ? 'your only friend' : 'one of ' + friends + ' friends') : 'Your calls to ' + friendsText(friends)) + ': ' + own.calls + '. Nobody came: ' + own.alone + (own.alone === 1 ? ' time' : ' times') +
        '. In the test, nobody came in ' + percentText(tests[crowds.indexOf(friends)][isPointing ? 'pointed' : 'called']) + '.';
      if (isPointing) return (habit > 0 ? 'Now each friend knew who should come. ' : '') + 'In the test, the friend you point at came in ' + percentText(many.thatOne) + ' of the calls.' + (isPointingBetter() ? ' So with friends like these, point at one.' : '');
      if (friends === 1) return 'In the test, a single friend came in ' + percentText(100 - few.called) + ' of the calls. Will ten friends be even better?';
      inTest = 'In the test, nobody came in ' + percentText(many.called) + ' of the calls to ten friends';
      if (!isRising()) return inTest + '.';
      return comes.indexOf(true) < 0 ? 'Coming is work, so each friend left it to the others. And they could not ask each other who would come. ' + inTest + '.' :
        'You were lucky! ' + inTest + ': coming is work, so each friend would rather leave it to the others.';
    }
    function isPointingBetter() { return habit > 0 && many.pointed < many.called - 10; }
    function draw() {
      var step = nextStep(), isOnBack = turned < 0.5, isCalling = part === CALLING, love = part === THANKING ? since : -1;
      var calm = part === ALONE ? 0.25 : part === THINKING ? 0.45 : 0.7;
      scene.draw({ isBusy: !canPoint(), isLying: part === LYING && canPoint(), target: part >= CALLING && part <= THINKING ? target : -1, weed: part === ALONE ? since : -1, words: wordsNow(), friends: near.map(function (at, k) { return friendView(k); }),
        tortoise: { turned: smooth(turned), side: side, rock: isOnBack && turned === 0 ? (isCalling ? 9 : 5 * calm) * Math.sin(clock * (isCalling ? 11 : 4)) : 0, kick: turned > 0 ? (part === THANKING ? 0.4 : 0.8) : isCalling ? 1 : calm, clock: clock,
          hop: love > 0.3 ? 16 * Math.abs(Math.sin(love * 6)) : 0, look: part === THANKING ? [-0.6, 0] : [0.7 * Math.sin(clock * 1.4), -0.5], blinks: clock % 3.1 < 0.13, joy: part === THANKING ? 1.5 : -1, love: love } });
      setText(news, newsText());
      setText(more, moreText());
      next.hidden = !step;
      if (step) setText(next, step[0]);
      if (step && hasCalled && document.activeElement === document.body) next.focus({ preventScroll: true });
      again.hidden = !step || !canPoint() || step[1] !== pointAtAny;
      controls.hidden = !isFree;
      results.forEach(function (panel) { panel.hidden = !isFree; });
      acts.forEach(function (button) { button.setAttribute('aria-disabled', isBusy()); });
      examplePage.press(crowdButtons, crowds.indexOf(friends));
      rows.forEach(function (row, k) { row.setAttribute('aria-current', tests[k].friends === friends); });
    }

    function lessonText() {
      return (isRising() ? 'The more friends, the less help: each leaves it to the others.' : 'In this run, more friends did not simply mean less help.') +
        (isPointingBetter() ? ' So point at one!' : habit > 0 ? ' If you point at one, that one comes.' : habit < 0 ? ' And if you point at one, that one stays.' : ' And these friends did not learn what pointing means.');
    }
    // How many networks of a practice have the habit
    function networksWith(practice, habit) { return practice.filter(function (tests) { return habitOf(tests) === habit; }).length; }
    function meaningText() {
      var others = data.neverAlone.length, stays = networksWith(data.neverAlone, -1);
      var parts = [[stays, 'stays'], [networksWith(data.neverAlone, 1), 'comes'], [networksWith(data.neverAlone, 0), 'sometimes comes and sometimes stays']];
      var isClear = networksWith(data.mixed, 1) === data.mixed.length && stays;
      return (isClear ? 'It learned the meaning from calls with only one friend near: if you pointed, you pointed at that one, and if it stayed, nobody came. ' : '') +
        (others === 1 ? 'Another network' : others + ' other networks') + ' never practised with only one friend: ' +
        parts.filter(function (part) { return part[0]; }).map(function (part, k) { return (others === 1 ? 'there ' : 'in ' + part[0] + ' of them ') + (k ? 'it ' : 'the friend you point at ') + part[1]; }).join(', ') + '.' +
        (isClear ? ' So without such calls, a network may learn the opposite.' : '');
    }

    function bar(parent, share, colour) {
      var track = html(parent, 'span', 'tortoise-track');
      track.style.setProperty('--own', colour);
      html(track, 'i').style.width = share + '%';
      html(parent, 'b', '', percentText(share));
    }
    function legend(parent, colour, text) { html(parent, 'span', '', text).style.setProperty('--own', colour); }

    examplePage.heading(root, data.title, 'You are a tortoise, and you lie on your back. One friend is enough to turn you over. But that is work, so each friend hopes that another one comes. Are you better off with one friend near you, or with ten?',
      'Each friend gets 1 point when you are turned over, but a friend who comes loses ' + data.cost + ' for the work. All decide at the same moment and cannot ask each other.');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    player.panels.classList.add('tortoise-panels');
    root.appendChild(player.panels.previousSibling);
    scene = makeScene(html(player.panels, 'section', 'page-panel tortoise-meadow'), function (k) { if (canPoint()) call(k); });
    story = html(player.panels, 'section', 'page-panel tortoise-story');
    box = html(story, 'div', 'tortoise-words');
    box.setAttribute('aria-live', 'polite');
    news = html(box, 'p', 'tortoise-news');
    more = html(box, 'p');
    next = html(story, 'button', 'page-next page-next-fixed');
    next.onclick = function () { nextStep()[1](); };
    again = html(story, 'button', 'tortoise-again', 'Call the ten friends again');
    again.onclick = function () { call(-1); };
    controls = html(story, 'div');
    crowdButtons = examplePage.buttons(html(controls, 'div', 'tortoise-crowd'), 'Friends near you', crowds.map(String), function (n) { gather(crowds[n]); player.draw(); });
    box = html(controls, 'div', 'tortoise-acts');
    acts = [['Call for help', function () { call(-1); }], ['Point at one', pointAtAny]].map(function (act) {
      var button = html(box, 'button', '', act[0]);
      button.onclick = act[1];
      return button;
    });
    results = [examplePage.panel(player.panels, 'var(--blue)', 'How often does nobody come?', count(data.testCalls) + ' test calls for each bar. Short is good: an empty bar means that somebody always came.'),
      examplePage.panel(player.panels, 'var(--line)', 'How did they learn what pointing means?', 'One small neural network decides for each friend: come or stay. It learned only from its points, in ' + count(data.practiceCalls) + ' practice calls. Pointing changes no points, and nobody told the network what it means.')];
    box = html(results[0], 'p', 'tortoise-legend');
    legend(box, 'var(--orange)', 'You call');
    legend(box, 'var(--green)', 'You point at one');
    box = html(results[0], 'ul', 'tortoise-tests');
    rows = tests.map(function (test) {
      var row = html(box, 'li');
      html(row, 'span', 'tortoise-who', friendsText(test.friends));
      bar(row, test.called, 'var(--orange)');
      bar(row, test.pointed, 'var(--green)');
      return row;
    });
    setText(examplePage.lesson(results[0]), lessonText());
    html(results[1], 'p', 'tortoise-note', meaningText());
    examplePage.reference(root, ['Whether to come or to leave it to the others is known as the volunteer’s dilemma: Diekmann (1985), ', ['Volunteer’s Dilemma', 'https://doi.org/10.1177/0022002785029004003'], '.']);
    gather(friends);
    player.draw();
  }

  return { show: showPage };
}());
