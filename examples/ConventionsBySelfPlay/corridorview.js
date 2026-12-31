// Shows robots that pass each other in a corridor: corridorView.show(element, data) is the only entry.
// data is what ConventionsBySelfPlay.lpr writes. startOf, moveOf and step are its procedures Start, Best with View, and Step.
var corridorView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var SAME = 0, DIFFERENT = 1, YOU = 2;                                                               // who meets: two robots of a town, of two towns, or you and a robot
  var COMING = 0, WAITING = 1, WALKING = 2, PASSED = 3, CRASHED = 4;                                    // the parts of a meeting
  var DECISION = 0.36, COMES = 1.5, DIZZY = 2.3;                                                         // seconds: between two steps, to come near, after a crash
  var APPEARS = 12, GONE = -3, TRIES = 3;                                                     // m; m; meetings in a town

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function ease(value, aim, most) { return value + limit(aim - value, -most, most); }
  function mix(from, to, part) { return from + (to - from) * part; }
  function smooth(part) { return part * part * (3 - 2 * part); }

  // ---- the simulation. x[k]: how far robot k stands to its own right of the middle; gap: the distance between them

  function startOf(rules) {
    var c = (2 * Math.random() - 1) * rules.lane;
    return { x: [c, -c], gap: rules.near + (rules.far - rules.near) * Math.random() };
  }

  // -1: a step to its own left, 0: straight on, 1: to its own right
  function moveOf(net, rules, x, gap) {
    var worth = net(new Float32Array([x / rules.wall, gap / 3 - 1])), best = 0;
    if (worth[1] > worth[best]) best = 1;
    if (worth[2] > worth[best]) best = 2;
    return best - 1;
  }

  // The state after both have moved, with result 0: go on, 1: they passed, -1: crash
  function step(rules, state, moves) {
    var x = state.x.map(function (at, k) { return limit(at + moves[k] * rules.aside, -rules.wall, rules.wall); }), gap = state.gap - 2 * rules.ahead;
    var isCrash = Math.abs(gap) < rules.body && Math.abs(x[0] + x[1]) < rules.body;
    return { x: x, gap: gap, result: isCrash ? -1 : gap <= -rules.body ? 1 : 0 };
  }

  // ---- the picture: a camera behind the robot that walks up. Robots are drawn with 100 units for a metre

  var WIDTH = 720, HEIGHT = 460, TOP = 50, CAMERA = 5, FOCUS = 800, EYE = 2.7, HORIZON = 12, WALL = 1.2, NEAREST = -2.7, DARK = '#23282d', STEEL = '#cfd8e0';
  var COLOURS = [['#338ced', '#41597a', '#2f425e'], ['#00a888', '#3f6b62', '#2c4f48'], ['#b48af2', '#5f5482', '#463d63'], ['#eab925', '#7d6a3c', '#5d4e2a'], ['#ee76a5', '#7c4c63', '#5c3649'], ['#93bd3a', '#5b6e3b', '#43522a']];
  var HATS = [
    [['M-32 -1Q0 9 32 -1Q30 8 0 8Q-30 8 -32 -1ZM-20 2C-21 -28 21 -28 20 2Q0 8 -20 2Z', '#5b3f33'], ['M-20 2L-20.500 -5Q0 1 20.500 -5L20 2Q0 8 -20 2Z', '#e9c46a']],
    [['M-18 3L0 -42L18 3Q0 9 -18 3Z', '#ffd23e'], ['M-13 -10L7 -24L10 -17L-16 -2ZM-6 -27L0 -42L4 -32Z', '#e5484d']],
    [['M-28 -4C-28 -34 28 -34 28 -4Z', '#e5484d'], ['M-30 -7H30V5H-30ZM-9 -32A9 9 0 1 0 9 -32A9 9 0 1 0 -9 -32Z', '#fff']],
    [['M-19 4V-10C-36 -14 -28 -38 -13 -31C-6 -45 10 -45 14 -31C31 -38 34 -14 19 -10V4Z', '#fff'], ['M-19 4V-5H19V4Z', '#d5dde4']],
    [['M-23 4L-28 -22L-12 -9L0 -28L12 -9L28 -22L23 4Z', '#ffd23e'], ['M-4 -5L0 -11L4 -5L0 1Z', '#e5484d']],
    [['M-24 4L-19 -32H19L24 4Z', '#7a3fb0'], ['M-32 1H32V8H-32ZM-22 -6L-21 -13H21L22 -6Z', '#26202e']]
  ];

  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round' }); }
  function circle(parent, x, y, r, fill) { return svg(parent, 'circle', { cx: x, cy: y, r: r, fill: fill }); }
  function lookOf(town) { return { colour: COLOURS[town % COLOURS.length][0], hat: HATS[(town + Math.floor(town / COLOURS.length)) % HATS.length] }; }
  function scaleAt(ahead) { return FOCUS / (CAMERA + ahead); }
  // x and up in metres, ahead: metres in front of the robot that walks up
  function point(x, up, ahead) { var s = scaleAt(ahead); return (WIDTH / 2 + x * s).toFixed(1) + ' ' + (HORIZON + (EYE - up) * s).toFixed(1); }
  function quad(a, b, c, d) { return 'M' + a + 'L' + b + 'L' + c + 'L' + d + 'Z'; }
  function onFloor(left, right, from, to) { return quad(point(left, 0, from), point(right, 0, from), point(right, 0, to), point(left, 0, to)); }
  function onWall(side, low, high, from, to) { return quad(point(side * WALL, low, from), point(side * WALL, high, from), point(side * WALL, high, to), point(side * WALL, low, to)); }

  function makeCorridor(parent) {
    var walls, panels, tiles, doors, frames, pictures;
    svg(parent, 'rect', { width: WIDTH, height: HEIGHT, fill: '#1b1f23' });
    walls = path(parent, onWall(-1, 0, 3, NEAREST, APPEARS) + onWall(1, 0, 3, NEAREST, APPEARS), '', { 'class': 'corridor-wall' });
    panels = path(parent, onWall(-1, 0, 0.9, NEAREST, APPEARS) + onWall(1, 0, 0.9, NEAREST, APPEARS), '', { 'class': 'corridor-wall' });
    path(parent, onFloor(-WALL, WALL, NEAREST, APPEARS), '#d9cbb0');
    tiles = path(parent, '', '#c3b192');
    doors = path(parent, '', '#8a5f41', { stroke: '#5e3f2a', 'stroke-width': 3 });
    frames = path(parent, '', '#e2c275');
    pictures = path(parent, '', '#93c3dc');
    path(parent, onWall(-1, 0.88, 0.95, NEAREST, APPEARS) + onWall(1, 0.88, 0.95, NEAREST, APPEARS) + onWall(-1, 0, 0.1, NEAREST, APPEARS) + onWall(1, 0, 0.1, NEAREST, APPEARS), 'rgba(255,255,255,.35)');
    path(parent, quad(point(-WALL, 0, APPEARS), point(-WALL, 3, APPEARS), point(WALL, 3, APPEARS), point(WALL, 0, APPEARS)), '#ffe9b0');
    path(parent, 'M' + point(-WALL, 0, APPEARS) + 'L' + point(-WALL, 3, APPEARS) + 'L' + point(WALL, 3, APPEARS) + 'L' + point(WALL, 0, APPEARS) + 'L' + point(0.7, 0, APPEARS) + 'L' + point(0.7, 1.9, APPEARS) + 'L' + point(-0.7, 1.9, APPEARS) + 'L' + point(-0.7, 0, APPEARS) + 'Z', '#544a45');
    // walked: metres since the page was opened
    return function (town, walked) {
      var floor = '', wood = '', gold = '', blue = '', row, n, from, to;
      for (row = Math.ceil((walked + NEAREST) / 0.5); row * 0.5 - walked < APPEARS - 0.5; row++) {
        for (n = (row % 2 + 2) % 2; n < 6; n += 2) floor += onFloor(-WALL + n * 0.4, -WALL + (n + 1) * 0.4, row * 0.5 - walked, row * 0.5 + 0.5 - walked);
      }
      for (n = Math.ceil((walked + NEAREST) / 2); n * 2 - walked < APPEARS - 1; n++) {
        from = n * 2 - walked; to = from + 0.9;
        [-1, 1].forEach(function (side) {
          if ((n % 2 !== 0) === (side > 0)) wood += onWall(side, 0, 1.9, from, to);
          else { gold += onWall(side, 1.15, 1.85, from, to); blue += onWall(side, 1.22, 1.78, from + 0.09, to - 0.09); }
        });
      }
      tiles.setAttribute('d', floor); doors.setAttribute('d', wood); frames.setAttribute('d', gold); pictures.setAttribute('d', blue);
      walls.setAttribute('fill', COLOURS[town % COLOURS.length][1]); panels.setAttribute('fill', COLOURS[town % COLOURS.length][2]);
    };
  }

  function drawHead(parent, isBack) {
    var parts = { eyes: [], crosses: null, mouth: null };
    path(parent, 'M-33 -104H33V-88H-33Z', '#8b98a5');
    svg(parent, 'rect', { x: -28, y: -120, width: 56, height: 46, rx: 13, fill: STEEL });
    if (isBack) { line(parent, 'M-12 -104H12M-12 -96H12M-12 -88H12', '#93a1ae', 3.5); return parts; }
    svg(parent, 'rect', { x: -23, y: -114, width: 46, height: 34, rx: 9, fill: '#2c3742' });
    parts.eyes = [-10, 10].map(function (x) {
      var eye = svg(parent, 'g', {});
      circle(eye, 0, 0, 7, '#fff');
      return { x: x, eye: eye, pupil: circle(eye, 0, 1, 3.6, DARK) };
    });
    parts.crosses = line(parent, 'M-14 -105L-6 -97M-6 -105L-14 -97M6 -105L14 -97M14 -105L6 -97', '#ffd23e', 3.2);
    parts.mouth = line(parent, '', '#7fe3f0', 2.8);
    return parts;
  }

  function drawHat(parent, look) {
    var hat = svg(parent, 'g', { transform: 'translate(0 -120)' });
    look.hat.forEach(function (part) { path(hat, part[0], part[1]); });
    return hat;
  }

  // A robot with its feet at 0, 0. look.hat is missing for the visitor, who has an antenna and a backpack. Returns draw(view).
  function makeRobot(parent, look, isBack) {
    var robot = svg(parent, 'g', {}), shadow, legs, body, arms, head, face, hat, key, bulb, stars, n;
    shadow = svg(robot, 'ellipse', { cy: 1, rx: 38, ry: 8, fill: 'rgba(0,0,0,.28)' });
    legs = [-14, 14].map(function (x) {
      var leg = svg(robot, 'g', {});
      path(leg, 'M' + (x - 5) + ' -32H' + (x + 5) + 'V-5H' + (x - 5) + 'Z', '#8b98a5');
      path(leg, 'M' + (x - 11) + ' 0Q' + (x - 11) + ' -12 ' + x + ' -12Q' + (x + 11) + ' -12 ' + (x + 11) + ' 0Z', DARK);
      return leg;
    });
    body = svg(robot, 'g', {});
    arms = [line(body, '', '#8b98a5', 9), line(body, '', '#8b98a5', 9)];
    svg(body, 'rect', { x: -29, y: -74, width: 58, height: 50, rx: 12, fill: look.colour });
    path(body, 'M-29 -40H29V-36Q29 -24 17 -24H-17Q-29 -24 -29 -36Z', 'rgba(0,0,0,.16)');
    if (!isBack) {
      svg(body, 'rect', { x: -16, y: -66, width: 32, height: 20, rx: 5, fill: '#f4f6f8' });
      path(body, 'M0 -48C-12 -56 -8 -64 0 -59C8 -64 12 -56 0 -48Z', '#e5484d');
    } else if (look.hat) {
      key = svg(body, 'g', {});
      path(key, 'M-3 -3H3V3H-3ZM-4 0C-10 -14 -24 -10 -24 0C-24 10 -10 14 -4 0ZM4 0C10 -14 24 -10 24 0C24 10 10 14 4 0Z', '#e9c46a', { stroke: '#a5812f', 'stroke-width': 2 });
    } else {
      svg(body, 'rect', { x: -21, y: -76, width: 42, height: 46, rx: 10, fill: '#7a4b2c' });
      svg(body, 'rect', { x: -15, y: -54, width: 30, height: 18, rx: 5, fill: '#955f3a' });
      svg(body, 'rect', { x: -25, y: -88, width: 50, height: 13, rx: 6.5, fill: '#4d9f7c' });
      circle(body, 11, -64, 5.5, '#ffd23e');
      path(body, 'M-14 -70L-4 -68L-6 -59L-16 -61Z', '#fff');
    }
    head = svg(body, 'g', {});
    face = drawHead(head, isBack);
    if (look.hat) hat = drawHat(head, look);
    else { line(head, 'M0 -120V-138', '#8b98a5', 4); bulb = circle(head, 0, -143, 7, '#ffd23e'); }
    stars = svg(robot, 'g', {});
    for (n = 0; n < 4; n++) path(stars, 'M0 -9L2.600 -2.600L9 0L2.600 2.600L0 9L-2.600 2.600L-9 0L-2.600 -2.600Z', '#ffd23e');
    // view: x and ahead in metres, clock and walk (radians), isMoving, isDizzy, greets from 0 to 1, tilt in degrees, glance from -1 to 1
    return { group: robot, draw: function (view) {
      var s = scaleAt(view.ahead) / 100, swing = view.isMoving ? Math.sin(view.walk) : 0, up = view.isMoving ? 2.5 * Math.abs(Math.sin(view.walk)) : 0.8 * Math.sin(view.clock * 2.5);
      var blink = (view.clock + (isBack ? 1 : 0)) % 3.3 < 0.12 ? 0.12 : 1, sway = view.isDizzy ? 6 * Math.sin(view.clock * 9) : 0;
      robot.setAttribute('transform', 'translate(' + (WIDTH / 2 + view.x * 100 * s).toFixed(2) + ' ' + (HORIZON + EYE * 100 * s).toFixed(2) + ') scale(' + s.toFixed(4) + ')');
      shadow.setAttribute('rx', 38 - up);
      legs.forEach(function (leg, k) { leg.setAttribute('transform', 'translate(0 ' + (-9 * Math.max(0, k ? swing : -swing)).toFixed(2) + ')'); });
      body.setAttribute('transform', 'translate(0 ' + (-up).toFixed(2) + ') rotate(' + (view.tilt + sway * 0.5).toFixed(2) + ' 0 -30)');
      head.setAttribute('transform', 'rotate(' + (sway + 1.5 * Math.sin(view.clock * 1.7) + 10 * view.greets).toFixed(2) + ' 0 -76)');
      [-1, 1].forEach(function (side, k) {
        var greeting = side > 0 ? view.greets : 0, x = side * mix(40, 34, greeting), y = mix(-38 + side * 6 * swing, hat ? -128 : -118, greeting);
        arms[k].setAttribute('d', 'M' + side * 29 + ' -64Q' + side * mix(40, 50, greeting) + ' ' + mix(-56, -86, greeting).toFixed(1) + ' ' + x.toFixed(1) + ' ' + y.toFixed(1));
      });
      if (hat) hat.setAttribute('transform', 'translate(' + 12 * view.greets + ' ' + (-120 - 16 * view.greets) + ') rotate(' + (22 * view.greets + 2 * sway).toFixed(2) + ')');
      if (key) key.setAttribute('transform', 'translate(0 -50) scale(' + Math.cos(view.walk * 0.5).toFixed(3) + ' 1)');
      if (bulb) bulb.setAttribute('fill', view.isDizzy ? '#e5484d' : view.greets > 0.3 ? '#7fe36d' : '#ffd23e');
      face.eyes.forEach(function (part) {
        part.eye.setAttribute('transform', 'translate(' + part.x + ' -101) scale(1 ' + blink + ')');
        part.eye.setAttribute('visibility', view.isDizzy ? 'hidden' : 'inherit');
        part.pupil.setAttribute('cx', 2.6 * view.glance);
      });
      if (face.mouth) {
        face.crosses.setAttribute('visibility', view.isDizzy ? 'inherit' : 'hidden');
        face.mouth.setAttribute('d', view.isDizzy ? 'M-7 -87L-3 -90L1 -86L6 -89' : 'M-8 -90Q0 ' + mix(-86, -80, view.greets).toFixed(1) + ' 8 -90');
      }
      stars.setAttribute('visibility', view.isDizzy ? 'inherit' : 'hidden');
      [].forEach.call(stars.childNodes, function (star, k) {
        var turn = view.clock * 5 + k * Math.PI / 2;
        star.setAttribute('transform', 'translate(' + (46 * Math.cos(turn)).toFixed(1) + ' ' + (-148 + 10 * Math.sin(turn)).toFixed(1) + ')');
      });
    } };
  }

  // Returns draw(text, x, y, beside), with the tip of the bubble at x, y. beside: -1 or 1 puts it to the left or the right of x, 0 above it.
  function makeBubble(parent) {
    var bubble = svg(parent, 'g', {}), shape = path(bubble, '', '#fff'), says = svg(bubble, 'text', { 'text-anchor': 'middle', 'class': 'corridor-words' });
    return function (text, x, y, beside) {
      var half = text.length * 8 + 20, middle = limit(x + beside * half, half + 8, WIDTH - half - 8), top = Math.max(TOP + 8, y - 66), tail = limit(x, middle - half + 28, middle + half - 28);
      bubble.setAttribute('visibility', text ? 'visible' : 'hidden');
      if (!text) return;
      setText(says, text);
      says.setAttribute('x', middle); says.setAttribute('y', top + 35);
      shape.setAttribute('d', 'M' + (middle - half) + ' ' + (top + 12) + 'q0 -12 12 -12h' + (2 * half - 24) + 'q12 0 12 12v26q0 12 -12 12H' + (tail + 14) + 'L' + limit(x, middle - half, middle + half) + ' ' + (top + 66) + 'L' + (tail - 14) + ' ' + (top + 50) + 'H' + (middle - half + 12) + 'q-12 0 -12 -12Z');
    };
  }

  function makeScene(parent) {
    var picture = svg(parent, 'svg', { 'class': 'corridor-scene', viewBox: '0 ' + TOP + ' ' + WIDTH + ' ' + (HEIGHT - TOP), role: 'img', 'aria-label': 'Two robots walk towards each other in a narrow corridor' });
    var corridor = makeCorridor(svg(picture, 'g', {})), arrows = svg(picture, 'g', { fill: '#fff', stroke: '#e76624', 'stroke-width': 4, 'stroke-linejoin': 'round' }), stage = svg(picture, 'g', {}), bubbles, robots = [];
    [-1, 1].forEach(function (side) { path(arrows, 'M' + point(side * 0.5, 0, 0.55) + 'L' + point(side * 0.75, 0, 0.55) + 'L' + point(side * 0.75, 0, 0.72) + 'L' + point(side * 1.08, 0, 0.35) + 'L' + point(side * 0.75, 0, -0.02) + 'L' + point(side * 0.75, 0, 0.15) + 'L' + point(side * 0.5, 0, 0.15) + 'Z', '#fff'); });
    bubbles = [makeBubble(picture), makeBubble(picture)];
    return { picture: picture,
      cast: function (looks) {
        stage.textContent = '';
        robots = looks.map(function (look, k) { return makeRobot(stage, look, k === 0); });
      },
      draw: function (view) {
        var isBehind = view.robots[1].ahead < 0, first = robots[isBehind ? 0 : 1].group;
        corridor(view.town, view.walked);
        if (stage.firstChild !== first) stage.insertBefore(first, stage.firstChild);                       // the nearer one is drawn last
        arrows.setAttribute('visibility', view.asks ? 'visible' : 'hidden');
        arrows.setAttribute('opacity', (0.75 + 0.25 * Math.sin(view.clock * 5)).toFixed(2));
        robots.forEach(function (robot, k) { robot.draw(view.robots[k]); });
        bubbles.forEach(function (bubble, k) {
          var at = view.robots[k], s = scaleAt(at.ahead), side = at.x < 0 ? 1 : -1;
          if (k === 0) bubble(view.words[0], WIDTH / 2 + at.x * s + side * 74, HORIZON + (EYE - 0.65) * s, side);
          else bubble(view.words[1], WIDTH / 2 + at.x * s, HORIZON + (EYE - 1.6) * s, 0);
        });
      } };
  }

  // ---- the page

  function count(number) { return number.toLocaleString('en-US'); }
  function countOf(number, name, names) { return count(number) + ' ' + (number === 1 ? name : names); }
  function sideName(side) { return side > 0 ? 'right' : 'left'; }

  function show(root, data) {
    var rules = data.rules, towns = data.towns, nets = towns.map(function (town) { return exampleNet.load(town.net); });
    var habits = towns.map(function (town) { return town.side; });                                         // 1: right, -1: left, 0: no fixed side
    var story = storyTowns(), watched = story.slice(), visits = towns.map(function (town, n) { return n; }).filter(function (n) { return story.indexOf(n) < 0; }).concat(story);
    var who = SAME, meeting, tallies = [0, 1, 2].map(function () { return { meetings: 0, crashes: 0 }; }), isKnown = towns.map(function () { return false; });
    var visited = 0, tries = 0, clock = 0, walk = 0, walked = 0, shown = { x: [0, 0], gap: APPEARS }, player, left, right, box, rule, scene, news, sides, next, number, tally, choice, lesson, notes;

    // The towns that the visitor watches first: two that keep different sides, if there are such. The others are left for him to find out.
    function storyTowns() {
      var first, second = -1;
      for (first = 0; first < towns.length && second < 0; first++) second = habits.findIndex(function (side) { return side * habits[first] < 0; });
      return second < 0 ? [0, 1].slice(0, towns.length) : [first - 1, second];
    }
    // Town numbers of [the one who walks up, the one who comes towards him]; -1 is the visitor.
    function pairOf(turn) {
      var n = watched.length;
      if (who === YOU) return [-1, visits[visited % visits.length]];
      if (who === SAME) return [watched[turn % n], watched[turn % n]];
      return [watched[turn % n], watched[(turn + 1 + Math.floor(turn / n) % (n - 1)) % n]];
    }
    function begin() {
      meeting = { part: COMING, since: 0, side: 0, pair: pairOf(tallies[who].meetings), now: startOf(rules), next: null, from: shown.x[0] };
      shown = { x: [meeting.from, meeting.now.x[1]], gap: APPEARS };
      scene.cast(meeting.pair.map(function (town) { return town < 0 ? { colour: '#e76624' } : lookOf(town); }));
    }
    function enter(part) { meeting.part = part; meeting.since = 0; }
    function decide() {
      var now = meeting.now, moves = meeting.pair.map(function (town, k) { return town < 0 ? meeting.side : moveOf(nets[town], rules, now.x[k], now.gap); });
      meeting.next = step(rules, now, moves);
    }
    function finish(isCrash) {
      tallies[who].meetings++;
      if (isCrash) tallies[who].crashes++;
      meeting.pair.forEach(function (town) { if (town < 0) return;
        isKnown[town] = true;
        if (watched.indexOf(town) < 0) watched.push(town);
      });
      if (who === YOU && (++tries === TRIES || !isCrash)) { visited++; tries = 0; }
      enter(isCrash ? CRASHED : PASSED);
    }
    function takeStep() {
      meeting.now = meeting.next;
      if (meeting.now.result) finish(meeting.now.result < 0);
      else { meeting.since -= DECISION; decide(); }
    }
    function goOn(speed, seconds) {
      shown.gap -= 2 * speed * seconds;
      walked += speed * seconds;
      walk += 9 * seconds;
      if (shown.gap < GONE) begin();
    }
    function advance(seconds) {
      var part, before = shown.gap, away;
      clock += seconds;
      meeting.since += seconds;
      if (meeting.part === COMING) {
        part = smooth(Math.min(1, meeting.since / COMES));
        shown.x = [mix(meeting.from, meeting.now.x[0], part), meeting.now.x[1]];
        shown.gap = mix(APPEARS, meeting.now.gap, part);
        walked += (before - shown.gap) / 2;
        walk += 14 * seconds;
        if (part === 1) enter(WAITING);
      }
      if (meeting.part === WAITING && (who !== YOU || meeting.side)) { enter(WALKING); decide(); }
      if (meeting.part === WALKING) {
        if (meeting.since >= DECISION) takeStep();
        if (meeting.part === WALKING) {
          part = meeting.since / DECISION;
          shown.x = meeting.now.x.map(function (x, k) { return mix(x, meeting.next.x[k], part); });
          shown.gap = mix(meeting.now.gap, meeting.next.gap, part);
          if (meeting.next.result < 0 && before >= rules.body) shown.gap = Math.max(rules.body, shown.gap);
          walked += (before - shown.gap) / 2;
          walk += Math.PI / DECISION * seconds;
        }
      } else if (meeting.part === PASSED) goOn(meeting.since < 0.8 ? 0.2 : 1.3, seconds);
      else if (meeting.part === CRASHED && meeting.since < DIZZY) { if (shown.gap > 0) shown.gap = ease(shown.gap, 1, 1.5 * seconds); }
      else if (meeting.part === CRASHED) {
        away = shown.x[0] + shown.x[1] < 0 ? -0.75 : 0.75;                                               // then they squeeze past each other
        shown.x = shown.x.map(function (x) { return ease(x, away, 1.2 * seconds); });
        if (Math.abs(shown.x[0] + shown.x[1]) >= rules.body) goOn(1.4, seconds); else walk += 9 * seconds;
      }
    }

    function saysAfterCrash(k) {
      var pair = meeting.pair, own = habits[pair[k]], other = pair[1 - k] < 0 ? meeting.side : habits[pair[1 - k]];
      return pair[k] >= 0 && own && own !== other ? 'We keep ' + sideName(own) + '!' : 'Oops!';
    }
    function asks() { return who === YOU && meeting.part <= WAITING && !meeting.side; }
    function words() {
      if (meeting.part === CRASHED && meeting.since > 0.3 && meeting.since < DIZZY) return [saysAfterCrash(0), saysAfterCrash(1)];
      return [asks() && !tallies[YOU].meetings ? 'This is you' : '', meeting.part === PASSED && meeting.since < 1 ? 'Good day!' : ''];
    }
    function habitText(town) { return habits[town] ? 'keeps ' + sideName(habits[town]) : 'has no fixed side'; }
    function visitorNews(town) {
      var result = 'Town ' + (town + 1) + ' ' + habitText(town);
      if (meeting.part === PASSED) return 'You passed. ' + result + (habits[town] === meeting.side ? ', like you.' : '.');
      if (meeting.part === CRASHED) return 'Crash! ' + result + '.' + (tries && habits[town] ? ' Now you know. Try again.' : '');
      if (meeting.side) return 'You keep ' + sideName(meeting.side) + ' …';
      return 'You are in town ' + (town + 1) + (isKnown[town] ? ', which ' + habitText(town) + '.' : '. Nobody has told you its side.') + ' Which side do you keep?';
    }
    function newsText() {
      var one = meeting.pair[0], other = meeting.pair[1], name = 'town ' + (one + 1), isOver = meeting.part >= PASSED, result = meeting.part === CRASHED ? 'Crash! ' : 'They pass. ';
      if (who === YOU) return visitorNews(other);
      if (!isOver) return who === SAME ? 'Two robots of ' + name + ' meet. Will they pass?' : 'A robot of ' + name + ' meets a robot of town ' + (other + 1) + ' …';
      if (who === SAME) return result + 'Both are from ' + name + ', which ' + habitText(one) + '.';
      if (habits[one] && habits[one] === habits[other]) return result + 'Both towns keep ' + sideName(habits[one]) + '.';
      return result + 'Town ' + (one + 1) + ' ' + habitText(one) + ', town ' + (other + 1) + ' ' + habitText(other) +
        (meeting.part === CRASHED && habits[one] && habits[other] ? ': the same wall.' : '.');
    }
    function draw() {
      var part = meeting.part, isDizzy = part === CRASHED && meeting.since < DIZZY, isMoving = part !== WAITING && !isDizzy, own = tallies[who];
      var greets = part === PASSED ? limit(4 * meeting.since, 0, 1) * limit(3 * (1.3 - meeting.since), 0, 1) : 0, jolt = isDizzy ? 12 * Math.max(0, 1 - 3 * meeting.since) : 0;
      function robotView(k) {
        var sign = k ? -1 : 1, lean = part === WALKING ? 5 * sign * (meeting.next.x[k] - meeting.now.x[k]) / rules.aside : 0;
        return { x: sign * shown.x[k], ahead: k ? shown.gap : 0, clock: clock, walk: walk + k, isMoving: isMoving, isDizzy: isDizzy, greets: greets, tilt: lean - sign * jolt,
          glance: part === WAITING ? Math.sin(clock * 1.6) : lean / 5 };
      }
      scene.draw({ town: meeting.pair[1], walked: walked, clock: clock, asks: asks(), robots: [robotView(0), robotView(1)], words: words() });
      setText(news, newsText());
      setText(number, count(own.crashes));
      setText(tally, (own.crashes === 1 ? 'crash' : 'crashes') + (own.meetings ? ' in ' + countOf(own.meetings, 'meeting', 'meetings') + (who === YOU ? ' of yours.' : ' that you watched.') : ' so far.'));
      sides.forEach(function (button, n) { button.setAttribute('aria-pressed', who === YOU && meeting.side === (n ? 1 : -1)); button.setAttribute('aria-disabled', who === YOU && part >= PASSED); });
      notes.forEach(function (note, town) {
        setText(note.habit, isKnown[town] ? habitText(town) : 'keeps ?');
        note.item.setAttribute('aria-current', meeting.pair.indexOf(town) >= 0);
      });
      examplePage.press(choice.buttons, who);
      choice.buttons.forEach(function (button, n) {
        button.hidden = !choice.isOffered[n];
        if (n !== YOU) setText(choice.results[n], tallies[n].meetings ? choice.tests[n] : '?');            // the result comes after he has seen one meeting
      });
      setText(rule, who === YOU ? 'You are the orange robot, a visitor. You can see the other one step aside, and you may change your side on the way.' :
        'Left and right are each walker’s own: what is right for one is left for the other. A robot knows how far away the other one is, but not on which side it walks.');
      sides[0].parentNode.hidden = who !== YOU;
      next.parentNode.hidden = who === YOU;
      next.hidden = !own.meetings;
      setText(next, following() === DIFFERENT ? 'Next: robots of different towns' : 'Next: you meet a robot');
      scene.picture.style.cursor = who === YOU ? 'pointer' : '';
      setText(lesson, lessonText());
    }
    function show() { if (player.isPlaying()) player.draw(); else player.play(); }
    // The visitor may also change his mind on the way.
    function keep(side) {
      if (who !== YOU || meeting.part >= PASSED) return;
      meeting.side = side;
      show();
    }
    function choose(chosen) { who = chosen; choice.isOffered[who] = true; begin(); show(); }
    // The next step of the story after robots that the visitor only watched.
    function following() { return who === SAME && towns.length > 1 ? DIFFERENT : YOU; }

    // Crashes and meetings of the test, for the pairs of towns that belongs(i, j) picks.
    function tested(belongs) {
      var sum = { crashes: 0, meetings: 0 };
      data.crashes.forEach(function (row, i) { row.forEach(function (crashes, j) { if (belongs(i, j)) { sum.crashes += crashes; sum.meetings += data.tests; } }); });
      return sum;
    }
    function testText(belongs) { var sum = tested(belongs); return count(sum.crashes) + ' of ' + count(sum.meetings); }
    function crashesText(name, sum) { return sum.meetings ? name + ': ' + countOf(sum.crashes, 'crash', 'crashes') + ' in ' + count(sum.meetings) + ' meetings. ' : ''; }
    // The result of the test comes after the visitor has seen a meeting of that kind.
    function lessonText() {
      var unlike = tested(function (i, j) { return habits[i] * habits[j] < 0; }), alike = tested(function (i, j) { return i !== j && habits[i] * habits[j] > 0; });
      if (who === SAME) return tallies[SAME].meetings ? data.home : 'They learned to pass at home. Does it work?';
      if (who === YOU) return tallies[YOU].meetings ? data.conclusion : 'Now you are the stranger. No town has practised with you.';
      if (!tallies[DIFFERENT].meetings) return 'Each of them has practised only at home.';
      return crashesText('Towns with different sides', unlike) + crashesText('Towns with the same side', alike) +
        (!unlike.meetings ? data.conclusion : 2 * unlike.crashes > unlike.meetings ? 'Practice at home did not prepare them for this.' : '');
    }
    function learningText() {
      var crashes = towns.map(function (town) { return town.learningCrashes; }), least = Math.min.apply(null, crashes), most = Math.max.apply(null, crashes);
      return 'Nobody told a town which side to keep. ' + (towns.length > 1 ? 'Each town' : 'The town') + ' practised ' + count(data.lessons) + ' meetings and crashed ' + count(least) + (least === most ? '' : ' to ' + count(most)) + ' times on the way.';
    }

    examplePage.heading(root, data.title, data.problem, data.solver);
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    player.panels.classList.add('corridor-panels');
    left = examplePage.panel(player.panels, 'var(--line)', 'The corridor', '');
    rule = left.querySelector('.page-rule');
    right = examplePage.panel(player.panels, 'var(--line)', 'Who meets in the corridor?', 'Crashes in a test after the practice. Fewer is better.');
    scene = makeScene(left);
    news = html(left, 'p', 'corridor-news');
    news.setAttribute('aria-live', 'polite');
    box = html(left, 'div', 'corridor-sides');
    sides = ['◀ Keep left', 'Keep right ▶'].map(function (label, n) {
      var button = html(box, 'button', '', label);
      button.onclick = function () { keep(n ? 1 : -1); };
      return button;
    });
    next = html(html(left, 'div', 'corridor-step'), 'button', 'page-next');
    next.onclick = function () { choose(following()); };
    scene.picture.addEventListener('click', function (event) {
      var box = scene.picture.getBoundingClientRect();
      keep(event.clientX < box.left + box.width / 2 ? -1 : 1);
    });
    root.addEventListener('keydown', function (event) {
      var side = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (side && !event.altKey && !event.ctrlKey && !event.metaKey) { event.preventDefault(); keep(side); }
    });
    left = html(left, 'div', 'corridor-row');
    number = html(left, 'b');
    tally = html(left, 'p');
    choice = examplePage.cards(right, 'Who meets in the corridor', [
      { name: 'Robots of the same town', rule: 'They practised together.', colour: 'var(--green)' },
      { name: 'Robots of different towns', rule: 'Each keeps the side of its own town.', colour: 'var(--blue)' },
      { name: 'You and a robot', rule: towns.length > story.length ? 'Find out which side its town keeps.' : 'Will you pass?', colour: 'var(--orange)' }], choose);
    choice.tests = [testText(function (i, j) { return i === j; }), testText(function (i, j) { return i !== j; })];
    choice.isOffered = [true, false, false];
    lesson = examplePage.lesson(right);
    html(right, 'p', 'corridor-note', learningText());
    left = html(right, 'ul', 'corridor-towns');
    left.setAttribute('aria-label', 'The side of each town, as far as you have seen it');
    notes = towns.map(function (town, n) {
      var item = html(left, 'li'), head = svg(item, 'svg', { viewBox: '-46 -166 92 94', 'aria-hidden': 'true' }), face;
      svg(head, 'rect', { x: -46, y: -166, width: 92, height: 94, rx: 14, fill: lookOf(n).colour });
      face = drawHead(head, false);
      face.eyes.forEach(function (part) { part.eye.setAttribute('transform', 'translate(' + part.x + ' -101)'); });
      face.crosses.remove();
      face.mouth.setAttribute('d', 'M-8 -90Q0 -84 8 -90');
      drawHat(head, lookOf(n));
      html(item, 'b', '', 'Town ' + (n + 1));
      return { item: item, habit: html(item, 'span') };
    });
    begin();
    player.draw();
  }

  return { show: show };
}());
