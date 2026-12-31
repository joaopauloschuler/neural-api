// Shows a crane that cracks an egg with a wrecking ball: eggView.show(element, data) is the only entry.
// data is what CrackThisEgg.lpr writes. The swing, the egg and their numbers are those of Try_ in that program.
var eggView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var GRAVITY = 9.81, TROLLEY = 3000, BALL = 2000, PUSH = 4000, ROPE = 6;                      // kg, N, m
  var DT = 0.001, TICK_STEPS = 50, ARRIVE = 10, WATCH = 12;                                    // seconds
  var WEAK = 400, STRONG = 900, STIFF = 1 / (1 / 1e6 + 1 / 2e5), REST = 0.1;                   // N and N/m
  var AIM = 0.01, GENTLE_DEPTH = 0.02, SMASH_DEPTH = 0.05, EASY = 0.8 * PUSH / (TROLLEY + BALL);         // m; m/s2
  var VISITOR_SPEED = 1, VISITOR_CRAWL = 0.03;                                                 // m/s

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  // The front of the ball, seen from the shell, and its speed. x and v: trolley; a and w: angle of the rope and its rate.
  function placeOf(now) { return now.x + ROPE * Math.sin(now.a); }
  function speedOf(now) { return now.v + ROPE * now.w * Math.cos(now.a); }

  // How far the ball swings to each side, in m, when the trolley stands still.
  function swingOf(now) { return ROPE * Math.hypot(now.a, now.w / Math.sqrt(GRAVITY / ROPE)); }

  function newEgg() {
    var wide = 0.1 + 0.2 * Math.random(), phase = 2 * Math.PI * Math.random();
    return { start: { x: -8 - 2 * Math.random(), v: 0, a: wide * Math.sin(phase), w: wide * Math.sqrt(GRAVITY / ROPE) * Math.cos(phase) },
      strength: WEAK + (STRONG - WEAK) * Math.random() };
  }

  function makeNetworkDriver(network) {
    return function (now, seconds) {
      var t = Math.min(seconds, ARRIVE), place = placeOf(now), speed = speedOf(now), tanh = Math.tanh;
      return PUSH * tanh(network([now.x / 5, now.v / 2, tanh(2 * now.x), 2 * t / ARRIVE - 1, Math.exp((t - ARRIVE) / 1.5), 3 * now.a, 3 * now.w, place / 5, speed / 2,
        tanh(2 * place), tanh(4 * speed), tanh(15 * place), tanh(15 * speed), tanh(15 * now.a), tanh(15 * now.w)])[0]);
    };
  }
  // As fast as it can to the goal, but not faster than fastest (m/s), and brakes in time. The ball does not come into it.
  function driveTo(goal, now, fastest) {
    var way = goal - now.x, speed = Math.min(fastest, Math.sqrt(2 * EASY * Math.abs(way)) * Math.min(1, Math.abs(way) * 4));
    return limit(20000 * (Math.sign(way) * speed - now.v), -PUSH, PUSH);
  }
  // The visitor's trolley is slower than the others, and on its last 60 cm to the egg it crawls. goal: null for the brake.
  function driveForVisitor(goal, now) {
    if (goal === null) return limit(-20000 * now.v, -PUSH, PUSH);
    return driveTo(goal, now, goal > now.x ? limit(0.3 * (-0.6 - now.x), VISITOR_CRAWL, VISITOR_SPEED) : VISITOR_SPEED);
  }

  // One egg. driver(now, seconds) returns the push in N; step() moves everything by DT.
  function makeTry(egg, driver) {
    var one = { now: Object.assign({}, egg.start), strength: egg.strength, steps: 0, push: 0, touch: null, depth: -99, brokenAt: null };
    one.seconds = function () { return one.steps * DT; };
    one.step = function () {
      var now = one.now, place = placeOf(now), shell = 0;
      if (one.steps % TICK_STEPS === 0) one.push = driver(now, one.seconds());
      one.depth = Math.max(one.depth, place);
      if (place > 0) {
        if (one.touch === null) one.touch = speedOf(now);
        if (one.brokenAt === null) {
          shell = STIFF * place;
          if (shell >= egg.strength) one.brokenAt = one.seconds();
        }
        if (one.brokenAt !== null) shell = REST * egg.strength;
      }
      move(now, one.push, shell);
      one.steps++;
    };
    // The trolley is held, and the ball swings below it.
    one.wait = function () { move(one.now, null, 0); };
    return one;
  }
  function move(now, push, shell) {
    var sin = Math.sin(now.a), cos = Math.cos(now.a), pull = BALL * sin * (ROPE * now.w * now.w + GRAVITY * cos);
    var speedUp = push === null ? 0 : (push + pull - shell * sin * sin) / (TROLLEY + BALL * sin * sin);
    now.v += DT * speedUp;
    now.w -= DT * (speedUp * cos + GRAVITY * sin + shell * cos / BALL) / ROPE;
    now.x += DT * now.v;
    now.a += DT * now.w;
  }

  // ---- the picture, in centimetres: the shell begins at 0, 0 and the ball hangs with its middle at height 0
  var RADIUS = 39, CREAM = '#fbeed3', YOLK = '#ffb01f', DARK = '#20262b', STEEL = '#6d7a84', CRANE = '#f4b41a', LINES = '#8a5a00';
  var GREEN = '#14c9a4', ORANGE = '#ff7a33', LEFT_END = -11.4, RIGHT_END = 1.7;                 // m, how far the visitor can drive
  var SCENE = { left: -1240, top: -780, width: 1580, height: 1040 }, NEAR = { left: -17, top: -17, width: 50, height: 33 };
  var CRATE = 45, GROUND = 150, POST = 8;

  function shape(parent, path, fill, stroke, width) {
    return svg(parent, 'path', { d: path, fill: fill || 'none', stroke: stroke || 'none', 'stroke-width': width || 0, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' });
  }
  function box(parent, left, top, width, height, fill, radius) {
    return svg(parent, 'rect', { x: left, y: top, width: width, height: height, rx: radius || 0, fill: fill });
  }
  function write(parent, x, y, size, colour, anchor, text) {
    var words = svg(parent, 'text', { x: x, y: y, 'text-anchor': anchor, 'font-size': size, 'font-weight': 700, fill: colour, 'font-family': 'system-ui,sans-serif' });
    words.textContent = text;
    return words;
  }
  function setVisible(element, isVisible) { element.setAttribute('visibility', isVisible ? 'visible' : 'hidden'); }
  function lattice(left, right, top, bottom, step) {
    var path = 'M' + left + ' ' + bottom, x, n = 0;
    for (x = left + step; x <= right; x += step) path += 'L' + x + ' ' + (n++ % 2 ? bottom : top);
    return path;
  }
  function makePicture(parent, view, className, label) {
    return svg(parent, 'svg', { 'class': className, role: 'img', 'aria-label': label, viewBox: [view.left, view.top, view.width, view.height].join(' ') });
  }

  function drawSite(parent) {
    var n, m, x, mast = '';
    [[-1000, -690, 1], [-420, -735, 0.8], [60, -560, 1.1]].forEach(function (cloud) {
      shape(parent, 'M-90 0a34 34 0 0 1 30 -46a52 52 0 0 1 96 -14a40 40 0 0 1 56 60Z', 'rgba(255,255,255,.75)').setAttribute('transform', 'translate(' + cloud[0] + ' ' + cloud[1] + ') scale(' + cloud[2] + ')');
    });
    shape(parent, 'M-1240 150V-120h110v-90h90v150h80v-70h120v110h90v-190h70v-40h60v230h110v-90h130v60h90v-130h100v170h80v-60h120v80h110v-150h110V150Z', '#a9c3d2');
    for (n = 0; n < 4; n++) {                                                 // a house without walls
      box(parent, -1130, -330 + 120 * n, 560, 16, '#b9aea1');
      for (m = 0; m < 5; m++) box(parent, -1115 + 128 * m, -330 + 120 * n, 16, 120, '#c9bfb2');
    }
    for (m = 0; m < 5; m++) shape(parent, 'M' + (-1111 + 128 * m) + ' -330v-34m8 34v-28', '', '#9a6b4f', 3);
    box(parent, -1240, GROUND, 1580, 150, '#b08b5e');
    box(parent, -1240, GROUND, 1580, 8, '#c9a676');
    for (x = -540; x < -120; x += 105) {                                       // a barrier
      box(parent, x, 84, 100, 22, '#f5f5f0', 4);
      shape(parent, 'M' + (x + 12) + ' 106l14 -22h18l-14 22ZM' + (x + 56) + ' 106l14 -22h18l-14 22Z', '#d9402f');
      shape(parent, 'M' + (x + 14) + ' 106v44m72 -44v44', '', '#7b848b', 6);
    }
    shape(parent, 'M-830 150L-740 108Q-690 84 -640 112L-570 150Z', '#c79c68');
    for (n = GROUND; n > -690; n -= 70) mast += 'M250 ' + n + 'L310 ' + (n - 70) + 'M310 ' + n + 'L250 ' + (n - 70) + 'M250 ' + n + 'h60';
    shape(parent, mast, '', CRANE, 7);
    shape(parent, 'M250 150V-775M310 150V-775', '', CRANE, 13);
    shape(parent, lattice(-1280, 380, -715, -655, 40), '', CRANE, 7);
    shape(parent, 'M-1280 -715H380M-1280 -655H380', '', CRANE, 12);
  }

  // The trolley with its cab and an ostrich in it. Its rope begins at 0, -600.
  function drawTrolley(parent) {
    var g = svg(parent, 'g', {}), n;
    box(g, -172, -632, 100, 116, '#d9402f', 12);
    box(g, -164, -622, 84, 66, '#cfe9f5', 6);
    shape(g, 'M-122 -556Q-116 -578 -124 -596', '', '#e8b7a6', 9);
    svg(g, 'ellipse', { cx: -119, cy: -600, rx: 15, ry: 11, fill: '#e8b7a6' });
    shape(g, 'M-108 -604L-88 -597L-108 -592Z', '#e58a2e');
    svg(g, 'circle', { cx: -114, cy: -603, r: 4.5, fill: '#fff' });
    svg(g, 'circle', { cx: -113, cy: -603, r: 2.4, fill: '#111' });
    shape(g, 'M-138 -609a20 15 0 0 1 38 -1Z', '#ffd23e');
    box(g, -80, -648, 150, 34, '#4b565e', 6);
    for (n = -58; n <= 50; n += 54) svg(g, 'circle', { cx: n, cy: -653, r: 12, fill: DARK });
    svg(g, 'circle', { cx: 0, cy: -606, r: 15, fill: STEEL });
    return g;
  }

  function drawBall(parent, id) {
    var g = svg(parent, 'g', {}), shine = svg(svg(g, 'defs', {}), 'radialGradient', { id: id, cx: 0.36, cy: 0.3, r: 0.75 });
    [[0, '#9aa7b0'], [0.35, '#59656e'], [1, '#1c2226']].forEach(function (stop) { svg(shine, 'stop', { offset: stop[0], 'stop-color': stop[1] }); });
    box(g, -9, -52, 18, 18, DARK, 5);
    svg(g, 'circle', { cx: 0, cy: 0, r: RADIUS, fill: 'url(#' + id + ')' });
    write(g, 0, 11, 30, '#e9edf0', 'middle', '2 t');
    g.yolk = shape(g, 'M' + RADIUS + ' 0Q40 -7 37 -10Q30 -13 32 -4Q28 1 33 4Q32 14 34 17Q36 14 36 9Q40 6 ' + RADIUS + ' 0Z', YOLK);
    return g;
  }

  // The egg in its cup, with a cushion behind it. Returns draw(one, whether the shell is lost, seconds since then).
  function drawEgg(parent) {
    var stand = svg(parent, 'g', {}), egg = svg(stand, 'g', {}), pieces = [], n, hole, cracks;
    box(stand, 5, 13, 6, CRATE - 13, STEEL, 1);
    shape(stand, 'M12 11H16V-9', '', STEEL, 1.6);
    box(stand, 12.9, -9.5, 2.6, 17, '#c8452f', 1.2);
    stand.appendChild(egg);
    shape(egg, 'M6.5 -8.4C10.3 -8.4 13 -2.6 13 1.4C13 5.6 10.2 8.2 6.5 8.2S0 5.6 0 1.4C0 -2.6 2.7 -8.4 6.5 -8.4Z', CREAM, '#b99f6f', 0.25);
    shape(egg, 'M8.8 -5.2Q11 -2.4 11 1', '', '#fff', 0.9);
    shape(egg, 'M4.8 5.7h.1M8.2 4h.1M6 -5h.1M9.6 -1h.1M7 .6h.1M4.6 -2h.1', '', '#d9c08e', 0.5);
    cracks = shape(egg, 'M1 -2.6L3.3 -3.6L4.2 -5.6L6 -6.3M1.2 -.4L4 -.9L5.4 .8L7.8 .2L9.2 1.6M1 2.2L3 3.2L3.6 5L5.8 5.6M4 -.9L5.2 -2.8L7.4 -3M3 3.2L5 2.8', '', '#5b3b22', 0.32);
    hole = shape(egg, '', '#8d4f16', '#5b3b22', 0.25);
    shape(stand, 'M.9 5.2Q1.6 11.6 5.4 12.4V14H10.8V12.4Q12.6 11.6 13 5.2Q7 8.6 .9 5.2Z', '#3f8fd0', '#1f5c8d', 0.3);
    for (n = 0; n < 26; n++) {
      pieces.push({ element: n % 3 === 2 ? svg(parent, 'circle', { r: 0.7 + 1.1 * chance(n, 1), fill: n % 2 ? YOLK : '#fff8e6' }) :
        shape(parent, 'M-1.6 -1L.6 -1.7L1.8 .3L-.3 1.6Z', CREAM, '#b99f6f', 0.2), forward: 0.3 + 1.1 * chance(n, 2), up: 60 + 230 * chance(n, 3), spin: 900 * (chance(n, 4) - 0.5), x: 2 + 9 * chance(n, 5), y: 12 * (chance(n, 6) - 0.5) });
    }
    return function (one, isLost, seconds) {
      var deep = limit(one.depth * 100, 0, 5), half = 8.3 * Math.sqrt(1 - Math.pow((deep - 6.5) / 6.5, 2)) || 0, isBroken = one.brokenAt !== null;
      var give = isBroken ? 0 : limit(placeOf(one.now) * 100, 0, 1);
      egg.setAttribute('visibility', isLost ? 'hidden' : 'inherit');
      setVisible(cracks, isBroken && !isLost);
      setVisible(hole, isBroken && !isLost);
      if (isBroken) hole.setAttribute('d', 'M-.2 ' + -half + 'L' + deep + ' ' + -half * 0.7 + 'L' + deep * 0.75 + ' ' + -half * 0.35 + 'L' + deep * 1.1 + ' 0L' + deep * 0.8 + ' ' + half * 0.4 + 'L' + deep + ' ' + half * 0.75 + 'L-.2 ' + half + 'Z');
      stand.setAttribute('transform', isLost ? 'rotate(' + limit(140 * (one.depth - SMASH_DEPTH), 0, 82).toFixed(1) + ' ' + POST + ' ' + CRATE + ')' : 'translate(' + give.toFixed(2) + ' 0)');
      pieces.forEach(function (piece) {
        var speed = 40 + 100 * limit(one.touch || 0, 0, 3), x = piece.x + piece.forward * speed * seconds, y = piece.y - piece.up * (0.3 + speed / 200) * seconds + 490 * seconds * seconds;
        setVisible(piece.element, isLost && y < GROUND);
        if (isLost) piece.element.setAttribute('transform', 'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ') rotate(' + (piece.spin * seconds).toFixed(0) + ')');
      });
    };
  }
  // The same number from 0 to 1 for the same piece, so that both pictures show the same splash.
  function chance(n, kind) { return Math.abs(Math.sin(n * 12.9898 + kind * 78.233) * 43758.5453) % 1; }

  // A sparrow on a pole that watches the egg. Returns draw(seconds of the visitor, whether it is glad, seconds since it fled or null).
  function drawSparrow(parent) {
    var pole = box(parent, 24.4, 9.5, 1.6, CRATE - 9.5, '#8a5f35', 0.5), bird = svg(parent, 'g', {}), lid, wing;
    shape(bird, 'M4.5 -.5L10.5 1.6L9.8 3L3.6 2Z', '#5f3d22');
    svg(bird, 'ellipse', { cx: 0.8, cy: -0.2, rx: 5, ry: 3.8, fill: '#c9a477' });
    wing = shape(bird, 'M-1 -1.6Q4.6 -3 7 .9Q2.6 2.6 -1 -1.6Z', '#7a4d2a');
    svg(bird, 'circle', { cx: -2.6, cy: -4.4, r: 3, fill: '#a86f3d' });
    svg(bird, 'ellipse', { cx: -3.3, cy: -3.4, rx: 1.9, ry: 1.6, fill: '#efe0c6' });
    shape(bird, 'M-5.2 -5L-7.6 -4.1L-5.2 -3.5Z', '#3b3b3b');
    svg(bird, 'circle', { cx: -3.7, cy: -4.9, r: 0.62, fill: '#111' });
    lid = svg(bird, 'circle', { cx: -3.7, cy: -4.9, r: 0.72, fill: '#a86f3d' });
    shape(bird, 'M0 3.4v2.6M1.8 3.4v2.6', '', '#d98b3a', 0.5);
    return function (clock, isGlad, fled) {
      var hop = isGlad ? 2.6 * Math.abs(Math.sin(7 * clock)) : 0, x = 25, y = 3.6 - hop;
      setVisible(lid, clock % 3.1 < 0.13);
      if (fled !== null) { x += 60 * fled * fled + 22 * fled; y -= 46 * fled; }
      wing.setAttribute('transform', fled === null ? '' : 'rotate(' + (-50 + 50 * Math.sin(30 * fled)).toFixed(0) + ' -1 -1.6)');
      bird.setAttribute('transform', 'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ')');
    };
  }

  // Both pictures: the whole site, and the egg from close by.
  function makePictures(siteParent, nearParent) {
    var site = makePicture(siteParent, SCENE, 'egg-site', 'A crane with a swinging ball, and an egg'), near = makePicture(nearParent, NEAR, 'egg-near', 'The egg from close by');
    var arrow, swing, swingText, rope, trolley, views, ring, splash, slow, marks;
    drawSite(site);
    trolley = drawTrolley(site);
    arrow = shape(site, '');
    swing = shape(site, '', '', '#fff', 9);
    swingText = write(site, 0, 243, 50, '#fff', 'middle', '');
    swingText.setAttribute('style', 'paint-order:stroke;stroke:#5a4326;stroke-width:9');
    rope = shape(site, '', '', DARK, 6);
    box(near, NEAR.left, NEAR.top, NEAR.width, NEAR.height, '#bcd9e8');
    shape(near, 'M-17 16V3h9v-7h8v9h9v-14h7v6h9v-8h8V16Z', '#a5c4d6');
    views = [site, near].map(function (picture, n) {
      if (n === 0) {
        box(picture, -24, CRATE, 84, GROUND - CRATE, '#a8743d', 3);
        shape(picture, 'M-20 ' + (CRATE + 5) + 'h76v95h-76ZM-20 ' + (CRATE + 5) + 'l76 95', '', '#6f4820', 6);
      }
      var bird = drawSparrow(picture), egg = drawEgg(picture), ball = drawBall(picture, 'egg-iron-' + n);
      return { bird: bird, egg: egg, ball: ball };
    });
    ring = svg(site, 'circle', { cx: 8, cy: 0, r: 34, fill: 'none', stroke: '#fff', 'stroke-width': 6 });
    splash = svg(near, 'g', {});
    shape(splash, 'M8 -7C12 -13 17 -8 21 -10C28 -13 29 -5 26 -2C24 1 30 5 25 8C20 11 18 5 14 8C9 12 3 8 6 3C8 0 3 -2 8 -7Z', '#fffaf0');
    svg(splash, 'circle', { cx: 16.5, cy: -1.5, r: 5, fill: YOLK });
    shape(splash, 'M13.4 -2.6Q14 -4.8 16 -5', '', '#ffe2a0', 0.9);
    [[3, -8, 0.9], [29.5, 10, 1.1], [1.5, 7, 0.6]].forEach(function (drop) { svg(splash, 'circle', { cx: drop[0], cy: drop[1], r: drop[2], fill: '#fffaf0' }); });
    slow = write(near, -15.5, 14.2, 2.2, '#fff', 'start', 'slow motion');
    slow.setAttribute('style', 'paint-order:stroke;stroke:#20262b;stroke-width:.6');
    marks = svg(near, 'g', {});
    [[GENTLE_DEPTH, '2 cm', '#087f68', 'end', 0.7], [SMASH_DEPTH, '5 cm', '#c02a1a', 'start', -0.7]].forEach(function (mark) {
      shape(marks, 'M' + mark[0] * 100 + ' -13V11', '', mark[2], 0.35).setAttribute('stroke-dasharray', '1 .9');
      write(marks, mark[0] * 100 + mark[4], -13.8, 2.1, mark[2], mark[3], mark[1]).setAttribute('style', 'paint-order:stroke;stroke:#e4f1f8;stroke-width:.7');
    });
    return { site: site, draw: function (game, clock) {
      var one = game.one, now = one.now, x = now.x * 100 - RADIUS, wide = 100 * swingOf(now), long = 150 * game.pushShown(), side = Math.sign(long);
      var ballX = x + 100 * ROPE * Math.sin(now.a), ballY = -600 * (1 - Math.cos(now.a)), isLost = game.lostAt !== null, since = isLost ? one.seconds() - game.lostAt : 0;
      setVisible(ring, !isLost);
      setVisible(marks, !isLost);
      setVisible(slow, game.isSlow());
      setVisible(splash, isLost && since > 0.06);
      trolley.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 0)');
      rope.setAttribute('d', 'M' + x.toFixed(1) + ' -600L' + (ballX - 45 * Math.sin(now.a)).toFixed(1) + ' ' + (ballY - 45 * Math.cos(now.a)).toFixed(1));
      swing.setAttribute('d', 'M' + (x - wide).toFixed(1) + ' 166v30m0 -15H' + (x + wide).toFixed(1) + 'm0 -15v30');
      swingText.setAttribute('x', limit(x, SCENE.left + 400, SCENE.left + SCENE.width - 400).toFixed(1));
      setText(swingText, 'swings ' + Math.round(wide) + ' cm to each side');
      setVisible(swing, game.verdict === null || isLost);
      setVisible(swingText, game.verdict === null || isLost);
      setVisible(arrow, !game.isWaiting && Math.abs(long) > 12);
      arrow.setAttribute('d', 'M' + x + ' -757h' + long + 'v-16l' + 34 * side + ' 26l' + -34 * side + ' 26v-16h' + -long + 'Z');
      arrow.setAttribute('fill', long * now.w > 0 ? '#009b7e' : '#e2530e');
      views.forEach(function (view) {
        view.ball.setAttribute('transform', 'translate(' + ballX.toFixed(2) + ' ' + ballY.toFixed(2) + ') rotate(' + (-now.a * 180 / Math.PI).toFixed(2) + ')');
        setVisible(view.ball.yolk, isLost);
        view.egg(one, isLost, since);
        view.bird(clock, game.verdict === GENTLE, isLost ? game.fled : null);
      });
    } };
  }

  // ---- the game
  var SIMPLE = 0, NETWORK = 1, VISITOR = 2, NOT_CRACKED = 0, GENTLE = 1, TOO_DEEP = 2, SMASHED = 3;
  var SETTLE_SECONDS = 3, SLOWER = 8, SHOW_SECONDS = 4.5, READY_SECONDS = 1;

  // Eggs one after the other. story: the last driver that the page has introduced; seen: the drivers whose result the visitor has seen.
  // goal: where the visitor wants the trolley, or null for the brake.
  function makeGame(network) {
    var game = { who: SIMPLE, story: SIMPLE, seen: [], goal: null, tries: 0, gentle: 0 }, egg = newEgg(), waiting = 0;
    var drivers = [function (now) { return driveTo(AIM, now, Infinity); }, makeNetworkDriver(network),
      function (now) { return driveForVisitor(game.goal, now); }];
    function begin() {
      game.one = makeTry(egg, drivers[game.who]);
      game.verdict = game.lostAt = game.goal = null;
      game.isWaiting = game.who === VISITOR;
      game.shown = game.fled = waiting = 0;
      game.widest = game.least = 0;
    }
    // widest: how far the ball swung to each side before the touch, at most. least: the smallest swing after that.
    function measureSwing(swing) {
      if (swing > game.widest) game.widest = game.least = swing;
      else game.least = Math.min(game.least, swing);
    }
    // No clock runs for the visitor.
    function isOver(one) {
      if (game.who !== VISITOR) return one.seconds() >= WATCH;
      return one.brokenAt !== null && one.seconds() > one.brokenAt + SETTLE_SECONDS;
    }
    function step() {
      var one = game.one;
      if (game.isWaiting) { one.wait(); return; }
      one.step();
      if (one.touch === null) measureSwing(swingOf(one.now));
      if (game.verdict !== null) return;
      if (one.depth > SMASH_DEPTH) { game.verdict = SMASHED; game.lostAt = one.seconds(); }
      else if (isOver(one)) game.verdict = one.brokenAt === null ? NOT_CRACKED : one.depth <= GENTLE_DEPTH ? GENTLE : TOO_DEEP;
      if (game.verdict === null) return;
      game.goal = null;
      if (game.who !== VISITOR) return;
      game.tries++;
      if (game.verdict === GENTLE) game.gentle++;
    }
    function isStanding() { return game.verdict !== null && game.verdict !== SMASHED; }      // the last picture of an egg that survived
    game.isSlow = function () { var place = placeOf(game.one.now); return !isStanding() && game.one.touch !== null && place > -0.005 && place < 0.5; };
    // The arrow, from -1 to 1: the push of the motor, or where the visitor wants the trolley to go.
    game.pushShown = function () {
      if (game.who !== VISITOR) return game.one.push / PUSH;
      return game.goal === null || Math.abs(game.goal - game.one.now.x) < 0.05 ? 0 : Math.sign(game.goal - game.one.now.x);
    };
    game.isCalmer = function () { return game.one.seconds() > 3 && game.least < 0.6 * game.widest; };
    game.choose = function (who, isSameEgg) {
      if (game.verdict !== null && !isSameEgg) egg = newEgg();
      game.who = who;
      begin();
    };
    // A press of the visitor takes over the crane.
    game.drive = function (goal) {
      if (game.who !== VISITOR || (game.verdict !== null && game.shown > READY_SECONDS)) game.choose(VISITOR);
      if (game.verdict !== null) return;
      game.goal = goal;
      game.isWaiting = false;
    };
    game.advance = function (seconds) {
      for (waiting += seconds / (game.isSlow() ? SLOWER : 1); waiting >= DT && !isStanding(); waiting -= DT) step();
      if (game.lostAt !== null) game.fled += seconds;
      if (game.verdict === null) return;
      game.shown += seconds;
      if (game.shown > READY_SECONDS) game.seen[game.who] = true;
      if (game.shown > SHOW_SECONDS && game.story === VISITOR) game.choose(game.who);     // before that, the button leads on
    };
    begin();
    return game;
  }

  function depthText(one) { return (one.depth * 100).toFixed(1) + ' cm deep'; }
  function statusText(game) {
    var one = game.one, left = ARRIVE - one.seconds();
    if (game.verdict === SMASHED) return 'Smashed.';
    if (game.verdict === GENTLE) return 'Cracked gently, ' + depthText(one) + '.';
    if (game.verdict === TOO_DEEP) return 'Cracked too deep, ' + (one.depth * 100).toFixed(1) + ' cm.';
    if (game.verdict === NOT_CRACKED) return one.touch === null ? 'Not cracked: the ball did not reach it.' : 'Not cracked: touched too softly.';
    if (game.isWaiting) return 'Your turn. Start when you like.';
    if (one.brokenAt !== null) return 'Cracked, ' + depthText(one) + '.';
    if (one.touch !== null) return 'Touched. The shell holds.';
    if (game.who === VISITOR) return 'No clock: take your time.';
    return left > 0 ? examplePage.secondsText(left) + ' left' : 'Time is up.';
  }
  function centimetres(metres) { return Math.round(100 * metres) + ' cm'; }
  function lessonText(game) {
    var isOver = game.verdict !== null, isGentle = game.verdict === GENTLE, calmed = game.isCalmer() ? 'The ball swung up to ' + centimetres(game.widest) + ' to each side, and ' +
      (game.who === NETWORK ? 'the network' : 'you') + ' calmed it to ' + centimetres(game.least) + '. ' : '';
    if (game.who === SIMPLE) {
      return game.verdict === SMASHED ? 'The trolley brakes to stop above the egg. But the ball swings on, and the driver cannot hold it.' :
        'The simple rule: drive to the egg and brake, so that the trolley stops above it.';
    }
    if (game.who === NETWORK) {
      if (isOver) return calmed + (isGentle ? 'So the driver has to watch the ball, not only the way to the egg.' : (calmed ? 'But this' : 'This') + ' time it did not crack the egg gently.');
      return calmed ? 'The swing dies down. When the network pushes the way the ball is swinging (green arrow), the trolley catches up with the ball.' :
        (game.story === NETWORK && !game.seen[NETWORK] ? 'The same swing again, but the' : 'The') + ' network watches the ball, too. The arrow shows how it pushes the trolley.';
    }
    if (isGentle) return 'You did it! ' + calmed;
    if (!isOver && game.one.brokenAt !== null) return 'The shell cracks. Push left, now!';
    return isOver ? 'Try again: calm the ball above the striped barrier and once more near the egg. Push left as soon as the shell cracks.' :
      'Drive to the striped barrier. Calm the ball there: push the way it is swinging, until it swings less than 15 cm. Then drive on, and calm it again when it swings more.';
  }
  function ruleText(game) {
    if (game.who === VISITOR) return 'Easier for you: no clock, and a slower trolley that crawls near the egg. Let go, and it stops.';
    return 'The driver moves only the trolley. Green arrow: a push with the swing. Orange: against it.';
  }

  function show(root, data) {
    var game = makeGame(exampleNet.load(data.net)), clock = 0, player, left, right, pictures, drives, lesson, number, unit, status, choice, rule, closeUp, texts, isDragging = false,
      next, note, narrow = window.matchMedia('(max-width:820px)');

    function drive(goal) { game.drive(goal); player.draw(); }
    // Only for the last press: another key or button may be down already.
    function letGo(goal) { if (game.goal === goal) game.goal = null; }
    // On a small screen the egg stands between the crane and the buttons, so that everything is in sight.
    function placeCloseUp() { if (narrow.matches) left.insertBefore(closeUp, drives[0].closest('.egg-drives')); else right.insertBefore(closeUp, next); }
    function leadOn() {
      game.story++;
      game.choose(game.story, game.story === NETWORK);
      player.play();
      if (narrow.matches) lesson.scrollIntoView();                       // the crane, the egg and the buttons in one view
      else if (game.story === VISITOR) drives[0].scrollIntoView({ block: 'nearest' });
    }
    function draw() {
      var one = game.one;
      pictures.draw(game, clock);
      setText(number, Math.round(100 * Math.abs(one.touch === null ? speedOf(one.now) : one.touch)));
      setText(unit, one.touch === null ? 'cm/s, the ball now' : 'cm/s at the touch: slower is gentler');
      setText(status, player.isPlaying() || game.verdict !== null ? statusText(game) : 'Press Play.');
      status.className = 'egg-status' + (game.verdict === null ? '' : game.verdict === GENTLE ? ' egg-good' : ' egg-bad');
      setText(lesson, lessonText(game));
      setText(rule, ruleText(game));
      examplePage.press(choice.buttons, game.who);
      choice.buttons.forEach(function (button, n) { button.hidden = n > game.story; });
      setText(choice.results[SIMPLE], game.seen[SIMPLE] ? data.simple + ' %' : '');
      setText(choice.results[NETWORK], game.seen[NETWORK] ? data.learned + ' %' : '');
      setText(choice.results[VISITOR], game.tries ? game.gentle + ' of ' + game.tries : '–');
      note.hidden = !game.seen[NETWORK];
      next.hidden = game.story === VISITOR || !game.seen[game.story];
      setText(next, game.story === SIMPLE ? 'Next: the network drives' : 'Next: drive the crane yourself');
      drives[0].closest('.egg-drives').hidden = game.story !== VISITOR;
      setText(drives[0], game.who === VISITOR ? '◀ Hold: push left' : '◀ Drive it yourself: left');
      setText(drives[1], game.who === VISITOR ? 'Hold: push right ▶' : 'Drive it yourself: right ▶');
      drives.forEach(function (button, n) { button.classList.toggle('egg-held', game.goal === (n ? RIGHT_END : LEFT_END)); });
    }
    function dragTo(event) {
      var size = pictures.site.getBoundingClientRect();
      drive(limit((SCENE.left + SCENE.width * (event.clientX - size.left) / size.width + RADIUS) / 100, LEFT_END, RIGHT_END));
    }

    examplePage.heading(root, data.title, data.problem, 'First a simple rule drives. Then a small neural network drives, and then you.');
    player = examplePage.endlessPlayer(root, { advance: function (seconds) { clock += seconds; game.advance(seconds); }, draw: draw });
    lesson = examplePage.lesson(root.querySelector('.page-bar'));
    player.panels.classList.add('egg-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', 'The crane', ' ');
    rule = left.querySelector('.page-rule');
    right = examplePage.panel(player.panels, 'var(--green)', 'The egg', 'Cracked gently: at most 2 cm deep. Cracked too deep: up to 5 cm. Smashed: deeper.');
    closeUp = html(right, 'div', 'egg-close');
    pictures = makePictures(left, closeUp);
    texts = html(closeUp, 'div');
    drives = examplePage.buttons(html(left, 'div', 'egg-drives'), 'Drive the trolley', ['', ''], function () {});
    drives.forEach(function (button, n) {
      button.onpointerdown = function (event) { if (event.button === 0) { button.setPointerCapture(event.pointerId); drive(n ? RIGHT_END : LEFT_END); } };
      button.onpointerup = button.onpointercancel = function () { letGo(n ? RIGHT_END : LEFT_END); };
      button.oncontextmenu = function (event) { event.preventDefault(); };
    });
    number = html(texts, 'p', 'egg-number');
    unit = html(number, 'span');
    number = number.insertBefore(document.createElement('b'), unit);
    status = html(texts, 'p', 'egg-status');
    next = html(right, 'button', 'page-next page-next-fixed');
    next.onclick = leadOn;
    html(right, 'p', 'egg-who', 'Who drives? Of 1,000 test eggs, cracked gently:');
    choice = examplePage.cards(right, 'Who drives', [
      { name: 'The simple rule', rule: 'Drives to the egg and brakes. It ignores the ball.', colour: 'var(--orange)', result: '' },
      { name: 'The network', rule: 'It sees the ball, too. It learned by practising.', colour: 'var(--green)', result: '' },
      { name: 'You', rule: 'Arrow keys, buttons, or drag in the picture.', colour: 'var(--blue)', result: '' }
    ], function (who) { game.choose(who); player.draw(); });
    note = html(root, 'p', 'egg-note', 'The network practised on ' + data.swings + ' simulated swings, without an egg. ' + data.textbook);
    examplePage.reference(root, ['Each egg breaks at a different force, between 400 and 900 N, and the driver is not told at which. That is about what ostrich eggs stood between steel plates: Nedomová, Buchar and Strnková (2013), ',
      ['Mechanical behaviour of ostrich’s eggshell at compression', 'https://actavia.mendelu.cz/pdfs/acu/2013/03/18.pdf'], ', and Juang and others (2017), ',
      ['table S1', 'https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41598-017-14552-0/MediaObjects/41598_2017_14552_MOESM1_ESM.pdf'], '.']);

    pictures.site.onpointerdown = function (event) {
      if (game.who !== VISITOR) return;
      isDragging = true;
      pictures.site.setPointerCapture(event.pointerId);
      dragTo(event);
    };
    pictures.site.onpointermove = function (event) { if (isDragging) dragTo(event); };
    pictures.site.onpointerup = pictures.site.onpointercancel = function () { isDragging = false; letGo(game.goal); };
    document.addEventListener('keydown', function (event) {
      var goal = { ArrowLeft: LEFT_END, ArrowRight: RIGHT_END }[event.key];
      if (!goal || game.story !== VISITOR || event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      if (!event.repeat) drive(goal);
    });
    document.addEventListener('keyup', function (event) { if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') letGo(event.key === 'ArrowLeft' ? LEFT_END : RIGHT_END); });
    window.addEventListener('blur', function () { letGo(game.goal); });
    narrow.addEventListener('change', placeCloseUp);
    placeCloseUp();
    player.draw();
  }

  return { show: show };
}());
