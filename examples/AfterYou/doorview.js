// Shows a hound that holds a door for a snowman: doorView.show(element, data) is the only entry.
// data is what AfterYou.lpr writes. What the hound sees and when he decides are those of its procedures See and Exam.
var doorView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var DT = 0.5, EYE = 0.03, DAY = 86400, WINTER = 90 * DAY / DT, WATER = 0.01;                          // s; m; s; decisions in 90 days; m/s
  var HOPS = 1.2, OPENS = 6.5, HOUND = 0, TWIN = 1;                                                        // m/s; m: how far away the door opens for the snowman
  var COMING = 0, INSIDE = 1, SHUT = 2, MELTING = 3, WET = 4;                                            // what happens at the door

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }

  // ---- the simulation. bell() has the mean 0 and the deviation 1

  function bell() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }

  // Decides from what he sees: look(metres, seconds) with his unsteady eyes, holds(metres, metres before, seconds) without.
  function makeDoorman(net, isTwin, away, bell) {
    var sees = new Float32Array(3), answers = {}, before = away + EYE * bell();
    function holds(d, b, seconds) {
      var worth;
      sees[0] = d - 5;
      if (isTwin) { sees[1] = (b - d) / DT; sees[2] = seconds / 10; }
      worth = net(sees);
      return worth[1] > worth[0];
    }
    // The hound sees only the distance: his answer to each tenth of a millimetre is remembered, so that a winter goes by quickly.
    function answer(d) {
      var at = Math.round(d * 10000);
      if (!answers[at]) answers[at] = holds(at / 10000) ? 1 : 2;
      return answers[at] === 1;
    }
    return { holds: holds, look: function (away, seconds) {
      var d = away + EYE * bell(), b = before;
      before = d;
      return isTwin ? holds(d, b, seconds) : answer(d);
    } };
  }

  // One snowman on his way to the door. advance() moves him and lets the doorman decide at every half second.
  function makeVisit(net, isTwin, bell) {
    var visit = { state: COMING, away: OPENS, water: 0, seconds: 0, holds: 0, isWalking: true }, looks = 0;
    var doorman = makeDoorman(net, isTwin, OPENS + HOPS * DT, bell);
    function decide() {
      var isHeld;
      if (visit.state === COMING && visit.away <= 0) { visit.state = INSIDE; return; }
      if (visit.state === MELTING && visit.water <= 0) { visit.state = WET; return; }
      isHeld = visit.state === MELTING ? doorman.holds(visit.water, visit.water + WATER * DT, visit.seconds) : doorman.look(visit.away, visit.seconds);
      looks++;
      if (!isHeld) { visit.state = SHUT; return; }
      visit.holds++;
      if (visit.state === COMING && looks >= WINTER && !visit.isWalking) { visit.state = MELTING; visit.water = visit.away; }
    }
    // Stops early when the time for calculating is over: isLate() is asked now and then.
    visit.advance = function (seconds, isLate) {
      var step, n = 0, state = visit.state;
      while (seconds > 0 && visit.state === state && (state === COMING || state === MELTING)) {
        if (visit.seconds >= looks * DT) {
          decide();
          if (++n % 512 === 0 && isLate()) return;
          continue;
        }
        step = Math.min(seconds, looks * DT - visit.seconds);
        seconds -= step;
        visit.seconds = step < looks * DT - visit.seconds ? visit.seconds + step : looks * DT;
        if (state === MELTING) visit.water -= WATER * step; else if (visit.isWalking) visit.away -= HOPS * step;
      }
    };
    return visit;
  }

  // ---- the picture: 52 units are a metre of the path

  var DOOR = 214, METRE = 52, HOUND_X = 78, HINGE = 200, DARK = '#26201f', SNOW = '#fbfdff';
  var COATS = [{ fur: '#a8693a', ear: '#7a4524', muzzle: '#f0d3ae', coat: '#e76624', trim: '#ffd23e' }, { fur: '#8f9ba8', ear: '#5f6b78', muzzle: '#e6ebef', coat: '#338ced', trim: '#ffffff' }];
  var MOUTHS = { smile: 'M-13 25Q-6 32 0 24Q6 32 13 25', flat: 'M-11 28Q0 25 11 28', happy: 'M-14 24Q0 29 14 24Q10 42 0 42Q-10 42 -14 24Z' };

  function place(metres) { return DOOR + METRE * metres; }
  function move(e, x, y, more) { e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function fade(e, opacity) { e.setAttribute('opacity', limit(opacity, 0, 1).toFixed(3)); }
  function blink(clock, every) { return (clock + 1) % every < 0.13 ? 0.1 : 1; }
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function circle(parent, x, y, r, fill) { return svg(parent, 'circle', { cx: x, cy: y, r: r, fill: fill }); }

  function drawFir(parent, x, y, size) {
    var fir = svg(parent, 'g', { transform: 'translate(' + x + ' ' + y + ') scale(' + size + ')' });
    path(fir, 'M-5 0V-20H5V0Z', '#6b4a35');
    ['M-40 -14L0 -70L40 -14Z', 'M-32 -46L0 -98L32 -46Z', 'M-23 -76L0 -120L23 -76Z'].forEach(function (d) { path(fir, d, '#3c7a60'); });
    path(fir, 'M-23 -76L0 -120L23 -76Q12 -84 8 -78Q0 -86 -8 -78Q-14 -84 -23 -76ZM-32 -46L-18 -68Q0 -60 18 -68L32 -46Q18 -54 10 -48Q0 -56 -10 -48Q-20 -54 -32 -46Z', SNOW, { 'class': 'door-snow' });
  }

  // Everything out of doors that does not take part. Returns draw(clock, light from 0 to 1, spring from 0 to 1).
  function makeOutside(parent) {
    var night, spring, flakes = [], snowfall, n;
    svg(parent, 'rect', { width: 720, height: 430, fill: '#a9d2ec' });
    night = svg(parent, 'g', {});
    svg(night, 'rect', { width: 720, height: 430, fill: '#22345c' });
    for (n = 0; n < 24; n++) circle(night, 230 + n * 137 % 480, 12 + n * 61 % 170, 1 + n % 3 * 0.6, '#fff');
    path(night, 'M640 40A26 26 0 1 0 664 78A22 22 0 0 1 640 40Z', '#fdf3c4');
    path(parent, 'M200 262Q330 196 470 246T720 214V430H200Z', '#d5e6f1');
    [[318, 300, 0.85], [452, 292, 0.65], [548, 304, 1], [668, 298, 0.8]].forEach(function (fir) { drawFir(parent, fir[0], fir[1], fir[2]); });
    path(parent, 'M200 304Q420 286 720 300V430H200Z', '#eaf3f9');
    spring = svg(parent, 'g', {});
    svg(spring, 'rect', { width: 720, height: 262, fill: '#8fd0f5', opacity: 0.6 });
    circle(spring, 640, 62, 27, '#ffd84a');
    path(spring, 'M200 262Q330 196 470 246T720 214V430H200Z', '#a6d38a');
    [[318, 300, 0.85], [452, 292, 0.65], [548, 304, 1], [668, 298, 0.8]].forEach(function (fir) { drawFir(spring, fir[0], fir[1], fir[2]); });
    spring.querySelectorAll('.door-snow').forEach(function (snow) { snow.remove(); });
    path(spring, 'M200 304Q420 286 720 300V430H200Z', '#7fbd67');
    for (n = 0; n < 22; n++) {
      circle(spring, 236 + n * 97 % 470, 316 + n * 23 % 32, 4.5, ['#fff', '#ffd23e', '#f28bb0'][n % 3]);
      circle(spring, 236 + n * 97 % 470, 316 + n * 23 % 32, 1.7, '#e08a1e');
    }
    snowfall = svg(parent, 'g', { fill: '#fff' });
    for (n = 0; n < 46; n++) flakes.push(circle(snowfall, 0, 0, 1.6 + n % 4 * 0.7, '#fff'));
    return function (clock, light, green) {
      fade(night, 1 - light);
      fade(spring, green);
      fade(snowfall, 1 - 3 * green);
      flakes.forEach(function (flake, n) {
        move(flake, 224 + (n * 53 + 14 * Math.sin(clock + n)) % 490, (n * 71 + clock * (26 + n % 5 * 7)) % 420);
      });
    };
  }

  function makeRoom(parent) {
    var flame, door, n;
    svg(parent, 'rect', { width: DOOR, height: 352, fill: '#7d4b38' });
    for (n = 0; n < 7; n++) path(parent, 'M' + (12 + n * 32) + ' 0V352', 'none', { stroke: '#70412f', 'stroke-width': 8 });
    svg(parent, 'rect', { y: 346, width: DOOR + 8, height: 84, fill: '#c08a56' });
    path(parent, 'M0 372H222M0 402H222', 'none', { stroke: '#a87342', 'stroke-width': 3 });
    svg(parent, 'rect', { x: 26, y: 40, width: 78, height: 58, rx: 3, fill: '#f4e7c9', stroke: '#d9a441', 'stroke-width': 6 });
    path(parent, 'M65 68C75 68 80 78 77 83C74 88 70 84 65 84C60 84 56 88 53 83C50 78 55 68 65 68Z', '#a8693a');
    [[49, 68], [59, 58], [71, 58], [81, 68]].forEach(function (toe) { circle(parent, toe[0], toe[1], 5, '#a8693a'); });
    path(parent, 'M-4 230H34V346H-4Z', '#5b5f66');
    path(parent, 'M-4 262H24V346H-4Z', '#2b2024');
    flame = path(parent, 'M-2 0C-2 -20 10 -24 8 -44C22 -30 24 -12 20 0Z', '#ffb02e');
    path(parent, 'M-4 340H26V347H-4Z', '#6b4a35');
    door = svg(parent, 'g', {});
    path(door, 'M-78 0H0V-200H-78Z', '#2f7d5b', { stroke: '#235e44', 'stroke-width': 4 });
    path(door, 'M-64 -110H-14V-184H-64Z', '#bfe0ee', { stroke: '#235e44', 'stroke-width': 4 });
    path(door, 'M-39 -110V-184M-64 -147H-14', 'none', { stroke: '#235e44', 'stroke-width': 4 });
    path(door, 'M-64 -14H-14V-92H-64Z', 'none', { stroke: '#235e44', 'stroke-width': 4 });
    circle(door, -70, -96, 5, '#ffd23e');
    // open: 0 to 1; warm: how high the fire burns
    return function (clock, open, warm) {
      door.setAttribute('transform', 'translate(' + HINGE + ' 352) scale(' + Math.max(0.09, open).toFixed(3) + ' 1)');
      move(flame, 1, 341, ' scale(1 ' + (Math.max(0.15, warm) * (1 + 0.12 * Math.sin(clock * 11) + 0.08 * Math.sin(clock * 17))).toFixed(3) + ')');
    };
  }

  // Returns the snow, which fades away.
  function makeHouseFront(parent) {
    path(parent, 'M' + HINGE + ' 0H222V146H' + HINGE + 'Z', '#a3563f');
    path(parent, 'M' + HINGE + ' 146H226V155H' + HINGE + 'Z', '#5a3524');
    path(parent, 'M150 0H262L244 20H150Z', '#5a3524');
    return [path(parent, 'M150 -4H270Q272 10 258 12Q246 4 236 12Q222 18 212 10Q196 16 186 9Q168 14 150 9Z', SNOW),
      path(parent, 'M196 352H222Q256 344 300 356H214Q160 362 120 356Q170 350 196 352Z', SNOW)];                          // snow on the roof, and snow that blows in
  }

  // The doorman, with his feet at 0, 0. Returns draw(view, how he feels).
  function makeHound(parent, look, isTwin) {
    var hound = svg(parent, 'g', {}), body, arms, head, eyes, mouth, tongue, frost, wink;
    path(hound, 'M-26 0Q-30 -10 -18 -12H-2V0ZM26 0Q30 -10 18 -12H2V0Z', DARK);
    path(hound, 'M-18 -10V-50H-2V-10ZM2 -10V-50H18V-10Z', '#39424c');
    body = svg(hound, 'g', {});
    path(body, 'M-24 -36C-32 -70 -28 -104 -18 -116H18C28 -104 32 -70 24 -36Q0 -28 -24 -36Z', look.coat);
    path(body, 'M0 -108V-34', 'none', { stroke: 'rgba(0,0,0,.25)', 'stroke-width': 2 });
    [-90, -70, -50].forEach(function (y) { circle(body, 7, y, 3.2, look.trim); });
    if (isTwin) {
      circle(body, -13, -66, 8, '#ffd23e');
      circle(body, -13, -66, 5.5, '#fff');
      line(body, 'M-13 -70V-66H-10', DARK, 1.6);
    }
    head = svg(body, 'g', {});
    path(head, 'M0 -36C24 -36 31 -20 31 0C31 22 20 40 0 40C-20 40 -31 22 -31 0C-31 -20 -24 -36 0 -36Z', look.fur);
    eyes = [-13, 13].map(function (x) {
      var eye = svg(head, 'g', {});
      svg(eye, 'ellipse', { rx: 8, ry: 9, fill: '#fff' });
      return { x: x, eye: eye, pupil: circle(eye, 0, 0, 4.6, DARK) };
    });
    path(head, 'M0 6C16 4 23 16 21 26C19 37 9 40 0 40C-9 40 -19 37 -21 26C-23 16 -16 4 0 6Z', look.muzzle);
    mouth = path(head, '', 'none', { stroke: DARK, 'stroke-width': 2.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
    tongue = path(head, 'M-6 33Q0 28 6 33V38Q0 45 -6 38Z', '#f28b94');
    svg(head, 'ellipse', { cy: 13, rx: 8.5, ry: 6.5, fill: DARK });
    path(head, 'M-24 -28C-44 -30 -50 8 -42 34C-34 40 -26 26 -28 4ZM24 -28C44 -30 50 8 42 34C34 40 26 26 28 4Z', look.ear);
    path(head, 'M-24 -26L-22 -52Q0 -60 22 -52L24 -26Q0 -34 -24 -26Z', look.coat);
    path(head, 'M-27 -24Q0 -36 27 -24L25 -32Q0 -42 -25 -32Z', look.trim);
    if (isTwin) line(head, 'M-24 -3A11 11 0 1 0 -2 -3A11 11 0 1 0 -24 -3M2 -3A11 11 0 1 0 24 -3A11 11 0 1 0 2 -3M-2 -4H2', DARK, 2.2);
    frost = svg(head, 'g', { fill: SNOW });
    path(frost, 'M-26 -48C-24 -66 -10 -72 0 -70C12 -74 26 -64 26 -48Q14 -42 0 -48Q-14 -42 -26 -48Z');
    path(frost, 'M-5 17L-2 38L1 18ZM2 18L5 31L7 16ZM-43 30L-40 50L-36 34ZM35 34L39 48L43 30ZM-20 30L-17 44L-13 36ZM12 37L16 47L19 31Z', '#cfeaf8');
    arms = [line(hound, '', look.coat, 15), line(hound, '', look.coat, 15)];
    arms.push(circle(hound, 0, 0, 9, look.fur), circle(hound, 0, 0, 9, look.fur));

    function drawArm(n, from, to) {
      var middle = [(from[0] + to[0]) / 2 - (n ? 3 : 14), (from[1] + to[1]) / 2 + 14];
      arms[n].setAttribute('d', 'M' + from + 'Q' + middle + ' ' + to);
      move(arms[n + 2], to[0], to[1]);
    }
    return function (view) {
      var shiver = view.isShivering ? 1.2 * Math.sin(view.clock * 55) : 0, isShut = view.open < 0.1, handle = [HINGE - 70 * Math.max(0.09, view.open) - HOUND_X, -96];
      wink = blink(view.clock, 4.1) * (view.frost > 0.85 && view.mood !== 'happy' ? 0.55 : 1);
      move(hound, HOUND_X + shiver, 358);
      body.setAttribute('transform', 'rotate(' + (view.bow * 9).toFixed(2) + ' 0 -40)');
      move(head, 0, -142 + 3 * view.bow, ' rotate(' + (view.bow * 6 + 2 * Math.sin(view.clock * 1.3)).toFixed(2) + ')');
      eyes.forEach(function (part) {
        move(part.eye, part.x, -4, ' scale(1 ' + wink + ')');
        move(part.pupil, 3.2, view.bow * 2);
      });
      mouth.setAttribute('d', MOUTHS[view.mood]);
      mouth.setAttribute('fill', view.mood === 'happy' ? '#7c2430' : 'none');
      tongue.setAttribute('visibility', view.mood === 'happy' ? 'visible' : 'hidden');
      fade(frost, 1.4 * view.frost - 0.3);
      drawArm(0, [-22, -104], [-34 - 12 * view.bow, -52 - 18 * view.bow]);
      drawArm(1, [22, -104], isShut ? [34, -54] : handle);
    };
  }

  // The visitor, with his foot at 0, 0. melted: 0 to 1; he looks to the left, to the door.
  function makeSnowman(parent) {
    var man = svg(parent, 'g', {}), puddle, balls, arms, face, mouth, eyes, hat, robin;
    puddle = svg(man, 'ellipse', { cy: 2, ry: 8, fill: '#5bb2e6' });
    balls = svg(man, 'g', { stroke: '#c4dbe9', 'stroke-width': 2 });
    arms = [line(balls, 'M-26 -92L-54 -112M-46 -106L-50 -122', '#6b4a35', 5), line(balls, 'M26 -92L52 -76M44 -81L56 -88', '#6b4a35', 5)];
    circle(balls, 0, -40, 42, SNOW);
    circle(balls, 0, -96, 31, SNOW);
    circle(balls, 0, -142, 25, SNOW);
    [-108, -92, -48].forEach(function (y) { circle(balls, -7, y, 3.6, DARK); });
    path(balls, 'M-24 -126Q0 -112 24 -126L25 -116Q0 -102 -25 -116ZM8 -114L22 -80L8 -76L0 -110Z', '#d8433b', { stroke: 'none' });
    face = svg(man, 'g', {});
    eyes = [-13, 5].map(function (x) { return svg(face, 'ellipse', { cx: x, cy: -5, rx: 3.6, ry: 4.4, fill: DARK }); });
    path(face, 'M-4 -1L-37 6L-4 9Z', '#f28a2e');
    mouth = line(face, '', DARK, 3);
    hat = svg(man, 'g', {});
    path(hat, 'M-31 0H31V7H-31ZM-20 0L-18 -36H18L20 0Z', '#30343b');
    path(hat, 'M-20 0L-19.4 -10H19.4L20 0Z', '#00a888');
    robin = svg(hat, 'g', { transform: 'translate(2 -36)' });
    path(robin, 'M-10 -10C-10 -22 6 -22 9 -10L20 -8L8 0H-4C-9 -2 -10 -6 -10 -10Z', '#8a6a4f');
    path(robin, 'M-10 -11C-12 -2 -4 1 2 -1C2 -8 -4 -12 -10 -11Z', '#ee6a34');
    path(robin, 'M-10 -14L-16 -12L-10 -10Z', '#e0a03a');
    circle(robin, -5, -14, 1.6, DARK);
    return function (view) {
      var up = 1 - 0.95 * view.melted, squash = view.hop < 0.15 && view.isHopping ? 0.95 : 1;
      move(man, view.x, 398 - 17 * view.hop, ' rotate(' + view.tilt.toFixed(2) + ')');
      fade(man, view.shown);
      puddle.setAttribute('rx', 54 * Math.min(1, 1.5 * view.melted));
      balls.setAttribute('transform', 'scale(' + (1 + 0.25 * view.melted) + ' ' + up * squash + ')');
      fade(balls, 6 * (1 - view.melted));
      fade(arms[0], 1 - 2 * view.melted);
      fade(arms[1], 1 - 2 * view.melted);
      move(face, 0, -146 * up * squash);
      eyes.forEach(function (eye) { eye.setAttribute('ry', 4.4 * blink(view.clock + 2, 3.7)); eye.setAttribute('opacity', view.melted > 0.8 ? 0 : 1); });
      mouth.setAttribute('d', view.melted > 0.8 ? '' : view.isSad ? 'M-15 17Q-7 9 3 16' : 'M-16 12Q-6 21 4 13');
      move(hat, 0, -161 * up * squash - 1);
      robin.setAttribute('visibility', view.hasRobin ? 'visible' : 'hidden');
    };
  }

  function makeScene(parent) {
    var picture = svg(parent, 'svg', { 'class': 'door-scene', viewBox: '0 0 720 430', role: 'img', 'aria-label': 'A hound holds a door open; a snowman stands on the path to it' });
    var outside = makeOutside(svg(picture, 'g', {})), room = makeRoom(svg(picture, 'g', {})), hounds, chill, snow, water, snowman, bubble, says, n;
    hounds = COATS.map(function (look, n) {
      var layer = svg(picture, 'g', {});
      return { layer: layer, draw: makeHound(layer, look, n === TWIN) };
    });
    chill = svg(picture, 'rect', { width: DOOR + 8, height: 430, fill: '#7fb4e6' });
    snow = makeHouseFront(svg(picture, 'g', {}));
    for (n = 1; n < 9; n++) {
      line(picture, 'M' + place(n) + ' 399v7', '#5c7386', 3);
      svg(picture, 'text', { x: place(n), y: 428, 'text-anchor': 'middle', 'class': 'door-metres' }).textContent = n === 1 ? '1 m' : n;
    }
    water = path(picture, '', '#5bb2e6');
    snowman = makeSnowman(picture);
    bubble = svg(picture, 'g', {});
    path(bubble, 'M190 62H398A14 14 0 0 1 412 76V100A14 14 0 0 1 398 114H190A14 14 0 0 1 176 100L128 128L176 88V76A14 14 0 0 1 190 62Z', '#fff');
    says = svg(bubble, 'text', { x: 294, y: 97, 'text-anchor': 'middle', 'class': 'door-words' });
    return { picture: picture, draw: function (view) {
      outside(view.clock, view.light, view.spring);
      room(view.clock, view.open, 1 - 0.8 * view.frost);
      hounds.forEach(function (hound, n) { hound.layer.setAttribute('visibility', n === view.who ? 'visible' : 'hidden'); });
      hounds[view.who].draw(view);
      fade(chill, 0.4 * view.frost);
      fade(snow[0], 1 - view.spring);
      fade(snow[1], 2 * view.frost - 0.5);
      water.setAttribute('d', view.water === null ? '' : 'M' + view.x + ' 392Q' + (view.x + view.water) / 2 + ' 384 ' + view.water + ' 390Q' + (view.water - 14) + ' 397 ' + view.water + ' 403Q' + (view.x + view.water) / 2 + ' 398 ' + view.x + ' 406Z');
      snowman(view);
      bubble.setAttribute('visibility', view.words ? 'visible' : 'hidden');
      setText(says, view.words);
    } };
  }

  // ---- the page

  var REAL_TIME = 4, FASTEST = 12 * DAY, STAYS = [0, 4, 4, 0, 5], BUDGET = 8;                            // s; s in a second; s before the next visit, by state; ms

  function count(number) { return number.toLocaleString('en-US'); }
  function durationText(seconds) {
    if (seconds < 120) return (seconds % 1 ? seconds.toFixed(1) : seconds) + '\xa0s';
    if (seconds < 7200) return Math.floor(seconds / 60) + '\xa0minutes';
    return seconds < 2 * DAY ? Math.floor(seconds / 3600) + '\xa0hours' : Math.floor(seconds / DAY) + '\xa0days';
  }

  function show(root, data) {
    var names = ['The hound', 'His twin'], nets = data.doormen.map(function (doorman) { return exampleNet.load(doorman.net); });
    var who = HOUND, visit, clock = 0, standing = 0, since = 0, hop = 0, open = 0, light = 1, spring = 0, bow = 0, bumped = 0, player, left, right, scene, go, number, tally, choice, visits = 0;

    function begin() {
      visit = makeVisit(nets[who], who === TWIN, bell);
      visits++;
      standing = since = hop = bumped = spring = 0;
    }
    function rate() {
      if (visit.state === MELTING) return visit.away / WATER / 5;
      return visit.isWalking || visit.state !== COMING ? 1 : Math.min(FASTEST, Math.exp(1.6 * Math.max(0, standing - REAL_TIME)));
    }
    function ease(value, aim, step) { return value + limit(aim - value, -step, step); }
    // After the decision he walks on: into the room, or against the shut door.
    function walkOn(seconds) {
      if (visit.state === INSIDE) visit.away -= HOPS * seconds;
      if (visit.state !== SHUT) return;
      if (visit.away < 0.9) visit.away = ease(visit.away, 0.9, 3 * seconds);
      else if (visit.isWalking && !bumped) {
        visit.away = Math.max(0.9, visit.away - HOPS * seconds);
        if (visit.away === 0.9) { bumped = 0.001; since = 0; }
      }
      if (bumped) bumped += seconds;
    }
    function advance(seconds) {
      var state = visit.state, until = performance.now() + BUDGET, speed = rate(), isHeld;
      clock += seconds;
      visit.advance(seconds * speed, function () { return performance.now() > until; });
      if (visit.state === state) since += seconds; else since = 0;
      if (visit.state === state) walkOn(seconds);
      standing = visit.isWalking ? 0 : standing + seconds;
      hop = isHopping() ? (hop + 1.9 * seconds) % 1 : hop === 0 || hop + 1.9 * seconds > 1 ? 0 : hop + 1.9 * seconds;
      isHeld = visit.state !== SHUT && !(visit.state === INSIDE && visit.away < -1.3);
      open = ease(open, isHeld ? 1 : 0, 4 * seconds);
      bow = ease(bow, visit.state === INSIDE || visit.state === WET ? 1 : 0, 3 * seconds);
      light = ease(light, 0.72 + 0.28 * Math.cos(2 * Math.PI * visit.seconds / DAY) * limit(1 - speed / DAY, 0, 1), 0.6 * seconds);
      spring = ease(spring, visit.state >= MELTING ? 1 : 0, 0.5 * seconds);
      if (STAYS[visit.state] && since > STAYS[visit.state] && !(visit.state === SHUT && visit.isWalking && !bumped)) begin();
    }
    function isHopping() { return visit.isWalking && (visit.state < SHUT || (visit.state === SHUT && !bumped)); }

    function words() {
      if (visit.state === INSIDE || visit.state === WET) return since < 3 ? 'After you!' : '';
      if (visit.state === SHUT) return bumped ? '' : 'Next, please!';
      if (visit.state === MELTING) return 'Here he comes!';
      if (visit.isWalking) return visit.away < 4 ? 'Nearly here!' : '';
      return visit.seconds > 60 * DAY ? 'Any moment now …' : visit.seconds > 10 * DAY ? 'I am not cold.' : visit.seconds > 3600 ? 'No hurry!' : standing > 1.5 ? 'Take your time!' : '';
    }
    function tallyText() {
      var said = 'He has said “hold” ' + (visit.holds === 1 ? 'once' : count(visit.holds) + ' times') + '.';
      if (visit.state === INSIDE) return 'You are in. ' + said;
      if (visit.state === SHUT) return bumped ? 'You found the door shut.' : 'He let go of the door.';
      if (visit.state === WET) return 'The snowman is water now, and comes in all the same.';
      return 'held so far. ' + said;
    }
    function draw() {
      var isSpring = visit.state >= MELTING, seconds = isSpring ? WINTER * DT : visit.seconds, frost = limit(Math.log(Math.max(1, visit.seconds / 20)) / Math.log(20 * DAY / 20), 0, 1);
      if (isSpring) frost *= 1 - spring;
      scene.draw({
        who: who, clock: clock, light: light, spring: spring, open: open, bow: bow, frost: frost, isShivering: visit.state === COMING && !visit.isWalking && frost > 0.1,
        mood: bow > 0.5 ? 'happy' : visit.state === SHUT ? 'flat' : 'smile', x: place(visit.away) + (bumped && bumped < 0.4 ? 5 * Math.sin(bumped * 50) : 0),
        water: visit.state === MELTING ? place(visit.water) : visit.state === WET ? place(-0.6 * since) : null,
        hop: Math.sin(Math.PI * hop), isHopping: isHopping(), tilt: bumped ? 7 : 0, shown: visits === 1 || visit.state !== COMING ? 1 : 4 * visit.seconds,
        melted: visit.state === MELTING ? limit(since / 4, 0, 1) : visit.state === WET ? 1 : 0, isSad: visit.state === SHUT, hasRobin: seconds > DAY, words: words()
      });
      setText(number, durationText(visit.state === COMING ? Math.floor(seconds) : seconds));
      setText(tally, tallyText());
      setText(go, visit.state >= MELTING ? 'Spring!' : visit.isWalking ? 'Stop!' : 'Walk on');
      go.setAttribute('aria-disabled', !canChoose());                                                   // not disabled: that would take the keyboard focus away
      examplePage.press(choice.buttons, who);
    }
    function canChoose() { return visit.state === COMING || (visit.state === SHUT && !visit.isWalking); }
    function stopOrGo() {
      if (!canChoose()) return;
      visit.isWalking = !visit.isWalking;
      if (player.isPlaying()) player.draw(); else player.play();
    }
    function choose(next) {
      who = next;
      begin();
      if (player.isPlaying()) player.draw(); else player.play();
    }

    function lessonText() {
      var hound = data.doormen[HOUND], twin = data.doormen[TWIN];
      if (hound.isAllWinter && twin.isAllWinter) return 'Both held the door for a snowman all winter, even the twin, who has met people who stop.';
      if (hound.isAllWinter) return 'The hound never met anybody who stops, and he cannot tell how long he has been waiting. So he waits all winter.';
      return 'The hound never met anybody who stops, and he cannot tell how long he has been waiting. In this test he let go after ' + durationText(hound.seconds) + '.';
    }
    function foundText(doorman) { return count(doorman.cameIn) + ' of ' + count(doorman.wanted); }

    examplePage.heading(root, 'After you!', 'Twice a second a small neural network decides for a hound: hold the door, or let go. You are the snowman. Come in, or stop on the way!');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    player.panels.classList.add('door-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', 'The door', 'He is paid for everybody who comes in. An open door costs him a little every second.');
    right = examplePage.panel(player.panels, 'var(--blue)', 'Who holds the door?', 'The number: how long he held it in a test, for a snowman who stood ' + data.stands + ' metres away from the start.');
    scene = makeScene(left);
    go = html(left, 'button', 'door-go');
    go.onclick = stopOrGo;
    scene.picture.addEventListener('click', stopOrGo);
    left = html(left, 'div', 'door-row');
    number = html(left, 'b');
    tally = html(left, 'p');
    choice = examplePage.cards(right, 'Who holds the door', data.doormen.map(function (doorman, n) {
      return { name: names[n], rule: n === TWIN ? 'Also sees how fast you are and how long he has waited. He has met people who stop.' : 'Sees only how far away you are. Everybody he met kept moving.',
        colour: n === TWIN ? 'var(--blue)' : 'var(--orange)', result: durationText(doorman.seconds) };
    }), choose);
    setText(examplePage.lesson(right), lessonText());
    html(right, 'p', 'door-note', 'With people like those they grew up with, both had a test, too. Of those who wanted to come in, ' + foundText(data.doormen[HOUND]) + ' found the hound’s door open, and ' + foundText(data.doormen[TWIN]) + ' the twin’s.');
    html(right, 'p', 'door-note', 'While you stand still, time runs faster and faster, but no decision is left out: a winter of 90 days has ' + count(WINTER) + '.');
    begin();
    player.draw();
  }

  return { show: show };
}());
