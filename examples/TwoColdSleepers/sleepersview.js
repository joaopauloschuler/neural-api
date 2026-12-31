// Shows a flamingo with ice-cold feet and a bear in one bed: sleepersView.show(element, data) is the only entry.
// data is what TwoColdSleepers.lpr writes. She is the flamingo, he is the bear.
var sleepersView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;

  // ---- the simulation: the function Night of the program, with the same names

  var N = 30, ROOM = 17, STEPS = 160, TICKS = 10, DT = 18, BED_C = 3000, BED_LOSS = 5, SIDEWAYS = 31, SKIN_C = 35000, FOOT_C = 12000;
  var TO_BED = 12, TO_AIR = 3, FLANK = 9, TOUCH = 100, HIS = 9, HERS = 5, FOOT = 3, ALONE = 20;

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function filled(length, value) { return new Float64Array(length).fill(value); }

  // The piece of the bed at place x. A half goes to the even number, as in Pascal.
  function pieceAt(x) {
    var down = Math.floor(x), rest = x - down;
    return limit(rest > 0.5 || (rest === 0.5 && down % 2) ? down + 1 : down, 0, N + 3);
  }

  function randomStart() { var she = 3 + 2 * Math.random(); return { he: 14 + 3 * Math.random(), she: she, feet: she + HERS / 2 + 2 * Math.random() }; }

  // A night. her and him are networks. state has the places, in pieces of the bed, and the warmth in degrees.
  // decide(wish) lives three minutes; a wish from -1 to 1 moves him instead of his network and his reflex.
  function makeNight(her, him, start) {
    var bed = [filled(N + 4, ROOM), filled(N + 4, ROOM)], next = [filled(N + 4, ROOM), filled(N + 4, ROOM)], sees = new Float32Array(7);
    var skin = [filled(HIS, 32), filled(HIS, 32)], body = filled(HERS, 32), s = { he: start.he, she: start.she, feet: start.feet, foot: 9 };
    var footWas = 9, backWas, t;

    function back(r) { return (skin[r][0] + skin[r][1]) / 2; }
    function coldBack() { return Math.min(back(0), back(1)); }

    // A piece of skin gets warmth from the blood and gives it to the sheet and to the air. Returns its new warmth.
    function lie(warmth, r, c, blood, core, capacity, air) {
      var toSheet = 0;
      if (c < N) { toSheet = TO_BED * (warmth - bed[r][c]); bed[r][c] += DT * toSheet / BED_C; } else air *= 4;
      return warmth + DT / capacity * (blood * (core - warmth) - toSheet - air * (warmth - ROOM));
    }

    function tick(gap, isAlone) {
      var flankAir = FLANK * limit(gap / 2, 0, 1), i, r, c, air, flow, isTouching = s.feet > s.he - FOOT - 0.6, old;
      for (i = 0; i < HIS; i++) for (r = 0; r < 2; r++) {
        air = TO_AIR + (i === HIS - 1 || (i === 0 && r === 1) ? FLANK : 0) + (i === 0 && r === 0 ? flankAir : 0);
        skin[r][i] = lie(skin[r][i], r, pieceAt(s.he + i), 20, 37.5, SKIN_C, air);
      }
      if (!isAlone) {
        for (i = 0; i < HERS; i++) body[i] = lie(body[i], 0, pieceAt(s.she + i), 12, 40, SKIN_C, TO_AIR + (i === 0 ? FLANK : 0) + (i === HERS - 1 ? flankAir : 0));
        if (isTouching) {
          flow = DT * TOUCH * (back(1) - s.foot) / 2;
          s.foot += flow / FOOT_C;
          for (i = 0; i < 2; i++) skin[1][i] -= flow / SKIN_C;
        }
        s.foot = lie(s.foot, 1, pieceAt(s.feet + 1), 0.5, 40, FOOT_C, isTouching ? 1.5 : 6);
        if (gap < 0.6) {
          flow = DT * TOUCH * (skin[0][0] - body[HERS - 1]) / 3;
          skin[0][0] -= flow / SKIN_C;
          body[HERS - 1] += flow / SKIN_C;
        }
      }
      for (r = 0; r < 2; r++) for (c = 0; c < N; c++) {
        next[r][c] = bed[r][c] + DT / BED_C * (SIDEWAYS * (bed[r][Math.max(0, c - 1)] + bed[r][c + 1] + bed[1 - r][c] - 3 * bed[r][c]) - BED_LOSS * (bed[r][c] - ROOM));
      }
      old = bed; bed = next; next = old;
    }

    // What each of them feels, scaled as in the training
    function herSenses() { sees.set([(s.foot - 25) / 8, s.foot - footWas, (body[0] - 30) / 4, (body[HERS - 1] - 30) / 4, (s.she - 8) / 8, (s.feet - s.she - 4) / 4, 1]); return sees; }
    function hisSenses() { sees.set([(back(0) - 30) / 4, (back(1) - 30) / 4, coldBack() - backWas, (skin[0][HIS - 1] - 30) / 4, (skin[1][HIS - 1] - 30) / 4, (s.he - 15) / 8, 1]); return sees; }

    function decide(wish) {
      var moves = her(herSenses()), push, k;
      footWas = s.foot;
      s.she = limit(s.she + 1.5 * moves[0], 0, N - HERS);
      s.feet = limit(s.feet + 3 * moves[1], Math.max(0, s.she - 3), Math.min(s.she + 18, N - FOOT));
      push = 2 * him(hisSenses())[0];
      backWas = coldBack();
      push = wish === undefined ? limit(push + limit((28.4 - backWas) / 1.5, 0, 1), -1, 1) : wish;
      s.he = limit(s.he + 1.5 * push, 0, N - HIS / 2);
      s.she = Math.min(s.she, s.he - HERS);
      if (s.she < 0) { s.she = 0; s.he = Math.max(s.he, HERS); }
      s.feet = Math.min(s.feet, s.he - FOOT);                                // nobody lies in anybody
      for (k = 0; k < TICKS; k++) tick(s.he - s.she - HERS, false);
      feel();
    }
    function feel() {
      s.back = coldBack();
      s.belly = Math.min(skin[0][HIS - 1], skin[1][HIS - 1]);
      s.isTouching = s.feet > s.he - FOOT - 0.6;
      s.isHanging = pieceAt(s.he + HIS - 1) >= N;                            // his belly has no mattress below it
    }

    for (t = 0; t < ALONE * TICKS; t++) tick(9, true);                       // he has been in bed for an hour
    backWas = coldBack();
    feel();
    return { state: s, decide: decide };
  }

  // ---- the picture: one piece of the bed is 17.4 units wide, and down is from 0, the pillow, to 1, the foot of the bed

  var LEFT = 92, PIECE = 17.4, TOP = 226, LONG = 182, INK = '#2a2230', FUR = '#a8703f', FUR_DARK = '#8a5730', PINK = '#f78fb0', PINK_DARK = '#e0678f';
  var WARMTH = [[9, [111, 168, 255]], [22, [165, 212, 255]], [27, [255, 232, 178]], [30, [255, 184, 92]], [34, [255, 138, 74]]];
  var PATCHES = [[98, 94, 164], [84, 108, 168], [124, 100, 166], [110, 114, 180]];

  function mix(from, to, part) { return from + (to - from) * part; }
  function placeX(piece) { return LEFT + PIECE * piece; }
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function circle(parent, x, y, r, fill) { return svg(parent, 'circle', { cx: x, cy: y, r: r, fill: fill }); }
  function box(parent, x, y, width, height, fill, rx) { return svg(parent, 'rect', { x: x, y: y, width: width, height: height, fill: fill, rx: rx || 0 }); }
  function move(e, x, y, more) { e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function showIf(e, isShown) { e.setAttribute('visibility', isShown ? 'visible' : 'hidden'); }
  function rgb(colour, light) { return 'rgb(' + colour.map(function (value) { return Math.round(limit(value * light, 0, 255)); }) + ')'; }

  function warmthColour(warmth) {
    var n = 1, from, to;
    while (n < WARMTH.length - 1 && warmth > WARMTH[n][0]) n++;
    from = WARMTH[n - 1]; to = WARMTH[n];
    return rgb(from[1].map(function (value, k) { return mix(value, to[1][k], limit((warmth - from[0]) / (to[0] - from[0]), 0, 1)); }), 1);
  }

  // The bedroom and the bed without anybody in it. Returns draw(part of the night that is over, clock).
  function makeRoom(parent) {
    var outside, day, moon, flakes = [], time, n;
    box(parent, 0, -36, 720, 336, '#3d3a63');
    for (n = 0; n < 15; n++) box(parent, n * 50, -36, 22, 336, '#434070');
    box(parent, 0, 292, 720, 180, '#6d4a3f');
    path(parent, 'M0 340H720M0 392H720M0 446H720', 'none', { stroke: '#5e3e35', 'stroke-width': 3 });
    outside = svg(parent, 'g', { transform: 'translate(0 -30)' });
    box(outside, 116, 14, 150, 92, '#16224a');
    day = box(outside, 116, 14, 150, 92, '#f7b98a');
    moon = path(outside, 'M196 26A20 20 0 1 0 216 58A17 17 0 0 1 196 26Z', '#fdf0bd');
    for (n = 0; n < 16; n++) flakes.push(circle(outside, 0, 0, 1.6 + n % 3 * 0.7, '#fff'));
    path(outside, 'M116 14H266V106H116ZM191 14V106M116 60H266', 'none', { stroke: '#d9cbb8', 'stroke-width': 7 });
    box(outside, 108, 104, 166, 9, '#d9cbb8', 3);
    box(parent, 330, -8, 92, 46, '#16131f', 9);
    time = svg(parent, 'text', { x: 376, y: 25, 'text-anchor': 'middle', 'class': 'bed-time' });
    box(parent, 486, -20, 104, 64, '#efe6d6', 6);
    svg(parent, 'text', { x: 538, y: 5, 'text-anchor': 'middle', 'class': 'bed-sign' }).textContent = 'Bedroom';
    svg(parent, 'text', { x: 538, y: 33, 'text-anchor': 'middle', 'class': 'bed-sign cold' }).textContent = ROOM + ' °C';
    path(parent, 'M0 -36H32L74 122V446L0 472Z', '#2f2c50');                    // the wall beside the bed
    path(parent, 'M80 250V150Q80 120 120 118Q355 96 592 118Q632 120 632 150V250Z', '#8c5a34');
    path(parent, 'M98 250V158Q98 138 126 136Q355 116 586 136Q614 138 614 158V250Z', '#a56d42');
    box(parent, 82, 400, 548, 40, '#8c5a34', 6);
    box(parent, 86, 430, 18, 36, '#734626', 4);
    box(parent, 604, 430, 18, 36, '#734626', 4);
    box(parent, 88, 206, 532, 214, '#e9e4ef', 10);
    box(parent, 92, 172, 526, 54, '#f7f4fb', 26);
    path(parent, 'M130 184Q240 178 350 184M392 212Q480 216 580 210', 'none', { stroke: '#d8d2e2', 'stroke-width': 3, 'stroke-linecap': 'round' });
    return function (part, clock) {
      var minutes = Math.round(part * STEPS) * 3, dawn = limit((part - 0.88) / 0.12, 0, 1);
      day.setAttribute('opacity', dawn.toFixed(2));
      moon.setAttribute('opacity', (1 - dawn).toFixed(2));
      flakes.forEach(function (flake, n) {
        flake.setAttribute('cx', (120 + (n * 53 + 7 * Math.sin(clock + n)) % 142).toFixed(1));
        flake.setAttribute('cy', (17 + (n * 37 + clock * (9 + n % 4 * 3)) % 86).toFixed(1));
      });
      setText(time, (23 + Math.floor(minutes / 60)) % 24 + ':' + ('0' + minutes % 60).slice(-2));
    };
  }

  // A blanket that hangs over the bodies like cloth: every point swings to its height on a spring.
  function makeBlanket(parent) {
    var ACROSS = 46, DOWN = 7, FROM = -0.7, height = [], speed = [], cells = [], right = N + 1.3, sheet, hem, r, c;
    for (r = 0; r < DOWN; r++) { height.push(filled(ACROSS, 0)); speed.push(filled(ACROSS, 0)); }
    for (r = 0; r < DOWN - 1; r++) for (c = 0; c < ACROSS - 1; c++) cells.push(path(parent, '', '', { 'stroke-width': 1 }));
    hem = path(parent, '', '#4b447f');
    sheet = path(parent, '', '#fbf9ff');

    function pieceOf(c) { return mix(FROM, right, c / (ACROSS - 1)); }
    function dome(part) { return part <= 0 || part >= 1 ? 0 : 1 - Math.pow(2 * part - 1, 4); }
    function hill(x, y, high) { return high * Math.exp(-x * x - y * y); }

    // How high the bodies below lift this point
    function lift(piece, down, s, clock) {
      var along = limit((piece - s.she - 3) / Math.max(0.5, s.feet - s.she - 2), 0, 1);
      return limit(0.22 + down * 3, 0, 1) * Math.max(
        (64 + 1.6 * Math.sin(clock * 1.5)) * dome((piece - s.he + 0.3) / (HIS + 0.6)) * (down < 0.62 ? 1 : mix(1, 0.45, (down - 0.62) / 0.38)),
        (42 + 1.3 * Math.sin(clock * 2.1)) * dome((piece - s.she + 0.3) / (HERS + 0.6)) * limit(1 - (down - 0.42) / 0.25, 0, 1),
        hill((piece - s.feet - 1.4) / 1.7, (down - 0.72) / 0.19, 27),
        piece > s.she + 2 && piece < s.feet + 2 ? hill(0, (down - mix(0.5, 0.72, along)) / 0.14, 14) : 0);
    }

    function swing(s, clock, seconds) {
      var step = Math.min(seconds, 0.02), slope, target = [], r, c;
      right += (Math.max(N + 1.3, s.he + HIS + 1) - right) * (seconds ? Math.min(1, 8 * step) : 1);
      slope = 15 * (right - FROM) / (ACROSS - 1);                            // the cloth cannot fall more steeply than this
      for (r = 0; r < DOWN; r++) {
        for (c = 0; c < ACROSS; c++) target[c] = Math.max(-Math.max(0, pieceOf(c) - N) * 9, lift(pieceOf(c), r / (DOWN - 1), s, clock));
        for (c = 1; c < ACROSS; c++) target[c] = Math.max(target[c], target[c - 1] - slope);
        for (c = ACROSS - 2; c >= 0; c--) target[c] = Math.max(target[c], target[c + 1] - slope);
        for (c = 1; c < ACROSS - 1; c++) target[c] = (target[c - 1] + 2 * target[c] + target[c + 1]) / 4;
        for (c = ACROSS - 2; c > 0; c--) target[c] = (target[c - 1] + 2 * target[c] + target[c + 1]) / 4;
        for (c = 0; c < ACROSS; c++) {
          speed[r][c] = seconds ? speed[r][c] + ((target[c] - height[r][c]) * 170 - speed[r][c] * 13) * step : 0;
          height[r][c] = seconds ? height[r][c] + speed[r][c] * step : target[c];
        }
      }
      if (seconds > step + 1e-4) swing(s, clock, seconds - step);
    }

    function pointY(r, c) { return TOP + LONG * r / (DOWN - 1) - height[r][c]; }
    function point(r, c) { return placeX(pieceOf(c)).toFixed(1) + ' ' + pointY(r, c).toFixed(1); }
    function edge(r, more) { return Array.from(height[r], function (h, c) { return placeX(pieceOf(c)).toFixed(1) + ' ' + (pointY(r, c) + more(c)).toFixed(1); }); }

    return {
      swing: swing,
      // The height of the blanket on the screen at a place of the bed
      yAt: function (piece, down) {
        var c = limit((piece - FROM) / (right - FROM) * (ACROSS - 1), 0, ACROSS - 1.001), r = limit(down * (DOWN - 1), 0, DOWN - 1.001), c0 = Math.floor(c), r0 = Math.floor(r);
        return mix(mix(pointY(r0, c0), pointY(r0, c0 + 1), c - c0), mix(pointY(r0 + 1, c0), pointY(r0 + 1, c0 + 1), c - c0), r - r0);
      },
      draw: function () {
        var wide = PIECE * (right - FROM) / (ACROSS - 1);
        cells.forEach(function (cell, n) {
          var r = Math.floor(n / (ACROSS - 1)), c = n % (ACROSS - 1), row = height[r], below = height[r + 1], colour;
          colour = rgb(PATCHES[(Math.floor(c / 5) + 3 * Math.floor(r / 2)) % PATCHES.length], limit(1 + 0.3 * (row[c + 1] + below[c + 1] - row[c] - below[c]) / 2 / wide - 0.25 * (row[c] - below[c]) / (LONG / (DOWN - 1)), 0.6, 1.35));
          cell.setAttribute('d', 'M' + point(r, c) + 'L' + point(r, c + 1) + 'L' + point(r + 1, c + 1) + 'L' + point(r + 1, c) + 'Z');
          cell.setAttribute('fill', colour);
          cell.setAttribute('stroke', colour);
        });
        hem.setAttribute('d', 'M' + edge(DOWN - 1, function () { return -1; }).concat(edge(DOWN - 1, function (c) { return 17 + 3 * Math.sin(c * 0.9) + 0.35 * height[DOWN - 1][c]; }).reverse()).join('L') + 'Z');
        sheet.setAttribute('d', 'M' + edge(0, function () { return -5; }).concat(edge(0, function () { return 13; }).reverse()).join('L') + 'Z');
      }
    };
  }

  // Eyes that are open, half open or asleep. Returns draw(mood).
  function makeEyes(parent, places, size) {
    var open = svg(parent, 'g', {}), shut = svg(parent, 'g', {}), lids = svg(open, 'g', {});
    places.forEach(function (at) {
      open.insertBefore(circle(open, at[0], at[1], size, '#fff'), lids);
      open.insertBefore(circle(open, at[0] + size * 0.3, at[1], size * 0.5, INK), lids);
      line(lids, 'M' + (at[0] - size) + ' ' + (at[1] - size * 0.75) + 'H' + (at[0] + size), INK, 3);
      line(shut, 'M' + (at[0] - size) + ' ' + at[1] + 'q' + size + ' ' + size + ' ' + 2 * size + ' 0', INK, 3);
    });
    return function (mood) {
      showIf(open, mood !== 'asleep');
      showIf(shut, mood === 'asleep');
      lids.setAttribute('visibility', mood === 'uneasy' ? 'inherit' : 'hidden');
    };
  }

  // What a head says, above it. Returns draw(text, x, y).
  function makeWords(parent) {
    var words = svg(parent, 'text', { 'text-anchor': 'middle', 'class': 'bed-words' });
    return function (text, x, y) { setText(words, text); words.setAttribute('x', x.toFixed(1)); words.setAttribute('y', y.toFixed(1)); };
  }
  var WORDS = { asleep: 'z z z', uneasy: '', cold: 'Brrr!', shock: 'Eek!' };

  function makeBearHead(parent) {
    var MOUTHS = { asleep: 'M10 25Q19 31 28 25', uneasy: 'M11 28H27', cold: 'M8 28l5 -5l5 5l5 -5l5 5l4 -4', shock: 'M19 22C27 22 27 36 19 36C11 36 11 22 19 22Z' };
    var head = svg(parent, 'g', {}), eyes, mouth, blue, cap;
    [-33, 33].forEach(function (x) { circle(head, x, -29, 16, FUR_DARK); circle(head, x, -28, 8.5, '#e0ac7c'); });
    svg(head, 'ellipse', { rx: 48, ry: 43, fill: FUR });
    blue = svg(head, 'ellipse', { rx: 48, ry: 43, fill: '#6fa8ff' });
    svg(head, 'ellipse', { cx: 19, cy: 17, rx: 25, ry: 20, fill: '#e8c49b' });
    svg(head, 'ellipse', { cx: 21, cy: 6, rx: 10, ry: 7, fill: INK });
    eyes = makeEyes(head, [[-6, -8], [32, -8]], 8);
    mouth = line(head, '', INK, 3);
    cap = path(head, 'M-46 -20C-50 -48 -36 -66 -6 -68C24 -68 40 -52 40 -34ZM-4 -68C-40 -86 -84 -66 -82 -26L-72 -24C-68 -44 -56 -48 -40 -44Z', '');
    line(head, 'M-46 -20Q-6 -44 40 -34', '#fff', 13);
    circle(head, -77, -20, 9, '#fff');
    return function (mood, x, y, turn, colour) {
      cap.setAttribute('fill', colour);
      move(head, x, y, ' rotate(' + turn.toFixed(1) + ')');
      eyes(mood);
      blue.setAttribute('opacity', mood === 'cold' ? 0.35 : 0);
      mouth.setAttribute('d', MOUTHS[mood]);
      mouth.setAttribute('fill', mood === 'shock' ? '#7d2b3a' : 'none');
    };
  }

  function makeFlamingoHead(parent) {
    var bird = svg(parent, 'g', {}), head, eyes, blue;
    line(bird, 'M4 58C-34 40 -30 4 -4 2', PINK_DARK, 19);
    line(bird, 'M4 58C-34 40 -30 4 -4 2', PINK, 15);
    path(bird, 'M-31 23Q-16 36 -3 28L1 41Q-18 50 -33 37Z', '#ffd23e');
    path(bird, 'M-24 36l-9 25l13 3l5 -23Z', '#f2b91f');
    head = svg(bird, 'g', {});
    path(head, 'M-14 -16Q-28 -30 -20 -40Q-12 -34 -8 -22Q-8 -40 4 -44Q6 -30 -1 -18Z', PINK_DARK);
    path(head, 'M14 -6C36 -8 46 6 40 24C36 32 28 30 27 24C27 14 22 12 12 12Z', '#fff3ea');
    path(head, 'M43 10C44 20 40 34 32 31C27 29 27 24 27 20Q36 22 43 10Z', INK);
    svg(head, 'ellipse', { cx: 1, cy: 0, rx: 22, ry: 20, fill: PINK });
    blue = svg(head, 'ellipse', { cx: 1, cy: 0, rx: 22, ry: 20, fill: '#6fa8ff' });
    eyes = makeEyes(head, [[7, -4]], 7.5);
    return function (mood, x, y, turn) {
      move(bird, x, y);
      move(head, 0, 0, ' rotate(' + turn.toFixed(1) + ')');
      eyes(mood);
      blue.setAttribute('opacity', mood === 'cold' ? 0.4 : 0);
    };
  }

  // A number on the blanket, in the colour of its warmth
  function makeBadge(parent, shape) {
    var badge = svg(parent, 'g', {}), skin = path(badge, shape, '', { stroke: '#fff', 'stroke-width': 3, 'stroke-linejoin': 'round' }), text = svg(badge, 'text', { y: 8, 'text-anchor': 'middle', 'class': 'bed-warmth' });
    return function (warmth, x, y) {
      move(badge, x, y);
      skin.setAttribute('fill', warmthColour(warmth));
      setText(text, Math.round(warmth) + '°');
    };
  }

  function makeScene(parent) {
    var picture = svg(parent, 'svg', { 'class': 'bed-scene', viewBox: '0 -36 720 508', role: 'img', 'aria-label': 'A flamingo and a bear in one bed, in a cold bedroom at night. The feet of the flamingo reach for the back of the bear.' });
    var room = makeRoom(svg(picture, 'g', {})), bear = makeBearHead(picture), flamingo = makeFlamingoHead(picture), paw = svg(picture, 'g', {}), blanket, legs, feet, back, belly, bearSays, flamingoSays;
    path(paw, 'M-14 -40V2Q-16 20 4 20Q24 20 20 4Q14 -2 14 -40Z', FUR_DARK);
    path(paw, 'M8 18v-6M15 16v-6', 'none', { stroke: INK, 'stroke-width': 2.5, 'stroke-linecap': 'round' });
    blanket = makeBlanket(svg(picture, 'g', {}));
    legs = line(svg(picture, 'g', { opacity: 0.75 }), '', PINK, 8);
    feet = makeBadge(picture, 'M-26 -8Q-20 -20 0 -20L24 -22Q30 -14 25 -8Q31 0 25 7Q30 14 24 22L0 19Q-20 19 -26 8Z');
    back = makeBadge(picture, 'M-20 0A20 20 0 1 1 20 0A20 20 0 1 1 -20 0Z');
    belly = makeBadge(picture, 'M-20 0A20 20 0 1 1 20 0A20 20 0 1 1 -20 0Z');
    bearSays = makeWords(picture);
    flamingoSays = makeWords(picture);

    function shiver(mood, clock) { return mood === 'cold' ? 2 * Math.sin(clock * 47) : mood === 'shock' ? 1.2 * Math.sin(clock * 60) : 0; }

    return {
      picture: picture,
      // The place for his back that brings his middle to this point of the screen
      placeAt: function (clientX) {
        var frame = picture.getBoundingClientRect();
        return ((clientX - frame.left) * 720 / frame.width - LEFT) / PIECE - HIS / 2;
      },
      draw: function (view, seconds) {
        var s = view.bodies, bearX = placeX(s.he + 4.7) + shiver(view.his, view.clock), herX = placeX(s.she + 2.3) + shiver(view.hers, view.clock), legY, footY;
        room(view.part, view.clock);
        bear(view.his, bearX, 178 - (view.his === 'shock' ? 7 : 0) + 1.2 * Math.sin(view.clock * 1.5), limit(3 * view.hisMove, -9, 9) + (view.his === 'asleep' ? 5 : 0), view.cap);
        flamingo(view.hers, herX, 178 + Math.sin(view.clock * 2.1), view.hers === 'asleep' ? 12 : 0);
        blanket.swing(s, view.clock, seconds);
        blanket.draw();
        move(paw, placeX(s.he + 7.4), 440 + 1.5 * Math.sin(view.clock * 2));
        showIf(paw, s.he + 7 > N);
        legY = blanket.yAt(s.she + 3, 0.5);
        footY = blanket.yAt(s.feet + 1.5, 0.74);
        legs.setAttribute('d', 'M' + placeX(s.she + 3) + ' ' + legY + 'Q' + placeX(mix(s.she, s.feet, 0.5) + 1) + ' ' + (mix(legY, footY, 0.3) - 14) + ' ' + (placeX(s.feet + 1.5) - 22) + ' ' + footY);
        feet(view.warmth.foot, placeX(s.feet + 1.4), footY);
        back(view.warmth.back, placeX(s.he + 1.3), blanket.yAt(s.he + 1.3, 0.72));
        belly(view.warmth.belly, placeX(s.he + 7.8), blanket.yAt(s.he + 7.8, 0.72));
        bearSays(WORDS[view.his], limit(bearX + 40, 60, 660), 96);
        flamingoSays(WORDS[view.hers], herX + 6, 122);
      }
    };
  }

  // ---- the page

  var BLUE = 0, ORANGE = 1, YOU = 2, SLOW = 3, FAST = 18, STILL = 0.12, WARM = 26;       // the steps of the story; decisions in a second; pieces; degrees
  var LIGHTS_OUT = 2.4, SHOCK = 1.3, READ = 1.3;                        // seconds: before anybody moves, of his fright, for a line of text
  var CAPS = [
    { title: 'The bear in the blue cap', rule: 'He has only a fixed rule: when his back gets cold, he backs away.', colour: '#338ced', next: 'Now a bear that has practised' },
    { title: 'The bear in the orange cap', rule: 'He has the same rule, and a small neural network that has practised.', colour: '#e76624', next: 'Take the place of the bear' },
    { title: 'You, in the green cap', rule: 'Press in the picture where you want to lie, or use the arrow keys.', colour: '#00a888', next: 'What does the test show?' }
  ];
  var RULE_ONLY = function () { return [0]; };

  function degrees(warmth) { return warmth.toFixed(1) + '\xa0°C'; }

  function show(root, data) {
    var her = exampleNet.load(data.her), him = exampleNet.load(data.him), wish = { push: 0, aim: null }, keys = {}, who = BLUE, isStoryOver = false;
    var night, before, begun, steps, waiting, quiet, sum, hanging, shock, pushed, firstTouch, warmAfter, clock = 0, drawn = 0, said, saidFor, saidAt;
    var player, left, story, title, rule, row, scene, number, unit, news, more, next, end, choice;

    function placesOf(s) { return { he: s.he, she: s.she, feet: s.feet }; }
    function startNight() {
      night = makeNight(her, who === ORANGE ? him : RULE_ONLY, randomStart());
      before = placesOf(night.state);
      wish.aim = null;
      push();
      begun = steps = waiting = quiet = sum = hanging = shock = pushed = firstTouch = warmAfter = 0;
      said = '';
      saidFor = READ;
    }
    function isMorning() { return steps === STEPS; }
    function goTo(step) {
      who = step;
      startNight();
      player.play();
    }

    function visitorWish() { return wish.aim === null ? wish.push : limit((wish.aim - night.state.he) / 1.5, -1, 1); }
    function decide() {
      var s = night.state, wasTouching = s.isTouching;
      before = placesOf(s);
      night.decide(who === YOU ? visitorWish() : undefined);
      push();                                                                // so that even a short tap on a key moves him once
      steps++;
      if (s.isTouching && !firstTouch) firstTouch = steps;
      if (s.isTouching && s.foot >= WARM && !warmAfter) warmAfter = steps - firstTouch + 1;
      if (s.isTouching && !wasTouching && s.foot < 24) shock = SHOCK;
      if (s.isHanging) hanging++;
      if (s.isTouching && s.she < before.she && s.he - s.she < HERS + 0.01) pushed += before.she - s.she;
      quiet = Math.abs(s.he - before.he) + Math.abs(s.she - before.she) + Math.abs(s.feet - before.feet) < STILL ? quiet + 1 : 0;
      sum += Math.min(s.back, s.belly);
      if (isMorning() && who === YOU) setText(choice.results[YOU], degrees(sum / STEPS));
    }
    // Time runs faster when nobody has moved for a while.
    function advance(seconds) {
      clock += seconds;
      shock -= seconds;
      saidFor += seconds;
      begun += seconds;
      if (begun < LIGHTS_OUT) return;
      waiting += seconds * mix(SLOW, FAST, limit((quiet - 5) / 8, 0, 1));
      while (waiting >= 1 && !isMorning()) { waiting--; decide(); }
      if (isMorning()) waiting = 1;
    }

    function morningText() {
      if (hanging) return 'Morning! ' + (who === YOU ? 'Your' : 'His') + ' belly hung over the edge for ' + Math.ceil(100 * hanging / STEPS) + '\xa0% of the night.';
      if (pushed > 2) return 'Morning! ' + (who === YOU ? 'You' : 'He') + ' leaned against her feet and pushed her ' + Math.round(4 * pushed) + ' cm across the bed.';
      return 'Morning! ' + (who === YOU ? 'You' : 'He') + ' stayed on the mattress all night.';
    }
    // What happens now
    function newsText() {
      var s = night.state, isYou = who === YOU, step = s.he - before.he;
      if (isMorning()) return morningText();
      if (!steps) return ['Her feet are ice-cold, and his back is warm. What will he do?', 'Now a bear that has practised. What will he do?', 'Now you are the bear. Where do you want to lie?'][who];
      if (s.isHanging) return (isYou ? 'Your' : 'His') + ' belly hangs over the edge of the bed, in the cold air.';
      if (step > STILL) return isYou ? 'You back away.' : s.isTouching && s.foot < WARM ? 'Brrr! He backs away from her feet.' : who === BLUE ? 'He backs away.' : 'He moves back a little.';
      if (step < -STILL) return s.isTouching ? (isYou ? 'You lean' : 'He leans') + ' against her feet and ' + (isYou ? 'push' : 'pushes') + ' her along!' : isYou ? 'You move towards her.' : 'He moves towards her.';
      if (!s.isTouching) return 'Her feet touch nobody.';
      return s.foot < WARM ? 'Brrr! ' + (isYou ? 'Your' : 'His') + ' back warms her icy feet.' : 'Her feet are warm now.';
    }
    // What it means. The reason stays in sight when it has happened once.
    function moreText() {
      if (who === YOU) {
        return isMorning() ? 'Your colder side had ' + degrees(sum / STEPS) + ' on average. In the test, the bear in the blue cap had ' + degrees(data.blue.coldest) + ' and the bear in the orange cap ' + degrees(data.orange.coldest) + '.' :
          'You move as slowly as the bears: at most 6 cm in three minutes of the night. But you see her, and they feel only their own skin.';
      }
      if (who === BLUE) {
        if (hanging) return 'He only wanted to get away from the cold on his back. Now there is no mattress under his belly, only air of ' + ROOM + '\xa0°C.' + (firstTouch ? ' And her feet have followed him.' : '');
        return firstTouch ? 'He backs away, and her feet follow him.' : 'The numbers in the picture: how warm her feet, his back and his belly are, in °C.';
      }
      if (warmAfter) {
        return 'Why this is good for him: ' + 3 * warmAfter + ' minutes after the first touch her feet are warm, and hardly cool his back any more.' + (hanging ? '' : ' And he still lies on the mattress.') +
          ' He does not do it for her: he feels only his own skin and does not know that she is there. She does not know of him either.';
      }
      return firstTouch ? 'Her feet cool his back now. But his back also warms her feet.' : 'He practised for ' + data.practised.toLocaleString('en-US') + ' nights. In all of them, only the warmth of his own skin counted for him.';
    }

    function mood(warmth, asleep, cold) { return warmth > asleep ? 'asleep' : warmth > cold ? 'uneasy' : 'cold'; }
    function draw() {
      var s = night.state, part = Math.min(1, waiting), text = newsText(), at = s.isTouching + ' ' + s.isHanging;
      scene.draw({ clock: clock, part: steps / STEPS, warmth: s, hisMove: s.he - before.he, cap: CAPS[who].colour,
        bodies: { he: mix(before.he, s.he, part), she: mix(before.she, s.she, part), feet: mix(before.feet, s.feet, part) },
        his: shock > 0 && !isMorning() ? 'shock' : mood(Math.min(s.back, s.belly), 27.3, 25.5), hers: mood(s.foot, 25.5, 19) }, clock - drawn);
      drawn = clock;
      scene.picture.style.cursor = who === YOU ? 'ew-resize' : '';
      setText(number, degrees(steps ? sum / steps : Math.min(s.back, s.belly)));
      setText(unit, (who === YOU ? 'your' : 'his') + ' colder side, back or belly: average ' + (isMorning() ? 'of this night' : 'so far tonight'));
      if (text !== said && (saidFor >= READ || isMorning() || at !== saidAt)) { said = text; saidFor = 0; saidAt = at; }
      left.style.setProperty('--own', CAPS[who].colour);
      story.style.setProperty('--own', CAPS[who].colour);
      setText(title, CAPS[who].title);
      setText(rule, CAPS[who].rule);
      setText(news, said);
      setText(more, moreText());
      next.hidden = isStoryOver;
      setText(next, CAPS[who].next);
      end.hidden = !isStoryOver;
      examplePage.press(choice.buttons, who);
    }

    examplePage.heading(root, data.title, data.problem, 'A small neural network moves the flamingo. For ' + data.flamingoNights.toLocaleString('en-US') + ' nights it practised keeping her own skin warm.');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw, isOver: isMorning, restart: startNight });
    player.panels.classList.add('bed-panels');
    root.appendChild(player.panels.previousSibling);                         // Pause is less important than the story: below it
    left = html(player.panels, 'section', 'page-panel');
    scene = makeScene(left);
    row = html(left, 'div', 'bed-row');
    number = html(row, 'b');
    unit = html(row, 'span');
    story = examplePage.panel(player.panels, CAPS[BLUE].colour, CAPS[BLUE].title, CAPS[BLUE].rule);
    story.classList.add('bed-story');
    title = story.children[0];
    rule = story.children[1];
    news = examplePage.lesson(story);
    more = html(story, 'p', 'bed-more');
    next = html(story, 'button', 'page-next');
    next.onclick = function () {
      if (who !== YOU) goTo(who + 1); else { isStoryOver = true; player.draw(); }
    };
    end = html(story, 'div', 'bed-end');
    html(end, 'h2', '', 'The test: ' + data.tested + ' nights with each bear');
    html(end, 'p', '', data.lesson);
    html(end, 'p', 'bed-follows', data.follows);
    choice = examplePage.cards(end, 'Who is the bear', CAPS.map(function (cap, n) {
      return { name: cap.title, rule: ['Only the fixed rule', 'The rule and practice', 'Your last whole night'][n], colour: cap.colour, result: n === YOU ? '–' : degrees([data.blue, data.orange][n].coldest) };
    }), goTo);
    html(end, 'p', 'bed-note', 'How warm his colder side was, on average: higher is better. Press one to see a night again.');

    // A press or a key moves the visitor's bear. After the morning it starts a new night.
    function takeOver() {
      if (isMorning()) goTo(YOU); else if (!player.isPlaying()) player.play();
    }
    function aim(event) { wish.aim = scene.placeAt(event.clientX); }
    function push() { wish.push = (keys.ArrowRight || 0) - (keys.ArrowLeft || 0); }
    scene.picture.addEventListener('pointerdown', function (event) {
      if (event.button !== 0 || who !== YOU) return;
      takeOver();                                                            // may start a new night, which forgets the aim
      aim(event);
    });
    scene.picture.addEventListener('pointermove', function (event) { if (who === YOU && event.buttons) aim(event); });
    document.addEventListener('keydown', function (event) {
      if (who !== YOU || event.ctrlKey || event.altKey || event.metaKey || event.shiftKey || (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight')) return;
      event.preventDefault();
      if (event.repeat) return;
      keys[event.key] = 1;
      wish.aim = null;
      takeOver();
      push();
    });
    document.addEventListener('keyup', function (event) { keys[event.key] = 0; });
    window.addEventListener('blur', function () { keys = {}; });
    startNight();
    player.draw();
  }

  return { show: show };
}());
