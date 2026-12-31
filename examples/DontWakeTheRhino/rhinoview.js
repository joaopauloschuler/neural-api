// A rhino sleeps on a wall, the visitor pulls out bricks, and a network gives hints: rhinoView.show(element, data) is the only entry.
// data is what DontWakeTheRhino.lpr writes. The forces and the network are calculated here, as in the program.
var rhinoView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var CELL = 40, LEFT = 40, FLOOR = 430, WIDE = 560, HIGH = 505;            // the picture: half a brick, the corner of the wall, the size
  var PULL = 0.55, CARRY = 0.6, LOOK = 0.55, PAUSE = 0.35;                  // seconds: a brick comes out, flies to the heap; the network shows its choice, waits
  var CALM = 'M80 -47Q88 -41 96 -46', SKIN = '#8d93a3', DARK_SKIN = '#6d7384', LINE = '#4d5261';

  // ---- the calculation of the forces: which walls stand?
  // data.bricks holds [row, first cell, cells] of each brick; a cell is half a brick wide and high.
  function makeStatics(data) {
    var bricks = data.bricks, rhino = bricks.length, GROUND = -1, contacts = [];

    function touch(lower, upper, from, to, y) {
      contacts.push({ lower: lower, upper: upper, x: from + data.edge, y: y }, { lower: lower, upper: upper, x: to - data.edge, y: y });
    }
    bricks.forEach(function (brick, b) {
      var from = brick[1], to = from + brick[2];
      if (brick[0] === 0) touch(GROUND, b, from, to, 0);
      if (brick[0] === data.courses - 1) touch(b, rhino, from, to, data.courses);
      bricks.forEach(function (below, l) {
        var left = Math.max(from, below[1]), right = Math.min(to, below[1] + below[2]);
        if (below[0] === brick[0] - 1 && left < right) touch(l, b, left, right, brick[0]);
      });
    });

    // Three equations for each body that is there, sideways, upwards and turning; two forces for each contact, as far to the left and to the right as
    // friction lets them lean. The last column is what the forces have to hold. side is the direction in which everything is tilted.
    function makeTable(here, side) {
      var bodies = [], place = {}, parts, forces, wide, table;
      function isHere(body) { return body === GROUND || body === rhino || here[body]; }
      for (var b = 0; b <= rhino; b++) if (isHere(b)) { place[b] = bodies.length; bodies.push(b); }
      parts = contacts.filter(function (contact) { return isHere(contact.lower) && isHere(contact.upper); });
      forces = 2 * parts.length;
      wide = forces + 1;
      table = { rows: 3 * bodies.length, forces: forces, wide: wide, at: new Float64Array((3 * bodies.length + 1) * wide) };

      function act(body, column, contact, x, y) {
        var brick = bricks[body], row = 3 * place[body] * wide + column;
        var middleX = brick ? brick[1] + brick[2] / 2 : data.cells / 2, middleY = brick ? brick[0] + 0.5 : data.courses + data.middle;
        table.at[row] = x;
        table.at[row + wide] = y;
        table.at[row + 2 * wide] = (contact.x - middleX) * y - (contact.y - middleY) * x;
      }
      parts.forEach(function (contact, n) {
        [-data.friction, data.friction].forEach(function (lean, k) {
          act(contact.upper, 2 * n + k, contact, lean, 1);
          if (contact.lower !== GROUND) act(contact.lower, 2 * n + k, contact, -lean, -1);
        });
      });
      bodies.forEach(function (body, n) {
        var weight = body === rhino ? data.rhino : bricks[body][2] / 2;
        [-weight * side * data.lean, weight, body === rhino ? weight * side * data.shift : 0].forEach(function (load, k) {
          var row = (3 * n + k) * wide, j;
          table.at[row + forces] = load + 1e-5 * (Math.random() - 0.5);     // tiny loads keep the simplex method from going in circles
          if (table.at[row + forces] < 0) for (j = 0; j < wide; j++) table.at[row + j] = -table.at[row + j];
        });
      });
      return table;
    }

    // The simplex method makes the part of the loads that no force holds as small as it can. Does everything stand?
    function isHeld(here, side) {
      var table = makeTable(here, side), at = table.at, rows = table.rows, wide = table.wide, missing = rows * wide, load = wide - 1;
      var turn, i, j, enters, leaves, lowest, best, part, factor;
      for (i = 0; i < rows; i++) for (j = 0; j < wide; j++) at[missing + j] -= at[i * wide + j];
      for (turn = 0; turn < 2000; turn++) {
        if (-at[missing + load] < 1e-4) return true;
        enters = -1;
        lowest = -1e-7;
        for (j = 0; j < load; j++) if (at[missing + j] < lowest) { lowest = at[missing + j]; enters = j; }
        if (enters < 0) return -at[missing + load] < 1e-3;
        leaves = -1;
        best = Infinity;
        for (i = 0; i < rows; i++) {
          factor = at[i * wide + enters];
          if (factor < 1e-8) continue;
          part = Math.max(0, at[i * wide + load]) / factor;
          if (part < best - 1e-12 || part < best + 1e-12 && factor > at[leaves * wide + enters]) { best = part; leaves = i; }
        }
        if (leaves < 0) return false;
        factor = at[leaves * wide + enters];
        for (j = 0; j < wide; j++) at[leaves * wide + j] /= factor;
        for (i = 0; i <= rows; i++) {
          factor = at[i * wide + enters];
          if (i === leaves || Math.abs(factor) < 1e-13) continue;
          for (j = 0; j < wide; j++) at[i * wide + j] -= factor * at[leaves * wide + j];
          at[i * wide + enters] = 0;
        }
      }
      return false;
    }

    return {
      // null: this wall stands. Otherwise the side to which it gives way: -1, 1, or 0 for both.
      findFall: function (here) {
        var isLeft = !isHeld(here, -1), isRight = !isHeld(here, 1);
        return isLeft || isRight ? +isRight - +isLeft : null;
      },
      standsAtRest: function (here) { return isHeld(here, 0); },
      // The brick that tips, whatever the forces are: { brick, isBare }, or null. It has nothing below it (isBare), or something
      // below one half only and nothing above that half to hold it down.
      findTipping: function (here) {
        var tipping = null;
        function isHere(body) { return body === GROUND || body === rhino || here[body]; }
        bricks.forEach(function (brick, b) {
          var below = [0, 0], above = [0, 0];                                 // the contacts at the left and at the right half
          if (!here[b] || tipping && tipping.isBare) return;
          contacts.forEach(function (contact) {
            var half = +(contact.x > brick[1] + brick[2] / 2);
            if (contact.upper === b && isHere(contact.lower)) below[half]++;
            if (contact.lower === b && isHere(contact.upper)) above[half]++;
          });
          if (below[0] && below[1] || below[0] && above[0] || below[1] && above[1]) return;
          tipping = { brick: b, isBare: !below[0] && !below[1] };
        });
        return tipping;
      }
    };
  }

  // ---- the network: it gets the picture of the wall and says for each brick how sure it is that everything stands without it
  function makeNetwork(data) {
    var compute = exampleNet.load(data.net), DEPTH = 5, picture = new Float32Array(data.cells * (data.courses + 1) * DEPTH);
    return function (here) {
      picture.fill(0);
      for (var c = 0; c < data.cells; c++) picture[c * DEPTH + 4] = 1;                 // the rhino
      data.bricks.forEach(function (brick, b) {
        if (!here[b]) return;
        for (var n = 0; n < brick[2]; n++) {
          var at = ((data.courses - brick[0]) * data.cells + brick[1] + n) * DEPTH;
          picture[at] = 1;
          picture[at + (brick[2] === 1 ? 3 : 1 + n)] = 1;                              // half a brick, a left half or a right half
        }
      });
      return Array.from(compute(picture), function (value) { return 1 / (1 + Math.exp(-value)); });
    };
  }

  // The brick that is there and has the highest value.
  function best(here, values) {
    return values.reduce(function (top, value, b) { return here[b] && (top < 0 || value > values[top]) ? b : top; }, -1);
  }

  // ---- the picture
  function between(from, to) { return from + (to - from) * Math.random(); }
  function placed(x, y, angle, size) { return 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ') rotate(' + angle.toFixed(2) + ') scale(' + size.toFixed(3) + ')'; }

  function makeBrick(parent, cells) {
    var wide = cells * CELL - 1, brick = svg(parent, 'g', { 'class': 'rhino-brick' }), light = Math.round(between(35, 42)), glow;
    svg(brick, 'rect', { x: -wide / 2, y: -CELL / 2 + 1, width: wide, height: CELL - 2, rx: 4, fill: 'hsl(14 42% ' + light + '%)' });
    svg(brick, 'path', { d: 'M' + (3 - wide / 2) + ' ' + (4 - CELL / 2) + 'H' + (wide / 2 - 3), stroke: 'rgba(255,220,190,.35)', 'stroke-width': 3, 'stroke-linecap': 'round' });
    svg(brick, 'path', { d: 'M' + (4 - wide / 2) + ' ' + (CELL / 2 - 4) + 'H' + (wide / 2 - 4), stroke: 'rgba(40,10,10,.35)', 'stroke-width': 4, 'stroke-linecap': 'round' });
    glow = svg(brick, 'rect', { 'class': 'glow', x: -wide / 2, y: -CELL / 2 + 1, width: wide, height: CELL - 2, rx: 4 });
    return { element: brick, glow: glow };
  }

  function makeRhino(parent) {
    var rhino = svg(parent, 'g', {}), body, head, ear, eye, mouth, pupil, bubble, sleeps;
    body = svg(rhino, 'g', {});
    svg(body, 'path', { d: 'M458 -70Q488 -58 480 -20', fill: 'none', stroke: DARK_SKIN, 'stroke-width': 6 });
    svg(body, 'path', { d: 'M474 -26Q470 -6 480 0Q490 -8 486 -26Z', fill: LINE });
    svg(body, 'path', { d: 'M108 0C92 -62 118 -122 182 -130C238 -138 268 -114 322 -121C404 -131 466 -88 472 -32Q474 0 452 0Z', fill: SKIN });
    svg(body, 'path', { d: 'M196 -128C178 -96 184 -58 206 -30M332 -120C312 -92 314 -62 332 -38M214 -14Q270 -4 326 -12', fill: 'none', stroke: DARK_SKIN, 'stroke-width': 4, 'stroke-linecap': 'round' });
    svg(rhino, 'path', { d: 'M332 0C318 -34 342 -66 384 -64C428 -62 452 -34 446 0Z', fill: SKIN, stroke: DARK_SKIN, 'stroke-width': 4 });
    svg(rhino, 'path', { d: 'M322 0C316 -14 326 -22 342 -22H388C406 -22 410 -8 406 0Z', fill: SKIN, stroke: DARK_SKIN, 'stroke-width': 4 });
    svg(rhino, 'path', { d: 'M150 0C144 -16 154 -25 172 -25H226C244 -25 248 -9 244 0Z', fill: SKIN, stroke: DARK_SKIN, 'stroke-width': 4 });
    svg(rhino, 'path', { d: 'M328 -4v-6M338 -4v-9M348 -4v-6M157 -4v-6M168 -4v-10M179 -4v-6', stroke: '#c9ccd6', 'stroke-width': 5, 'stroke-linecap': 'round' });
    head = svg(rhino, 'g', {});
    ear = svg(head, 'g', {});
    svg(ear, 'path', { d: 'M0 4C-16 -8 -16 -30 -2 -42C14 -32 18 -10 10 4Z', fill: SKIN, stroke: DARK_SKIN, 'stroke-width': 3 });
    svg(ear, 'path', { d: 'M1 -4C-6 -12 -6 -24 -1 -32C7 -24 9 -12 6 -4Z', fill: '#c79aa3' });
    svg(head, 'path', { d: 'M160 -104C126 -110 100 -96 88 -76C70 -58 42 -52 22 -44C2 -34 -2 -12 12 -3C30 3 86 2 116 0C152 -4 178 -30 178 -62C178 -84 172 -98 160 -104Z', fill: SKIN });
    svg(head, 'path', { d: 'M150 -86C164 -62 158 -30 134 -8', fill: 'none', stroke: DARK_SKIN, 'stroke-width': 4, 'stroke-linecap': 'round' });
    svg(head, 'path', { d: 'M18 -40Q-2 -64 -6 -98Q30 -80 50 -52Z', fill: '#e9e2cf' });
    svg(head, 'path', { d: 'M58 -53Q52 -72 55 -88Q74 -76 84 -66Z', fill: '#e9e2cf' });
    mouth = svg(head, 'path', { fill: 'none', stroke: LINE, 'stroke-width': 3, 'stroke-linecap': 'round' });
    svg(head, 'ellipse', { cx: 17, cy: -28, rx: 4, ry: 3, fill: LINE });
    eye = svg(head, 'path', { d: CALM, fill: 'none', stroke: LINE, 'stroke-width': 4, 'stroke-linecap': 'round' });
    pupil = svg(head, 'circle', { cx: 85, cy: -48, r: 5, fill: '#1c2329' });
    sleeps = [0, 1, 2].map(function () { var z = svg(rhino, 'text', { 'class': 'sleeps' }); setText(z, 'z'); return z; });
    bubble = svg(rhino, 'g', { visibility: 'hidden' });
    svg(bubble, 'path', { d: 'M22 -172H176Q190 -172 190 -158V-138Q190 -124 176 -124H82L62 -104L60 -124H22Q8 -124 8 -138V-158Q8 -172 22 -172Z', fill: '#fffdf5' });
    setText(svg(bubble, 'text', { 'class': 'says', x: 99, y: -140 }), 'Who was that?!');

    // twitch: from 1 to 0 after something grated; isAwake: he sits in the bricks and looks at the visitor.
    return function (x, y, angle, clock, twitch, isAwake) {
      var breath = isAwake ? 0 : Math.sin(clock * 1.5);
      rhino.setAttribute('transform', placed(x, y, angle, 1));
      body.setAttribute('transform', 'scale(1 ' + (1 + 0.022 * breath).toFixed(4) + ')');
      head.setAttribute('transform', isAwake ? 'translate(0 -4) rotate(5 150 -50)' : 'translate(0 ' + (-0.8 - 0.8 * breath).toFixed(2) + ')');
      ear.setAttribute('transform', 'translate(136 -100) rotate(' + (isAwake ? 14 : -24 + 26 * twitch * Math.sin(clock * 34)).toFixed(1) + ')');
      eye.setAttribute('d', isAwake ? 'M76 -48A10 10 0 1 0 96 -48A10 10 0 1 0 76 -48' : CALM);
      mouth.setAttribute('d', isAwake ? 'M8 -8Q34 -22 64 -8' : 'M6 -14Q36 -6 64 -16');
      eye.style.fill = isAwake ? '#fff' : 'none';
      pupil.setAttribute('visibility', isAwake ? 'inherit' : 'hidden');
      bubble.setAttribute('visibility', isAwake ? 'visible' : 'hidden');
      sleeps.forEach(function (z, n) {
        var part = (clock * 0.22 + n / 3) % 1;
        z.setAttribute('transform', placed(34 + 46 * part + 7 * Math.sin(6 * part), -78 - 72 * part, 0, 0.6 + 0.9 * part));
        z.setAttribute('opacity', isAwake ? 0 : Math.sin(Math.PI * part).toFixed(2));
      });
    };
  }

  function makeHamster(parent) {
    var hamster = svg(parent, 'g', {});
    svg(hamster, 'ellipse', { cx: 0, cy: -13, rx: 17, ry: 14, fill: '#e0a054' });
    svg(hamster, 'ellipse', { cx: 4, cy: -9, rx: 11, ry: 9, fill: '#fff3dd' });
    svg(hamster, 'circle', { cx: 1, cy: -30, r: 5, fill: '#c98540' });
    svg(hamster, 'circle', { cx: 14, cy: -30, r: 5, fill: '#c98540' });
    svg(hamster, 'circle', { cx: 9, cy: -22, r: 11, fill: '#e0a054' });
    svg(hamster, 'ellipse', { cx: 15, cy: -18, rx: 7, ry: 5, fill: '#fff3dd' });
    svg(hamster, 'circle', { cx: 12, cy: -24, r: 2.2, fill: '#1c2329' });
    svg(hamster, 'circle', { cx: 21, cy: -20, r: 2, fill: '#c4506a' });
    svg(hamster, 'path', { d: 'M-9 0h9M4 0h9', stroke: '#c4506a', 'stroke-width': 4, 'stroke-linecap': 'round' });
    return function (x, y) { hamster.setAttribute('transform', placed(x, y, 0, 1)); };
  }

  function makeNight(picture) {
    var night = svg(picture, 'g', {}), n;
    svg(night, 'rect', { width: WIDE, height: HIGH, fill: '#16203c' });
    svg(night, 'circle', { cx: 492, cy: 58, r: 62, fill: 'rgba(255,244,200,.07)' });
    svg(night, 'circle', { cx: 492, cy: 58, r: 30, fill: '#fbf0c4' });
    svg(night, 'path', { d: 'M482 48a6 6 0 1 0 .1 0M504 66a4 4 0 1 0 .1 0M500 42a3 3 0 1 0 .1 0', fill: '#e6d9a4' });
    for (n = 0; n < 34; n++) svg(night, 'circle', { cx: (n * 211 + 17) % WIDE, cy: (n * 67 + 9) % 170, r: n % 4 ? 0.9 : 1.6, fill: '#dfe6ff' });
    svg(night, 'path', { d: 'M0 250Q30 170 74 214Q96 150 150 200Q200 160 250 214Q330 150 386 206Q440 150 486 204Q530 170 560 220V440H0Z', fill: '#101a30' });
    for (n = 0; n < 15; n++) svg(night, 'path', { d: 'M' + (n * 40) + ' 440V232l4 -8l4 8V440', fill: '#25304f' });
    svg(night, 'path', { d: 'M0 256H560M0 400H560', stroke: '#25304f', 'stroke-width': 6 });
    svg(night, 'path', { d: 'M0 ' + FLOOR + 'H560V505H0Z', fill: '#2c3a34' });
    svg(night, 'path', { d: 'M0 ' + FLOOR + 'H560', stroke: '#4a5e50', 'stroke-width': 4 });
    svg(night, 'path', { d: 'M66 500V458', stroke: '#6b4a2e', 'stroke-width': 7 });
    svg(night, 'rect', { x: 18, y: 446, width: 96, height: 32, rx: 4, fill: '#9a6f45', stroke: '#6b4a2e', 'stroke-width': 3 });
    setText(svg(night, 'text', { 'class': 'sign', x: 66, y: 469 }), 'Shhh!');
  }

  // Shows the wall, the rhino, the hamster and its heap. choose(brick) is called for a click or a key on a brick.
  function makeScene(parent, data, choose) {
    var picture = svg(parent, 'svg', { 'class': 'rhino-scene', viewBox: '0 0 ' + WIDE + ' ' + HIGH, role: 'group', 'aria-label': 'A rhino sleeps on a wall of ' + data.bricks.length + ' bricks. The arrow keys move from brick to brick; Enter takes one out.' });
    var clock = 0, twitch = 0, shake = 0, flights = [], dust = [], fall = null, focused = 0, home, bricks, wall, drawRhino, drawHamster, front, dustLayer;

    makeNight(picture);
    wall = svg(picture, 'g', {});
    drawRhino = makeRhino(picture);
    bricks = data.bricks.map(function (brick, b) {
      var one = makeBrick(wall, brick[2]);
      one.x = LEFT + (brick[1] + brick[2] / 2) * CELL;
      one.y = FLOOR - (brick[0] + 0.5) * CELL;
      one.name = 'Row ' + (brick[0] + 1) + ' from the ground, brick ' + data.bricks.slice(0, b + 1).filter(function (other) { return other[0] === brick[0]; }).length;
      one.element.setAttribute('role', 'button');
      one.element.onclick = function () { focused = b; choose(b); };
      one.element.onkeydown = function (event) { useKey(event, b); };
      return one;
    });
    dustLayer = svg(picture, 'g', { 'pointer-events': 'none' });
    drawHamster = makeHamster(picture);
    front = svg(picture, 'g', { 'pointer-events': 'none' });
    home = { x: LEFT, y: FLOOR - data.courses * CELL };

    function useKey(event, b) {
      var step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
      if (event.key === 'Enter' || event.key === ' ') choose(b);
      else if (step) focusNear(bricks[b], step);
      else return;
      event.preventDefault();
    }
    // Moves the keyboard to the nearest brick that is there: in the direction of step, or anywhere without it.
    function focusNear(from, step) {
      var near = -1, least = Infinity;
      bricks.forEach(function (one, b) {
        var x = one.x - from.x, y = one.y - from.y, isAhead = !step || x * step[0] + y * step[1] > 0, distance = Math.abs(x) + (step && step[0] ? 4 : 2) * Math.abs(y);
        if (!one.isGone && isAhead && distance < least) { least = distance; near = b; }
      });
      if (near < 0) return;
      focused = near;
      showFocus();
      bricks[near].element.focus();
    }
    function showFocus() {
      if (bricks[focused].isGone) focused = Math.max(0, bricks.findIndex(function (one) { return !one.isGone; }));
      bricks.forEach(function (one, b) { one.element.setAttribute('tabindex', b === focused && !fall ? 0 : -1); });
    }
    function addDust(x, y, count, spread) {
      for (var n = 0; n < count; n++) {
        dust.push({ element: svg(dustLayer, 'circle', { fill: '#cbb9a4' }), x: x + between(-spread, spread), y: y + between(-12, 12), dx: between(-26, 26), dy: between(-22, 6), size: between(3, 9), age: 0 });
      }
    }
    // Shows where the wall stood, and in it the brick that was needed and the one that tips, so that the visitor sees what was missing.
    function showOldWall(needed, tipping) {
      bricks.forEach(function (one, b) {
        var wide = data.bricks[b][2] * CELL - 5;
        if (one.isGone && b !== needed) return;
        svg(front, 'rect', { 'class': b === needed ? 'was needed' : b === tipping ? 'was tipping' : 'was', x: one.x - wide / 2, y: one.y - CELL / 2 + 2, width: wide, height: CELL - 5, rx: 4 });
      });
    }
    // Where the bricks and the rhino come to lie is drawn by lot, not calculated.
    function startFall(side, needed, tipping) {
      showOldWall(needed, tipping);
      flights[flights.length - 1].toX = WIDE + 60;                          // the hamster runs away with the last brick
      var rest = bricks.filter(function (one) { return !one.isGone; }), inRow = 7, last;
      fall = { seconds: 0, isDown: false };
      rest.sort(function (a, b) { return b.y - a.y || a.x - b.x; });
      rest.forEach(function (one, n) {
        var drift = side * between(5, 45) + between(-22, 22);
        one.landing = { x: Math.max(24, Math.min(WIDE - 24, one.x + drift)), y: FLOOR - 14 - 21 * Math.floor(n / inRow) + between(-5, 9), angle: between(-34, 34), start: 0.06 * (one.y < FLOOR - CELL) + between(0, 0.12) };
        one.landing.seconds = 0.16 + Math.sqrt(Math.max(0, one.landing.y - one.y)) * 0.045;
      });
      last = Math.max(1.6, rest.length / inRow);
      fall.rhino = { x: home.x + 24 * side, y: Math.min(FLOOR - 4, FLOOR + 14 - 19 * last), angle: 5 * (side || 1), seconds: 0.8 };
    }

    return {
      reset: function () {
        flights.forEach(function (one) { one.element.remove(); });
        dust.forEach(function (one) { one.element.remove(); });
        front.textContent = '';
        flights = [];
        dust = [];
        fall = null;
        shake = 0;
        bricks.forEach(function (one) {
          one.isGone = false;
          one.element.setAttribute('visibility', 'visible');
        });
      },
      // Pulls a brick out of the wall; done() is called when it is out. The brick flies on to place number on the heap.
      pull: function (b, number, done) {
        var one = bricks[b], flight = makeBrick(front, data.bricks[b][2]), hadFocus = document.activeElement === one.element;
        one.isGone = true;
        one.element.setAttribute('visibility', 'hidden');
        if (hadFocus) focusNear(one);
        Object.assign(flight, { fromX: one.x, fromY: one.y, toX: 330 + 27 * (number % 8) + 13 * (Math.floor(number / 8) % 2), toY: 492 - 13 * Math.floor(number / 8), seconds: 0, done: done });
        flights.push(flight);
        twitch = 1;
        shake = 1;
        addDust(one.x, one.y, 7, 30);
      },
      fall: startFall,
      isBusy: function () { return dust.length > 0 || flights.some(function (one) { return one.seconds < PULL + CARRY; }) || !!fall && fall.seconds < 2.2; },
      advance: function (seconds) {
        clock += seconds;
        twitch = Math.max(0, twitch - 1.1 * seconds);
        shake = Math.max(0, shake - 1.7 * seconds);
        flights.forEach(function (one) {
          one.seconds += seconds;
          if (one.done && one.seconds >= PULL) { var done = one.done; one.done = null; done(); }
        });
        dust = dust.filter(function (one) {
          one.age += seconds;
          if (one.age > 1.4) one.element.remove();
          return one.age <= 1.4;
        });
        if (!fall) return;
        fall.seconds += seconds;
        if (!fall.isDown && fall.seconds >= fall.rhino.seconds) {
          fall.isDown = true;
          shake = 5;
          for (var x = 60; x < WIDE; x += 55) addDust(x, FLOOR - 10, 5, 30);
        }
      },
      // glow: null, or how sure the network is about each brick; chosen: the brick that the network is about to take, or -1; framed: a list of bricks.
      draw: function (glow, chosen, framed) {
        var tremble = shake > 1 ? 1.1 * shake : 0.9 * shake, rhino = Object.assign({ angle: 0 }, home), part;
        bricks.forEach(function (one, b) {
          var x = one.x + tremble * Math.sin(clock * 61 + b * 2.4), y = one.y, angle = 0, to = one.landing, name;
          if (one.isGone) return;
          if (fall) {
            part = Math.max(0, Math.min(1, (fall.seconds - to.start) / to.seconds));
            x += (to.x - one.x) * part;
            y += (to.y - one.y) * part * part;
            angle = to.angle * part;
          }
          one.element.setAttribute('transform', placed(x, y, angle, 1));
          one.element.classList.toggle('chosen', b === chosen);
          one.element.classList.toggle('framed', framed.indexOf(b) >= 0);
          one.element.classList.toggle('still', !!fall);
          one.glow.style.fill = glow && !fall ? 'color-mix(in srgb,#ffd84a ' + Math.round(100 * glow[b]) + '%,#1b1530)' : 'transparent';
          name = one.name + (glow ? '. The network is ' + sureText(glow[b]) + ' sure that it can go.' : '');
          if (one.element.getAttribute('aria-label') !== name) one.element.setAttribute('aria-label', name);
        });
        flights.forEach(function (one) {
          var out = Math.min(1, one.seconds / PULL), away = Math.max(0, Math.min(1, (one.seconds - PULL) / CARRY)), size;
          away = away * away * (3 - 2 * away);
          size = (1 + 0.16 * out) * (1 - away) + 0.32 * away;
          one.element.setAttribute('transform', placed(one.fromX + (one.toX - one.fromX) * away + (out < 1 ? 1.5 * Math.sin(clock * 70) : 0), one.fromY + 7 * out + (one.toY - one.fromY - 7) * away - 40 * Math.sin(Math.PI * away), 0, size));
        });
        dust.forEach(function (one) {
          var age = one.age / 1.4;
          one.element.setAttribute('cx', one.x + one.dx * age);
          one.element.setAttribute('cy', one.y + one.dy * age);
          one.element.setAttribute('r', one.size * (1 + 1.6 * age));
          one.element.setAttribute('opacity', (0.5 * (1 - age)).toFixed(2));
        });
        if (fall) {
          part = Math.min(1, fall.seconds / fall.rhino.seconds);
          rhino.x += (fall.rhino.x - home.x) * part;
          rhino.y += (fall.rhino.y - home.y) * part * part;
          rhino.angle = fall.rhino.angle * part;
        }
        drawRhino(rhino.x, rhino.y + (shake > 1 ? 2 * Math.sin(clock * 50) : 0), rhino.angle, clock, twitch, !!fall && fall.isDown);
        drawHamster(296 + (fall ? Math.max(0, fall.seconds - 0.5) * 330 : 0), 498 - (fall ? 5 * Math.abs(Math.sin(clock * 14)) : 0));
        showFocus();
      }
    };
  }

  // ---- the words
  function sureText(value) { return value < 0.01 ? 'less than 1 %' : value > 0.99 ? 'more than 99 %' : Math.round(100 * value) + ' %'; }

  // The same function, which also knows how many milliseconds a call takes on average, without the first two: the browser is slow at first.
  function timed(calculate) {
    var total = 0, calls = 0;
    function run(here) {
      var start = performance.now(), result = calculate(here);
      if (++calls > 2) total += performance.now() - start;
      return result;
    }
    run.average = function () { return calls > 2 ? total / (calls - 2) : 0; };
    return run;
  }
  function millisecondsText(run) { return run.average() < 0.1 ? 'less than 0.1 ms' : run.average().toFixed(1) + ' ms'; }

  function makeRow(parent, name, colour, most) {
    var row = html(parent, 'div', 'rhino-row'), bar, value;
    row.style.setProperty('--own', colour);
    html(row, 'span', '', name);
    bar = html(html(row, 'div'), 'i');
    value = html(row, 'b');
    return function (count, text) {
      bar.style.width = 100 * count / most + '%';
      setText(value, text);
    };
  }

  // ---- the page
  function show(root, data) {
    var statics = makeStatics(data), findFall = timed(statics.findFall), judge = timed(makeNetwork(data)), isStill = examplePage.prefersStillness();
    var here, sure, sureOfLast, takers, order, given, isOver, isPlaying, waits, chosen, isShowingHints = false, visitorsEnd = null;
    var framed = [], neededBefore = data.needed, search = null, hasSeenFrames = false;
    var bar, next, hints, fresh, legend, left, right, results, words, message, lesson, times, count, scene, rows, showThis, wake;

    function newWall(first) {
      here = data.bricks.map(function () { return true; });
      sure = judge(here);
      takers = [];
      order = [];
      given = first || [];
      isOver = false;
      isPlaying = false;
      waits = 0;
      chosen = -1;
      framed = [];
      search = null;
      neededBefore = data.needed;
      setText(lesson, '');
      scene.reset();
    }
    // Which bricks are needed now? The calculation takes a few of them at every frame, so that the picture does not stop.
    function searchOn() {
      var start = performance.now(), more;
      while (search && search.left.length && performance.now() - start < 8) {
        var b = search.left.pop();
        if (!stand(b)) search.needed.push(b);
      }
      if (!search || search.left.length) return;
      more = search.needed.filter(function (b) { return neededBefore.indexOf(b) < 0; });
      neededBefore = search.needed;
      search = null;
      if (!more.length) { setText(message, 'He still sleeps, and no other brick became needed. Take one more.'); return; }
      hasSeenFrames = true;
      framed = more;
      setText(message, 'He still sleeps, but the calculation says: now ' + (more.length === 1 ? '1 more brick is needed (orange frame). Pull it' : more.length + ' more bricks are needed (orange frames). Pull one') + ', and the wall falls. ' + (data.needed.length ? 'Others were needed from the start: find them yourself.' : 'From here on, find them yourself.'));
    }
    function countOf(taker) { return takers.filter(function (one) { return one === taker; }).length; }
    function stand(b) {
      var rest = here.slice();
      rest[b] = false;
      return findFall(rest) === null;
    }
    // The first brick that can go, or -1; the bricks with the highest values are tried first. One is enough, and to try all of them takes long.
    function findLoose(values) {
      var likely = values.map(function (value, b) { return b; }).filter(function (b) { return here[b]; }).sort(function (a, b) { return values[b] - values[a]; });
      return likely.concat(-1).find(function (b) { return b < 0 || stand(b); });
    }
    // Why the wall fell without the brick that was just taken.
    function reason(tipping) {
      if (tipping) return tipping.isBare ? 'the brick in the white frame has nothing else to lie on.' : 'the brick in the white frame now lies on one half only, with nothing above that half to hold it down.';
      return statics.standsAtRest(here) ? 'the rest holds him only while he lies quite still.' : 'the others still lie on something, but together they cannot hold him.';
    }

    function take(b, taker) {
      var number = order.length, side, tipping;
      sureOfLast = sure[b];
      here[b] = false;
      side = findFall(here);
      order.push(b);
      sure = judge(here);
      if (side !== null) {
        isOver = true;
        tipping = statics.findTipping(here);
      }
      scene.pull(b, number, function () {
        if (side === null) {
          takers.push(taker);
          if (taker === 'you') setText(message, 'He still sleeps.');
          if (order.length !== takers.length) return;
          if (findLoose(sure) < 0) finish(null, taker);
          else if (taker === 'you' && !hasSeenFrames && neededBefore) search = { left: data.bricks.map(function (brick, n) { return n; }).filter(function (n) { return here[n]; }), needed: [] };
        } else {
          order.pop();
          scene.fall(side, b, tipping ? tipping.brick : -1);
          finish(side, taker, tipping);
        }
      });
    }
    // side: to which the wall fell, or null when it stands and no brick can go any more.
    function finish(side, taker, tipping) {
      var out = takers.length, yours = countOf('you'), networks = countOf('network'), text, told = [];
      isOver = true;
      isPlaying = false;
      if (side === null) text = 'He still sleeps, and the calculation says: not one more brick can go!';
      else if (taker === 'you') text = 'Your brick (orange frame) was needed: ' + reason(tipping);
      else if (sureOfLast > 0.5) text = 'The network was wrong: it was ' + sureText(sureOfLast) + ' sure that the brick in the orange frame could go, but it was needed.';
      else text = 'The network thought that every brick was needed, but not all were. It took the one in the orange frame, which was.';
      if (networks) text += ' The network calculated no force: it only looked at the picture.';
      setText(message, text);

      if (side !== null && taker === 'you') told.push('The network was ' + sureText(sureOfLast) + ' sure that your last brick could go.');
      if (visitorsEnd && visitorsEnd.isRepeated) told.push('From the same start you got ' + visitorsEnd.out + ' out, the network ' + out + '.');
      else if (yours === out && taker === 'you') visitorsEnd = { first: order.slice(0, 2), out: out };
      else if (yours) told.push('You chose ' + yours + ' of the ' + out + ' bricks.');
      if (networks) told.push('The network chose ' + networks + ' of these bricks.');
      setText(lesson, told.join(' '));
      results.hidden = false;
    }

    function choose(b) {
      if (isOver || !here[b]) return;
      isPlaying = false;
      chosen = -1;
      given = [];
      framed = [];
      if (search) { search = null; neededBefore = null; }        // the visitor was faster than the calculation
      visitorsEnd = null;
      take(b, 'you');
      drawPage();
    }
    function canRepeat() { return isOver && !!visitorsEnd && !visitorsEnd.isRepeated; }
    function startAgain() {
      newWall();
      visitorsEnd = null;
      isShowingHints = false;
      setText(message, 'A new wall. Tap a brick.');
      drawPage();
    }
    // The yellow button: the network plays, stops, or leaves a new wall to the visitor.
    function goOn() {
      if (isPlaying) {
        isPlaying = false;
        chosen = -1;
        setText(message, 'Your turn: tap a brick.');
      } else if (isOver && !canRepeat()) {
        startAgain();
        return;
      } else {
        if (isOver) {
          newWall(visitorsEnd.first.slice());
          visitorsEnd.isRepeated = true;
        }
        framed = [];
        search = null;
        neededBefore = null;
        isPlaying = true;
        isShowingHints = true;
        waits = 0;
      }
      drawPage();
    }
    function nextText() {
      if (isPlaying) return '■ Stop the network';
      if (isOver) return canRepeat() ? '▶ Let the network try from your start' : 'Now you: a new wall';
      return takers.length ? '▶ Let the network go on from here' : '▶ Let the network play';
    }
    // The network shows its choice, takes it, and waits a little. As in the program, the first two bricks of a wall are not its own choice.
    function playOn(seconds) {
      if (!isPlaying || isOver || (waits -= seconds) > 0) return;
      if (chosen >= 0) {
        take(chosen, order.length < 2 ? 'start' : 'network');
        given.shift();
        chosen = -1;
        waits = PULL + PAUSE;
        return;
      }
      if (given.length) {
        chosen = given[0];
        setText(message, 'The network starts with your brick.');
      } else if (order.length < 2) {
        chosen = findLoose(here.map(Math.random));
        setText(message, 'One of the first two bricks. They are drawn by lot, so that no two games are alike.');
      } else {
        chosen = best(here, sure);
        setText(message, 'The network is ' + (sure[chosen] < 0.5 ? 'only ' : '') + sureText(sure[chosen]) + ' sure that this brick can go' + (sure[chosen] < 0.5 ? ', and even less sure of all others.' : '.'));
      }
      waits = LOOK;
    }

    function drawPage() {
      scene.draw(isShowingHints && !isOver ? sure : null, chosen, framed);
      setText(count, takers.length);
      setText(next, nextText());
      setText(hints, isShowingHints && !isOver ? 'Hide what the network thinks' : 'Show what the network thinks');
      hints.disabled = isOver;
      legend.hidden = !isShowingHints || isOver;
      fresh.hidden = isOver && !canRepeat();                                       // then the yellow button says the same
      showThis(takers.length, takers.length);
      setText(times, findFall.average() ? 'On your device the network judges all bricks at one look, in ' + millisecondsText(judge) + '. The calculation needs ' + millisecondsText(findFall) + ' for each brick.' : '');
      wake();
    }

    examplePage.heading(root, 'Don’t wake the rhino: which brick can go?', 'A rhino sleeps on a wall of ' + data.bricks.length + ' loose bricks, and a hamster wants the bricks. Many can go, but one wrong brick brings the wall down. And which bricks are needed changes with every brick that goes.',
      'Can a small network see in a picture of the wall which bricks are needed, without calculating a force?');

    var panels = html(root, 'div', 'page-panels rhino-panels');
    left = html(panels, 'section', 'page-panel');
    left.style.setProperty('--own', 'var(--orange)');
    words = html(left, 'div', 'rhino-head');
    message = html(words, 'p', '', 'Tap a brick to pull it out. The rhino is as heavy as ' + data.rhino + ' bricks.');
    message.setAttribute('aria-live', 'polite');
    words = html(words, 'div', 'rhino-count');
    count = html(words, 'b');
    html(words, 'span', '', 'bricks out');
    scene = makeScene(left, data, choose);

    right = examplePage.panel(panels, 'var(--blue)', 'The network and its teacher', 'A calculation of all forces decides whether your wall falls. It was also the network’s teacher: for ' + data.walls.toLocaleString('en-US') + ' pictures of walls with holes, it said which bricks can go. On new walls the network is right for ' + Math.round(data.right) + ' of 100 bricks.');
    next = html(right, 'button', 'page-next page-next-fixed');
    bar = html(right, 'div', 'rhino-bar');
    hints = html(bar, 'button');
    fresh = html(bar, 'button', '', 'New wall');
    legend = html(right, 'p', 'rhino-note', 'Yellow: the network thinks that this brick can go. Dark: it thinks that the brick is needed.');
    next.onclick = goOn;
    hints.onclick = function () { isShowingHints = !isShowingHints; drawPage(); };
    fresh.onclick = startAgain;

    lesson = examplePage.lesson(right);
    results = html(right, 'div');
    results.hidden = true;
    html(results, 'h3', '', 'Bricks out before the wall falls (more is better)');
    rows = html(results, 'div', 'rhino-rows');
    showThis = makeRow(rows, 'This wall', 'var(--orange)', data.bricks.length);
    data.played.forEach(function (average, n) {
      makeRow(rows, ['Any brick, by lot', 'A brick that can go, by lot', 'The network’s choice'][n], ['var(--line)', 'var(--green)', 'var(--blue)'][n], data.bricks.length)(average, average.toFixed(1));
    });
    html(results, 'p', 'rhino-note', 'The last three are averages of ' + data.games + ' walls each. In the third row the calculation says which bricks can go, and one of them is drawn by lot. So no brick is wrong, but nobody plans ahead: the game is over when every brick that is left is needed. The network chooses the brick of which it is surest; only its first two are drawn by lot from those that can go, so that no two games are alike.');
    html(results, 'p', 'rhino-conclusion', data.conclusion);
    times = html(results, 'p', 'rhino-note');
    html(results, 'p', 'rhino-note', 'The calculation is careful: the wall must hold even when it leans ' + Math.round(data.lean * 180 / Math.PI) + '° to either side and the rhino moves a little. How the bricks tumble is only drawn.');
    examplePage.reference(root, ['That a network can see in a picture whether blocks will stand is known: ', ['Li and others, 2016', 'https://arxiv.org/abs/1604.00066'], ', and ',
      ['Lerer, Gross and Fergus, 2016', 'https://arxiv.org/abs/1603.01312'], '.']);

    wake = examplePage.frameLoop(function () { return !isStill || isPlaying || !!search || scene.isBusy(); }, function (seconds) { playOn(seconds); searchOn(); scene.advance(seconds); drawPage(); });
    newWall();
    drawPage();
  }

  return { show: show };
}());
