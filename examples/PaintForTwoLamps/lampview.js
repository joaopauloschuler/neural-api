// Shows a picture that changes with the lamp: lampView.show(element, data) is the only entry.
// data is what the end of PaintForTwoLamps.lpr writes. mixAll and look follow Answer, Reflect and Look there.
var lampView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText, WAVES = 81, FIRST = 380, STEP = 5;
  var TO_XYZ = [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]];
  var TO_RGB = [[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]];
  var LAMPS = ['round lamp', 'pointed lamp'];
  var BANDS = [[[442, 'violet', '#8a5cff'], [506, 'sea green', '#19c98b'], [596, 'orange', '#ff9a1f']], [[474, 'blue', '#2f8dff'], [542, 'yellow-green', '#8fdc22'], [638, 'red', '#ff3b2f']]];
  var FRAME_SECONDS = 0.9, OFF = 10;                         // a frame of the practice; the colour error that everybody sees
  var COLOURS = [['yellow', [0.60, 0.42, 0.03]], ['orange', [0.60, 0.17, 0.02]], ['red', [0.45, 0.03, 0.03]], ['green', [0.05, 0.30, 0.06]], ['blue', [0.03, 0.12, 0.40]],
    ['light gray', [0.60, 0.60, 0.60]], ['black', [0.02, 0.02, 0.03]]];
  // One letter for each dot: the first letter of the colour, w for light gray, k for black.
  var LETTERS = 'yorgbwk', DRAWINGS = [
    ['A smile or a frown', ['bbbbbyyyyyyybbbbb', 'bbbbyyyyyyyyybbbb', 'bbbbyykyyykyybbbb', 'bbbbyykyyykyybbbb', 'bbbbyyyyyyyyybbbb', 'bbbbyykyyykyybbbb', 'bbbbyyykkkyyybbbb', 'bbbbbyyyyyyybbbbb', 'bbbbbbbbbbbbbbbbb'],
      ['bbbbbyyyyyyybbbbb', 'bbbbyyyyyyyyybbbb', 'bbbbyykyyykyybbbb', 'bbbbyykyyykyybbbb', 'bbbbyyyyyyyyybbbb', 'bbbbyyykkkyyybbbb', 'bbbbyykyyykyybbbb', 'bbbbbyyyyyyybbbbb', 'bbbbbbbbbbbbbbbbb']],
    ['Day or night', ['bbbbbbbbbbbbbbbbb', 'bbbyyybbbbbbbbbbb', 'bbyyyyybbbbbbrbbb', 'bbyyyyybbbbbrrrbb', 'bbyyyyybbbbrrrrrb', 'bbbyyybbbbbwwwwwb', 'bbbbbbbbbbbwbwbwb', 'gggggggggggwwwwwg', 'ggggggggggggggggg'],
      ['kkkkkkkkkkwkkkkkk', 'kkkkkkkkkkkkkkkkk', 'kwkkkwwkkkkkkkkkk', 'kkkkkkwwkkkkkkkkk', 'kkkkkkwwkkkkkkkwk', 'kkkkkwwkkkkkkkkkk', 'kkkkkkkkkkkykykkk', 'kkkkkkkkkkkkkkkkk', 'kkkkkkkkkkkkkkkkk']],
    ['Empty', Array(9).fill('wwwwwwwwwwwwwwwww'), Array(9).fill('wwwwwwwwwwwwwwwww')]];

  // ---- light, paint and eye ----

  function times(matrix, v) { return matrix.map(function (row) { return row[0] * v[0] + row[1] * v[1] + row[2] * v[2]; }); }
  function gamma(value) { return value <= 0.0031308 ? 12.92 * value : 1.055 * Math.pow(value, 1 / 2.4) - 0.055; }
  // The only place where a colour becomes a colour of the screen. linear: red, green and blue, 1 is a perfect white.
  function css(linear) {
    return 'rgb(' + linear.map(function (value) { return Math.round(255 * gamma(Math.max(0, Math.min(1, value)))); }).join(',') + ')';
  }

  function makeEye(data) {
    var inks = { special: examplePage.singles(data.special), ordinary: examplePage.singles(data.ordinary) };
    var INKS = inks.special.length / WAVES;

    function lab(xyz) {
      var f = xyz.map(function (value, j) { var t = value / data.white[j]; return t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116; });
      return [116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])];
    }
    function wanted(rgb) { return lab(times(TO_XYZ, rgb.map(function (value, j) { return value * data.screen[j]; }))); }
    function reflect(amounts, kind) {
      return Float64Array.from({ length: WAVES }, function (_, i) {
        var sum = 0, k;
        for (k = 0; k < INKS; k++) sum += amounts[k] * inks[kind][k * WAVES + i];
        return data.paper * Math.exp(-sum);
      });
    }
    function look(sent, lamp) {
      var xyz = [0, 0, 0], i, j, at = lamp * WAVES * 3;
      for (i = 0; i < WAVES; i++) for (j = 0; j < 3; j++) xyz[j] += sent[i] * data.seen[at++];
      return { lab: lab(xyz), css: css(times(TO_RGB, xyz).map(function (value, n) { return value / data.screen[n]; })) };
    }
    // All dots of a picture: [dot][lamp] with lab and css. amounts: the inks of one dot after the other.
    function lookAll(amounts, kind) {
      return Array.from({ length: amounts.length / INKS }, function (_, dot) {
        var sent = reflect(amounts.subarray(dot * INKS, (dot + 1) * INKS), kind);
        return [look(sent, 0), look(sent, 1)];
      });
    }
    return { INKS: INKS, wanted: wanted, reflect: reflect, look: look, lookAll: lookAll };
  }

  function distance(p, q) { return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]); }

  // ---- drawings ----

  function drawLamp(parent, x, isPointed) {
    var lamp = svg(parent, 'g', { transform: 'translate(' + x + ' 0)' });
    var beam = svg(lamp, 'path', { d: 'M-24 76L' + (320 - x - 205) + ' 330H' + (320 - x + 205) + 'L24 76Z', fill: '#fff' }), bulb;
    svg(lamp, 'path', { d: 'M0 0V40', stroke: '#15171a', 'stroke-width': 4 });
    bulb = svg(lamp, 'circle', { cx: 0, cy: 78, r: 13 });
    svg(lamp, 'path', { d: isPointed ? 'M0 26L42 78H-42Z' : 'M-42 78A42 44 0 0 1 42 78Z', fill: isPointed ? '#3c78a8' : '#a8553c', stroke: '#15171a', 'stroke-width': 3, 'stroke-linejoin': 'round' });
    return { beam: beam, bulb: bulb };
  }

  // A picture of 17 x 9 dots. Returns the dots, one row after the other.
  function drawDots(parent, x, y, size, across, count) {
    return Array.from({ length: count }, function (_, n) {
      return svg(parent, 'rect', { x: x + n % across * size + size * 0.03, y: y + Math.floor(n / across) * size + size * 0.03, width: size * 0.94, height: size * 0.94, rx: size * 0.24 });
    });
  }

  function drawCat(parent) {
    var cat = svg(parent, 'g', { transform: 'translate(172 372)' }), parts = {}, side, eyes;
    svg(cat, 'path', { d: 'M48 84C120 96 112 30 92 34C78 38 100 60 60 66', fill: 'none', stroke: '#8d8fa0', 'stroke-width': 13, 'stroke-linecap': 'round' });
    svg(cat, 'path', { d: 'M-46 98C-56 30 -28 8 0 8S56 30 46 98Z', fill: '#8d8fa0' });
    svg(cat, 'ellipse', { cx: 0, cy: 72, rx: 24, ry: 28, fill: '#d9dae3' });
    svg(cat, 'path', { d: 'M-34 98a14 10 0 0 1 28 0zM6 98a14 10 0 0 1 28 0z', fill: '#d9dae3' });
    parts.head = svg(cat, 'g', {});
    svg(parts.head, 'path', { d: 'M-46 -10L-44 -62L-14 -42H14L44 -62L46 -10C46 18 24 28 0 28S-46 18 -46 -10Z', fill: '#8d8fa0' });
    svg(parts.head, 'path', { d: 'M-38 -34L-37 -50L-26 -41ZM38 -34L37 -50L26 -41Z', fill: '#f0a7b0' });
    svg(parts.head, 'path', { d: 'M0 -42V-28M-10 -41V-31M10 -41V-31', stroke: '#5f6172', 'stroke-width': 4, 'stroke-linecap': 'round' });
    for (side = -1; side <= 1; side += 2) svg(parts.head, 'circle', { cx: 19 * side, cy: -11, r: 14, fill: '#fff' });
    eyes = svg(parts.head, 'g', {});
    parts.pupils = [-19, 19].map(function (x) { return svg(eyes, 'circle', { cx: x + 5, cy: -17, r: 6, fill: '#15171a' }); });
    svg(parts.head, 'path', { d: 'M-5 4H5L0 9Z', fill: '#f0a7b0' });
    svg(parts.head, 'path', { d: 'M-52 2L-26 8M-52 16L-26 13M52 2L26 8M52 16L26 13', stroke: '#e9ecef', 'stroke-width': 1.6 });
    parts.hungry = svg(parts.head, 'g', {});
    svg(parts.hungry, 'path', { d: 'M-15 11Q0 20 15 11Q11 25 0 25T-15 11Z', fill: '#5c1f2b' });
    svg(parts.hungry, 'path', { d: 'M2 18Q14 14 13 27Q11 36 4 31Z', fill: '#ff7f93' });
    parts.puzzled = svg(cat, 'g', {});
    svg(parts.puzzled, 'ellipse', { cx: 0, cy: 17, rx: 4, ry: 5, fill: '#5c1f2b' });
    svg(parts.puzzled, 'text', { x: -78, y: -26, 'font-size': 46, 'font-weight': 700, fill: '#ffd23e' }).textContent = '?';
    return parts;
  }

  function drawGoose(parent) {
    var goose = svg(parent, 'g', { transform: 'translate(496 362) scale(0.92)' }), parts = {};
    svg(goose, 'path', { d: 'M-14 100v22h-18M18 100v22h-18', stroke: '#ff9a1f', 'stroke-width': 7, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
    svg(goose, 'path', { d: 'M-34 44C-40 96 -20 112 10 110C60 108 84 66 92 34C66 44 40 40 22 26Z', fill: '#f8f9fa' });
    svg(goose, 'path', { d: 'M-26 60C-34 20 -14 0 -18 -40A22 22 0 0 1 26 -40C28 0 34 20 28 50Z', fill: '#f8f9fa' });
    svg(goose, 'path', { d: 'M-34 46Q0 62 40 34L52 100Q10 118 -28 98Z', fill: '#4d6fb3' });
    svg(goose, 'circle', { cx: 26, cy: 88, r: 6, fill: '#ff9a1f' });
    svg(goose, 'circle', { cx: 6, cy: 74, r: 5, fill: '#ff6b6b' });
    svg(goose, 'path', { d: 'M-14 -42L-50 -32L-14 -24Z', fill: '#ff9a1f', stroke: '#c96f00', 'stroke-width': 1.5 });
    svg(goose, 'path', { d: 'M-30 -58C-34 -84 34 -88 40 -58Z', fill: '#c2255c' });
    svg(goose, 'path', { d: 'M4 -78V-88', stroke: '#c2255c', 'stroke-width': 5, 'stroke-linecap': 'round' });
    parts.open = svg(goose, 'circle', { cx: -2, cy: -42, r: 5, fill: '#15171a' });
    parts.glad = svg(goose, 'path', { d: 'M-10 -39Q-2 -50 6 -39', fill: 'none', stroke: '#15171a', 'stroke-width': 4, 'stroke-linecap': 'round' });
    svg(goose, 'path', { d: 'M-14 70L-74 22', stroke: '#b07d3c', 'stroke-width': 6, 'stroke-linecap': 'round' });
    svg(goose, 'path', { d: 'M-70 32L-86 8L-62 24Z', fill: '#ff8a3c' });
    svg(goose, 'path', { d: 'M20 66Q-4 58 -22 74L-10 82Q4 72 18 80Z', fill: '#f8f9fa' });
    return parts;
  }

  // The room with both lamps, the picture, the cat and the painter.
  function drawRoom(parent, across, count) {
    var room = svg(parent, 'svg', { viewBox: '0 0 640 476', 'class': 'lamp-room', role: 'img' }), n, parts = { room: room };
    svg(room, 'rect', { width: 640, height: 476, fill: '#4b4a57' });
    for (n = 0; n < 8; n++) svg(room, 'rect', { x: n * 80, width: 40, height: 420, fill: '#504f5d' });
    svg(room, 'rect', { y: 420, width: 640, height: 56, fill: '#6b5140' });
    svg(room, 'path', { d: 'M0 438H640M0 458H640', stroke: '#5a4334', 'stroke-width': 2 });
    parts.lamps = [drawLamp(room, 96, false), drawLamp(room, 544, true)];
    svg(room, 'rect', { x: 129, y: 96, width: 382, height: 214, rx: 5, fill: '#b98a3e', stroke: '#7d5a22', 'stroke-width': 3 });
    svg(room, 'rect', { x: 138, y: 105, width: 364, height: 196, fill: '#15171a' });
    parts.dots = drawDots(room, 141.5, 108.5, 21, across, count);
    parts.cat = drawCat(room);
    parts.goose = drawGoose(room);
    return parts;
  }

  // The light of one lamp: thin outlines are what it sends, filled parts are what the paint sends back, the white line is the paint.
  function drawLight(parent, name, lamp) {
    var g = svg(parent, 'g', { transform: 'translate(0 ' + (10 + lamp * 176) + ')' }), parts = {};
    svg(g, 'text', { x: 14, y: 16, 'font-weight': 700 }).textContent = 'Light of the ' + name;
    svg(g, 'path', { d: 'M14 138H494', stroke: '#6c757d' });
    parts.outline = BANDS[lamp].map(function (band) { return svg(g, 'path', { fill: band[2], 'fill-opacity': 0.16, stroke: band[2], 'stroke-width': 1.5 }); });
    parts.filled = BANDS[lamp].map(function (band) { return svg(g, 'path', { fill: band[2] }); });
    parts.line = svg(g, 'path', { fill: 'none', stroke: '#fff', 'stroke-width': 2.5 });
    parts.shares = BANDS[lamp].map(function (band) {
      svg(g, 'text', { x: waveX(band[0]), y: 155, 'class': 'lamp-small' }).textContent = band[1];
      return svg(g, 'text', { x: waveX(band[0]), y: 34, 'class': 'lamp-share' });
    });
    parts.swatch = svg(g, 'rect', { x: 522, y: 46, width: 96, height: 92, rx: 20 });
    svg(g, 'text', { x: 570, y: 34, 'class': 'lamp-small' }).textContent = 'looks like this';
    return parts;
  }
  function waveX(wave) { return 14 + (wave - 390) / (700 - 390) * 480; }

  function show(root, data) {
    var page = examplePage, eye = makeEye(data), network = exampleNet.load(data.net), across = data.bowl[0].length, letters = data.bowl.join(''), count = letters.length;
    var light = page.singles(data.light), paints = data.paints.map(eye.wanted), fish = [], LAMP_OFF = '#2f3036';
    var film = data.film.map(function (frame) { return { pairs: frame.pairs, error: frame.error, dots: eye.lookAll(page.singles(frame.amounts), 'special') }; });
    var ordinary = mixOf(data.mixes[0], 'ordinary'), special = mixOf(data.mixes[data.mixes.length - 1], 'special');
    var scene = 0, scenes, lamp = 0, seconds = 0, dot, chartPaint = special, colour = 0, own = [], ownKind = 0, cursor = 0, isDown = false;
    var box, name, rule, room, roomBox, state, lampButtons, pairs, pairBox, pads, bar, paintButtons, drawingButtons, chartBox, chart, choice, choiceDots, choiceBar, dotPicture, title, texts, test, next, again, wake;

    letters.split('').forEach(function (letter, n) { if (letter === 'f' || letter === 'o') fish.push(n); });
    dot = fish.filter(function (n) { return letters[n] === 'f'; })[10];

    function mixOf(mix, kind) {
      var amounts = page.singles(mix.amounts);
      return { kind: kind, amounts: amounts, dots: eye.lookAll(amounts, kind), isShown: mix.isShown, isHidden: mix.isHidden };
    }
    function nearest(seen) {
      var far = paints.map(function (paint) { return distance(paint, seen); });
      return data.names[far.indexOf(Math.min.apply(null, far))];
    }
    function hasFish(mix, l) { return fish.filter(function (n) { return 'fo'.indexOf(nearest(mix.dots[n][l].lab)) >= 0; }).length >= fish.length / 2; }
    var works = special.isShown && special.isHidden;

    // ---- the three pictures of the panel on the left ----

    function drawRoomNow(mix) {
      var seesFish = hasFish(mix, lamp), isGlad = mix === special && lamp === 1 && works;
      room.lamps.forEach(function (one, n) {
        one.beam.setAttribute('opacity', n === lamp ? 0.13 : 0);
        one.bulb.setAttribute('fill', n === lamp ? '#fff' : LAMP_OFF);
      });
      room.dots.forEach(function (e, n) { e.setAttribute('fill', mix.dots[n][lamp].css); });
      room.cat.hungry.style.display = seesFish ? '' : 'none';
      room.cat.puzzled.style.display = seesFish ? 'none' : '';
      room.cat.head.setAttribute('transform', seesFish ? '' : 'rotate(-9)');
      room.cat.pupils.forEach(function (e) { e.setAttribute('r', seesFish ? 9 : 5); });
      room.goose.open.style.display = isGlad ? 'none' : '';
      room.goose.glad.style.display = isGlad ? '' : 'none';
      setText(state, 'The ' + LAMPS[lamp] + ' is on. The cat sees ' + (seesFish ? 'a goldfish.' : mix.isHidden || lamp === 0 ? 'no goldfish.' : 'a strange shape.'));
      room.room.setAttribute('aria-label', 'A picture of a fish bowl between two lamps, a cat and a goose with a brush. ' + state.textContent);
      page.press(lampButtons, lamp);
    }

    function drawPairs(wanted, dots, marks) {
      [0, 1].forEach(function (l) {
        pairs[l].wanted.forEach(function (e, n) { e.setAttribute('fill', css(wanted[l][n])); });
        pairs[l].shown.forEach(function (e, n) {
          e.setAttribute('fill', dots[n][l].css);
          if (marks && marks[l][n]) { e.setAttribute('stroke', '#ff4fd8'); e.setAttribute('stroke-width', 1.6); } else e.removeAttribute('stroke');
        });
      });
    }
    function bowlWanted() {
      function rgb(letter) { return data.paints[data.names.indexOf(letter)]; }
      return [letters.split('').map(rgb), letters.replace(/[fo]/g, 'w').split('').map(rgb)];
    }

    function path(heights, l, from, to) {
      var i, d = '';
      for (i = 0; i < WAVES; i++) if (FIRST + i * STEP >= from && FIRST + i * STEP <= to) d += (d ? 'L' : 'M') + waveX(FIRST + i * STEP).toFixed(1) + ' ' + (138 - 96 * heights(i)).toFixed(1);
      return d;
    }
    function drawChart(sent) {
      [0, 1].forEach(function (l) {
        BANDS[l].forEach(function (band, b) {
          var from = band[0] - 30, to = band[0] + 30, at = Math.round((band[0] - FIRST) / STEP), top = light.subarray(l * WAVES, (l + 1) * WAVES).reduce(function (a, v) { return Math.max(a, v); }, 0);
          chart[l].outline[b].setAttribute('d', path(function (i) { return light[l * WAVES + i] / top; }, l, from, to));
          chart[l].filled[b].setAttribute('d', path(function (i) { return light[l * WAVES + i] / top * sent[i] / data.paper; }, l, from, to));
          setText(chart[l].shares[b], Math.round(100 * sent[at] / data.paper) + ' %');
        });
        chart[l].line.setAttribute('d', path(function (i) { return sent[i] / data.paper; }, l, 390, 700));
        chart[l].swatch.setAttribute('fill', eye.look(sent, l).css);
      });
    }
    function sentBy(mix, n) { return eye.reflect(mix.amounts.subarray(n * eye.INKS, (n + 1) * eye.INKS), mix.kind); }
    // Such as "2 % of the violet, 8 % of the sea green and 80 % of the orange".
    function sharesText(sent, l) {
      return BANDS[l].map(function (band) { return Math.round(100 * sent[Math.round((band[0] - FIRST) / STEP)] / data.paper) + ' % of the ' + band[1]; }).join(', ').replace(/, ([^,]*)$/, ' and $1');
    }
    function lookName(lab) { return { f: 'the fish', o: 'the eye of the fish', w: 'the water', g: 'the glass', '.': 'the wall' }[nearest(lab)]; }

    // ---- the visitor's picture ----

    function startDrawing(n) {
      ownKind = n;
      own = [1, 2].map(function (l) { return DRAWINGS[n][l].join('').split('').map(function (letter) { return LETTERS.indexOf(letter); }); });
      draw();
    }
    function mixOwn() {
      var amounts = new Float32Array(count * eye.INKS), known = {}, n, l, inputs, key, answer;
      for (n = 0; n < count; n++) {
        key = own[0][n] + ' ' + own[1][n];
        if (!known[key]) {
          inputs = [];
          for (l = 0; l < 2; l++) { answer = eye.wanted(COLOURS[own[l][n]][1]); inputs.push(answer[0] / 50 - 1, answer[1] / 50, answer[2] / 50); }
          known[key] = Array.from(network(inputs), function (value) { return data.limit / (1 + Math.exp(-value)); });
        }
        amounts.set(known[key], n * eye.INKS);
      }
      return eye.lookAll(amounts, 'special');
    }
    function drawOwn() {
      var dots = mixOwn(), sum = 0, off = 0, worst = 0, hardest = 0, marks = [0, 1].map(function (l) {
        return own[l].map(function (paint, n) {
          var far = distance(dots[n][l].lab, eye.wanted(COLOURS[paint][1]));
          sum += far / (2 * count);
          if (far > worst) { worst = far; hardest = n; }
          return far > OFF;
        });
      });
      own[0].forEach(function (_, n) { if (marks[0][n] || marks[1][n]) off++; });
      drawPairs(own.map(function (picture) { return picture.map(function (paint) { return COLOURS[paint][1]; }); }), dots, marks);
      page.press(paintButtons, colour);
      page.press(drawingButtons, ownKind);
      setText(state, off ? off + ' of ' + count + ' dots clearly ' + (off === 1 ? 'misses' : 'miss') + ' a wanted colour (pink frames).' : 'No dot clearly misses a wanted colour.');
      return { error: sum, off: off, pair: [0, 1].map(function (l) { return COLOURS[own[l][hardest]][0]; }) };
    }
    function paintDot(l, n) {
      if (own[l][n] === colour) return;
      own[l][n] = colour;
      ownKind = -1;
      draw();
    }
    function addPad(pad, l) {
      function at(event) {
        var area = pad.getBoundingClientRect(), x = Math.floor((event.clientX - area.left) / area.width * across), y = Math.floor((event.clientY - area.top) / area.height * count / across);
        if (scenes[scene].view === 'own' && x >= 0 && y >= 0 && x < across && y < count / across) paintDot(l, y * across + x);
      }
      pad.onpointerdown = function (event) { if (scenes[scene].view !== 'own') return; isDown = true; pad.setPointerCapture(event.pointerId); at(event); };
      pad.onpointermove = function (event) { if (isDown) at(event); };
      pad.onpointerup = pad.onpointercancel = function () { isDown = false; };
      pad.onkeydown = function (event) {
        var step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -across, ArrowDown: across }[event.key];
        if (scenes[scene].view !== 'own' || !(step || event.key === ' ' || event.key === 'Enter')) return;
        event.preventDefault();
        if (step && cursor + step >= 0 && cursor + step < count) cursor += step;
        if (!step) paintDot(l, cursor);
        showCursor(l);
      };
      pad.onfocus = function () { if (pad.matches(':focus-visible')) showCursor(l); };
      pad.onblur = function () { showCursor(-1); };
    }
    function showCursor(l) {
      pairs.forEach(function (pair, n) {
        pair.wanted.forEach(function (e, m) { if (n === l && m === cursor) { e.setAttribute('stroke', '#fff'); e.setAttribute('stroke-width', 2.5); } else e.removeAttribute('stroke'); });
      });
    }

    // ---- the story ----

    function isPractising() { return scenes[scene].view === 'film' && seconds < film.length * FRAME_SECONDS; }
    function goTo(n) {
      scene = n;
      seconds = page.prefersStillness() ? 1e9 : 0;
      if (scenes[n].lamp !== undefined) lamp = scenes[n].lamp;
      chartPaint = special;
      draw();
    }
    function draw() {
      var current = scenes[scene], view = current.view, frame, sent, lines, result;
      setText(name, current.name);
      setText(rule, current.rule);
      roomBox.hidden = view !== 'room';
      lampButtons[0].parentNode.parentNode.hidden = !current.isFree;
      pairBox.hidden = view !== 'film' && view !== 'own';
      bar.hidden = view !== 'film';
      paintButtons[0].parentNode.parentNode.hidden = view !== 'own';
      chartBox.hidden = view !== 'light';
      choice.hidden = !current.isDot;
      state.hidden = view === 'light';
      test.hidden = !current.isTest;
      again.hidden = view !== 'film' || isPractising();
      if (view === 'room') drawRoomNow(current.mix);
      if (view === 'film') {
        frame = film[Math.min(film.length - 1, Math.floor(seconds / FRAME_SECONDS))];
        drawPairs(bowlWanted(), frame.dots);
        bar.value = Math.min(1, seconds / (film.length * FRAME_SECONDS));
        setText(state, 'After ' + frame.pairs.toLocaleString('en-US') + ' pairs: colour error ' + frame.error.toFixed(1) + ' (about 2 is just visible)');
      }
      if (view === 'light') {
        sent = current.isDot ? sentBy(chartPaint, dot) : new Float64Array(WAVES).fill(data.paper);
        drawChart(sent);
        page.press(choiceBar, chartPaint === special ? 0 : 1);
        choiceDots.forEach(function (e, n) {
          e.setAttribute('fill', chartPaint.dots[n][0].css);
          if (n === dot) { e.setAttribute('stroke', '#fff'); e.setAttribute('stroke-width', 3); } else e.removeAttribute('stroke');
        });
      }
      if (view === 'own') result = drawOwn();
      pads.forEach(function (pad) {
        pad.classList.toggle('lamp-pad', view === 'own');
        if (view === 'own') pad.tabIndex = 0; else pad.removeAttribute('tabindex');
      });
      pairs.forEach(function (pair) { setText(pair.first, view === 'own' ? 'You want' : 'Wanted'); });
      setText(title, current.title);
      lines = current.text(sent, result);
      texts.forEach(function (e, n) { setText(e, lines[n] || ''); });
      setText(next, isPractising() ? 'Skip' : current.next);
      wake();
    }

    page.heading(root, data.title, data.problem, 'How can one dot of paint be orange here and look like water there?');
    var stage = html(root, 'div', 'lamp-stage'), story, head;
    box = page.panel(stage, 'var(--orange)', 'The picture', ' ');
    name = box.firstChild;
    rule = name.nextSibling;
    roomBox = html(box, 'div');
    room = drawRoom(roomBox, across, count);
    head = html(box, 'div', 'page-bar');
    paintButtons = page.buttons(head, 'Colour', COLOURS.map(function () { return ''; }), function (n) { colour = n; draw(); });
    paintButtons[0].parentNode.classList.add('lamp-paints');
    paintButtons.forEach(function (button, n) { button.style.setProperty('--paint', css(COLOURS[n][1])); button.setAttribute('aria-label', COLOURS[n][0]); button.title = COLOURS[n][0]; });
    drawingButtons = page.buttons(head, 'Begin with', DRAWINGS.map(function (one) { return one[0]; }), startDrawing);
    pairBox = html(box, 'div', 'lamp-pairs');
    pads = [];
    pairs = LAMPS.map(function (lampName, l) {
      var pair = {};
      ['wanted', 'shown'].forEach(function (key) {
        var cell = html(pairBox, 'div'), caption = html(cell, 'h3'), picture = svg(cell, 'svg', { viewBox: '0 0 ' + across * 20 + ' ' + count / across * 20 });
        if (key === 'wanted') { pair.first = html(caption, 'b', '', 'Wanted'); pads.push(picture); addPad(picture, l); picture.setAttribute('aria-label', 'Your picture for the ' + lampName + '. Arrow keys move, the space bar paints.'); }
        else html(caption, 'b', '', 'The paint shows');
        caption.append(' under the ' + lampName);
        pair[key] = drawDots(picture, 0, 0, 20, across, count);
      });
      return pair;
    });
    bar = html(box, 'progress');
    bar.setAttribute('aria-label', 'The practice');
    chartBox = html(box, 'div');
    chart = svg(chartBox, 'svg', { viewBox: '0 0 640 350', 'class': 'lamp-chart', role: 'img', 'aria-label': 'The three bands of light of each lamp, and how much of each comes back.' });
    chart = LAMPS.map(function (lampName, l) { return drawLight(chart, lampName, l); });
    choice = html(chartBox, 'div', 'lamp-choice');
    dotPicture = svg(choice, 'svg', { viewBox: '0 0 ' + across * 20 + ' ' + count / across * 20 });
    choiceDots = drawDots(dotPicture, 0, 0, 20, across, count);
    choiceDots.forEach(function (e, n) { e.onclick = function () { dot = n; draw(); }; });
    dotPicture.tabIndex = 0;
    dotPicture.setAttribute('aria-label', 'The dots of the picture. Arrow keys choose a dot.');
    dotPicture.onkeydown = function (event) {
      var step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -across, ArrowDown: across }[event.key];
      if (!step) return;
      event.preventDefault();
      if (dot + step >= 0 && dot + step < count) { dot += step; draw(); }
    };
    head = html(choice, 'div');
    html(head, 'p', '', 'The white line: how much of each colour the paint sends back. Tap another dot of the picture to see its paint.');
    choiceBar = page.buttons(html(head, 'div', 'page-bar'), 'Paint', ['special', 'ordinary'], function (n) { chartPaint = n ? ordinary : special; draw(); });
    state = html(box, 'p', 'lamp-state');
    lampButtons = page.buttons(html(box, 'div', 'page-bar'), 'Lamp', ['Round', 'Pointed'], function (n) { lamp = n; draw(); });

    story = html(stage, 'section', 'page-panel lamp-story');
    story.style.setProperty('--own', '#ffd23e');
    title = html(story, 'h2');
    test = html(story, 'table', 'lamp-test');
    head = html(test, 'tr');
    ['Fish dots with the wanted colour, of ' + data.fishDots, 'round lamp', 'pointed lamp'].forEach(function (text) { html(head, 'th', '', text); });
    data.mixes.forEach(function (mix) {
      var row = html(test, 'tr');
      html(row, 'th', '', mix.name);
      html(row, 'td', '', String(mix.right[0]));
      html(row, 'td', '', String(mix.right[1]));
    });
    texts = html(story, 'div', 'lamp-texts');
    texts.setAttribute('aria-live', 'polite');
    texts = [0, 1, 2, 3].map(function () { return html(texts, 'p'); });
    next = html(story, 'button', 'page-next');
    again = html(story, 'button', '', '↺ Watch the practice again');
    again.style.marginTop = '10px';

    var ROOM = 'Both lamps look equally white.', NEW = 'The picture with special inks', OLD = 'The picture in ordinary paint';
    scenes = [
      { view: 'room', mix: ordinary, lamp: 0, name: OLD, rule: ROOM, title: 'First, ordinary paint', next: 'Switch to the pointed lamp', text: function () {
        return ['The round lamp is on. The goose has used ordinary paint, and the cat ' + (hasFish(ordinary, 0) ? 'likes what it sees: a goldfish.' : 'sees no goldfish yet.'), 'What will the cat see under the other lamp?'];
      } },
      { view: 'room', mix: ordinary, lamp: 1, isFree: true, name: OLD, rule: ROOM, title: hasFish(ordinary, 1) ? 'The fish is still there' : 'The fish looks different', next: 'Let a network mix the paint', text: function () {
        return ['White is white, so the room looks the same as before' + (hasFish(ordinary, 1) ? ', and the picture almost the same.' : '.'), 'For the trick, every dot of the fish needs paint with two colours: orange under the round lamp, and the colour of water under the pointed lamp.', 'Which inks must the goose mix, and how much of each?'];
      } },
      { view: 'film', name: 'What the network mixes for the fish', rule: 'The same paint under both lamps, at some moments of the practice.', title: 'A small neural network practises', next: 'Hang up the new picture', text: function () {
        return ['It has eight special inks. For each dot it is told two colours, one for each lamp. It mixes, is told how wrong both colours are, and does a little better next time.', 'It practises with random pairs of colours, never with the fish. The pictures show how well it would paint the fish.'];
      } },
      { view: 'room', mix: special, lamp: 0, name: NEW, rule: ROOM, title: 'The new picture under the round lamp', next: 'Switch to the pointed lamp', text: function () {
        return [hasFish(special, 0) ? 'A goldfish swims in its bowl, and the cat licks its lips, as before.' : 'There is no clear goldfish. The network has not practised enough.', 'Now the other lamp.'];
      } },
      { view: 'room', mix: special, lamp: 1, isFree: true, name: NEW, rule: ROOM, title: works ? 'The fish is gone' : 'The trick did not work', next: works ? 'How can that be?' : 'How should it work?', text: function () {
        return works ? ['Nobody touched the picture. The paint is the same, and the light is as white as before.', 'Switch the lamps as often as you like.'] : ['In this run the network did not practise enough: colours of the fish are still clearly wrong.'];
      } },
      { view: 'light', name: 'White paper under both lamps', rule: 'Left: violet light. Right: red light. High: much light.', title: 'White light is a mixture', next: 'Now a dot of the picture', text: function () {
        return ['Each lamp mixes its white from only three colours. The round lamp takes violet, sea green and orange. The pointed lamp takes blue, yellow-green and red.', 'White paper sends all of it back. To the eye, both mixtures are the same white.', 'But the light of one lamp has almost nothing of the colours of the other.'];
      } },
      { view: 'light', isDot: true, name: 'The paint of one dot', rule: 'Filled: the light that comes back. The white line is the same in both pictures.', title: 'What the paint swallows', next: 'Paint a secret of your own', text: function (sent) {
        var isSame = distance(eye.look(sent, 0).lab, eye.look(sent, 1).lab) < OFF, seen = [0, 1].map(function (l) { return lookName(eye.look(sent, l).lab); });
        return ['Under the round lamp, this paint sends back ' + sharesText(sent, 0) + '. It looks most like ' + seen[0] + '.', 'Under the pointed lamp, it sends back ' + sharesText(sent, 1) + '. It looks most like ' + seen[1] + '.',
          chartPaint === special ? 'A special ink swallows only a narrow part of the colours. So the paint can swallow a colour of one lamp and spare the colour beside it, which only the other lamp has.' :
            'An ordinary ink swallows a broad part of the colours. It takes from both lamps' + (isSame ? ', so this dot looks much the same under both.' : '.')];
      } },
      { view: 'own', name: 'Two pictures in one paint', rule: 'Choose a colour and paint into the two pictures with a dashed frame.', title: 'Your own secret picture', next: 'Show me the test', text: function (sent, result) {
        return ['Paint one picture for each lamp. The trained network mixes the paint for every dot at once, here in your browser.',
          'Colour error of your picture: ' + result.error.toFixed(1) + ' (about 2 is just visible).',
          result.off ? 'The network cannot keep every wish. The hardest dot here should be ' + result.pair[0] + ' under the round lamp and ' + result.pair[1] + ' under the pointed lamp.' : 'Some pairs of colours are harder for the network: try light gray under one lamp and black under the other.'];
      } },
      { view: 'room', mix: special, lamp: 1, isFree: true, isTest: true, name: NEW, rule: ROOM, title: 'The test', next: 'From the beginning', text: function () {
        return ['With ' + data.tests.toLocaleString('en-US') + ' new random pairs of colours, the colour error after the practice is ' + data.pairError.toFixed(1) + '.', data.follows];
      } }
    ];
    next.onclick = function () { if (isPractising()) { seconds = 1e9; draw(); } else goTo((scene + 1) % scenes.length); };
    again.onclick = function () { seconds = 0; draw(); };
    wake = page.frameLoop(isPractising, function (passed) { seconds += passed; draw(); });
    page.reference(root, ['The lamps, the inks and the eye are simulated, and the colours are fitted to your screen. A real use of lamps like these: Bala, Braun and Loce (2009), ',
      ['Watermark encoding and detection using narrowband illumination', 'https://doi.org/10.2352/CIC.2009.17.1.art00026'], '.']);
    own = [1, 2].map(function (l) { return DRAWINGS[0][l].join('').split('').map(function (letter) { return LETTERS.indexOf(letter); }); });
    goTo(0);
  }

  return { show: show };
}());
