// The page of HideColorsInGray: a walrus faxes a gray picture of his parrot, and a penguin needs the colours. Both trained networks run here.
var grayView = (function () {
  'use strict';
  var page = examplePage, html = page.html, svg = page.svg, setText = page.setText;
  var STRONGER = 40, PRINT_SECONDS = 1.1, PARTS = 5;

  function limited(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function percent(share) { return share.toFixed(1) + ' %'; }

  // Two pictures as one: all depth values of a point side by side.
  function join(a, b, points) {
    var da = a.length / points, db = b.length / points, joined = new Float32Array(a.length + b.length), p;
    for (p = 0; p < points; p++) {
      joined.set(a.subarray(p * da, (p + 1) * da), p * (da + db));
      joined.set(b.subarray(p * db, (p + 1) * db), p * (da + db) + da);
    }
    return joined;
  }

  // Like TNNetPixelShuffle(2): each point with 4n values becomes 2 x 2 points with n values.
  function shuffle(values, width) {
    var depth = values.length / (4 * width * width), wide = new Float32Array(values.length), at = 0, x, y, c, i, j;
    for (y = 0; y < width; y++) for (x = 0; x < width; x++) for (c = 0; c < depth; c++) for (i = 0; i < 2; i++) for (j = 0; j < 2; j++) {
      wide[((2 * y + j) * 2 * width + 2 * x + i) * depth + c] = values[at++];
    }
    return wide;
  }

  // The network that BuildNet of the program makes. Returns the output of its last layer and that of the unit beside it.
  function uNet(layers, size) {
    var neurons = layers.map(function (layer) { return page.singles(layer.steps).length; }), side = [];
    function convolution(n, width, kernel, padding, stride, activation) {
      var across = Math.floor((width + 2 * padding - kernel) / stride) + 1, depth = (page.bytes(layers[n].weights).length / neurons[n] - 1) / (kernel * kernel);
      return exampleNet.load([{ kind: 'convolution', activation: activation, width: width, height: width, depth: depth, size: kernel, padding: padding, stride: stride,
        weights: layers[n].weights, steps: layers[n].steps, outputs: across * across * neurons[n] }]);
    }
    side = [convolution(0, size, 3, 1, 1, 'relu'), convolution(1, size, 4, 1, 2, 'relu'), convolution(2, size / 2, 4, 1, 2, 'relu'), convolution(3, size / 4, 3, 1, 1, 'relu'),
      convolution(4, size / 2, 3, 1, 1, 'relu'), convolution(5, size, 3, 1, 1, 'relu'), convolution(6, size, 1, 0, 1, 'linear'), layers[7] && convolution(7, size, 1, 0, 1, 'linear')];
    return function (inputs) {
      var full = side[0](inputs), half = side[1](full), deep = side[3](side[2](half));
      deep = side[4](join(shuffle(deep, size / 4), half, size * size / 4));
      deep = side[5](join(shuffle(deep, size / 2), full, size * size));
      return { main: side[6](deep), beside: side[7] && side[7](inputs) };
    };
  }

  // The two fax machines: the same steps as PaintParrot, Hide, Restore, Moved and Read of the program.
  function faxMachines(data) {
    var size = data.size, points = size * size, hider = uNet(data.hider, size), restorer = uNet(data.restorer, size);
    var paints = page.bytes(data.paints), levels = paints.length / 3 / data.colorNames.length;

    function paintOf(color, level) {
      var at = 3 * (color * levels + level - data.low);
      return paints.subarray(at, at + 3);
    }
    // A part without a colour (-1) stays gray.
    function paint(parrot, colors) {
      var rgb = new Uint8Array(3 * points), gray = new Uint8Array(points), p, kind;
      for (p = 0; p < points; p++) {
        kind = parrot.shape[p];
        if (kind < PARTS && colors[kind] >= 0) rgb.set(paintOf(colors[kind], parrot.levels[kind]), 3 * p);
        else rgb.fill(parrot.levels[kind], 3 * p, 3 * p + 3);
        gray[p] = Math.round(0.299 * rgb[3 * p] + 0.587 * rgb[3 * p + 1] + 0.114 * rgb[3 * p + 2]);
      }
      return { rgb: rgb, gray: gray };
    }
    function hide(picture) {
      var out = hider(Float32Array.from(picture.rgb, function (v) { return v / 127.5 - 1; }));
      return picture.gray.map(function (plain, p) {
        var wanted = 128 + 128 * out.beside[p] + limited(data.unit * out.main[p], -data.limit, data.limit);
        return limited(Math.round(plain + limited(wanted - plain, -data.limit, data.limit)), 0, 255);
      });
    }
    function restore(gray) {
      return Uint8ClampedArray.from(restorer(Float32Array.from(gray, function (v) { return (v - 128) / data.unit; })).main, function (v) { return (v + 1) * 127.5; });
    }
    // The change that the hider made, dot by dot.
    function pattern(gray, plain) { return Int16Array.from(gray, function (v, p) { return v - plain[p]; }); }
    function add(gray, change) { return gray.map(function (v, p) { return limited(v + change[p], 0, 255); }); }
    // For each part, the colour that is nearest to its average.
    function read(parrot, rgb) {
      return data.partNames.map(function (name, part) {
        var sum = [0, 0, 0], count = 0, p, far;
        for (p = 0; p < points; p++) if (parrot.shape[p] === part) { count++; sum.forEach(function (s, k) { sum[k] = s + rgb[3 * p + k]; }); }
        far = data.colorNames.map(function (color, c) {
          var wanted = paintOf(c, parrot.levels[part]);
          return sum.reduce(function (total, s, k) { return total + Math.pow(s / count - wanted[k], 2); }, 0);
        });
        return far.indexOf(Math.min.apply(null, far));
      });
    }
    // The way of a parrot through both machines.
    function send(parrot, colors) {
      var picture = paint(parrot, colors), gray = hide(picture), painted = restore(gray);
      return { rgb: picture.rgb, plain: picture.gray, gray: gray, pattern: pattern(gray, picture.gray), painted: painted, answer: read(parrot, painted) };
    }
    return { paintOf: paintOf, paint: paint, restore: restore, pattern: pattern, add: add, read: read, send: send };
  }

  function grayRgb(gray) { return Uint8Array.from({ length: 3 * gray.length }, function (v, n) { return gray[Math.floor(n / 3)]; }); }
  function strongRgb(change) { return grayRgb(Uint8ClampedArray.from(change, function (v) { return 128 + STRONGER * v; })); }
  function rightOnes(answer, colors) { return answer.filter(function (color, part) { return color === colors[part]; }).length; }

  // A walrus with a pirate hat, a penguin with a police cap, their fax machines, and the sea between them.
  function drawScene(parent) {
    var top = svg(parent, 'svg', { viewBox: '0 0 640 170', role: 'img', 'aria-label': 'A walrus with a pirate hat and a penguin with a police cap, each with a fax machine, and the sea between them.' }), parts = {}, g;
    function draw(parent, name, attributes) { return svg(parent, name, attributes); }
    function machine(x, colour) {
      draw(top, 'rect', { x: x + 13, y: 78, width: 44, height: 36, fill: '#e8e8e4' });
      draw(top, 'path', { d: 'M' + (x + 19) + ' 86h32M' + (x + 19) + ' 93h24M' + (x + 19) + ' 100h29', stroke: '#8d9499', 'stroke-width': 3 });
      draw(top, 'rect', { x: x, y: 104, width: 70, height: 38, rx: 6, fill: colour });
      draw(top, 'rect', { x: x + 8, y: 112, width: 26, height: 11, rx: 2, fill: '#15171a' });
      [44, 54].forEach(function (dx, n) { draw(top, 'circle', { cx: x + dx, cy: 118, r: 3.5, fill: n ? '#ffd23e' : '#ff6b6b' }); });
    }
    draw(top, 'rect', { width: 640, height: 170, rx: 8, fill: '#8fc7e8' });
    draw(top, 'circle', { cx: 320, cy: 38, r: 17, fill: '#ffe08a' });
    draw(top, 'path', { d: 'M205 122q15-10 30 0t30 0t30 0t30 0t30 0t30 0t30 0t30 0V170H205Z', fill: '#2f79ad' });
    draw(top, 'path', { d: 'M298 116l6 12h34l7-12ZM320 113V84l18 24Z', fill: '#f8f9fa' });
    draw(top, 'path', { d: 'M0 142H200q14 0 22 28H0ZM640 142H444q-14 0-22 28H640Z', fill: '#e3c98f' });
    draw(top, 'path', { d: 'M186 134h18q14 0 22 20h192q8-20 22-20h18', fill: 'none', stroke: '#23282d', 'stroke-width': 5 });
    parts.wire = draw(top, 'path', { d: 'M186 134h18q14 0 22 20h192q8-20 22-20h18', fill: 'none', stroke: '#ffd23e', 'stroke-width': 3, 'stroke-dasharray': '7 13', class: 'gray-wire' });
    machine(124, '#b5573c'); machine(446, '#3c6fb5');

    g = draw(top, 'g', {});                                                    // the walrus
    draw(g, 'path', { d: 'M22 146q-10-62 36-68q48 0 48 68Z', fill: '#8a5a44' });
    draw(g, 'path', { d: 'M20 147q-14-6-14-14q12 0 24 8ZM98 130q14-12 30-6q-6 14-26 16Z', fill: '#75492f' });
    draw(g, 'ellipse', { cx: 62, cy: 62, rx: 34, ry: 31, fill: '#9c6a52' });
    draw(g, 'path', { d: 'M51 80l3 27l8-25ZM69 82l8 25l3-27Z', fill: '#fffdf2' });
    draw(g, 'ellipse', { cx: 52, cy: 75, rx: 15, ry: 11, fill: '#c79a7f' });
    draw(g, 'ellipse', { cx: 78, cy: 75, rx: 15, ry: 11, fill: '#c79a7f' });
    draw(g, 'ellipse', { cx: 65, cy: 66, rx: 6, ry: 4, fill: '#2b1c15' });
    draw(g, 'path', { d: 'M44 74l-16-3M44 78l-15 4M86 74l16-3M86 78l15 4', stroke: '#fff1dd', 'stroke-width': 1.5 });
    draw(g, 'path', { d: 'M30 48L96 60', stroke: '#15171a', 'stroke-width': 3 });
    draw(g, 'circle', { cx: 78, cy: 55, r: 8, fill: '#15171a' });
    draw(g, 'circle', { cx: 50, cy: 54, r: 6.5, fill: '#fff' });
    draw(g, 'circle', { cx: 52, cy: 55, r: 3.4, fill: '#15171a' });
    draw(g, 'path', { d: 'M24 44Q34 8 64 12Q94 10 102 48Q62 28 24 44Z', fill: '#23282d', stroke: '#f0c14b', 'stroke-width': 2 });
    draw(g, 'circle', { cx: 64, cy: 24, r: 6, fill: '#fff' });
    draw(g, 'path', { d: 'M55 34l18-5M55 29l18 5', stroke: '#fff', 'stroke-width': 2.5 });
    parts.tear = draw(g, 'path', { d: 'M44 62q-5 9 0 10q5-1 0-10Z', fill: '#bfe8ff' });

    parts.penguin = g = draw(top, 'g', { class: 'gray-penguin' });             // the penguin
    draw(g, 'path', { d: 'M556 146h22v6h-26ZM588 146h22l4 6h-26Z', fill: '#ff9d2e' });
    draw(g, 'ellipse', { cx: 583, cy: 100, rx: 34, ry: 48, fill: '#23282d' });
    draw(g, 'ellipse', { cx: 581, cy: 110, rx: 23, ry: 36, fill: '#f8f9fa' });
    draw(g, 'path', { d: 'M553 92q-26 12-32 28q18 2 36-10ZM613 92q18 16 16 36q-14-4-20-18Z', fill: '#23282d' });
    draw(g, 'circle', { cx: 581, cy: 56, r: 27, fill: '#23282d' });
    draw(g, 'path', { d: 'M560 60q2-16 20-8q18-8 20 8q-2 20-20 20t-20-20Z', fill: '#f8f9fa' });
    [570, 590].forEach(function (x) { draw(g, 'circle', { cx: x, cy: 58, r: 3.6, fill: '#15171a' }); });
    draw(g, 'path', { d: 'M571 65h18l-14 10Z', fill: '#ff9d2e' });
    draw(g, 'path', { d: 'M553 42q-6-22 28-22t30 22q-30-10-58 0Z', fill: '#3056a8' });
    draw(g, 'path', { d: 'M550 45q30-14 62 0l-4 5q-28-10-54 0Z', fill: '#15171a' });
    draw(g, 'circle', { cx: 581, cy: 30, r: 5, fill: '#ffd23e' });
    parts.puzzled = draw(g, 'text', { x: 528, y: 58, 'font-size': 38, 'font-weight': 800, fill: '#15171a' });
    parts.puzzled.textContent = '?';
    parts.glad = draw(g, 'path', { d: 'M530 60q-16-13-9-20q6-4 9 4q3-8 9-4q7 7-9 20ZM514 34q-9-8-5-12q3-2 5 3q2-5 5-3q4 4-5 12Z', fill: '#e0245e' });
    return parts;
  }

  function show(root, data) {
    var fax = faxMachines(data), size = data.size, luck = 100 / data.colorNames.length, isLearned = data.shares[1] >= data.learned;
    var parrots = data.parrots.map(function (parrot) { return Object.assign({}, parrot, { shape: page.bytes(parrot.shape) }); });
    var first = parrots[1], repainted = first.colors.map(function (c) { return (c + 2) % data.colorNames.length; });
    var second = { shape: first.shape, levels: parrots[2].levels, colors: repainted };       // the same pose, other brightness, other colours
    var scene = 0, scenes, now, seconds = 0, turns = 0, chosen = 0, guess, paintedByHand, own, ownNumber, marked = 0, isKeyboard = false;
    var stage, box, wall, frames = [], scenery, state, story, title, paintButtons, another, extra, extraFrame, compared, test, texts, next, wake;

    function isOver() { return seconds >= turns * PRINT_SECONDS; }
    function count(answer, colors) { return rightOnes(answer, colors) + ' of ' + PARTS; }

    // A picture of size x size dots. The page shows each dot as a square, never smoothed.
    function frame(parent) {
      var figure = html(parent, 'figure'), canvas = html(figure, 'canvas'), name = html(figure, 'figcaption');
      canvas.width = canvas.height = size;
      canvas.setAttribute('role', 'img');
      return { figure: figure, canvas: canvas, name: name };
    }
    // Shows the upper rows that the machine has printed.
    function fill(target, rgb, part) {
      var image = new ImageData(size, size), rows = Math.floor(size * limited(part, 0, 1)), p;
      for (p = 0; p < size * size; p++) {
        if (p < rows * size) image.data.set(rgb.subarray(3 * p, 3 * p + 3), 4 * p); else image.data.set([64, 70, 76], 4 * p);
        image.data[4 * p + 3] = 255;
      }
      target.canvas.getContext('2d').putImageData(image, 0, 0);
    }
    function drawQuestion(target) {
      var pen = target.canvas.getContext('2d');
      pen.fillStyle = '#5b3b80';
      pen.fillRect(0, 0, size, size);
      pen.fillStyle = '#ffd23e';
      pen.font = '800 44px system-ui,sans-serif';
      pen.textAlign = 'center';
      pen.fillText('?', size / 2, 48);
    }
    // A white line around the part that the keyboard would paint.
    function mark(rgb) {
      var shape = padParrot().shape, marking = rgb.slice(), p;
      function isPart(q) { return shape[q] === marked; }
      for (p = size; p < shape.length - size; p++) if (isPart(p) && !(isPart(p - 1) && isPart(p + 1) && isPart(p - size) && isPart(p + size))) marking.fill(255, 3 * p, 3 * p + 3);
      return marking;
    }

    function padParrot() { return scenes[scene].isOwn ? parrots[ownNumber] : parrots[0]; }
    function padColors() { return scenes[scene].isOwn ? own : guess; }
    function paintPart(part) {
      if (!(part < PARTS)) return;
      padColors()[part] = chosen;
      now = scenes[scene].make();
      draw();
    }

    function drawPictures() {
      now.pictures.forEach(function (picture, n) {
        var target = frames[n];
        if (!picture) return;
        if (!picture.rgb) drawQuestion(target);
        else fill(target, picture.isPad && isKeyboard && document.activeElement === target.canvas ? mark(picture.rgb) : picture.rgb, picture.turn ? seconds / PRINT_SECONDS - picture.turn + 1 : 1);
      });
      if (now.extra) fill(extraFrame, now.extra, 1);
    }

    function drawCompared() {
      var comparison = isOver() && now.compared;
      compared.style.visibility = comparison ? '' : 'hidden';
      compared.hidden = !now.compared;
      if (!comparison) return;
      compared.textContent = '';
      [['', data.partNames], [comparison.name, comparison.colors], [comparison.painter, comparison.answer]].forEach(function (line, n) {
        var row = html(compared, 'tr');
        html(row, 'th', '', line[0]);
        line[1].forEach(function (value, part) {
          var cell = html(row, n ? 'td' : 'th', '', n ? data.colorNames[value] : value), isRight = value === comparison.colors[part];
          if (n) cell.style.setProperty('--paint', 'rgb(' + fax.paintOf(value, data.high).join() + ')');
          if (n === 2) cell.append(isRight ? ' ✓' : ' ✗');
        });
      });
    }

    function draw() {
      var current = scenes[scene], lines = current.text(isOver()), isGlad = isOver() && (now.compared ? rightOnes(now.compared.answer, now.compared.colors) >= PARTS - 1 : !!current.isGlad);
      drawPictures();
      drawCompared();
      setText(title, typeof current.title === 'function' ? current.title() : current.title);
      texts.forEach(function (e, n) { setText(e, lines[n] || ''); });
      setText(next, current.next);
      setText(state, isOver() ? current.state(isGlad) : 'The fax machine is printing …');
      scenery.glad.style.display = isGlad ? '' : 'none';
      scenery.puzzled.style.display = scenery.tear.style.display = isGlad ? 'none' : '';
      scenery.penguin.classList.toggle('gray-glad', isGlad);
      scenery.wire.style.display = isOver() ? 'none' : '';
    }

    function goTo(number) {
      var current;
      scene = number;
      current = scenes[scene];
      if (scene === 0) { guess = parrots[0].colors.map(function () { return -1; }); ownNumber = 2; own = parrots[2].colors.slice(); }
      now = current.make();
      turns = Math.max.apply(null, now.pictures.map(function (picture) { return picture && picture.turn || 0; }));
      seconds = page.prefersStillness() ? turns * PRINT_SECONDS : 0;
      now.pictures.forEach(function (picture, n) {
        var target = frames[n];
        setText(target.name, picture ? picture.name : '');
        target.figure.setAttribute('data-sign', picture && picture.sign || '');
        if (!picture) return;
        target.canvas.classList.toggle('gray-pad', !!picture.isPad);
        target.canvas.setAttribute('aria-label', picture.name + (picture.isPad ? '. Left and right arrow keys choose a part, the space bar paints it.' : ''));
        if (picture.isPad) target.canvas.tabIndex = 0; else target.canvas.removeAttribute('tabindex');
      });
      frames.forEach(function (target, n) {
        target.figure.hidden = n >= now.pictures.length;
        target.figure.style.visibility = now.pictures[n] ? '' : 'hidden';
      });
      paintButtons[0].parentNode.hidden = !current.hasPaints;
      extra.hidden = !current.isOwn;
      test.hidden = !current.isTest;
      draw();
      wake();
    }

    function choosePaint(n) { chosen = n; page.press(paintButtons, n); }

    page.heading(root, data.title, data.problem);
    stage = html(root, 'div', 'gray-stage');
    box = html(stage, 'section', 'page-panel');
    box.style.setProperty('--own', 'var(--orange)');
    wall = html(box, 'div', 'gray-wall');
    for (var n = 0; n < 6; n++) frames.push(frame(wall));
    scenery = drawScene(box);
    state = html(box, 'p', 'gray-state');
    frames.forEach(function (target, n) {
      function isPad() { return now.pictures[n] && now.pictures[n].isPad; }
      target.canvas.onpointerdown = function (event) {
        var area = target.canvas.getBoundingClientRect();
        if (!isPad()) return;
        isKeyboard = false;
        paintPart(padParrot().shape[limited(Math.floor((event.clientY - area.top) / area.height * size), 0, size - 1) * size + limited(Math.floor((event.clientX - area.left) / area.width * size), 0, size - 1)]);
      };
      target.canvas.onfocus = target.canvas.onblur = drawPictures;
      target.canvas.onkeydown = target.canvas.onkeyup = function (event) {
        var step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -1, ArrowDown: 1, ' ': 0 }[event.key];
        if (event.key === 'Tab' && isPad()) { isKeyboard = true; drawPictures(); }
        if (step === undefined || !isPad() || event.type === 'keyup') return;
        event.preventDefault();
        isKeyboard = true;
        marked = (marked + step + PARTS) % PARTS;
        if (step === 0) paintPart(marked); else drawPictures();
      };
    });

    story = html(stage, 'section', 'page-panel gray-story');
    story.style.setProperty('--own', '#ffd23e');
    title = html(story, 'h2');
    paintButtons = page.buttons(html(story, 'div', 'gray-paints'), 'Paint', data.colorNames, choosePaint);
    paintButtons.forEach(function (button, n) { button.style.setProperty('--paint', 'rgb(' + fax.paintOf(n, data.high).join() + ')'); });
    choosePaint(0);
    compared = html(story, 'table', 'gray-compared');
    test = html(story, 'table', 'gray-test');
    [['Colours right in ' + data.cases.toLocaleString('en-US') + ' new parrots', 'in %'],
      ['luck', luck],
      ['ordinary gray, read by a network that practised with it', data.shares[2]],
      ['ordinary gray, read by the penguin’s network', data.shares[0]],
      ['gray of the walrus’s network, read by the penguin’s network', data.shares[1]],
      ['pattern moved to another parrot: colours of the pattern', data.shares[3]]].forEach(function (line, n) {
      var row = html(test, 'tr');
      html(row, 'th', '', line[0]);
      html(row, n ? 'td' : 'th', '', n ? line[1].toFixed(1) : line[1]);
    });
    texts = html(story, 'div', 'gray-texts');
    texts.setAttribute('aria-live', 'polite');
    texts = [0, 1, 2].map(function () { return html(texts, 'p'); });
    extra = html(story, 'div', 'gray-extra');
    extraFrame = frame(extra);
    setText(extraFrame.name, 'What the walrus’s network adds, ' + STRONGER + ' times stronger');
    another = html(extra, 'button', '', 'Another parrot');
    another.onclick = function () { ownNumber = (ownNumber + 1) % parrots.length; own = parrots[ownNumber].colors.slice(); now = scenes[scene].make(); draw(); };
    next = html(story, 'button', 'page-next');

    function sent(turn) {
      var way = fax.send(first, first.colors);
      return { way: way, pictures: [{ name: 'The parrot', rgb: way.rgb }, { name: 'The fax', rgb: grayRgb(way.gray), turn: turn, sign: '→' }, { name: 'Painted by the network', rgb: way.painted, turn: 2 * turn, sign: '→' }] };
    }
    function asked(isShown) {
      var picture = fax.paint(parrots[0], parrots[0].colors);
      return [{ name: isShown ? 'The real parrot' : 'The parrot', rgb: isShown && picture.rgb }, { name: 'The fax', rgb: grayRgb(picture.gray), sign: '→' },
        { name: isShown ? 'Painted by guessing' : 'Paint here', rgb: fax.paint(parrots[0], guess).rgb, isPad: !isShown, sign: '→' }];
    }
    scenes = [
      { title: 'Be the penguin: which colours?', next: 'Show the real parrot', hasPaints: true, make: function () { return { pictures: asked(false) }; },
        state: function () { return 'The penguin: “Red? Green? I see only gray.”'; }, text: function () {
          return ['This is an ordinary fax. Choose a paint, then click the tail, the body, the head, the hat and the wing of the parrot on the right.', 'You do not know? Then just guess.'];
        } },
      { title: function () { return count(guess, parrots[0].colors) + ' right'; }, next: 'Fax the same parrot in other colours', make: function () {
        paintedByHand = guess.filter(function (c) { return c >= 0; }).length;
        guess.forEach(function (c, part) { if (c < 0) guess[part] = Math.floor(Math.random() * data.colorNames.length); });
        return { pictures: asked(true), compared: { name: 'real', colors: parrots[0].colors, painter: 'painted', answer: guess } };
      }, state: function (isGlad) { return isGlad ? 'The penguin: “What luck!”' : 'The walrus: “That is not my parrot!”'; }, text: function () {
        return [paintedByHand === PARTS ? 'You painted all parts.' : paintedByHand ? 'You painted ' + paintedByHand + ' of the parts, and the penguin guessed the rest.' : 'The penguin guessed.',
          'Luck gives one of five, on average. Is there something in the gray picture that gives the colours away?'];
      } },
      { title: 'Other colours, the same fax', next: 'Put a network into each fax machine', make: function () {
        var one = fax.paint(first, first.colors), other = fax.paint(first, repainted);
        return { differ: one.gray.filter(function (v, p) { return v !== other.gray[p]; }).length, pictures: [{ name: 'A parrot', rgb: one.rgb }, { name: 'Its fax', rgb: grayRgb(one.gray), turn: 1, sign: '→' }, null,
          { name: 'In other colours', rgb: other.rgb }, { name: 'Its fax', rgb: grayRgb(other.gray), turn: 1, sign: '→' },
          { name: 'Their difference', rgb: strongRgb(fax.pattern(other.gray, one.gray)), turn: 2, sign: '→' }] };
      }, state: function () { return 'Dots that differ between the two faxes: ' + now.differ + ' of ' + (size * size).toLocaleString('en-US') + '.'; }, text: function (isDone) {
        return ['An ordinary fax prints only how bright a dot is, and each of the five colours can be equally bright.', isDone ? 'So both parrots give the same gray, dot for dot. The colours are lost, and nobody can find them in this fax.' : '',
          isDone && data.shares[2] < luck + 5 ? 'A neural network practised with ' + data.practised.toLocaleString('en-US') + ' ordinary faxes to find the colours. It gets ' + percent(data.shares[2]) + ' right, no more than luck.' : ''];
      } },
      { title: 'Two networks that practised together', next: 'Compare it with the ordinary fax', make: function () {
        var made = sent(1);
        made.compared = { name: 'real', colors: first.colors, painter: 'painted', answer: made.way.answer };
        return made;
      }, state: function (isGlad) { return isGlad ? 'The penguin: “I know what to look for!”' : 'The penguin: “I still do not know.”'; }, text: function (isDone) {
        var right = rightOnes(now.way.answer, first.colors);
        return ['The walrus’s network now makes the gray picture. The penguin’s network sees only this fax and paints the colours.',
          'They practised with ' + data.practised.toLocaleString('en-US') + ' other parrots. Both were corrected when the colours were wrong, and the fax had to stay gray like an ordinary one.',
          !isDone ? '' : right >= PARTS - 1 ? right + ' of ' + PARTS + ' right! But an ordinary fax says nothing about colours. So how does the penguin’s network know?' : 'Only ' + right + ' of ' + PARTS + ' right. In this run the networks did not practise enough.'];
      } },
      { title: isLearned ? 'Something is hidden in the gray' : 'No message in the gray', next: 'Move the pattern to another parrot', isGlad: isLearned, make: function () {
        var way = fax.send(first, first.colors);
        return { most: Math.max.apply(null, way.pattern.map(Math.abs)), pictures: [{ name: 'Ordinary fax', rgb: grayRgb(way.plain) }, { name: 'The network’s fax', rgb: grayRgb(way.gray) }, { name: 'The difference, ' + STRONGER + ' times stronger', rgb: strongRgb(way.pattern), turn: 1, sign: '→' }] };
      }, state: function () { return 'No dot differs by more than ' + now.most + ' of 255 steps of gray.'; }, text: function (isDone) {
        return ['The two faxes look almost the same. But take the difference and make it ' + STRONGER + ' times stronger.',
          !isDone ? '' : isLearned ? 'There is a faint pattern, and each colour has its own. It is a secret code for the colours!' : 'There is a difference, but it does not tell the colours.',
          isDone && isLearned ? 'Nobody told the networks to hide something. They only had to bring back the colours and keep the gray ordinary, and found this way themselves.' : ''];
      } },
      { title: isLearned ? 'The proof: a parrot with a false message' : 'The pattern on another parrot', next: 'Colour a parrot yourself', make: function () {
        var way = fax.send(first, first.colors), other = fax.paint(second, second.colors), gray = fax.add(other.gray, way.pattern), painted = fax.restore(gray);
        return { compared: { name: '1st parrot', colors: first.colors, painter: 'painted', answer: fax.read(second, painted) }, pictures: [{ name: '1st parrot', rgb: way.rgb }, { name: 'Its pattern, made stronger', rgb: strongRgb(way.pattern), sign: '→' }, null,
          { name: '2nd parrot', rgb: other.rgb }, { name: 'Ordinary fax + pattern', rgb: grayRgb(gray), turn: 1, sign: '→' }, { name: 'Painted by the network', rgb: painted, turn: 2, sign: '→' }] };
      }, state: function (isGlad) { return isGlad ? 'The penguin has painted the 2nd parrot in the colours of the 1st one.' : 'The pattern did not carry the colours over.'; }, text: function (isDone) {
        var right = rightOnes(now.compared.answer, first.colors);
        return ['The 2nd parrot sits in the same pose, but has other colours everywhere. We print its ordinary fax, but add the pattern of the 1st parrot.',
          !isDone ? 'Which colours will the penguin’s network paint?' : right >= PARTS - 1 ? 'The network paints the colours of the 1st parrot: ' + right + ' of ' + PARTS + '. So it reads them from the pattern.' : 'Only ' + right + ' of ' + PARTS + ' parts have the colours of the 1st parrot.'];
      } },
      { title: 'Your own parrot', next: 'Show me the test', hasPaints: true, isOwn: true, make: function () {
        var way = fax.send(parrots[ownNumber], own);
        return { extra: strongRgb(way.pattern), compared: { name: 'yours', colors: own, painter: 'painted', answer: way.answer },
          pictures: [{ name: 'Paint here', rgb: way.rgb, isPad: true }, { name: 'The fax', rgb: grayRgb(way.gray), sign: '→' }, { name: 'Painted by the network', rgb: way.painted, sign: '→' }] };
      }, state: function () { return 'The penguin’s network has ' + count(now.compared.answer, own) + ' right.'; }, text: function () {
        return ['Choose a paint and click a part of the left parrot. Both networks run here in your browser.', rightOnes(now.compared.answer, own) === PARTS ? '' :
          isLearned ? 'Not all right! In some poses the networks make more mistakes than in others. Try other colours or another parrot.' : 'In this run the networks did not practise enough.'];
      } },
      { title: 'The test', next: 'From the beginning', isTest: true, isGlad: isLearned, make: function () { return sent(0); },
        state: function () { return 'All ' + PARTS + ' colours right: ' + data.whole.toLocaleString('en-US') + ' of ' + data.cases.toLocaleString('en-US') + ' new parrots.'; }, text: function () { return [data.follows]; } }
    ];
    next.onclick = function () {
      goTo((scene + 1) % scenes.length);
      if (window.matchMedia('(max-width:820px)').matches) story.scrollIntoView();   // on a small screen the pictures stand below the story
    };
    wake = page.frameLoop(function () { return !isOver(); }, function (passed) { seconds += passed; draw(); wake(); });
    page.reference(root, ['The parrots are drawn by the program. Networks that hid a picture in another one, also unasked: Chu, Zhmoginov and Sandler (2017), ',
      ['CycleGAN, a Master of Steganography', 'https://arxiv.org/abs/1712.02950'], '.']);
    goTo(0);
  }

  return { show: show, faxMachines: faxMachines };
}());
