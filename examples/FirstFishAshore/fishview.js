// Replays the walks of a soft fish and of her relatives, seen from the side: fishView.show(element, data) is the only entry.
// data is what fishpage.pas writes. Lengths are metres, x = 0 is where the snout starts, family 0 is the orange one, family 1 the blue one.
var fishView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;
  var NODES = 14, BROW = 1, CHIN = 2, NAPE = 3, BREAST = 4, BACK = 5, TAIL = 11, NEAR_FIN = 12, FAR_FIN = 13;
  var OUTLINE = [0, 1, 3, 5, 7, 9, 11, 10, 8, 6, 4, 2];      // the masses of the body, once around
  var LEFT = -0.95, RIGHT = 5.5, BELOW = 0.22, ABOVE = 0.55;  // the part of the world in a wide picture
  var LEAST_SCALE = 150, MAX_PIXEL_RATIO = 2, SPLASH_SECONDS = 1.6;
  var SPEED = 2.5, PAUSE_SECONDS = 0.8;                       // how much faster than real the fish walk, and the pause between two of them
  var FONT = 'system-ui,"Segoe UI",sans-serif';
  var FAMILIES = [
    { colour: '#e76624', dark: '#a93f10', light: '#ffd9a8', fin: '#f79a4b', name: 'Orange family',
      rule: 'The daughter who gets furthest becomes the next mother.' },
    { colour: '#338ced', dark: '#17559c', light: '#d3e9ff', fin: '#79b8fb', name: 'Blue family',
      rule: 'A daughter drawn by lot becomes the next mother.' }
  ];

  function metresText(metres) { return Math.abs(metres).toFixed(2) + ' m'; }
  function placeText(metres) { return Math.round(100 * metres) < 0 ? 'behind the start' : 'from the start'; }
  function limit(value, least, most) { return Math.max(least, Math.min(most, value)); }
  function mix(a, b, part) { return a + (b - a) * part; }
  function middle(a, b, part) { return { x: mix(a.x, b.x, part), y: mix(a.y, b.y, part) }; }
  // A number from 0 to 1 that looks random and is the same at every call.
  function scatter(n) { var x = Math.sin(n * 12.9898 + 4.1) * 43758.5453; return x - Math.floor(x); }

  function readWalk(walk) { return { seconds: walk.seconds, frames: new Int16Array(examplePage.bytes(walk.frames).buffer) }; }

  // The masses at a time of the walk, between two recorded frames. The last frame is the end of the walk.
  function bodyAt(walk, seconds, framesPerSecond) {
    var last = walk.frames.length / (2 * NODES) - 1, n, start, end, part, nodes = [], i, a, b;
    seconds = limit(seconds, 0, walk.seconds);
    n = Math.min(last - 1, Math.floor(seconds * framesPerSecond));
    start = n / framesPerSecond;
    end = n + 1 === last ? walk.seconds : start + 1 / framesPerSecond;
    part = limit((seconds - start) / (end - start), 0, 1);
    for (i = 0; i < NODES; i++) {
      a = 2 * (n * NODES + i); b = a + 2 * NODES;
      nodes.push({ x: mix(walk.frames[a], walk.frames[b], part) / 1000, y: mix(walk.frames[a + 1], walk.frames[b + 1], part) / 1000 });
    }
    return nodes;
  }

  function mudHeight(mud, x) {
    var place = limit((x - mud.left) / mud.cell, 0, mud.heights.length - 1.001), n = Math.floor(place);
    return mix(mud.heights[n], mud.heights[n + 1], place - n);
  }

  // Fits the canvas to the page and says where a point of the world is on it. A narrow picture follows the fish.
  function makeView(canvas, body) {
    var width = canvas.clientWidth || 1200, scale = Math.max(LEAST_SCALE, width / (RIGHT - LEFT)), metres = width / scale;
    var left = Math.min(RIGHT - metres, Math.max(LEFT, body[BACK].x + 0.3 - 0.6 * metres), body[TAIL].x - 0.2);
    var height = Math.round((ABOVE + BELOW) * scale), ratio = Math.min(MAX_PIXEL_RATIO, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      canvas.style.height = height + 'px';
    }
    return { width: width, height: height, scale: scale, ratio: ratio, left: left, right: left + metres,
      x: function (x) { return (x - left) * scale; }, y: function (y) { return (ABOVE - y) * scale; } };
  }

  // A closed soft line through all points.
  function softShape(pen, view, points) {
    var n = points.length, i, a, b, c, d;
    pen.beginPath();
    pen.moveTo(view.x(points[0].x), view.y(points[0].y));
    for (i = 0; i < n; i++) {
      a = points[(i + n - 1) % n]; b = points[i]; c = points[(i + 1) % n]; d = points[(i + 2) % n];
      pen.bezierCurveTo(view.x(b.x + (c.x - a.x) / 6), view.y(b.y + (c.y - a.y) / 6), view.x(c.x - (d.x - b.x) / 6), view.y(c.y - (d.y - b.y) / 6), view.x(c.x), view.y(c.y));
    }
    pen.closePath();
  }

  function paint(pen, fill, line, width) {
    pen.fillStyle = fill; pen.fill();
    pen.strokeStyle = line; pen.lineWidth = width; pen.stroke();
  }

  function stroke(pen, view, from, to) {
    pen.beginPath(); pen.moveTo(view.x(from.x), view.y(from.y)); pen.lineTo(view.x(to.x), view.y(to.y)); pen.stroke();
  }

  function disc(pen, view, centre, radius, colour) {
    pen.fillStyle = colour;
    pen.beginPath(); pen.arc(view.x(centre.x), view.y(centre.y), radius * view.scale, 0, 7); pen.fill();
  }

  function write(pen, text, x, y, size, colour) {
    pen.fillStyle = colour; pen.font = '700 ' + size + 'px ' + FONT; pen.textAlign = 'center'; pen.textBaseline = 'middle';
    pen.fillText(text, x, y);
  }

  function drawSky(pen, view) {
    var sky = pen.createLinearGradient(0, 0, 0, view.y(0)), layer, x, place;
    sky.addColorStop(0, '#9fd4ea'); sky.addColorStop(1, '#fdf3d6');
    pen.fillStyle = sky;
    pen.fillRect(0, 0, view.width, view.height);
    for (layer = 0; layer < 2; layer++) {                         // hills; the far ones move less with the camera
      pen.fillStyle = ['#c3dcc0', '#a3c69d'][layer];
      pen.beginPath();
      pen.moveTo(0, view.height);
      for (x = 0; x <= view.width + 12; x += 12) {
        place = x / view.scale + view.left * (0.3 + 0.3 * layer);
        pen.lineTo(x, view.y(0.27 - 0.1 * layer + 0.05 * Math.sin(1.7 * place + layer) + 0.025 * Math.sin(4.3 * place + 2 * layer)));
      }
      pen.lineTo(view.width, view.height);
      pen.fill();
    }
  }

  function drawReeds(pen, view, mud, from, seconds) {
    var i, x, top, bend;
    pen.lineCap = 'round';
    for (i = 0; i < 9; i++) {
      x = from + 0.055 * i + 0.03 * scatter(i); top = 0.2 + 0.24 * scatter(i + 20); bend = 0.02 + 0.012 * Math.sin(1.3 * seconds + i);
      pen.strokeStyle = i % 2 ? '#5b8f4a' : '#47783b'; pen.lineWidth = 0.013 * view.scale;
      pen.beginPath(); pen.moveTo(view.x(x), view.y(mudHeight(mud, x))); pen.quadraticCurveTo(view.x(x), view.y(top / 2), view.x(x + bend), view.y(top)); pen.stroke();
      if (i % 3) continue;
      pen.strokeStyle = '#6d4526'; pen.lineWidth = 0.026 * view.scale;
      stroke(pen, view, { x: x + bend, y: top }, { x: x + bend - 0.002, y: top - 0.06 });
    }
  }

  // A flag where the mother of each generation stopped, up to generation count. Those in numbered are tall and have a number.
  function drawFlags(pen, view, mud, colour, distances, count, numbered) {
    var n, taken = [];
    function pole(n, height) {
      var x = view.x(distances[n - 1]), foot = view.y(mudHeight(mud, distances[n - 1])), top = foot - height * view.scale;
      pen.strokeStyle = '#4a3a2c'; pen.lineWidth = 1.5;
      pen.beginPath(); pen.moveTo(x, foot); pen.lineTo(x, top); pen.stroke();
      pen.fillStyle = colour;
      return { x: x, y: top };
    }
    pen.globalAlpha = 0.6;
    for (n = 1; n <= count; n++) if (numbered.indexOf(n) < 0) {
      var top = pole(n, 0.17 + 0.07 * scatter(n));
      pen.beginPath(); pen.moveTo(top.x, top.y); pen.lineTo(top.x + 11, top.y + 5); pen.lineTo(top.x, top.y + 10); pen.fill();
    }
    pen.globalAlpha = 1;
    numbered.filter(function (n) { return n <= count; }).forEach(function (n) {
      var x = view.x(distances[n - 1]), level = 0, top;
      function isTaken(other) { return other.level === level && Math.abs(other.x - x) < 27; }
      while (taken.some(isTaken)) level++;
      taken.push({ x: x, level: level });
      top = pole(n, 0.31 + level * 20 / view.scale);
      pen.fillRect(top.x, top.y, 24, 18);
      write(pen, n, top.x + 12, top.y + 9.5, 13, '#fff');
    });
  }

  function drawWater(pen, view, data, seconds) {
    [view.left - 1, data.pond / 2, view.right + 1].forEach(function (end, n, ends) {
      var from = Math.max(0, view.x(end)), to = Math.min(view.width, view.x(ends[n + 1])), x;
      if (!(to > from)) return;
      pen.fillStyle = n ? 'rgba(40,140,205,.62)' : 'rgba(70,130,130,.6)';
      pen.beginPath();
      pen.moveTo(from, view.height);
      for (x = from; x <= to + 6; x += 6) pen.lineTo(Math.min(x, to), view.y(data.water[n]) + 1.2 * Math.sin(x / 14 + 2 * seconds));
      pen.lineTo(to, view.height);
      pen.fill();
    });
  }

  // The mud covers what lies below it. trail is the part that her belly has made shiny.
  function drawMud(pen, view, mud, pond, trail) {
    var earth = pen.createLinearGradient(0, view.y(0.05), 0, view.height), from = view.left - 0.1, to = view.right + 0.1, metre;
    function surface(from, to, lower) {
      var x;
      pen.beginPath();
      for (x = from; x < to; x += mud.cell) pen.lineTo(view.x(x), view.y(mudHeight(mud, x)) + lower);
      pen.lineTo(view.x(to), view.y(mudHeight(mud, to)) + lower);
    }
    function shine(colour, width) { pen.strokeStyle = colour; pen.lineWidth = width; pen.stroke(); }
    earth.addColorStop(0, '#80593c'); earth.addColorStop(1, '#4b3121');
    surface(from, to, 0);
    pen.lineTo(view.x(to), view.height + 5); pen.lineTo(view.x(from), view.height + 5);
    pen.fillStyle = earth; pen.fill();
    pen.lineCap = pen.lineJoin = 'round';
    surface(from, to, 1); shine('#a57b57', 3);
    pen.setLineDash([16, 30, 4, 22, 9, 47]);
    surface(mud.left, to, 5); shine('rgba(255,240,215,.35)', 2);   // from a fixed place, so that it stands still under the camera
    pen.setLineDash([]);
    surface(trail.from, trail.to, 1); shine('rgba(225,245,255,.75)', 2.5);
    for (metre = 0; metre <= pond; metre++) {
      pen.fillStyle = '#f3dcc3';
      pen.fillRect(view.x(metre) - 1, view.y(mudHeight(mud, metre)) + 5, 2, 6);
      if (metre < pond) write(pen, metre ? metre + ' m' : 'Start', view.x(metre), view.y(mudHeight(mud, metre)) + 20, 14, '#f3dcc3');
    }
    write(pen, 'Old pond', view.x(-0.68), view.height - 11, 14, '#f3dcc3');
    write(pen, 'New pond', view.x(pond + 0.22), view.height - 11, 14, '#fff');
  }

  // Turns (along, aside) from the point origin, in the direction from start to tip, into a point of the world.
  function frame(start, tip, origin) {
    var length = Math.hypot(tip.x - start.x, tip.y - start.y) || 1, ux = (tip.x - start.x) / length, uy = (tip.y - start.y) / length;
    return function (along, aside) { return { x: origin.x + ux * along - uy * aside, y: origin.y + uy * along + ux * aside }; };
  }

  function drawFin(pen, view, body, tip, colour, line) {
    var root = middle(middle(body[BROW], body[BACK], 0.4), body[BREAST], 0.45), half = 0.4 * Math.hypot(tip.x - root.x, tip.y - root.y), at = frame(root, tip, tip);
    softShape(pen, view, [at(-2.5 * half - 0.02, 0), at(-half, 0.024), at(-0.01, 0.042), at(0.004, 0.012), at(0.004, -0.018), at(-0.012, -0.04), at(-half, -0.022)]);
    paint(pen, colour, line, 1.5);
    [-0.02, 0.004, 0.026].forEach(function (aside) { stroke(pen, view, at(-half, aside / 2), at(-0.008, aside)); });
  }

  function drawTailFin(pen, view, body, family) {
    var at = frame(body[TAIL], middle(body[9], body[10], 0.5), body[TAIL]);     // away from the body is less than 0
    softShape(pen, view, [at(0.05, 0), at(-0.01, -0.045), at(-0.075, -0.085), at(-0.045, -0.01), at(-0.065, 0.05), at(-0.005, 0.03)]);
    paint(pen, family.fin, family.dark, 1.5);
  }

  function drawFace(pen, view, body, family, seconds) {
    var eye = middle(middle(body[0], body[BROW], 0.62), body[CHIN], 0.12), ahead = middle(body[BROW], body[0], 0.5);
    var gillTop = middle(body[NAPE], body[BREAST], 0.28), gillEnd = middle(body[NAPE], body[BREAST], 0.72), gill = middle(gillTop, gillEnd, 0.5);
    pen.strokeStyle = family.dark; pen.lineWidth = Math.max(1.5, 0.009 * view.scale); pen.lineCap = 'round';
    pen.beginPath(); pen.moveTo(view.x(gillTop.x), view.y(gillTop.y)); pen.quadraticCurveTo(view.x(gill.x - 0.03), view.y(gill.y), view.x(gillEnd.x), view.y(gillEnd.y)); pen.stroke();
    stroke(pen, view, middle(body[0], body[CHIN], 0.15), middle(middle(body[0], body[CHIN], 0.6), body[BROW], 0.2));                // the mouth
    if (seconds % 3.1 > 2.95) { pen.beginPath(); pen.arc(view.x(eye.x), view.y(eye.y), 0.018 * view.scale, 0.3, 2.8); pen.stroke(); return; }
    disc(pen, view, eye, 0.027, family.dark);
    disc(pen, view, eye, 0.023, '#fff');
    disc(pen, view, middle(eye, { x: ahead.x + 0.03, y: ahead.y }, 0.13), 0.013, '#15202b');
    disc(pen, view, { x: eye.x + 0.01, y: eye.y + 0.008 }, 0.005, '#fff');
  }

  function drawFish(pen, view, body, family, seconds) {
    var skin = OUTLINE.map(function (n) { return body[n]; }), edge = Math.max(1.5, 0.01 * view.scale);
    function above(n, aside, height) { return { x: body[n].x + aside, y: body[n].y + height }; }
    pen.lineJoin = 'round';
    drawFin(pen, view, body, body[FAR_FIN], family.dark, family.dark);
    drawTailFin(pen, view, body, family);
    softShape(pen, view, [middle(body[BROW], body[NAPE], 0.7), above(NAPE, -0.035, 0.06), above(BACK, -0.03, 0.05), body[7], body[BACK], body[NAPE]]);
    paint(pen, family.fin, family.dark, 1.5);
    softShape(pen, view, skin);
    paint(pen, family.colour, family.dark, edge);
    pen.save();
    pen.clip();
    softShape(pen, view, [body[CHIN], middle(body[BREAST], body[NAPE], 0.3), middle(body[6], body[BACK], 0.3), middle(body[8], body[7], 0.3), body[10], above(6, 0, -0.05), above(BREAST, 0, -0.05)]);
    pen.fillStyle = family.light; pen.fill();
    pen.strokeStyle = family.dark; pen.globalAlpha = 0.45; pen.lineWidth = 0.022 * view.scale; pen.lineCap = 'round';
    [[3, 5, 4, 6, 0.75], [5, 7, 6, 8, 0.3], [5, 7, 6, 8, 0.95]].forEach(function (stripe) {     // fixed to the masses, so they bend with her
      var top = middle(body[stripe[0]], body[stripe[1]], stripe[4]);
      stroke(pen, view, top, middle(top, middle(body[stripe[2]], body[stripe[3]], stripe[4]), 0.55));
    });
    pen.strokeStyle = '#fff'; pen.lineWidth = 0.013 * view.scale;                               // wet skin
    pen.beginPath();
    [[1, 2], [3, 4], [5, 6], [7, 8]].forEach(function (pair) { var p = middle(body[pair[0]], body[pair[1]], 0.16); pen.lineTo(view.x(p.x), view.y(p.y)); });
    pen.stroke();
    pen.restore();
    drawFace(pen, view, body, family, seconds);
    drawFin(pen, view, body, body[NEAR_FIN], family.fin, family.dark);
  }

  function drawArrival(pen, view, body, seconds) {
    var i, part = seconds / SPLASH_SECONDS, x = view.x(body[0].x), y = view.y(body[0].y), width = 66, left = x - width - 4;
    if (part < 1) for (i = 0; i < 26; i++) {
      pen.fillStyle = i % 3 ? '#4aa9e0' : '#fff'; pen.globalAlpha = 1 - part * part;
      pen.beginPath();
      pen.arc(x + (scatter(i) - 0.3) * 190 * part, y + 14 - (60 + 140 * scatter(i + 40)) * part + 190 * part * part, 2 + 3 * scatter(i + 80), 0, 7);
      pen.fill();
    }
    pen.globalAlpha = 1; pen.fillStyle = '#fff';
    pen.beginPath(); pen.roundRect(left, y - 66, width, 28, 9); pen.fill();
    pen.beginPath(); pen.moveTo(x - 24, y - 39); pen.lineTo(x - 12, y - 39); pen.lineTo(x - 9, y - 28); pen.fill();
    write(pen, 'Water!', left + width / 2, y - 51, 16, '#1c2127');
  }

  // Where the new pond is, while it is outside the picture.
  function drawWayToPond(pen, view, pond, snout) {
    if (view.right > pond) return;
    pen.fillStyle = 'rgba(255,255,255,.8)';
    pen.beginPath(); pen.roundRect(view.width - 152, 8, 144, 26, 8); pen.fill();
    write(pen, 'New pond: ' + (pond - snout).toFixed(1) + ' m →', view.width - 80, 21.5, 13, '#17559c');
  }

  // Where her belly has been until now.
  function trailUntil(walk, seconds, framesPerSecond) {
    var last = Math.min(walk.frames.length / (2 * NODES) - 1, Math.floor(seconds * framesPerSecond)), n, places = [];
    for (n = 0; n <= last; n++) places.push(walk.frames[2 * (n * NODES + BREAST)] / 1000);
    return { from: Math.min.apply(null, places), to: Math.max.apply(null, places) };
  }

  // Draws the mother of a stage at a time of her walk. With allFlags the flags of the whole family are there.
  function drawPanel(panel, data, stage, seconds, allFlags) {
    var walk = stage.walks[panel.number], distances = data.distances[panel.number], distance = distances[stage.generation - 1];
    var isOver = seconds >= walk.seconds, body = bodyAt(walk, seconds, data.framesPerSecond), view = makeView(panel.canvas, body), pen = panel.canvas.getContext('2d');
    var flags = allFlags ? distances.length : isOver ? stage.generation : stage.generation - 1, now = isOver ? distance : body[0].x;
    pen.setTransform(view.ratio, 0, 0, view.ratio, 0, 0);
    drawSky(pen, view);
    drawReeds(pen, view, data.mud, -1.25, seconds);
    drawReeds(pen, view, data.mud, data.pond + 0.05, seconds);
    drawFlags(pen, view, data.mud, panel.family.colour, distances, flags, data.stages.map(function (each) { return each.generation; }));
    drawFish(pen, view, body, panel.family, seconds);
    drawWater(pen, view, data, seconds);
    drawMud(pen, view, data.mud, data.pond, trailUntil(walk, seconds, data.framesPerSecond));
    drawWayToPond(pen, view, data.pond, body[0].x);
    if (isOver && distance >= data.pond) drawArrival(pen, view, body, seconds - walk.seconds);
    setText(panel.title, panel.family.name + ', generation ' + stage.generation);
    setText(panel.distance, metresText(now));
    setText(panel.place, isOver && distance >= data.pond ? 'at the new pond' : placeText(now));
    setText(panel.clock, ' after ' + examplePage.secondsText(Math.min(seconds, walk.seconds)));
  }

  function makePanel(parent, family, number) {
    var box = examplePage.panel(parent, family.colour, family.name, family.rule), result = html(box, 'div', 'fish-result');
    var panel = { family: family, number: number, box: box, title: box.children[0], rule: box.children[1], distance: html(result, 'b'), place: html(result, 'span'), clock: html(result, 'span'),
      canvas: html(box, 'canvas', 'fish-scene') };
    box.classList.add('fish-panel');
    panel.canvas.setAttribute('role', 'img');
    panel.canvas.setAttribute('aria-label', 'A fish on the mud between two ponds, seen from the side');
    return panel;
  }

  // The story, step by step. A step shows the stages from first to last; it stands still unless it walks.
  function makeSteps(data) {
    var orange = data.distances[0], start = orange[0], best = Math.max.apply(null, orange), last = data.stages.length - 1, hasArrived = best >= data.pond;
    var steps = [
      { first: 0, last: 0, title: 'The first mother', next: 'Let her walk', results: [
        'Her brain is a small neural network. It moves her two front fins. But it is random: nobody has taught it anything.'] },
      { first: 0, last: 0, walks: true, title: 'The first mother', next: 'And her daughters?', text: ['Her brain is random. Will she get to the new pond?'], results: [
        start < 1 ? 'She cannot walk. After ' + data.seconds + ' seconds she lies ' + metresText(start) + ' ' + placeText(start) + '.' : 'By luck she gets ' + metresText(start) + '.'] },
      { first: 0, last: 0, isOver: true, title: 'Her ' + data.daughters + ' daughters', next: 'Watch the generations', results: [
        'Their brains differ from hers a little, by chance. Their bodies are the same.',
        'All ' + data.daughters + ' try to walk. The one who gets furthest becomes the next mother and has ' + data.daughters + ' daughters, and so on.',
        'No fish learns during her walk.'] },
      { first: 1, last: last, walks: true, title: 'The generations of the orange family', next: hasArrived ? 'Was it the choice?' : 'Did the choice help?', text: [
        'Each fish that you see got furthest of ' + data.daughters + ' sisters, so she became the next mother.',
        'The flags show how far the mothers before her got. You see ' + data.stages.length + ' of the ' + orange.length + ' generations.'], results: [
        hasArrived ? 'Generation ' + orange.length + ' reaches the new pond! Nobody showed her how to walk.' :
          'In ' + orange.length + ' generations nobody reaches the new pond. The best mother gets ' + metresText(best) + ' ' + placeText(best) + '.',
        data.question] },
      { first: last, last: last, isOver: true, hasBlue: true, title: 'A blue family without the choice', next: 'Let both walk', results: [
        'The blue family begins with the same first mother, and its brains change by chance in the same way.',
        'But nobody looks who gets furthest: the next mother is drawn by lot from the ' + data.daughters + ' daughters.'] },
      { first: last, last: last, walks: true, hasBlue: true, title: 'With the choice, and without it', next: 'From the beginning', text: [
        'Orange: the best daughter was chosen, again and again. Blue: a daughter was drawn by lot, again and again.'],
        results: [data.blueText, data.reason, data.follows] }
    ];
    if (last === 0) {                    // no mother got further than the first one, so there is nothing to watch
      steps.splice(3, 1);
      steps[2].next = 'What if nobody chooses?';
      steps[2].results.push('But in ' + orange.length + ' generations no mother got further than the first one.');
      steps[4].text = ['Both families begin with this same mother. At the end the flags show how far all later mothers got.'];
    }
    return steps;
  }

  function show(root, data) {
    var stages = data.stages.map(function (stage) { return { generation: stage.generation, walks: stage.walks.map(readWalk) }; });
    var steps = makeSteps(data), step = 0, stage = 0, seconds = 0, waited = 0, isMoving = false, story, title, texts, next, again, box, panels, wake;

    // A fish that arrives needs some time for the splash.
    function walkSeconds(family) {
      return stages[stage].walks[family].seconds + (data.distances[family][stages[stage].generation - 1] >= data.pond ? SPLASH_SECONDS : 0);
    }
    function endOfStage() { return steps[step].hasBlue ? Math.max(walkSeconds(0), walkSeconds(1)) : walkSeconds(0); }
    function goTo(n) {
      step = n; stage = steps[n].first; waited = 0;
      seconds = steps[n].isOver ? endOfStage() : 0;
      isMoving = !!steps[n].walks;
      draw();
    }
    function nextStage() {
      if (stage < steps[step].last) { stage++; seconds = 0; waited = 0; } else { seconds = endOfStage(); isMoving = false; }
      draw();
    }
    function advance(passed) {
      if (seconds < endOfStage()) seconds = Math.min(endOfStage(), seconds + passed * SPEED);
      else if ((waited += passed) > PAUSE_SECONDS || stage === steps[step].last) { nextStage(); return; }
      draw();
    }
    function draw() {
      var now = steps[step], lines = isMoving ? now.text : now.results;
      panels[1].box.hidden = !now.hasBlue;
      drawPanel(panels[0], data, stages[stage], seconds, !!now.hasBlue || (stage === stages.length - 1 && stage > 0 && !isMoving));
      if (now.hasBlue) drawPanel(panels[1], data, stages[stage], now.walks ? seconds : 0, now.walks && !isMoving);
      setText(panels[0].rule, step < 2 ? 'The first mother of the whole family.' : panels[0].family.rule);
      setText(title, now.title);
      texts.forEach(function (line, n) { setText(line, lines[n] || ''); });
      setText(next, isMoving ? 'Skip' : now.next);
      again.hidden = isMoving || !now.walks;
      wake();
    }

    examplePage.heading(root, data.title, data.problem, 'An orange family of fish tries it, one generation after the other. Each fish has ' + data.seconds + ' seconds.');
    story = html(root, 'section', 'page-panel fish-story');
    story.style.setProperty('--own', '#ffd23e');
    box = html(story, 'div');
    title = html(box, 'h2');
    box = html(box, 'div', 'fish-texts');
    box.setAttribute('aria-live', 'polite');
    texts = [0, 1, 2, 3].map(function () { return html(box, 'p'); });
    box = html(story, 'div');
    next = html(box, 'button', 'page-next');
    again = html(box, 'button', 'fish-again', '↺ Once more');
    box = html(root, 'div', 'page-panels');
    panels = FAMILIES.map(function (family, n) { return makePanel(box, family, n); });
    next.onclick = function () { if (isMoving) nextStage(); else goTo((step + 1) % steps.length); };
    again.onclick = function () { goTo(step); };
    wake = examplePage.frameLoop(function () { return isMoving; }, advance);
    window.addEventListener('resize', draw);
    goTo(0);
  }

  return { show: show };
}());
