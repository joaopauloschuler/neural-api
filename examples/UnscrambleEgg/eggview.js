// Shows an egg in a pan with four whisks, and a network that undoes the stirring: eggView.show(element, data) is the only entry.
// data is what UnscrambleEgg.lpr writes. The egg flows, and the network looks at it, as in that program.
var eggView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var WHOLE = 8;                                   // turns are 0 to 7: whisk * 2 + 1 to the left, whisk * 2 to the right; "^ 1" undoes a turn
  var COS = [1, 0, -1, 0], SIN = [0, 1, 0, -1], PLACES = ['right', 'top', 'left', 'bottom'];          // of the whisks
  var MOST = 15;                                   // turns of the visitor; the test of the program goes as far
  var LAZY = 10, LAZY_MORE = 5;                    // turns that the page makes
  var STEPS = 128, STEP_CELLS = 256;               // a turn is so many small moves; the table of a move has fewer cells
  var MOVES = [8, 4, 2, 1];                        // small moves that one table makes at once
  var WIDE = 440, CHUNK = 4096, PASSES = 4;       // points across the picture; points traced at once
  var BUDGET = 8, START_BUDGET = 14, WAIT_BUDGET = 40;         // milliseconds of work in a frame: always; for the table; while all wait for it
  var SLOW = 1.8, TURN = 1.2, QUICK = 0.7, LAZY_TURN = 0.55, LOOK = 1.1, GLANCE = 0.4, WONDER = 4;        // seconds
  var HURRY = 0.5;                                 // part of these seconds, when the network needs more answers than there were turns
  var YOLK = [248, 163, 24], WHITE = [250, 246, 232];

  // ---- the egg ----

  // Where a place was before whisk 0 turned to the left for some time. prepare(milliseconds) fills the table bit by bit.
  function makeTable(data, cells, turning) {
    var places = new Float32Array(2 * (cells + 1) * (cells + 1)), row = 0, flow = new Float64Array(2);

    function speed(x, y) {
      var p = data.place, r = x * x + y * y, d = (1 - p * x) * (1 - p * x) + p * y * p * y, n = (1 - r) * (1 - p * p * r);
      var dx = -2 * p * (1 - p * x), dy = 2 * p * p * y, q = 4 * p * p * r - 2 * (1 + p * p);
      var f = 2 / Math.max((x - p) * (x - p) + y * y, data.ring * data.ring);
      flow[0] = -(f * y - dy / d + y * q / d - n * dy / (d * d));
      flow[1] = f * (x - p) - dx / d + x * q / d - n * dx / (d * d);
    }
    function trace(i, j) {
      var x = 2 * i / cells - 1, y = 2 * j / cells - 1, far = Math.hypot(x, y), at = 2 * (j * (cells + 1) + i), steps, h, k, a, b, c, d, e, f;
      if (far > 1 + 3 / cells) return;             // no place in the pan needs it
      far = Math.max(1, far);
      x /= far;
      y /= far;
      steps = 20 + Math.round(10 * data.turning / Math.max((x - data.place) * (x - data.place) + y * y, data.ring * data.ring));
      steps = Math.ceil(steps * turning / data.turning / 2);      // half the steps of the program; the places differ by far less than a cell
      h = -turning / 2 / steps;
      for (k = 0; k < steps; k++) {                // Runge and Kutta, backwards in time
        speed(x, y); a = flow[0]; b = flow[1];
        speed(x + h / 2 * a, y + h / 2 * b); c = flow[0]; d = flow[1];
        speed(x + h / 2 * c, y + h / 2 * d); e = flow[0]; f = flow[1];
        speed(x + h * e, y + h * f);
        x += h / 6 * (a + 2 * c + 2 * e + flow[0]);
        y += h / 6 * (b + 2 * d + 2 * f + flow[1]);
      }
      places[at] = x;
      places[at + 1] = y;
    }
    function prepare(milliseconds) {
      var end = performance.now() + milliseconds, i;
      for (; row <= cells && performance.now() < end; row++) for (i = 0; i <= cells; i++) trace(i, row);
      return row > cells;
    }
    // Moves the first count points of xs and ys back to where they were before the turn.
    function before(turn, xs, ys, count) {
      var c = COS[turn >> 1], s = SIN[turn >> 1], side = 2 * (turn & 1) - 1, half = cells / 2, wide = 2 * (cells + 1), i, x, y, a, b, w, u, v;
      for (i = 0; i < count; i++) {
        x = (c * xs[i] + s * ys[i] + 1) * half;
        y = ((c * ys[i] - s * xs[i]) * side + 1) * half;
        a = Math.min(Math.max(x | 0, 0), cells - 1);
        b = Math.min(Math.max(y | 0, 0), cells - 1);
        x -= a;
        y -= b;
        w = b * wide + 2 * a;
        u = (1 - y) * ((1 - x) * places[w] + x * places[w + 2]) + y * ((1 - x) * places[w + wide] + x * places[w + wide + 2]);
        v = ((1 - y) * ((1 - x) * places[w + 1] + x * places[w + 3]) + y * ((1 - x) * places[w + wide + 1] + x * places[w + wide + 3])) * side;
        xs[i] = c * u - s * v;
        ys[i] = s * u + c * v;
      }
    }
    return { prepare: prepare, before: before };
  }

  // The points of a square picture that lie in the pan: where they are, and their numbers in the picture.
  function makePoints(wide) {
    var points = { x: [], y: [], at: [] }, i, j, x, y;
    for (j = 0; j < wide; j++) for (i = 0; i < wide; i++) {
      x = (i + 0.5) / wide * 2 - 1;
      y = 1 - (j + 0.5) / wide * 2;
      if (x * x + y * y >= 1) continue;
      points.x.push(x);
      points.y.push(y);
      points.at.push(j * wide + i);
    }
    return { x: new Float32Array(points.x), y: new Float32Array(points.y), at: new Uint32Array(points.at), count: points.at.length };
  }

  function traceBack(table, turns, xs, ys, count) {
    for (var n = turns.length - 1; n >= 0; n--) table.before(turns[n], xs, ys, count);
  }

  // What the network sees: the share of yolk in each of sight x sight points.
  function makeEye(data, table) {
    var wide = data.sight * data.fine, points = makePoints(wide), xs = new Float32Array(points.count), ys = new Float32Array(points.count);
    var seen = new Float32Array(data.sight * data.sight);
    return function (turns) {
      var k, i, j;
      xs.set(points.x);
      ys.set(points.y);
      traceBack(table, turns, xs, ys, points.count);
      seen.fill(0);
      for (k = 0; k < points.count; k++) {
        if (xs[k] * xs[k] + ys[k] * ys[k] >= data.yolk * data.yolk) continue;
        i = Math.floor(points.at[k] % wide / data.fine);
        j = Math.floor(Math.floor(points.at[k] / wide) / data.fine);
        seen[j * data.sight + i] += 1 / (data.fine * data.fine);
      }
      return seen;
    };
  }

  // The chances of the eight turns, and of "it is whole", to be the right answer.
  function ask(network, seen) { return network(seen.map(function (share) { return 2 * share - 0.5; })); }

  // Draws an answer, each one as often as the network is sure of it.
  function drawAnswer(chances) {
    var luck = Math.random(), answer = 0;
    while (answer < WHOLE && luck >= chances[answer]) luck -= chances[answer++];
    return answer;
  }

  // The exact picture after these turns: the share of yolk, 0 to 255. Each pass looks at another place of every point.
  // work(milliseconds, isUrgent) goes on with it, if urgent at least to the end of the first pass. Returns true if the picture is new.
  function makePicture(data, table, points, turns) {
    var picture = { share: new Uint8Array(WIDE * WIDE), passes: 0, work: work }, sum = new Uint8Array(WIDE * WIDE);
    var xs = new Float32Array(CHUNK), ys = new Float32Array(CHUNK), next = 0;
    function trace() {
      var count = Math.min(CHUNK, points.count - next), right = ((picture.passes & 1) - 0.5) / WIDE, up = ((picture.passes >> 1) - 0.5) / WIDE, k;
      for (k = 0; k < count; k++) {
        xs[k] = points.x[next + k] + right;
        ys[k] = points.y[next + k] + up;
      }
      traceBack(table, turns, xs, ys, count);
      for (k = 0; k < count; k++) if (xs[k] * xs[k] + ys[k] * ys[k] < data.yolk * data.yolk) sum[points.at[next + k]]++;
      next += count;
      if (next < points.count) return;
      next = 0;
      picture.passes++;
      for (k = 0; k < sum.length; k++) picture.share[k] = sum[k] * 255 / picture.passes;
    }
    function work(milliseconds, isUrgent) {
      var end = performance.now() + milliseconds, before = picture.passes;
      while (picture.passes < PASSES && (isUrgent && picture.passes === 0 || performance.now() < end)) trace();
      return picture.passes > before;
    }
    return picture;
  }

  // ---- the picture ----

  // The colours of 0 to 255 parts of yolk, as the numbers of an ImageData.
  var colours = new Uint32Array(256).map(function (none, share) {
    return new Uint32Array(new Uint8Array(WHITE.map(function (part, n) { return part + (YOLK[n] - part) * share / 255; }).concat(255)).buffer)[0];
  });

  function makeCanvas(parent, wide, name) {
    var canvas = html(parent, 'canvas'), pen, image;
    canvas.width = canvas.height = wide;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', name);
    pen = canvas.getContext('2d');
    image = pen.createImageData(wide, wide);
    return { points: new Uint32Array(image.data.buffer), show: function () { pen.putImageData(image, 0, 0); } };
  }
  function showShare(canvas, points, share) {
    for (var k = 0; k < points.count; k++) canvas.points[points.at[k]] = colours[Math.round(share[points.at[k]])];
    canvas.show();
  }

  function whiskX(whisk, place) { return place * COS[whisk]; }
  function whiskY(whisk, place) { return -place * SIN[whisk]; }

  // The pan, the whisks and their arrows above the egg. Returns, for each whisk, draw(angle in degrees), and for each turn, its arrow.
  function makeTools(stage, data, turnBy) {
    var picture = svg(stage, 'svg', { viewBox: '-1.12 -1.12 2.24 2.24', 'aria-hidden': 'true' }), shades = svg(picture, 'defs', {}), shine, arrows = [], whisks;
    shine = svg(shades, 'radialGradient', { id: 'egg-shine', cx: 0.36, cy: 0.3, r: 0.75 });
    [[0, '#fff', 0.42], [0.35, '#fff', 0], [0.75, '#5a3200', 0], [1, '#5a3200', 0.38]].forEach(function (stop) {
      svg(shine, 'stop', { offset: stop[0], 'stop-color': stop[1], 'stop-opacity': stop[2] });
    });
    svg(picture, 'path', { d: 'M1 -0.1H1.42A0.1 0.1 0 0 1 1.42 0.1H1Z', transform: 'rotate(45)', fill: '#15181b', stroke: '#59616a', 'stroke-width': 0.012 });
    svg(picture, 'circle', { r: 1.035, fill: 'url(#egg-shine)', stroke: '#15181b', 'stroke-width': 0.08 });
    svg(picture, 'circle', { r: 1.078, fill: 'none', stroke: '#69727c', 'stroke-width': 0.012 });
    whisks = PLACES.map(function (name, whisk) {
      var x = whiskX(whisk, data.place), y = whiskY(whisk, data.place), box = svg(picture, 'g', { transform: 'translate(' + x + ' ' + y + ')' });
      var tool = svg(box, 'g', {});
      svg(tool, 'circle', { 'class': 'egg-wire egg-shadow', r: data.ring, transform: 'translate(.012 .018)' });
      [0, 45, 90, 135].forEach(function (angle) { svg(tool, 'ellipse', { 'class': 'egg-wire', rx: data.ring, ry: 0.022, transform: 'rotate(' + angle + ')' }); });
      svg(tool, 'circle', { 'class': 'egg-wire', r: data.ring });
      svg(tool, 'circle', { r: 0.042, fill: '#d4572a', stroke: '#7c2c10', 'stroke-width': 0.012 });
      [1, -1].forEach(function (side, isLeft) {    // first to the right, then to the left
        var arrow = svg(box, 'g', { 'class': 'egg-arrow', transform: 'scale(' + side + ' 1)' }), button = html(stage, 'button', isLeft ? 'egg-left' : 'egg-right');
        svg(arrow, 'path', { d: 'M.055 -.222A.229 .229 0 0 1 .19 .128' });
        svg(arrow, 'path', { 'class': 'egg-tip', d: 'M.25 .1L.145 .19L.137 .07Z' });
        button.setAttribute('aria-label', 'Turn the ' + name + ' whisk to the ' + (isLeft ? 'left' : 'right'));
        button.style.left = (x / 2.24 + 0.5) * 100 + '%';
        button.style.top = (y / 2.24 + 0.5) * 100 + '%';
        button.onclick = function () { turnBy(2 * whisk + isLeft); };
        arrows.push({ mark: arrow, button: button });
      });
      return { draw: function (angle) { tool.setAttribute('transform', 'rotate(' + angle.toFixed(1) + ')'); }, angle: 0 };
    });
    return { arrows: arrows, whisks: whisks };
  }

  function turnsText(count) { return count + (count === 1 ? ' turn' : ' turns'); }
  function answersText(count) { return count + (count === 1 ? ' wrong answer' : ' wrong answers'); }
  function percentText(part) { return part < 0.005 ? 'less than 1 %' : Math.round(100 * part) + ' %'; }
  function sideText(turn) { return turn & 1 ? 'left' : 'right'; }
  function smooth(part) { return part * part * (3 - 2 * part); }

  function show(root, data) {
    var table = makeTable(data, data.cells, data.turning), moveTables = MOVES.map(function (moves) { return makeTable(data, STEP_CELLS, data.turning * moves / STEPS); });
    var network = exampleNet.load(data.net);
    var points = makePoints(WIDE), xs = new Float32Array(points.count), ys = new Float32Array(points.count), look = makeEye(data, table), seen;
    var turns = [], pictures = [makePicture(data, table, points, [])];      // pictures[n]: the egg after the first n turns
    // The story: 'start', 'once' (one turn and back), 'many' (the page stirs), 'network', and 'free' (the visitor stirs).
    var step = 'start', move = null, helper = null, ended = null, tried = '', lots = '', isPageStirring = false;
    var waiting = [];                              // the turns to come
    var story, name, words, reason, next, others, stop, lazy, fresh, message, count, countName, stage, egg, tools, sight, label, test, wake;

    // ---- one turn ----

    function start(turn, seconds) {
      var isBack = turns.length > 0 && turns[turns.length - 1] === (turn ^ 1);
      tried = step !== 'many' || isPageStirring || helper ? '' : isBack ? 'Yes, that was the last turn. It is undone.' : 'No, that was not the last turn. Now there is one more.';
      move = { turn: turn, seconds: seconds, time: 0, steps: 0, picture: pictures[turns.length - (isBack ? 1 : 0)].share };
      xs.set(points.x);
      ys.set(points.y);
      if (isBack) {
        table.before(turns.pop(), xs, ys, points.count);
        pictures.pop();
      } else {
        turns.push(turn);
        pictures.push(makePicture(data, table, points, turns.slice()));
      }
    }
    // xs and ys are where each point was before the part of the turn that is done, or will be when it is undone.
    function moveOn(seconds) {
      var whisk = tools.whisks[move.turn >> 1], steps, k, i, j;
      move.time += seconds;
      steps = Math.round(STEPS * smooth(Math.min(1, move.time / move.seconds)));
      MOVES.forEach(function (moves, n) {
        for (; move.steps + moves <= steps; move.steps += moves) moveTables[n].before(move.turn, xs, ys, points.count);
      });
      whisk.draw(whisk.angle + (move.turn & 1 ? -1 : 1) * steps / STEPS * data.turning / (data.ring * data.ring) * 180 / Math.PI);
      if (move.time >= move.seconds) {
        if (table.prepare(WAIT_BUDGET)) finish();       // only the first turn after the start may have to wait
        return;
      }
      for (k = 0; k < points.count; k++) {
        i = Math.min(WIDE - 1, (xs[k] + 1) * WIDE / 2 | 0);
        j = Math.min(WIDE - 1, (1 - ys[k]) * WIDE / 2 | 0);
        egg.points[points.at[k]] = colours[move.picture[j * WIDE + i]];
      }
      egg.show();
      if (table.prepare(START_BUDGET)) pictures[turns.length].work(BUDGET);
    }
    function finish() {
      var whisk = tools.whisks[move.turn >> 1];
      whisk.angle = (whisk.angle + (move.turn & 1 ? -1 : 1) * data.turning / (data.ring * data.ring) * 180 / Math.PI) % 360;
      move = null;
      showEgg();
    }
    function showEgg() {
      pictures[turns.length].work(0, true);
      showShare(egg, points, pictures[turns.length].share);
      seen = look(turns);
      showShare(sight, sight.pan, seen.map(function (share) { return 255 * share; }));
    }

    // ---- the network ----

    // Look, turn back, look again, until it says that the egg is whole.
    function helpOn(seconds) {
      var chances, pace;
      if (helper.answer === null) {
        if (helper.looks === 4 * helper.turns) return end('lost');
        chances = ask(network, seen);
        helper.answer = drawAnswer(chances);
        helper.sure = chances[helper.answer];
        helper.isLucky = helper.sure < Math.max.apply(null, chances);
        helper.isWonder = helper.isLucky && !lots;        // the visitor needs time to read why
        if (helper.isWonder) lots = lotsText(helper.sure);
        helper.isRight = null;
        helper.looks++;
        helper.time = 0;
      }
      helper.time += seconds;
      pace = helper.looks > helper.turns ? HURRY : 1;
      if (helper.time < (helper.isWonder ? WONDER : helper.looks < 3 || helper.answer === WHOLE ? LOOK : GLANCE * pace)) return;
      if (helper.answer === WHOLE) return end(turns.length ? 'mistaken' : 'whole');
      helper.isRight = helper.answer === turns[turns.length - 1];
      if (!helper.isRight) helper.wrong++;
      helper.shown = helper.answer;
      helper.answer = null;
      start(helper.shown ^ 1, helper.looks < 3 ? TURN : QUICK * pace);
    }
    function end(how) {
      ended = { how: how, turns: helper.turns, wrong: helper.wrong };
      helper = null;
    }

    // ---- the words ----

    function lotsText(sure) {
      return 'Only ' + percentText(sure) + ' sure, and still it says so? It draws lots: such an answer comes ' + (sure < 0.005 ? 'less than once' : sure < 0.015 ? 'once' : Math.round(100 * sure) + ' times') +
        ' in 100. If it always gave its surest answer, it would meet the same picture again after a mistake, and make the same mistake again.';
    }
    // What happens in the pan now.
    function messageText() {
      var answer;
      if (move && move.time >= move.seconds) return 'One moment. The page works out how the egg flows.';
      if (helper) {
        answer = helper.answer === null ? helper.shown : helper.answer;
        if (answer === undefined) return '';
        if (answer === WHOLE) return 'The network says: the egg is whole.';
        return 'The network says: the ' + PLACES[answer >> 1] + ' whisk was last, to the ' + sideText(answer) + '.' + (helper.isRight === null ? '' : helper.isRight ? ' Correct.' : ' Wrong. That adds a turn.');
      }
      if (move) return isPageStirring && step !== 'once' ? 'The page stirs ...' : 'The ' + PLACES[move.turn >> 1] + ' whisk turns to the ' + sideText(move.turn) + ' ...';
      if (tried) return tried;
      if (!turns.length) return 'The egg is whole.';
      return turns.length >= MOST ? MOST + ' turns are the most.' : 'The egg is scrambled.';
    }
    // The step of the story: its name, its text, and the yellow button that leads on with what it does.
    function storyParts() {
      var look = ['Let the network look', askNetwork];
      if (helper) return ['The network looks', 'It did not watch the stirring. It sees only the mess and says which whisk turned last, and which way. The page turns that whisk back, and the network looks again.'].concat(look);
      if (ended && ended.how === 'whole') return ['The egg is whole again', turnsText(ended.turns) + ' undone, with ' + (ended.wrong ? answersText(ended.wrong) : 'no wrong answer') + ' on the way. The network never learned to unscramble an egg. It only names the last turn. Once that is undone, the turn before it is the last one.',
        step === 'free' ? 'Stir a new egg' : 'Now stir it yourself', newEgg];
      if (ended) return [ended.how === 'lost' ? 'The network got lost' : 'It stopped too early', (ended.how === 'lost' ? 'After ' + 4 * ended.turns + ' answers the egg is still not whole. Each wrong answer adds a turn.' :
        'It says that the egg is whole, but ' + (turns.length === 1 ? 'one turn is' : turns.length + ' turns are') + ' still in it.'), 'Let it look again', askNetwork];
      if (step === 'start') return ['One turn, and back', 'This egg is as thick as honey. What happens if one whisk turns, and then turns back?', 'Turn it, and turn it back', turnOnce];
      if (step === 'once') return ['One turn, and back', isMoving() ? 'Watch the yolk.' : 'The yolk is round again! In an egg this thick, turning back undoes a turn.', 'Now stir ' + LAZY + ' turns', stirMany];
      if (step === 'many' && isPageStirring) return ['A real mess', LAZY + ' turns, one after the other. Try to remember them.'].concat(look);
      if (step === 'many' && !turns.length) return ['You did it', 'All turns are undone, and the yolk is round again.', 'Stir ' + LAZY + ' new turns', stirMany];
      if (step === 'many') return ['A real mess', 'These turns can be undone, too: the last one first, then the one before it. Do you still know them? Try it if you like: tap an arrow, and that whisk turns.'].concat(look);
      return ['Your egg', 'Tap the arrows and stir as you like, up to ' + MOST + ' turns. Then let the network look.'].concat(look);
    }
    function drawPage() {
      var guess = helper && (helper.answer === null ? helper.shown : helper.answer), isFull = turns.length + waiting.length >= MOST, parts = storyParts();
      setText(name, parts[0]);
      setText(words, parts[1]);
      setText(next, parts[2]);
      next.onclick = function () { if (next.getAttribute('aria-disabled') !== 'true') parts[3](); };
      next.setAttribute('aria-disabled', isMoving() || parts[3] === askNetwork && !turns.length);
      setText(reason, lots);
      reason.hidden = !lots;
      setText(message, messageText());
      setText(count, turns.length);
      setText(countName, (turns.length === 1 ? 'turn' : 'turns') + ' in the egg');
      others.hidden = !helper && !ended && step !== 'free';
      stop.hidden = !helper;
      lazy.hidden = !!helper || step !== 'free' || !!ended && ended.how === 'whole';
      fresh.hidden = !!helper || !!ended && ended.how === 'whole';
      lazy.disabled = isPageStirring || isFull;
      fresh.disabled = !turns.length && !isMoving();
      if (ended) test.hidden = false;
      tools.arrows.forEach(function (arrow, turn) {
        arrow.button.disabled = !!helper || isPageStirring || step === 'start' || step === 'once' || isFull && (turns[turns.length - 1] ^ 1) !== turn;
        arrow.mark.setAttribute('class', 'egg-arrow' + (guess === turn ? helper.isRight === null ? ' is-guess' : helper.isRight ? ' is-right' : ' is-wrong' :
          move && move.turn === turn && !helper ? ' is-turning' : arrow.button.disabled ? ' is-off' : ''));
      });
      label.hidden = !(helper && guess !== WHOLE && guess !== undefined);
      if (!label.hidden) {
        setText(label, percentText(helper.sure) + ' sure');
        label.style.left = (whiskX(guess >> 1, data.place) / 2.24 + 0.5) * 100 + '%';
        label.style.top = ((whiskY(guess >> 1, data.place) + (guess >> 1 === 1 ? -0.33 : 0.33)) / 2.24 + 0.5) * 100 + '%';
      }
      wake();
    }

    // ---- the visitor ----

    function isMoving() { return !!move || waiting.length > 0 || !!helper; }
    function isBusy() { return isMoving() || !table.prepare(0) || pictures[turns.length].passes < PASSES; }
    function advance(seconds) {
      if (move) moveOn(seconds);
      else if (waiting.length) start(waiting[0].turn, waiting.shift().seconds);
      else if (helper) helpOn(seconds);
      else if (table.prepare(START_BUDGET) && pictures[turns.length].work(BUDGET)) showShare(egg, points, pictures[turns.length].share);
      if (!isMoving()) isPageStirring = false;
      drawPage();
    }
    function touch() {
      if (ended) step = 'free';
      ended = null;
      lots = tried = '';
    }
    function turnOnce() {
      step = 'once';
      isPageStirring = true;
      waiting = [{ turn: 1, seconds: SLOW }, { turn: 0, seconds: SLOW }];
      drawPage();
    }
    function stirMany() {
      step = 'many';
      stirAlone();
    }
    function turnBy(turn) {
      touch();
      if (waiting.length < 3) waiting.push({ turn: turn, seconds: TURN });
      drawPage();
    }
    function stirAlone() {
      var last, turn, planned, k;
      touch();
      isPageStirring = true;
      planned = turns.length + waiting.length;
      last = waiting.length ? waiting[waiting.length - 1].turn : turns[turns.length - 1];
      for (k = planned < LAZY ? LAZY - planned : Math.min(LAZY_MORE, MOST - planned); k > 0; k--) {
        do turn = Math.floor(8 * Math.random()); while (turn === (last ^ 1));
        waiting.push({ turn: turn, seconds: LAZY_TURN });
        last = turn;
      }
      drawPage();
    }
    function askNetwork() {
      ended = null;
      lots = tried = '';
      if (step !== 'free') step = 'network';
      helper = { turns: turns.length, looks: 0, wrong: 0, answer: null };
      drawPage();
    }
    function stopNetwork() {
      helper = null;
      step = 'free';
      drawPage();
    }
    function newEgg() {
      touch();
      step = 'free';
      isPageStirring = false;
      waiting = [];
      helper = move = null;
      turns = [];
      pictures.length = 1;
      showEgg();
      drawPage();
    }

    examplePage.heading(root, data.title, data.problem, 'A small neural network will try it. It sees only the mess.');
    var panels = html(root, 'div', 'page-panels egg-panels'), pan = html(panels, 'section', 'page-panel egg-pan'), head = html(pan, 'div', 'egg-head'), box, eye;
    pan.style.setProperty('--own', 'var(--orange)');
    message = html(head, 'p');
    box = html(head, 'div', 'egg-count');
    count = html(box, 'b');
    countName = html(box, 'span');
    stage = html(pan, 'div', 'egg-stage');
    egg = makeCanvas(stage, WIDE, 'The egg, seen from above');
    tools = makeTools(stage, data, turnBy);
    label = html(stage, 'span', 'egg-label');

    story = html(panels, 'section', 'page-panel egg-story');
    story.style.setProperty('--own', '#ffd23e');
    name = html(story, 'h2');
    words = examplePage.lesson(story);
    next = html(story, 'button', 'page-next');
    others = html(story, 'div', 'egg-others');
    stop = html(others, 'button', '', 'Stop');
    lazy = html(others, 'button', '', 'Stir for me');
    fresh = html(others, 'button', '', 'New egg');
    stop.onclick = stopNetwork;
    lazy.onclick = stirAlone;
    fresh.onclick = newEgg;
    reason = html(story, 'p', 'egg-lots');

    eye = html(panels, 'section', 'page-panel egg-eye');
    eye.style.setProperty('--own', 'var(--blue)');
    sight = makeCanvas(eye, data.sight, 'The egg as the network sees it');
    sight.pan = { at: [], count: 0 };
    makePoints(data.sight).at.forEach(function (at) { sight.pan.at[sight.pan.count++] = at; });
    box = html(eye, 'div');
    html(box, 'h2', '', 'What the network sees');
    html(box, 'p', '', data.sight + ' x ' + data.sight + ' points, and nothing else. Nobody tells it whether its answer was correct.');
    pictures[0].work(Infinity);                    // no turn, so it needs no table
    moveTables.forEach(function (one) { one.prepare(Infinity); });

    test = html(root, 'section', 'page-panel egg-test');
    test.style.setProperty('--own', 'var(--green)');
    test.hidden = true;
    html(test, 'h2', '', 'The test: ' + data.eggs + ' new eggs for each number of turns');
    html(test, 'p', '', 'So many of the ' + data.eggs + ' became whole again:');
    box = html(test, 'div', 'egg-tests');
    data.tested.forEach(function (one) {
      var part = html(box, 'div');
      html(part, 'b', '', String(one[1]));
      html(part, 'span', '', 'after ' + turnsText(one[0]) + (one[0] > data.practised ? ', more than it practised' : ''));
    });
    html(test, 'p', '', data.before);
    html(test, 'p', '', data.follows);
    examplePage.reference(root, ['The egg flows like the blinking rotlet of Meleshko and Aref (1996), ',
      ['A blinking rotlet model for chaotic advection', 'https://doi.org/10.1063/1.869128'],
      '. Asking only for the last step is known from the Rubik’s cube: Takano (2021), ', ['Self-Supervision is All You Need for Solving Rubik’s Cube', 'https://arxiv.org/abs/2106.03157'], '.']);

    wake = examplePage.frameLoop(isBusy, advance);
    showEgg();
    drawPage();
  }

  return { show: show };
}());
