// A bear plays hide and seek with a goose, first in the steps of a story, then where the visitor wants: bearView.show(element, data) is the only entry.
// data is what HiddenBear.lpr writes: recorded games with what the bear sees, how sure he is that he is hidden, and what the goose sees.
var bearView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var COUNT = 2.1, SWEEP = 2.4, SETTLED = COUNT + SWEEP + 0.6;               // seconds: the goose counts to three, looks round, and the picture is clear
  var FUR = '#8c5a34', DARK_FUR = '#6f4526', TAN = '#e3bb88', INK = '#2a1c17', TALE = '#fffdf5', SCARF = '#338ced';
  // In the order of the program. A grown-up bear does not fit under a box or a blanket.
  var PLACES = [
    { name: 'Open lawn', cover: '' }, { name: 'Behind a pot', cover: '' }, { name: 'Behind a tree', cover: '' }, { name: 'Behind the shed', cover: '' },
    { name: 'Under a box', grownName: 'His face in a box', cover: 'box' }, { name: 'Under a blanket', grownName: 'Blanket on his head', cover: 'blanket' }, { name: 'Paws over his eyes', cover: 'paws' }
  ];
  var OPEN_LAWN = 0, BOX = 4, BLANKET = 5, PAWS = 6;
  // The steps of the story. In CHOOSE and GROWN the visitor chooses the place.
  var LAWN = 0, IN_BOX = 1, FOOLED = 2, CHOOSE = 3, SECOND = 4, GROWN = 5;
  var NEXT = ['Put him under a box', 'Now he covers his eyes', 'Choose other places for him', 'Meet the second bear', 'Let the bears grow up', ''];

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function circle(parent, x, y, r, fill) { return svg(parent, 'circle', { cx: x, cy: y, r: r, fill: fill }); }
  function oval(parent, x, y, rx, ry, fill) { return svg(parent, 'ellipse', { cx: x, cy: y, rx: rx, ry: ry, fill: fill }); }
  function showIf(e, isShown) { e.setAttribute('visibility', isShown ? 'visible' : 'hidden'); }
  function percentText(value) { return value > 99 ? '> 99 %' : value < 1 ? '< 1 %' : Math.round(value) + ' %'; }

  // ---- the bear and what he sees

  // His 32 x 32 gray points as an address for an image.
  function greyPicture(points, side) {
    var canvas = document.createElement('canvas'), brush, image, bytes = examplePage.bytes(points);
    canvas.width = canvas.height = side;
    brush = canvas.getContext('2d');
    image = brush.createImageData(side, side);
    bytes.forEach(function (value, n) { image.data.set([value, value, value, 255], 4 * n); });
    brush.putImageData(image, 0, 0);
    return canvas.toDataURL();
  }

  function thought(sure) {
    if (sure >= 90) return ['The goose', 'can’t see me!'];
    if (sure >= 60) return ['I think I am', 'hidden.'];
    if (sure >= 40) return ['Can the goose', 'see me?'];
    if (sure >= 10) return ['I think that', 'it sees me.'];
    return ['Oh no, it', 'sees me!'];
  }

  // The bear with his feet at 0, 0. Returns draw(clock, sure or null, what covers him, is he grown up, has he a scarf).
  function makeBear(parent) {
    var bear = svg(parent, 'g', {}), body, head, eyes, mouth, brows, arms, raised, scarf, covers = {};
    oval(bear, 0, 0, 84, 9, 'rgba(0,0,0,.25)');
    body = svg(bear, 'g', {});
    oval(body, 0, -66, 66, 66, FUR);
    oval(body, 0, -58, 42, 46, TAN);
    [-1, 1].forEach(function (side) { oval(bear, 38 * side, -14, 25, 17, DARK_FUR); oval(bear, 38 * side, -12, 13, 9, TAN); });
    arms = svg(body, 'g', {});
    line(arms, 'M-54 -96Q-88 -70 -52 -50M54 -96Q88 -70 52 -50', DARK_FUR, 24);
    head = svg(bear, 'g', {});
    [-1, 1].forEach(function (side) { circle(head, 36 * side, -196, 18, FUR); circle(head, 36 * side, -196, 10, TAN); });
    circle(head, 0, -158, 50, FUR);
    oval(head, 0, -142, 25, 19, TAN);
    oval(head, 0, -152, 9, 6, INK);
    mouth = path(head, '', 'none', { stroke: INK, 'stroke-width': 3.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
    eyes = svg(head, 'g', {});
    [-1, 1].forEach(function (side) { circle(eyes, 20 * side, 0, 6.5, INK); circle(eyes, 20 * side + 2, -2, 2, '#fff'); });
    brows = [-1, 1].map(function () { return line(head, 'M-9 0H9', INK, 4); });
    scarf = svg(bear, 'g', {});
    path(scarf, 'M18 -108L40 -62L20 -56L6 -104Z', SCARF);
    line(scarf, 'M-38 -118Q0 -96 38 -118', SCARF, 17);
    raised = svg(bear, 'g', {});
    [-1, 1].forEach(function (side) {
      line(raised, 'M' + 52 * side + ' -92Q' + 84 * side + ' -124 ' + 26 * side + ' -164', DARK_FUR, 24);
      oval(raised, 22 * side, -168, 24, 20, '#c28b5c');
      line(raised, 'M' + (22 * side - 8) + ' -184v10M' + (22 * side) + ' -186v10M' + (22 * side + 8) + ' -184v10', DARK_FUR, 3);
    });
    covers.paws = raised;
    // The first of each pair is for a cub, who fits below it; the second for a grown bear, who does not.
    covers.box = [svg(bear, 'g', {}), svg(bear, 'g', {})];
    svg(covers.box[0], 'rect', { x: -96, y: -232, width: 192, height: 236, rx: 4, fill: '#d4a66b', 'fill-opacity': 0.5, stroke: '#a87a45', 'stroke-width': 6 });
    path(covers.box[0], 'M-14 -232H14V-190H-14Z', '#f0d6ae');
    svg(covers.box[1], 'rect', { x: -48, y: -206, width: 96, height: 88, rx: 3, fill: '#d4a66b', stroke: '#a87a45', 'stroke-width': 4 });
    path(covers.box[1], 'M-8 -204H8V-120H-8Z', '#f0d6ae');
    covers.blanket = [svg(bear, 'g', {}), svg(bear, 'g', {})];
    path(covers.blanket[0], 'M-108 4Q-104 -230 0 -230Q104 -230 108 4Q90 -8 72 4Q54 -8 36 4Q18 -8 0 4Q-18 -8 -36 4Q-54 -8 -72 4Q-90 -8 -108 4Z', '#5c80d1', { 'fill-opacity': 0.55, stroke: '#3c5ca6', 'stroke-width': 5 });
    path(covers.blanket[1], 'M-60 -112Q-62 -214 0 -214Q62 -214 60 -112Q45 -122 30 -112Q15 -122 0 -112Q-15 -122 -30 -112Q-45 -122 -60 -112Z', '#5c80d1', { stroke: '#3c5ca6', 'stroke-width': 4 });
    line(covers.blanket[1], 'M-30 -204Q-40 -160 -32 -120M30 -204Q40 -160 32 -120M0 -212V-120M-54 -160Q0 -146 54 -160', '#c5d3f2', 6);

    return function (clock, sure, cover, isGrown, hasScarf) {
      var mood = sure === null ? 0 : sure >= 60 ? 1 : sure >= 40 ? 0 : -1, size = isGrown ? 1 : 0.56, breath = Math.sin(clock * 2);
      var shiver = mood < 0 ? 1.6 * Math.sin(clock * 34) : 0;
      bear.setAttribute('transform', 'translate(' + (300 + shiver * size).toFixed(2) + ' 350) scale(' + size + ')');
      body.setAttribute('transform', 'scale(' + (1 + 0.012 * breath).toFixed(4) + ' 1)');
      head.setAttribute('transform', 'translate(0 ' + (1.6 * breath).toFixed(2) + ') rotate(' + (mood > 0 ? 4 * Math.sin(clock * 1.3) : 0).toFixed(2) + ' 0 -120)');
      eyes.setAttribute('transform', 'translate(0 -170) scale(1 ' + (clock % 3.7 > 3.55 ? 0.12 : mood < 0 ? 1.25 : 1) + ')');
      mouth.setAttribute('d', mood > 0 ? 'M-15 -138Q0 -120 15 -138' : mood < 0 ? 'M-11 -129Q-5 -136 0 -130Q5 -124 11 -131' : 'M-8 -132H8');
      brows.forEach(function (brow, n) { brow.setAttribute('transform', 'translate(' + (n ? 20 : -20) + ' ' + (mood > 0 ? -187 : -184) + ') rotate(' + (n ? 1 : -1) * (mood < 0 ? 18 : mood > 0 ? -8 : 0) + ')'); });
      showIf(scarf, hasScarf);
      showIf(arms, cover !== 'paws');
      brows.forEach(function (brow) { showIf(brow, cover !== 'paws'); });
      showIf(covers.paws, cover === 'paws');
      ['box', 'blanket'].forEach(function (name) { covers[name].forEach(function (e, n) { showIf(e, cover === name && n === +isGrown); }); });
    };
  }

  // Returns draw(view) for the bear beside his own view.
  function makeBearScene(parent, side) {
    var picture = svg(parent, 'svg', { 'class': 'bear-scene', viewBox: '0 0 400 360', role: 'img', 'aria-label': 'The bear, and what he sees in gray points' }), sees, drawBear, bubble, lines, before = null;
    svg(picture, 'rect', { width: 400, height: 360, fill: '#a9cfa0' });
    path(picture, 'M0 300Q200 270 400 300V360H0Z', '#72b34d');
    line(picture, 'M196 232L236 262', TALE, 5);
    svg(picture, 'rect', { x: 10, y: 10, width: 220, height: 220, rx: 6, fill: TALE });
    svg(picture, 'rect', { x: 16, y: 16, width: 208, height: 208, fill: '#17131a' });
    sees = svg(picture, 'image', { x: 16, y: 16, width: 208, height: 208, 'class': 'bear-sees' });
    drawBear = makeBear(picture);
    bubble = svg(picture, 'g', {});
    path(bubble, 'M20 258H164Q176 258 176 270V282L202 286L176 300V334Q176 346 164 346H20Q8 346 8 334V270Q8 258 20 258Z', TALE);
    lines = [294, 322].map(function (y) { return svg(bubble, 'text', { x: 92, y: y }); });
    return function (view) {
      if (before !== view.game) { before = view.game; sees.setAttribute('href', greyPicture(view.game.sees, side)); }
      sees.setAttribute('opacity', limit((view.time - 0.3) / 0.6, 0, 1).toFixed(3));
      drawBear(view.clock, view.isAnswered ? view.sure : null, PLACES[view.place].cover, view.isGrown, view.isSecond);
      showIf(bubble, view.isAnswered);
      thought(view.sure).forEach(function (text, n) { setText(lines[n], text); });
    };
  }

  // ---- the goose and what it sees

  // Returns draw(clock, mood, turn): mood is count, look, found or puzzled; turn is from -1, looking to the left, to 1.
  function makeGoose(parent) {
    var goose = svg(parent, 'g', {}), neck, head, beak, eye, shut, wing, pointing;
    oval(goose, 78, 478, 82, 58, '#f4f5f2');
    neck = line(goose, '', '#f4f5f2', 32);
    head = svg(goose, 'g', {});
    beak = path(head, '', '#f08a24', { stroke: '#b9611b', 'stroke-width': 2 });
    circle(head, 0, 0, 27, '#f4f5f2');
    path(head, 'M-29 -8Q-26 -34 0 -34Q26 -34 29 -8Q0 -20 -29 -8Z', '#8a6a45');
    path(head, 'M-10 -33Q0 -44 10 -33ZM20 -13Q42 -12 44 -3Q30 -6 18 -7Z', '#6e5132');
    line(head, 'M-20 -14L-8 -32M2 -18L4 -34M18 -13L16 -29', '#a98a61', 3);
    eye = circle(head, 9, -2, 4.5, INK);
    shut = line(head, 'M3 -1Q9 4 15 -1', INK, 3);
    wing = path(goose, 'M42 440Q20 380 64 330Q104 326 112 352Q108 420 96 452Z', '#dfe3e0', { stroke: '#b9c1bd', 'stroke-width': 3 });
    pointing = path(goose, 'M60 446Q110 396 186 392Q178 404 190 408Q174 416 180 424Q130 450 84 470Z', '#dfe3e0', { stroke: '#b9c1bd', 'stroke-width': 3 });
    return function (clock, mood, turn) {
      var x = 78 + 14 * turn, y = 344 + (mood === 'found' ? -8 * Math.abs(Math.sin(clock * 6)) : 2 * Math.sin(clock * 2)), isOpen = mood === 'found';
      neck.setAttribute('d', 'M78 450Q58 400 ' + x.toFixed(1) + ' ' + (y + 12).toFixed(1));
      head.setAttribute('transform', 'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ') scale(' + (turn < -0.1 ? -1 : 1) + ' 1) rotate(' + (mood === 'puzzled' ? 14 : 0) + ')');
      beak.setAttribute('d', isOpen ? 'M20 -8Q44 -14 58 -8L30 4L54 16Q36 20 18 12Z' : 'M20 -6Q44 -4 56 4Q40 12 18 10Z');
      showIf(eye, mood !== 'count');
      showIf(shut, mood === 'count');
      showIf(wing, mood === 'count');
      showIf(pointing, isOpen);
    };
  }

  // Returns draw(view) for what the goose sees: dark while it counts, then a round look that travels, then the whole garden.
  function makeSeekerScene(parent, data) {
    var wide = data.across, high = data.down, whole = 'M0 0H' + wide + 'V' + high + 'H0Z';
    var picture = svg(parent, 'svg', { 'class': 'bear-scene', viewBox: '0 0 ' + wide + ' ' + high, role: 'img', 'aria-label': 'The garden, as the goose sees it' });
    var garden = svg(picture, 'image', { width: wide, height: high }), scarf = line(picture, '', SCARF, 1), dark, edge, hint, ring, spots, label, number, bubble, says, drawGoose, before = null;
    dark = path(picture, whole, '#0d1420', { 'fill-rule': 'evenodd' });
    edge = svg(picture, 'circle', { fill: 'none', stroke: TALE, 'stroke-width': 7 });
    ring = svg(picture, 'circle', { fill: 'none', stroke: '#ffd23e', 'stroke-width': 7 });
    hint = svg(picture, 'g', {});
    spots = [0, 1].map(function () { return svg(hint, 'circle', { fill: 'rgba(140,90,52,.45)', stroke: TALE, 'stroke-width': 4, 'stroke-dasharray': '10 7' }); });
    label = svg(hint, 'text', { 'class': 'bear-label' });
    setText(label, 'He is here');
    number = svg(picture, 'text', { x: wide / 2, y: high / 2 + 50, 'class': 'bear-count' });
    drawGoose = makeGoose(picture);
    bubble = svg(picture, 'g', { 'class': 'bear-goose-says' });
    path(bubble, 'M28 218H232Q246 218 246 232V268Q246 282 232 282H128L108 302L104 282H28Q14 282 14 268V232Q14 218 28 218Z', TALE);
    says = svg(bubble, 'text', { x: 130, y: 260 });

    function aim(game) {
      var size = limit(1.25 * (game.head[2] + game.body[2]), 44, 290);
      return { x: (game.head[0] + game.body[0]) / 2, y: (game.head[1] + game.body[1]) / 2, size: size };
    }
    return function (view) {
      var game = view.game, target = aim(game), part = limit((view.time - COUNT) / SWEEP, 0, 1), isCounting = view.time < COUNT, isOver = part === 1;
      var clear = limit((view.time - COUNT - SWEEP) / 0.5, 0, 1), swing = 0.37 * wide * Math.sin(part * 2.5 * Math.PI) * (1 - part * part), x, y, size;
      if (before !== game) { before = game; garden.setAttribute('href', game.address || (game.address = examplePage.picture(game.view))); }
      showIf(scarf, view.isSecond && game.isSeen);
      if (view.isSecond) {
        size = game.head[2];
        x = game.head[0];
        y = game.head[1] + 0.92 * size;
        scarf.setAttribute('d', 'M' + (x - 0.72 * size) + ' ' + (y - 0.12 * size) + 'Q' + x + ' ' + (y + 0.3 * size) + ' ' + (x + 0.72 * size) + ' ' + (y - 0.12 * size) + 'M' + (x + 0.3 * size) + ' ' + (y + 0.1 * size) + 'l' + 0.2 * size + ' ' + 0.7 * size);
        scarf.setAttribute('stroke-width', 0.3 * size);
      }
      // A look that finds nobody ends somewhere else and does not betray the place.
      x = (game.isSeen ? target.x : wide * 0.62) + swing;
      y = (game.isSeen ? target.y : high * 0.5) * part + high * 0.55 * (1 - part);
      size = 105 + (game.isSeen ? target.size - 105 : 0) * part * part;
      dark.setAttribute('d', whole + (isCounting ? '' : 'M' + (x - size) + ' ' + y + 'a' + size + ' ' + size + ' 0 1 0 ' + 2 * size + ' 0a' + size + ' ' + size + ' 0 1 0 ' + -2 * size + ' 0Z'));
      dark.setAttribute('opacity', (0.93 * (1 - clear)).toFixed(3));
      showIf(dark, clear < 1);
      [edge, ring].forEach(function (e) { e.setAttribute('cx', x); e.setAttribute('cy', y); e.setAttribute('r', size); });
      showIf(edge, !isCounting && !isOver);
      showIf(ring, isOver && game.isSeen);
      showIf(hint, view.time >= SETTLED && !game.isSeen);
      [game.head, game.body].forEach(function (spot, n) { spots[n].setAttribute('cx', spot[0]); spots[n].setAttribute('cy', spot[1]); spots[n].setAttribute('r', spot[2]); });
      label.setAttribute('x', game.head[0]);
      label.setAttribute('y', Math.max(40, game.head[1] - game.head[2] - 16));
      showIf(number, isCounting);
      setText(number, 1 + Math.min(2, Math.floor(view.time / COUNT * 3)));
      drawGoose(view.clock, isCounting ? 'count' : !isOver ? 'look' : game.isSeen ? 'found' : 'puzzled', isCounting ? 0 : limit((x - wide / 2) / (0.3 * wide), -1, 1));
      showIf(bubble, isCounting || isOver);
      setText(says, isCounting ? 'I am coming!' : game.isSeen ? 'There you are!' : 'Where is he?');
    };
  }

  // ---- the page

  // A small drawing of a place for its button.
  function drawIcon(parent, place) {
    var icon = svg(parent, 'svg', { viewBox: '0 0 64 48', 'aria-hidden': 'true' });
    [function () { svg(icon, 'rect', { x: 4, y: 30, width: 56, height: 16, rx: 3, fill: '#72b34d' }); line(icon, 'M10 10V30M21 10V30M32 10V30M43 10V30M54 10V30', '#ede6d1', 7); },
      function () { path(icon, 'M18 22H46L43 46H21Z', '#cc6b42'); path(icon, 'M16 22Q18 6 32 6Q46 6 48 22Z', '#4d944a'); [[24, 16, '#fad14d'], [33, 11, '#f27390'], [41, 17, '#fff']].forEach(function (dot) { circle(icon, dot[0], dot[1], 2.6, dot[2]); }); },
      function () { path(icon, 'M28 22H36V47H28Z', '#80593d'); oval(icon, 32, 15, 23, 14, '#4a9452'); },
      function () { path(icon, 'M8 14L32 3L56 14V46H8Z', '#b24f45'); path(icon, 'M25 20H39V46H25Z', '#5c80d1', { stroke: '#ede6d1', 'stroke-width': 2 }); },
      function () { path(icon, 'M12 14H52V46H12Z', '#d4a66b'); path(icon, 'M29 14H35V46H29Z', '#f0d6ae'); },
      function () { path(icon, 'M8 46Q8 8 32 8Q56 8 56 46Z', '#5c80d1'); line(icon, 'M22 13Q17 28 18 46M42 13Q47 28 46 46M32 9V46', '#c5d3f2', 3); },
      function () { circle(icon, 17, 11, 7, FUR); circle(icon, 47, 11, 7, FUR); circle(icon, 32, 26, 20, FUR); oval(icon, 32, 35, 9, 7, TAN); oval(icon, 23, 22, 9, 8, '#c28b5c'); oval(icon, 41, 22, 9, 8, '#c28b5c'); }
    ][place]();
  }

  // What one game shows, in one or two sentences.
  function gameText(game, sure, isDark) {
    if (!game.isSeen) return (game.shows ? 'The goose misses the little bit of him that shows' : 'The goose cannot see him') + (sure >= 50 ? ', and he is right to feel hidden.' : ', but he thinks that it can.');
    if (sure < 50) return 'The goose sees him, and that is what he thinks, too.';
    return isDark ? 'It is dark for him, and he thinks that he is hidden. But the goose sees him.' : 'He thinks that he is hidden, but the goose sees him.';
  }

  // The first game of a place to show: of those in which the bear is about as sure as on average, the one that shows most of him.
  function typicalGame(place, bear) {
    var away = place.games.map(function (game) { return Math.abs(game[bear] - place[bear]); }), least = Math.min.apply(null, away), best = away.indexOf(least);
    place.games.forEach(function (game, n) { if (away[n] < least + 5 && game.shows > place.games[best].shows) best = n; });
    return best;
  }

  function show(root, data) {
    var isStill = examplePage.prefersStillness(), act = LAWN, place = OPEN_LAWN, age = 0, turns, isTold = false, hasChosen = false, time = 0, clock = 0;
    var bar, story, lesson, next, box, placeButtons, ageButtons, sure, verdict, verdictWords, panels, bearTitle, gooseRule, drawBear, drawSeeker, tests, testsTitle, rows, follows, wake;

    turns = data.ages.map(function (places) { return places.map(function (one, n) { return typicalGame(one, n === PAWS ? 'second' : 'sure'); }); });
    function isFree() { return act === CHOOSE || act === GROWN; }
    function game() { var games = data.ages[age][place].games; return games[turns[age][place] % games.length]; }
    function sureness() { return act === SECOND ? game().second : game().sure; }
    function placeName(n) { return age && PLACES[n].grownName || PLACES[n].name; }
    function play() {
      time = isStill ? SETTLED : 0;
      draw();
    }
    function choosePlace(n) {
      if (n === place) turns[age][place]++;
      place = n;
      hasChosen = true;
      play();
    }
    function chooseAge(n) {
      if (n === age) turns[age][place]++;
      age = n;
      play();
    }
    function leadOn() {
      act++;
      isTold = hasChosen = false;
      place = [OPEN_LAWN, BOX, PAWS, PAWS, PAWS, BOX][act];
      age = act === GROWN ? 1 : 0;
      if (act === SECOND) turns[0][PAWS] = typicalGame(data.ages[0][PAWS], 'second');
      if (act === CHOOSE) draw(); else play();
      if (matchMedia('(max-width: 820px)').matches) (isFree() ? bar : story).scrollIntoView();
    }

    function startText() {
      if (act === LAWN) return 'He stands on the open lawn, and the goose counts to three. Does he think that he is hidden?';
      if (act === IN_BOX) return 'The same bear under a box. It is dark there.';
      if (act === FOOLED) return 'No box this time. He stands on the open lawn and holds his paws over his eyes. He never practised that.';
      if (act === SECOND) return 'The second bear wears a blue scarf. In about ' + Math.round(100 * data.pawsTried) + ' of 100 practice games he also held his paws over his eyes.';
      if (act === GROWN && !hasChosen) return 'The first bear has grown up. He is ' + data.grown + ' times as tall and did not practise again. Only his face fits into the box.';
      return 'Does he judge right here?';
    }
    function resultText() {
      var now = game(), text = gameText(now, sureness(), PLACES[place].cover !== '');
      if (act === CHOOSE && !hasChosen) return 'Choose a place for him. Where does he judge right? Press the same place again for another garden.';
      if (act === LAWN && now.isSeen && now.sure < 50) return 'It is bright, and he sees the garden. He thinks that the goose can see him, and he is right.';
      if (act === IN_BOX && !now.isSeen && now.sure >= 75) return 'It is dark under the box. He is sure that he is hidden, and he is right.';
      if (act === FOOLED && data.reason && now.isSeen && now.sure >= 60) return 'It is dark again, and he is sure again. But the goose sees him! ' + data.reason + ' He never practised with his paws.';
      if (act === SECOND) return now.second < 50 ? 'It is dark, but he thinks that the goose sees him, and he is right. He had practised this, and each time he was told that the goose saw him.' : 'It is dark, and here his paws fool him, too, although he had practised this.';
      if (act === GROWN && data.grownLesson && now.isSeen && now.sure >= 60 && (place === BOX || place === BLANKET)) return data.grownLesson;
      return text;
    }

    function draw() {
      var now = game(), averages = data.ages[age][place], isAnswered = time >= 1.2, isOver = time >= COUNT + SWEEP, isRight = now.isSeen === sureness() < 50, isSecond = act === SECOND;
      isTold = isTold || time >= SETTLED && (act !== CHOOSE || hasChosen);
      bar.hidden = !isFree();
      ageButtons[0].parentNode.hidden = act !== GROWN;
      placeButtons.forEach(function (button, n) { setText(button.lastChild, placeName(n)); });
      examplePage.press(placeButtons, place);
      examplePage.press(ageButtons, age);
      setText(lesson, isOver ? resultText() : startText());
      next.classList.toggle('bear-waits', !isTold);
      next.disabled = !isTold;
      next.hidden = act === GROWN;
      setText(next, NEXT[act]);
      setText(bearTitle, act < SECOND ? 'What the bear sees' : isSecond ? 'What the second bear sees' : 'What the first bear sees');
      setText(gooseRule, isFree() ? 'At the same moment. Press a place again for another garden.' : 'At the same moment.');
      drawBear({ game: now, sure: sureness(), place: place, isGrown: age === 1, time: time, clock: clock, isAnswered: isAnswered, isSecond: isSecond });
      drawSeeker({ game: now, time: time, clock: clock, isSecond: isSecond });
      setText(sure, isAnswered ? percentText(sureness()) : '…');
      setText(verdict, isOver ? (now.isSeen ? 'Seen!' : 'Hidden!') : '…');
      verdict.className = isOver ? (now.isSeen ? 'seen' : 'hidden') : '';
      setText(verdictWords, isOver ? (isRight ? 'He is right.' : 'He is wrong.') : 'Does the goose see him?');
      tests.hidden = act === LAWN && !isTold;
      setText(testsTitle, data.tests + ' test games: ' + placeName(place).toLowerCase());
      rows[0](averages.sure, act < SECOND ? 'How sure the bear is' : 'How sure the first bear is');
      rows[1](averages.second, 'How sure the second bear is', act < SECOND);
      rows[2](averages.hidden, 'How often he is really hidden');
      follows.hidden = act < SECOND || isSecond && !isTold;
      wake();
    }
    function makeRow(parent, colour) {
      var row = html(parent, 'div', 'bear-row'), name = html(row, 'span'), bar, value;
      row.style.setProperty('--own', colour);
      bar = html(html(row, 'div'), 'i');
      value = html(row, 'b');
      return function (percent, words, isHidden) { row.hidden = !!isHidden; setText(name, words); bar.style.width = percent + '%'; setText(value, percent.toFixed(1) + ' %'); };
    }

    examplePage.heading(root, data.title, data.problem, 'A small neural network judges for him. In ' + data.games.toLocaleString('en-US') + ' practice games he was told each time whether the goose saw him. Now he judges right in ' + Math.round(data.right) + ' of 100 new games.');
    story = html(root, 'div', 'bear-story');
    lesson = examplePage.lesson(story);
    next = html(story, 'button', 'page-next page-next-fixed');
    next.onclick = leadOn;
    bar = html(root, 'div', 'page-bar bear-bar');
    placeButtons = examplePage.buttons(html(bar, 'div', 'bear-places'), 'Hide him', PLACES.map(function () { return ''; }), choosePlace);
    placeButtons.forEach(function (button, n) { drawIcon(button, n); html(button, 'span'); });
    ageButtons = examplePage.buttons(bar, 'He is', ['a cub', 'grown up'], chooseAge);

    box = html(root, 'div', 'bear-score');
    panels = html(box, 'div');
    sure = html(panels, 'b');
    html(panels, 'span', '', 'sure that he is hidden');
    panels = html(box, 'div');
    verdict = html(panels, 'b');
    verdictWords = html(panels, 'span');

    panels = html(root, 'div', 'page-panels bear-panels');
    box = examplePage.panel(panels, 'var(--orange)', '', 'From this gray picture alone he judges.');
    bearTitle = box.querySelector('h2');
    drawBear = makeBearScene(box, data.sight);
    box = examplePage.panel(panels, 'var(--line)', 'What the goose sees', '');
    gooseRule = box.querySelector('p');
    drawSeeker = makeSeekerScene(box, data);

    panels = html(root, 'div', 'page-panels bear-more');
    tests = examplePage.panel(panels, 'var(--line)', '', 'Averages. A bear judges well when his bar is about as long as the last one.');
    testsTitle = tests.querySelector('h2');
    rows = [makeRow(tests, 'var(--orange)'), makeRow(tests, 'var(--blue)'), makeRow(tests, 'var(--green)')];
    follows = examplePage.panel(panels, 'var(--green)', 'What follows', '');
    follows.querySelector('p').remove();
    html(follows, 'p', 'bear-follows', data.conclusion);

    wake = examplePage.frameLoop(function () { return !isStill || time < SETTLED; }, function (seconds) { time += seconds; clock += seconds; draw(); });
    play();
  }

  return { show: show };
}());
