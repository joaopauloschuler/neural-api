// Shows bugs on tree bark, which the visitor or a bird hunts: bugView.show(element, data) is the only entry.
// data is what bugpage.pas writes. Places are pixels of its sheet of bark, which stands upright; a wide page lays it on its side.
var bugView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var PECKS = 9, SECONDS = 20;                              // the bird has as many pecks, and no clock
  var BIRD_PECK = 0.95, BEAK_DOWN = 0.7;                    // seconds from peck to peck; the part of them before the beak hits
  var AFTER = 1.6, NEXT_AFTER = 4, WATCH_AFTER = 7;         // seconds: movement after the end; the next round of a bird; until a bird begins
  var ON_BUG = 70, FINGER = 24;                             // a tap this near to a bug's middle gets it: pixels of the bark; of the screen
  var YOU = 0, BLUE = 1, GREEN = 2;                         // who hunts
  var BIRDS = { 1: { name: 'The blue bird', body: '#3d7fc9', tail: '#2c5f9e', edge: '#244f86' }, 2: { name: 'The green bird', body: '#35a56f', tail: '#217a50', edge: '#175c3b' } };
  var STEP = { ArrowLeft: [-40, 0], ArrowRight: [40, 0], ArrowUp: [0, -40], ArrowDown: [0, 40] };

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function pecksText(number) { return number + (number === 1 ? ' peck' : ' pecks'); }
  function found(marks) { return marks.filter(function (mark) { return mark.got >= 0; }).length; }

  // A bird whose beak is at 0, 0: the blue one has a graduate's hat, the green one a yellow crest.
  // Returns draw(place, flap): flap from -1 to 1 moves the wing, null folds it.
  function makeBird(parent, who) {
    var look = BIRDS[who], bird = svg(parent, 'g', {}), wing;
    svg(bird, 'path', { d: 'M150 -112L262 -196L276 -168L172 -72Z', fill: look.tail });
    svg(bird, 'path', { d: 'M96 -52L92 -8M118 -50L122 -8', stroke: '#33383d', 'stroke-width': 6, 'stroke-linecap': 'round' });
    svg(bird, 'ellipse', { cx: 112, cy: -84, rx: 74, ry: 43, transform: 'rotate(-32 112 -84)', fill: '#e8edf2' });
    svg(bird, 'path', { d: 'M52 -74Q70 -116 108 -96L84 -58Z', fill: '#2a3036' });
    svg(bird, 'path', { d: 'M40 -78Q70 -140 118 -124Q92 -106 84 -72Z', fill: look.body });
    svg(bird, 'circle', { cx: 54, cy: -52, r: 31, fill: '#f4f6f8' });
    svg(bird, 'path', { d: 'M26 -64Q44 -92 84 -64Q62 -70 26 -64Z', fill: look.body });
    svg(bird, 'path', { d: 'M0 0L26 -36L38 -26Z', fill: '#33383d' });
    svg(bird, 'circle', { cx: 46, cy: -56, r: 5, fill: '#14171a' });
    if (who === GREEN) svg(bird, 'path', { d: 'M34 -74L18 -112L44 -94L48 -132L64 -96L86 -124L82 -72Q58 -90 34 -74Z', fill: '#f6c445', stroke: '#8a6410', 'stroke-width': 3 });
    else {
      svg(bird, 'path', { d: 'M30 -92L78 -92L78 -68Q54 -80 30 -68Z', fill: '#14171a' });
      svg(bird, 'path', { d: 'M54 -118L112 -98L54 -78L-4 -98Z', fill: '#23282d', stroke: '#e8edf2', 'stroke-width': 3 });
      svg(bird, 'path', { d: 'M54 -98L6 -92L4 -66', fill: 'none', stroke: '#f6c445', 'stroke-width': 6, 'stroke-linecap': 'round' });
    }
    wing = svg(bird, 'path', { d: 'M0 0Q60 -46 136 -34Q92 24 14 26Z', fill: look.body, stroke: look.edge, 'stroke-width': 4 });
    return function (place, flap) {
      bird.setAttribute('visibility', place ? 'visible' : 'hidden');
      if (!place) return;
      bird.setAttribute('transform', 'translate(' + place[0].toFixed(1) + ' ' + place[1].toFixed(1) + ') scale(' + (place[2] ? '-1 1' : '1 1') + ')');
      wing.setAttribute('transform', 'translate(88 -98) rotate(' + (flap === null ? -14 : -40 + 62 * flap).toFixed(1) + ')');
    };
  }

  // The bark with the bugs of one scene, and above it what does not turn with the bark: rings, crosshair, bird.
  function makeTree(parent, data, bark) {
    var tree = {}, picture = svg(parent, 'svg', { tabindex: 0, role: 'application',
      'aria-label': 'Tree bark with nine bugs. Tap a bug, or move the crosshair with the arrow keys and peck with the space bar.' });
    var world = svg(picture, 'g', {}), signs, aim, bugs = [], isWide;
    svg(world, 'image', { href: bark, width: data.width, height: data.height });
    var bugLayer = svg(world, 'g', {});
    signs = svg(picture, 'g', {});
    aim = svg(picture, 'path', { 'class': 'bug-aim', d: 'M-46 0H-16M16 0H46M0 -46V-16M0 16V46', visibility: 'hidden' });
    tree.picture = picture;
    var birds = [BLUE, GREEN].map(function (who) { return makeBird(picture, who); });
    tree.drawBird = function (who, bird) { birds.forEach(function (draw, n) { draw(n === who - BLUE && bird ? bird.at : null, bird && bird.flap); }); };

    tree.layOut = function () {
      isWide = window.innerWidth > 820;
      tree.width = isWide ? data.height : data.width;
      tree.height = isWide ? data.width : data.height;
      picture.setAttribute('viewBox', '0 0 ' + tree.width + ' ' + tree.height);
      world.setAttribute('transform', isWide ? 'translate(' + data.height + ' 0) rotate(90)' : '');
    };
    // From the bark to the picture, and back.
    tree.shown = function (x, y) { return isWide ? [data.height - y, x] : [x, y]; };
    tree.onBark = function (place) { return isWide ? [place[1], data.height - place[0]] : place; };
    tree.placeOf = function (event) {
      var point = new DOMPoint(event.clientX, event.clientY).matrixTransform(picture.getScreenCTM().inverse());
      return [point.x, point.y];
    };
    tree.unitsPerPixel = function () { return tree.width / picture.getBoundingClientRect().width; };
    tree.settle = function (scene) {
      bugLayer.textContent = '';
      bugs = scene.bugs.map(function (bug) {
        return svg(bugLayer, 'image', { href: bug.address, x: -data.box, y: -data.box, width: 2 * data.box, height: 2 * data.box });
      });
      signs.textContent = '';
      tree.signs = {};
    };
    // A found bug wriggles and flies off; missed bugs wriggle at the end.
    tree.drawBug = function (n, bug, since, isMissed) {
      var fly = since === null || isMissed ? 0 : limit((since - 0.25) / 1.1, 0, 1), shakes = since !== null && since < AFTER;
      var turn = shakes ? 13 * Math.sin(since * 34) * (isMissed ? 1 - since / AFTER : 1) : 0;
      var up = tree.onBark([0, -900 * fly * fly]), zero = tree.onBark([0, 0]);
      bugs[n].setAttribute('transform', 'translate(' + (bug.x + up[0] - zero[0]) + ' ' + (bug.y + up[1] - zero[1]) + ') rotate(' + turn.toFixed(1) + ') scale(' + (1 + 1.1 * fly).toFixed(3) + ')');
      bugs[n].setAttribute('opacity', 1 - fly * fly);
    };
    // Adds a ring or a cross once; key names it.
    tree.sign = function (key, kind, x, y) {
      var place = tree.shown(x, y), sign = tree.signs[key];
      if (!sign) sign = tree.signs[key] = svg(signs, 'path', { 'class': kind, d: kind === 'bug-bare' ? 'M-18 -18L18 18M18 -18L-18 18' : 'M-84 0A84 84 0 0 1 84 0A84 84 0 0 1 -84 0' });
      sign.setAttribute('transform', 'translate(' + place + ')');
    };
    tree.drawAim = function (place) {
      aim.setAttribute('visibility', place ? 'visible' : 'hidden');
      if (place) aim.setAttribute('transform', 'translate(' + place + ')');
    };
    return tree;
  }

  // The head of a bird, or an eye for the visitor, in the place of a card's dot.
  function drawFace(card, who) {
    var face = svg(card.querySelector('i'), 'svg', { viewBox: '-24 -140 150 150', 'aria-hidden': 'true' });
    if (who !== YOU) { makeBird(face, who)([0, 0], null); return; }
    svg(face, 'path', { d: 'M-8 -65Q51 -140 110 -65Q51 10 -8 -65Z', fill: '#f4f6f8' });
    svg(face, 'circle', { cx: 51, cy: -65, r: 25, fill: '#e76624' });
    svg(face, 'circle', { cx: 51, cy: -65, r: 11, fill: '#14171a' });
  }

  // One family as a row of portraits, all on the same piece of bark.
  function drawFamily(parent, family, bark, data) {
    var row = html(parent, 'div', 'bug-row'), x = data.width / 2, y = data.height / 2;
    family.forEach(function (bug) {
      var cell = html(row, 'div'), picture = svg(cell, 'svg', { viewBox: [x - 78, y - 78, 156, 156].join(' '), role: 'img', 'aria-label': 'The bug of generation ' + bug.generation });
      svg(picture, 'image', { href: bark, width: data.width, height: data.height });
      svg(picture, 'image', { href: examplePage.picture(bug.picture), x: x - data.box, y: y - data.box, width: 2 * data.box, height: 2 * data.box });
      html(cell, 'span', '', bug.generation);
    });
  }

  function show(root, data) {
    var rounds = data.rounds, last = rounds.length - 1, lastRound = rounds[last], bark = examplePage.picture(data.bark);
    var hasFamilies = data.families[0].length > 1;             // not after a run of one generation: nobody has eaten yet
    var round = 0, copy = 0, hunter = YOU, clock = 0, ended = null, idle = 0, hasTouched = false, marks = [], aim = null, scores;
    var game, bar, generationButtons, left, right, title, count, note, time, box, tree, message, next, cards, lesson, families;

    function scene() { return rounds[round].scenes[copy]; }
    function isWaiting() { return hunter === YOU && !hasTouched; }      // the clock starts with the first tap
    function isWatching() { return hunter !== YOU && !hasTouched; }     // nobody has touched the page: the bird goes on by itself
    function isOver() { return ended !== null && clock - ended >= AFTER && !comesNext(); }
    function comesNext() { return isWatching() && round < last; }
    // A visitor who hunts again gets another picture; a bird gets the one that is there, so that both can be compared.
    function begin(newRound, newHunter) {
      if (newRound === round && newHunter === YOU) copy = (copy + 1) % rounds[round].scenes.length;
      round = newRound;
      hunter = newHunter;
      marks = [];
      clock = idle = 0;
      ended = aim = null;
      scores = null;
      tree.settle(scene());
    }
    // A phone may show only a part of the tree: the visitor must see all of it while the clock runs.
    function showTree() {
      var box = tree.picture.getBoundingClientRect();
      if (box.top < 0 || box.bottom > window.innerHeight) left.scrollIntoView();
    }
    function peck(x, y, got) {
      marks.push({ x: x, y: y, got: got, at: clock });
      if (marks.length === PECKS) end();
    }
    function end() {
      ended = clock;
      if (hunter === YOU) scene().yours = found(marks);
      if (round === last) families.hidden = !hasFamilies;           // not before the visitor has seen the last bugs
      scores = [scene().yours].concat(scene().pecks.map(function (pecks) { return pecks.filter(function (one) { return one[2] >= 0; }).length; }));
    }
    function tap(place) {
      var spot, reach = Math.max(ON_BUG, FINGER * tree.unitsPerPixel()), near = -1, distance;
      if (!game.isPlaying()) return;
      if (hunter !== YOU) { choose(round, YOU); return; }
      if (ended !== null) return;
      if (isWaiting()) showTree();
      hasTouched = true;
      spot = tree.onBark(place);
      scene().bugs.forEach(function (bug, n) {
        distance = Math.hypot(bug.x - spot[0], bug.y - spot[1]);
        if (distance <= reach) { reach = distance; near = n; }
      });
      if (!marks.some(function (mark) { return near >= 0 && mark.got === near; })) peck(spot[0], spot[1], near);
      game.draw();
    }
    function advance(seconds) {
      var pecks;
      if (isWaiting()) {
        idle += seconds;
        if (idle > WATCH_AFTER) begin(0, BLUE);
        return;
      }
      clock += seconds;
      if (ended !== null) {
        if (comesNext() && clock - ended > NEXT_AFTER) begin(round + 1, hunter);
      } else if (hunter === YOU) {
        if (clock >= SECONDS) { clock = SECONDS; end(); }
      } else {
        pecks = scene().pecks[hunter - BLUE];
        while (ended === null && clock >= (marks.length + BEAK_DOWN) * BIRD_PECK) peck.apply(null, pecks[marks.length]);
      }
    }
    // The beak flies from peck to peck, stays there for a moment, and leaves at the end.
    function birdPlace() {
      var n = Math.floor(clock / BIRD_PECK), part = clock / BIRD_PECK - n, pecks = scene().pecks[hunter - BLUE], away = [tree.width + 300, -200], from, to, way;
      function place(i) { return i < 0 || i >= PECKS ? away : tree.shown(pecks[i][0], pecks[i][1]); }
      if (n > PECKS) return null;
      from = place(n - 1);
      to = place(n);
      way = limit((part - 0.12) / (BEAK_DOWN - 0.12), 0, 1);
      way = way * way * (3 - 2 * way);
      return { at: [from[0] + (to[0] - from[0]) * way, from[1] + (to[1] - from[1]) * way - 60 * Math.sin(Math.PI * way), (n < PECKS ? to : from)[0] > tree.width - 290],
        flap: way > 0 && way < 1 ? Math.sin(clock * 38) : null };
    }
    function drawTree() {
      var bird = hunter === YOU ? null : birdPlace();
      scene().bugs.forEach(function (bug, n) {
        var mark = marks.filter(function (one) { return one.got === n; })[0], isMissed = !mark && ended !== null;
        tree.drawBug(n, bug, mark ? clock - mark.at : isMissed ? clock - ended : null, isMissed);
        if (mark) tree.sign('bug' + n, 'bug-got', bug.x, bug.y);
        if (isMissed) tree.sign('bug' + n, 'bug-missed', bug.x, bug.y);
      });
      marks.forEach(function (mark, n) { if (mark.got < 0) tree.sign('peck' + n, 'bug-bare', mark.x, mark.y); });
      tree.drawBird(hunter, bird);
      tree.drawAim(ended === null && aim);
    }
    // Empty after a hunt: the big button for the next step is there.
    function messageText() {
      if (ended !== null) return comesNext() ? 'Generation ' + rounds[round + 1].generation + ' comes next. Tap the bark to hunt yourself.' : '';
      if (isWaiting()) return 'Nine bugs sit here. ' + (game.isPlaying() ? 'Tap' : 'Press Play and tap') + ' them: ' + PECKS + ' pecks, ' + SECONDS + ' seconds from your first tap.';
      if (!game.isPlaying()) return 'Press Play to go on.';
      if (hunter !== YOU) return BIRDS[hunter].name + ' hunts. Tap the bark to hunt yourself.';
      return 'Tap the bugs you see. Bare bark costs a peck.';
    }
    function lessonText() {
      var isOverNow = ended !== null, text;
      if (round === 0) {
        text = isOverNow && last === 0 ? '' : isOverNow ? 'Now the green bird eats the ' + data.eaten + ' that it sees best. The other ' + (data.alive - data.eaten) + ' live on and have young, which look like their parents, with small changes by chance.'
          : data.alive + ' bugs live in each generation; nine of them are shown. These first ones have random colours.';
      } else if (!isOverNow) text = 'The green bird has eaten ' + data.eaten + ' bugs in each generation before this one. These bugs come from the ones that it left.';
      else if (scores[GREEN] > scores[BLUE]) text = 'The blue bird found ' + scores[BLUE] + ': it knows only the bugs of generation 1. The green bird found ' + scores[GREEN] + ': it went on learning.';
      else text = 'Here the green bird found no more than the blue bird, although it went on learning.';
      return isOverNow && round === last ? (text && text + '\n\n') + data.lesson : text;
    }
    function draw() {
      var hits = found(marks), used = ended === null ? clock : ended;
      drawTree();
      setText(title, 'Generation ' + rounds[round].generation);
      setText(count, hits + ' of ' + scene().bugs.length);
      if (ended !== null) setText(note, hits < scene().bugs.length ? scene().bugs.length - hits + ' got away (dashed rings)' : 'none got away');
      else setText(note, (hunter === YOU ? Math.ceil(SECONDS - used) + ' s, ' : '') + pecksText(PECKS - marks.length) + ' left');
      time.parentNode.style.visibility = hunter === YOU ? '' : 'hidden';
      time.style.width = 100 * (1 - used / SECONDS) + '%';
      setText(message, messageText());
      message.hidden = !messageText();
      next.hidden = !message.hidden || (round === last && !hasFamilies);
      setText(next, round < last ? 'Next: generation ' + rounds[round + 1].generation + ' →' : 'What if chance picks who is eaten? ↓');
      box.classList.toggle('is-covered', !game.isPlaying() && hunter === YOU && !isWaiting() && ended === null);
      cards.results.forEach(function (result, n) { setText(result, scores && scores[n] !== undefined ? scores[n] + ' of 9' : '–'); });
      examplePage.press(cards.buttons, hunter);
      examplePage.press(generationButtons, round);
      setText(lesson, lessonText());
    }
    function choose(newRound, newHunter) {
      hasTouched = true;
      begin(newRound, newHunter);
      showTree();
      game.draw();
    }

    examplePage.heading(root, data.title, data.problem, data.story + (last > 0 ? ' Can you find the last ones?' : ''));
    game = examplePage.endlessPlayer(root, { advance: advance, draw: draw, isOver: isOver, restart: function () { begin(isWatching() ? 0 : round, hunter); } });
    bar = root.querySelector('.page-bar');
    generationButtons = examplePage.buttons(bar, 'Generation', rounds.map(function (one) { return String(one.generation); }), function (n) { choose(n, hunter); });

    game.panels.classList.add('bug-scene');
    left = examplePage.panel(game.panels, 'var(--orange)', '', '');
    left.textContent = '';
    var head = html(left, 'div', 'bug-head'), words = html(head, 'div'), counter;
    title = html(words, 'h2');
    message = html(words, 'p');
    next = html(words, 'button');
    counter = html(head, 'div', 'bug-count');
    count = html(counter, 'b');
    note = html(counter, 'span');
    time = html(html(left, 'div', 'bug-time'), 'i');
    box = html(left, 'div', 'bug-tree');
    tree = makeTree(box, data, bark);
    next.onclick = function () {
      if (round === last) { families.scrollIntoView({ behavior: examplePage.prefersStillness() ? 'auto' : 'smooth' }); return; }
      choose(round + 1, hunter);
      game.play();
      tree.picture.focus({ preventScroll: true });
    };

    right = examplePage.panel(game.panels, 'var(--blue)', 'Who finds more?', 'Bugs found in this picture. Press a bird (a neural network) to see it hunt.');
    cards = examplePage.cards(right, 'Who hunts', [
      { name: 'You', rule: 'With your own eyes.', colour: 'var(--orange)' },
      { name: BIRDS[BLUE].name, rule: 'Eats none. Stopped learning after generation 1.', colour: 'var(--blue)' },
      { name: BIRDS[GREEN].name, rule: 'Eats the bugs, and goes on learning.', colour: 'var(--green)' }
    ], function (choice) { choose(round, choice); });
    cards.buttons.forEach(drawFace);
    lesson = examplePage.lesson(right);

    families = html(root, 'div', 'page-panels bug-families');
    families.hidden = true;
    [['var(--green)', 'The green bird picks who is eaten', 'One bug of generation ' + data.families[0][data.families[0].length - 1].generation + ' and its ancestors. In generation ' + lastRound.generation + ' the blue bird finds ' + lastRound.foundByBlue.toFixed(1) + ' of 9 on average.'],
      ['var(--soft)', 'Chance picks who is eaten', 'The same small changes, but the ' + data.eaten + ' are drawn by lot. ' + data.control]].forEach(function (one, n) {
      drawFamily(examplePage.panel(families, one[0], one[1], one[2]), data.families[n], bark, data);
    });
    examplePage.reference(root, ['The same has been tried with real birds: blue jays hunted digital moths on a screen, and the moths became harder to find. A. B. Bond and A. C. Kamil (2002), ',
      ['Visual predators select for crypticity and polymorphism in virtual prey', 'https://doi.org/10.1038/415609a'], ', Nature 415.']);

    rounds.forEach(function (one) { one.scenes.forEach(function (each) { each.bugs.forEach(function (bug) { bug.address = examplePage.picture(bug.picture); }); }); });
    tree.picture.onclick = function (event) { aim = null; tap(tree.placeOf(event)); };
    tree.picture.onkeydown = function (event) {
      var step = STEP[event.key];
      if (step) {
        aim = aim || [tree.width / 2, tree.height / 2];
        aim = [limit(aim[0] + step[0], 0, tree.width), limit(aim[1] + step[1], 0, tree.height)];
      } else if ((event.key === ' ' || event.key === 'Enter') && !event.repeat) {
        if (aim || hunter !== YOU) tap(aim); else aim = [tree.width / 2, tree.height / 2];
      } else return;
      event.preventDefault();
      game.draw();
    };
    window.addEventListener('resize', function () { tree.layOut(); aim = null; game.draw(); });
    tree.layOut();
    begin(0, YOU);
    game.draw();
  }

  return { show: show };
}());
