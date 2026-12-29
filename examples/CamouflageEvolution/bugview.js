// Shows bugs on tree bark, which the visitor or a bird hunts: bugView.show(element, data) is the only entry.
// data is what bugpage.pas writes. Places are pixels of its sheet of bark, which stands upright; a wide page lays it on its side.
var bugView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var PECKS = 9, SECONDS = 20;                              // the bird has as many pecks, and no clock
  var BIRD_PECK = 0.95, BEAK_DOWN = 0.7;                    // seconds from peck to peck; the part of them before the beak hits
  var AFTER = 1.6, NEXT_AFTER = 4, WATCH_AFTER = 7;         // seconds: movement after the end; the next round of a bird; until a bird begins
  var ON_BUG = 70, FINGER = 24;                             // a tap this near to a bug's middle gets it: pixels of the bark; of the screen
  var YOU = 0, FIRST = 1, BIRD = 2;
  var STEP = { ArrowLeft: [-40, 0], ArrowRight: [40, 0], ArrowUp: [0, -40], ArrowDown: [0, 40] };

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function pecksText(number) { return number + (number === 1 ? ' peck' : ' pecks'); }
  function found(marks) { return marks.filter(function (mark) { return mark.got >= 0; }).length; }

  // A bird whose beak is at 0, 0. Returns draw(place, flap): flap from -1 to 1 moves the wing, null folds it.
  function makeBird(parent) {
    var bird = svg(parent, 'g', {}), wing;
    svg(bird, 'path', { d: 'M150 -112L262 -196L276 -168L172 -72Z', fill: '#2c5f9e' });
    svg(bird, 'path', { d: 'M96 -52L92 -8M118 -50L122 -8', stroke: '#33383d', 'stroke-width': 6, 'stroke-linecap': 'round' });
    svg(bird, 'ellipse', { cx: 112, cy: -84, rx: 74, ry: 43, transform: 'rotate(-32 112 -84)', fill: '#e8edf2' });
    svg(bird, 'path', { d: 'M52 -74Q70 -116 108 -96L84 -58Z', fill: '#2a3036' });
    svg(bird, 'path', { d: 'M40 -78Q70 -140 118 -124Q92 -106 84 -72Z', fill: '#3d7fc9' });
    svg(bird, 'circle', { cx: 54, cy: -52, r: 31, fill: '#f4f6f8' });
    svg(bird, 'path', { d: 'M26 -64Q44 -92 84 -64Q62 -70 26 -64Z', fill: '#3d7fc9' });
    svg(bird, 'path', { d: 'M0 0L26 -36L38 -26Z', fill: '#33383d' });
    svg(bird, 'circle', { cx: 46, cy: -56, r: 5, fill: '#14171a' });
    wing = svg(bird, 'path', { d: 'M0 0Q60 -46 136 -34Q92 24 14 26Z', fill: '#3d7fc9', stroke: '#244f86', 'stroke-width': 4 });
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
    tree.drawBird = makeBird(picture);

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
    var round = 0, copy = 0, hunter = YOU, clock = 0, ended = null, idle = 0, hasTouched = false, marks = [], aim = null, scores;
    var game, bar, generationButtons, left, right, title, count, note, time, box, tree, message, next, cards, lesson, families;

    function scene() { return rounds[round].scenes[copy]; }
    function isWaiting() { return hunter === YOU && !hasTouched; }      // the clock starts with the first tap
    function isWatching() { return hunter !== YOU && !hasTouched; }     // nobody has touched the page: the bird goes on by itself
    function isOver() { return ended !== null && clock - ended >= AFTER && !(isWatching() && round < last); }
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
        if (idle > WATCH_AFTER) begin(0, FIRST);
        return;
      }
      clock += seconds;
      if (ended !== null) {
        if (isWatching() && round < last && clock - ended > NEXT_AFTER) begin(round + 1, hunter);
      } else if (hunter === YOU) {
        if (clock >= SECONDS) { clock = SECONDS; end(); }
      } else {
        pecks = scene().pecks[hunter - FIRST];
        while (ended === null && clock >= (marks.length + BEAK_DOWN) * BIRD_PECK) peck.apply(null, pecks[marks.length]);
      }
    }
    // The beak flies from peck to peck, stays there for a moment, and leaves at the end.
    function birdPlace() {
      var n = Math.floor(clock / BIRD_PECK), part = clock / BIRD_PECK - n, pecks = scene().pecks[hunter - FIRST], away = [tree.width + 300, -200], from, to, way;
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
      tree.drawBird(bird && bird.at, bird && bird.flap);
      tree.drawAim(ended === null && aim);
    }
    function messageText() {
      if (!game.isPlaying()) return 'Press Play';
      if (isWaiting()) return 'Tap a bug to start the clock';
      if (hunter !== YOU && ended === null) return 'A bird hunts. Tap the bark to take over.';
      if (ended === null) return 'Tap the bugs you see. Bare bark costs a peck.';
      if (round < last && !isWatching()) return '';                      // the button Next is there
      return found(marks) === scene().bugs.length ? 'All of them found.' : 'Dashed rings: the bugs that got away.';
    }
    function lessonText() {
      var isHarder = lastRound.foundByFirst <= rounds[0].foundByFirst - 1 && lastRound.foundByFirst <= data.foundByLuck - 1;
      if (round === 0) return 'These bugs have random colours. The bird eats ' + data.eaten + ' of ' + data.alive + ', the ones it is surest of. The others have young, which differ a little by chance.';
      if (isHarder) return 'Nobody designed this camouflage. Being eaten did: only the bugs that the bird was less sure of had young.';
      return 'In this run the bugs have not become much harder to find' + (round < last ? ' by the end.' : '.') + ' Each generation has only small changes by chance to choose from.';
    }
    function draw() {
      var hits = found(marks), used = ended === null ? clock : ended;
      drawTree();
      setText(title, 'Generation ' + rounds[round].generation);
      setText(count, hits + ' of ' + scene().bugs.length);
      if (ended !== null) setText(note, hits < scene().bugs.length ? scene().bugs.length - hits + ' got away' : 'none got away');
      else setText(note, (hunter === YOU ? Math.ceil(SECONDS - used) + ' s, ' : '') + pecksText(PECKS - marks.length) + ' left');
      time.parentNode.style.visibility = hunter === YOU ? '' : 'hidden';
      time.style.width = 100 * (1 - used / SECONDS) + '%';
      setText(message, messageText());
      message.hidden = !messageText();
      next.hidden = message.hidden === false;
      if (round < last) setText(next, 'Next: generation ' + rounds[round + 1].generation + ' →');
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

    examplePage.heading(root, 'Camouflage that nobody designed', 'You are the bird. Nine bugs sit on this bark: tap the ones you see. You have ' + PECKS + ' pecks and ' + SECONDS + ' seconds.');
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
    next.onclick = function () { choose(round + 1, hunter); tree.picture.focus({ preventScroll: true }); };

    right = examplePage.panel(game.panels, 'var(--blue)', 'Who finds more?', 'Bugs found in this picture. The birds are neural networks and must peck a little closer to a bug than you.');
    cards = examplePage.cards(right, 'Who hunts', [
      { name: 'You', rule: 'With your own eyes.', colour: 'var(--orange)' },
      { name: 'A bird that learned once', rule: 'It has only seen generation 1.', colour: 'var(--blue)' },
      { name: 'The bird that eats them', rule: 'It practises in every generation.', colour: 'var(--green)' }
    ], function (choice) { choose(round, choice); });
    lesson = examplePage.lesson(right);

    families = html(root, 'div', 'page-panels bug-families');
    [['var(--orange)', 'One family, if the bird picks who is eaten', lastRound.generation, lastRound.foundByFirst], ['var(--blue)', 'One family, if chance picks who is eaten', data.families[1][data.families[1].length - 1].generation, data.foundByLuck]].forEach(function (one, n) {
      drawFamily(examplePage.panel(families, one[0], one[1], 'From parent to child. In generation ' + one[2] + ' the bird that learned once found ' + one[3].toFixed(1) + ' of 9 on average.'), data.families[n], bark, data);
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
