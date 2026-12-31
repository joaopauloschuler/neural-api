// Shows signs that go from child to child: signsView.show(element, data) is the only entry.
// data is what IteratedLearning.lpr writes: two recorded chains (the first players and the children after them), with the card that a partner picks for each of the 25 possible signs.
var signsView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var WHO = ['pig', 'bear', 'fish', 'snail'], WHAT = ['sleeps', 'dances', 'flies', 'cycles'], CARDS = 16;       // card = 4 * who + what
  var SLEEPS = 0, DANCES = 1, FLIES = 2;
  var COLOURS = ['#3f8ff0', '#1fae7a', '#ffd23f', '#f2602b', '#b765e8'], HEIGHTS = ['down', 'low', 'level', 'high', 'up'], ANGLES = [-66, -33, 0, 33, 66];
  var RESTING = -90, DARK = '#26303c', WHITE = '#fffaf0', WOOD = '#8a5a35';

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function mix(a, b, part) { return a + (b - a) * part; }
  function smooth(part) { part = limit(part, 0, 1); return part * part * (3 - 2 * part); }
  function sentence(card) { return WHO[card >> 2] + ' ' + WHAT[card % 4]; }
  function isSame(sign, other) { return sign[0] === other[0] && sign[1] === other[1]; }
  function range(count) { return Array.from({ length: count }, function (nothing, n) { return n; }); }

  // ---- signs and rules. A language is a list of 16 signs, a sign is the height of each glove, 0 to 4.

  function readLanguage(digits) { return range(CARDS).map(function (card) { return [+digits[2 * card], +digits[2 * card + 1]]; }); }

  // Every way to give four animals, or four actions, places of their own.
  function placings(places) {
    var all = [];
    (function add(chosen) {
      if (chosen.length === 4) all.push(chosen);
      else range(places).forEach(function (place) { if (chosen.indexOf(place) < 0) add(chosen.concat(place)); });
    }([]));
    return all;
  }

  // A rule: one glove tells who, the other one what. A card is guessable if the rules that most of the other signs follow, of all or only of
  // the visible cards, give its own sign. whoArm: the glove that tells who if all 16 signs follow one rule, or -1.
  function findRules(language, all, visible) {
    var isVisible = range(CARDS).map(function (card) { return !visible || visible.indexOf(card) >= 0; });
    var most = new Array(CARDS).fill(-1), guessable = new Array(CARDS).fill(false), whoArm = -1, follows = [];
    [0, 1].forEach(function (arm) {
      all.forEach(function (who) {
        all.forEach(function (what) {
          var count = 0, followers = 0, card, others;
          for (card = 0; card < CARDS; card++) {
            follows[card] = language[card][arm] === who[card >> 2] && language[card][1 - arm] === what[card % 4];
            if (follows[card]) followers++;
            if (follows[card] && isVisible[card]) count++;
          }
          if (followers === CARDS) whoArm = arm;
          for (card = 0; card < CARDS; card++) {
            others = follows[card] && isVisible[card] ? count - 1 : count;
            if (others > most[card]) { most[card] = others; guessable[card] = follows[card]; }
            else if (others === most[card] && !follows[card]) guessable[card] = false;
          }
        });
      });
    });
    return { guessable: guessable, count: guessable.filter(Boolean).length, whoArm: whoArm };
  }

  function readChain(record, places) {
    var all = placings(places), languages = record.signs.map(readLanguage);
    return {
      languages: languages,
      // Which cards the signs that child g has seen give away, or null for the first players.
      givenAway: languages.map(function (nothing, g) { return g ? findRules(languages[g - 1], all, range(CARDS).filter(function (card) { return record.seen[g - 1][card] === '1'; })).guessable : null; }),
      rules: languages.map(function (language) { return findRules(language, all); }),
      // Number g is child g; there is no child 0.
      learned: [null].concat(record.learned.map(readLanguage)),
      seen: [null].concat(record.seen.map(function (flags) { return range(CARDS).filter(function (card) { return flags[card] === '1'; }); })),
      isGuessable: function (generation, card, visible) { return findRules(languages[generation], all, visible).guessable[card]; },
      picked: function (generation, sign) { return record.meanings[generation][sign[0] * places + sign[1]]; }
    };
  }

  // ---- drawing

  function move(e, x, y, more) { e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function reveal(e, isVisible) { e.setAttribute('visibility', isVisible ? 'inherit' : 'hidden'); }
  function group(parent) { return svg(parent, 'g', {}); }
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function box(parent, x, y, width, height, fill, round) { return svg(parent, 'rect', { x: x, y: y, width: width, height: height, fill: fill, rx: round || 0 }); }
  function oval(parent, x, y, rx, ry, fill) { return svg(parent, 'ellipse', { cx: x, cy: y, rx: rx, ry: ry, fill: fill }); }
  function words(parent, x, y, fill, text) {
    var e = svg(parent, 'text', { x: x, y: y, fill: fill });
    setText(e, text || '');
    return e;
  }

  // The animals, about 70 wide, around the point 0, 0.
  var ANIMALS = [
    { limb: '#e58aa0', eyes: [[-9, -15], [9, -15]], draw: function (g) {
      oval(g, 0, 12, 29, 23, '#f5a3b5');
      path(g, 'M-23 -20L-25 -40L-7 -30ZM23 -20L25 -40L7 -30Z', '#e58aa0');
      oval(g, 0, -11, 26, 22, '#f9b4c4');
      oval(g, 0, -4, 11, 8, '#e58aa0');
      oval(g, -4, -4, 2, 3.2, '#8f3f55');
      oval(g, 4, -4, 2, 3.2, '#8f3f55');
    } },
    { limb: '#6f4426', eyes: [[-10, -16], [10, -16]], draw: function (g) {
      oval(g, -20, -30, 10, 10, '#6f4426');
      oval(g, 20, -30, 10, 10, '#6f4426');
      oval(g, 0, 13, 28, 23, '#8a5730');
      oval(g, 0, 16, 16, 15, '#c9996b');
      oval(g, 0, -12, 27, 23, '#8a5730');
      oval(g, 0, -5, 12, 9, '#dcb38a');
      oval(g, 0, -9, 5, 3.6, '#2b1a12');
    } },
    { limb: '#d9571c', eyes: [[17, -6]], draw: function (g) {
      path(g, 'M-24 0Q-42 -26 -46 -20Q-40 0 -46 20Q-42 26 -24 0Z', '#d9571c');
      path(g, 'M-14 -18Q0 -40 16 -18Z', '#d9571c');
      oval(g, 2, 0, 33, 23, '#ff8a2b');
      path(g, 'M-8 -22Q0 0 -8 22L0 23Q8 0 0 -23Z', '#fff');
      line(g, 'M26 9Q30 9 32 5', '#8f3412', 2.5);
    } },
    { limb: '#a9b04c', eyes: [[21, -35], [37, -33]], draw: function (g) {
      line(g, 'M27 -10L21 -33M29 -10L37 -31', '#c3cb63', 5);
      path(g, 'M-42 27Q-30 14 0 14Q14 12 16 -4Q18 -18 30 -18Q42 -16 40 0Q36 27 20 27Z', '#c3cb63');
      oval(g, -8, -1, 27, 25, '#a4512f');
      line(g, 'M-8 0q4 -6 9 0q2 10 -9 11q-14 -1 -14 -13q2 -15 17 -15q18 2 18 18', '#e0a06a', 4);
      line(g, 'M31 -4Q35 -1 38 -5', '#6d7327', 2.5);
    } }
  ];
  function drawAnimal(parent, who, isAsleep) {
    ANIMALS[who].draw(parent);
    ANIMALS[who].eyes.forEach(function (at) {
      if (isAsleep) line(parent, 'M' + (at[0] - 5) + ' ' + at[1] + 'q5 5 10 0', DARK, 2.6);
      else { oval(parent, at[0], at[1], 5.6, 6.4, '#fff'); oval(parent, at[0] + 1, at[1], 3, 3.8, DARK); }
    });
  }
  function note(parent) {
    line(parent, 'M0 0V-17L11 -20V-4', '#ffe27a', 3);
    oval(parent, -4, 0, 5, 4, '#ffe27a');
    oval(parent, 7, -4, 5, 4, '#ffe27a');
    return parent;
  }

  // A card, 120 x 100 around 0, 0, of an animal that does something; who is -1 for the action alone. Returns a function that moves it.
  function drawCard(parent, who, what) {
    var animal, moving = [];
    box(parent, -60, -50, 120, 100, ['#2d3f78', '#6d2f7d', '#5db7ee', '#86c96d'][what], 10);
    function addAnimal(x, y, size) {
      animal = group(parent);
      move(animal, x, y, ' scale(' + size + ')');
      if (who >= 0) drawAnimal(animal, who, what === SLEEPS);
    }
    if (what === SLEEPS) {
      box(parent, -40, -43, 80, 84, '#8a5a35', 10);
      box(parent, -33, -30, 66, 38, '#fff', 10);
      addAnimal(0, -4, 0.82);
      box(parent, -42, 8, 84, 36, '#e2574c', 8);
      box(parent, -42, 8, 84, 9, '#fff', 4);
      moving = [0, 1, 2].map(function () { return words(parent, 0, 0, '#ffe27a', 'z'); });
      return function (clock) {
        moving.forEach(function (letter, n) {
          var part = (clock * 0.3 + n / 3) % 1;
          move(letter, 38 + 8 * Math.sin(part * 7), -6 - 34 * part);
          letter.setAttribute('opacity', (Math.min(1, 4 * (1 - part), 6 * part)).toFixed(2));
        });
      };
    }
    if (what === DANCES) {
      path(parent, 'M-40 -50L-62 50H-8ZM40 -50L62 50H8Z', 'rgba(255,226,122,.28)');
      box(parent, -60, 34, 120, 16, '#4a1d57', 8);
      addAnimal(0, 4, 0.8);
      moving = [-46, 42].map(function (x) { return { x: x, note: note(group(parent)) }; });
      animal = [animal, line(animal, '', who < 0 ? 'none' : ANIMALS[who].limb, 8)];
      return function (clock) {
        var beat = Math.sin(clock * 6), up = -16 - 12 * beat, down = -16 + 12 * beat;
        move(animal[0], 5 * beat, 4 - 6 * Math.abs(beat), ' rotate(' + (13 * beat).toFixed(1) + ') scale(.8)');
        animal[1].setAttribute('d', 'M-24 8L-42 ' + up.toFixed(1) + 'M24 8L42 ' + down.toFixed(1));
        moving.forEach(function (one, n) { move(one.note, one.x, -14 + 7 * Math.sin(clock * 3 + 2 * n), who < 0 ? ' scale(1.5)' : ''); });
      };
    }
    if (what === FLIES) {
      moving = [[0, 28], [75, -34]].map(function (at) {
        var cloud = group(parent);
        oval(cloud, 0, 0, 17, 7, '#fff');
        oval(cloud, 4, -5, 9, 7, '#fff');
        return { cloud: cloud, start: at[0], y: at[1] };
      });
      animal = group(parent);
      var flapping = [-1, 1].map(function () { return path(animal, 'M12 6Q22 -34 58 -34Q60 -14 48 -8Q50 2 38 4Q36 14 12 14Z', '#fff', { stroke: '#a9c7da', 'stroke-width': 2 }); });
      var rider = group(animal);
      move(rider, 0, 0, ' scale(.78)');
      if (who >= 0) drawAnimal(rider, who, false);
      return function (clock) {
        move(animal, 0, 4 + 5 * Math.sin(clock * 2.5));
        flapping.forEach(function (wing, side) { wing.setAttribute('transform', 'scale(' + (side ? 1 : -1) + ' ' + (0.55 + 0.6 * Math.sin(clock * 9)).toFixed(3) + ')'); });
        moving.forEach(function (one) { move(one.cloud, 42 - (one.start + clock * 22) % 84, one.y); });
      };
    }
    box(parent, -60, 40, 120, 10, '#5c6670', 5);
    addAnimal(-2, -10, 0.74);
    moving = [-26, 26].map(function (x) {
      var wheel = group(parent);
      svg(wheel, 'circle', { r: 14, fill: 'none', stroke: DARK, 'stroke-width': 4 });
      line(wheel, 'M-12 0H12M0 -12V12', '#dfe6ea', 1.6);
      return { wheel: wheel, x: x };
    });
    line(parent, 'M-26 27L-12 11H16L26 27M-12 11L0 27L16 11M0 27H-26M16 11L20 2L11 -1', '#d6262f', 4);
    return function (clock) {
      moving.forEach(function (one) { move(one.wheel, one.x, 27, ' rotate(' + (clock * 200 % 360).toFixed(1) + ')'); });
    };
  }

  // One card out of the sixteen at a time. The returned function shows a card, or none for -1.
  function makeCards(parent) {
    var made = {};
    return function (card, clock) {
      if (card >= 0 && !made[card]) {
        made[card] = { all: group(parent) };
        made[card].animate = drawCard(made[card].all, card >> 2, card % 4);
      }
      Object.keys(made).forEach(function (key) { reveal(made[key].all, +key === card); });
      if (card >= 0) made[card].animate(clock);
    };
  }

  // Two arms with gloves. shoulders: x to each side and y. The returned function moves them towards a sign; null lets an arm hang.
  function makeArms(parent, shoulders, length, thickness, size, sleeve) {
    var angles = [RESTING, RESTING], arms = [0, 1].map(function () { return line(parent, '', sleeve, thickness); });
    var gloves = [0, 1].map(function (side) {
      var glove = group(parent), sign = side ? 1 : -1;
      return [oval(glove, 0.55 * size * -sign, -0.5 * size, 0.42 * size, 0.6 * size, WHITE), oval(glove, 0, 0, size, size, WHITE)].map(function (part) {
        part.setAttribute('stroke', DARK);
        part.setAttribute('stroke-width', size / 9);
        return part;
      });
    });
    return function (sign, ease) {
      [0, 1].forEach(function (side) {
        var place = sign[side], x, y, turn;
        angles[side] = mix(angles[side], place === null ? RESTING : ANGLES[place], ease);
        turn = angles[side] * Math.PI / 180;
        x = (side ? 1 : -1) * (shoulders[0] + length * Math.cos(turn));
        y = shoulders[1] - length * Math.sin(turn);
        arms[side].setAttribute('d', 'M' + (side ? 1 : -1) * shoulders[0] + ' ' + shoulders[1] + 'L' + x.toFixed(1) + ' ' + y.toFixed(1));
        move(gloves[side][0].parentNode, x, y);
        gloves[side].forEach(function (part) { part.setAttribute('fill', place === null ? WHITE : COLOURS[place]); });
      });
    };
  }

  // A small figure that shows a sign, about 76 x 76.
  function makeSmallSign(parent) {
    var figure = group(parent);
    path(figure, 'M-7 -5H7L9 20H-9Z', '#e9eef2', { stroke: DARK, 'stroke-width': 1.5 });
    svg(figure, 'circle', { cy: -14, r: 8, fill: '#e9eef2', stroke: DARK, 'stroke-width': 1.5 });
    return makeArms(figure, [6, -1], 25, 5, 9.5, '#e9eef2');
  }

  // ---- the people

  var SKINS = ['#f3cba8', '#8a5638', '#e2ab80', '#5f3b28', '#f8d9c2'], SHIRTS = ['#4f6f9f', '#a84f6a', '#4d8370', '#8a6bb0', '#b5793a', '#5b6b7a'], HAIRS = ['#3a2a20', '#d9a441', '#1d1a1e', '#a4452a', '#7a5236'];
  var HAIRSTYLES = [
    function (g, hair) { oval(g, 0, -37, 12, 11, hair); },
    function (g, hair) { [[-26, -12], [26, -12], [-30, 6], [30, 6], [-15, -27], [15, -27]].forEach(function (at) { oval(g, at[0], at[1], 13, 13, hair); }); },
    function (g, hair) { path(g, 'M-30 2Q-34 -36 0 -36Q34 -36 30 2Z', hair); },
    function (g, hair) { oval(g, -37, 8, 10, 20, hair); oval(g, 37, 8, 10, 20, hair); }
  ];

  // Somebody with the feet at 0, 0, about 200 high. YOU is the visitor. The returned function draws a view:
  // x, y, size, sign, ease, step (0 stands still), clock, isTeacher, isGlad.
  function makePerson(parent, number, isYou) {
    var all = group(parent), legs = [0, 1].map(function () { return line(all, '', '#3a4656', 17); }), shoes = [0, 1].map(function () { return oval(all, 0, 0, 14, 7, DARK); });
    var skin = SKINS[number * 2 % SKINS.length], shirt = isYou ? '#1f6fd0' : SHIRTS[number % SHIRTS.length], hair = HAIRS[number * 3 % HAIRS.length], head, cap, eyes, mouth, arms;
    path(all, 'M-29 -56Q-34 -128 -16 -134H16Q34 -128 29 -56Q0 -50 -29 -56Z', shirt);
    if (isYou) words(all, 0, -84, '#fff', 'YOU').setAttribute('style', 'font-size:18px');
    else { line(all, 'M0 -126V-60', 'rgba(255,255,255,.55)', 2.5); [-110, -92, -74].forEach(function (y) { oval(all, 6, y, 2.6, 2.6, '#ffe27a'); }); }
    head = group(all);
    HAIRSTYLES[number % 4](head, hair);
    oval(head, 0, 0, 29, 30, skin);
    path(head, 'M-29 -4Q-32 -34 0 -34Q32 -34 29 -4Q18 -20 0 -19Q-18 -20 -29 -4Z', hair);
    eyes = group(head);
    [-10, 10].forEach(function (x) { oval(eyes, x, 0, 3.6, 4.6, DARK); });
    mouth = line(head, '', '#8c3b34', 3);
    cap = group(head);
    path(cap, 'M-29 -17Q-36 -42 0 -44Q36 -42 29 -17Z', '#c22f35');
    path(cap, 'M-31 -20Q0 -30 31 -20L34 -11Q0 -20 -34 -11Z', DARK);
    oval(cap, 0, -31, 5, 5, '#ffd23f');
    arms = makeArms(all, [25, -120], 86, 16, 19, shirt);
    return function (view) {
      reveal(all, !!view);
      if (!view) return;
      var swing = view.step ? 15 * Math.sin(view.clock * 11) : 0, hop = view.isGlad ? 14 * Math.abs(Math.sin(view.clock * 6)) : 0;
      move(all, view.x, view.y - hop, ' scale(' + view.size.toFixed(3) + ')');
      legs.forEach(function (leg, side) {
        var x = (side ? 13 : -13), foot = x + (side ? swing : -swing);
        leg.setAttribute('d', 'M' + x + ' -58L' + foot.toFixed(1) + ' -8');
        move(shoes[side], foot, -5);
      });
      move(head, 0, -160 + 1.2 * Math.sin(view.clock * 2 + number));
      eyes.setAttribute('transform', 'scale(1 ' + ((view.clock * 0.3 + number * 0.37) % 1 < 0.03 ? 0.1 : 1) + ')');
      mouth.setAttribute('d', view.isGlad ? 'M-10 11Q0 23 10 11Z' : 'M-7 13Q0 18 7 13');
      reveal(cap, view.isTeacher);
      arms(view.sign, view.ease);
    };
  }

  // ---- the classroom

  var TEACHER = 160, LEARNER = 600, FLOOR = 402, GROWN = 1.2, SMALL = 0.92, OUTSIDE = 940, GONE = -170;

  // A speech bubble 112 x 88 around its middle, for a text, a sign or a card.
  function makeBubble(parent) {
    var all = group(parent), text, sign, signBox, cardBox, card;
    path(all, 'M-10 40L4 60L16 40Z', WHITE);
    box(all, -62, -44, 124, 88, WHITE, 16);
    text = words(all, 0, 14, DARK);
    signBox = group(all);
    sign = makeSmallSign(signBox);
    cardBox = group(all);
    cardBox.setAttribute('transform', 'scale(.8)');
    card = makeCards(cardBox);
    return function (view, clock) {
      reveal(all, !!view);
      if (!view) return;
      move(all, view.x, view.y);
      setText(text, view.text || '');
      text.setAttribute('fill', view.colour || DARK);
      text.setAttribute('style', 'font-size:' + (view.text && view.text.length < 3 ? 60 : 24) + 'px');
      text.setAttribute('y', view.text && view.text.length < 3 ? 22 : 9);
      reveal(signBox, !!view.sign);
      if (view.sign) sign(view.sign, 1);
      card(view.card === undefined ? -1 : view.card, clock);
    };
  }

  // choose(arm, place) is called when the visitor picks a place for a glove.
  function makeClassroom(parent, choose) {
    var picture = svg(parent, 'svg', { viewBox: '0 0 760 416', 'class': 'signs-scene' }), n, people, paper, card, chalk, made = {}, bubbles, places, dots;
    box(picture, 0, 0, 760, 430, '#f1dfbf');
    for (n = 0; n < 760; n += 76) box(picture, n, 0, 38, 340, '#f5e6ca');
    box(picture, 0, 340, 760, 90, '#b98a5a');
    box(picture, 0, 334, 760, 10, '#9a6d42');
    path(picture, 'M0 372H760M0 402H760M120 344L70 430M300 344L280 430M460 344L480 430M640 344L690 430', 'none', { stroke: '#a67848', 'stroke-width': 2 });
    box(picture, 270, 8, 220, 208, WOOD, 8);
    box(picture, 278, 16, 204, 192, '#2c5545', 4);
    box(picture, 288, 212, 184, 9, '#a9713f', 3);
    n = group(picture);
    move(n, 380, 94, ' scale(1.5)');
    paper = box(n, -62, -52, 124, 104, '#fff', 11);
    card = makeCards(n);
    chalk = words(picture, 380, 199, '#fff');
    people = group(picture);
    bubbles = [makeBubble(picture), makeBubble(picture)];

    // The places for the gloves of the visitor. Each one is as large as its part of the circle.
    places = group(picture);
    move(places, LEARNER, FLOOR, ' scale(' + GROWN + ')');
    dots = [0, 1].map(function (arm) {
      return ANGLES.map(function (angle, place) {
        var side = arm ? 1 : -1, all = svg(places, 'g', { 'class': 'signs-place', role: 'button', tabindex: 0, 'aria-label': (arm ? 'Right' : 'Left') + ' glove ' + HEIGHTS[place] }), dot;
        function at(radius, turn) { return (side * (25 + radius * Math.cos(turn * Math.PI / 180))).toFixed(1) + ' ' + (-120 - radius * Math.sin(turn * Math.PI / 180)).toFixed(1); }
        path(all, 'M' + at(25, angle - 16.5) + 'L' + at(112, angle - 16.5) + 'L' + at(112, angle + 16.5) + 'L' + at(25, angle + 16.5) + 'Z', '');
        dot = svg(all, 'circle', { cx: at(86, angle).split(' ')[0], cy: at(86, angle).split(' ')[1], r: 17, fill: COLOURS[place], 'fill-opacity': 0.75, stroke: DARK, 'stroke-width': 3 });
        all.addEventListener('click', function () { choose(arm, place); });
        all.addEventListener('keydown', function (event) { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); choose(arm, place); } });
        return dot;
      });
    });

    // view: people { number or 'you': view of makePerson }, card, chalk, bubbles [two], asks (the pose of the visitor so far, or null), clock.
    return function (view) {
      Object.keys(view.people).forEach(function (key) { if (!made[key]) made[key] = makePerson(people, key === 'you' ? 6 : key === 'partner' ? 9 : +key, key === 'you'); });
      Object.keys(made).forEach(function (key) { made[key](view.people[key]); });
      reveal(paper, view.card >= 0);
      card(view.card, view.clock);
      setText(chalk, view.chalk);
      bubbles.forEach(function (bubble, side) { bubble(view.bubbles[side], view.clock); });
      places.setAttribute('display', view.asks ? 'inline' : 'none');
      if (view.asks) dots.forEach(function (group, arm) { group.forEach(function (dot, place) { dot.setAttribute('visibility', view.asks[arm] === place ? 'hidden' : 'inherit'); }); });
    };
  }

  // ---- the table of the sixteen signs

  function makeTable(parent) {
    var WIDE = 92, TALL = 82, LEFT = 64, TOP = 62, picture = svg(parent, 'svg', { viewBox: '0 0 434 392', 'class': 'signs-grid', role: 'img', 'aria-label': 'The signs of the sixteen cards' }), cells;
    WHAT.forEach(function (name, what) {
      var head = group(picture);
      move(head, LEFT + WIDE * (what + 0.5), 20, ' scale(.38)');
      drawCard(head, -1, what)(0.7);
      words(picture, LEFT + WIDE * (what + 0.5), 56, '', name);
    });
    WHO.forEach(function (name, who) {
      var head = group(picture);
      move(head, 29, TOP + TALL * (who + 0.5) - 8, ' scale(.6)');
      drawAnimal(head, who, false);
      words(picture, 29, TOP + TALL * (who + 0.5) + 31, '', name);
    });
    cells = range(CARDS).map(function (card) {
      var cell = group(picture), inside, halves, cover;
      move(cell, LEFT + WIDE * (card % 4 + 0.5), TOP + TALL * ((card >> 2) + 0.5));
      box(cell, -44, -39, 88, 78, '#39424c', 8);
      inside = group(cell);
      halves = [path(inside, 'M0 -39H-36Q-44 -39 -44 -31V31Q-44 39 -36 39H0Z', ''), path(inside, 'M0 -39H36Q44 -39 44 -31V31Q44 39 36 39H0Z', '')];
      cover = words(cell, 0, 14, '', '?');
      cover.setAttribute('class', 'signs-unknown');
      return { inside: inside, halves: halves, sign: makeSmallSign(inside), cover: cover, frame: svg(cell, 'rect', { x: -44, y: -39, width: 88, height: 78, rx: 8, fill: 'none', 'stroke-width': 5 }) };
    });
    // guessable: the bright cards; hidden: the covered ones; asked: the card with a white frame, or -1; clues: those with a yellow one.
    return function (language, guessable, hidden, asked, clues, ease) {
      cells.forEach(function (cell, card) {
        cell.sign(language[card], ease);
        cell.halves.forEach(function (half, arm) { half.setAttribute('fill', COLOURS[language[card][arm]]); half.setAttribute('fill-opacity', guessable[card] ? 0.62 : 0.12); });
        cell.inside.setAttribute('opacity', guessable[card] ? 1 : 0.7);
        reveal(cell.inside, !hidden[card]);
        reveal(cell.cover, hidden[card]);
        cell.frame.setAttribute('stroke', card === asked ? '#fff' : clues.indexOf(card) >= 0 ? '#ffd23e' : 'none');
      });
    };
  }

  // ---- the page

  // The story: the visitor guesses a sign of the first players, watches twenty children, guesses the same sign again, watches children who see
  // everything, and then has all results and does what he likes.
  var FIRST_GUESS = 0, FILM = 1, SECOND_GUESS = 2, ALL_FILM = 3, RESULTS = 4, GAPS = 0, ALL = 1;

  function show(root, data) {
    var chains = data.conditions.map(function (record) { return readChain(record, data.places); }), LAST = chains[0].languages.length - 1;
    var FIRST_PAIR = 4.5, FIRST_CHILD = 11, OTHER_CHILD = 2.4;
    var ends = range(LAST + 1).map(function (generation) { return FIRST_PAIR + (generation ? FIRST_CHILD + OTHER_CHILD * (generation - 1) : 0); });
    var act = FIRST_GUESS, chosen = GAPS, time = 0, clock = 0, ease = 1, quiz = null, score = { right: 0, asked: 0 }, scoredFor = '', story = storyQuestion();
    var player, bar, left, right, number, guess, top, news, next, film, slider, sliderText, legend, results, which, choices, drawClassroom, drawTable, keepMoving;

    function isOver() { return time >= ends[LAST]; }
    function chain() { return chains[chosen]; }
    // The film ends with the question of the story, so the asked sign is covered then.
    function isAskedNext(card) { return act === FILM && isOver() && !quiz && card === story.card; }
    function clues(card) { return [0, card & 12, card % 4]; }

    // The sign that the visitor guesses twice, with ten open signs, three of them in the corner of the table that shows the rule. It is one that
    // the open signs do not give away before the children came, but do afterwards; if there is none, it is the example of the first lines.
    function storyQuestion() {
      var questions = [data.example].concat(range(CARDS)).filter(function (card) { return card >> 2 && card % 4; }).map(function (card) {
        var others = range(CARDS).filter(function (other) { return other !== card && clues(card).indexOf(other) < 0; });
        return { card: card, visible: clues(card).concat(others.filter(function (other, n) { return n % 5 !== 1 && n % 5 !== 3; })) };
      });
      return questions.filter(function (one) { return !chains[GAPS].isGuessable(0, one.card, one.visible) && chains[GAPS].isGuessable(LAST, one.card, one.visible); })[0] || questions[0];
    }

    // Which generation is on stage, and since when. known: the generation whose signs the table shows.
    function moment() {
      var generation = 0, since, length, lessons;
      while (time > ends[generation]) generation++;
      since = time - (generation ? ends[generation - 1] : 0);
      length = generation === 0 ? FIRST_PAIR : generation === 1 ? FIRST_CHILD : OTHER_CHILD;
      lessons = generation === 0 ? length - 0.6 : generation === 1 ? length - 1.1 : length - 0.5;
      return { generation: generation, since: since, lessons: lessons, passed: smooth((since - lessons) / (length - lessons)), known: generation && since < lessons ? generation - 1 : generation };
    }
    function unseen(generation) { return range(CARDS).filter(function (card) { return chain().seen[generation].indexOf(card) < 0; }); }
    // The cards that child number generation signs like its teacher, right after its lessons.
    function sameAsTeacher(generation, cards) {
      return cards.filter(function (card) { return isSame(chain().learned[generation][card], chain().languages[generation - 1][card]); });
    }

    // What teacher and child do now: the card, whether the child was shown it, and how far they are with it (seconds).
    function lessonNow(now) {
      var seen = chain().seen[now.generation], guessed = unseen(now.generation), cards, slot;
      if (now.generation > 1) {
        cards = guessed.length ? guessed : seen;
        return { card: cards[now.generation * 5 % cards.length], isShown: !guessed.length, since: 1.6 * now.since };
      }
      cards = [seen[1], seen[Math.floor(seen.length / 2)], guessed.length ? guessed[guessed.length >> 1] : seen[seen.length - 1]];
      slot = Math.min(2, Math.floor(now.since / 2));
      return { card: cards[slot], isShown: slot < 2 || !guessed.length, since: (now.since - 2 * slot) * 0.8 };
    }

    function person(x, size, sign, more) {
      return Object.assign({ x: x, y: FLOOR, size: size, sign: sign || [null, null], ease: ease, clock: clock, step: 0, isTeacher: size === GROWN, isGlad: false }, more);
    }

    function firstPairView(now) {
      var turn = Math.min(2, Math.floor(now.since / 1.3)), card = [1, 7, 12][turn], sign = chain().languages[0][card], part = now.since - 1.3 * turn;
      if (now.since >= now.lessons) return { people: { 0: person(TEACHER, GROWN), partner: person(mix(LEARNER, OUTSIDE, now.passed), GROWN, null, { step: 1, isTeacher: false }) }, card: -1, chalk: '', bubbles: [] };
      return { people: { 0: person(TEACHER, GROWN, sign), partner: person(LEARNER, GROWN, null, { isTeacher: false }) }, card: card, chalk: sentence(card),
        bubbles: [null, part > 0.5 ? { x: LEARNER, y: 62, card: chain().picked(0, sign) } : null] };
    }

    function childView(now) {
      var lesson = lessonNow(now), people = {}, teacher = now.generation - 1, old = chain().languages[teacher][lesson.card], own = chain().learned[now.generation][lesson.card];
      var isPassing = now.since >= now.lessons, isLate = lesson.since > 1.5, arrival = smooth(now.since / 0.4), hasSigned = lesson.since > 0.7, isSameSign = isSame(old, own), child = null;
      if (isPassing) {
        people[teacher] = person(mix(TEACHER, GONE, now.passed), GROWN, null, { step: 1 });
        people[now.generation] = person(mix(LEARNER, TEACHER, now.passed), mix(SMALL, GROWN, now.passed), null, { step: now.passed < 1, isTeacher: now.passed > 0.6 });
        return { people: people, card: -1, chalk: '', bubbles: [] };
      }
      people[teacher] = person(TEACHER, GROWN, lesson.isShown ? old : null);
      people[now.generation] = person(mix(OUTSIDE, LEARNER, arrival), SMALL, hasSigned ? own : null, { step: arrival < 1, isGlad: !lesson.isShown && isLate && isSameSign });
      if (!lesson.isShown && arrival === 1) child = !hasSigned ? { text: '?' } : isLate ? { text: isSameSign ? '✓' : '✗', colour: isSameSign ? '#12805a' : '#c22f35' } : null;
      return { people: people, card: lesson.card, chalk: lesson.isShown ? 'shown' : 'never shown',
        bubbles: [!lesson.isShown && isLate ? { x: TEACHER, y: 62, sign: old } : null, child && Object.assign({ x: LEARNER, y: 118 }, child)] };
    }

    // The card of the visitor, or while he only watches the end one card after the other.
    function askedCard() {
      var card = quiz ? quiz.card : Math.floor(clock / 1.8) * 5 % CARDS;
      return isAskedNext(card) ? 0 : card;
    }
    function quizView(now) {
      var people = {}, bubbles = [];
      people[now.known] = person(TEACHER, GROWN, !quiz || quiz.isDone ? chain().languages[now.known][askedCard()] : null);
      people.you = person(LEARNER, GROWN, quiz ? quiz.sign : null, { isTeacher: false, isGlad: !!quiz && quiz.isRight });
      if (!quiz) bubbles = [null, { x: LEARNER, y: 62, text: 'My turn?' }];
      else if (quiz.isRight) bubbles = [null, { x: LEARNER, y: 62, text: '✓', colour: '#12805a' }];
      else if (quiz.isDone && !quiz.isSkipped) bubbles = [null, { x: LEARNER, y: 62, card: quiz.picked }];
      return { people: people, card: askedCard(), chalk: sentence(askedCard()), bubbles: bubbles, asks: quiz && !quiz.isDone ? quiz.sign : null };
    }

    // ---- the words

    function count(amount) { return amount || 'none'; }
    function childText(now) {
      var generation = now.generation, guessed = unseen(generation), same = sameAsTeacher(generation, guessed.length ? guessed : range(CARDS)), wrong = guessed.length - same.length, text;
      if (!guessed.length) return 'Child ' + generation + ' is shown all 16 signs' + (same.length === CARDS ? ' and copies every one.' : ' and copies ' + same.length + ' of them right.') + ' It has nothing to guess.';
      if (generation === 1 && now.since < 4) return 'Child 1 is a new neural network. It is shown ' + chain().seen[1].length + ' of the 16 signs and learns them by heart.';
      if (generation === 1 && now.since < 5.6) return 'Nobody shows it how "' + sentence(lessonNow(now).card) + '" is signed. It has to guess!';
      text = 'Child ' + generation + ' had to guess ' + guessed.length + ' signs: ' + count(same.length) + ' right, ' + count(wrong) + ' wrong. ';
      if (same.length > wrong && same.every(function (card) { return chain().givenAway[generation][card]; })) return text + 'The signs that it saw gave the right ones away. A sign that is guessed right can stay.';
      return text + (wrong ? 'A wrong guess may replace the old sign, and then the next child may learn it.' : 'The old signs can stay.');
    }
    function firstPairText() {
      var signs = chain().languages[0], understood = range(CARDS).filter(function (card) { return chain().picked(0, signs[card]) === card; }).length, rule = chain().rules[0].count;
      return 'Two players made up these signs in a game: one makes a sign, the other picks the card. The picked card was right for ' + understood + ' of 16 signs.' + (rule < 8 ? ' But most signs follow no rule.' : '');
    }
    // What the two gloves say, with the card as the example.
    function ruleText(card) {
      var known = moment().known, who = chain().rules[known].whoArm, sign = chain().languages[known][card];
      return 'The ' + (who ? 'right' : 'left') + ' glove tells the animal (' + WHO[card >> 2] + ': ' + HEIGHTS[sign[who]] + '), and the ' + (who ? 'left' : 'right') + ' glove tells what it does (' + WHAT[card % 4] + ': ' + HEIGHTS[sign[1 - who]] + ').';
    }
    // Whether one glove tells who and the other one what, for this card and its three clues.
    function fitsClues(card) {
      var language = chain().languages[moment().known], corner = clues(card).map(function (clue) { return language[clue]; }), sign = language[card];
      return [0, 1].some(function (who) {
        return corner[0][who] === corner[2][who] && corner[1][who] === sign[who] && corner[0][1 - who] === corner[1][1 - who] && corner[2][1 - who] === sign[1 - who];
      });
    }
    function hasRule() { return chain().rules[moment().known].whoArm >= 0; }
    function questionText() {
      var card = quiz.card, seen = clues(card).map(function (clue) { return '"' + sentence(clue) + '"'; });
      if (act === FIRST_GUESS) return 'You are the child. You have seen ' + seen[0] + ', ' + seen[1] + ', ' + seen[2] + ' and seven more signs. How is "' + sentence(card) + '" signed? Click a height for each glove!';
      if (act === SECOND_GUESS) return 'Child ' + LAST + ' is your teacher now. You have seen the same ten signs, as it makes them. How is "' + sentence(card) + '" signed?';
      return 'You have seen ten signs, but not "' + sentence(card) + '". How is it signed? Click a height for each glove!';
    }
    function answerText() {
      var text = quiz.isSkipped ? 'The teacher shows the sign. ' : quiz.isRight ? quiz.isGuessable ? 'Right! ' : 'Right, but that was luck! ' :
        quiz.picked === quiz.card ? 'Not the same sign, but it would be understood. ' : 'Not right: your sign would be taken for "' + sentence(quiz.picked) + '". ';
      if (act === FIRST_GUESS && !quiz.isGuessable) return text + 'Nobody could know this sign: those that you saw do not give it away. If a child guesses wrong, the next child may learn the wrong sign.';
      if (!quiz.isGuessable) text += 'The signs that you saw do not give it away.';
      else text += (quiz.isRight ? 'You never saw this sign, but the others gave it away. ' : 'The others give it away. ') + (hasRule() ? ruleText(quiz.card) : 'Look along its row and down its column.') + (hasRule() && act === SECOND_GUESS ? ' Nobody taught the children that.' : '');
      return text + (score.asked > 1 ? ' Your score: ' + score.right + ' of ' + score.asked + '.' : '');
    }
    function endText() {
      var easy = chain().rules[LAST].count;
      if (act === FILM) return LAST + ' children have learned from each other. Can you guess "' + sentence(story.card) + '" now, from the same ten signs?';
      if (chosen === ALL) return 'These children saw all 16 signs. After ' + LAST + ' children, ' + easy + ' of 16 signs can be guessed. Where each child saw only ten, it was ' + chains[GAPS].rules[LAST].count + ' of 16.';
      return 'After ' + LAST + ' children who saw ten signs each, ' + easy + ' of 16 signs can be guessed.' + (hasRule() ? ' All of them follow one rule.' : '');
    }
    function newsText(now) {
      if (quiz) return quiz.isDone ? answerText() : questionText();
      if (isOver()) return endText();
      return now.generation ? childText(now) : firstPairText();
    }
    function legendText() {
      if (quiz && !quiz.isDone) return 'Each colour is a height. The white frame is the sign that you must guess.' + (act === RESULTS ? '' : ' Yellow frames may help you.');
      if (act === FIRST_GUESS) return quiz.isGuessable || fitsClues(quiz.card) ? 'Each colour is a height.' : 'With a rule, each animal would keep one colour, and so would each thing that it does. In the four frames they do not.';
      return hasRule() && act > FILM ? 'Each row has its own colour on one side, each column on the other side: one rule for all 16 signs.' : 'Each colour is a height. A bright sign can be guessed from the others, a dark one cannot.';
    }
    function nextText() {
      if (act === FIRST_GUESS) return quiz.isDone ? 'Watch ' + LAST + ' children' : 'I do not know. Show me!';
      if (act === SECOND_GUESS) return quiz.isDone ? 'What if a child sees all 16?' : 'Show me the sign';
      return !isOver() ? 'Skip to child ' + LAST : act === FILM ? 'Guess the sign again' : 'See all results';
    }

    function draw() {
      var now = moment(), rule = chain().rules[now.known], isFirstLesson = !quiz && now.generation === 1 && now.known === 0, isAsking = !!quiz && !quiz.isDone, isStory = act === FIRST_GUESS || act === SECOND_GUESS, hidden;
      hidden = range(CARDS).map(function (card) {
        if (quiz) return quiz.visible.indexOf(card) < 0 && !(quiz.isDone && card === quiz.card);
        return isAskedNext(card) || isFirstLesson && chain().seen[1].indexOf(card) < 0;
      });
      drawClassroom(Object.assign({ clock: clock }, quiz || isOver() ? quizView(now) : now.generation ? childView(now) : firstPairView(now)));
      drawTable(chain().languages[now.known], isAsking || act === FIRST_GUESS ? range(CARDS).fill(true) : rule.guessable, hidden, quiz || isOver() ? askedCard() : isFirstLesson ? lessonNow(now).card : -1, quiz && isStory ? clues(quiz.card) : [], ease);
      setText(number, rule.count + ' of 16');
      top.hidden = act === FIRST_GUESS;
      news.setAttribute('aria-live', quiz || isOver() ? 'polite' : 'off');
      setText(news, newsText(now));
      setText(legend, legendText());
      setText(next, nextText());
      next.hidden = act === RESULTS;
      setText(guess, isAsking ? 'Another sign' : quiz ? 'Next sign' : 'Let me guess a sign');
      guess.hidden = act !== RESULTS;
      film.hidden = isStory;
      results.hidden = act !== RESULTS;
      setText(which, whichText());
      slider.value = now.generation;
      setText(sliderText, now.generation ? now.generation + ' of ' + LAST : 'first players');
      slider.setAttribute('aria-valuetext', sliderText.textContent);
      examplePage.press(choices.buttons, chosen);
      ease = 1;
      keepMoving();
    }

    // ---- what the visitor does

    function goTo(generation) {
      quiz = null;
      time = ends[generation];
      player.pause();
    }
    function startFilm(condition) {
      chosen = condition;
      restart();
      if (examplePage.prefersStillness()) player.draw(); else player.play();
    }
    function ask(question) {
      quiz = { visible: question.visible, card: question.card, sign: [null, null], isDone: false, isRight: false };
      time = ends[moment().known];
      player.pause();
    }
    // Ten of the signs are open. The asked card has an open one in its row and in its column, so that a rule can be seen.
    function askAny() {
      var known = moment().known, last = quiz ? quiz.card : -1, key = chosen + ' ' + known, visible, good;
      if (scoredFor !== key) score = { right: 0, asked: 0 };
      scoredFor = key;
      do {
        visible = range(CARDS).map(function (card) { return { card: card, order: Math.random() }; }).sort(function (a, b) { return a.order - b.order; }).slice(0, 10).map(function (one) { return one.card; });
        good = range(CARDS).filter(function (card) {
          return card !== last && visible.indexOf(card) < 0 && visible.some(function (other) { return other >> 2 === card >> 2; }) && visible.some(function (other) { return other % 4 === card % 4; });
        });
      } while (!good.length);
      ask({ visible: visible, card: good[Math.floor(Math.random() * good.length)] });
    }
    function answer(isSkipped) {
      var known = moment().known;
      quiz.isDone = true;
      quiz.isSkipped = isSkipped;
      quiz.isGuessable = chain().isGuessable(known, quiz.card, quiz.visible);
      if (isSkipped) quiz.sign = [null, null];
      else {
        quiz.isRight = isSame(quiz.sign, chain().languages[known][quiz.card]);
        quiz.picked = chain().picked(known, quiz.sign);
        if (act === RESULTS) { score.asked++; if (quiz.isRight) score.right++; }
      }
    }
    function choosePlace(arm, place) {
      if (!quiz || quiz.isDone) return;
      quiz.sign[arm] = place;
      if (quiz.sign.indexOf(null) < 0) {
        answer(false);
        // The places disappear now, and the keyboard goes on from here.
        (next.hidden ? guess : next).focus({ preventScroll: true });
      }
      player.draw();
    }
    function restart() { quiz = null; time = 0; }
    // On a small screen the text, the figures and the table must be in view together.
    function lookAt(element) { if (matchMedia('(max-width: 820px)').matches || element === results || element.getBoundingClientRect().top < 0) element.scrollIntoView(); }
    function leadOn() {
      if (quiz && !quiz.isDone) { answer(true); player.draw(); return; }
      if (!quiz && !isOver()) { goTo(LAST); return; }
      act++;
      if (act === SECOND_GUESS) ask(story);
      else if (act === RESULTS) player.draw();
      else startFilm(act === FILM ? GAPS : ALL);
      if (act === ALL_FILM) player.setSpeed(3);
      lookAt(act === RESULTS ? results : news.parentNode);
    }

    // ---- the results of all chains

    function whichText() {
      var rules = data.conditions[GAPS].rules, first = rules ? rules > 1 ? 'the first of the ' + rules + ' times that ended with a rule' : 'the only time that ended with a rule' : 'the first time';
      return 'Click one to watch it. ' + (data.chains > 1 ? 'You see ' + first + ', and the same first players with children who saw everything.' : '');
    }
    function noteText() {
      var gaps = data.conditions[GAPS], all = data.conditions[ALL], understood = [gaps.understood.toFixed(1), all.understood.toFixed(1)];
      return 'A test after child ' + LAST + ': new learners saw ten signs and guessed the other six. They got ' + Math.round(gaps.right) + ' % right where every child had seen ten, and ' + Math.round(all.right) +
        ' % where every child had seen all 16. Both kinds of signs work in the game: the other player picks the right card for ' + understood[0] + (understood[0] === understood[1] ? '' : ' and ' + understood[1]) + ' of 16 signs. We made a rule possible: there are two gloves, and a child is told the animal and what it does separately. But nobody asked for one.';
    }

    examplePage.heading(root, data.title, data.problem, 'There are 16 signs, but a child is shown only ten of them. Every child here is a new neural network. Be the first child yourself!');
    top = html(root, 'div', 'signs-story');
    news = examplePage.lesson(top);
    next = html(top, 'button', 'page-next page-next-fixed');
    next.onclick = leadOn;
    player = examplePage.endlessPlayer(root, {
      speeds: [1, 3], speed: 1, isOver: isOver, restart: restart, draw: draw,
      advance: function (seconds, realSeconds) {
        quiz = null;
        time = Math.min(ends[LAST], time + seconds);
        clock += realSeconds;
        ease = 1 - Math.exp(-14 * realSeconds);
      }
    });
    // After the last child and while the visitor guesses, the figures stay alive though the chain stands still.
    keepMoving = examplePage.frameLoop(function () { return !examplePage.prefersStillness() && (isOver() || !!quiz && !player.isPlaying()); }, function (seconds) {
      clock += seconds;
      ease = 1 - Math.exp(-14 * seconds);
      draw();
    });
    bar = root.querySelector('.page-bar');
    player.panels.classList.add('signs-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', 'The school of signs', 'A sign is a height for each glove: down, low, level, high or up. The teacher wears the cap.');
    right = examplePage.panel(player.panels, 'var(--blue)', 'The 16 signs of the teacher', 'One for each animal and each thing that it does.');
    drawClassroom = makeClassroom(left, choosePlace);
    film = html(left, 'div', 'signs-film');
    film.append(bar);
    slider = html(film, 'div', 'page-clock');
    html(slider, 'span', '', 'Child');
    sliderText = html(slider, 'span');
    slider = html(slider, 'input');
    sliderText.before(slider);
    slider.type = 'range';
    slider.min = 0;
    slider.max = LAST;
    slider.setAttribute('aria-label', 'Child');
    slider.oninput = function () { goTo(+slider.value); };
    guess = html(left, 'button', 'signs-guess');
    guess.onclick = function () { askAny(); lookAt(news.parentNode); };
    drawTable = makeTable(right);
    top = html(right, 'p', 'signs-top');
    number = html(top, 'b');
    html(top, 'span', '', 'signs can be guessed (16 is best)');
    legend = html(right, 'p', 'signs-legend');

    results = html(root, 'div', 'page-panels signs-results');
    right = examplePage.panel(results, 'var(--line)', data.chains > 1 ? 'We did this ' + data.chains + ' times' : 'We did this once', (data.chains > 1 ? 'Each time with new first players. ' : '') + 'How often did all 16 signs follow one rule after child ' + LAST + '?');
    choices = data.conditions.map(function (condition, n) {
      var rest = CARDS - condition.seenByChild;
      return { name: rest ? 'Each child sees ' + condition.seenByChild + ' signs' : 'Each child sees all 16', rule: rest ? 'It must guess the other ' + rest + '.' : 'It has nothing to guess.', colour: n ? 'var(--green)' : 'var(--orange)', result: condition.rules + ' of ' + data.chains + ' times' };
    });
    choices = examplePage.cards(right, 'What a child is shown', choices, function (n) { startFilm(n); lookAt(news.parentNode); });
    which = html(right, 'p', 'signs-note');
    right = examplePage.panel(results, 'var(--green)', 'What follows', '');
    right.querySelector('p').remove();
    html(right, 'p', 'signs-follows', data.conclusion);
    html(right, 'p', 'signs-note', noteText());
    examplePage.reference(root, ['People did the same with made-up words: Kirby, Cornish and Smith (2008), ', ['Cumulative cultural evolution in the laboratory', 'https://doi.org/10.1073/pnas.0707835105'],
      '. Networks: Ren and others (2020), ', ['Compositional Languages Emerge in a Neural Iterated Learning Model', 'https://arxiv.org/abs/2002.01365'], '.']);
    ask(story);
  }

  return { show: show };
}());
