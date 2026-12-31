// Shows five football fans who learn from every goal: fansView.show(element, data) is the only entry.
// data is what SuperstitiousFans.lpr writes. watchMatch and makeMind follow its Screen, Watch, Minute, Goal and HowOften.
var fansView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var SIT = 0, SOCK = 1, LEG = 2, CAP = 3, CAT = 4, TOILET = 5, THINGS = 6, FANS = 5, STRIP = 6;           // STRIP: rows of the screen above the grass
  var DIGITS = ['111101101101111', '010110010010111', '111001111100111', '111001111001111', '101101111001001', '111100111001111', '111100111101111', '111001001001001', '111101111101111', '111101111001111'];

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }

  // ---- the match and the networks

  // One minute on TV: the gray picture that the fans see, and where the players and the ball are in it.
  function watchMatch(data, minute, random) {
    var wide = data.wide, tall = data.tall, picture = new Float32Array(wide * tall), players = [], ball, x, y, n, digit;
    function dot(x, y, light) { if (x >= 0 && x < wide && y >= 0 && y < tall) picture[y * wide + x] = light; }
    for (y = 0; y < tall; y++) for (x = 0; x < wide; x++) dot(x, y, -0.35 + 0.12 * (Math.floor(x / 4) % 2) + 0.06 * (random() - 0.5));
    for (y = STRIP; y < tall; y++) dot(wide / 2, y, 0.1);
    ball = [wide * (0.08 + 0.84 * random())];
    ball.push(STRIP + (tall - STRIP - 1) * random());
    for (n = 0; n < 22; n++) {
      x = Math.round(0.45 * ball[0] + (wide - 1) * 0.55 * random());
      y = Math.round(0.35 * ball[1] + 2 + (tall - 3) * 0.65 * random());
      players.push([x, y]);
      if (y >= STRIP) dot(x, y, n % 2 ? 0.75 : -0.95);
    }
    ball = ball.map(Math.round);
    dot(ball[0], ball[1], 1);
    for (y = 0; y < STRIP; y++) for (x = 0; x < 9; x++) dot(x, y, -1);
    for (digit = 0; digit < 2; digit++) for (n = 0; n < 15; n++) {
      if (DIGITS[digit ? minute % 10 : Math.floor(minute / 10)][n] === '1') dot(1 + 4 * digit + n % 3, Math.floor(n / 3), 1);
    }
    return { picture: picture, players: players, ball: ball };
  }

  // The network of one fan. Every function takes pictures of watchMatch.
  function makeMind(layers) {
    var network = exampleNet.load(layers);
    function chances(picture) {
      var outputs = Array.from(network(picture)), top = Math.max.apply(null, outputs), sum;
      outputs = outputs.map(function (value) { return Math.exp(value - top); });
      sum = outputs.reduce(function (a, b) { return a + b; });
      return outputs.map(function (value) { return value / sum; });
    }
    return {
      choose: function (picture, random) {
        var all = chances(picture), roll = random(), thing = 0;
        while (thing < THINGS - 1 && roll >= all[thing]) roll -= all[thing++];
        return thing;
      },
      // The whole of the learning: more of what was done.
      learn: function (picture, did, rate) {
        network.learn(chances(picture).map(function (chance, thing) { return (thing === did ? 1 : 0) - chance; }), rate);
      },
      shares: function (pictures) {
        var sums = new Array(THINGS).fill(0);
        pictures.forEach(function (picture) { chances(picture).forEach(function (chance, thing) { sums[thing] += chance / pictures.length; }); });
        return sums;
      }
    };
  }

  // ---- drawing

  var DARK = '#26303c', ORANGE = '#f2712b', RUST = '#c2511a', WHITE = '#fff8ec', YELLOW = '#ffd23f', BLUE = '#3f7fd6';
  var SEAT = 406, SEATS = [80, 230, 380, 530, 680], CELL = 7.25, SCREEN = [264, 18];                        // the height of the sofa, the middles of the seats, the TV

  function move(e, x, y, more) { e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function fade(e, opacity) { e.setAttribute('opacity', limit(opacity, 0, 1).toFixed(3)); }
  function reveal(e, isVisible) { e.setAttribute('visibility', isVisible ? 'visible' : 'hidden'); }
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function box(parent, x, y, width, height, fill, round) { return svg(parent, 'rect', { x: x, y: y, width: width, height: height, fill: fill, rx: round || 0 }); }
  function oval(parent, x, y, rx, ry, fill) { return svg(parent, 'ellipse', { cx: x, cy: y, rx: rx, ry: ry, fill: fill }); }
  function words(parent, x, y, className, text) {
    var e = svg(parent, 'text', { x: x, y: y, 'text-anchor': 'middle', 'class': className });
    setText(e, text || '');
    return e;
  }

  // A sign for each thing, inside a circle with the radius 20.
  function drawSign(parent, thing) {
    oval(parent, 0, 0, 20, 20, YELLOW);
    if (thing === SIT) { path(parent, 'M-9 -11H9V3H-9Z', BLUE); path(parent, 'M-14 -3H-9V3H9V-3H14V10H-14Z', '#2a5ba3'); }
    else if (thing === SOCK) { path(parent, 'M-6 -14H5V3Q13 5 12 10Q10 14 2 13Q-6 11 -6 4Z', '#1f9d77'); line(parent, 'M-5 -8H4M-5 -2H4', '#fff', 3); }
    else if (thing === LEG) { oval(parent, 0, -11, 4.5, 4.5, DARK); line(parent, 'M-11 -7L0 -3L11 -7M0 -4V4L-1 15M0 4L9 5L5 12', DARK, 3.4); }
    else if (thing === CAP) { path(parent, 'M-4 6Q-6 -11 6 -11Q16 -9 15 6Z', ORANGE); path(parent, 'M-3 1L-17 5Q-13 10 -3 7Z', RUST); }
    else if (thing === CAT) {
      path(parent, 'M-12 -12L-4 -8H4L12 -12L13 3Q9 13 0 13Q-9 13 -13 3Z', '#6d6f7b');
      oval(parent, -5, 0, 2.6, 3.4, WHITE);
      oval(parent, 5, 0, 2.6, 3.4, WHITE);
      path(parent, 'M-2.5 5H2.5L0 8Z', '#ffb3b8');
    } else { box(parent, -11, -13, 7, 15, '#fff', 2); path(parent, 'M-10 1H13Q12 9 5 10L6 14H-6L-5 9Q-10 7 -10 1Z', '#fff'); line(parent, 'M-10 1H13', '#8fa3b5', 2.6); }
  }

  // The face, the hair and the size of each fan. hair draws what is behind the head, front what is before it.
  var PEOPLE = [
    { name: 'Grandpa', size: 1, skin: '#f1c9a8', shirt: '#4f7f9c', trousers: '#6b5a48', cat: '#d98b3f', hair: '#eef0f2',
      behind: function (g) { oval(g, -25, -2, 11, 14, this.hair); oval(g, 25, -2, 11, 14, this.hair); },
      front: function (g) { path(g, 'M0 9Q-10 4 -20 12Q-12 18 0 13Q12 18 20 12Q10 4 0 9Z', this.hair); line(g, 'M-19 -3a9 9 0 1 0 18 0a9 9 0 1 0 -18 0M1 -3a9 9 0 1 0 18 0a9 9 0 1 0 -18 0', '#5b4a3a', 2); } },
    { name: 'Kofi', size: 1.1, skin: '#7d4e35', shirt: '#2f8f68', trousers: '#39424e', cat: '#f3eee4', hair: '#1f1a1a',
      behind: function (g) { path(g, 'M-29 0Q-34 -36 0 -37Q34 -36 29 0Z', this.hair); },
      front: function (g) { path(g, 'M-27 -4Q-26 -29 0 -29Q26 -29 27 -4Q22 -20 0 -20Q-22 -20 -27 -4Z', this.hair); path(g, 'M-26 4Q-24 32 0 33Q24 32 26 4Q20 22 12 22Q0 29 -12 22Q-20 22 -26 4Z', this.hair); } },
    { name: 'Mia', size: 0.82, skin: '#e9b78f', shirt: '#d6548f', trousers: '#4a5fa8', cat: '#3b3b46', hair: '#5a3423',
      behind: function (g) { oval(g, -36, 4, 11, 21, this.hair); oval(g, 36, 4, 11, 21, this.hair); oval(g, -31, -13, 5, 5, YELLOW); oval(g, 31, -13, 5, 5, YELLOW); },
      front: function (g) { path(g, 'M-29 -2Q-32 -36 0 -36Q32 -36 29 -2Q24 -18 2 -22Q-22 -20 -29 -2Z', this.hair); } },
    { name: 'Rosa', size: 1, skin: '#f7d3b8', shirt: '#7e63c4', trousers: '#394a63', cat: '#8b8e99', hair: '#c4472b',
      behind: function (g) { var hair = this.hair; [[-28, -14], [28, -14], [-34, 6], [34, 6], [-29, 24], [29, 24], [-15, -30], [15, -30], [0, -34]].forEach(function (at) { oval(g, at[0], at[1], 15, 15, hair); }); },
      front: function (g) { var hair = this.hair; [[-19, -22], [-6, -26], [8, -26], [20, -21]].forEach(function (at) { oval(g, at[0], at[1], 9, 8, hair); }); } },
    { name: 'Ben', size: 1.04, skin: '#d8a47c', shirt: '#c79a22', trousers: '#5b3f63', cat: '#b7793f', hair: '#e8c25a',
      behind: function (g) { path(g, 'M-31 8Q-38 -38 0 -38Q38 -38 31 8Z', this.hair); },
      front: function (g) { path(g, 'M-28 0Q-31 -36 4 -35Q33 -33 28 -2Q25 -14 18 -20Q6 -8 -14 -10Q-22 -8 -28 0Z', this.hair); } }
  ];

  // How the body is held for each thing: lift of the body, then left and right hand, knee and foot. The hands move with the body.
  var POSES = [
    [0, -27, 0, 27, 0, -24, 14, 24, 14, -25, 57, 25, 57],
    [0, -27, 0, 47, -92, -24, 14, 24, 14, -25, 57, 25, 57],
    [-48, -66, -84, 66, -84, -7, 8, 40, -34, -5, 66, 20, 0],
    [0, -27, 0, 36, -128, -24, 14, 24, 14, -25, 57, 25, 57],
    [0, -21, -26, 21, -26, -24, 14, 24, 14, -25, 57, 25, 57],
    [-5, -27, -4, 40, -40, -29, 12, 29, 12, -27, 60, 27, 60]
  ];

  function makeCat(parent, fur) {
    var cat = svg(parent, 'g', {}), tail = line(cat, '', fur, 9), eyes, pupils, mouth, lids, ear = fur === '#3b3b46' ? '#8a6a78' : '#f0a5a0';
    oval(cat, 0, 20, 23, 26, fur);
    path(cat, 'M-23 -8L-21 -34L-7 -24H7L21 -34L23 -8Q20 12 0 12Q-20 12 -23 -8Z', fur, { stroke: 'rgba(0,0,0,.22)', 'stroke-width': 1.5 });
    path(cat, 'M-18 -20L-18 -28L-10 -22ZM18 -20L18 -28L10 -22Z', ear);
    eyes = [-10, 10].map(function (x) { return oval(cat, x, -10, 6, 6, '#e9f7a8'); });
    pupils = [-10, 10].map(function (x) { return oval(cat, x, -10, 2, 5, '#14181d'); });
    lids = path(cat, 'M-17 -11H-3V-18H-17ZM3 -11H17V-18H3Z', fur);
    path(cat, 'M-3.5 -3H3.5L0 1Z', '#e8747c');
    mouth = oval(cat, 0, 5, 3, 1, '#7a2f36');
    line(cat, 'M-13 0L-29 -3M-13 3L-28 6M13 0L29 -3M13 3L28 6', 'rgba(255,255,255,.75)', 1.4);
    // size: 0 away to 1 in the arms. fright: 0 bored to 1.
    return function (size, fright, clock) {
      reveal(cat, size > 0.03);
      move(cat, 0, -44 - 5 * fright, ' scale(' + size.toFixed(3) + ')');
      eyes.forEach(function (eye) { eye.setAttribute('ry', 6 + 3 * fright); eye.setAttribute('rx', 6 + 1.5 * fright); });
      pupils.forEach(function (pupil) { pupil.setAttribute('rx', 2.6 - fright); pupil.setAttribute('ry', 5 - 3 * fright); });
      reveal(lids, size > 0.03 && fright < 0.3);
      mouth.setAttribute('ry', 1 + 4 * fright);
      tail.setAttribute('stroke-width', 9 + 7 * fright);
      tail.setAttribute('d', 'M18 38Q42 40 40 ' + (16 + 4 * Math.sin(clock * 2)).toFixed(1) + 'Q38 0 ' + (46 + 5 * Math.sin(clock * 2)).toFixed(1) + ' -8');
    };
  }

  // One fan on the sofa. Returns the function that draws it: view has amounts (of each thing, sum 1), joy, trust in the habit, clock.
  function makeBody(parent, look, seat) {
    var all = svg(parent, 'g', {}), toilet = svg(all, 'g', {}), legs, shoes, upper = svg(all, 'g', {}), head, visor, cap, sock, eyes, pupils, happy, mouth, shout, cat, roll, arms, hands, note, signs;
    box(toilet, -36, -72, 72, 66, '#f6fafc', 8);
    box(toilet, -41, -80, 82, 14, '#dfe8ee', 6);
    path(toilet, 'M-42 4H42Q40 34 22 42L26 72H-26L-22 42Q-40 34 -42 4Z', '#f6fafc');
    oval(toilet, 0, 5, 45, 13, '#cfdbe4');
    legs = [0, 1].map(function () { return line(all, '', look.trousers, 21); });
    shoes = [0, 1].map(function () { return oval(all, 0, 0, 15, 8, DARK); });
    all.appendChild(upper);
    path(upper, 'M-33 10Q-42 -74 -13 -82H13Q42 -74 33 10Q0 18 -33 10Z', look.shirt);
    head = svg(upper, 'g', {});
    visor = path(head, 'M-20 -30L-55 -12Q-58 2 -40 2L-22 -8Z', RUST);
    look.behind(svg(head, 'g', {}));
    oval(head, -28, 1, 6, 8, look.skin);
    oval(head, 28, 1, 6, 8, look.skin);
    oval(head, 0, 0, 28, 31, look.skin);
    eyes = svg(head, 'g', {});
    pupils = [-10, 10].map(function (x) { oval(eyes, x, -3, 6.5, 8, '#fff'); return oval(eyes, x, -3, 3.6, 4.2, '#1c232b'); });
    happy = line(head, 'M-16 -1Q-10 -10 -4 -1M4 -1Q10 -10 16 -1', '#1c232b', 3);
    mouth = line(head, '', look === PEOPLE[1] ? '#e9b9a4' : '#8c3b34', 3);
    shout = svg(head, 'g', {});
    path(shout, 'M-13 10H13Q12 29 0 29Q-12 29 -13 10Z', '#6d1f22');
    path(shout, 'M-8 24Q0 17 8 24Q5 29 0 29Q-5 29 -8 24Z', '#f08a86');
    oval(head, 0, 5, 4, 3.4, 'rgba(140,60,40,.35)');
    look.front(svg(head, 'g', {}));
    cap = svg(head, 'g', {});
    path(cap, 'M-31 -8Q-34 -44 0 -45Q34 -44 31 -8Q0 -21 -31 -8Z', ORANGE);
    path(cap, 'M-11 -15Q-11 -31 0 -31Q11 -31 11 -15Q0 -17 -11 -15Z', look.hair);
    line(cap, 'M-12 -14Q0 -17 12 -14', RUST, 4);
    sock = svg(head, 'g', {});
    path(sock, 'M-10 -4H10V38Q24 42 24 52Q22 62 6 61Q-10 58 -10 42Z', '#2fb58c');
    path(sock, 'M-10 6H10V14H-10ZM-10 24H10V32H-10Z', '#fff');
    path(sock, 'M12 61Q24 60 24 52Q24 46 18 43Q10 50 12 61Z', '#fff');
    path(upper, 'M-23 -88Q0 -76 23 -88L25 -73Q0 -60 -25 -73Z', ORANGE);
    path(upper, 'M-15 -84L-6 -81L-7 -66L-17 -69ZM6 -81L15 -84L17 -69L7 -66Z', WHITE);
    path(upper, 'M-20 -70L-5 -66L-8 -18H-24Z', ORANGE);
    path(upper, 'M-21 -56L-6 -54L-7 -44L-22 -45ZM-22 -34H-7L-8 -24H-23Z', WHITE);
    cat = makeCat(upper, look.cat);
    roll = svg(upper, 'g', {});
    path(roll, 'M2 -4H15V30L8 26L2 30Z', '#fff', { stroke: '#c9d3da', 'stroke-width': 1 });
    oval(roll, 0, 0, 14, 12, '#fff').setAttribute('stroke', '#c9d3da');
    oval(roll, 0, 0, 5, 4.5, '#b99a78');
    arms = [0, 1].map(function () { return line(upper, '', look.shirt, 15); });
    hands = [0, 1].map(function () { return oval(upper, 0, 0, 8.5, 8.5, look.skin); });
    note = svg(upper, 'g', {});
    path(note, 'M-7 22L0 34L7 22Z', '#fff');
    oval(note, 0, 0, 26, 26, '#fff');
    signs = POSES.map(function (pose, thing) { var sign = svg(note, 'g', { transform: 'scale(1.15)' }); drawSign(sign, thing); return sign; });

    return function (view) {
      var amounts = view.amounts, joy = view.joy, clock = view.clock + seat, held = [], n, k, jump, breath, knees, hold, isBlinking = joy < 0.4 && (clock * 0.31 + seat * 0.37) % 1 < 0.035;
      for (k = 0; k < POSES[0].length; k++) for (held[k] = 0, n = 0; n < THINGS; n++) held[k] += POSES[n][k] * amounts[n];
      hold = joy * (1 - amounts[CAT]);                                                   // whoever holds the cat does not let go
      jump = 24 * joy * Math.abs(Math.sin(clock * 7));
      breath = 1.2 * Math.sin(clock * 2.2);
      move(all, SEATS[seat], SEAT - jump, ' scale(' + look.size + ')');
      reveal(toilet, amounts[TOILET] > 0.03);
      toilet.setAttribute('transform', 'translate(0 72) scale(' + amounts[TOILET].toFixed(3) + ') translate(0 -72)');
      move(upper, 0, held[0], ' rotate(' + (amounts[LEG] * 3 * Math.sin(clock * 2.6)).toFixed(2) + ')');
      legs.forEach(function (leg, side) {
        knees = 5 + 2 * side;
        leg.setAttribute('d', 'M' + (side ? 13 : -13) + ' ' + (held[0] + 2).toFixed(1) + 'L' + held[knees].toFixed(1) + ' ' + held[knees + 1].toFixed(1) + 'L' + held[knees + 4].toFixed(1) + ' ' + (held[knees + 5] - 6).toFixed(1));
        move(shoes[side], held[knees + 4] + (side ? 3 : -3), held[knees + 5]);
      });
      move(head, 0, -112 + breath, ' rotate(' + (joy * 7 * Math.sin(clock * 9)).toFixed(2) + ')');
      cap.setAttribute('transform', 'translate(0 ' + (-40 * (1 - amounts[CAP])).toFixed(1) + ')');
      visor.setAttribute('transform', 'translate(0 ' + (-40 * (1 - amounts[CAP])).toFixed(1) + ')');
      fade(cap, amounts[CAP] * 3 - 1);
      fade(visor, amounts[CAP] * 3 - 1);
      reveal(sock, amounts[SOCK] > 0.03);
      move(sock, 31, -4, ' rotate(' + (6 * Math.sin(clock * 2.4) + 24 * joy * Math.sin(clock * 11)).toFixed(1) + ') scale(' + amounts[SOCK].toFixed(3) + ')');
      reveal(eyes, joy < 0.4 && !isBlinking);
      reveal(happy, joy >= 0.4 || isBlinking);
      pupils.forEach(function (pupil, side) { pupil.setAttribute('cx', (side ? 10 : -10) + (380 - SEATS[seat]) / 110); pupil.setAttribute('cy', -6.4); });
      reveal(mouth, joy < 0.4);
      reveal(shout, joy >= 0.4);
      mouth.setAttribute('d', 'M-9 ' + (17 - 3 * view.trust).toFixed(1) + 'Q0 ' + (15 + 9 * view.trust).toFixed(1) + ' 9 ' + (17 - 3 * view.trust).toFixed(1));
      cat(amounts[CAT], joy, clock);
      arms.forEach(function (arm, side) {
        var sign = side ? 1 : -1, x = held[1 + 2 * side] * (1 - hold) + hold * sign * (50 + 5 * Math.sin(clock * 12)), y = held[2 + 2 * side] * (1 - hold) - hold * (146 + 6 * Math.sin(clock * 12 + side * 2));
        arm.setAttribute('d', 'M' + 29 * sign + ' -64Q' + (Math.max(Math.abs(x), 34) + 13) * sign + ' ' + ((y - 64) / 2 + 8).toFixed(1) + ' ' + x.toFixed(1) + ' ' + y.toFixed(1));
        move(hands[side], x, y);
        if (side) move(roll, x + 2, y - 2, ' scale(' + amounts[TOILET].toFixed(3) + ')');
      });
      reveal(roll, amounts[TOILET] > 0.03);
      reveal(note, view.note > 0.03);
      move(note, 0, -184, ' scale(' + view.note.toFixed(3) + ')');
      signs.forEach(function (sign, thing) { reveal(sign, view.note > 0.03 && thing === view.did); });
    };
  }

  function makeTv(parent) {
    var tv = svg(parent, 'g', {}), minute, match, dots = [], n, ball;
    line(tv, 'M380 -4V12', '#3b444f', 14);
    box(tv, SCREEN[0] - 12, SCREEN[1] - 10, 256, 196, '#1a2028', 12);
    tv = svg(tv, 'g', { transform: 'translate(' + SCREEN + ') scale(' + CELL + ')' });
    box(tv, 0, 0, 32, 24, '#3c9a4c');
    for (n = 0; n < 4; n++) box(tv, 4 + 8 * n, STRIP, 4, 18, '#46a857');
    path(tv, 'M16 6V24M0.4 6.4H31.6V23.6H0.4ZM0.4 11H4V19H0.4M31.6 11H28V19H31.6M13 15a3 3 0 1 0 6 0a3 3 0 1 0 -6 0', 'none', { stroke: '#d8f0d8', 'stroke-width': 0.3 });
    path(tv, 'M31 12.6H32V17.4H31Z', '#fff');
    for (n = 0; n < 22; n++) dots.push(oval(tv, 0, 0, 0.75, 0.75, n % 2 ? '#ff9a4a' : '#2458b8'));
    ball = oval(tv, 0, 0, 0.62, 0.62, '#fff');
    ball.setAttribute('stroke', DARK);
    ball.setAttribute('stroke-width', 0.2);
    box(tv, 0, 0, 32, STRIP, '#101820');
    minute = words(parent, 306, 50, 'fans-small');
    match = words(parent, 424, 50, 'fans-small');
    return function (view) {
      setText(minute, view.minute + '′');
      setText(match, 'Match ' + view.match);
      view.players.forEach(function (at, n) { move(dots[n], at[0] + 0.5, at[1] + 0.5); });
      move(ball, view.ball[0] + 0.5, view.ball[1] + 0.5);
    };
  }

  // The wheel that lets a goal fall. share: the part of it that is a goal.
  function makeWheel(parent, share) {
    var wheel, n;
    function sector(from, to, colour) {
      function edge(part) { return (66 * Math.sin(2 * Math.PI * part)).toFixed(2) + ' ' + (-66 * Math.cos(2 * Math.PI * part)).toFixed(2); }
      path(wheel, 'M0 0L' + edge(from) + 'A66 66 0 0 1 ' + edge(to) + 'Z', colour);
    }
    parent = svg(parent, 'g', { transform: 'translate(636 112)' });
    oval(parent, 0, 0, 73, 73, '#7a4a2a');
    wheel = svg(parent, 'g', {});
    for (n = 0; n < 8; n++) sector(share + (1 - share) * n / 8, share + (1 - share) * (n + 1) / 8, n % 2 ? '#c9d2da' : '#aab6c1');
    sector(0, share, ORANGE);
    n = svg(wheel, 'g', { transform: 'rotate(' + 180 * share + ') translate(0 -47)' });
    oval(n, 0, 0, 12, 12, '#fff');
    path(n, 'M0 -5L5 -1L3 5H-3L-5 -1Z', DARK);
    line(n, 'M0 -5V-11M5 -1L11 -3M3 5L7 10M-3 5L-7 10M-5 -1L-11 -3', DARK, 1.6);
    oval(parent, 0, 0, 9, 9, '#7a4a2a');
    path(parent, 'M-11 -86H11L0 -58Z', '#d92f2f', { stroke: '#fff', 'stroke-width': 2 });
    return function (turn, isResting) {
      wheel.setAttribute('transform', 'rotate(' + (360 * turn).toFixed(2) + ')');
      fade(parent, isResting ? 0.35 : 1);
    };
  }

  function makeScene(parent, share) {
    var picture = svg(parent, 'svg', { 'class': 'fans-scene', viewBox: '0 0 760 490', role: 'img', 'aria-label': 'Five fans with orange scarves on a sofa, a TV with a football match above them, and a wheel of luck on the wall' });
    var n, tv, wheel, goals, yours, bodies, banner, confetti = [];
    box(picture, 0, 0, 760, 400, '#efd6b0');
    for (n = 0; n < 19; n++) box(picture, n * 40, 0, 20, 400, '#ead0a7');
    box(picture, 0, 392, 760, 98, '#a9774d');
    path(picture, 'M0 392H760V400H0Z', '#8a5d3a');
    path(picture, 'M70 440H690L740 486H20Z', '#d9694a');
    path(picture, 'M100 448H660L694 478H66Z', 'none', { stroke: WHITE, 'stroke-width': 4 });
    box(picture, 26, 20, 206, 152, '#5d3b24', 10);
    box(picture, 34, 28, 190, 136, '#27443a', 6);
    words(picture, 129, 56, 'fans-small', 'Goals');
    goals = words(picture, 129, 114, 'fans-goals');
    yours = words(picture, 129, 148, 'fans-small');
    wheel = makeWheel(picture, share);
    tv = makeTv(picture);
    box(picture, 24, SEAT - 104, 712, 130, '#35618f', 26);
    for (n = 0; n < FANS; n++) box(picture, SEATS[n] - 70, SEAT - 92, 140, 100, '#3f70a3', 16);
    box(picture, 24, SEAT - 6, 712, 52, '#2c527b', 12);
    for (n = 0; n < FANS; n++) box(picture, SEATS[n] - 72, SEAT - 10, 144, 30, '#4a7fb5', 12);
    box(picture, 2, SEAT - 50, 32, 98, '#2c527b', 14);
    box(picture, 726, SEAT - 50, 32, 98, '#2c527b', 14);
    bodies = PEOPLE.map(function (look, seat) { return makeBody(picture, look, seat); });
    for (n = 0; n < 40; n++) confetti.push(box(picture, -5, -4, 10, 8, [ORANGE, WHITE, YELLOW][n % 3], 1));
    banner = words(picture, 0, 0, 'fans-banner', 'GOAL!');
    return function (view) {
      tv(view);
      wheel(view.turn, view.isYours);
      setText(goals, view.goals);
      setText(yours, view.isYours ? 'from you' : 'by luck');
      bodies.forEach(function (draw, seat) { draw(view.fans[seat]); });
      confetti.forEach(function (piece, n) {
        var age = view.goalAge - (n * 7 % 10) * 0.04;
        reveal(piece, view.isGoal && age > 0);
        move(piece, 20 + n * 191 % 720 + 14 * Math.sin(age * 3 + n), -10 + age * (190 + n * 53 % 120), ' rotate(' + (age * 200 + n * 40).toFixed(0) + ')');
      });
      reveal(banner, view.isGoal);
      move(banner, 380, 158, ' rotate(-6) scale(' + limit(view.goalAge * 6, 0.2, 1).toFixed(2) + ')');
    };
  }

  // ---- the page

  var STEP = 10, BEAT = 2.2, FASTEST = 1.1, STOP = 0.72, PARTY = 2.3, RUSH = 20;                            // minutes; seconds; part of a beat; seconds; times faster
  var SOCK_BEAT = 5, OTHER_BEAT = 0.9;                                                                    // seconds, when the visitor gives the goals: with and without Mia's sock
  var LEARNERS = [{ name: 'fast', row: 2 }, { name: 'slow', row: 1 }, { name: 'very slow', row: 0 }];         // the rows of data.luck and data.cat
  var MIA = 2, LUCK = 0, WHY = 1, SOCKS = 2, TEST = 3, FREE = 4;                                            // the steps of the story
  var MOST = ['just sits', 'sock on the ear', 'on one leg', 'cap backwards', 'holds the cat', 'on the toilet'];
  var DOES = ['just sits there', 'has the sock on the ear', 'stands on one leg', 'wears the cap backwards', 'holds the cat', 'is on the toilet'];
  var DID = ['just sat there', 'had the sock on the ear', 'stood on one leg', 'wore the cap backwards', 'held the cat', 'was on the toilet'];

  function percent(share) { return Math.round(100 * share) + '\xa0%'; }
  function plural(count, word) { return count + ' ' + word + (count === 1 ? '' : 's'); }

  // How many of the habits were the cat, for each kind of learner, and what follows from it
  function addResults(parent, data) {
    var fast = LEARNERS[0].row, slow = LEARNERS[2].row, isSlowBetter;
    function catShare(row) { return data.cat[row].cat / Math.max(1, data.cat[row].habits); }
    LEARNERS.forEach(function (learner) {
      var bar = html(parent, 'div', 'fans-bar');
      html(bar, 'span', '', learner.name + ' learners');
      html(bar, 'strong', '', percent(catShare(learner.row)));
      html(html(bar, 'i'), 'i').style.width = 100 * catShare(learner.row) + '%';
    });
    isSlowBetter = catShare(slow) > catShare(fast) && data.luck[fast].goals > 0 && (!data.luck[slow].goals || data.luck[slow].goals > data.luck[fast].goals);   // 0: none got a habit by luck
    html(parent, 'p', 'page-lesson', 'Repeating what worked repeats pure luck, too. ' + (isSlowBetter ?
      'Fast learners typically have a habit after ' + plural(data.luck[fast].goals, 'lucky goal') + '. Very slow learners need more goals, but more of their habits are the right one.' :
      'In this test very slow learners did not find the cat more often than fast ones.'));
  }

  function show(root, data) {
    var share = 1 - Math.pow(1 - data.chance, STEP), tests = [], step = LUCK, isSockRule = false, learner = 0, rush = 0, clock = 0, turn = 0, family, phase, age, calm, roll, from, minute, match, now, before, goals;
    var player, scene, left, right, row, cards, title, news, more, results, next, controls, speeds, rules, n;

    // Five new fans. withSock: the visitor gives the goals, while Mia has the sock on her ear; otherwise the wheel does.
    function begin(withSock) {
      var pool = data.newborns.slice();
      isSockRule = withSock;
      family = PEOPLE.map(function () {
        var mind = makeMind(pool.splice(Math.floor(Math.random() * pool.length), 1)[0]);
        return { mind: mind, shares: mind.shares(tests), shown: 0, amounts: null, did: 0, habit: -1 };
      });
      family.forEach(function (fan) { fan.shown = Math.max.apply(null, fan.shares); });
      goals = calm = minute = rush = 0;
      match = 1;
      before = now = null;
      watch();
    }
    function favourite(fan) { return fan.shares.indexOf(Math.max.apply(null, fan.shares)); }
    function habits() { return family.filter(function (fan) { return fan.habit >= 0; }).length; }
    function hasSock() { return family[MIA].did === SOCK; }

    // The next look at the TV: everybody chooses what to do, and the wheel turns.
    function watch() {
      phase = 'watching';
      age = 0;
      minute += STEP;
      if (minute > data.minutes) { minute = STEP; match++; }
      before = now;
      now = watchMatch(data, minute, Math.random);
      before = before || now;
      from = turn;
      roll = Math.random();
      calm++;
      family.forEach(function (fan) {
        fan.did = fan.mind.choose(now.picture, Math.random);
        if (!fan.amounts) fan.amounts = POSES.map(function (pose, thing) { return thing === fan.did ? 1 : 0; });
      });
    }
    function countMoment(kind) {
      family.forEach(function (fan) {
        if (fan.habit < 0) return;
        fan[kind].all++;
        if (fan.did === fan.habit) fan[kind].same++;
      });
    }
    // Every fan learns from the goal, and then we look at how often each does what.
    function goal() {
      phase = 'goal';
      age = 0;
      from = turn;
      goals++;
      if (rush) rush--;
      countMoment('goals');
      family.forEach(function (fan) {
        var habit;
        fan.mind.learn(now.picture, fan.did, data.luck[LEARNERS[learner].row].rate);
        fan.shares = fan.mind.shares(tests);
        habit = Math.max.apply(null, fan.shares) > data.habit ? favourite(fan) : -1;
        if (habit !== fan.habit) { fan.habit = habit; fan.goals = { all: 0, same: 0 }; fan.others = { all: 0, same: 0 }; }
      });
    }

    function live(seconds) {
      var beat = isSockRule ? (hasSock() ? SOCK_BEAT : OTHER_BEAT) : Math.max(FASTEST, BEAT * Math.pow(0.95, calm));
      clock += seconds;
      age += seconds;
      if (phase === 'watching') {
        if (!isSockRule) turnTo(age / beat / STOP, 1);
        if (!isSockRule && roll < share && age > beat * STOP) goal();
        else if (age > beat) { countMoment('others'); watch(); }
      } else {
        if (!isSockRule) turnTo(age * 3, 0);
        if (age > PARTY) watch();
      }
      family.forEach(function (fan) {
        var quick = Math.min(1, seconds * 10);
        fan.amounts = fan.amounts.map(function (amount, thing) { return amount + ((thing === fan.did ? 1 : 0) - amount) * quick; });
        fan.shown += (fan.shares[favourite(fan)] - fan.shown) * Math.min(1, seconds * 5);
      });
    }
    function advance(seconds) {
      var rest = rush ? RUSH * seconds : seconds, wasRushing = rush > 0;
      while (rest > 0 && wasRushing === rush > 0) { live(Math.min(rest, 0.1)); rest -= 0.1; }
    }
    // Turns the wheel until the pointer shows the place roll. part: 0 to 1; rounds: more whole turns on the way.
    function turnTo(part, rounds) {
      var way = ((-roll - from) % 1 + 1) % 1 + rounds, rest = 1 - limit(part, 0, 1);
      turn = from + way * (1 - rest * rest * rest);
    }

    // ---- the story

    // The fan with a habit who has seen the most goals since then, or null
    function oldest() {
      return family.reduce(function (best, fan) { return fan.habit >= 0 && (!best || fan.goals.all > best.goals.all) ? fan : best; }, null);
    }
    function nameOf(fan) { return PEOPLE[family.indexOf(fan)].name; }
    function habitText(fan) { return nameOf(fan) + ' ' + DOES[fan.habit] + ' ' + percent(fan.shares[fan.habit]) + ' of the time'; }
    function evidence(fan) {
      var goalsText = nameOf(fan) + ' ' + DID[fan.habit] + ' at ' + fan.goals.same + ' of ' + plural(fan.goals.all, 'goal') + '.';
      return 'Since it is a habit, ' + goalsText + (fan.goals.same === fan.goals.all ? ' It seems to work!' : '') +
        (fan.others.all ? ' But it was the same in ' + fan.others.same + ' of ' + plural(fan.others.all, 'moment') + ' without a goal.' : '');
    }
    // What the visitor reads now: a title, the news and an explanation
    function wordsNow() {
      var best = oldest(), all = [], other, tested = data.luck[LEARNERS[learner].row], count = plural(goals, 'goal') + ': ' + habits() + ' of ' + FANS + ' have a habit.';
      if (step === WHY) return ['Why does the habit stay?', best ? nameOf(best) + ' ' + DOES[best.habit] + ' nearly all the time, so also at the next goal, and then learns it again.' : 'What a fan does more often is more often learned again.', best && best.goals.all ? evidence(best) : ''];
      if (step === TEST) return ['Can fans find out what really helps?', '', 'We tested ' + data.catFans + ' fans of each kind, for ' + data.catSeasons + ' seasons with about ' + data.catGoals + ' goals or more. This time a goal was twice as likely while a fan held the cat. How many of their habits are the cat? With blind guessing it would be ' + percent(1 / THINGS) + '.'];
      if (step === SOCKS && family[MIA].habit === SOCK) {
        other = family.find(function (fan, n) { return n !== MIA && fan.habit >= 0; });
        return ['Now the sock really helps', 'Mia has a habit, and it really brings goals.', other ? habitText(other) + ', but that did nothing: a superstition. Both learned in the same way.' : 'She learned it in the same way as the five fans before her.'];
      }
      if (step === SOCKS && phase === 'goal') return ['Now the sock really helps', 'Goal, because of Mia’s sock!', 'But all five learn to do more of what they were just doing, not only Mia.'];
      if (step === SOCKS) return ['Now the sock really helps', goals ? 'Mia has the sock on her ear ' + percent(family[MIA].shares[SOCK]) + ' of the time.' : 'You give the goals now, but only while Mia has the sock on her ear.',
        goals ? 'Give her more goals.' : 'Five new fans; Mia is the girl in the middle. The wheel rests.'];
      if (phase === 'goal') return [step === FREE ? 'Now you' : 'Goals by pure luck', isSockRule ? 'Goal, because of Mia’s sock!' : 'Goal! It was pure luck.', 'All five learn to do more of what they were just doing: see the signs above their heads.'];
      if (step === FREE) return ['Now you', goals ? count : 'No habits yet.', learner && !isSockRule ? 'Of ' + data.fans + ' ' + LEARNERS[learner].name + ' learners in our test, ' + percent(tested.habits / data.fans) + ' had a habit after ' + data.luckSeasons + ' seasons with about 100 lucky goals.' : best && best.goals.all && !isSockRule ? evidence(best) : ''];
      family.forEach(function (fan) { all = all.concat(fan.shares); });
      return ['Goals by pure luck', goals ? count : 'No habits yet.', best ? habitText(best) + '. But the goals were pure luck!' :
        (goals ? '' : 'Each fan does each of six things ' + Math.round(100 * Math.min.apply(null, all)) + ' to ' + percent(Math.max.apply(null, all)) + ' of the time. ') + 'The wheel gives a goal when it stops on orange. It cannot see the fans.'];
    }

    function goTo(newStep) { step = newStep; learner = 0; }
    // The label of the yellow button and what it does, or no action while the visitor has to wait
    function nextStep() {
      var best = oldest(), skipped = learner ? 10 : 1;
      if (step === LUCK && best && best.goals.all && (habits() === FANS || goals > 5)) return ['Why does the habit stay?', function () { goTo(WHY); }];
      if (step === WHY) return ['What if the sock really helps?', function () { goTo(SOCKS); begin(true); }];
      if (step === SOCKS && family[MIA].habit === SOCK) return ['Can fans find out what really helps?', function () { goTo(TEST); }];
      if (step === TEST) return ['Now choose the fans yourself', function () { goTo(FREE); begin(false); }];
      if (isSockRule) return hasSock() && phase === 'watching' ? ['The sock is on: goal!', goal] : ['Wait for Mia’s sock …'];
      return rush ? ['The wheel turns …'] : [skipped > 1 ? 'Skip 10 goals' : 'Skip to the next goal', function () { rush = skipped; }];
    }

    function draw() {
      var isGoal = phase === 'goal', slide = isGoal ? 1 : limit(age * 1.4, 0, 1), joy = isGoal ? limit(Math.min(age * 8, (PARTY - age) * 4), 0, 1) : 0, words = wordsNow(), button = nextStep();
      function between(a, b) { return [a[0] + (b[0] - a[0]) * slide, a[1] + (b[1] - a[1]) * slide]; }
      slide = slide * slide * (3 - 2 * slide);
      setText(title, words[0]);
      setText(news, words[1]);
      setText(more, words[2]);
      news.hidden = !words[1];
      results.hidden = step !== TEST;
      controls.hidden = step !== FREE;
      setText(next, button[0]);
      next.setAttribute('aria-disabled', !button[1]);
      family.forEach(function (fan, n) {
        var most = favourite(fan), card = cards[n];
        card.signs.forEach(function (sign, thing) { reveal(sign, thing === most); });
        setText(card.most, MOST[most]);
        setText(card.share, percent(fan.shares[most]));
        card.bar.style.width = 100 * fan.shown + '%';
        card.box.classList.toggle('fans-habit', fan.habit >= 0);
      });
      scene({ minute: minute, match: match, turn: turn, goals: goals, isYours: isSockRule, isGoal: isGoal, goalAge: age,
        players: now.players.map(function (at, n) { return between(before.players[n], at); }),
        ball: isGoal ? [now.ball[0] + (31 - now.ball[0]) * limit(age * 4, 0, 1), now.ball[1] + (14.5 - now.ball[1]) * limit(age * 4, 0, 1)] : between(before.ball, now.ball),
        fans: family.map(function (fan) { return { amounts: fan.amounts, did: fan.did, joy: joy, note: joy, trust: limit((fan.shown - 0.2) / 0.6, 0, 1), clock: clock }; }) });
      examplePage.press(speeds, learner);
      examplePage.press(rules, isSockRule ? 1 : 0);
    }

    for (n = 2; n <= data.minutes; n += 3) tests.push(watchMatch(data, n, Math.random).picture);
    examplePage.heading(root, data.title, data.problem, 'After every goal, these five fans do more of what they were just doing. But at first nothing they do helps: a wheel of luck gives the goals. What will become of them?');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    player.panels.classList.add('fans-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', '', 'Below: what each fan does most often. A habit is more than ' + percent(data.habit) + ' of the time (white mark).');
    scene = makeScene(left, share);
    row = html(left, 'div', 'fans-cards');
    cards = PEOPLE.map(function (look) {
      var card = { box: html(row, 'div') }, line, track;
      html(card.box, 'b', '', look.name);
      html(card.box, 'small', '', 'most often:');
      card.most = html(card.box, 'span');
      line = html(card.box, 'div');
      track = svg(line, 'svg', { viewBox: '-21 -21 42 42', 'aria-hidden': 'true' });
      card.signs = MOST.map(function (name, thing) { var sign = svg(track, 'g', {}); drawSign(sign, thing); return sign; });
      card.share = html(line, 'strong');
      track = html(card.box, 'i');
      card.bar = html(track, 'i');
      html(track, 'u').style.left = 100 * data.habit + '%';
      return card;
    });

    right = examplePage.panel(player.panels, '#ffd23e', '', '');
    title = right.querySelector('h2');
    news = html(right, 'p', 'fans-news');
    news.setAttribute('aria-live', 'polite');
    more = html(right, 'p', 'fans-more');
    results = html(right, 'div');
    addResults(results, data);
    next = html(right, 'button', 'page-next');
    next.onclick = function () {
      var action = nextStep()[1];
      if (!action) return;
      action();
      player.play();
    };
    controls = html(right, 'div', 'fans-controls');
    speeds = examplePage.buttons(controls, 'Learners', LEARNERS.map(function (one) { return one.name; }), function (chosen) { learner = chosen; begin(isSockRule); player.play(); });
    rules = examplePage.buttons(controls, 'Goals', ['by luck', 'with Mia’s sock'], function (chosen) { begin(chosen === 1); player.play(); });
    html(controls, 'button', '', 'Five new fans').onclick = function () { begin(isSockRule); player.play(); };
    html(right, 'p', 'fans-note', 'Each fan is a small neural network that sees only the TV. It learns in this page, and only from goals.');
    examplePage.reference(root, ['Hungry pigeons were fed by the clock, and six of eight repeated what they happened to be doing: Skinner (1948), ', ['“Superstition” in the pigeon', 'https://doi.org/10.1037/h0055873'],
      '. Staddon and Simmelhag (1971) saw something else in their birds: ', ['The “superstition” experiment', 'https://doi.org/10.1037/h0030305'], '. Of 20 students only 3 got such a habit: Ono (1987), ', ['Superstitious behavior in humans', 'https://doi.org/10.1901/jeab.1987.47-261'], '.']);
    begin(false);
    player.draw();
  }

  return { show: show };
}());
