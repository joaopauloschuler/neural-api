// Shows a waiter and two guests at dinner: dinnerView.show(element, data) is the only entry.
// data is what YouToo.lpr writes. replyOf is its Look and Hear for a guest who has finished learning.
var dinnerView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var ORANGE = 0, BLUE = 1, YOU_TOO = 1, THANK_YOU = 2, EVENING = 0, MEAL = 1;           // the guests; numbers of answers; numbers of sentences
  var NAMES = ['The orange moose', 'The blue moose'], COLOURS = ['#c9500f', '#1f6fc4'];

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function mix(from, to, part) { return from + (to - from) * part; }
  function smooth(part) { part = limit(part, 0, 1); return part * part * (3 - 2 * part); }

  // ---- the guest. tempo: how much slower than usual the waiter speaks

  // What he answers, how many words he knew when he chose it, and the seconds: the choice, his voice, the end of the sentence
  function replyOf(data, network, sentence, tempo) {
    var count = sentence.ends.length, ended = sentence.ends[count - 1] * tempo, seen = new Float32Array(data.words + data.clock + 2);
    var heard = 0, last = 0, tick = 0, now, quiet, outputs, choice, n;
    do {
      now = tick * data.tick;
      while (heard < count && sentence.ends[heard] * tempo <= now + 1e-6) last = sentence.ends[heard++] * tempo;
      quiet = Math.max(0, Math.floor((now - ended) / data.tick));
      seen.fill(0);
      for (n = 0; n < heard; n++) seen[sentence.places[n]] = 1;
      seen[data.words + Math.min(data.clock - 1, Math.max(0, Math.floor((now - last) / data.tick)))] = 1;
      if (quiet > 0) { seen[data.words + data.clock] = 1; seen[data.words + data.clock + 1] = quiet * data.tick; }
      outputs = network(seen);
      choice = 0;
      for (n = 1; n < outputs.length; n++) if (outputs[n] > outputs[choice]) choice = n;
      tick++;
    } while (!choice && now <= ended + data.patience);
    return { answer: choice, heard: heard, start: now, voice: choice ? now + data.planning : Infinity, ended: ended };
  }

  // ---- the picture

  var WIDTH = 720, HEIGHT = 380, DARK = '#23282d', FUR = '#8f5f3d', MUZZLE = '#bd9069', NAVY = '#2b3350', PLACES = [150, 570], WAITER = 360, FLOOR = 366;

  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function ellipse(parent, x, y, rx, ry, fill) { return svg(parent, 'ellipse', { cx: x, cy: y, rx: rx, ry: ry, fill: fill }); }
  function box(parent, x, y, width, height, fill, round) { return svg(parent, 'rect', { x: x, y: y, width: width, height: height, fill: fill, rx: round || 0 }); }
  function show(element, isVisible) { element.setAttribute('visibility', isVisible ? 'inherit' : 'hidden'); }
  function move(element, x, y, more) { element.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function both(parent, draw) { draw(parent); draw(svg(parent, 'g', { transform: 'scale(-1 1)' })); }

  // Returns draw(look, isBlinking, wide): look is [x, y] from -1 to 1, wide is the size of the eyes
  function makeEyes(parent, x, y, size) {
    var eyes = [-x, x].map(function (at) {
      var eye = svg(parent, 'g', {});
      ellipse(eye, 0, 0, size, size, '#fff');
      return { at: at, eye: eye, pupil: ellipse(eye, 0, 0, size * 0.5, size * 0.5, DARK) };
    });
    return function (look, isBlinking, wide) {
      eyes.forEach(function (part) {
        move(part.eye, part.at, y, isBlinking ? ' scale(1 .12)' : ' scale(' + wide.toFixed(2) + ')');
        part.pupil.setAttribute('cx', (size * 0.48 * look[0]).toFixed(2));
        part.pupil.setAttribute('cy', (size * 0.48 * look[1]).toFixed(2));
      });
    };
  }

  function makeMoose(parent, colour) {
    var moose = svg(parent, 'g', {}), head, ears = [], red, cheeks, eyes, brows, mouth, hat, sweat;
    path(moose, 'M-62 112C-62 66 -36 52 0 52C36 52 62 66 62 112Z', colour);
    path(moose, 'M-25 58L0 104L25 58Z', '#fff');
    head = svg(moose, 'g', {});
    both(head, function (side) {
      path(side, 'M12 -30C24 -48 36 -44 43 -54C38 -70 45 -84 51 -90C54 -80 57 -74 62 -70C64 -82 72 -91 79 -93C79 -81 80 -74 83 -67C90 -75 98 -78 105 -76C101 -60 93 -43 74 -35C56 -28 34 -28 18 -20Z', '#dcb77f');
      ears.push(svg(side, 'g', {}));
      ellipse(ears[ears.length - 1], 18, 0, 19, 10, FUR);
      ellipse(ears[ears.length - 1], 19, 1, 12, 5.5, '#d99a8a');
    });
    ellipse(head, 0, -6, 34, 35, FUR);
    ellipse(head, 0, 34, 31, 29, MUZZLE);
    red = svg(head, 'g', { fill: '#ff3b3b' });
    ellipse(red, 0, -6, 34, 35, '#ff3b3b');
    ellipse(red, 0, 34, 31, 29, '#ff3b3b');
    cheeks = svg(head, 'g', {});
    ellipse(cheeks, -24, 11, 9, 6, '#ff5d5d');
    ellipse(cheeks, 24, 11, 9, 6, '#ff5d5d');
    both(head, function (side) { ellipse(side, 11, 25, 5, 3.6, '#5b3b26'); });
    eyes = makeEyes(head, 13, -8, 9.5);
    brows = [line(head, '', '#54351f', 4), line(head, '', '#54351f', 4)];
    mouth = path(head, '', DARK, { stroke: DARK, 'stroke-width': 3, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
    hat = svg(head, 'g', {});
    path(hat, 'M-19 -36C-20 -64 -10 -66 0 -62C10 -66 20 -64 19 -36Z', colour);
    path(hat, 'M-19 -46H19V-38H-19Z', DARK);
    box(hat, -29, -40, 58, 7, colour, 3.5);
    path(hat, 'M15 -44C16 -60 24 -70 33 -72C33 -58 27 -48 15 -44Z', '#ffd23e');
    sweat = path(head, 'M44 -34Q54 -18 44 -15Q34 -18 44 -34Z', '#59bfe6');
    // view: x, y, tilt, look, blinks, wide, blush and droop from 0 to 1, joy from -1 to 1, open from 0 to 1, hat, sweats
    return function (view) {
      var half = 11, y = 45, curve = 6 * view.joy;
      move(moose, view.x, view.y);
      head.setAttribute('transform', 'rotate(' + view.tilt.toFixed(2) + ' 0 50)');
      ears.forEach(function (ear) { move(ear, 28, -20, ' rotate(' + mix(-12, 48, view.droop).toFixed(1) + ')'); });
      red.setAttribute('opacity', (0.5 * view.blush).toFixed(2));
      cheeks.setAttribute('opacity', limit(1.5 * view.blush, 0, 1).toFixed(2));
      eyes(view.look, view.blinks, view.wide);
      brows.forEach(function (brow, k) {
        var side = k ? 1 : -1, high = -23 - 9 * (view.wide - 1) * 3;
        brow.setAttribute('d', 'M' + side * 6 + ' ' + (high - 5 * view.droop).toFixed(1) + 'L' + side * 21 + ' ' + (high + 5 * view.droop).toFixed(1));
      });
      mouth.setAttribute('d', 'M' + -half + ' ' + (y - curve / 2).toFixed(1) + 'Q0 ' + (y + curve + 0.1).toFixed(1) + ' ' + half + ' ' + (y - curve / 2).toFixed(1) + (view.open > 0.02 ? 'Q0 ' + (y + curve + 22 * view.open).toFixed(1) + ' ' + -half + ' ' + (y - curve / 2).toFixed(1) + 'Z' : ''));
      mouth.setAttribute('fill', view.open > 0.02 ? '#7a2430' : 'none');
      move(hat, 0, -view.hat);
      show(sweat, view.sweats);
    };
  }

  // The table hides the lower half of the guest. side: 1 if the waiter stands on the right
  function makeTable(parent, x, side, colour, sign) {
    var table = svg(parent, 'g', { transform: 'translate(' + x + ' 0)' }), flame, lid, food, plate = 58 * side, candle = -80 * side;
    path(table, 'M-122 304L-112 372H112L122 304Z', '#efe9df');
    path(table, 'M-122 304L-119 324Q-100 340 -80 324Q-60 340 -40 324Q-20 340 0 324Q20 340 40 324Q60 340 80 324Q100 340 119 324L122 304Z', colour);
    ellipse(table, 0, 304, 122, 15, '#fff');
    box(table, -68, 334, 136, 34, colour, 8);
    svg(table, 'text', { x: 0, y: 359, 'class': 'dinner-sign' }).textContent = sign;
    box(table, candle - 5, 266, 10, 36, '#fff4d6', 2);
    ellipse(table, candle, 303, 17, 4.5, '#c79a35');
    flame = svg(table, 'g', {});
    path(flame, 'M0 2C-11 -5 -4 -14 0 -25C4 -14 11 -5 0 2Z', '#ffb52e');
    path(flame, 'M0 1C-5 -4 -2 -8 0 -14C2 -8 5 -4 0 1Z', '#fff3b0');
    ellipse(table, plate, 303, 42, 7, '#cfd6dc');
    ellipse(table, plate, 301, 34, 5, '#f8f9fa');
    food = svg(table, 'g', { transform: 'translate(' + plate + ' 300)' });
    path(food, 'M-25 0C-28 -14 -14 -20 -8 -14C-6 -26 10 -26 11 -15C22 -21 29 -9 25 0Z', '#6fae45');
    path(food, 'M-12 0C-14 -9 0 -13 4 -6C10 -12 18 -6 14 0Z', '#97cc62');
    path(food, 'M8 -12L27 -31L20 -9Z', '#ee8130');
    ellipse(food, -12, -10, 6, 6, '#e5484d');
    lid = svg(table, 'g', {});
    path(lid, 'M-35 0C-35 -44 35 -44 35 0Z', '#aeb8c1');
    path(lid, 'M-24 -7C-23 -23 -13 -29 -4 -31C-14 -23 -17 -16 -17 -7Z', '#e7ecf0');
    ellipse(lid, 0, -36, 5, 5, '#8b96a0');
    // view: clock, lift: how far the lid is up, from 0 to 1, light: the size of the flame
    return function (view) {
      move(flame, candle, 266, ' skewX(' + (7 * Math.sin(view.clock * 5 + x)).toFixed(1) + ') scale(' + (view.light * (1 + 0.05 * Math.sin(view.clock * 13))).toFixed(3) + ')');
      move(lid, plate, 300 - 52 * view.lift, ' rotate(' + (16 * side * view.lift).toFixed(1) + ')');
    };
  }

  function makeWaiter(parent) {
    var waiter = svg(parent, 'g', {}), feet, left, right, head, eyes, brows, jaw, bottle, cake;
    feet = [-22, 22].map(function (x) { return ellipse(waiter, x, -3, 23, 8, '#f08c2e'); });
    left = svg(waiter, 'g', {});
    path(left, 'M0 0C-34 10 -46 50 -38 74C-26 66 -10 44 4 24Z', NAVY);
    right = svg(waiter, 'g', {});
    path(right, 'M-2 0C22 4 34 22 56 22L60 32C34 44 8 34 -6 24Z', NAVY);
    ellipse(waiter, 0, -92, 60, 90, NAVY);
    ellipse(waiter, 0, -82, 42, 74, '#fff');
    ellipse(waiter, 0, -96, 3, 3, DARK);
    ellipse(waiter, 0, -74, 3, 3, DARK);
    head = svg(waiter, 'g', {});
    ellipse(head, 0, -196, 43, 38, NAVY);
    ellipse(head, -15, -190, 17, 21, '#fff');
    ellipse(head, 15, -190, 17, 21, '#fff');
    eyes = makeEyes(head, 14, -199, 8.5);
    brows = [line(head, '', '#8f9bc4', 4), line(head, '', '#8f9bc4', 4)];
    jaw = path(head, 'M-13 -184Q0 -160 13 -184Z', '#c9651a');
    path(head, 'M-17 -185Q0 -203 17 -185Q0 -172 -17 -185Z', '#f59b36');
    path(head, 'M0 -178C-10 -170 -22 -168 -30 -181C-31 -167 -14 -157 0 -170C14 -157 31 -167 30 -181C22 -168 10 -170 0 -178Z', DARK);
    path(waiter, 'M0 -152L-24 -164V-139ZM0 -152L24 -164V-139Z', '#d8383f');
    ellipse(waiter, 0, -152, 6, 6, '#a9252c');
    right.tray = svg(right, 'g', { transform: 'translate(58 21)' });
    ellipse(right.tray, 0, 0, 33, 6, '#aeb8c1');
    ellipse(right.tray, 0, -2, 28, 3.5, '#e7ecf0');
    bottle = path(right.tray, 'M-18 -2V-28Q-18 -34 -13 -37V-50H-5V-37Q0 -34 0 -28V-2ZM8 -2V-4H12V-15Q5 -18 6 -30H22Q23 -18 16 -15V-4H20V-2Z', '#3f7d57');
    cake = svg(right.tray, 'g', {});
    box(cake, -20, -24, 40, 22, '#f7b6c6', 4);
    path(cake, 'M-20 -18V-22Q-20 -28 -14 -28H14Q20 -28 20 -22V-18Q15 -10 10 -18Q5 -10 0 -18Q-5 -10 -10 -18Q-15 -10 -20 -18Z', '#fff');
    box(cake, -2, -40, 4, 12, '#338ced');
    path(cake, 'M0 -39C-6 -43 -2 -48 0 -53C2 -48 6 -43 0 -39Z', '#ffb52e');
    // view: x, hop, tilt, look, blinks, open from 0 to 1, brow: how high, wave from 0 to 1, clock, hasCake, stride
    return function (view) {
      move(waiter, view.x, FLOOR - view.hop, ' rotate(' + view.tilt.toFixed(2) + ')');
      feet.forEach(function (foot, k) { foot.setAttribute('cy', (-3 - 9 * Math.max(0, (k ? 1 : -1) * Math.sin(view.stride))).toFixed(1)); });
      move(left, -44, -140, ' rotate(' + (view.wave * (74 + 14 * Math.sin(view.clock * 12))).toFixed(1) + ')');
      move(right, 42, -132 + 1.5 * Math.sin(view.clock * 2));
      eyes(view.look, view.blinks, 1);
      brows.forEach(function (brow, k) {
        var side = k ? 1 : -1, high = -214 - (k ? 7 : 1) * view.brow;
        brow.setAttribute('d', 'M' + side * 7 + ' ' + high.toFixed(1) + 'L' + side * 21 + ' ' + (high + 2).toFixed(1));
      });
      move(jaw, 0, 13 * view.open);
      show(bottle, !view.hasCake);
      show(cake, view.hasCake);
    };
  }

  // A picture on the wall whose eyes can move. Returns draw(look, isBlinking)
  function makePortrait(parent, x, isCook) {
    var frame = svg(parent, 'g', { transform: 'translate(' + x + ' 104)' }), eyes;
    box(frame, -29, -36, 58, 74, '#c79a35', 4);
    box(frame, -23, -30, 46, 62, '#5d7f86');
    path(frame, 'M-21 32Q-20 14 0 14Q20 14 21 32Z', isCook ? '#fff' : '#3c2b45');
    ellipse(frame, 0, 2, 15, 17, isCook ? '#f0c3a0' : '#c9ccd1');
    if (isCook) path(frame, 'M-13 -9V-17C-22 -20 -16 -29 -8 -26C-5 -32 6 -32 8 -26C17 -29 22 -20 13 -17V-9Z', '#fff');
    else both(frame, function (side) { path(side, 'M5 -11L15 -26L14 -6Z', '#c9ccd1'); });
    path(frame, 'M0 8C-5 13 -11 13 -15 7C-13 18 -4 17 0 12C4 17 13 18 15 7C11 13 5 13 0 8Z', isCook ? '#5b3324' : '#7b8087');
    eyes = makeEyes(frame, 6, 0, 5);
    return function (look, isBlinking) { eyes(look, isBlinking, 1); };
  }

  // Returns draw(text, x, y, size, whole): a bubble with its tip at x, y. whole: the text that has to fit in, if it is longer
  function makeBubble(parent, top) {
    var bubble = svg(parent, 'g', { 'class': 'dinner-bubble' }), shape = path(bubble, '', '#fff', { stroke: 'rgba(0,0,0,.25)', 'stroke-width': 1.5 }), says = svg(bubble, 'text', {}), measured = '', half = 0;
    return function (text, x, y, size, whole) {
      var middle, foot;
      show(bubble, size > 0);
      if (size <= 0) return;
      if (measured !== (whole || text)) {
        measured = whole || text;
        setText(says, measured);
        half = says.getComputedTextLength() / 2 + 18;
      }
      middle = limit(x, half + 6, WIDTH - half - 6);
      foot = limit(x, middle - half + 26, middle + half - 26);
      setText(says, text);
      says.setAttribute('x', middle - half + 18); says.setAttribute('y', top + 32);
      shape.setAttribute('d', 'M' + (middle - half) + ' ' + (top + 12) + 'q0 -12 12 -12h' + (2 * half - 24) + 'q12 0 12 12v20q0 12 -12 12H' + (foot + 10) + 'L' + x + ' ' + y + 'L' + (foot - 10) + ' ' + (top + 44) + 'H' + (middle - half + 12) + 'q-12 0 -12 -12Z');
      move(bubble, x * (1 - size), y * (1 - size), ' scale(' + size.toFixed(3) + ')');
    };
  }

  function drawRoom(parent) {
    var x;
    box(parent, 0, 0, WIDTH, HEIGHT, '#efd9ab');
    for (x = 0; x < WIDTH; x += 48) box(parent, x, 0, 22, 262, '#e8cd97');
    box(parent, 0, 254, WIDTH, 90, '#8e5a3c');
    box(parent, 0, 248, WIDTH, 10, '#6f432b');
    for (x = 34; x < WIDTH; x += 82) box(parent, x, 270, 62, 54, '#7d4e33', 4);
    box(parent, 0, 336, WIDTH, 44, '#5a3a2a');
    PLACES.forEach(function (place) {
      ellipse(parent, place, 200, 150, 130, 'rgba(255,240,190,.45)');
      ellipse(parent, place, 374, 124, 7, 'rgba(0,0,0,.25)');
    });
  }

  function makeScene(parent) {
    var picture = svg(parent, 'svg', { 'class': 'dinner-scene', viewBox: '0 0 ' + WIDTH + ' ' + HEIGHT, role: 'img', 'aria-label': 'A penguin waits on two moose, each at a table of his own.' });
    var portraits, waiter, shadow, moose, tables, extras, bubbles, n;
    drawRoom(picture);
    portraits = [makePortrait(picture, 266, true), makePortrait(picture, 454, false)];
    shadow = ellipse(picture, WAITER, FLOOR + 3, 56, 7, 'rgba(0,0,0,.3)');
    waiter = makeWaiter(picture);
    moose = PLACES.map(function (x, k) { return makeMoose(picture, COLOURS[k]); });
    tables = PLACES.map(function (x, k) { return makeTable(picture, x, k ? -1 : 1, COLOURS[k], k ? 'Patient' : 'In a hurry'); });
    extras = { hearts: svg(picture, 'g', {}), confetti: svg(picture, 'g', {}) };
    for (n = 0; n < 6; n++) path(extras.hearts, 'M0 8C-16 -3 -10 -15 0 -7C10 -15 16 -3 0 8Z', '#e8455c');
    for (n = 0; n < 40; n++) box(extras.confetti, -4, -6, 8, 12, ['#e5484d', '#338ced', '#00a888', '#ffd23e', '#b46ad6'][n % 5], 2);
    bubbles = [makeBubble(picture, 66), makeBubble(picture, 66), makeBubble(picture, 8)];
    // view: guests (with bubble: [text, size]), waiter (with bubble: [text, size, whole]), clock, lift, portraits: a look, since: seconds of hearts or confetti
    return function (view) {
      portraits.forEach(function (portrait, k) { portrait([limit(view.portraits[0] + (k ? -0.1 : 0.1), -1, 1), view.portraits[1]], view.clock % 5.3 < 0.12); });
      shadow.setAttribute('cx', view.waiter.x.toFixed(1));
      waiter(view.waiter);
      view.guests.forEach(function (guest, k) {
        moose[k](guest);
        tables[k]({ clock: view.clock, lift: view.lift, light: mix(1, 0.5, guest.droop) });
        bubbles[k](guest.bubble[0], PLACES[k], 134, guest.bubble[1]);
      });
      bubbles[2](view.waiter.bubble[0], view.waiter.x, 122, view.waiter.bubble[1], view.waiter.bubble[2]);
      show(extras.hearts, view.hearts >= 0);
      [].forEach.call(extras.hearts.childNodes, function (heart, k) {
        var age = limit((view.hearts - k * 0.22) / 2, 0, 1);
        move(heart, WAITER + (k % 2 ? 1 : -1) * (40 + 22 * age * k) + 6 * Math.sin(view.clock * 4 + k), 190 - 120 * age, ' scale(' + (1.4 * Math.min(1, 5 * age)).toFixed(2) + ')');
        heart.setAttribute('opacity', limit(3 - 3 * age, 0, 1).toFixed(2));
      });
      show(extras.confetti, view.confetti >= 0 && view.confetti < 4.5);
      [].forEach.call(extras.confetti.childNodes, function (paper, k) {
        move(paper, (k * 173) % WIDTH + 14 * Math.sin(view.clock * 3 + k), -20 + 160 * view.confetti - (k * 61) % 260, ' rotate(' + ((view.confetti * 200 + k * 47) % 360).toFixed(0) + ') scale(1 ' + Math.cos(view.clock * 6 + k).toFixed(2) + ')');
      });
    };
  }

  // ---- the strip: who does what at which second

  var STRIP_LEFT = 58, ROWS = [68, 112], END = 712;

  function makeStrip(parent) {
    var strip = svg(parent, 'svg', { 'class': 'dinner-strip', viewBox: '0 0 720 160', role: 'img' }), hint, inside, now, rows, words, scale, place;
    ellipse(strip, 26, 22, 17, 16, NAVY);
    ellipse(strip, -6 + 26, 24, 7, 9, '#fff'); ellipse(strip, 6 + 26, 24, 7, 9, '#fff');
    path(strip, 'M17 27Q26 18 35 27Q26 35 17 27Z', '#f59b36');
    ROWS.forEach(function (y, k) {
      var icon = svg(strip, 'g', { transform: 'translate(26 ' + (y - 1) + ')' });
      both(icon, function (side) { path(side, 'M5 -8C9 -14 12 -11 13 -20L18 -14L23 -19C23 -9 16 -5 6 -3Z', '#dcb77f'); });
      ellipse(icon, 0, -2, 11, 11, FUR); ellipse(icon, 0, 9, 10, 9, MUZZLE);
      box(icon, -10, -16, 20, 7, COLOURS[k], 3);
    });
    hint = svg(strip, 'text', { x: STRIP_LEFT, y: 29 });
    setText(hint, 'Your words will appear here, and their answers below.');
    inside = svg(strip, 'g', {});

    function measure(text) {
      var probe = svg(inside, 'text', { 'class': 'dinner-said' }), width;
      setText(probe, text);
      width = probe.getComputedTextLength();
      probe.remove();
      return width;
    }
    // Lays out one talk. sentence.words with their ends, and the reply of each guest
    function begin(talk) {
      var latest = Math.max(2.4, talk.isOver), second, from, to, fill, drops;
      inside.textContent = '';
      show(hint, false);
      scale = (END - STRIP_LEFT - Math.max.apply(null, talk.says.map(function (text) { return measure(text ? text + ' ✓' : 'no answer'); })) - 22) / latest;
      place = function (seconds) { return STRIP_LEFT + seconds * scale; };
      for (second = 0; place(second) < END; second++) {
        line(inside, 'M' + place(second) + ' 4V138', 'rgba(255,255,255,.13)', 1.5);
        svg(inside, 'text', { x: Math.max(place(second), 66), y: 156, 'class': 'dinner-time' }).textContent = second + ' s';
      }
      words = talk.sentence.words.map(function (word, k) {
        var text;
        from = place((k ? talk.sentence.ends[k - 1] : 0) * talk.tempo); to = place(talk.sentence.ends[k] * talk.tempo);
        box(inside, from + 1, 6, to - from - 2, 32, '#495057', 5);
        fill = box(inside, from + 1, 6, 0, 32, '#6c757d', 5);
        text = svg(inside, 'text', { x: (from + to) / 2, y: 29, 'class': 'dinner-word' });
        setText(text, word);
        if (text.getComputedTextLength() > to - from - 3) text.style.fontSize = (parseFloat(getComputedStyle(text).fontSize) * (to - from - 3) / text.getComputedTextLength()).toFixed(1) + 'px';
        return { from: from, to: to, end: talk.sentence.ends[k] * talk.tempo, fill: fill, text: text };
      });
      drops = svg(inside, 'g', {});
      rows = talk.replies.map(function (reply, k) {
        var row = { wait: line(inside, '', '#6c757d', 3), drop: line(drops, '', k ? '#6fb1f5' : '#ff9a5e', 2.5), bar: box(inside, 0, ROWS[k] - 15, 0, 30, COLOURS[k], 6), starts: svg(inside, 'text', { y: ROWS[k] + 7, 'class': 'dinner-starts' }),
          pill: box(inside, 0, ROWS[k] - 17, 0, 34, COLOURS[k], 8), text: svg(inside, 'text', { y: ROWS[k] + 7, 'class': 'dinner-said' }) };
        row.wait.setAttribute('stroke-dasharray', '1 9');
        row.bar.setAttribute('opacity', 0.55);
        return row;
      });
      now = line(inside, '', '#fff', 2);
    }
    // seconds: how much of the talk is over; marks: the text behind each answer
    function draw(talk, seconds, marks) {
      if (!talk) return;
      words.forEach(function (word, k) {
        var isKnown = seconds >= word.end && k < talk.replies[ORANGE].heard;
        word.fill.setAttribute('width', limit(place(seconds) - word.from - 2, 0, word.to - word.from - 2).toFixed(1));
        word.fill.setAttribute('fill', isKnown ? COLOURS[ORANGE] : '#6c757d');
        show(word.text, place(seconds) > (word.from + word.to) / 2);
      });
      rows.forEach(function (row, k) {
        var reply = talk.replies[k], until = Math.min(seconds, reply.answer ? reply.start : talk.isOver), hasBegun = !!reply.answer && seconds >= reply.start, speaks = hasBegun && seconds >= reply.voice, width;
        row.wait.setAttribute('d', 'M' + place(0) + ' ' + ROWS[k] + 'H' + place(until).toFixed(1));
        row.drop.setAttribute('d', hasBegun ? 'M' + place(reply.start) + ' 4V' + (ROWS[k] + 15) : '');
        width = hasBegun ? place(Math.min(seconds, reply.voice)) - place(reply.start) : 0;
        row.bar.setAttribute('x', place(reply.start)); row.bar.setAttribute('width', width.toFixed(1));
        setText(row.starts, width > 84 ? talk.planning : '');
        row.starts.setAttribute('x', place((reply.start + (reply.answer ? reply.voice : reply.start)) / 2));
        setText(row.text, speaks ? talk.says[k] + marks[k] : !reply.answer && seconds >= talk.isOver ? 'no answer' : '');
        row.text.setAttribute('x', place(reply.answer ? reply.voice : talk.isOver) + 10);
        show(row.pill, speaks);
        if (speaks) { row.pill.setAttribute('x', place(reply.voice)); row.pill.setAttribute('width', (row.text.getComputedTextLength() + 20).toFixed(1)); }
      });
      now.setAttribute('d', seconds < talk.isOver + 0.7 ? 'M' + place(seconds).toFixed(1) + ' 2V138' : '');
    }
    return { begin: begin, draw: draw, name: function (text) { strip.setAttribute('aria-label', text); } };
  }

  // ---- the page

  function quoted(text) { return '“' + text + '”'; }
  function curly(text) { return text.replace(/"([^"]*)"/g, '“$1”'); }                       // the program writes straight quotes
  function sentenceText(sentence) { return sentence.words.join(' ') + sentence.sign; }
  function rightText(right) { return (right > 99 && right < 99.95 ? right.toFixed(1) : Math.round(right)) + ' of 100 answers right'; }

  function showPage(root, data) {
    var networks = data.guests.map(function (guest) { return exampleNet.load(guest.net); }), talk = null, step = 'start', isByKey = false, seconds = 0, clock = 2, walk = examplePage.prefersStillness() ? 1 : 0, lift = 0;
    var left, story, tests, scene, strip, stripBox, say, name, lesson, reason, choices, next, player, part;
    data.sentences.forEach(function (sentence) { sentence.sign = sentence.words[0] === 'How' ? '?' : '!'; });

    function begin(n) {
      var sentence = data.sentences[n], tempo = 1 + data.tempo * (2 * Math.random() - 1), replies = networks.map(function (network) { return replyOf(data, network, sentence, tempo); });
      var ended = replies[0].ended;
      talk = { number: n, planning: data.planning + ' s', sentence: sentence, tempo: tempo, replies: replies, ended: ended, says: replies.map(function (reply) { return reply.answer ? data.answers[reply.answer] + '!' : ''; }) };
      // when each has understood what was said and what he answered
      talk.knows = replies.map(function (reply) { return reply.answer ? Math.max(ended, reply.voice) + 0.5 : ended + data.patience; });
      talk.isOver = Math.max.apply(null, replies.map(function (reply) { return reply.answer ? Math.max(ended, reply.voice) : ended + data.patience; }));
      seconds = 0; walk = 1;
      tell('You say ' + quoted(sentenceText(sentence)), '', '');
      strip.begin(talk);
      strip.name(sentence.words.join(' ') + '. ' + replies.map(function (reply, k) {
        return NAMES[k] + (reply.answer ? ' chooses ' + quoted(talk.says[k]) + ' after ' + reply.start.toFixed(1) + ' s and speaks after ' + reply.voice.toFixed(1) + ' s.' : ' does not answer.');
      }).join(' '));
      if (player.isPlaying()) player.draw(); else player.play();
      stripBox.scrollIntoView({ block: 'nearest' });                                                    // on a small screen it may be below the edge
    }
    function tell(title, text, why) { setText(name, title); setText(lesson, text); setText(reason, why); }
    function advance(passed, realSeconds) {
      clock += realSeconds;
      walk = Math.min(1, walk + realSeconds / 1.8);
      lift = limit(lift + (talk && talk.number === MEAL && seconds > talk.sentence.ends[1] * talk.tempo ? 3 : -3) * realSeconds, 0, 1);
      if (talk) seconds += seconds < talk.isOver + 0.7 ? passed : realSeconds;                           // slow motion is for the talk only
    }

    function isRight(k) { return talk.replies[k].answer === talk.sentence.right; }
    function hasNoRightAnswer() { return !talk.sentence.right; }
    // From 0 to 1: how embarrassed guest k is now
    function shameOf(k) {
      var since = talk ? seconds - talk.knows[k] : -1;
      if (since < 0 || hasNoRightAnswer() || isRight(k)) return 0;
      return smooth(since / 0.7) * mix(1, 0.35, smooth((since - 6) / 2));
    }

    function guestView(k, shames) {
      var reply = talk && talk.replies[k], toWaiter = k ? -1 : 1, shame = shames[k], since = talk ? seconds - talk.knows[k] : -1, isGlad = since > 0 && since < 3 && !shame, isShy = isGlad && hasNoRightAnswer();
      var isStarting = !!reply && !!reply.answer && seconds >= reply.start && seconds < reply.voice, speaks = !!reply && seconds >= reply.voice && seconds < reply.voice + 0.7, isListening = !!talk && since < 0;
      var look = [0.75 * toWaiter, -0.35], fidget = k === ORANGE && !isListening && !shame;
      if (shame) look = since < 0.9 ? [0, 0] : [-0.9 * toWaiter * Math.cos((since - 0.9) * 1.1), 0.55];
      else if (shames[1 - k] > 0.3) look = [toWaiter, 0.1];
      else if (fidget && clock % 6 > 4.4) look = [0.2, 0.9];
      return { x: PLACES[k] + (isListening && k === ORANGE ? 5 : 0), y: 205 + 16 * shame + 1.5 * Math.sin(clock * 2 + k) - (isGlad ? 5 * Math.abs(Math.sin(since * 6)) : 0), tilt: isStarting ? 4 * toWaiter : speaks ? 5 * Math.sin(seconds * 14) : shame ? -5 * toWaiter * shame : 1.5 * Math.sin(clock * 1.3 + 2 * k),
        look: look, blinks: !shame && (clock + k * 1.7) % 3.9 < 0.13, wide: shame ? mix(1.35, 1.1, smooth(since - 1)) : isStarting ? 1.12 : 1, blush: Math.max(shame, isShy ? 0.6 * smooth(since * 2) : 0), droop: shame,
        joy: shame ? -1 : isGlad ? 1.4 : speaks || isStarting ? 1 : 0.5, open: speaks ? 0.4 + 0.6 * Math.abs(Math.sin((seconds - reply.voice) * 13)) : isStarting ? 0.5 * (seconds - reply.start) / data.planning : 0,
        hat: talk && talk.sentence.words[talk.sentence.words.length - 1] === 'hat' && since > 0 && since < 2 ? 14 * Math.abs(Math.sin(since * 5)) : 0, sweats: shame > 0.5,
        bubble: isStarting ? ['…', 0.35 + 0.65 * smooth((seconds - reply.start) / data.planning)] : speaks || (reply && seconds >= reply.voice && since < 4) ? [talk.says[k], 1] : ['', 0] };
    }
    function spokenText() {
      return talk.sentence.words.map(function (word, k) {
        var from = k ? talk.sentence.ends[k - 1] : 0, share = (seconds / talk.tempo - from) / (talk.sentence.ends[k] - from);
        return word.slice(0, Math.max(0, Math.ceil(word.length * Math.min(1, share * 1.3))));
      }).filter(Boolean).join(' ') + (seconds >= talk.ended ? talk.sentence.sign : '');
    }
    function waiterView(shames) {
      var isWalking = walk < 1, isSpeaking = !!talk && seconds < talk.ended, worst = shames[ORANGE] >= shames[BLUE] ? ORANGE : BLUE, isStunned = shames[worst] > 0.3, since = talk ? seconds - talk.isOver - 0.5 : -1, bubble = ['', 0];
      if (talk && seconds < talk.isOver + 0.9) bubble = [spokenText(), 1, talk.sentence.words.join(' ') + talk.sentence.sign];
      else if (isStunned && since < 5) bubble = ['.'.repeat(1 + Math.floor(limit((since - 0.4) * 2, 0, 2))), 1, '...'];
      return { x: mix(-90, WAITER, walk), hop: isWalking ? 7 * Math.abs(Math.sin(walk * 20)) : 0, stride: isWalking ? walk * 20 : 0, tilt: isWalking ? 5 * Math.sin(walk * 20) : 1.2 * Math.sin(clock * 1.7), clock: clock,
        look: isStunned ? [worst ? 0.9 : -0.9, 0.2] : isSpeaking ? [0.8 * Math.sin(seconds * 3), 0.1] : [0.5 * Math.sin(clock * 0.9), 0], blinks: (clock + 1) % 4.3 < 0.13,
        open: isSpeaking ? Math.abs(Math.sin(seconds * 15)) : 0, brow: isStunned ? 1 : isSpeaking ? 0.6 : 0, wave: isSpeaking ? smooth(seconds * 5) : talk ? 1 - smooth((seconds - talk.ended) * 3) : 0,
        hasCake: !!talk && talk.sentence.words[1] === 'birthday', bubble: bubble };
    }

    function isTalking() { return !!talk && seconds < Math.max(talk.knows[0], talk.knows[1]); }
    function heardAll(k) { return !!talk.replies[k].answer && talk.replies[k].heard === talk.sentence.words.length; }
    function lastWord() { return quoted(talk.sentence.words[talk.sentence.words.length - 1]); }

    // What the guests said, and whether it was right
    function verdictText() {
      var first = talk.replies[ORANGE], second = talk.replies[BLUE], later = second.voice - first.voice;
      function said(k) {
        var isAboutFood = talk.number === MEAL && talk.replies[k].answer === YOU_TOO;
        if (!talk.replies[k].answer) return NAMES[k] + ' does not answer.';
        return NAMES[k] + ' says ' + quoted(talk.says[k]) + (hasNoRightAnswer() ? '.' : isRight(k) ? ' and is right.' : ' and is wrong' + (isAboutFood ? ': you are the waiter, you do not eat.' : '.'));
      }
      if (first.answer && first.answer === second.answer && (hasNoRightAnswer() || isRight(ORANGE)))
        return 'Both say ' + quoted(talk.says[0]) + (hasNoRightAnswer() ? '.' : ', and that is right.') + (later > 0.05 ? ' The orange moose speaks ' + later.toFixed(1) + ' s earlier.' : '');
      return said(ORANGE) + ' ' + said(BLUE) + (first.answer && second.answer && later > 0.05 ? ' He speaks ' + later.toFixed(1) + ' s later.' : '');
    }
    // Why: what the orange moose had heard when he chose, and what the blue moose did instead
    function reasonText() {
      var first = talk.replies[ORANGE], words = talk.sentence.words, isGuess = talk.number === MEAL && first.answer === YOU_TOO && !heardAll(ORANGE), text;
      if (hasNoRightAnswer()) return 'Neither moose ever heard ' + quoted(sentenceText(talk.sentence)) + ' in his practice, so no answer counts as right.' +
        (first.answer === THANK_YOU && talk.replies[BLUE].answer === THANK_YOU ? ' For every sentence with “I love” that they know, “Thank you!” was right.' : '') +
        (heardAll(BLUE) ? ' Waiting for the last word does not help here.' : '');
      if (!first.answer) return '';
      if (heardAll(ORANGE)) return heardAll(BLUE) ? 'Both heard the whole sentence before they chose an answer.' : 'The orange moose heard the whole sentence before he chose his answer.';
      text = (isGuess ? 'Silence costs the orange moose points, so he' : 'The orange moose') + ' chose his answer ' + (first.heard ? 'after ' + quoted(words.slice(0, first.heard).join(' ') + ' …') + ', ' : '') +
        'before he heard ' + quoted(words.slice(first.heard).join(' ')) + '.';
      if (isGuess) text += ' “You too!” is right for ' + data.share + ' of 100 sentences that begin with “Enjoy your”.';
      if (heardAll(BLUE) && isRight(BLUE) && !isRight(ORANGE)) text += isGuess ? ' The blue moose can wait for free, so he waited for ' + lastWord() + '.' : ' The blue moose waited for ' + lastWord() + '.';
      return text;
    }

    // The yellow button: the next step of the story
    function nextText() {
      return { start: 'Say “Enjoy your evening!”', evening: 'Now say “Enjoy your meal!”', meal: 'Say something else', choice: 'How often are they right?', test: '' }[step];
    }
    function goOn(event) {
      isByKey = event.detail === 0;
      if (step === 'start') { step = 'evening'; begin(EVENING); }
      else if (step === 'evening') { step = 'meal'; begin(MEAL); }
      else if (step === 'meal') { step = 'choice'; tell('What do you say?', 'Choose a sentence.', ''); choices.hidden = false; player.draw(); }
      else {
        step = 'test';
        tell('What do you say?', 'The other box shows the result of a test. You can go on talking to them.', '');
        tests.hidden = false;
        player.draw();
        tests.scrollIntoView({ block: 'nearest' });
      }
    }
    function draw() {
      var shames = [shameOf(ORANGE), shameOf(BLUE)], isAnybody = Math.max(shames[0], shames[1]) > 0.3, wasHidden = next.style.visibility === 'hidden', wanted = talk && talk.sentence.words.join(' ');
      scene({ clock: clock, guests: [guestView(ORANGE, shames), guestView(BLUE, shames)], waiter: waiterView(shames), lift: smooth(lift), portraits: isAnybody ? [shames[0] >= shames[1] ? -1 : 1, 0.7] : [0.7 * Math.sin(clock * 0.6), 0],
        hearts: wanted === 'I love you' && seconds > talk.sentence.ends[0] ? seconds - talk.sentence.ends[0] : -1, confetti: wanted === 'Happy birthday' ? seconds : -1 });
      strip.draw(talk, seconds, [ORANGE, BLUE].map(function (k) { return !talk || hasNoRightAnswer() || seconds < talk.knows[k] ? '' : isRight(k) ? ' ✓' : ' ✗'; }));
      examplePage.press(say, talk ? talk.number : -1);
      if (talk && !talk.isTold && !isTalking()) { talk.isTold = true; tell('You said ' + quoted(sentenceText(talk.sentence)), verdictText(), reasonText()); }
      setText(next, nextText());
      next.hidden = step === 'test';
      next.style.visibility = isTalking() ? 'hidden' : '';
      if (wasHidden && !isTalking() && isByKey) { isByKey = false; next.focus({ preventScroll: true }); }
    }

    examplePage.heading(root, curly(data.title), data.problem, 'You are the waiter. Your guests are an orange moose and a blue moose, each a small neural network that hears you word by word.');
    player = examplePage.endlessPlayer(root, { speeds: [1, 0.25], speedNames: ['Real time', 'Slow motion'], speed: 1, advance: advance, draw: draw });
    player.panels.classList.add('dinner-panels');
    left = html(player.panels, 'section', 'page-panel dinner-room');
    left.style.setProperty('--own', 'var(--orange)');
    scene = makeScene(left);
    stripBox = html(left, 'div');
    strip = makeStrip(stripBox);
    html(left, 'p', 'dinner-note', 'After a moose has chosen his answer, ' + data.planning + ' s pass before he speaks. Orange words: what the orange moose had heard when he chose.');
    left.appendChild(root.querySelector('.page-bar'));                                                   // pause and speed are less important than the story

    story = html(player.panels, 'section', 'page-panel dinner-story');
    story.style.setProperty('--own', '#ffd23e');
    name = html(story, 'h2');
    lesson = examplePage.lesson(story);
    reason = html(story, 'p', 'dinner-reason');
    reason.setAttribute('aria-live', 'polite');
    choices = html(story, 'div', 'dinner-say');
    choices.hidden = true;
    say = examplePage.buttons(choices, 'What do you say?', data.sentences.map(sentenceText), function (n) { isByKey = false; begin(n); });
    next = html(story, 'button', 'page-next');
    next.onclick = goOn;
    tell('Serve them', 'Both moose hear you at the same moment. First comes a wish that is easy to answer.', '');

    tests = html(player.panels, 'section', 'page-panel dinner-test');
    tests.style.setProperty('--own', 'var(--blue)');
    tests.hidden = true;
    html(tests, 'h2', '', 'How often are they right?');
    part = html(tests, 'div', 'dinner-tests');
    ['The orange moose loses ' + data.silence + ' points for each second of silence.', 'Silence costs the blue moose nothing.'].forEach(function (rule, k) {
      var card = html(part, 'p');
      card.style.setProperty('--own', COLOURS[k]);
      html(card, 'b', '', rightText(data.guests[k].right));
      card.append(rule);
    });
    html(tests, 'p', 'dinner-moral', curly(data.follows));
    html(tests, 'p', 'dinner-note', 'A right answer brings 1 point. Each moose practised with ' + data.talks.toLocaleString('en-US') + ' sentences. We chose how often each sentence comes; a synthetic voice gave the length of the words.');
    examplePage.reference(root, ['People need about 0.6 s to plan even one word, so they begin before the other one has finished: S. C. Levinson and F. Torreira (2015), ', ['Timing in turn-taking and its implications for processing models of language', 'https://www.frontiersin.org/articles/10.3389/fpsyg.2015.00731/full'], ', Frontiers in Psychology.']);
    player.draw();
  }

  return { show: showPage };
}());
