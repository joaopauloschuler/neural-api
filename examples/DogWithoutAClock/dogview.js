// Shows a dog in a flat who smells how long you have been away: dogView.show(element, data) is the only entry.
// data is what DogWithoutAClock.lpr writes. newDay, sense and the decisions are those of its NewDay, Sense and Choose.
var dogView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var LEAVES = 8, NOON = 13, DAY = 24, SOFA = 0, DOOR = 1;                       // hours; places

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }

  // ---- the simulation. bell() has the mean 0 and the deviation 1

  function bell() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }

  function newDay() {
    var random = Math.random;
    return { yours: 0.93 + 0.14 * random(), coffee: 0.3 + 0.7 * random(), soup: random() < 0.5 ? 0.5 + 0.5 * random() : 0, soupAt: 6 + 5 * random(),
      light: 8 + 8 * random(), cloud: 0.2 + 0.8 * random(), comes: random() < 0.85 ? 9 + 0.17 * bell() : 9 + 3 * random(), shirt: 0, shirtAt: Infinity, blindsAt: Infinity };
  }

  // What is in the flat some hours after you left: your smell, coffee, soup, light. The dog gets it with small errors.
  function world(data, day, hours) {
    var hour = (LEAVES + hours) % DAY, fromNoon = (hour - NOON) / day.light;
    return [day.yours * Math.exp(-hours / data.fades) + (hours >= day.shirtAt ? day.shirt * Math.exp(-(hours - day.shirtAt) / data.fades) : 0),
      day.coffee * Math.exp(-hours / data.coffee), day.soup * Math.exp(-Math.pow(hours % DAY - day.soupAt, 2)),
      Math.abs(fromNoon) < 0.5 && hours < day.blindsAt ? day.cloud * Math.cos(fromNoon * Math.PI) : 0];
  }
  function sense(data, day, hours, bell) {
    var real = world(data, day, hours);
    return [real[0] * (1 + 0.02 * bell()) + 0.001 * bell(), real[1] + 0.03 * bell(), real[2] + 0.05 * bell(), real[3] + 0.05 * bell()];
  }

  // One day until you come home. advance() lets the dog choose a place every five minutes; places keeps his choices.
  function makeVisit(data, net, day, bell) {
    var visit = { day: day, hours: 0, isHome: false, places: [], atDoor: 0 };
    function decide() {
      var worth = net(sense(data, day, (visit.places.length + 1) * data.tick, bell)), place = worth[DOOR] > worth[SOFA] ? DOOR : SOFA;
      visit.places.push(place);
      visit.atDoor += place;
    }
    visit.place = function () { return visit.places.length ? visit.places[visit.places.length - 1] : SOFA; };
    visit.advance = function (hours) {
      if (visit.isHome) return;
      visit.hours = Math.min(day.comes, visit.hours + hours);
      while ((visit.places.length + 1) * data.tick <= visit.hours && (visit.places.length + 1) * data.tick < day.comes) decide();
      visit.isHome = visit.hours >= day.comes;
    };
    visit.comeHome = function () {
      if (!visit.places.length) decide();
      day.comes = visit.hours = Math.max(visit.hours, data.tick);
      visit.isHome = true;
    };
    return visit;
  }

  // ---- the picture

  var DARK = '#2b2024', FUR = '#c98645', PATCH = '#8a5228', CREAM = '#fbeed8', PINK = '#ff8fba', BROWN = '#a8703f', GREEN = '#7fc46a', YELLOW = '#ffd84a';
  var AT_SOFA = 128, AT_DOOR = 496, SEAT = 296, FLOOR = 390, WISPS = 90, FULL = 70;                       // 70 wisps are the smell of the morning
  var STAND = [0, -46, 0, 46, -82, 0, 27, 0, -29, 0], SIT = [-6, -41, -50, 22, -101, -3, 27, 0, -14, 0], LIE = [0, -20, 0, 47, -22, 9, 47, -5, -22, -5];

  function move(e, x, y, more) { e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function fade(e, opacity) { e.setAttribute('opacity', limit(opacity, 0, 1).toFixed(3)); }
  function reveal(e, isVisible) { e.setAttribute('visibility', isVisible ? 'visible' : 'hidden'); }
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function circle(parent, x, y, r, fill) { return svg(parent, 'circle', { cx: x, cy: y, r: r, fill: fill }); }
  function box(parent, x, y, width, height, fill, radius) { return svg(parent, 'rect', { x: x, y: y, width: width, height: height, fill: fill, rx: radius || 0 }); }
  function words(parent, x, y, className) { return svg(parent, 'text', { x: x, y: y, 'text-anchor': 'middle', 'class': className || '' }); }

  // The window with its sky. Returns draw(hour, how clear it is, hours of daylight, how far the blinds are down: 0 to 1).
  function makeWindow(parent) {
    var view = svg(parent, 'svg', { x: 58, y: 34, width: 144, height: 142, viewBox: '0 0 144 142' }), night, blue, grey, sun, blinds, n;
    box(view, 0, 0, 144, 142, '#8fd0f5');
    blue = svg(view, 'g', {});
    sun = circle(blue, 0, 0, 17, '#ffd84a');
    grey = svg(view, 'g', {});
    box(grey, 0, 0, 144, 142, '#a9b6c1');
    path(grey, 'M-6 60Q4 30 34 40Q52 16 78 38Q112 26 116 56Q136 60 130 76H-6Z', '#d5dde3');
    night = svg(view, 'g', {});
    box(night, 0, 0, 144, 142, '#17223f');
    for (n = 0; n < 14; n++) circle(night, 8 + n * 47 % 132, 8 + n * 31 % 78, 1 + n % 3 * 0.5, '#fff');
    path(night, 'M112 18A17 17 0 1 0 126 42A14 14 0 0 1 112 18Z', '#fdf3c4');
    path(view, 'M0 142V112H18V96H40V118H58V88H70L82 76L94 88V120H112V104H144V142Z', '#39465a');
    blinds = svg(view, 'g', {});
    for (n = 0; n < 12; n++) box(blinds, 0, n * 12, 144, 11, n % 2 ? '#d9c7a4' : '#e6d6b6');
    path(parent, 'M58 34H202V176H58ZM130 34V176M58 105H202', 'none', { stroke: '#f6efe2', 'stroke-width': 8 });
    box(parent, 48, 174, 164, 9, '#f6efe2', 3);
    return function (hour, clearness, length, down) {
      var u = (hour - NOON) / length;
      move(sun, 72 + 120 * u, 116 - 88 * Math.cos(Math.PI * limit(u, -0.7, 0.7)));
      fade(night, 2 * (Math.abs(hour - NOON) - length / 2));                      // stars only before sunrise and after sunset
      move(blinds, 0, -144 * (1 - down));
      fade(grey, 1.15 - 1.3 * clearness);
    };
  }

  function makeRoom(parent) {
    var beam, n;
    box(parent, 0, 0, 720, 352, '#6f8f98');
    for (n = 0; n < 18; n++) box(parent, n * 40 + 8, 0, 16, 352, '#698891');
    box(parent, 0, 336, 720, 94, '#b98352');
    path(parent, 'M0 366H720M0 398H720', 'none', { stroke: '#a37143', 'stroke-width': 2.5 });
    box(parent, 0, 330, 720, 9, '#f0e6d4');
    beam = path(parent, '', '#fff3bf');
    box(parent, 324, 118, 74, 66, '#f6efe2', 4);                                 // a photo of the two
    box(parent, 331, 125, 60, 52, '#b9dbe6');
    circle(parent, 350, 147, 9, '#efc09a');
    path(parent, 'M340 147Q340 134 350 134Q360 134 360 147Q356 140 350 141Q344 140 340 147ZM337 177Q338 158 350 158Q362 158 363 177Z', '#4a3026');
    path(parent, 'M341 160H359V165H341Z', PINK);
    circle(parent, 373, 158, 9, FUR);
    path(parent, 'M365 152Q360 160 364 167ZM381 152Q386 160 382 167ZM363 177Q364 168 373 168Q382 168 383 177Z', PATCH);
    circle(parent, 373, 161, 3, DARK);
    box(parent, 452, 34, 50, 34, '#dfe5e6', 4);                                  // the air vent to the neighbour
    path(parent, 'M459 43H495M459 51H495M459 59H495', 'none', { stroke: '#7d8b90', 'stroke-width': 4 });
    path(parent, 'M334 292L328 352M404 292L410 352', 'none', { stroke: '#7a4a2b', 'stroke-width': 8 });       // the breakfast table
    box(parent, 314, 284, 110, 11, '#96603a', 4);
    path(parent, 'M344 284H372L376 262H340ZM376 266Q388 266 386 273Q384 279 373 278', '#fff', { stroke: '#d5d9dc', 'stroke-width': 2 });
    path(parent, 'M390 282Q394 270 404 272Q414 274 415 282Z', '#e0a04a');
    path(parent, 'M30 214Q30 196 48 196H222Q240 196 240 214V310H30Z', '#c9563f');                                // the sofa
    path(parent, 'M135 200V290', 'none', { stroke: '#ad4532', 'stroke-width': 4 });
    path(parent, 'M40 358V372M230 358V372', 'none', { stroke: '#5d3723', 'stroke-width': 9 });
    box(parent, 26, 290, 218, 70, '#b84a35', 8);
    box(parent, 40, 284, 190, 24, '#dc6a50', 9);
    box(parent, 12, 246, 30, 114, '#dc6a50', 13);
    box(parent, 228, 246, 30, 114, '#dc6a50', 13);
    return function (hour, light) {
      var lean = 26 * (NOON - hour);
      beam.setAttribute('d', 'M' + (330 + lean) + ' 339H' + (450 + lean) + 'L' + (480 + 1.6 * lean) + ' 430H' + (330 + 1.6 * lean) + 'Z');
      fade(beam, 0.5 * light);
    };
  }

  // The doorway with you in it, and the door in front.
  function makeDoorway(parent) {
    var you, door, arms, smile;
    box(parent, 566, 132, 112, 206, '#f6efe2', 3);
    box(parent, 575, 141, 94, 197, '#e8c98f');
    box(parent, 575, 318, 94, 20, '#a5713f');
    you = svg(parent, 'g', {});
    path(you, 'M-13 0V-60H-2V0ZM2 0V-60H13V0Z', '#39424c');
    path(you, 'M-16 2Q-16 -7 -6 -7H-1V2ZM16 2Q16 -7 6 -7H1V2Z', DARK);
    path(you, 'M-23 -48Q-26 -118 0 -120Q26 -118 23 -48Q0 -42 -23 -48Z', '#3a77b8');
    arms = line(you, '', '#3a77b8', 11);
    path(you, 'M-24 -128Q-26 -172 0 -172Q26 -172 24 -128Q14 -118 0 -118Q-14 -118 -24 -128Z', '#4a3026');
    path(you, 'M-17 -143Q-17 -122 0 -121Q17 -122 17 -143Q14 -158 -4 -157Q-14 -156 -17 -143Z', '#efc09a');
    circle(you, -8, -140, 2.4, DARK);
    circle(you, 6, -140, 2.4, DARK);
    smile = line(you, '', DARK, 2.2);
    path(you, 'M-20 -122Q0 -112 20 -122L21 -112Q0 -101 -21 -112ZM6 -110L16 -76L5 -74L-3 -108Z', PINK);
    move(you, 620, 338);
    door = svg(parent, 'g', {});
    box(door, -94, -197, 94, 197, '#e2a33c');
    path(door, 'M-82 -184H-12V-108H-82ZM-82 -92H-12V-14H-82Z', 'none', { stroke: '#bf8226', 'stroke-width': 4 });
    circle(door, -83, -99, 5, '#fff3d0');
    path(parent, 'M590 372Q590 362 604 362H616Q622 366 618 374H594ZM632 380Q632 370 646 370H658Q664 374 660 382H636Z', PINK);     // your slippers
    return function (open, isGlad) {
      reveal(you, open > 0.05);
      door.setAttribute('transform', 'translate(669 338) scale(' + (1 - 0.88 * open).toFixed(3) + ' 1)');
      smile.setAttribute('d', isGlad ? 'M-8 -132Q-1 -124 6 -132' : 'M-5 -130H3');
      arms.setAttribute('d', isGlad ? 'M-19 -104L-34 -82L-42 -102M19 -104L32 -80L26 -60' : 'M-19 -104L-26 -62M19 -104L26 -62');
    };
  }

  // The dog looks to the right, with his feet at 0, 0. view: x, y, facing, lie, sit, step, wag, joy, clock, isAsleep.
  function makeDog(parent) {
    var dog = svg(parent, 'g', {}), tail, legs, body, neck, head, eyes, shut, nose, ear, mouth, tongue, collar;
    svg(dog, 'ellipse', { cx: 4, cy: 1, rx: 48, ry: 5, fill: '#000', opacity: 0.16 });
    tail = line(dog, '', FUR, 11);
    legs = [0, 1].map(function () { return line(dog, '', PATCH, 12); });
    neck = line(dog, '', FUR, 27);
    body = svg(dog, 'g', {});
    path(body, 'M-40 0C-42 -22 -20 -22 0 -20C22 -23 42 -20 40 0C38 20 22 19 4 17C-18 20 -38 22 -40 0Z', FUR);
    path(body, 'M-18 -20C-6 -24 12 -22 16 -18C14 -2 -14 0 -18 -20Z', PATCH);
    path(body, 'M10 17C20 6 34 6 39 5C36 18 24 19 10 17Z', CREAM);
    legs = legs.concat([0, 1].map(function () { return line(dog, '', FUR, 13); }));
    legs = legs.concat([0, 1].map(function () { return line(dog, '', CREAM, 13); }));       // the paws in front
    collar = line(dog, '', '#2f8fd8', 8);
    head = svg(dog, 'g', {});
    path(head, 'M-24 2C-26 -20 -10 -29 4 -27C18 -26 25 -14 25 -2C25 14 14 22 0 22C-14 22 -23 16 -24 2Z', FUR);
    path(head, 'M6 -27C18 -25 25 -14 25 -3Q14 4 5 -4Q1 -16 6 -27Z', CREAM);
    path(head, 'M4 6C10 -4 28 -5 40 -3C48 0 46 14 38 17C26 23 8 22 4 6Z', CREAM);
    mouth = line(head, '', DARK, 2.4);
    tongue = path(head, 'M24 17Q30 14 35 15Q38 32 31 33Q24 32 24 17Z', '#f28b94');
    eyes = [[2, -9], [18, -10]].map(function (at) {
      var eye = svg(head, 'g', { transform: 'translate(' + at + ')' });
      svg(eye, 'ellipse', { rx: 6.6, ry: 7.6, fill: '#fff' });
      circle(eye, 2, 0.6, 4.2, DARK);
      circle(eye, 3.4, -1.2, 1.4, '#fff');
      return eye;
    });
    shut = line(head, 'M-5 -8Q1 -3 7 -8M13 -9Q18 -5 23 -9', DARK, 2.6);
    line(head, 'M-3 -21Q2 -24 7 -21M15 -22Q19 -24 23 -20', PATCH, 3);
    nose = svg(head, 'g', {});
    svg(nose, 'ellipse', { rx: 9.5, ry: 7.5, fill: DARK });
    svg(nose, 'ellipse', { cx: -1, cy: -3, rx: 4, ry: 1.8, fill: '#8d7f86' });
    ear = path(head, 'M0 -6C10 0 10 26 0 36C-12 40 -20 22 -16 6C-14 -4 -6 -8 0 -6Z', PATCH);

    return function (view) {
      var stand = 1 - view.lie - view.sit, sniff = Math.max(0, Math.sin(view.clock * 9)) * Math.max(0, Math.sin(view.clock * 1.7));
      var p = STAND.map(function (value, n) { return value * stand + SIT[n] * view.sit + LIE[n] * view.lie; });
      var turn = p[2] * Math.PI / 180, breath = view.lie * 1.3 * Math.sin(view.clock * 2.2), swing = 13 * Math.sin(view.step), bob = stand * 2.5 * Math.abs(Math.sin(view.step));
      function at(x, y) { return [p[0] + x * Math.cos(turn) - y * Math.sin(turn), p[1] - bob + x * Math.sin(turn) + y * Math.cos(turn)]; }
      function leg(n, from, foot, knee) {
        var lift = foot[1] - Math.max(0, stand * 7 * Math.cos(view.step + n * Math.PI));
        legs[n].setAttribute('d', 'M' + from + 'Q' + [(from[0] + foot[0]) / 2 + knee, (from[1] + lift) / 2] + ' ' + foot[0] + ' ' + (lift - 6));
        if (n > 1) legs[n + 2].setAttribute('d', 'M' + (foot[0] + 1) + ' ' + (lift - 6) + 'h' + (5 + 9 * (view.sit * (n === 3 ? 1 : 0) + view.lie)));
      }
      var root = at(-37, -6), rise = 26 * Math.sin(view.clock * (view.joy ? 24 : 10)) * view.wag, front = at(24, 6), back = at(-25, 5);
      move(dog, view.x, view.y - view.hop, ' scale(' + view.facing + ' 1)');
      body.setAttribute('transform', 'translate(' + at(0, 0) + ') rotate(' + p[2] + ') scale(1 ' + (1 + 0.03 * breath) + ')');
      tail.setAttribute('d', 'M' + root + 'Q' + [root[0] - 20, root[1] + 4 * view.lie - 6 * stand] + ' ' + [root[0] - 24 + 8 * view.lie, root[1] - 26 * stand + rise * (0.4 + stand) + 14 * view.lie + 8 * view.sit]);
      leg(0, [front[0] - 7, front[1]], [p[6] - 8 - swing, p[7]], 0);
      leg(1, [back[0] + 9, back[1]], [p[8] + 10 + swing, p[9]], -6 * stand);
      leg(2, front, [p[6] + swing, p[7]], 0);
      leg(3, back, [p[8] - swing, p[9]], 10 * view.sit - 5 * stand);
      neck.setAttribute('d', 'M' + at(26, -4) + 'L' + [p[3] - 6, p[4] + 8 - bob]);
      collar.setAttribute('d', 'M' + [p[3] - 21 + 8 * view.lie, p[4] + 17 - bob] + 'Q' + [p[3] - 8, p[4] + 28 - bob] + ' ' + [p[3] + 5, p[4] + 22 - bob]);
      reveal(collar, view.lie < 0.5);
      move(head, p[3], p[4] - bob + breath, ' rotate(' + (p[5] - 5 * sniff * (1 - view.lie)).toFixed(2) + ')');
      eyes.forEach(function (eye, n) { eye.setAttribute('transform', 'translate(' + (n ? '18 -10' : '2 -9') + ') scale(1 ' + ((view.clock + 1) % 3.7 < 0.12 ? 0.1 : 1) + ')'); reveal(eye, !view.isAsleep); });
      reveal(shut, view.isAsleep);
      move(nose, 41 + sniff, 0 - 1.5 * sniff, ' scale(' + (1 + 0.16 * sniff) + ')');
      move(ear, -13, -10, ' rotate(' + (12 * view.joy * Math.sin(view.clock * 12) + 5 * Math.sin(view.step) * stand) + ')');
      mouth.setAttribute('d', view.joy ? 'M41 7V10Q30 20 14 14' : 'M41 7V10Q34 16 26 12');
      reveal(tongue, view.joy);
    };
  }

  function makeWisps(parent, count, colour, size) {
    var all = [], n;
    for (n = 0; n < count; n++) all.push(line(parent, 'M0 14q-9 -7 0 -14t0 -14', colour, size));
    return all;
  }

  // The smells. shown: how many wisps of yours; those above before come out of the T-shirt, which has lain there for age seconds.
  function makeSmells(parent) {
    var haze = box(parent, 0, 0, 720, 430, PINK), yours = makeWisps(parent, WISPS, PINK, 5.5), coffee = makeWisps(parent, 7, BROWN, 5), soup = makeWisps(parent, 9, GREEN, 5);
    return function (clock, smells, before, age) {
      var shown = smells[0] * FULL, spread = 1 - Math.pow(1 - limit(age / 1.8, 0, 1), 3);
      fade(haze, 0.2 * smells[0]);
      yours.forEach(function (wisp, n) {
        var x = 18 + (n * 263 + 13 * n * n) % 684 + 16 * Math.sin(clock * 0.5 + n), y = 100 + (n * 157) % 290 + 12 * Math.sin(clock * 0.7 + 2.1 * n);
        if (n >= before * FULL) { x = 84 + (x - 84) * spread; y = 280 + (y - 280) * spread; }
        move(wisp, x, y, ' rotate(' + (22 * Math.sin(clock * 0.6 + 1.3 * n)).toFixed(1) + ')');
        fade(wisp, 0.8 * (shown - n));
      });
      coffee.forEach(function (wisp, n) {
        var up = (clock * 0.16 + n / 7) % 1;
        move(wisp, 358 + 14 * Math.sin(3 * up + n), 254 - 96 * up);
        fade(wisp, 1.3 * smells[1] * Math.sin(Math.PI * up));
      });
      soup.forEach(function (wisp, n) {
        var out = (clock * 0.11 + n / 9) % 1;
        move(wisp, 477 + (n % 3 - 1) * 60 * out + 8 * Math.sin(clock + n), 70 + 105 * out);
        fade(wisp, 1.3 * smells[2] * Math.sin(Math.PI * out));
      });
    };
  }

  function makeScene(parent) {
    var picture = svg(parent, 'svg', { 'class': 'dog-scene', viewBox: '0 0 720 430', role: 'img', 'aria-label': 'A flat with a sofa and a door, a dog, and the smells in the air' });
    var room = makeRoom(picture), sky = makeWindow(picture), doorway = makeDoorway(picture), shirt, dark, smells, dog, sleep, time, secret, bubble, back, tip, says, hello, hearts, cover, n;
    shirt = svg(picture, 'g', {});
    path(shirt, 'M-15 -24L-36 -12L-28 4L-19 0L-20 28H20L19 0L28 4L36 -12L15 -24Q0 -14 -15 -24Z', '#ff6fa6', { stroke: '#d9487f', 'stroke-width': 2.5, 'stroke-linejoin': 'round' });
    path(shirt, 'M0 12C-14 2 -8 -8 0 -1C8 -8 14 2 0 12Z', '#fff');
    dog = makeDog(picture);
    dark = box(picture, 0, 0, 720, 430, '#0e1838');
    smells = makeSmells(svg(picture, 'g', { 'stroke-opacity': 0.85 }));
    sleep = words(picture, 0, 0, 'dog-sleep');
    hearts = [0, 1, 2, 3, 4].map(function () { return path(picture, 'M0 10C-18 -4 -10 -16 0 -7C10 -16 18 -4 0 10Z', '#ff5c8d'); });
    box(picture, 222, 14, 216, 76, 'rgba(20,26,34,.78)', 12);
    time = words(picture, 330, 54, 'dog-time');
    secret = words(picture, 330, 79, 'dog-secret');
    bubble = svg(picture, 'g', {});
    tip = path(bubble, '', '#fff');
    back = box(bubble, 0, 0, 10, 42, '#fff', 14);
    says = words(bubble, 0, 0);
    hello = svg(picture, 'g', {});
    path(hello, 'M510 98H712V136H640L630 154L620 136H510Z', '#fff', { stroke: '#fff', 'stroke-width': 8, 'stroke-linejoin': 'round' });
    n = words(hello, 611, 126);
    cover = box(picture, 0, 0, 720, 430, '#0e1838');
    return { draw: function (view) {
      var width = 30 + 13.6 * view.words.length, left = limit(view.dog.x - 20, 12, 708 - width), top = view.dog.y - (view.dog.lie > 0.5 ? 122 : 192), drop = limit(view.shirtAge / 0.45, 0, 1);
      room(view.hour, view.smells[3]);
      sky(view.hour, view.day.cloud, view.day.light, view.blinds);
      doorway(view.open, view.isGlad);
      reveal(shirt, view.isShirt);
      move(shirt, 84 + 260 * (1 - drop), 262 - 150 * (1 - drop) - 90 * Math.sin(Math.PI * drop), ' rotate(' + (-14 + 300 * (1 - drop)).toFixed(1) + ')');
      dog(view.dog);
      fade(dark, view.darkness);
      smells(view.clock, view.smells, view.smellBefore, view.shirtAge);
      reveal(sleep, view.dog.isAsleep);
      setText(sleep, 'zzz'.slice(0, 1 + Math.floor(view.clock * 1.1) % 3));
      move(sleep, view.dog.x + 88, view.dog.y - 56 - 5 * Math.sin(view.clock * 2));
      hearts.forEach(function (heart, n) {
        var up = (view.clock * 0.55 + n / 5) % 1;
        reveal(heart, view.dog.joy);
        move(heart, 520 + n * 26 + 8 * Math.sin(view.clock * 3 + n), 250 - 130 * up);
        fade(heart, 1.6 * Math.sin(Math.PI * up));
      });
      setText(time, view.time);
      setText(secret, view.secret);
      reveal(bubble, view.words);
      back.setAttribute('width', width);
      move(back, left, top);
      move(says, left + width / 2, top + 29);
      setText(says, view.words);
      tip.setAttribute('d', 'M' + (left + 40) + ' ' + (top + 36) + 'H' + (left + 66) + 'L' + (view.dog.x + 34) + ' ' + (top + 62) + 'Z');
      reveal(hello, view.hello);
      setText(n, view.hello);
      fade(cover, view.cover);
    } };
  }

  // ---- the chart: the four things that he notices, and below them a strip that is orange while he is at the door

  function makeChart(parent) {
    var LEFT = 8, WIDTH = 404, BASE = 122, HIGH = 62, chart = svg(parent, 'svg', { 'class': 'dog-chart', viewBox: '0 14 420 154', role: 'img', 'aria-label': 'Your smell, coffee, soup and daylight through the day, and when he was at the door' });
    var area, door, curves, now, labels = [], n, drawn = '';
    area = path(chart, '', PINK, { 'fill-opacity': 0.45 });
    curves = [PINK, BROWN, GREEN, YELLOW].map(function (colour) { return line(chart, '', colour, 3); });
    box(chart, LEFT, 128, WIDTH, 16, 'var(--edge)', 3);
    door = path(chart, '', 'var(--orange)');
    now = path(chart, '', 'none', { stroke: 'var(--ink)', 'stroke-width': 2.5 });
    for (n = 0; n < 5; n++) labels.push(svg(chart, 'text', { y: 162, 'text-anchor': n === 0 ? 'start' : n === 4 ? 'end' : 'middle' }));
    // isKnown: the visitor has seen that your smell matters, so it stands out.
    return function (visit, levelsAt, tick, isKnown) {
      var range = visit.hours <= 12 ? 12 : visit.hours <= 48 ? 48 : 96, day = visit.day, lines = ['', '', '', ''], strip = '', n, last;
      var key = [visit.places.length, visit.isHome, range, day.shirtAt, day.blindsAt, isKnown, day.soupAt].join();
      function x(hours) { return (LEFT + WIDTH * Math.min(range, hours) / range).toFixed(1); }
      function add(hours) { levelsAt(hours).forEach(function (level, k) { lines[k] += (lines[k] ? 'L' : 'M') + x(hours) + ' ' + (BASE - HIGH * level).toFixed(1); }); }
      now.setAttribute('d', 'M' + x(visit.hours) + ' 14V146');
      if (key === drawn) return;
      drawn = key;
      last = Math.ceil(visit.hours / tick);
      for (n = 0; n <= last; n++) add(Math.min(visit.hours, n * tick));
      curves.forEach(function (curve, k) { curve.setAttribute('d', lines[k]); fade(curve, isKnown && k ? 0.5 : 1); });
      area.setAttribute('d', isKnown ? lines[0] + 'V' + BASE + 'H' + LEFT + 'Z' : '');
      visit.places.forEach(function (place, n) { if (place === DOOR) strip += 'M' + x((n + 1) * tick) + ' 128H' + x(Math.min((n + 2) * tick, visit.isHome ? visit.hours : 1e9)) + 'V144H' + x((n + 1) * tick) + 'Z'; });
      door.setAttribute('d', strip);
      labels.forEach(function (label, n) {
        label.setAttribute('x', x(range * n / 4));
        setText(label, range === 12 ? 8 + 3 * n + ':00' : n === 0 ? '8:00' : '+' + range * n / 4 + ' h');
      });
    };
  }

  // ---- the page

  // Hours a second: in the story while he sleeps, when the visitor decides, when something happens, and when you stay away.
  var ASLEEP = 1.6, FREELY = 0.8, SLOW = 0.4, FAST = 4, LANDING = 0.12;
  var AFTERNOON = 7, SPEED = 320, LONGEST = 96, FIVE = 9;                       // hours after you left; units a second
  // The order of the story: the button "Next" leads from one to the following.
  var NORMAL = 0, SHIRT = 1, BLINDS = 2, VISITOR = 3, SEEN_SECONDS = 1.2;
  var PLENTY = 0.2;                                                             // the part of your smell with which he does not expect you yet

  function count(number) { return number.toLocaleString('en-US'); }
  function testText(there, data) { return (100 * there / data.tested).toFixed(1) + ' %'; }
  function percentText(share) { return share > 0 && share < 0.01 ? '< 1 %' : Math.round(100 * share) + ' %'; }
  function clockText(hours) {
    var minutes = Math.floor((LEAVES + hours) * 60 + 1e-6) % 1440;
    return Math.floor(minutes / 60) + ':' + String(minutes % 60).padStart(2, '0');
  }
  function waitText(hours) {
    var minutes = Math.round(hours * 60);
    return minutes < 120 ? minutes + ' minutes' : Math.round(hours) + ' hours';
  }

  function show(root, data) {
    var net = exampleNet.load(data.net), narrow = window.matchMedia('(max-width:820px)'), visit, storyDay, player, left, right, scene, chart, controls, home, shirt, blinds, away, amount, number, lesson, next, question, tests, rows, ending;
    var story = NORMAL, clock = 0, since = 0, choiceAge = 0, place = SOFA, x = AT_DOOR, step = 0, lie = 0, sit = 1, open = 1, down = 0, smellBefore = 9, shirtAge = 9, facing = 1, isAway = false, isFirst = true;

    // The three days of the story are the same sunny day, on which you come at 17:00. Only the T-shirt and the blinds differ.
    function begin() {
      var day = story === VISITOR ? newDay() : Object.assign({}, storyDay);
      if (story === SHIRT) { day.shirt = data.shirt; day.shirtAt = data.shirtAt; }
      if (story === BLINDS) day.blindsAt = 0;
      visit = makeVisit(data, net, day, bell);
      since = choiceAge = lie = 0;
      sit = open = 1;
      down = story === BLINDS ? 1 : 0;
      x = AT_DOOR;
      place = SOFA;
      smellBefore = shirtAge = 9;
      isAway = false;
    }
    function levelsAt(hours) {
      var levels = world(data, visit.day, hours);
      levels[0] /= visit.day.yours;
      return levels;
    }
    function smellAt(hours) { return levelsAt(hours)[0]; }
    function ease(value, aim, most) { return value + limit(aim - value, -most, most); }
    function target() { return place === DOOR ? AT_DOOR : AT_SOFA; }
    function hasShirt() { return visit.hours >= visit.day.shirtAt; }
    function hasBlinds() { return visit.hours >= visit.day.blindsAt; }
    function isSeen(n) { return story > n || (story === n && visit.isHome && since > SEEN_SECONDS); }
    function hoursASecond() {
      if (visit.hours > 12) return SLOW + (FAST - SLOW) * limit((visit.hours - 12) / 6, 0, 1);
      if (story === SHIRT && shirtAge < 3.2) return LANDING;
      if (visit.hours > AFTERNOON || place === DOOR) return SLOW;
      return story === VISITOR ? FREELY : ASLEEP;
    }
    function landShirt() { smellBefore = smellAt(visit.day.shirtAt - 1e-6); shirtAge = 0; }

    function advance(seconds) {
      var hadShirt = hasShirt();
      clock += seconds;
      since += seconds;
      shirtAge += seconds;
      choiceAge += seconds;
      if (!visit.isHome) {
        visit.advance(seconds * hoursASecond());
        if (hasShirt() && !hadShirt) landShirt();
        if (visit.isHome) since = 0;
      }
      if (visit.place() !== place) { place = visit.place(); choiceAge = 0; }
      if (x !== target()) {
        facing = target() > x ? 1 : -1;
        if (lie + sit < 0.5) { x = ease(x, target(), SPEED * seconds); step += 13 * seconds; }
      } else { facing = 1; step = 0; }
      lie = ease(lie, x === AT_SOFA && place === SOFA ? 1 : 0, 3.5 * seconds);
      sit = ease(sit, x === AT_DOOR && place === DOOR && !visit.isHome ? 1 : 0, 3.5 * seconds);
      open = ease(open, visit.isHome ? 1 : 0, 2.2 * seconds);
      down = ease(down, hasBlinds() ? 1 : 0, 2 * seconds);
    }

    function dogWords() {
      if (visit.isHome) return '';
      if (shirtAge > 0.5 && shirtAge < 3.6) return place === SOFA ? 'You have only just left!' : 'You are coming, I know it!';
      if (visit.hours > 20 && place === DOOR) return 'You will come any moment!';
      return choiceAge > 3.4 || visit.hours < 1 || place === SOFA ? '' : 'You will come soon!';
    }
    function homeText() {
      var there = place === DOOR, isPunctual = there && visit.atDoor * data.tick < 3, smell = smellAt(visit.hours), text = 'You came at ' + clockText(visit.hours) + (visit.hours > DAY - LEAVES ? ' on day ' + (Math.floor((LEAVES + visit.hours) / DAY) + 1) : '');
      text += there ? ', and he was at the door! He had waited there for ' + waitText(visit.atDoor * data.tick) + '.' : ', and he missed you' + (hasShirt() || story === NORMAL ? '!' : '.');
      if (story === NORMAL) return text + (isPunctual ? ' But what told him the time?' : there ? '' : ' In the test he was at the door on ' + testText(data.atDoor.normal, data) + ' of the normal days.');
      if (story === BLINDS) return text + (isPunctual && data.atDoor.blinds > 0.8 * data.tested ? ' So he does not need the daylight.' : '');
      if (!data.usesSmell) return text;
      if (there) return text + (smell < PLENTY ? ' So little of your smell means to him: you come soon.' : '');
      if (smell < PLENTY) return text;
      if (hasShirt()) return text + (story === SHIRT ? ' Your smell is his clock: your T-shirt made it' : ' Your T-shirt made your smell') + ' strong again, so to him it was much too early.';
      return text + ' With so much of your smell left, he did not expect you yet.';
    }
    function lessonText() {
      var isLate = visit.hours > AFTERNOON + 1;
      if (visit.isHome) return homeText();
      if (visit.hours > 12 && place === DOOR) {
        return 'He waits at the door, for ' + waitText(visit.atDoor * data.tick) + ' so far. ' + (data.usesSmell ? 'Little smell means to him that you come soon, and now there is almost none. ' : '') + 'In his practice you were always back by 20:00.';
      }
      if (place === DOOR) return x === target() ? 'He waits at the door.' : 'He goes to the door!';
      if (x !== target()) return visit.hours < 2 ? 'You leave at 8:00, and he goes to the sofa.' : 'He goes to the sofa.';
      if (story === NORMAL) return 'A normal, sunny day: you will be back at 17:00. Now he sleeps. Watch when he gets up.';
      if (story === BLINDS) return 'The same day, but with the blinds down. Does he need the daylight?';
      if (hasShirt()) return isLate && !isAway ? 'You will be back at any moment, and he still sleeps.' : 'Your T-shirt is on the sofa. Now the flat smells of you again.';
      if (story === SHIRT) return 'The same day again, but at noon your T-shirt will land on the sofa.';
      return hasBlinds() ? 'The blinds are down, and he sleeps on.' : 'Now you decide. Can you make him miss you?';
    }
    function drawScene() {
      var smells = levelsAt(visit.hours), hour = (LEAVES + visit.hours) % DAY, isGlad = visit.isHome && place === DOOR, jump = limit((x - 205) / 75, 0, 1), day = Math.floor((LEAVES + visit.hours) / DAY) + 1;
      var daylight = smells[3] / visit.day.cloud, joy = isGlad && x === AT_DOOR;
      scene.draw({
        clock: clock, day: visit.day, hour: hour, smells: smells, blinds: down, open: open, isGlad: isGlad || !visit.isHome, isShirt: hasShirt(), shirtAge: shirtAge, smellBefore: smellBefore,
        darkness: 0.5 * (1 - limit(2.5 * daylight, 0, 1)) * (visit.isHome ? 1 - 0.8 * open : 1), cover: isFirst ? 0 : 1 - since / 0.5 - (visit.isHome || visit.hours > 1 ? 1 : 0),
        time: clockText(visit.hours), secret: day > 1 ? 'day ' + day : 'He has no clock.', words: dogWords(), hello: !visit.isHome || open < 0.8 ? '' : isGlad ? 'Hello, you!' : 'Hello?',
        dog: { clock: clock, x: x, y: SEAT + (FLOOR - SEAT) * jump * jump, hop: 46 * Math.sin(Math.PI * jump) + (joy ? 30 * Math.abs(Math.sin(clock * 6)) : 0), facing: facing, lie: lie, sit: sit, step: step,
          wag: joy ? 1 : sit * 0.5, joy: joy ? 1 : 0, isAsleep: lie > 0.9 }
      });
    }
    function draw() {
      var isKnown = data.usesSmell && isSeen(SHIRT);
      drawScene();
      chart(visit, levelsAt, data.tick, isKnown);
      setText(lesson, lessonText());
      setText(question, isKnown ? 'Your smell tells him the time: it fades all day.' : data.usesSmell ? 'He notices four things. Which one tells him the time?' : 'He notices four things.');
      amount.hidden = !isKnown;
      setText(number, percentText(smellAt(visit.hours)));
      next.hidden = story === VISITOR || !isSeen(story);
      setText(next, ['Next: your T-shirt on the sofa', 'Next: the blinds down', 'Next: now you decide'][story] || '');
      tests.hidden = !isSeen(NORMAL);
      rows.forEach(function (row, n) { row.hidden = !isSeen(Math.min(n, BLINDS)) || (n === VISITOR && story < VISITOR); });
      ending.hidden = controls.hidden = story < VISITOR;
      setText(home, visit.isHome ? 'Leave for another day' : 'Come home now');
      shirt.setAttribute('aria-disabled', visit.isHome || hasShirt());               // not disabled: that would take the keyboard focus away
      blinds.setAttribute('aria-disabled', visit.isHome || hasBlinds());
      away.setAttribute('aria-disabled', visit.isHome || isAway);
    }
    function wake() { if (player.isPlaying()) player.draw(); else player.play(); }
    function leadOn() {
      story++;
      isFirst = false;
      begin();
      wake();
      if (narrow.matches) lesson.scrollIntoView();                                   // the lesson and the picture in one view
    }
    function leaveOrComeHome() {
      if (visit.isHome) begin(); else { visit.comeHome(); since = 0; }
      wake();
    }
    function throwShirt() {
      if (visit.isHome || hasShirt()) return;
      visit.day.shirt = data.shirt;
      visit.day.shirtAt = visit.hours;
      landShirt();
      wake();
    }
    function lowerBlinds() {
      if (visit.isHome || hasBlinds()) return;
      visit.day.blindsAt = visit.hours;
      wake();
    }
    function stayAway() {
      if (visit.isHome || isAway) return;
      isAway = true;
      visit.day.comes = LONGEST;
      wake();
    }

    function addTest(name, there) {
      var row = html(tests, 'div', 'dog-test');
      html(row, 'span', '', name);
      html(row, 'strong', '', testText(there, data));
      html(html(row, 'i'), 'i').style.width = 100 * there / data.tested + '%';
      return row;
    }
    function addControl(parent, text, action, className) {
      var button = html(parent, 'button', className, text);
      button.onclick = action;
      return button;
    }

    examplePage.heading(root, data.title, data.problem, 'A small neural network plays the dog. In ' + count(data.days) + ' days of practice it got points for being at the door when you came, and lost points for waiting there.');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    lesson = examplePage.lesson(root.querySelector('.page-bar'));
    player.panels.classList.add('dog-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', 'Your flat', 'Smells in the air. Pink: yours. Brown: coffee. Green: the neighbour’s soup.');
    right = examplePage.panel(player.panels, 'var(--blue)', 'What he notices', ' ');
    question = right.querySelector('.page-rule');
    scene = makeScene(left);
    controls = html(left, 'div', 'dog-controls');
    home = addControl(controls, '', leaveOrComeHome, 'dog-home');
    shirt = addControl(controls, 'Throw in your T-shirt', throwShirt);
    blinds = addControl(controls, 'Blinds down', lowerBlinds);
    away = addControl(controls, 'Stay away for days', stayAway);
    number = html(right, 'p', 'dog-legend');
    [['your smell', PINK], ['coffee', '#d29a68'], ['soup', GREEN], ['daylight', YELLOW], ['at the door', 'var(--orange)']].forEach(function (entry) { html(number, 'span', '', '■ ' + entry[0]).style.color = entry[1]; });
    chart = makeChart(right);
    amount = html(right, 'p', 'dog-amount');
    number = html(amount, 'b');
    html(amount, 'span', '', 'as much of your smell as when you left');
    next = addControl(right, '', leadOn, 'page-next page-next-fixed');
    tests = html(right, 'div', 'dog-tests');
    html(tests, 'h2', '', 'Is he at the door when you come?');
    html(tests, 'p', 'page-rule', 'A test with ' + count(data.tested) + ' new days for each line. You come at about 17:00, sometimes up to three hours later. 100 % is best.');
    rows = [addTest('A normal day', data.atDoor.normal), addTest('Your T-shirt on the sofa at noon', data.atDoor.shirt), addTest('Blinds down, no daylight', data.atDoor.blinds),
      addTest('A second dog, who cannot smell you', data.atDoor.noNose)];
    html(rows[VISITOR], 'small', '', 'Is it really your smell? He practised in the same way without it, on normal days.');
    ending = html(root, 'div', 'dog-ending');
    setText(examplePage.lesson(ending), data.conclusion);
    html(ending, 'p', 'dog-note', 'Every five minutes the network gets four numbers, for your smell, coffee, soup and daylight, and chooses the sofa or the door. Nobody told it which number matters. It got ' + data.pays +
      ' points if it was at the door when you came, and lost ' + data.cost + ' for every five minutes there: about ' + Math.round(FIVE / data.tick * data.cost) + ' for a whole day.');
    examplePage.reference(root, ['The idea comes from the dog researcher Alexandra Horowitz. Nobody knows whether real dogs do it like this. Read more: ',
      ['Can dogs smell time? Just ask Donut the dog', 'https://www.npr.org/sections/goatsandsoda/2022/12/22/1139781319/can-dogs-smell-time-just-ask-donut-the-dog'], ' (NPR, 2022).']);
    storyDay = Object.assign(newDay(), { comes: FIVE, light: 12, cloud: 0.9, soup: 0.8, soupAt: 7 });
    begin();
    player.draw();
  }

  return { show: show };
}());
