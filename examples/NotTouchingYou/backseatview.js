// Shows a sister and a brother on the back seat of a car: backseatView.show(element, data) is the only entry.
// data is what NotTouchingYou.lpr writes. The road, the arm, the head and the scolding are those of its function Drive.
var backseatView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var RATE = 30, DT = 1 / RATE, ARMFAST = 60, ARMLAG = 0.10, HEADFAST = 30, HEADLAG = 0.25, HEADLATE = 2, LEFT = -12, RIGHT = 60;   // cm, cm/s, seconds, steps
  var KICK = 22, GRAVEL = 2.4, LAP = 3 * RATE, START = 12, FAR = 2, RECENT = 6;

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function near(gap) { return Math.exp(-Math.max(0, gap) / FAR); }

  // ---- the drive. chance: uniform() from 0 to 1, and bell() with the mean 0 and the deviation 1

  var chance = {
    uniform: Math.random,
    bell: function () { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }
  };

  // A road without an end: returns how strong the bump at this step is, or 0. Every 1.5 to 5 s comes a bump of 0.2 s.
  function makeRoad() {
    var strengths = [], next = Math.round(RATE * (0.5 + 2 * chance.uniform()));
    return function (step) {
      var strength, k;
      while (next <= step) {
        strength = 0.35 + 0.65 * chance.uniform();
        for (k = 0; k < 6; k++) strengths[next + k] = strength;
        next += Math.round(RATE * (1.5 + 3.5 * chance.uniform()));
      }
      return strengths[step] || 0;
    };
  }

  // Places and speeds in cm and cm/s: h is his cheek, x her fingertip. advance(head) makes one step; head returns the speed that he wants.
  function makeDrive(road, sister, chance) {
    var drive = { step: 0, h: 0, vh: 0, x: START, v: 0, lap: 0, road: road }, order = 0, headOrders = [0, 0, 0], pastV = [0, 0, 0, 0, 0, 0], pastH = [0, 0, 0, 0, 0, 0];
    function sum(list) { return list.reduce(function (a, b) { return a + b; }); }
    // Returns null, or for a touch whether it was his doing: he came closer than she did in the last fifth of a second.
    drive.advance = function (head) {
      var i = drive.step++, gap = drive.x - drive.h, bump = road(i), wanted;
      headOrders.unshift(head(drive, i, gap));
      headOrders.length = HEADLATE + 1;
      drive.vh += (headOrders[HEADLATE] - drive.vh) * DT / HEADLAG + 0.1 * KICK * bump * chance.bell();
      if (drive.lap > 0) {
        drive.lap--;
        drive.x += 0.3 * (drive.h + START - drive.x);
        drive.v = order = 0;
      } else {
        wanted = ARMFAST * Math.tanh(sister([Math.min(gap, 20) / 10, near(gap), drive.v / 20, drive.vh / 20, bump, road(i + 5), road(i + 10), road(i + 15)])[0]);
        drive.v += (order - drive.v) * DT / ARMLAG + 0.41 * (KICK * bump + GRAVEL) * chance.bell();
        order = wanted;
        drive.x += drive.v * DT;
      }
      drive.h += drive.vh * DT;
      if (drive.h < LEFT) drive.vh += 60 * (LEFT - drive.h) * DT;
      if (drive.h > RIGHT) drive.vh -= 60 * (drive.h - RIGHT) * DT;
      pastV.unshift(drive.v);
      pastH.unshift(drive.vh);
      pastV.length = pastH.length = RECENT;
      if (drive.lap > 0 || drive.x > drive.h) return null;
      drive.lap = LAP;
      return sum(pastH) > -sum(pastV);
    };
    return drive;
  }

  // ---- who moves his head: each returns the wanted speed

  function makeTrainedHead(brother) {
    return function (drive, i, gap) {
      return HEADFAST * Math.tanh(brother([Math.min(gap, 20) / 10, near(gap), drive.h / 20, drive.vh / 20, drive.v / 20, drive.road(i), drive.road(i + 8), drive.lap > 0 ? 1 : 0])[0]);
    };
  }

  function makeDuckingHead(chance) {
    var until = 0, aim = 0, quick = 20;
    return function (drive, i) {
      if (i >= until) {
        until = i + Math.round(RATE * (0.4 + 1.1 * chance.uniform()));
        aim = -10 + 12 * chance.uniform();
        quick = 10 + 20 * chance.uniform();
      }
      return limit(6 * (aim - drive.h), -quick, 0.3 * quick);
    };
  }

  // wish: { push: -1, 0 or 1 from the keys, aim: null or the place in cm to go to }. As fast and as heavy as the head of the network.
  function makeVisitorHead(wish) {
    return function (drive) {
      if (wish.push || wish.aim === null) return HEADFAST * wish.push;
      return limit(5 * (wish.aim - drive.h - 0.3 * drive.vh), -HEADFAST, HEADFAST);
    };
  }

  // ---- the picture: 5 units are a centimetre of the seat

  var CM = 5, UPRIGHT = 210, FINGER_Y = 240, HEAD_Y = 222, CHEEK = 45, SHE_SITS = 625;
  var EYE = 1.2, ZOOM = 350, VANISH = [360, 116], SPEED = 14, ROW = 3.6, THINGS = 24;                    // the camera looks back; metres, metres a second
  var SKIN = '#f6c9a2', SHADE = '#e3a67c', DARK = '#2a1c18', ORANGE = '#e76624';
  var FACE = 'M0 -50C30 -50 43 -26 44 0C44.5 8 45 12 45 18C45 42 24 53 0 53C-24 53 -45 42 -45 18C-45 12 -44.5 8 -44 0C-43 -26 -30 -50 0 -50Z';
  var MOUTHS = {
    calm: ['M-11 32Q0 35 11 32'], annoyed: ['M-13 35Q0 27 13 35'], smug: ['M-15 27Q4 40 18 25'],
    grin: ['M-23 23Q0 54 23 23Z', 'M-19 25H19L16 30H-16Z'], shout: ['M-13 40C-15 18 15 18 13 40C10 48 -10 48 -13 40Z', 'M-9 26Q0 21 9 26L8 29H-8Z']
  };
  var BROWS = { calm: [0, 0], annoyed: [8, -3], smug: [-2, 1], grin: [-5, 0], shout: [9, -6] };          // the inner and the outer end; down is positive
  var SCOLDING = ['Hands in your lap!', 'I saw that hand!', 'Your hand again!', 'Hands off him!'];

  function place(cm) { return UPRIGHT + CM * cm; }
  function mix(a, b, part) { return a + (b - a) * part; }
  function blink(clock, every) { return (clock + 1) % every < 0.13 ? 0.1 : 1; }                           // how far the eyes are open
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }

  // Eyes and brows. Returns set(inner and outer end of the brows, where the eyes look in units, open from 0 to 1).
  function makeEyes(parent, hair) {
    var parts = [-17, 17].map(function (x) {
      var eye = svg(parent, 'g', {});
      svg(eye, 'ellipse', { rx: 10, ry: 11, fill: '#fff' });
      return { x: x, eye: eye, pupil: svg(eye, 'circle', { r: 5.5, fill: DARK }), brow: line(parent, 'M0 0', hair, 4.5) };
    });
    return function (brow, look, open) {
      parts.forEach(function (part) {
        var side = Math.sign(part.x);
        part.eye.setAttribute('transform', 'translate(' + part.x + ' -5) scale(1 ' + open + ')');
        part.pupil.setAttribute('transform', 'translate(' + look[0].toFixed(1) + ' ' + look[1].toFixed(1) + ')');
        part.brow.setAttribute('d', 'M' + side * 29 + ' ' + (-22 + brow[1]) + 'L' + side * 8 + ' ' + (-22 + brow[0]));
      });
    };
  }

  // A face around 0, 0. Returns set(mood, look, blush, open).
  function makeFace(parent, hair) {
    var cheeks, eyes, mouth, teeth;
    [-44, 44].forEach(function (x) { svg(parent, 'ellipse', { cx: x, cy: -5, rx: 6, ry: 9, fill: SHADE }); });
    path(parent, FACE, SKIN);
    cheeks = svg(parent, 'g', { fill: '#f0564a' });
    [-29, 29].forEach(function (x) { svg(cheeks, 'ellipse', { cx: x, cy: 17, rx: 11, ry: 8 }); });
    eyes = makeEyes(parent, hair);
    line(parent, 'M-3 13Q1 17 5 12', SHADE, 3.5);
    mouth = path(parent, '', 'none', { stroke: DARK, 'stroke-width': 3.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
    teeth = path(parent, '', '#fff');
    return function (mood, look, blush, open) {
      eyes(BROWS[mood], look, open);
      mouth.setAttribute('d', MOUTHS[mood][0]);
      mouth.setAttribute('fill', MOUTHS[mood][1] ? '#8c2430' : 'none');
      teeth.setAttribute('d', MOUTHS[mood][1] || '');
      cheeks.setAttribute('opacity', blush.toFixed(2));
    };
  }

  // The landscape behind the car. Returns draw(metres driven, the metres at which the bumps were).
  function makeLandscape(parent) {
    var things = [], marks = [], bumps, ground, n;
    function across(x, away) { return VANISH[0] + ZOOM * x / away; }
    function down(away) { return VANISH[1] + ZOOM * EYE / away; }
    function strip(from, to, left, right) {
      return 'M' + [[left, from], [right, from], [right, to], [left, to]].map(function (p) { return across(p[0], p[1]).toFixed(1) + ' ' + down(p[1]).toFixed(1); }).join('L') + 'Z';
    }
    function makeThing(n) {
      var thing = svg(parent, 'g', {}), kind = n % 4;
      if (kind === 3) path(thing, 'M-.08 0V-6.4H-1V-6.6H-.08V-7H.08V-6.6H1V-6.4H.08V0Z', '#6b5a48');
      else {
        path(thing, 'M-.16 0L-.1 -2H.1L.16 0Z', '#6d4c33');
        path(thing, kind === 2 ? 'M0 -8C1.1 -6 1.1 -2 0 -1.2C-1.1 -2 -1.1 -6 0 -8Z' : 'M-1.7 -2.6A1.2 1.2 0 0 1 -1.2 -4.4A1.5 1.5 0 0 1 1.3 -4.6A1.2 1.2 0 0 1 1.6 -2.5A1.4 1.4 0 0 1 0 -1.7A1.5 1.5 0 0 1 -1.7 -2.6Z',
          ['#3f8a4d', '#4f9c4a', '#2f7550'][kind]);
      }
      return { node: thing, x: n % 2 ? 8.5 + (n * 7 % 5) * 1.6 : -5 - (n * 5 % 6) * 1.5, at: -n * ROW };
    }
    svg(parent, 'rect', { width: 720, height: 260, fill: 'url(#seat-sky)' });
    [[150, 70, 1], [250, 92, 0.6], [560, 74, 1.1]].forEach(function (cloud) {
      path(parent, 'M-34 8A13 13 0 0 1 -22 -8A18 18 0 0 1 10 -12A14 14 0 0 1 32 8Z', '#fff', { opacity: 0.85, transform: 'translate(' + cloud[0] + ' ' + cloud[1] + ') scale(' + cloud[2] + ')' });
    });
    path(parent, 'M0 104Q90 74 190 106T400 100T600 98T720 108V130H0Z', '#8db7a0');
    svg(parent, 'rect', { y: VANISH[1], width: 720, height: 200, fill: 'url(#seat-grass)' });
    path(parent, strip(1.6, 400, -1.75, 5.25), '#6c737a');
    ground = svg(parent, 'g', {});
    for (n = 0; n < 12; n++) marks.push(path(ground, '', '#f4f1e4'));
    bumps = [0, 1, 2].map(function () { return path(ground, '', '#ffd23e'); });
    for (n = THINGS - 1; n >= 0; n--) things.push(makeThing(n));
    return function (metres, hits) {
      // A thing far behind comes again beside the car; as the nearest one it is drawn last.
      while (metres - things[0].at > THINGS * ROW) {
        things.push(things.shift());
        things[THINGS - 1].at = things[THINGS - 2].at + ROW;
        parent.appendChild(things[THINGS - 1].node);
      }
      things.forEach(function (thing) {
        var away = metres - thing.at + 2 + ROW;
        thing.node.setAttribute('transform', 'translate(' + across(thing.x, away).toFixed(2) + ' ' + down(away).toFixed(2) + ') scale(' + (ZOOM / away).toFixed(3) + ')');
      });
      marks.forEach(function (mark, k) {
        var away = 2 + metres % 8 + 8 * k;
        mark.setAttribute('d', strip(away, away + 3, 1.68, 1.82));
      });
      bumps.forEach(function (bump, k) {
        var away = k < hits.length ? metres - hits[k] + 2 : 0;
        bump.setAttribute('d', away >= 2 && away < 90 ? strip(away, away + 0.5, -1.75, 5.25) : '');
      });
    };
  }

  function makeCar(car) {
    path(car, 'M0 -12H720V452H0ZM128 40Q116 40 113 52L76 192Q73 206 88 206H632Q647 206 644 192L607 52Q604 40 592 40ZM0 60V226L34 214Q42 211 45 200L74 62Q77 50 64 50ZM720 60V226L686 214Q678 211 675 200L646 62Q643 50 656 50Z', '#565d66', { 'fill-rule': 'evenodd' });
    path(car, 'M0 -12H720V26Q360 14 0 26Z', '#6b737d');
    path(car, 'M88 206H632M34 214L0 226M686 214L720 226', 'none', { stroke: '#3a4047', 'stroke-width': 5 });
    path(car, 'M145 240L150 190Q155 178 175 178H250Q270 178 273 190L278 240ZM442 240L447 190Q450 178 470 178H560Q577 178 581 190L588 240Z', '#3e5b63');
    path(car, 'M44 262Q50 226 92 224H628Q670 226 676 262L694 452H26Z', '#4b6d76');
    path(car, 'M360 226V452M150 226L138 452M570 226L582 452', 'none', { stroke: '#3a565e', 'stroke-width': 3 });
    path(car, 'M0 300Q26 300 30 330V452H0ZM720 300Q694 300 690 330V452H720Z', '#3a4047');
  }

  // The driver's mirror with the eyes of Mum.
  function makeMirror(picture) {
    var frame, face;
    path(picture, 'M352 0H368V14H352Z', '#22262b');
    svg(picture, 'rect', { x: 264, y: 8, width: 192, height: 58, rx: 20, fill: '#22262b' });
    frame = svg(picture, 'g', { 'clip-path': 'url(#seat-mirror)' });
    svg(frame, 'rect', { x: 270, y: 14, width: 180, height: 46, fill: '#efbd95' });
    path(frame, 'M264 8H456V22Q360 6 300 26Q286 34 284 66H264ZM456 8V66H436Q434 34 420 24Z', '#5a3524');
    face = svg(frame, 'g', { transform: 'translate(360 47) scale(1.12)' });
    line(face, 'M-4 8Q-6 16 -8 20', SHADE, 3);
    return makeEyes(face, '#5a3524');
  }

  // A speech bubble around the middle x, y. tail: a path from the bubble to who speaks. Returns say(text); an empty text hides it.
  function makeBubble(picture, x, y, tail) {
    var bubble = svg(picture, 'g', {}), box = path(bubble, '', '#fff'), words = svg(bubble, 'text', { x: x, y: y + 8, 'text-anchor': 'middle', 'class': 'seat-words' });
    return function (text) {
      var half;
      bubble.setAttribute('visibility', text ? 'visible' : 'hidden');
      if (!text || words.textContent === text) return;
      words.textContent = text;
      half = words.getComputedTextLength() / 2;
      box.setAttribute('d', tail + 'M' + (x - half) + ' ' + (y - 19) + 'h' + 2 * half + 'a12 12 0 0 1 12 12v14a12 12 0 0 1 -12 12h' + -2 * half + 'a12 12 0 0 1 -12 -12v-14a12 12 0 0 1 12 -12Z');
    };
  }

  // The whole scene. draw(view): what show() puts together from the drive.
  function makeScene(parent) {
    var picture = svg(parent, 'svg', { 'class': 'seat-scene', viewBox: '0 0 720 440', role: 'img', 'aria-label': 'The back seat of a car: a sister points at the cheek of her brother' });
    var defs = svg(picture, 'defs', {}), landscape, car, body, sleeves, head, boy, dress, girlHead, girl, otherArm, arm, hand, burst, mirror, mumSays, sheSays;
    function shade(id, colours) {
      var gradient = svg(defs, 'linearGradient', { id: id, x2: 0, y2: 1 });
      colours.forEach(function (colour, n) { svg(gradient, 'stop', { offset: n / (colours.length - 1), 'stop-color': colour }); });
    }
    shade('seat-sky', ['#6fb4e8', '#d9eff7', '#d9eff7']);
    shade('seat-grass', ['#9cc27c', '#5f9a55']);
    svg(svg(defs, 'clipPath', { id: 'seat-mirror' }), 'rect', { x: 270, y: 14, width: 180, height: 46, rx: 15 });
    landscape = makeLandscape(svg(picture, 'g', {}));
    car = svg(picture, 'g', {});
    makeCar(car);

    body = path(car, '', 'none');
    sleeves = line(car, '', 'none', 27);
    head = svg(car, 'g', {});
    path(head, 'M-13 40H13V76H-13Z', SHADE);
    boy = makeFace(head, '#4a2d1c');
    path(head, 'M-46 -6C-54 -40 -34 -64 -6 -62L2 -71L8 -62C36 -60 52 -38 46 -6C42 -18 38 -26 34 -30L22 -25L16 -34L0 -25L-8 -34L-24 -25L-30 -31C-38 -26 -42 -18 -46 -6Z', '#4a2d1c');

    dress = path(car, '', ORANGE);
    girlHead = svg(car, 'g', {});
    [-1, 1].forEach(function (side) {
      path(girlHead, 'M' + side * 40 + ' -24C' + side * 74 + ' -34 ' + side * 74 + ' 24 ' + side * 58 + ' 44C' + side * 56 + ' 20 ' + side * 50 + ' 6 ' + side * 40 + ' -4Z', '#b5502a');
      svg(girlHead, 'circle', { cx: side * 46, cy: -20, r: 7, fill: '#ffd23e' });
    });
    path(girlHead, 'M-13 40H13V76H-13Z', SHADE);
    girl = makeFace(girlHead, '#8f3c1e');
    path(girlHead, 'M-47 0C-54 -40 -32 -63 0 -63C32 -63 54 -40 47 0C44 -18 34 -30 0 -34C-34 -30 -44 -18 -47 0Z', '#b5502a');
    otherArm = line(car, '', SKIN, 16);
    arm = [line(car, '', SKIN, 17), line(car, '', '#c9531a', 27)];
    hand = svg(car, 'g', {});
    path(hand, 'M5 -5H27V5H5A5 5 0 0 1 5 -5Z', SKIN);
    path(hand, 'M22 -7C22 -14 48 -13 52 -8V9C46 15 24 15 22 8Z', SKIN);
    line(hand, 'M24 -1H33M24 5H33', SHADE, 1.8);
    burst = svg(car, 'g', {});
    path(burst, 'M0 -34L8 -14L28 -24L18 -5L36 4L16 9L20 30L2 17L-14 32L-14 11L-36 8L-18 -4L-28 -24L-8 -14Z', '#ffd23e', { stroke: '#fff', 'stroke-width': 3, transform: 'scale(1.3)' });
    svg(burst, 'text', { y: 7, 'text-anchor': 'middle', 'class': 'seat-boop' }).textContent = 'TOUCH';

    mirror = makeMirror(picture);
    mumSays = makeBubble(picture, 588, 36, 'M510 26V44L452 38Z');
    sheSays = makeBubble(picture, 560, 124, 'M562 140H586L574 158Z');

    // The arm bends downwards at the elbow. inLap: from 0, pointing, to 1, the hand rests.
    function drawArm(shoulder, wrist, inLap) {
      var dx = wrist[0] - shoulder[0], dy = wrist[1] - shoulder[1], away = Math.hypot(dx, dy), half = Math.max(limit(0.62 * away, 70, 140), away / 2 + 1), sag = Math.sqrt(half * half - away * away / 4);
      var elbow = [mix(shoulder[0] + dx / 2 + sag * dy / away * (dx < 0 ? 1 : -1), shoulder[0] - 14, inLap), mix(shoulder[1] + dy / 2 + sag * Math.abs(dx) / away, shoulder[1] + 62, inLap)];
      arm[0].setAttribute('d', 'M' + elbow + 'L' + wrist);
      arm[1].setAttribute('d', 'M' + shoulder + 'L' + elbow);
    }
    function bodyPath(hips, neck, top) {
      var turn = 50 * (neck - hips) / 330, waist = mix(hips, neck, 0.4);
      return 'M' + (hips - 58) + ' 455Q' + (waist - 58) + ' 370 ' + (neck - 50) + ' ' + (top + 26 - turn) + 'Q' + (neck - 44) + ' ' + top + ' ' + (neck - 14) + ' ' + (top - 8) + 'H' + (neck + 14) +
        'Q' + (neck + 44) + ' ' + top + ' ' + (neck + 50) + ' ' + (top + 26 + turn) + 'Q' + (waist + 58) + ' 370 ' + (hips + 58) + ' 455Z';
    }

    function drawBrother(view, isFresh) {
      var middle = place(view.h) - CHEEK, hips = 162 + 0.45 * (middle - 165), nearness = view.lapSeconds === null ? near(view.x - view.h) : 0;
      body.setAttribute('fill', view.shirt[0]);
      sleeves.setAttribute('stroke', view.shirt[1]);
      body.setAttribute('d', bodyPath(hips, middle, 292));
      sleeves.setAttribute('d', 'M' + (middle - 45) + ' 322L' + (hips - 54) + ' 385L' + (hips - 16) + ' 432M' + (middle + 45) + ' 322L' + (hips + 56) + ' 385L' + (hips + 18) + ' 432');
      head.setAttribute('transform', 'translate(' + middle.toFixed(2) + ' ' + HEAD_Y + ')');
      boy(isFresh ? (view.isHis ? 'grin' : 'shout') : nearness > 0.35 ? 'annoyed' : 'calm', isFresh && !view.isHis ? [2, -5] : [4, 1], 0.15 + 0.6 * nearness, blink(view.clock, 4.3));
    }
    function drawSister(view, isFresh) {
      var tip = place(Math.max(view.h, view.x)), lean = mix(limit(0.4 * (450 - tip), 0, 140), 0, view.inLap), middle = SHE_SITS - lean, isScolded = view.lapSeconds !== null;
      var at = [mix(tip, SHE_SITS - 34, view.inLap), mix(FINGER_Y, 428, view.inLap)];
      dress.setAttribute('d', bodyPath(SHE_SITS - 0.3 * lean, middle, 288));
      girlHead.setAttribute('transform', 'translate(' + middle.toFixed(2) + ' ' + (HEAD_Y - 4) + ')');
      girl(isFresh ? 'shout' : isScolded ? 'annoyed' : 'smug', isFresh ? [-3, -5] : isScolded ? [0, 5] : [-4.5, 2], isScolded ? 0.7 : 0.2, blink(view.clock, 5.1));
      otherArm.setAttribute('d', 'M' + (middle + 45) + ' 330L' + (SHE_SITS + 48) + ' 392L' + (SHE_SITS + 14) + ' 428');
      drawArm([middle - 44, 318], [at[0] + 44, at[1]], view.inLap);
      hand.setAttribute('transform', 'translate(' + at[0].toFixed(2) + ' ' + at[1].toFixed(2) + ')');
    }
    function sisterWords(view, isFresh) {
      if (view.lapSeconds === null) return view.sinceLap < 2.2 ? 'I’m not touching you!' : '';
      return isFresh && view.lapSeconds > 0.7 ? (view.isHis ? 'But he did it!' : 'Oh no!') : '';
    }

    return {
      picture: picture,
      // The place for his cheek that brings the middle of his head to this point of the screen.
      cmAt: function (clientX) {
        var box = picture.getBoundingClientRect();
        return ((clientX - box.left) * 720 / box.width + CHEEK - UPRIGHT) / CM;
      },
      draw: function (view) {
        var isFresh = view.lapSeconds !== null && view.lapSeconds < 2.3, isBoop = isFresh && view.lapSeconds < 0.7;
        landscape(view.metres, view.hits);
        car.setAttribute('transform', 'translate(0 ' + view.shake.toFixed(2) + ')');
        drawBrother(view, isFresh);
        drawSister(view, isFresh);
        burst.setAttribute('visibility', isBoop ? 'visible' : 'hidden');
        if (isBoop) burst.setAttribute('transform', 'translate(' + (place(view.touchedAt) + 30).toFixed(1) + ' ' + (FINGER_Y - 4) + ') scale(' + Math.min(0.9, 0.4 + 4 * view.lapSeconds).toFixed(2) + ')');
        mirror(isFresh ? BROWS.annoyed : BROWS.calm, isFresh ? [5, 3] : [2.5 * Math.sin(view.clock * 0.7), -1], blink(view.clock, 3.7));
        mumSays(isFresh ? view.scolding : '');
        sheSays(sisterWords(view, isFresh));
      }
    };
  }

  // The gap from very near: 90 units are a centimetre. Returns draw(gap in cm, or null while her hands are in her lap).
  function makeCloseUp(parent) {
    var picture = svg(parent, 'svg', { 'class': 'seat-close', viewBox: '0 0 470 118', 'aria-hidden': 'true' }), SKIN_AT = 70, BIG = 90, OUTSIDE = 6, finger, gapLine, n;
    svg(picture, 'rect', { width: 470, height: 118, fill: '#2e474f' });
    for (n = 0; n <= 44; n++) line(picture, 'M' + (SKIN_AT + 9 * n) + ' 117v-' + (n % 10 ? n % 5 ? 6 : 10 : 16), '#c9dbe0', 1.5);
    for (n = 1; n < 5; n++) svg(picture, 'text', { x: SKIN_AT + BIG * n, y: 97, 'text-anchor': 'middle', 'class': 'seat-ruler' }).textContent = n + ' cm';
    path(picture, 'M0 0H50Q70 30 70 48T54 118H0Z', SKIN);
    svg(picture, 'ellipse', { cx: 20, cy: 56, rx: 26, ry: 32, fill: '#f0564a', opacity: 0.3 });
    gapLine = line(picture, '', '#ffd23e', 5);
    finger = svg(picture, 'g', {});
    path(finger, 'M36 -36H480V36H36C10 36 0 18 0 0S10 -36 36 -36Z', SKIN, { stroke: SHADE, 'stroke-width': 2 });
    path(finger, 'M8 -22Q18 -34 40 -33H66Q74 -24 66 -15H30Q10 -14 8 -22Z', '#ffe6d6', { stroke: SHADE, 'stroke-width': 1.5 });
    line(finger, 'M150 -34Q156 -20 150 -8M162 -34Q168 -20 162 -8', SHADE, 2);
    return function (gap) {
      var to = SKIN_AT + BIG * (gap === null ? OUTSIDE : limit(gap, 0, OUTSIDE));
      finger.setAttribute('transform', 'translate(' + to.toFixed(1) + ' 48)');
      gapLine.setAttribute('d', gap === null || gap <= 0 ? '' : 'M72 48H' + Math.max(72, to - 2).toFixed(1));
    };
  }

  // ---- the page

  var DUCKS = 0, LEARNED = 1, YOU = 2, AGAIN = 3, FAIR_SECONDS = 15, NUMBER_EVERY = 0.12;               // the steps of the story; seconds
  var GREEN_SHIRT = ['#00a888', '#007d66'], BLUE_SHIRT = ['#338ced', '#2471c0'], PURPLE_SHIRT = ['#a970e0', '#7d48b3'];
  var STEPS = [
    { title: 'The brother who only ducks', rule: 'Green shirt. He ducks away and slowly comes back.', shirt: GREEN_SHIRT },
    { title: 'The brother who learned', rule: 'Blue shirt. He practised against her.', shirt: BLUE_SHIRT },
    { title: 'You are the brother', rule: 'Purple shirt. Press in the picture and slide, or use the arrow keys.', shirt: PURPLE_SHIRT },
    { title: 'The sister practised again', rule: 'Blue shirt: the brother who learned. She practised against him, too.', shirt: BLUE_SHIRT }
  ];
  var NEXT = ['Let the brother learn, too', 'Be the brother yourself', 'Let the sister practise again'];

  function gapText(gap) { return gap < 9.95 ? Math.max(1, Math.round(10 * gap)) + '\xa0mm' : Math.round(gap) + '\xa0cm'; }
  function rateText(rate) { return rate > 0 && rate < 0.05 ? '< 0.1' : rate.toFixed(1); }
  function timesText(times) { return times === 1 ? 'once' : times === 2 ? 'twice' : times + ' times'; }

  function show(root, data) {
    var wish = { push: 0, aim: null }, keys = {}, now = DUCKS, isStoryOver = false;
    var learnedHead = makeTrainedHead(exampleNet.load(data.brother)), heads = [makeDuckingHead(chance), learnedHead, makeVisitorHead(wish), learnedHead];
    var firstSister = exampleNet.load(data.sister), sisters = [firstSister, firstSister, firstSister, exampleNet.load(data.sisterAgain)];
    var road = makeRoad(), drive = makeDrive(road, function (seen) { return sisters[now](seen); }, chance), before = { h: drive.h, x: drive.x };
    var waiting = 0, clock = 0, shake = 0, shakeSpeed = 0, hits = [], touches = 0, began = 0, last = null, hasPushed = false, sinceLap = 0, numberAge = 1;
    var player, left, story, title, row, words, scene, closeUp, number, unit, news, more, tally, next, end, choice;

    // Shows a step of the story from its beginning: her finger is back beside his face, and nobody has been scolded.
    function goTo(step) {
      now = step;
      isStoryOver = isStoryOver || step === AGAIN;
      touches = 0;
      last = null;
      hasPushed = false;
      began = drive.step;
      drive.lap = 0;
      drive.x = drive.h + START;
      before = { h: drive.h, x: drive.x };
      sinceLap = 0;
      numberAge = 1;
      wish.aim = null;
      player.play();
    }
    function step() {
      var bump = road(drive.step), isHis;
      before = { h: drive.h, x: drive.x };
      if (bump > 0 && road(drive.step - 1) === 0) {
        hits = [SPEED * drive.step * DT].concat(hits).slice(0, 3);
        shakeSpeed += 150 * bump;
      }
      isHis = drive.advance(heads[now]);
      if (isHis === null) return;
      touches++;
      hasPushed = hasPushed || isHis;
      last = { isHis: isHis, h: drive.h, scolding: SCOLDING[touches % SCOLDING.length] };
      numberAge = 1;
    }
    function advance(seconds) {
      clock += seconds;
      numberAge += seconds;
      sinceLap = drive.lap > 0 ? 0 : sinceLap + seconds;
      for (waiting += seconds * RATE; waiting >= 1; waiting--) step();
      shakeSpeed += (-900 * shake - 14 * shakeSpeed + 260 * (Math.random() - 0.5)) * Math.min(seconds, 0.03);        // springs under the car
      shake = limit(shake + shakeSpeed * Math.min(seconds, 0.03), -9, 9);
    }
    function secondsPlayed() { return (drive.step - began) * DT; }

    // What happens now, and what it means. In the second step the reason stays in sight after he has pushed for the first time.
    function storyTexts() {
      if (now === DUCKS) return [drive.lap > 0 ? 'This time her finger touched him, and Mum scolds her.' : 'He ducks away and slowly comes back, and her finger follows.', 'She practised with this brother. ' + data.ducksText];
      if (now === AGAIN) return ['She has practised again, this time against this brother, too.', data.againText];
      if (now === YOU) {
        if (!touches) return ['Can you get her into trouble?', 'Press in the picture and slide, or hold an arrow key. Duck to the left until you are at the door, then come back to the right at once.'];
        return [last.isHis ? 'You pushed your face into her finger, and Mum scolds her!' : 'She moved into your face, and Mum scolds her.', 'Mum does not see who moved. Your head is as slow as his: at most ' + HEADFAST + ' cm in a second.'];
      }
      if (hasPushed) return ['He pushed his face into her finger, and Mum scolds her!', 'Mum sees the hand, and not who moved. After each touch her hands are in her lap for three seconds, and no finger annoys him. Nobody told him this trick. ' + data.learnedText];
      if (touches) return ['She moved into his face, and Mum scolds her.', data.pushes ? 'Watch who moves at the next touch.' : data.learnedText];
      return ['Now the brother has learned, too. Watch his face.', 'A second small network moves his head. He loses points while her finger is near his face. ' + (secondsPlayed() > FAIR_SECONDS ? data.learnedText : 'He practised against her, and nobody told him what to do.')];
    }
    function tallyText() {
      if (now !== YOU || !touches) return '';
      return 'Mum has scolded her ' + timesText(touches) + ' in ' + Math.floor(secondsPlayed()) + ' s.' + (secondsPlayed() < FAIR_SECONDS ? '' :
        ' That is ' + rateText(60 * touches / secondsPlayed()) + ' times a minute. The brother who learned: ' + rateText(data.learnedRate) + '.');
    }
    function drawNumber(gap, isTouched) {
      if (numberAge < NUMBER_EVERY && player.isPlaying()) return;
      numberAge = 0;
      setText(number, isTouched ? 'Touch!' : gapText(gap));
      setText(unit, !isTouched ? (now === YOU ? 'from your face' : 'from his face') : last.isHis ? (now === YOU ? 'You moved.' : 'He moved.') : 'She moved.');
    }
    function draw() {
      var h = mix(before.h, drive.h, waiting), x = mix(before.x, drive.x, waiting), isTouched = drive.lap > 0, lapSeconds = isTouched ? (LAP - drive.lap + waiting) * DT : null;
      var inLap = isTouched ? limit((lapSeconds - 0.25) / 0.3, 0, 1) * limit((LAP * DT - lapSeconds) / 0.4, 0, 1) : 0, isContact = isTouched && lapSeconds < 0.2, texts = storyTexts();
      scene.draw({ h: h, x: isContact ? h : x, clock: clock, metres: SPEED * (drive.step + waiting) * DT, hits: hits, shake: shake, lapSeconds: lapSeconds, inLap: inLap, shirt: STEPS[now].shirt,
        sinceLap: sinceLap, isHis: isTouched && last.isHis, touchedAt: isTouched ? last.h : 0, scolding: isTouched ? last.scolding : '' });
      scene.picture.style.cursor = now === YOU ? 'ew-resize' : '';
      closeUp(!isTouched ? x - h : lapSeconds < 2 ? 0 : null);                                            // the touch stays in sight for a while
      drawNumber(x - h, isTouched);
      setText(title, STEPS[now].title);
      story.style.setProperty('--own', STEPS[now].shirt[0]);
      setText(news, texts[0]);
      setText(more, texts[1]);
      setText(tally, tallyText());
      next.hidden = isStoryOver;
      setText(next, NEXT[now] || '');
      end.hidden = !isStoryOver;
      if (now === YOU && secondsPlayed() >= FAIR_SECONDS) setText(choice.results[YOU], rateText(60 * touches / secondsPlayed()));
      examplePage.press(choice.buttons, now);
    }

    examplePage.heading(root, data.title,
      'On the back seat of a car, a sister holds her finger as close to her brother’s face as she can. If it touches him, Mum scolds her, and only her: Mum sees the hand, and not who moved.',
      'A small neural network moves her finger. It practised: the nearer to his face, the more points. Each touch costs a point, and three seconds with her hands in her lap.');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    player.panels.classList.add('seat-panels');
    root.appendChild(player.panels.previousSibling);                                                     // Pause is less important than the story: below it
    left = html(player.panels, 'section', 'page-panel seat-car');
    scene = makeScene(left);
    row = html(left, 'div', 'seat-row');
    closeUp = makeCloseUp(row);
    words = html(row, 'p');
    number = html(words, 'b');
    unit = html(words, 'span');
    story = html(player.panels, 'section', 'page-panel seat-story');
    title = html(story, 'h2');
    words = html(story, 'div');
    words.setAttribute('aria-live', 'polite');
    news = html(words, 'p', 'seat-news');
    more = html(words, 'p');
    tally = html(story, 'p');
    next = html(story, 'button', 'page-next page-next-fixed');
    next.onclick = function () { goTo(now + 1); };
    end = html(story, 'div');
    html(end, 'p', 'seat-conclusion', data.conclusion);
    html(end, 'p', 'seat-note', 'Look at a step again. The number: how many times a minute Mum scolds her.');
    choice = examplePage.cards(end, 'Steps', STEPS.map(function (step, n) {
      return { name: step.title, rule: step.rule, colour: step.shirt[0], result: n === YOU ? '–' : rateText([data.ducksRate, data.learnedRate, 0, data.againRate][n]) };
    }), goTo);
    examplePage.reference(root, ['Both networks learned from small random changes, as in ',
      ['Evolution Strategies as a Scalable Alternative to Reinforcement Learning', 'https://arxiv.org/abs/1703.03864'], ' (Salimans and others, 2017). Nothing here says anything about real children.']);

    function aim(event) { wish.aim = scene.cmAt(event.clientX); }
    function push() { wish.push = (keys.ArrowRight || 0) - (keys.ArrowLeft || 0); }
    scene.picture.addEventListener('pointerdown', function (event) {
      if (event.button !== 0 || now !== YOU) return;
      aim(event);
      if (!player.isPlaying()) player.play();
    });
    scene.picture.addEventListener('pointermove', function (event) { if (now === YOU) aim(event); });
    document.addEventListener('keydown', function (event) {
      if (now !== YOU || event.ctrlKey || event.altKey || event.metaKey || event.shiftKey || (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight')) return;
      event.preventDefault();
      if (event.repeat) return;
      keys[event.key] = 1;
      push();
      wish.aim = null;
      if (!player.isPlaying()) player.play();
    });
    document.addEventListener('keyup', function (event) { keys[event.key] = 0; push(); });
    window.addEventListener('blur', function () { keys = {}; push(); });
    player.draw();
  }

  return { show: show };
}());
