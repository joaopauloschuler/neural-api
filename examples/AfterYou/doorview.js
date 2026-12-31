// Shows a dog that holds a hotel door open, or shuts it: doorView.show(element, data) is the only entry.
// data is what AfterYou.lpr writes. What a dog sees and when he decides are those of its procedures See and TestWithSnowman.
var doorView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var DT = 0.5, EYE = 0.03, DAY = 86400, WINTER = 90 * DAY / DT;                                         // s; m; s; decisions in 90 days
  var PACE = 1.2, STARTS = 6.5, ORANGE = 0, BLUE = 1;                                                     // m/s; m: how far away a visitor appears; the dogs
  var COMING = 0, INSIDE = 1, SHUT = 2, SPRING = 3;                                                       // what happened at the door

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }

  // ---- the simulation. bell() has the mean 0 and the deviation 1

  function bell() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }

  // Decides from what he sees with his unsteady eyes: returns look(metres, seconds), true for an open door.
  function makeDoorman(net, isBlue, away, bell) {
    var sees = new Float32Array(3), answers = {}, before = away + EYE * bell();
    function holds(d, b, seconds) {
      var points;
      sees[0] = d - 5;
      if (isBlue) { sees[1] = (b - d) / DT; sees[2] = seconds / 10; }
      points = net(sees);
      return points[1] > points[0];
    }
    // The orange dog sees only the distance: his answer to each tenth of a millimetre is remembered, so that a winter goes by quickly.
    function answer(d) {
      var at = Math.round(d * 10000);
      if (!answers[at]) answers[at] = holds(at / 10000) ? 1 : 2;
      return answers[at] === 1;
    }
    return function (away, seconds) {
      var d = away + EYE * bell(), b = before;
      before = d;
      return isBlue ? holds(d, b, seconds) : answer(d);
    };
  }

  // One visitor on the way to the door, who stands still at stopsAt metres (null: never). advance() lets the dog decide at every half second.
  function makeVisit(net, isBlue, bell, stopsAt) {
    var visit = { state: COMING, away: STARTS, seconds: 0, isWalking: true, stopsAt: stopsAt }, looks = 0;
    var look = makeDoorman(net, isBlue, STARTS + PACE * DT, bell);
    function decide() {
      if (visit.away <= 0) { visit.state = INSIDE; return; }
      if (looks >= WINTER) { visit.state = SPRING; return; }
      looks++;
      if (!look(visit.away, visit.seconds)) visit.state = SHUT;
    }
    // Stops early when the time for calculating is over: isLate() is asked now and then.
    visit.advance = function (seconds, isLate) {
      var step, n = 0, isStop;
      while (seconds > 0 && visit.state === COMING) {
        if (visit.seconds >= looks * DT) {
          decide();
          if (++n % 512 === 0 && isLate()) return;
          continue;
        }
        step = Math.min(seconds, looks * DT - visit.seconds);
        isStop = visit.isWalking && visit.stopsAt !== null && visit.away - PACE * step <= visit.stopsAt;
        if (isStop) step = (visit.away - visit.stopsAt) / PACE;
        seconds -= step;
        visit.seconds = step < looks * DT - visit.seconds ? visit.seconds + step : looks * DT;
        if (isStop) { visit.away = visit.stopsAt; visit.isWalking = false; }
        else if (visit.isWalking) visit.away -= PACE * step;
      }
    };
    return visit;
  }

  // ---- the picture: 52 units are a metre of the path

  var DOOR = 214, METRE = 52, DOG_X = 56, DARK = '#26201f', SNOW = '#fbfdff';
  var HOLE = { left: 108, right: 214, top: 146, bottom: 352 }, FRONT = 306;                               // the doorway; the right end of the hotel
  var COATS = [{ fur: '#a8693a', ear: '#7a4524', muzzle: '#f0d3ae', coat: '#e76624', trim: '#ffd23e' }, { fur: '#8f9ba8', ear: '#5f6b78', muzzle: '#e6ebef', coat: '#338ced', trim: '#ffffff' }];
  var MOUTHS = { smile: 'M-13 25Q-6 32 0 24Q6 32 13 25', flat: 'M-11 28Q0 25 11 28', happy: 'M-14 24Q0 29 14 24Q10 42 0 42Q-10 42 -14 24Z' };

  function place(metres) { return DOOR + METRE * metres; }
  function move(e, x, y, more) { e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function fade(e, opacity) { e.setAttribute('opacity', limit(opacity, 0, 1).toFixed(3)); }
  function blink(clock, every) { return (clock + 1) % every < 0.13 ? 0.1 : 1; }
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function circle(parent, x, y, r, fill) { return svg(parent, 'circle', { cx: x, cy: y, r: r, fill: fill }); }

  function drawFir(parent, x, y, size) {
    var fir = svg(parent, 'g', { transform: 'translate(' + x + ' ' + y + ') scale(' + size + ')' });
    path(fir, 'M-5 0V-20H5V0Z', '#6b4a35');
    ['M-40 -14L0 -70L40 -14Z', 'M-32 -46L0 -98L32 -46Z', 'M-23 -76L0 -120L23 -76Z'].forEach(function (d) { path(fir, d, '#3c7a60'); });
    path(fir, 'M-23 -76L0 -120L23 -76Q12 -84 8 -78Q0 -86 -8 -78Q-14 -84 -23 -76ZM-32 -46L-18 -68Q0 -60 18 -68L32 -46Q18 -54 10 -48Q0 -56 -10 -48Q-20 -54 -32 -46Z', SNOW, { 'class': 'door-snow' });
  }

  // The street and the sky. Returns draw(clock, light from 0 to 1, spring from 0 to 1).
  function makeOutside(parent) {
    var night, spring, flakes = [], snowfall, n;
    svg(parent, 'rect', { width: 720, height: 430, fill: '#a9d2ec' });
    night = svg(parent, 'g', {});
    svg(night, 'rect', { width: 720, height: 430, fill: '#22345c' });
    for (n = 0; n < 24; n++) circle(night, 230 + n * 137 % 480, 12 + n * 61 % 170, 1 + n % 3 * 0.6, '#fff');
    path(night, 'M640 40A26 26 0 1 0 664 78A22 22 0 0 1 640 40Z', '#fdf3c4');
    path(parent, 'M200 262Q330 196 470 246T720 214V430H200Z', '#d5e6f1');
    [[318, 300, 0.85], [452, 292, 0.65], [548, 304, 1], [668, 298, 0.8]].forEach(function (fir) { drawFir(parent, fir[0], fir[1], fir[2]); });
    path(parent, 'M0 340H200V304Q420 286 720 300V430H0Z', '#eaf3f9');
    spring = svg(parent, 'g', {});
    svg(spring, 'rect', { width: 720, height: 262, fill: '#8fd0f5', opacity: 0.6 });
    circle(spring, 640, 62, 27, '#ffd84a');
    path(spring, 'M200 262Q330 196 470 246T720 214V430H200Z', '#a6d38a');
    [[318, 300, 0.85], [452, 292, 0.65], [548, 304, 1], [668, 298, 0.8]].forEach(function (fir) { drawFir(spring, fir[0], fir[1], fir[2]); });
    spring.querySelectorAll('.door-snow').forEach(function (snow) { snow.remove(); });
    path(spring, 'M0 340H200V304Q420 286 720 300V430H0Z', '#7fbd67');
    for (n = 0; n < 22; n++) {
      circle(spring, 236 + n * 97 % 470, 316 + n * 23 % 32, 4.5, ['#fff', '#ffd23e', '#f28bb0'][n % 3]);
      circle(spring, 236 + n * 97 % 470, 316 + n * 23 % 32, 1.7, '#e08a1e');
    }
    snowfall = svg(parent, 'g', { fill: '#fff' });
    for (n = 0; n < 46; n++) flakes.push(circle(snowfall, 0, 0, 1.6 + n % 4 * 0.7, '#fff'));
    return function (clock, light, green) {
      fade(night, 1 - light);
      fade(spring, green);
      fade(snowfall, 1 - 3 * green);
      flakes.forEach(function (flake, n) {
        move(flake, 224 + (n * 53 + 14 * Math.sin(clock + n)) % 490, (n * 71 + clock * (26 + n % 5 * 7)) % 420);
      });
    };
  }

  // The hall behind the doorway, with the porter at his desk. Returns draw(clock, cold from 0 to 1).
  function makeHall(parent) {
    var porter, face, warmMouth, coldMouth, ice, chill;
    svg(parent, 'rect', { x: 100, y: 140, width: 122, height: 215, fill: '#f6bf62' });
    svg(parent, 'rect', { x: 100, y: 318, width: 122, height: 40, fill: '#c08a56' });
    line(parent, 'M161 140V160', '#7a4524', 3);
    path(parent, 'M143 174Q161 146 179 174Z', '#d8433b');
    circle(parent, 161, 176, 6, '#fff6c9');
    svg(parent, 'rect', { x: 136, y: 188, width: 66, height: 30, rx: 2, fill: '#a86a3c' });
    [148, 163, 178, 193].forEach(function (x) { line(parent, 'M' + x + ' 194V208M' + x + ' 208H' + (x + 4), '#ffe08a', 2.5); });
    porter = svg(parent, 'g', {});
    path(porter, 'M-24 60Q-26 16 0 14Q26 16 24 60Z', '#3f5fa8');
    path(porter, 'M-20 -12L-22 -30L-6 -20ZM20 -12L22 -30L6 -20Z', '#e58fa0');
    circle(porter, 0, 0, 22, '#f7b3bf');
    face = svg(porter, 'g', {});
    circle(face, -8, -5, 2.8, DARK);
    circle(face, 8, -5, 2.8, DARK);
    svg(porter, 'ellipse', { cy: 5, rx: 8.5, ry: 6, fill: '#e58fa0' });
    circle(porter, -3, 5, 1.6, '#9c4c5e');
    circle(porter, 3, 5, 1.6, '#9c4c5e');
    warmMouth = line(porter, 'M-7 13Q0 19 7 13', DARK, 2);
    coldMouth = line(porter, 'M-7 16L-3.5 13L0 16L3.5 13L7 16', DARK, 2);
    path(parent, 'M126 282H216V326H126Z', '#7a4524');
    path(parent, 'M122 274H220V283H122Z', '#5a3018');
    path(parent, 'M190 274A8 8 0 0 1 206 274Z', '#ffd23e');
    chill = svg(parent, 'rect', { x: 100, y: 140, width: 122, height: 215, fill: '#5f9fe0' });
    ice = path(parent, 'M108 146H214V158L209 172L204 157L197 184L190 158L181 169L174 157L166 190L158 158L150 172L143 157L134 180L126 158L118 170L112 157L108 164ZM126 274H220V280Q196 290 170 281Q146 290 122 281Z', '#e6f5ff');
    return function (clock, cold) {
      move(porter, 166 + (cold > 0.3 ? 1.3 * Math.sin(clock * 60) : 0), 250);
      face.setAttribute('transform', 'scale(1 ' + blink(clock + 1, 3.3) + ')');
      fade(warmMouth, cold > 0.3 ? 0 : 1);
      fade(coldMouth, cold > 0.3 ? 1 : 0);
      fade(chill, 0.68 * cold);
      fade(ice, 2 * cold - 0.6);
    };
  }

  // The leaf of the door. It turns into the hall, on hinges at the left side of the doorway. open: 0 to 1.
  function makeLeaf(parent) {
    var frame = { stroke: '#235e44', 'stroke-width': 3, 'stroke-linejoin': 'round' };
    var parts = [[[0, 0, 1, 1], '#2f7d5b'], [[0.18, 0.08, 0.82, 0.44], '#bfe0ee'], [[0.18, 0.54, 0.82, 0.93], '#3a8f6a']].map(function (part) {
      return { box: part[0], shape: path(parent, '', part[1], frame) };
    }), knob = circle(parent, 0, 0, 5, '#ffd23e');
    return function (open) {
      var turn = open * 1.36, width = (HOLE.right - HOLE.left) * Math.cos(turn), depth = 30 * Math.sin(turn);
      function corner(u, v) {
        var top = HOLE.top + 0.5 * depth * u, bottom = HOLE.bottom - depth * u;
        return (HOLE.left + width * u).toFixed(1) + ' ' + (top + (bottom - top) * v).toFixed(1);
      }
      parts.forEach(function (part) {
        var b = part.box;
        part.shape.setAttribute('d', 'M' + corner(b[0], b[1]) + 'L' + corner(b[2], b[1]) + 'L' + corner(b[2], b[3]) + 'L' + corner(b[0], b[3]) + 'Z');
      });
      knob.setAttribute('transform', 'translate(' + corner(0.9, 0.5) + ')');
    };
  }

  // The front of the hotel, around the doorway, with the sign over the door and the thermometer. Returns draw(is it open, cold, spring).
  function makeFront(parent) {
    var snow, lamp, says, mercury, bulb;
    path(parent, 'M0 20H' + FRONT + 'V352H0ZM' + HOLE.left + ' ' + HOLE.top + 'V352H' + HOLE.right + 'V' + HOLE.top + 'Z', '#ecd9b0', { 'fill-rule': 'evenodd' });
    path(parent, 'M' + (HOLE.left - 4) + ' 352V' + (HOLE.top - 4) + 'H' + (HOLE.right + 4) + 'V352', 'none', { stroke: '#8a5a3a', 'stroke-width': 8 });
    path(parent, 'M0 0H' + (FRONT + 16) + 'L' + (FRONT + 6) + ' 24H0Z', '#8a3f31');
    svg(parent, 'text', { x: 160, y: 60, 'text-anchor': 'middle', 'class': 'door-hotel' }).textContent = 'HOTEL';
    lamp = svg(parent, 'rect', { x: 76, y: 110, width: 170, height: 32, rx: 6 });
    says = svg(parent, 'text', { x: 161, y: 135, 'text-anchor': 'middle', 'class': 'door-sign' });
    svg(parent, 'rect', { x: 226, y: 166, width: 76, height: 160, rx: 8, fill: '#fff', stroke: '#8a5a3a', 'stroke-width': 3 });
    svg(parent, 'text', { x: 264, y: 188, 'text-anchor': 'middle', 'class': 'door-inside' }).textContent = 'inside';
    line(parent, 'M264 204V296', '#d5dde4', 14);
    [208, 226, 244, 262].forEach(function (y) { line(parent, 'M278 ' + y + 'h8', '#8996a1', 2); });
    mercury = line(parent, '', '', 14);
    bulb = circle(parent, 264, 302, 15, '');
    snow = path(parent, 'M0 -4H' + (FRONT + 20) + 'Q' + (FRONT + 20) + ' 12 ' + (FRONT + 4) + ' 11Q284 18 262 10Q232 20 204 9Q170 19 138 10Q104 18 70 9Q34 18 0 10Z', SNOW);
    return function (isOpen, cold, spring) {
      var colour = cold < 0.4 ? '#e5484d' : cold < 0.75 ? '#9a6bd0' : '#2f7fe0';
      setText(says, isOpen ? 'DOOR OPEN' : 'DOOR SHUT');
      lamp.setAttribute('fill', isOpen ? '#ffd23e' : '#26201f');
      says.setAttribute('fill', isOpen ? '#26201f' : '#fff');
      mercury.setAttribute('d', 'M264 298V' + (210 + 74 * cold).toFixed(1));
      mercury.setAttribute('stroke', colour);
      bulb.setAttribute('fill', colour);
      fade(snow, 1 - spring);
    };
  }

  // Snow and cold air that go in while the door is open: flakes behind the front, streaks of wind before it. Returns draw(clock, how much).
  function makeDraught(behind, before) {
    var flakes = [], streaks, n;
    for (n = 0; n < 16; n++) flakes.push(circle(behind, 0, 0, 2 + n % 3 * 0.8, '#fff'));
    streaks = [190, 236, 288].map(function (y, n) {
      return { y: y, shape: line(before, 'M0 0q18 -9 36 0t36 0t36 0', '#ffffff', 4), late: n * 0.37 };
    });
    return function (clock, much) {
      flakes.forEach(function (flake, n) { move(flake, 220 - (n * 37 + clock * (60 + n % 4 * 16)) % 104, 160 + (n * 53 + clock * 34) % 186); });
      fade(behind, much);
      streaks.forEach(function (streak) {
        var way = (clock * 0.55 + streak.late) % 1;
        move(streak.shape, 330 - 210 * way, streak.y + 14 * way);
        fade(streak.shape, 0.9 * much * Math.sin(Math.PI * way));
      });
    };
  }

  // A dog, with his feet at 0, 0. Returns draw(view).
  function makeDog(parent, look, isBlue) {
    var dog = svg(parent, 'g', {}), body, arms, head, eyes, mouth, tongue, frost, wink;
    path(dog, 'M-26 0Q-30 -10 -18 -12H-2V0ZM26 0Q30 -10 18 -12H2V0Z', DARK);
    path(dog, 'M-18 -10V-50H-2V-10ZM2 -10V-50H18V-10Z', '#39424c');
    body = svg(dog, 'g', {});
    path(body, 'M-24 -36C-32 -70 -28 -104 -18 -116H18C28 -104 32 -70 24 -36Q0 -28 -24 -36Z', look.coat);
    path(body, 'M0 -108V-34', 'none', { stroke: 'rgba(0,0,0,.25)', 'stroke-width': 2 });
    [-90, -70, -50].forEach(function (y) { circle(body, 7, y, 3.2, look.trim); });
    if (isBlue) {
      circle(body, -13, -66, 8, '#ffd23e');
      circle(body, -13, -66, 5.5, '#fff');
      line(body, 'M-13 -70V-66H-10', DARK, 1.6);
    }
    head = svg(body, 'g', {});
    path(head, 'M0 -36C24 -36 31 -20 31 0C31 22 20 40 0 40C-20 40 -31 22 -31 0C-31 -20 -24 -36 0 -36Z', look.fur);
    eyes = [-13, 13].map(function (x) {
      var eye = svg(head, 'g', {});
      svg(eye, 'ellipse', { rx: 8, ry: 9, fill: '#fff' });
      return { x: x, eye: eye, pupil: circle(eye, 0, 0, 4.6, DARK) };
    });
    path(head, 'M0 6C16 4 23 16 21 26C19 37 9 40 0 40C-9 40 -19 37 -21 26C-23 16 -16 4 0 6Z', look.muzzle);
    mouth = path(head, '', 'none', { stroke: DARK, 'stroke-width': 2.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
    tongue = path(head, 'M-6 33Q0 28 6 33V38Q0 45 -6 38Z', '#f28b94');
    svg(head, 'ellipse', { cy: 13, rx: 8.5, ry: 6.5, fill: DARK });
    path(head, 'M-24 -28C-44 -30 -50 8 -42 34C-34 40 -26 26 -28 4ZM24 -28C44 -30 50 8 42 34C34 40 26 26 28 4Z', look.ear);
    path(head, 'M-24 -26L-22 -52Q0 -60 22 -52L24 -26Q0 -34 -24 -26Z', look.coat);
    path(head, 'M-27 -24Q0 -36 27 -24L25 -32Q0 -42 -25 -32Z', look.trim);
    if (isBlue) line(head, 'M-24 -3A11 11 0 1 0 -2 -3A11 11 0 1 0 -24 -3M2 -3A11 11 0 1 0 24 -3A11 11 0 1 0 2 -3M-2 -4H2', DARK, 2.2);
    frost = svg(head, 'g', { fill: SNOW });
    path(frost, 'M-26 -48C-24 -66 -10 -72 0 -70C12 -74 26 -64 26 -48Q14 -42 0 -48Q-14 -42 -26 -48Z');
    path(frost, 'M-5 17L-2 38L1 18ZM2 18L5 31L7 16ZM-43 30L-40 50L-36 34ZM35 34L39 48L43 30ZM-20 30L-17 44L-13 36ZM12 37L16 47L19 31Z', '#cfeaf8');
    arms = [line(dog, '', look.coat, 15), line(dog, '', look.coat, 15)];
    arms.push(circle(dog, 0, 0, 9, look.fur), circle(dog, 0, 0, 9, look.fur));

    function drawArm(n, from, to) {
      var middle = [(from[0] + to[0]) / 2 - (n ? 3 : 14), (from[1] + to[1]) / 2 + 14];
      arms[n].setAttribute('d', 'M' + from + 'Q' + middle + ' ' + to);
      move(arms[n + 2], to[0], to[1]);
    }
    return function (view) {
      var shiver = view.isShivering ? 1.2 * Math.sin(view.clock * 55) : 0, isHolding = view.open > 0.75, leaf = [HOLE.left + 106 * Math.cos(1.36 * view.open) - DOG_X, -104];
      wink = blink(view.clock, 4.1) * (view.frost > 0.85 && view.mood !== 'happy' ? 0.55 : 1);
      move(dog, DOG_X + shiver, 372);
      body.setAttribute('transform', 'rotate(' + (view.bow * 9).toFixed(2) + ' 0 -40)');
      move(head, 0, -142 + 3 * view.bow, ' rotate(' + (view.bow * 6 + 2 * Math.sin(view.clock * 1.3)).toFixed(2) + ')');
      eyes.forEach(function (part) {
        move(part.eye, part.x, -4, ' scale(1 ' + wink + ')');
        move(part.pupil, 3.2, view.bow * 2);
      });
      mouth.setAttribute('d', MOUTHS[view.mood]);
      mouth.setAttribute('fill', view.mood === 'happy' ? '#7c2430' : 'none');
      tongue.setAttribute('visibility', view.mood === 'happy' ? 'visible' : 'hidden');
      fade(frost, 1.4 * view.frost - 0.3);
      drawArm(0, [-22, -104], [-34 - 12 * view.bow, -52 - 18 * view.bow]);
      drawArm(1, [22, -104], isHolding ? leaf : [34, -54]);
    };
  }

  // The guest, with her feet at 0, 0; she looks to the left, to the door.
  function makeGuest(parent) {
    var guest = svg(parent, 'g', {}), legs, tail, head, eye, mouth, FUR = '#4b4453';
    tail = line(guest, '', FUR, 8);
    legs = [line(guest, '', FUR, 12), line(guest, '', FUR, 12)];
    path(guest, 'M34 -62H70V-26H34Z', '#a8693a', { stroke: '#6b4024', 'stroke-width': 3 });
    line(guest, 'M44 -64V-72H60V-64', '#6b4024', 3);
    path(guest, 'M-20 -92Q0 -104 20 -92L30 -28Q0 -18 -30 -28Z', '#8e4fb8');
    [-78, -60, -42].forEach(function (y) { circle(guest, -8, y, 3, '#ffd23e'); });
    line(guest, 'M14 -84Q34 -84 50 -72', '#8e4fb8', 12);
    circle(guest, 51, -72, 6.5, FUR);
    head = svg(guest, 'g', {});
    path(head, 'M-26 -10L-24 -44L-6 -26ZM26 -10L24 -44L6 -26Z', FUR);
    svg(head, 'ellipse', { rx: 29, ry: 26, fill: FUR });
    svg(head, 'ellipse', { cx: -9, cy: 9, rx: 14, ry: 10, fill: '#efe6dc' });
    eye = svg(head, 'g', {});
    [-18, 4].forEach(function (x) { circle(eye, x, 0, 6, '#ffe27a'); svg(eye, 'ellipse', { cx: x - 1.5, rx: 2.2, ry: 5, fill: DARK }); });
    path(head, 'M-13 3H-5L-9 8Z', '#e5788c');
    mouth = line(head, '', DARK, 2);
    path(guest, 'M-24 -100Q0 -86 24 -100L25 -90Q0 -74 -25 -90Z', '#00a888');
    return function (view) {
      var swing = view.isMoving ? 13 * Math.sin(2 * Math.PI * view.hop) : 0, shiver = view.isSad ? 1.4 * Math.sin(view.clock * 55) : 0;
      move(guest, view.x + shiver, view.y - 3 * Math.abs(swing) / 13, ' scale(' + view.size.toFixed(3) + ')');
      fade(guest, view.shown);
      legs[0].setAttribute('d', 'M-9 -30L' + (-9 + swing).toFixed(1) + ' -5h-5');
      legs[1].setAttribute('d', 'M9 -30L' + (9 - swing).toFixed(1) + ' -5h-5');
      tail.setAttribute('d', 'M20 -40Q50 -20 58 -84q' + (6 * Math.sin(view.clock * 3)).toFixed(1) + ' -14 12 -18');
      move(head, 0, -120, ' rotate(' + (2 * Math.sin(view.clock * 2)).toFixed(2) + ')');
      move(eye, 0, -4, ' scale(1 ' + blink(view.clock + 2, 3.7) + ')');
      mouth.setAttribute('d', view.isSad ? 'M-17 15Q-9 9 -1 15' : 'M-17 11Q-13 16 -9 11Q-5 16 -1 11');
    };
  }

  // The snowman, with his foot at 0, 0. melted: 0 to 1; he looks to the left, to the door.
  function makeSnowman(parent) {
    var man = svg(parent, 'g', {}), puddle, balls, arms, face, mouth, eyes, hat, robin;
    puddle = svg(man, 'ellipse', { cy: 2, ry: 8, fill: '#5bb2e6' });
    balls = svg(man, 'g', { stroke: '#c4dbe9', 'stroke-width': 2 });
    arms = [line(balls, 'M-26 -92L-54 -112M-46 -106L-50 -122', '#6b4a35', 5), line(balls, 'M26 -92L52 -76M44 -81L56 -88', '#6b4a35', 5)];
    circle(balls, 0, -40, 42, SNOW);
    circle(balls, 0, -96, 31, SNOW);
    circle(balls, 0, -142, 25, SNOW);
    [-108, -92, -48].forEach(function (y) { circle(balls, -7, y, 3.6, DARK); });
    path(balls, 'M-24 -126Q0 -112 24 -126L25 -116Q0 -102 -25 -116ZM8 -114L22 -80L8 -76L0 -110Z', '#d8433b', { stroke: 'none' });
    face = svg(man, 'g', {});
    eyes = [-13, 5].map(function (x) { return svg(face, 'ellipse', { cx: x, cy: -5, rx: 3.6, ry: 4.4, fill: DARK }); });
    path(face, 'M-4 -1L-37 6L-4 9Z', '#f28a2e');
    mouth = line(face, '', DARK, 3);
    hat = svg(man, 'g', {});
    path(hat, 'M-31 0H31V7H-31ZM-20 0L-18 -36H18L20 0Z', '#30343b');
    path(hat, 'M-20 0L-19.4 -10H19.4L20 0Z', '#00a888');
    robin = svg(hat, 'g', { transform: 'translate(2 -36)' });
    path(robin, 'M-10 -10C-10 -22 6 -22 9 -10L20 -8L8 0H-4C-9 -2 -10 -6 -10 -10Z', '#8a6a4f');
    path(robin, 'M-10 -11C-12 -2 -4 1 2 -1C2 -8 -4 -12 -10 -11Z', '#ee6a34');
    path(robin, 'M-10 -14L-16 -12L-10 -10Z', '#e0a03a');
    circle(robin, -5, -14, 1.6, DARK);
    return function (view) {
      var up = 1 - 0.95 * view.melted, jump = Math.sin(Math.PI * view.hop), squash = jump < 0.15 && view.isMoving ? 0.95 : 1;
      move(man, view.x, view.y - 17 * jump, ' rotate(' + (view.isBumped ? 7 : 0) + ') scale(' + view.size.toFixed(3) + ')');
      fade(man, view.shown);
      puddle.setAttribute('rx', 54 * Math.min(1, 1.5 * view.melted));
      balls.setAttribute('transform', 'scale(' + (1 + 0.25 * view.melted) + ' ' + up * squash + ')');
      fade(balls, 6 * (1 - view.melted));
      fade(arms[0], 1 - 2 * view.melted);
      fade(arms[1], 1 - 2 * view.melted);
      move(face, 0, -146 * up * squash);
      eyes.forEach(function (eye) { eye.setAttribute('ry', 4.4 * blink(view.clock + 2, 3.7)); eye.setAttribute('opacity', view.melted > 0.8 ? 0 : 1); });
      mouth.setAttribute('d', view.melted > 0.8 ? '' : view.isSad ? 'M-15 17Q-7 9 3 16' : 'M-16 12Q-6 21 4 13');
      move(hat, 0, -161 * up * squash - 1);
      robin.setAttribute('visibility', view.hasRobin ? 'visible' : 'hidden');
    };
  }

  function makeScene(parent) {
    var picture = svg(parent, 'svg', { 'class': 'door-scene', viewBox: '0 0 720 430', role: 'img', 'aria-label': 'A dog at the door of a hotel in winter, and somebody who comes to the door' });
    function layer() { return svg(picture, 'g', {}); }
    var outside = makeOutside(layer()), hall = makeHall(layer()), flakes = layer(), indoors = layer(), leaf = makeLeaf(layer()), front = makeFront(layer());
    var heap = path(layer(), 'M104 352H218Q250 346 292 358H214Q160 364 112 358Z', SNOW), dogs, draught, clockBox = layer(), clockLines, clockPlate, street, visitor, visitors, bubble, says, n;
    dogs = COATS.map(function (look, n) {
      var own = layer();
      return { layer: own, draw: makeDog(own, look, n === BLUE) };
    });
    draught = makeDraught(flakes, layer());
    for (n = 1; n < 9; n++) {
      line(picture, 'M' + place(n) + ' 401v7', '#5c7386', 3);
      svg(picture, 'text', { x: place(n), y: 427, 'text-anchor': 'middle', 'class': 'door-metres' }).textContent = n === 1 ? '1 m' : n;
    }
    street = layer();
    visitor = svg(street, 'g', {});
    visitors = [makeGuest, makeSnowman].map(function (make) {
      var own = svg(visitor, 'g', {});
      return { layer: own, draw: make(own) };
    });
    bubble = layer();
    path(bubble, 'M18 70H240A10 10 0 0 1 250 80V100A10 10 0 0 1 240 110H76L64 150L52 110H18A10 10 0 0 1 8 100V80A10 10 0 0 1 18 70Z', '#fff', { stroke: '#8996a1', 'stroke-width': 1.5 });
    clockPlate = svg(clockBox, 'rect', { x: 330, y: 12, width: 264, rx: 10, fill: '#fff', opacity: 0.88 });
    clockLines = [[40, 'door-metres'], [84, 'door-clock'], [117, 'door-metres']].map(function (row) { return svg(clockBox, 'text', { x: 462, y: row[0], 'text-anchor': 'middle', 'class': row[1] }); });
    says = svg(bubble, 'text', { x: 129, y: 98, 'text-anchor': 'middle', 'class': 'door-words' });
    return function (view) {
      var place = view.isIndoors ? indoors : street;
      if (visitor.parentNode !== place) place.appendChild(visitor);                                      // the shut door hides who is in
      outside(view.clock, view.light, view.spring);
      hall(view.clock, view.cold);
      leaf(view.open);
      front(view.open > 0.05, view.cold, view.spring);
      draught(view.clock, view.open * (1 - view.spring));
      dogs.forEach(function (dog, n) { dog.layer.setAttribute('visibility', n === view.who ? 'visible' : 'hidden'); });
      dogs[view.who].draw(view);
      fade(heap, (1 - view.spring) * (2 * view.cold - 0.6));
      visitors.forEach(function (each, n) { each.layer.setAttribute('visibility', n === +view.isSnowman ? 'visible' : 'hidden'); });
      visitors[+view.isSnowman].draw(view);
      bubble.setAttribute('visibility', view.words ? 'visible' : 'hidden');
      setText(says, view.words);
      clockLines.forEach(function (text, n) { setText(text, view.clockLines[n]); });
      clockPlate.setAttribute('height', view.clockLines[2] ? 118 : 88);
    };
  }

  // ---- the page

  var REAL_TIME = 2.5, FASTEST = 12 * DAY, GUEST_STAYS = 5, BUDGET = 8;                                   // s; s in a second; s before the snowman comes; ms

  function count(number) { return number.toLocaleString('en-US'); }
  function durationText(seconds) {
    if (seconds < 120) return (seconds % 1 ? seconds.toFixed(1) : seconds) + '\xa0seconds';
    if (seconds < 7200) return Math.floor(seconds / 60) + '\xa0minutes';
    return seconds < 2 * DAY ? Math.floor(seconds / 3600) + '\xa0hours' : Math.floor(seconds / DAY) + '\xa0days';
  }

  function show(root, data) {
    var names = ['orange dog', 'blue dog'], nets = data.doormen.map(function (doorman) { return exampleNet.load(doorman.net); });
    var who = ORANGE, isSnowman = false, visit, clock = 0, standing = 0, since = 0, hop = 0, open = 1, light = 1, spring = 0, bow = 0, cold = 0, bumped = 0, visits = 0;
    var player, left, right, drawScene, story, go, choice, lesson, notes, isSeen = [false, false];

    function begin(isForSnowman) {
      isSnowman = isForSnowman;
      visit = makeVisit(nets[who], who === BLUE, bell, isSnowman ? data.stands : null);
      visits++;
      standing = since = hop = bumped = 0;
    }
    function isStanding() { return visit.state === COMING && !visit.isWalking; }
    function rate() { return isStanding() ? Math.min(FASTEST, Math.exp(2.5 * Math.max(0, standing - REAL_TIME))) : 1; }
    function ease(value, aim, step) { return value + limit(aim - value, -step, step); }
    // After the last decision: on into the hall, or on to the shut door.
    function walkOn(seconds) {
      if (visit.state === INSIDE) visit.away -= PACE * seconds;
      if (visit.state !== SHUT) return;
      if (bumped) bumped += seconds;
      else if (visit.isWalking) {
        visit.away = ease(visit.away, 0.9, PACE * seconds);
        if (visit.away === 0.9) { bumped = 0.001; since = 0; }
      }
    }
    function isMoving() { return visit.isWalking && !bumped && visit.state !== SPRING && visit.away > -1.2; }
    function advance(seconds) {
      var state = visit.state, until = performance.now() + BUDGET, speed = rate(), step = hop + 1.9 * seconds;
      clock += seconds;
      visit.advance(seconds * speed, function () { return performance.now() > until; });
      if (visit.state === state) { since += seconds; walkOn(seconds); } else since = 0;
      standing = visit.isWalking ? 0 : standing + seconds;
      hop = isMoving() ? step % 1 : hop === 0 || step > 1 ? 0 : step;
      open = ease(open, visit.state === SHUT || (visit.state === INSIDE && visit.away < -1.3) ? 0 : 1, 3 * seconds);
      cold = visit.state === COMING ? Math.max(cold - 0.25 * seconds, 1 - 1 / (1 + visit.seconds / 25)) : ease(cold, 0, 0.25 * seconds);
      bow = ease(bow, visit.state === INSIDE ? 1 : 0, 3 * seconds);
      light = ease(light, 0.72 + 0.28 * Math.cos(2 * Math.PI * visit.seconds / DAY) * limit(1 - speed / DAY, 0, 1), 0.6 * seconds);
      spring = ease(spring, visit.state === SPRING ? 1 : 0, 0.5 * seconds);
      if (!isSnowman && since > GUEST_STAYS && (visit.state === INSIDE || bumped)) begin(true);
    }

    function words() {
      if (visit.state === INSIDE) return since < 3 ? 'After you!' : '';
      if (visit.state === SPRING) return 'Where did he go?';
      if (visit.state === SHUT) return '';
      if (visit.isWalking) return visit.away < 4 ? 'Nearly here!' : '';
      return visit.seconds > 60 * DAY ? 'Any moment now …' : visit.seconds > 10 * DAY ? 'I am not cold.' : visit.seconds > 3600 ? 'No hurry!' : standing > 1 ? 'Take your time!' : '';
    }
    function clockTexts() {
      var isOpen = visit.state === COMING || visit.state === SPRING;
      return [isOpen ? 'Door open for' : 'Door was open for', durationText(isStanding() ? Math.floor(visit.seconds) : Math.floor(visit.seconds * 10) / 10), rate() > 2 ? 'Time runs faster now' : ''];
    }
    function resultText(doorman) { return doorman.isAllWinter ? '90\xa0days' : doorman.seconds < 1 ? 'under 1\xa0second' : durationText(doorman.seconds); }
    // What happens now and why, chosen from the state at the door.
    function storyText() {
      var dog = 'the ' + names[who], Dog = 'The ' + names[who];
      if (visit.state === INSIDE) return isSnowman ? 'The snowman walked on and is in. Now the door can be shut.' : 'The guest is in. This is what ' + dog + ' learned. Next comes somebody new: a snowman.';
      if (visit.state === SPRING) return Dog + ' held the door open for 90 days, and the hotel froze. ' + (who === ORANGE ? 'He sees only the distance. It stayed the same, so his answer stayed the same.' : 'He did not learn to shut the door for a snowman.');
      if (visit.state === SHUT && visit.isWalking) return Dog + ' shut the door too early. ' + (isSnowman ? 'The snowman' : 'The guest') + ' was still coming, and now stands outside.';
      if (visit.state === SHUT) return 'The snowman stands still, and ' + dog + ' shuts the door.' + (visit.seconds < 60 ? ' The hotel stays warm.' : '');
      if (!isSnowman) return 'The normal case: a guest walks to the door, and ' + dog + ' holds it open.';
      if (visit.isWalking && visit.stopsAt === null) return 'The snowman walks on, and ' + dog + ' holds the door open.';
      if (visit.isWalking) return 'A snowman comes. So far he walks like a guest, and ' + dog + ' holds the door open.';
      if (standing < 1) return 'The snowman stands still. What does ' + dog + ' do?';
      return 'The snowman stands still, and ' + dog + ' still holds the door open. The hotel gets colder and colder.';
    }
    function goText() {
      if (!isSnowman) return 'Next: the snowman';
      if (visit.state === COMING) return visit.isWalking ? 'Snowman, stand still!' : 'Snowman, walk on!';
      if (visit.state === INSIDE) return 'The snowman once more';
      return who === ORANGE ? 'Now the blue dog' : 'Again with the orange dog';
    }
    function goOn() {
      if (!isSnowman || visit.state === INSIDE) begin(true);
      else if (visit.state === COMING) { visit.isWalking = !visit.isWalking; visit.stopsAt = null; }
      else { who = who === ORANGE ? BLUE : ORANGE; begin(false); }
      play();
    }
    function play() { if (player.isPlaying()) player.draw(); else player.play(); }

    function draw() {
      var frost = visit.state === COMING ? limit(Math.log(Math.max(1, visit.seconds / 20)) / Math.log(DAY), 0, 1) : visit.state === SPRING ? 1 - spring : 0;
      var entered = visit.state === INSIDE ? limit(-visit.away, 0, 1) : 0;
      drawScene({
        who: who, isSnowman: isSnowman, clock: clock, light: light, spring: spring, open: open, bow: bow, cold: cold, frost: frost, isShivering: isStanding() && frost > 0.1,
        mood: bow > 0.5 ? 'happy' : visit.state === SHUT ? 'flat' : 'smile', isIndoors: visit.state === INSIDE && visit.away < -1,
        x: entered ? DOOR - 46 * entered : place(visit.away) + (bumped && bumped < 0.4 ? 5 * Math.sin(bumped * 50) : 0), y: 398 - 50 * entered, size: 1 - 0.2 * entered,
        hop: hop, isMoving: isMoving(), isBumped: !!bumped, isSad: visit.state === SHUT, shown: visits === 1 || visit.state !== COMING ? 1 : limit(4 * visit.seconds, 0, 1),
        melted: visit.state === SPRING ? limit(since / 4, 0, 1) : 0, hasRobin: visit.seconds > DAY, words: words(), clockLines: clockTexts()
      });
      setText(story, storyText());
      setText(go, goText());
      examplePage.press(choice.buttons, who);
      if (isSnowman && (visit.state === SHUT || visit.state === SPRING)) isSeen[who] = true;
      choice.results.forEach(function (result, n) { setText(result, isSeen[n] ? resultText(data.doormen[n]) : '?'); });
      notes.hidden = !(isSeen[ORANGE] && isSeen[BLUE]);
      setText(lesson, isSeen[ORANGE] && isSeen[BLUE] ? data.conclusion : isSeen[who] ? 'And what does the ' + names[1 - who] + ' do?' : (isSeen[1 - who] ? 'Now watch the ' : 'First watch the ') + names[who] + '.');
    }

    examplePage.heading(root, 'After you! Hold the door open, or shut it?', data.problem,
      'A small neural network decides for the dog in the orange coat. He sees how far away somebody is, and he learned from ' + count(data.people) + ' people.');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    player.panels.classList.add('door-panels');
    left = html(player.panels, 'section', 'page-panel');
    drawScene = makeScene(left);
    story = examplePage.lesson(left);
    go = html(left, 'button', 'page-next');
    go.onclick = goOn;
    right = examplePage.panel(player.panels, 'var(--blue)', 'Two dogs, one snowman', 'The snowman stops and never comes in. How long does each dog still hold the door open? Shorter is better.');
    choice = examplePage.cards(right, 'Which dog is at the door', [
      { name: 'The orange dog', rule: 'Sees only how far away somebody is. Learned from people who all kept moving.', colour: 'var(--orange)' },
      { name: 'The blue dog', rule: 'Also sees how fast somebody comes and how long the door is open. Has met people who stop.', colour: 'var(--blue)' }
    ], function (n) { who = n; begin(false); play(); });
    lesson = examplePage.lesson(right);
    notes = html(right, 'div', '');
    html(notes, 'p', 'door-note', 'While they learned, a dog got +1 point for a guest who came in, −1 for a guest who found the door shut, and −0.05 for every second that the door was open.');
    html(notes, 'p', 'door-note', 'The normal case, tested with 1,000 new people for each dog: the orange dog was right for ' + count(data.doormen[ORANGE].right) + ' of them, the blue dog for ' + count(data.doormen[BLUE].right) + '.');
    begin(false);
    player.draw();
  }

  return { show: show };
}());
