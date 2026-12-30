// Shows three sheep that have a party while the visitor's eyes are shut: sheepView.show(element, data) is the only entry.
// data is what SheepWithoutAClock.lpr writes. A night here is the one of its procedure Live.
var sheepView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var START = 0, SHUT = 1, LOOK = 2, REPLAY = 3, END = 4;                    // what the page shows
  var LOOKING = 2.4, LIDS = 0.3;                                             // seconds: before the replay begins; to shut or open the eyes
  var NAMES = ['The coward', 'The middle one', 'The brave one'], COLOURS = ['var(--blue)', 'var(--orange)', 'var(--green)'];

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }

  // ---- the simulation

  function bell() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }

  // The longest night of a sheep: its place after every step, from 0, its own, to data.way, the party, and what it wished.
  // It cannot know when you look, so the night is cut there afterwards.
  function liveNight(net, data, bell) {
    var sees = new Float32Array(2 + data.units), remembers, places = [], wishes = [], place = 0, t, i, wish;
    for (t = 0; t < data.longest; t++) {
      sees[0] = t === 0 ? 1 : 0;
      sees[1] = place > 0 ? 1 : 0;
      if (t > 0) for (i = 0; i < data.units; i++) sees[2 + i] = remembers[i] + data.noise * bell();
      remembers = net.think(sees);
      wish = net.wish(remembers)[0] > 0;
      place = limit(place + (wish ? 1 : -1), 0, data.way);
      places.push(place);
      wishes.push(wish);
    }
    return { places: places, wishes: wishes };
  }

  // What the first steps of a night bring: biscuits, less the fine if the sheep is out of its place at the end.
  // back is the second at which it was in its place again, 0 if it never left.
  function settle(places, steps, fine, data) {
    var spent = places.slice(0, steps), isCaught = steps > 0 && spent[steps - 1] > 0;
    var party = spent.filter(function (place) { return place === data.way; }).length * data.step;
    var lastOut = spent.reduce(function (last, place, t) { return place > 0 ? t : last; }, -2);
    return { isCaught: isCaught, back: (lastOut + 2) * data.step, biscuits: party - (isCaught ? fine : 0) };
  }

  // ---- the picture

  var DARK = '#2b2530', WOOL = ['#f3f0ea', '#fdf6e6', '#e9eef2'], HOME_X = [78, 190, 302], PARTY_X = [446, 550, 654], FEET = 340;
  var LAMPS = ['#ff6b6b', '#ffd23e', '#5ee0a0', '#6ab7ff', '#d58bff'];

  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function circle(parent, x, y, r, fill) { return svg(parent, 'circle', { cx: x, cy: y, r: r, fill: fill }); }
  function move(e, x, y, more) { e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function fade(e, opacity) { e.setAttribute('opacity', limit(opacity, 0, 1).toFixed(3)); }
  function showIf(e, isShown) { e.setAttribute('visibility', isShown ? 'visible' : 'hidden'); }

  // The bedroom without the sheep. Returns draw(clock, how much party there is from 0 to 1).
  function makeRoom(parent) {
    var dark, party, beams = [], spots = [], bulbs = [], ball, n;
    svg(parent, 'rect', { width: 720, height: 262, fill: '#7a5a78' });
    for (n = 0; n < 12; n++) svg(parent, 'rect', { x: n * 62, width: 28, height: 262, fill: '#836180' });
    svg(parent, 'rect', { y: 256, width: 720, height: 180, fill: '#b98554' });
    path(parent, 'M0 290H720M0 326H720', 'none', { stroke: '#a57446', 'stroke-width': 3 });
    svg(parent, 'rect', { y: 250, width: 720, height: 10, fill: '#5d4159' });
    svg(parent, 'ellipse', { cx: 550, cy: 334, rx: 164, ry: 34, fill: '#c8506a' });
    svg(parent, 'ellipse', { cx: 550, cy: 334, rx: 142, ry: 26, fill: 'none', stroke: '#f3c0a0', 'stroke-width': 4 });
    svg(parent, 'rect', { x: 40, y: 44, width: 118, height: 132, rx: 4, fill: '#1d2b52', stroke: '#e9d9c0', 'stroke-width': 8 });
    [[62, 70], [84, 150], [138, 142], [70, 116], [112, 160], [144, 66]].forEach(function (star, n) { circle(parent, star[0], star[1], 1.5 + n % 2, '#fff'); });
    path(parent, 'M106 66A27 27 0 1 0 132 106A23 23 0 0 1 106 66Z', '#fdf0bd');
    path(parent, 'M99 48V172M44 110H154', 'none', { stroke: '#e9d9c0', 'stroke-width': 5 });
    circle(parent, 252, 104, 42, '#5a3b34');
    circle(parent, 252, 104, 35, '#fbf5e6');
    for (n = 0; n < 12; n++) path(parent, 'M252 74V80', 'none', { stroke: DARK, 'stroke-width': n % 3 ? 2 : 4, transform: 'rotate(' + n * 30 + ' 252 104)' });
    circle(parent, 252, 104, 3.5, DARK);
    path(parent, 'M326 256V206H418V256H408V216H336V256Z', '#6b452f');
    svg(parent, 'ellipse', { cx: 372, cy: 205, rx: 38, ry: 6, fill: '#eef2f5' });
    [[354, 199], [374, 199], [390, 199], [364, 190], [382, 190], [373, 181]].forEach(function (at) { drawBiscuit(parent, at[0], at[1], 10); });
    dark = svg(parent, 'rect', { width: 720, height: 436, fill: '#120c33' });
    party = svg(parent, 'g', {});
    for (n = 0; n < 5; n++) beams.push(path(party, 'M0 0L-34 330H34Z', LAMPS[n], { opacity: 0.2 }));
    for (n = 0; n < 14; n++) spots.push(svg(party, 'ellipse', { rx: 13, ry: 9, fill: LAMPS[n % 5], opacity: 0.75 }));
    line(parent, 'M360 14Q450 62 550 30T724 22', '#3a2a40', 2.5);
    [[388, 28], [420, 40], [454, 45], [490, 43], [600, 20], [636, 17], [672, 20], [704, 23]].forEach(function (at, n) { bulbs.push(circle(parent, at[0], at[1] + 7, 6.5, LAMPS[n % 5])); });
    path(parent, 'M550 0V52', 'none', { stroke: '#cfd6dc', 'stroke-width': 2.5 });
    ball = svg(parent, 'g', { transform: 'translate(550 76)' });
    circle(ball, 0, 0, 27, '#aeb9c6');
    path(ball, 'M-26 -8H26M-26 8H26M-20 -18H20M-20 18H20M0 -27V27M-12 -24Q-20 0 -12 24M12 -24Q20 0 12 24', 'none', { stroke: '#7d8a99', 'stroke-width': 1.6 });
    path(ball, 'M-16 -14L-4 -20L-6 -10L-17 -5Z', '#fff');
    return function (clock, fun) {
      fade(dark, 0.55 * fun);
      fade(party, fun);
      beams.forEach(function (beam, n) { move(beam, 550, 76, ' rotate(' + (58 * Math.sin(clock * 0.9 + n * 1.3)).toFixed(1) + ')'); });
      spots.forEach(function (spot, n) { move(spot, 360 + (n * 97 + clock * 46) % 360, 60 + (n * 61 + 24 * Math.sin(clock + n)) % 250); });
      bulbs.forEach(function (bulb, n) { fade(bulb, 0.35 + fun * (Math.sin(clock * 6 + n * 2) > 0 ? 0.65 : 0.15)); });
      ball.setAttribute('opacity', 0.75 + 0.25 * fun);
    };
  }

  function drawBiscuit(parent, x, y, r) {
    var biscuit = svg(parent, 'g', { transform: 'translate(' + x + ' ' + y + ')' });
    circle(biscuit, 0, 0, r, '#d99a4e');
    circle(biscuit, 0, 0, r * 0.78, '#e9b46a');
    [[-0.3, -0.3], [0.35, -0.1], [-0.1, 0.4]].forEach(function (chip) { circle(biscuit, r * chip[0], r * chip[1], r * 0.17, '#5b3620'); });
    return biscuit;
  }

  // Your own feet under the blanket.
  function makeBed(parent) {
    var toes;
    toes = path(parent, 'M250 436V400C250 356 318 356 322 398C330 356 398 356 398 400V436Z', '#5f86c9');
    path(parent, 'M0 436V398Q120 380 250 394Q324 412 398 394Q560 378 720 398V436Z', '#6f97d8');
    for (var n = 0; n < 9; n++) circle(parent, 40 + n * 82, 418 - n % 2 * 8, 6, '#a9c4ee');
    return function (clock) { move(toes, 0, 2.5 * Math.sin(clock * 1.7)); };
  }

  // What each sheep wears, over the eyes or on its head.
  var WEAR = [
    function (head) {                                                        // a nightcap
      path(head, 'M-22 -14Q-20 -44 6 -44Q34 -42 38 -14Q26 -30 20 -20L21 -13Z', '#338ced');
      path(head, 'M-24 -12Q0 -26 24 -12L23 -20Q0 -34 -23 -20Z', '#fff');
      circle(head, 38, -12, 7, '#fff');
    },
    function (head) {                                                        // a bow
      path(head, 'M0 -30L-22 -42V-18ZM0 -30L22 -42V-18Z', '#e76624');
      circle(head, 0, -30, 6, '#ffd23e');
    },
    function (head) {                                                        // a party hat
      path(head, 'M-17 -20L2 -62L19 -20Q0 -12 -17 -20Z', '#00a888');
      path(head, 'M-11 -34L10 -43L13 -35L-14 -27Z', '#ffd23e');
      circle(head, 2, -62, 6, '#ffd23e');
    }
  ];
  var MOUTHS = { innocent: 'M-6 14Q0 18 6 14', happy: 'M-9 11Q0 14 9 11Q7 24 0 24Q-7 24 -9 11Z', oh: 'M0 11C6 11 6 22 0 22C-6 22 -6 11 0 11Z', hurry: 'M-7 16H7' };

  // A sheep with its feet at 0, 0. Returns draw(view).
  function makeSheep(parent, n) {
    var cushion = svg(parent, 'g', { transform: 'translate(' + HOME_X[n] + ' ' + FEET + ')' }), sheep, body, head, legs, eyes, pupils, mouth, thought, alarm, treat, angle;
    svg(cushion, 'ellipse', { cy: 6, rx: 47, ry: 13, fill: ['#2768ab', '#a9481a', '#007a63'][n] });
    svg(cushion, 'ellipse', { cy: 1, rx: 45, ry: 11, fill: ['#338ced', '#e76624', '#00a888'][n] });
    sheep = svg(parent, 'g', {});
    legs = [-15, 15].map(function (x) { return line(sheep, 'M' + x + ' -30V-3', DARK, 10); });
    body = svg(sheep, 'g', {});
    for (angle = 0; angle < 11; angle++) circle(body, 31 * Math.cos(angle * 0.5712), -52 + 23 * Math.sin(angle * 0.5712), 14, WOOL[n]);
    svg(body, 'ellipse', { cy: -52, rx: 34, ry: 26, fill: WOOL[n] });
    path(body, 'M-22 -44q6 7 12 0M8 -36q6 7 12 0M-8 -30q6 7 12 0', 'none', { stroke: '#cfc6bd', 'stroke-width': 2.4, 'stroke-linecap': 'round' });
    head = svg(body, 'g', {});
    path(head, 'M-17 -10C-34 -16 -42 -4 -38 4C-30 8 -20 4 -16 -2ZM17 -10C34 -16 42 -4 38 4C30 8 20 4 16 -2Z', '#4a404f');
    svg(head, 'ellipse', { rx: 20, ry: 27, fill: '#4a404f' });
    [[-13, -20], [0, -25], [13, -20]].forEach(function (at) { circle(head, at[0], at[1], 9.5, WOOL[n]); });
    eyes = svg(head, 'g', {});
    [-9, 9].forEach(function (x) { circle(eyes, x, -3, 7.6, '#fff'); });
    pupils = svg(eyes, 'g', {});
    [-9, 9].forEach(function (x) { circle(pupils, x, -3, 3.6, '#17131a'); });
    path(head, 'M-3 8L0 11L3 8Z', '#f2a6b0');
    mouth = path(head, '', 'none', { stroke: '#fff', 'stroke-width': 2.4, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
    WEAR[n](head);
    treat = drawBiscuit(sheep, 0, 0, 11);
    thought = svg(sheep, 'g', { transform: 'translate(0 -158)' });
    path(thought, 'M-24 -20H24Q32 -20 32 -12V12Q32 20 24 20H8L0 30L-8 20H-24Q-32 20 -32 12V-12Q-32 -20 -24 -20Z', '#fff');
    path(thought, 'M-15 0L0 -14L15 0H10V13H3V4H-3V13H-10V0Z', '#2b2530');
    alarm = svg(sheep, 'text', { y: [-138, -138, -156][n], 'text-anchor': 'middle', 'class': 'sheep-alarm' });
    alarm.textContent = '!';
    return function (view) {
      var x = HOME_X[n] + (PARTY_X[n] - HOME_X[n]) * view.away, beat = view.clock * 7 + n * 1.1, hop = 0, tilt = 0, isBlinking = (view.clock + n * 1.7) % 4.3 > 4.15;
      if (view.mood === 'hurry') { hop = Math.abs(Math.sin(view.clock * 17 + n)) * 13; tilt = view.isGoingHome ? -11 : 11; }
      else if (view.mood === 'happy') { hop = Math.abs(Math.sin(beat)) * 15; tilt = 11 * Math.sin(beat); }
      move(sheep, x, FEET - hop, ' rotate(' + tilt.toFixed(1) + ')');
      legs.forEach(function (leg, k) { leg.setAttribute('transform', 'rotate(' + (hop ? (k ? 20 : -20) * Math.sin(beat * 1.5) : 0).toFixed(1) + ' 0 -30)'); });
      move(head, 0, -86 + (hop ? 0 : 1.3 * Math.sin(view.clock * 2 + n)), ' rotate(' + (view.mood === 'happy' ? 9 * Math.sin(beat + 1) : 0).toFixed(1) + ')');
      eyes.setAttribute('transform', isBlinking && view.mood !== 'oh' ? 'translate(0 -3) scale(1 0.12)' : view.mood === 'oh' ? 'translate(0 0.6) scale(1.22)' : '');
      // In its place it looks at you, and now and then at the place of the party.
      if (view.mood === 'innocent') move(pupils, (view.clock + n * 2.3) % 7 > 5.6 ? 3.6 : 0, 1); else move(pupils, 0, view.mood === 'oh' ? 0 : -1);
      mouth.setAttribute('d', MOUTHS[view.mood]);
      mouth.setAttribute('fill', view.mood === 'happy' || view.mood === 'oh' ? '#8c2f42' : 'none');
      showIf(alarm, view.mood === 'oh');
      showIf(thought, view.isGoingHome && view.mood !== 'oh');
      showIf(treat, view.mood === 'happy' && view.treat < 0.8);
      move(treat, 30, -100 - 34 * view.treat);
    };
  }

  // The eyelids. Returns draw(how far they are shut, from 0 to 1).
  function makeLids(parent) {
    var lids = svg(parent, 'g', {}), lower = path(lids, '', '#241419'), upper = svg(lids, 'g', {}), n, x;
    path(upper, 'M-10 -520H730V-34Q360 44 -10 -34Z', '#2b181e');
    for (n = 0; n < 17; n++) {
      x = 24 + n * 42;
      line(upper, 'M' + x + ' ' + (4 - 38 * Math.pow((x - 360) / 370, 2)).toFixed(0) + 'q' + ((x - 360) / 40).toFixed(0) + ' 14 ' + ((x - 360) / 14).toFixed(0) + ' 25', '#0f080a', 4);
    }
    return function (shut) {
      showIf(lids, shut > 0);
      move(upper, 0, -90 + 380 * shut);
      lower.setAttribute('d', 'M-10 446H730V' + (446 - 192 * shut) + 'Q360 ' + (524 - 192 * shut) + ' -10 ' + (446 - 192 * shut) + 'Z');
    };
  }

  function makeScene(parent) {
    var picture = svg(parent, 'svg', { 'class': 'sheep-scene', viewBox: '0 0 720 436', role: 'img', 'aria-label': 'A bedroom at night, seen from the bed: three sheep at the foot of the bed, and a place for a party' });
    var room = makeRoom(svg(picture, 'g', {})), flock = NAMES.map(function (name, n) { return makeSheep(svg(picture, 'g', {}), n); }), bed = makeBed(svg(picture, 'g', {}));
    var caption = svg(picture, 'g', {}), says, lids, orders, small;
    svg(caption, 'rect', { x: 14, y: 12, width: 384, height: 76, rx: 12, fill: '#120c33', opacity: 0.88 });
    svg(caption, 'text', { x: 30, y: 41, 'class': 'sheep-title' }).textContent = 'What you did not see';
    says = svg(caption, 'text', { x: 30, y: 74, 'class': 'sheep-says' });
    lids = makeLids(picture);
    orders = svg(picture, 'g', { 'text-anchor': 'middle' });
    svg(orders, 'text', { x: 360, y: 150, 'class': 'sheep-count' }).textContent = 'Count to ten in your head.';
    small = svg(orders, 'text', { x: 360, y: 190, 'class': 'sheep-says' });
    small.textContent = 'Then open your eyes.';
    return { picture: picture, draw: function (view) {
      room(view.clock, view.fun);
      flock.forEach(function (draw, n) { draw(view.flock[n]); });
      bed(view.clock);
      showIf(caption, view.caption);
      setText(says, view.caption);
      lids(view.shut);
      showIf(orders, view.shut === 1);
    } };
  }

  // ---- the page

  function names(list) { return list.length > 1 ? list.slice(0, -1).join(', ') + ' and ' + list[list.length - 1] : list[0]; }
  function signed(biscuits) { return (biscuits < -0.05 ? '−' : '') + Math.abs(biscuits).toFixed(1) + ' biscuits'; }
  function inHundred(part, all) { return Math.round(100 * part / all) + ' of 100 nights'; }

  // Coming home is learned if it happens in most of the nights that you never end.
  function comesHome(sheep, data) { return sheep.home > data.long / 2; }
  function backText(sheep, data) {
    if (comesHome(sheep, data)) return examplePage.secondsText(sheep.back);
    return sheep.caught < data.tested / 2 ? 'stays in' : 'stays out';
  }
  function lessonText(data) {
    var isLearned = data.sheep.every(function (sheep) { return comesHome(sheep, data); });
    var isOrdered = data.sheep.every(function (sheep, n) { return n === 0 || backText(sheep, data) !== backText(data.sheep[n - 1], data) && sheep.back > data.sheep[n - 1].back; });
    if (!isLearned) return 'Nobody tells a sheep the time. It has only biscuits and fines to learn from, and in this run not every sheep learned to have a party and be back.';
    return 'Nobody tells a sheep the time. From biscuits and fines alone it learned when to go home' + (isOrdered ? ', and the smaller the fine, the longer it dares to stay.' : '. In this run, a smaller fine did not always make the party longer.');
  }

  function show(root, data) {
    var nets = data.sheep.map(function (sheep) { return { think: exampleNet.load(sheep.net.slice(0, 1)), wish: exampleNet.load(sheep.net.slice(1)) }; });
    var phase = START, clock = 0, since = 0, shutAt = 0, looked = 0, shut = 0, fun = 0, nights = [], results = [], isStill = examplePage.prefersStillness();
    var panels, left, right, scene, go, number, tally, rows, wake;

    function setPhase(next) { phase = next; since = 0; }
    function shutEyes() {
      nights = nets.map(function (net) { return liveNight(net, data, bell); });
      shutAt = performance.now();
      rows.forEach(function (row) { row.strip.textContent = ''; });
      setPhase(SHUT);
    }
    function openEyes() {
      looked = Math.min(data.longest * data.step, (performance.now() - shutAt) / 1000);
      results = nights.map(function (night, n) { return settle(night.places, steps(looked), data.sheep[n].fine, data); });
      rows.forEach(function (row, n) { drawStrip(row.strip, nights[n].places); });
      setPhase(LOOK);
    }
    function steps(seconds) { return limit(Math.floor(seconds / data.step + 1e-9), 0, data.longest); }

    // The night of a sheep as a bar from the moment you shut your eyes to the moment you open them.
    function drawStrip(strip, places) {
      var many = steps(looked), t, from, kind;
      function kindAt(t) { return places[t] === 0 ? 'home' : places[t] === data.way ? 'party' : 'way'; }
      for (t = 0; t < many;) {
        from = t;
        kind = kindAt(from);
        while (t < many && kindAt(t) === kind) t++;
        html(strip, 'i', kind).style.cssText = 'left:' + 100 * from / many + '%;width:' + 100 * (t - from) / many + '%';
      }
    }

    // The time with shut eyes is read from the clock of the computer, since frames can be late.
    function advance(passed) {
      var isParty;
      clock += passed;
      since += passed;
      if (phase === SHUT && performance.now() - shutAt >= data.longest * data.step * 1000) openEyes();
      if (phase === LOOK && since > LOOKING) setPhase(REPLAY);
      if (phase === REPLAY && since >= looked) setPhase(END);
      shut = limit(shut + (phase === SHUT ? passed : -passed) / LIDS, 0, 1);
      isParty = phase !== START && phase !== SHUT && sheepNow().some(function (sheep) { return sheep.away > 0; });
      fun = limit(fun + (isParty ? passed : -passed) * 4, 0, 1);
      draw();
    }

    // Where every sheep is and how it feels at the second that the picture shows.
    function sheepNow() {
      var isReplay = phase === REPLAY, done = steps(isReplay ? Math.min(since, looked) : looked);
      return NAMES.map(function (name, n) {
        var night = nights[n], view = { clock: clock, away: 0, mood: 'innocent', isGoingHome: false, treat: 1 }, from, to;
        if (phase === START || phase === SHUT) return view;
        from = done ? night.places[done - 1] : 0;
        to = isReplay && done < steps(looked) ? night.places[done] : from;
        view.away = (from + (to - from) * limit(since / data.step - done, 0, 1)) / data.way;
        if (!isReplay) { if (from > 0) view.mood = 'oh'; return view; }
        view.isGoingHome = view.away > 0 && !night.wishes[Math.min(done, data.longest - 1)];
        if (view.away === 1 && !view.isGoingHome) view.mood = 'happy'; else if (view.away > 0) view.mood = 'hurry';
        view.treat = since % 1;
        return view;
      });
    }

    function tallyText() {
      var caught, last, isMorning = looked >= data.longest * data.step;
      if (phase === START) return 'is what you count in your head, with your eyes shut.';
      if (phase === SHUT) return 'Count to ten. No clock for you either!';
      caught = NAMES.filter(function (name, n) { return results[n].isCaught; }).map(function (name) { return name.toLowerCase(); });
      last = results.reduce(function (last, result, n) { return result.back > results[last].back ? n : last; }, 0);
      return (isMorning ? 'is as long as a night can be here.' : 'is how long your eyes were shut.') + (looked < data.wished / 2 ? ' That was a quick ten!' : '') + ' ' +
        (caught.length === NAMES.length ? 'You caught all three!' : caught.length ? 'You caught ' + names(caught) + '.' :
          phase === LOOK ? 'All three are in their place. Were they there all the time?' : phase === REPLAY ? 'This is what they did.' :
            results[last].back > 0 ? NAMES[last] + ' was back ' + examplePage.secondsText(looked - results[last].back) + ' before you looked.' : 'Nobody had a party.');
    }

    function draw() {
      var isReplay = phase === REPLAY;
      scene.draw({
        clock: clock, shut: shut, fun: fun, flock: sheepNow(),
        caption: !isReplay ? '' : since < 1.6 ? 'They hear: “Eyes shut!”' : 'Nobody tells them: ' + examplePage.secondsText(since)
      });
      setText(go, phase === SHUT ? 'Open my eyes' : phase === START ? 'Close my eyes' : 'Close my eyes again');
      setText(number, phase === SHUT ? '? s' : phase === START ? data.wished + ' s' : examplePage.secondsText(looked));
      setText(tally, tallyText());
      rows.forEach(function (row, n) {
        row.strip.style.clipPath = 'inset(0 ' + (phase === END ? 0 : isReplay ? 100 * (1 - since / looked) : 100) + '% 0 0)';
        setText(row.earned, phase !== END ? '' : signed(results[n].biscuits));
      });
      wake();
    }

    function press() {
      if (phase !== SHUT) shutEyes(); else if (shut === 1) openEyes(); else return;      // the second click of a double click
      draw();
    }

    function makeRow(sheep, n) {
      var row = html(right, 'div', 'sheep-row'), words, night;
      row.style.setProperty('--own', COLOURS[n]);
      html(row, 'i', 'dot');
      words = html(row, 'span');
      html(words, 'b', '', NAMES[n]);
      html(words, 'small', '', 'Fine: ' + sheep.fine + ' biscuits. Caught in ' + inHundred(sheep.caught, data.tested) + '.');
      html(row, 'strong', '', backText(sheep, data));
      if (comesHome(sheep, data)) row.lastChild.prepend(html(row, 'small', '', 'back after'));
      night = html(row, 'div', 'sheep-night');
      return { strip: html(html(night, 'div', 'sheep-track'), 'div'), earned: html(night, 'span') };
    }

    examplePage.heading(root, 'Sheep without a clock', 'Close your eyes and count to ten. Three sheep want a party, and they must be back before you look. But nobody tells them the time.');
    panels = html(root, 'div', 'page-panels sheep-panels');
    left = examplePage.panel(panels, 'var(--orange)', 'Your bedroom', 'A sheep earns a biscuit for every second of party. If you see it out of its place, it pays a fine.');
    right = examplePage.panel(panels, 'var(--blue)', 'How long do they dare to stay?', 'Numbers: from a test. Bar: your last night.');
    scene = makeScene(left);
    scene.picture.addEventListener('click', press);
    go = html(left, 'button', 'sheep-go');
    go.onclick = press;
    left = html(left, 'div', 'sheep-tally');
    number = html(left, 'b');
    tally = html(left, 'p');
    left.setAttribute('aria-live', 'polite');
    left.setAttribute('aria-atomic', 'true');
    rows = data.sheep.map(makeRow);
    setText(examplePage.lesson(right), lessonText(data));
    html(right, 'p', 'sheep-note', 'Each sheep is a small neural network. Its only sense of time is its memory: ' + Math.round(1 / data.step) + ' times a second it recalls what it felt a moment ago, a little blurred, so it is never quite sure. It practised ' + data.practised.toLocaleString('en-US') + ' nights, those of its mother included. There and in the test, simulated people counted to ' + data.wished + ' and looked after ' + data.usual.toFixed(1) + ' seconds on average.');
    examplePage.reference(root, ['How people count to ten is estimated from ', ['Analysis of genetic and non-genetic factors influencing timing and time perception', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC4671567/'], ' (Bartholomew, Meck and Cirulli, 2015).']);
    wake = examplePage.frameLoop(function () { return !isStill || shut > 0 || (phase !== START && phase !== END); }, advance);
    draw();
  }

  return { show: show };
}());
