// Shows a fly that steals sugar and a dome that falls on it: flyView.show(element, data) is the only entry.
// data is what CatchThisFly.lpr writes. The fly, the dome and the two simulated hands are those of its procedure Play.
var flyView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var FPS = 30, REACT = [0.20, 0.30], PHONE = [0.05, 0.20];              // steps in a second; seconds
  var DOWN = 15, HELD = 30, AWAY = 3, BUMP_PAUSE = 6, WARM = 3 * FPS, TRY = 6 * FPS, SEEN_STEPS = 16;
  var YOU = 0, WAITS = 1, EARLY = 2, HANDS = ['Your hand', 'The waiting hand', 'The early hand'], HAND_COLOURS = ['#e3b58f', '#f2c230', '#338ced'];
  var FLIES = ['Hands like ours', 'Slower hands', 'Quicker hands'], OUR_FLY = 0;
  var OWN_TAPS = 4, WAITING_TAPS = 7;                                    // so many taps of the visitor, or of the waiting hand, before the page offers the early hand
  var IDLE_SECONDS = 12;                                                 // after this time without a tap a simulated hand plays
  var QUICKEST = REACT[0] + PHONE[0];                                    // seconds from the landing until the dome of a waiting hand can be down
  var DART = 2, HOP = 3;                                                 // steps that the fly needs to come down, or to another place
  var SLOWER = 5, REPLAY_BEFORE = 2, REPLAY_AFTER = 4, REPLAY_REST = 1.5; // times; steps; steps; seconds
  var TABLE = 250, OPEN_HEIGHT = 185, CHERRY = [192, 173], GLASS = [188, 99];   // places in the picture; the feet of the fly

  function between(range, random) { return range[0] + (range[1] - range[0]) * random(); }
  function mix(a, b, part) { return a + (b - a) * part; }
  function count(value) { return value.toLocaleString('en-US'); }
  function secondsText(steps) { return (steps / FPS).toFixed(2) + '\xa0s'; }
  function percentText(test) { return (100 * test.hits / Math.max(1, test.taps)).toFixed(1) + ' %'; }
  // The time that waiting hands need, if they are slower than ours by shift seconds.
  function handTime(shift) { return 'about ' + (QUICKEST + shift).toFixed(2) + ' to ' + (REACT[1] + PHONE[1] + shift).toFixed(2) + '\xa0s'; }
  function staysTooLong(fly) { return fly.stays === 0 || fly.stays / FPS > QUICKEST; }

  // The fly and the dome, one step after the other. The fly does what its network finds likelier.
  function makeWorld(fly, random) {
    var world = { step: -1, since: Math.floor(random() * 20), isSitting: false, isUnder: false, opens: -HELD, left: -Infinity, bumped: -1, wasCaught: false };
    world.landed = -world.since - 8;

    function wantsChange(step, since) {
      var sits = world.isSitting;
      return fly([sits ? 1 : 0, sits ? since / 8 : 0, sits ? 0 : since / 30, (step - world.landed) / 30 - 1, 0])[0] > 0;
    }
    function leave() {
      world.isSitting = false;
      world.since = 0;
      world.left = world.step;
    }
    world.isClosed = function () { return world.step < world.opens; };
    // The dome falls now. Returns whether the fly is under it.
    world.shut = function () {
      world.isUnder = world.wasCaught = world.isSitting;
      world.opens = world.step + (world.isUnder ? HELD : DOWN);
      return world.isUnder;
    };
    // In how many steps the flying fly comes down, or 0 if that takes more than most steps.
    world.comesIn = function (most) {
      for (var n = 1; n <= most; n++) if (world.since + n - 1 >= AWAY && wantsChange(world.step + n, world.since + n - 1)) return n;
      return 0;
    };
    // hand is null while the visitor plays. Calls fallen() when the hand lets the dome fall.
    world.advance = function (hand, fallen) {
      var step = ++world.step;
      if (world.isUnder) {
        if (step >= world.opens) { world.isUnder = false; leave(); }
      } else if ((world.isSitting || world.since >= AWAY) && wantsChange(step, world.since)) {
        if (world.isSitting) leave();
        else if (world.isClosed()) { world.bumped = step; world.since = AWAY - BUMP_PAUSE; }
        else { world.isSitting = true; world.since = 0; world.landed = step; world.wasCaught = false; }
      }
      if (hand && hand.falls(world)) fallen();
      world.since++;
      if (hand) hand.look(world);
    };
    return world;
  }

  // The hand that waits until it sees the fly land.
  function makeWaitingHand(random) {
    var fallsAt = -1;
    return {
      falls: function (world) {
        if (world.landed === world.step && fallsAt < 0) fallsAt = world.step + Math.max(1, Math.floor(FPS * (between(REACT, random) + between(PHONE, random))));
        if (fallsAt !== world.step) return false;
        fallsAt = -1;
        return true;
      },
      look: function () { }
    };
  }

  // The early hand, a neural network of its own. Its eyes show what was there some steps ago. Every tap is a new game: it watches first, then it has one tap.
  function makeEarlyHand(early, world, random) {
    var network = exampleNet.load(early.net), seen = [], landings, began, react, phone, fallsAt = -1;
    function newGame(step) {
      landings = [];
      began = step + WARM + Math.floor(random() * FPS);
      react = Math.ceil(FPS * between(REACT, random));
      phone = Math.ceil(FPS * between(PHONE, random));
    }
    function limited(value) { return Math.min(4, value); }
    function odds(step) {
      var known = landings.filter(function (landing) { return landing <= step - react; }), n = known.length;
      return network([seen[(step - react) % SEEN_STEPS] ? 1 : 0,
        n > 0 ? limited((step - react - known[n - 1]) / 6 - 3) : 4,
        n > 1 ? limited((known[n - 1] - known[n - 2]) / 6 - 6) : 4,
        n > 2 ? limited((known[n - 2] - known[n - 3]) / 6 - 6) : 4,
        (step - began) / 90 - 1])[0];
    }
    newGame(Math.max(world.step, world.opens));
    return {
      falls: function () {
        if (world.landed === world.step) landings.push(world.step);
        return fallsAt === world.step;
      },
      look: function () {
        var step = world.step;
        seen[step % SEEN_STEPS] = world.isSitting;
        if (fallsAt === step) { fallsAt = -1; newGame(world.opens); }
        else if (fallsAt < 0 && step >= began + TRY) newGame(step);
        else if (fallsAt < 0 && step >= began && odds(step) >= early.enough) fallsAt = step + Math.max(1, phone);
      }
    };
  }

  // Where the fly is in the picture. It hops from place to place in the air; the world alone decides when it comes down and leaves.
  function makeFlight(world) {
    var from = [60, 60], to = from, start = 0, steps = 1, rest = 0, isComing = false, face = 1;
    function isInDome(place) { return Math.abs(place[0] - 200) < 105 && place[1] > 80; }
    function place(now) {
      var part = Math.max(0, Math.min(1, (now - start) / steps));
      part = part * (2 - part);
      return [mix(from[0], to[0], part), mix(from[1], to[1], part)];
    }
    function hop(target, length) {
      from = place(world.step);
      to = target;
      start = world.step;
      steps = length;
      rest = Math.floor(Math.random() * 4);
      if (Math.abs(to[0] - from[0]) > 4) face = to[0] < from[0] ? -1 : 1;
    }
    function hopInAir() {
      var here = place(world.step), target;
      do target = [35 + 330 * Math.random(), 85 + 110 * Math.random()];
      while (isInDome(target) || Math.hypot(target[0] - here[0], target[1] - here[1]) < 60);
      hop(target, HOP);
    }
    return {
      // After every step of the world.
      advance: function () {
        var step = world.step, comes;
        if (world.isUnder) { if (step >= start + steps) hop([158 + 76 * Math.random(), 142 + 28 * Math.random()], HOP); }
        else if (world.isSitting) { from = to = CHERRY; isComing = false; }
        else if (world.left === step || world.bumped === step) { isComing = false; hopInAir(); }
        else if (!isComing) {
          comes = world.comesIn(DART);
          if (comes) { isComing = true; hop(step + comes < world.opens ? GLASS : CHERRY, comes); }
          else if (step >= start + steps + rest) hopInAir();
        }
      },
      // The dome missed: the fly must not be drawn inside of it.
      dodge: function () {
        var here = place(world.step);
        if (isComing) to = GLASS;
        if (isInDome(here)) { from = [here[0] < 200 ? 95 : 305, Math.min(here[1], 150)]; start = world.step; }
      },
      pose: function (now) {
        var here = place(now), isFlying = world.isUnder || !world.isSitting, part = Math.min(1, (now - start) / steps);
        return { now: now, x: here[0] + (isFlying ? 1.6 * Math.sin(now * 2.3) : 0), y: here[1] + (isFlying ? 2.2 * Math.sin(now * 1.7) : 0), face: face, isFlying: isFlying,
          tilt: isFlying ? 22 * Math.sin(Math.PI * Math.max(0, part)) - 8 : 0, closed: world.isClosed() ? 1 : Math.max(0, 1 - (now - world.opens) / 6) };
      }
    };
  }

  function drawPlace(picture, id) {
    var shades = svg(picture, 'defs', {});
    function shade(name, kind, places, colours) {
      var gradient = svg(shades, kind, Object.assign({ id: id + name }, places));
      colours.forEach(function (colour, n) { svg(gradient, 'stop', { offset: n / (colours.length - 1), 'stop-color': colour }); });
      return 'url(#' + id + name + ')';
    }
    svg(picture, 'rect', { width: 400, height: 300, fill: shade('wall', 'linearGradient', { x2: 0, y2: 1 }, ['#a9d3dc', '#f6ecd2']) });
    svg(picture, 'path', { d: 'M20 0H128L78 226H-60ZM150 0H215L178 226H98Z', fill: 'rgba(255,255,255,.22)' });
    svg(picture, 'rect', { y: 226, width: 400, height: 74, fill: shade('wood', 'linearGradient', { x2: 0, y2: 1 }, ['#c98d55', '#8f5a30']) });
    svg(picture, 'path', { d: 'M0 240H400M0 262Q120 256 400 264M0 284H400', fill: 'none', stroke: 'rgba(80,40,15,.22)', 'stroke-width': 1.5 });
    svg(picture, 'ellipse', { cx: 200, cy: 254, rx: 92, ry: 13, fill: 'rgba(60,30,10,.35)' });
    svg(picture, 'ellipse', { cx: 200, cy: 249, rx: 76, ry: 11, fill: '#fbfbf8', stroke: '#c9d2d6' });
    svg(picture, 'ellipse', { cx: 200, cy: 249, rx: 50, ry: 6, fill: '#dfe5e6' });
    svg(picture, 'path', { d: 'M214 178Q216 140 238 122', fill: 'none', stroke: '#5f7a35', 'stroke-width': 3.5, 'stroke-linecap': 'round' });
    svg(picture, 'path', { d: 'M224 146Q240 128 262 142Q246 158 224 146Z', fill: '#5fa548' });
    svg(picture, 'circle', { cx: 200, cy: 212, r: 42, fill: shade('cherry', 'radialGradient', { cx: 0.36, cy: 0.32, r: 0.75 }, ['#ff6a6a', '#d3182f', '#6d0719']) });
    svg(picture, 'path', { d: 'M204 176Q214 183 226 178', fill: 'none', stroke: '#6d0719', 'stroke-width': 2.5, 'stroke-linecap': 'round' });
    svg(picture, 'ellipse', { cx: 178, cy: 203, rx: 6, ry: 12, transform: 'rotate(28 178 203)', fill: 'rgba(255,255,255,.65)' });
    [[170, 183], [177, 178], [183, 175], [190, 173], [197, 173], [204, 173], [174, 187], [181, 182], [187, 179], [194, 178], [201, 179], [208, 182], [184, 187], [192, 185], [200, 186]].forEach(function (grain, n) {
      svg(picture, 'rect', { x: grain[0], y: grain[1], width: 3.6, height: 3.6, transform: 'rotate(' + n * 37 + ' ' + grain + ')', fill: n % 3 ? '#fff' : '#e4eef5' });
    });
  }

  // A fly that looks to the right and stands on 0, 0. Returns draw(pose).
  function makeFly(picture) {
    var fly = svg(picture, 'g', {}), wings, sitting;
    var back = svg(fly, 'ellipse', { 'class': 'fly-wing', cy: -13, rx: 5, ry: 14 });
    svg(fly, 'path', { 'class': 'fly-leg', d: 'M-2 -8L-9 -6L-11 0M2 -8L0 -4L1 0M6 -8L10 -5L10 0' });
    svg(fly, 'ellipse', { cx: -9, cy: -10, rx: 10.5, ry: 6.5, transform: 'rotate(-8 -9 -10)', fill: '#27414a' });
    svg(fly, 'path', { d: 'M-15 -14.5Q-13 -9 -15 -4.5M-10 -16Q-8 -10 -10 -4M-5 -16.5Q-3 -10 -5 -4', fill: 'none', stroke: '#6f98a0', 'stroke-width': 1.2 });
    svg(fly, 'ellipse', { cx: 3, cy: -12, rx: 7.5, ry: 6.5, fill: '#343b42' });
    svg(fly, 'circle', { cx: 12, cy: -11, r: 5, fill: '#23292e' });
    svg(fly, 'ellipse', { cx: 13, cy: -12, rx: 3.6, ry: 4.3, fill: '#c22f2f' });
    svg(fly, 'circle', { cx: 14, cy: -14, r: 1.1, fill: '#ffd9d0' });
    sitting = svg(fly, 'path', { 'class': 'fly-wing', d: 'M4 -17Q-12 -25 -25 -13Q-12 -8 4 -14Z' });
    wings = [back, svg(fly, 'ellipse', { 'class': 'fly-wing', cy: -13, rx: 5, ry: 14 })];
    var mouth = svg(fly, 'path', { 'class': 'fly-leg', d: 'M14 -7L15 0' });
    return function (pose) {
      var beat = 34 * Math.sin(pose.now * 9.7);
      fly.setAttribute('transform', 'translate(' + pose.x.toFixed(2) + ' ' + pose.y.toFixed(2) + ') scale(' + 1.35 * pose.face + ' 1.35) rotate(' + (-pose.tilt).toFixed(1) + ')');
      wings.forEach(function (wing, n) {
        wing.setAttribute('visibility', pose.isFlying ? 'visible' : 'hidden');
        wing.setAttribute('transform', 'translate(1 -15) rotate(' + (n ? 18 + beat : -38 - beat).toFixed(1) + ')');
      });
      sitting.setAttribute('visibility', pose.isFlying ? 'hidden' : 'visible');
      mouth.setAttribute('visibility', pose.isFlying ? 'hidden' : 'visible');
    };
  }

  // The table with the cherry, the fly and the dome. id keeps the colours of two pictures apart.
  function makePicture(parent, id, box, label) {
    var picture = svg(parent, 'svg', { 'class': 'fly-picture', viewBox: box, role: 'img', 'aria-label': label }), fly, dome, drawFly;
    drawPlace(picture, id);
    drawFly = makeFly(picture);
    dome = svg(picture, 'g', { 'class': 'fly-dome' });
    svg(dome, 'path', { d: 'M0 -160V-460', stroke: '#8a6a45', 'stroke-width': 2 });
    svg(dome, 'path', { 'class': 'glass', d: 'M-85 0V-70A85 80 0 0 1 85 -70V0Q0 14 -85 0Z' });
    svg(dome, 'path', { d: 'M-68 -22V-70Q-64 -108 -36 -128', fill: 'none', stroke: 'rgba(255,255,255,.85)', 'stroke-width': 7, 'stroke-linecap': 'round' });
    svg(dome, 'path', { d: 'M70 -20V-58', fill: 'none', stroke: 'rgba(255,255,255,.55)', 'stroke-width': 4, 'stroke-linecap': 'round' });
    svg(dome, 'circle', { cy: -157, r: 8, fill: '#e3b04b', stroke: '#9a6d1f' });
    fly = { picture: picture, dome: dome };
    fly.draw = function (pose) {
      drawFly(pose);
      dome.setAttribute('transform', 'translate(200 ' + (TABLE - OPEN_HEIGHT * (1 - pose.closed)).toFixed(1) + ')');
    };
    return fly;
  }

  // An arm that holds the knob of the dome. Its colour is the CSS colour of the element.
  function makeHand(dome) {
    var hand = svg(dome, 'g', { fill: 'currentColor', stroke: 'rgba(40,25,10,.55)', 'stroke-width': 1.5, 'stroke-linejoin': 'round' });
    svg(hand, 'path', { d: 'M-15 -190L-19 -470H19L15 -190Z', fill: '#4a5560' });
    svg(hand, 'path', { d: 'M-14 -192H14L20 -172Q21 -158 14 -151Q0 -146 -14 -151Q-21 -158 -20 -172Z' });
    svg(hand, 'path', { d: 'M-9 -170V-150M0 -170V-148M9 -170V-150', fill: 'none' });
    svg(hand, 'rect', { x: -18, y: -200, width: 36, height: 11, rx: 4 });
    return hand;
  }

  // Shows the last seconds of a tap again, slower: the small picture, a time line and a sentence.
  function makeReplay(parent) {
    html(parent, 'h3', 'fly-title', 'The last tap in slow motion (' + SLOWER + ' times slower)');
    var box = html(parent, 'div', 'fly-replay'), scene = makePicture(box, 'replay', '90 78 220 190', 'The last tap in slow motion');
    var words = html(box, 'div'), track = html(words, 'div', 'fly-track'), stay = html(track, 'i', 'stay'), mark = html(track, 'i', 'mark'), now = html(track, 'i', 'now');
    var text = html(words, 'p', 'fly-note'), frames, wanted, shown, at;
    function percent(steps) { return 100 * (steps + REPLAY_BEFORE) / (shown.end - shown.start) + '%'; }
    function begin() {
      shown = wanted;
      wanted = null;
      shown.frames = frames.filter(function (frame) { return frame.now >= shown.start - 1; });
      at = shown.start;
      track.style.visibility = '';
      stay.style.left = percent(0);
      stay.style.width = 100 * (shown.leaves - shown.landed) / (shown.end - shown.start) + '%';
      mark.style.left = percent(shown.fell - shown.landed);
      setText(text, shown.text);
    }
    return {
      record: function (pose) {
        frames.push(pose);
        if (frames.length > 200) frames.shift();
        if (wanted && pose.now >= wanted.end && (!shown || at >= shown.end + REPLAY_REST * FPS / SLOWER)) begin();
      },
      // A tap that came soon after a landing: all times in steps. A tap during a replay is not shown.
      want: function (tap) {
        if (wanted || shown && at < shown.end) return;
        tap.start = tap.landed - REPLAY_BEFORE;
        tap.end = tap.fell + REPLAY_AFTER;
        wanted = tap;
      },
      // Starts empty, for a new fly.
      clear: function (pose) {
        frames = [];
        wanted = shown = null;
        track.style.visibility = 'hidden';
        setText(text, 'Wait for the next tap.');
        scene.draw(pose);
      },
      advance: function (seconds) {
        var n = 1, a, b, part, pose;
        if (!shown) return;
        at += seconds * FPS / SLOWER;
        while (n < shown.frames.length - 1 && shown.frames[n].now < Math.min(at, shown.end)) n++;
        a = shown.frames[n - 1];
        b = shown.frames[n];
        part = Math.max(0, Math.min(1, (at - a.now) / (b.now - a.now)));
        pose = Object.assign({}, b, { now: Math.min(at, shown.end) });
        ['x', 'y', 'tilt', 'closed'].forEach(function (key) { pose[key] = mix(a[key], b[key], part); });
        scene.draw(pose);
        now.style.left = Math.min(100, 100 * (at - shown.start) / (shown.end - shown.start)) + '%';
      }
    };
  }

  function flyText(fly, number) {
    var hands = FLIES[number].toLowerCase(), text = 'The fly practised with ' + count(fly.landings) + ' landings against ' + hands +
      (number === OUR_FLY ? '' : ', which have the dome down ' + handTime(fly.shift) + ' after the landing') + '. ';
    if (fly.taps === 0) return text + 'In a test it did not land once: it is never caught, and it gets no sugar.';
    return text + (fly.stays ? 'Now it stays ' + secondsText(fly.stays) + '. ' : 'It has not learned to leave in time. ') + 'In a test, ' + hands + ' that wait caught it with ' + count(fly.hits) + ' of ' + count(fly.taps) + ' taps.';
  }

  function waitingText(number, fly, score) {
    var practised = 'This fly practised against ' + FLIES[number].toLowerCase() + (fly.stays ? ' and stays ' + secondsText(fly.stays) : '') + '. ';
    if (score.taps === 0) return 'The waiting hand taps when it sees the fly on the cherry. Will it be quick enough?';
    if (score.caught === 0 && !staysTooLong(fly)) {
      return number === OUR_FLY ? 'Too late every time: the fly stays only ' + secondsText(fly.stays) + ', and this hand needs at least about ' + QUICKEST.toFixed(2) +
        '\xa0s. Nobody told the fly: it found out in practice. Can you do better?' : practised + 'The waiting hand is too late every time.';
    }
    if (score.caught > 0 && staysTooLong(fly) && fly.shift > 0) return practised + 'That is too long here: this waiting hand is quicker. The fly learned the hands it met, not hands in general.';
    if (score.caught > 0 && staysTooLong(fly)) return 'This time the fly has not learned to leave in time: even the waiting hand catches it.';
    return 'The waiting hand taps when it sees the fly. Tap the picture: can you do better?';
  }

  // last: the last tap of the visitor.
  function lessonText(player, number, fly, score, last, canChoose) {
    if (fly.taps === 0) return 'This fly stays away from the cherry.' + (canChoose ? ' Choose another fly.' : '');
    if (player === WAITS) return waitingText(number, fly, score);
    if (player === EARLY) {
      if (score.caught === 0) return 'The early hand watches the fly for a few seconds. Then it taps once.';
      return staysTooLong(fly) ? 'The early hand, as slow as the waiting hand, catches this fly, too.' :
        'The early hand is as slow as the waiting hand, but it taps before it sees the landing. The fly learned to escape hands that wait, not hands that know when it comes.';
    }
    if (last && last.isCaught) {
      return 'Caught, ' + last.delay.toFixed(2) + '\xa0s after the landing!' + (last.delay < QUICKEST ?
        ' The waiting hand needs at least about ' + QUICKEST.toFixed(2) + '\xa0s. Did you tap before you saw the fly sit?' : '');
    }
    if (score.taps < OWN_TAPS) return 'Your turn. First do what everybody does: wait until you see the fly on the cherry, then tap.';
    if (staysTooLong(fly)) return 'This fly stays ' + (fly.stays ? secondsText(fly.stays) : 'long') + '. Wait until you see it, but be quick.';
    return 'The fly stays only ' + secondsText(fly.stays) + '. If you wait until you see it, you are probably too late. ' +
      (fly.every ? 'But it comes back about every ' + secondsText(fly.every) + '. ' : '') + 'Tap just before it lands.';
  }

  function show(root, data) {
    var random = Math.random, networks = data.flies.map(function (fly) { return exampleNet.load(fly.net); });
    var scoresOfFlies = networks.map(function () { return [0, 1, 2].map(function () { return { taps: 0, caught: 0 }; }); });
    var world, flight, hand, game, scores, last, verdict = '', waiting = 0, idle = 0, player = WAITS, number = OUR_FLY;
    var left, right, box, scene, arm, name, message, caught, lesson, cards, rules, next, choice, flyButtons, about, replay;
    var hasEarlyHand, hasOtherFlies;                                     // whether the story has come to them

    function now() { return world.step + waiting; }
    function takeOver(newPlayer) {
      player = newPlayer;
      idle = 0;
      last = null;
      verdict = '';
      hand = player === WAITS ? makeWaitingHand(random) : player === EARLY ? makeEarlyHand(data.early, world, random) : null;
    }
    function chooseFly(newNumber) {
      number = newNumber;
      world = makeWorld(networks[number], random);
      flight = makeFlight(world);
      scores = scoresOfFlies[number];
      waiting = 0;
      replay.clear(flight.pose(now()));
      takeOver(player);
    }
    function showFly(newNumber) {
      if (player === EARLY && newNumber !== OUR_FLY) player = WAITS;     // the early hand knows only one fly
      chooseFly(newNumber);
      game.draw();
    }
    // The next step of the story: the words on the big button and what a click does, or null.
    function nextStep() {
      var other = data.flies.findIndex(function (fly, n) { return n !== OUR_FLY && fly.taps > 0; });
      if (!hasEarlyHand && (scores[YOU].taps >= OWN_TAPS || scores[WAITS].taps >= WAITING_TAPS)) {
        return { text: 'Next: the early hand tries it', act: function () { hasEarlyHand = true; takeOver(EARLY); } };
      }
      if (hasEarlyHand && !hasOtherFlies && scores[EARLY].taps > 0 && other >= 0) {
        return { text: 'Next: a fly that knows ' + FLIES[other].toLowerCase(), act: function () { hasOtherFlies = true; player = WAITS; chooseFly(other); } };
      }
      return null;
    }
    // The dome falls at the present moment: a press is not delayed, for the visitor's own hand and screen are slow enough.
    function fall() {
      var fell = now(), comes = world.isSitting ? 0 : world.comesIn(3 * FPS), hasJustLeft = !world.isSitting && !world.wasCaught && world.left > world.landed;
      var isLate = hasJustLeft && (comes === 0 || fell - world.left <= comes), isCaught = world.shut();
      var tap = { isCaught: isCaught, delay: (fell - world.landed) / FPS, landed: world.landed, fell: fell, leaves: isCaught ? fell : world.left };
      scores[player].taps++;
      if (isCaught) scores[player].caught++; else flight.dodge();
      last = tap;
      verdict = isCaught ? 'Caught!' : isLate ? (fell - world.left < 0.15 ? 'Just too late' : 'Too late by ' + secondsText(fell - world.left)) : comes ? 'Too early' : 'It stays away';
      tap.text = 'Green: the fly sits' + (isCaught ? '' : ', for ' + secondsText(tap.leaves - tap.landed)) + '. Orange: the dome is down, about ' +
        secondsText(fell - tap.landed) + ' after the landing. ' + (isCaught ? 'The fly is still there.' : 'The fly has gone.') + ' White: now.';
      if (isCaught || isLate) replay.want(tap);
      scene.dome.classList.toggle('caught', isCaught);
      scene.dome.classList.toggle('missed', !isCaught);
    }
    function press() {
      if (!game.isPlaying()) return;
      if (player !== YOU) takeOver(YOU);
      idle = 0;
      if (!world.isClosed()) fall();
      game.draw();
    }
    function advance(seconds) {
      idle += seconds;
      if (player === YOU && idle > IDLE_SECONDS) takeOver(WAITS);
      for (waiting += seconds * FPS; waiting >= 1;) {
        waiting--;
        world.advance(hand, fall);
        flight.advance();
      }
      replay.record(flight.pose(now()));
      replay.advance(seconds);
    }
    function draw() {
      var score = scores[player], fly = data.flies[number], step;
      scene.draw(flight.pose(now()));
      if (!world.isClosed()) scene.dome.classList.remove('caught', 'missed');
      if (player !== YOU && !world.isClosed()) verdict = '';
      setText(message, !game.isPlaying() ? 'Press Play' : verdict || (player === YOU ? 'Tap!' : 'Tap to play yourself'));
      setText(name, HANDS[player]);
      arm.style.color = HAND_COLOURS[player];
      setText(caught, score.caught + ' of ' + score.taps);
      setText(lesson, lessonText(player, number, fly, score, last, data.flies.some(function (other) { return other.taps > 0; })));
      cards.results.forEach(function (result, n) { setText(result, scores[n].taps ? scores[n].caught + ' of ' + scores[n].taps : '–'); });
      examplePage.press(cards.buttons, player);
      examplePage.press(flyButtons, number);
      setText(about, flyText(fly, number));
      setText(rules[YOU], number === OUR_FLY && fly.taps && !staysTooLong(fly) ? 'Can you beat chance? Of taps at random moments, ' + percentText(data.random) + ' caught it.' : 'With your own eyes.');
      step = nextStep();
      next.hidden = !step;
      if (step) setText(next, step.text);
      cards.buttons[EARLY].hidden = !hasEarlyHand;
      choice.hidden = !hasOtherFlies;
      cards.buttons[EARLY].disabled = number !== OUR_FLY;                              // its network knows only one fly
      setText(rules[EARLY], number === OUR_FLY ? 'A neural network, too, and just as slow. It learned when to tap: in a test, ' + percentText(data.early) + ' of its taps caught this fly.' :
        'Cannot play here: it knows only the fly that practised against hands like ours.');
    }

    examplePage.heading(root, data.title, data.problem, data.solver);
    game = examplePage.endlessPlayer(root, { advance: advance, draw: draw });
    left = examplePage.panel(game.panels, 'var(--line)', 'Drop the glass dome on the fly', 'Tap the picture or press the space bar.');
    scene = makePicture(left, 'scene', '0 48 400 252', 'A fly, a cherry with sugar and a glass dome. Press to drop the dome.');
    scene.picture.setAttribute('role', 'button');
    scene.picture.setAttribute('tabindex', 0);
    arm = makeHand(scene.dome);
    name = svg(scene.picture, 'text', { 'class': 'fly-message fly-name', x: 12, y: 70 });
    message = svg(scene.picture, 'text', { 'class': 'fly-message', x: 200, y: 287 });
    box = html(left, 'div', 'fly-score');
    caught = html(box, 'b');
    html(box, 'span', '', 'taps caught the fly');
    lesson = examplePage.lesson(left);
    replay = makeReplay(left);
    right = examplePage.panel(game.panels, 'var(--line)', 'Who drops the dome?', 'Taps that caught this fly since you opened the page.');
    cards = examplePage.cards(right, 'Who drops the dome', [
      { name: 'You', colour: HAND_COLOURS[YOU] },
      { name: HANDS[WAITS], rule: 'Simulated, as slow as ours. It taps when it sees the fly: the dome is down ' + handTime(0) + ' after the landing.', colour: HAND_COLOURS[WAITS] },
      { name: HANDS[EARLY], colour: HAND_COLOURS[EARLY] }
    ], function (newPlayer) {
      takeOver(newPlayer);
      game.draw();
    });
    rules = cards.buttons.map(function (button) { return button.querySelector('small'); });
    next = html(right, 'button', 'page-next page-next-fixed');
    next.onclick = function () { nextStep().act(); game.draw(); };
    choice = html(right, 'div', 'fly-choice');
    flyButtons = examplePage.buttons(choice, 'The fly practised against', FLIES, showFly);
    about = html(right, 'p', 'fly-note');
    examplePage.reference(root, ['The reaction times of people and the delays of phones follow Nicosia et al. (2022), ',
      ['To BYOD or not: Are device latencies important for bring-your-own-device (BYOD) smartphone cognitive testing?', 'https://doi.org/10.3758/s13428-022-01925-1'], '.']);

    scene.picture.addEventListener('pointerdown', function (event) { if (event.button === 0) press(); });
    scene.picture.addEventListener('mousedown', function (event) { event.preventDefault(); });   // no focus frame after a click
    // A button that was clicked gives the space bar back to the dome; a button reached with the Tab key keeps it.
    root.addEventListener('click', function (event) { if (event.detail > 0 && document.activeElement) document.activeElement.blur(); });
    document.addEventListener('keydown', function (event) {
      var isOnPicture = document.activeElement === scene.picture;
      if (!isOnPicture && (event.key !== ' ' || document.activeElement !== document.body) || event.key !== ' ' && event.key !== 'Enter') return;
      event.preventDefault();
      if (!event.repeat) press();
    });
    number = Math.max(0, data.flies.findIndex(function (fly) { return fly.taps > 0; }));    // some flies never land
    hasEarlyHand = hasOtherFlies = data.flies[OUR_FLY].taps === 0;       // without our fly the story cannot be told: show everything
    chooseFly(number);
    game.draw();
  }

  return { show: show };
}());
