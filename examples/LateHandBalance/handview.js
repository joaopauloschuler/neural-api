// Shows two people who balance rods on a fingertip, and why one of them drops the short ones: handView.show(element, data) is the only entry.
// data is what LateHandBalance.lpr writes. The rod, the hand and their numbers are those of TRide in that program.
var handView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText, secondsText = examplePage.secondsText;
  var RAD = Math.PI / 180, GRAVITY = 9.81, MAX_PUSH = 5, MAX_SPEED = 0.8, REACH = 1.5, WINDY = 0.05, GUST_TIME = 0.5;
  var START_LEAN = 3 * RAD, LOST = 45 * RAD, TICK = 0.02, SUBSTEPS = 4, PARTS = 4;        // PARTS: averages of the own pushes
  var FINGER = 1.4, READY_SECONDS = 0.8, LYING_SECONDS = 1.2, NUDGE = 1.5 * RAD;             // metres above the ground; seconds
  var GREEN = 0, ORANGE = 1, PEOPLE = ['Green person', 'Orange person'], COLOURS = ['var(--green)', 'var(--orange)'];
  var SLOW = 0.25, REAL = 1, WATCH_SECONDS = 5;                                             // before the page says that a rod stays up
  // One picture for each rod of the program, in its order.
  var PICTURES = [drawPencil, drawRuler, drawBranch, drawWalkingStick, drawBroom, drawStaff, drawJavelin, drawPole, drawTree];

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function mix(a, b, part) { return a + (b - a) * part; }
  function mixMoments(a, b, part) { return { lean: mix(a.lean, b.lean, part), x: mix(a.x, b.x, part) }; }
  function lengthText(metres) { return metres < 1 ? Math.round(metres * 100) + ' cm' : +metres.toFixed(2) + ' m'; }

  function lateText(hand) { return +(hand.delay * TICK).toFixed(2) + ' s'; }

  // One physics step of a rod on a hand that wants to push that hard, from -1 to 1.
  function moveRod(now, length, push, wind, seconds) {
    var speed = limit(now.v + seconds * MAX_PUSH * push, -MAX_SPEED, MAX_SPEED), place = limit(now.x + seconds * speed, -REACH, REACH), turn;
    if (Math.abs(place) === REACH) speed = 0;
    turn = now.turn + 1.5 / length * (seconds * (GRAVITY * Math.sin(now.lean) + wind * Math.cos(now.lean)) - (speed - now.v) * Math.cos(now.lean));
    return { lean: now.lean + seconds * turn, turn: turn, x: place, v: speed };
  }

  // One try of TRide with its network. hand has delay and network; dice() gives numbers from 0 to 1.
  function makeRide(length, hand, dice) {
    var ride = { now: { lean: START_LEAN * (2 * dice() - 1), turn: 0, x: 0, v: 0 }, seconds: 0, isDown: false };
    var wind = WINDY * gauss(), keep = Math.exp(-TICK / GUST_TIME), seen = [], pushed = [], inputs = [];      // the oldest one comes first
    while (seen.length < hand.delay + 2) seen.push(ride.now);
    while (pushed.length < hand.delay) pushed.push(0);

    function gauss() { return Math.sqrt(-2 * Math.log(1 - dice())) * Math.cos(2 * Math.PI * dice()); }
    function averagePush(part) {
      var from = Math.floor(part * hand.delay / PARTS), to = Math.floor((part + 1) * hand.delay / PARTS), sum = 0, ago;
      for (ago = from + 1; ago <= to; ago++) sum += pushed[hand.delay - ago];
      return sum / Math.max(1, to - from);
    }
    // Half the difference between the push for this rod and the push for its mirror image.
    function wantedPush() {
      var part, push;
      inputs = [seen[1].lean * 10, seen[1].turn * 6, seen[1].x * 0.3, seen[1].v * 0.5];
      for (part = 0; part < PARTS; part++) inputs.push(averagePush(part));
      inputs.push(Math.log(length / 1.5) / 2);
      push = hand.network(inputs)[0];
      for (part = 0; part < inputs.length - 1; part++) inputs[part] = -inputs[part];
      return (push - hand.network(inputs)[0]) / 2;
    }
    ride.before = ride.now;
    ride.seen = function (part) { return mixMoments(seen[0], seen[1], part); };
    ride.step = function () {
      var push = wantedPush(), n;
      ride.before = ride.now;
      for (n = 0; n < SUBSTEPS; n++) ride.now = moveRod(ride.now, length, push, wind, TICK / SUBSTEPS);
      wind = keep * wind + Math.sqrt(1 - keep * keep) * WINDY * gauss();
      ride.seconds += TICK;
      seen.push(ride.now); seen.shift();
      pushed.push(push); pushed.shift();
      ride.isDown = Math.abs(ride.now.lean) > LOST;
    };
    // A tap to one side, as strong as if the rod leaned by NUDGE more: a long rod needs a slower tap for that.
    ride.nudge = function (side) {
      ride.now = { lean: ride.now.lean, turn: ride.now.turn + side * NUDGE * Math.sqrt(1.5 * GRAVITY / length), x: ride.now.x, v: ride.now.v };
      seen[seen.length - 1] = ride.now;
    };
    return ride;
  }

  // After how many seconds a rod is lost that nobody balances.
  function fallSeconds(length) {
    var now = { lean: START_LEAN, turn: 0, x: 0, v: 0 }, seconds = 0;
    for (; now.lean < LOST; seconds += TICK / SUBSTEPS) now = moveRod(now, length, 0, 0, TICK / SUBSTEPS);
    return seconds;
  }

  // A rod that has slipped off the finger: its lower end drops to the ground while it tips over.
  function makeFall(now, length) {
    var fall = { lean: now.lean, x: now.x, height: FINGER, lying: 0 }, turn = now.turn, speed = 0, DT = 0.005;
    fall.advance = function (seconds) {
      var flat;
      for (; seconds > 0 && !fall.lying; seconds -= DT) {
        speed += GRAVITY * DT;
        turn += 1.5 / length * GRAVITY * Math.sin(fall.lean) * DT;
        if (fall.height > 0) fall.x += now.v * DT;
        fall.height = Math.max(0, fall.height - speed * DT);
        flat = Math.acos(-Math.min(1, fall.height / length));            // here its tip touches the ground
        fall.lean = limit(fall.lean + turn * DT, -flat, flat);
        if (fall.height === 0 && Math.abs(fall.lean) >= flat) fall.lying = DT;
      }
      if (fall.lying) fall.lying += Math.max(0, seconds);
    };
    return fall;
  }

  // A hand that tries again and again. It counts the falls of the rod it has now.
  function makeHolder(hand) {
    var holder = {}, length, ready, waiting, fall;
    function begin() {
      holder.ride = makeRide(length, hand, Math.random);
      ready = READY_SECONDS;
      waiting = 0;
      fall = null;
    }
    holder.take = function (newLength) {
      length = newLength;
      holder.falls = 0;
      begin();
    };
    holder.advance = function (seconds) {
      if (fall) {
        fall.advance(seconds);
        if (fall.lying > LYING_SECONDS) begin();
      } else if (ready > 0) ready -= seconds;
      else for (waiting += seconds; waiting >= TICK && !fall; waiting -= TICK) {
        holder.ride.step();
        if (holder.ride.isDown) {
          holder.falls++;
          fall = makeFall(holder.ride.now, length);
        }
      }
    };
    holder.nudge = function (side) { if (!fall && ready <= 0) holder.ride.nudge(side); };
    // The rod, the hand and the rod as the hand sees it, between the last two steps.
    holder.pose = function () {
      var part = limit(waiting / TICK, 0, 1), now = mixMoments(holder.ride.before, holder.ride.now, part);
      return { hand: fall ? holder.ride.now.x : now.x, rod: fall || { lean: now.lean, x: now.x, height: FINGER }, seen: fall ? null : holder.ride.seen(part) };
    };
    return holder;
  }

  // The pictures are in centimetres. A rod stands on 0, 0 and ends at 0, -length.
  function shape(parent, path, fill, stroke, width) {
    return svg(parent, 'path', { d: path, fill: fill || 'none', stroke: stroke || 'none', 'stroke-width': width || 0 });
  }
  function box(parent, left, top, width, height, fill, radius) {
    return svg(parent, 'rect', { x: left, y: top, width: width, height: height, rx: radius || 0, fill: fill });
  }
  function drawPencil(g, length) {
    box(g, -0.6, -length + 2.2, 1.2, length - 2.2, '#5a4412', 0.2);
    box(g, -0.5, -length + 2.2, 1, length - 4.3, '#ffc52e');
    box(g, -0.5, -2.1, 1, 1.1, '#b9c2c9');
    box(g, -0.5, -1, 1, 0.9, '#f08d8d', 0.2);
    shape(g, 'M-.6 ' + (2.2 - length) + 'L0 ' + -length + 'L.6 ' + (2.2 - length) + 'Z', '#efcf9f', '#5a4412', 0.1);
    shape(g, 'M-.2 ' + (0.8 - length) + 'L0 ' + -length + 'L.2 ' + (0.8 - length) + 'Z', '#222');
  }
  function drawRuler(g, length) {
    var n, marks = '';
    box(g, -1.6, -length, 3.2, length, '#6b4a1c', 0.3);
    box(g, -1.4, 0.2 - length, 2.8, length - 0.4, '#f1cf8c', 0.2);
    for (n = 1; n < length; n++) marks += 'M-1.4 ' + -n + 'h' + (n % 5 ? 0.8 : 1.5);
    shape(g, marks, '', '#4a3414', 0.14);
  }
  function drawBranch(g, length) {
    shape(g, 'M0 0Q.8 ' + -length * 0.3 + ' 0 ' + -length * 0.55 + 'T0 ' + -length + 'M.2 ' + -length * 0.45 + 'l5 -8M-.2 ' + -length * 0.68 + 'l-4 -7', '', '#6d4524', 1.5);
    [[5, -length * 0.45 - 8, 40], [-4.3, -length * 0.68 - 7, -35], [0, -length + 2, 10]].forEach(function (leaf) {
      shape(g, 'M0 0Q-3 -4 0 -8Q3 -4 0 0Z', '#3f9a4c', '#256b30', 0.3).setAttribute('transform', 'translate(' + leaf[0] + ' ' + leaf[1] + ') rotate(' + leaf[2] + ')');
    });
  }
  function drawWalkingStick(g, length) {
    var handle = 'M0 -1V' + (5 - length) + 'q0 -4 5 -4t5 6';
    shape(g, handle, '', '#3b2110', 3);
    shape(g, handle, '', '#8f5426', 2);
    box(g, -1.6, -4, 3.2, 4, '#222', 0.8);
  }
  function drawBroom(g, length) {
    box(g, -1.6, 20 - length, 3.2, length - 20, '#5b3c18', 1);
    box(g, -1.1, 20 - length, 2.2, length - 20.5, '#e2b06a', 0.8);
    shape(g, 'M-15 ' + (18 - length) + 'L-18 ' + -length + 'H18L15 ' + (18 - length) + 'Z', '#e9c54f', '#8a6a17', 0.8);
    shape(g, 'M-9 ' + (17 - length) + 'l-2 -15M-3 ' + (17 - length) + 'l-1 -15M3 ' + (17 - length) + 'l1 -15M9 ' + (17 - length) + 'l2 -15', '', '#b08a22', 0.7);
    box(g, -16, 16 - length, 32, 6, '#c23b3b', 2);
  }
  function drawStaff(g, length) {
    shape(g, 'M0 0V' + -length, '', '#3f2712', 4.4);
    shape(g, 'M0 -.5V' + (0.6 - length), '', '#a8713c', 3.2);
    shape(g, 'M0 ' + (28 - length) + 'v16', '', '#2f6fb5', 4.6);
    shape(g, 'M0 0v-5', '', '#4d555c', 4.6);
  }
  function drawJavelin(g, length) {
    shape(g, 'M-1 0L-2.2 ' + -length * 0.5 + 'L-1.2 ' + (25 - length) + 'L0 ' + -length + 'L1.2 ' + (25 - length) + 'L2.2 ' + -length * 0.5 + 'L1 0Z', '#4b8fd6', '#1d3a57', 1.2);
    shape(g, 'M0 ' + -length * 0.5 + 'v-16', '', '#d13a3a', 4.4);
    shape(g, 'M-1 ' + (25 - length) + 'L0 ' + -length + 'L1 ' + (25 - length) + 'Z', '#59656f', '#29323a', 0.9);
  }
  function drawPole(g, length) {
    shape(g, 'M0 0V' + -length, '', '#243441', 7);
    shape(g, 'M0 -1V' + (1 - length), '', '#ffd34d', 4.6);
    shape(g, 'M0 0v-14M0 ' + (90 - length) + 'v-34M0 ' + (45 - length) + 'v-6', '', '#243441', 7);
  }
  function drawTree(g, length) {
    var n, y, half;
    shape(g, 'M-3 0L-20 -60L-9 ' + -length * 0.85 + 'H9L20 -60L3 0Z', '#7b5233', '#4b2f1a', 3);
    for (n = 0; n < 5; n++) {
      y = -length * (0.2 + 0.14 * n);
      half = length * (0.17 - 0.026 * n);
      shape(g, 'M' + -half + ' ' + y + 'Q0 ' + (y + 45) + ' ' + half + ' ' + y + 'L0 ' + (n === 4 ? -length : y - length * 0.25) + 'Z', n % 2 ? '#3a8a4e' : '#2f7743', '#1f5630', 4);
    }
  }

  // A house and a street of ordinary size, so that every rod shows how long it is.
  function drawPlace(picture, id) {
    var ground = FINGER * 100, bricks = svg(svg(picture, 'defs', {}), 'pattern', { id: id, width: 25, height: 15, patternUnits: 'userSpaceOnUse' }), wall, n;
    shape(bricks, 'M0 .5H25M0 8H25M.5 .5V8M13 8V15', '', '#b9a893', 1);
    shape(picture, 'M-5000 ' + ground + 'V-60Q-3800 -420 -2600 -120T-900 -200T1100 -160T2600 -260T5000 -80V' + ground + 'Z', '#a9cbb0');
    for (n = -6; n <= 6; n++) if (n < -1 || n > 1) {
      svg(picture, 'circle', { cx: n * 420, cy: -40 - 30 * Math.abs(n % 3), r: 110 + 15 * (n % 2), fill: '#7fb48c' });
      box(picture, n * 420 - 9, 40, 18, ground - 40, '#8a6a4d');
    }
    shape(picture, 'M-620 -200L-520 -430H380L480 -200Z', '#a5533f');
    box(picture, -560, -200, 980, 200 + ground, '#dccfbe');
    wall = box(picture, -560, -200, 980, 200 + ground, 'url(#' + id + ')');
    box(picture, 160, ground - 212, 104, 212, '#f7f3ea');
    box(picture, 167, ground - 205, 90, 205, '#3d6d8c');
    svg(picture, 'circle', { cx: 246, cy: ground - 100, r: 4, fill: '#f2d06b' });
    [-420, -230].forEach(function (left) {
      box(picture, left - 6, -126, 122, 112, '#f7f3ea');
      box(picture, left, -120, 110, 100, '#8fb9d0');
      shape(picture, 'M' + (left + 55) + ' -120v100M' + left + ' -70h110', '', '#f7f3ea', 5);
    });
    box(picture, -5000, ground, 10000, 3000, '#6f7b82');
    box(picture, -5000, ground, 10000, 7, '#97a3aa');
    return wall;
  }

  // The person from the side, with the fingertip at 0, 0. Returns pose(place of the hand, whether the rod is on the finger).
  function drawPerson(parent, shirt) {
    var SKIN = '#f0bd95', LINE = '#6b4028', ground = FINGER * 100, legs, g = svg(parent, 'g', { 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }), mouth;
    function limb(path, colour, width) { return shape(g, path, '', colour, width); }
    function finger(left, top, width, height) {
      box(g, left, top, width, height, SKIN, width / 2).setAttribute('style', 'stroke:' + LINE + ';stroke-width:.35');
    }
    legs = ['#26364a', '#31445c'].map(function (colour) { return { leg: limb('', colour, 13), shoe: limb('', '#20262b', 8) }; });
    shape(g, 'M-58 6Q-58 -3 -46 -4Q-34 -3 -33 8L-34 54H-57Z', shirt, 'rgba(0,0,0,.35)', 1);
    box(g, -50, -14, 9, 14, SKIN, 3);
    svg(g, 'ellipse', { cx: -44, cy: -23, rx: 9.5, ry: 11.5, fill: SKIN, stroke: LINE, 'stroke-width': 0.5 });
    shape(g, 'M-35 -25l3.4 3.6l-3.4 .8Z', SKIN, LINE, 0.4);
    shape(g, 'M-37 -32Q-44 -38 -51 -33Q-57 -28 -53 -15Q-49 -17 -49 -23Q-46 -29 -37 -32Z', '#4a2f20');
    svg(g, 'circle', { cx: -38, cy: -25.6, r: 1.1, fill: '#1e2429' });
    mouth = limb('', '#8a3b2e', 0.9);
    limb('M-46 8L-22 38L-12 30', 'rgba(0,0,0,.35)', 11);
    limb('M-46 8L-22 38', shirt, 10);
    limb('M-22 38L-12 30', shirt, 9.6);
    limb('M-11 29L2 18.5', LINE, 6.4);
    limb('M-11 29L2 18.5', SKIN, 5.7);
    finger(-1, 0, 2, 10);
    shape(g, 'M-1 8Q-1.6 12 -1 15Q0 19 3 19.4Q6.6 18.6 6.9 15V9Z', SKIN, LINE, 0.35);
    finger(1.1, 5.4, 1.9, 6);
    finger(3.1, 5.9, 1.9, 5.8);
    finger(5.1, 6.8, 1.8, 5);
    limb('M0 14.6Q1.6 12 4.4 11.6', LINE, 2.6);
    limb('M0 14.6Q1.6 12 4.4 11.6', SKIN, 2);
    return function (place, isHolding) {
      legs.forEach(function (one, n) {
        var swing = Math.sin(place / 14 + n * Math.PI), foot = -46 + (n ? 5 : -5) + 15 * swing, lift = 4 * Math.max(0, Math.cos(place / 14 + n * Math.PI));
        one.leg.setAttribute('d', 'M-46 58Q' + (-41 + 8 * swing).toFixed(1) + ' 96 ' + foot.toFixed(1) + ' ' + (ground - 7 - lift).toFixed(1));
        one.shoe.setAttribute('d', 'M' + foot.toFixed(1) + ' ' + (ground - 4 - lift).toFixed(1) + 'h10');
      });
      mouth.setAttribute('d', isHolding ? 'M-40 -16.6Q-37.5 -15.6 -36 -17.6' : 'M-38.6 -16.4a1.2 1.4 0 1 0 .1 0Z');
    };
  }

  // The picture of one person. Returns take(number of the rod), advance(seconds) for the camera, and draw(holder).
  function makeScene(parent, label, id, shirt, data) {
    var picture = svg(parent, 'svg', { 'class': 'hand-scene', role: 'img', 'aria-label': label, preserveAspectRatio: 'xMidYMid slice' });
    var wall = drawPlace(picture, id), ghost = svg(picture, 'g', { opacity: 0.5 }), person = svg(picture, 'g', {}), poseOf = drawPerson(person, shirt), rod = svg(picture, 'g', {});
    var target = 1, shown = 0, eye = 0;
    function place(g, x, height, lean) {
      g.setAttribute('transform', 'translate(' + (x * 100).toFixed(2) + ' ' + ((FINGER - height) * 100).toFixed(2) + ') rotate(' + (lean / RAD).toFixed(3) + ')');
    }
    return {
      picture: picture,
      take: function (n) {
        target = data.lengths[n];
        [ghost, rod].forEach(function (g) {
          g.replaceChildren();
          PICTURES[n](g, target * 100);
        });
      },
      advance: function (seconds, handX) {
        shown *= Math.pow(target / shown, Math.min(1, 7 * seconds));
        eye += (handX - eye) * Math.min(1, 5 * seconds);
      },
      draw: function (holder, isPlaying) {
        var pose = holder.pose(), size = picture.getBoundingClientRect(), top, height, width;
        if (!isPlaying || !shown) { shown = target; eye = pose.hand; }
        top = shown * 108 + 14;
        height = top + Math.min(FINGER * 100 + 6 + shown * 8, 10 + 165 * shown);
        width = height * size.width / Math.max(1, size.height);
        picture.setAttribute('viewBox', [eye * 100 - 12 - width / 2, -top, width, height].map(function (value) { return value.toFixed(2); }).join(' '));
        wall.setAttribute('opacity', limit(1.6 - height / 450, 0, 1).toFixed(2));
        place(rod, pose.rod.x, pose.rod.height, pose.rod.lean);
        ghost.setAttribute('visibility', pose.seen ? 'visible' : 'hidden');
        if (pose.seen) place(ghost, pose.seen.x, FINGER, pose.seen.lean);
        person.setAttribute('transform', 'translate(' + (pose.hand * 100).toFixed(2) + ' 0)');
        poseOf(pose.hand * 100, !!pose.seen);
      }
    };
  }

  function canHold(data, hand, n) { return hand.held[n] >= data.heldShare * data.tests; }
  function shortestHeld(data, hand) { return hand.held.findIndex(function (count, n) { return canHold(data, hand, n); }); }

  // The slider for the rod, with the test results of both people below it. Returns its box, the slider and set(number of the rod).
  function makeChooser(root, data, choose) {
    var chooser = html(root, 'div', 'hand-chooser'), title = html(chooser, 'b', 'hand-rod'), slider = html(chooser, 'input'), scale;
    function row(label, texts, className) {
      html(chooser, 'span', 'hand-label', label);
      var line = html(chooser, 'div', className);
      return texts.map(function (text) { return html(line, 'span', '', String(text)); });
    }
    slider.type = 'range';
    slider.min = 0;
    slider.max = data.lengths.length - 1;
    slider.step = 1;
    slider.setAttribute('aria-label', 'Length of the rod');
    slider.oninput = function () { choose(+slider.value); };
    scale = row('Attempts out of ' + data.tests + ' in which the rod stayed up for ' + data.testSeconds + ' s', data.lengths.map(lengthText), 'hand-scale');
    data.hands.forEach(function (hand, h) {
      row(PEOPLE[h], hand.held, 'hand-results').forEach(function (cell, n) {
        cell.style.setProperty('--own', COLOURS[h]);
        html(cell, 'i').style.opacity = 0.8 * hand.held[n] / data.tests;
      });
    });
    return { box: chooser, slider: slider, set: function (n) {
      var name = data.names[n] + ', ' + lengthText(data.lengths[n]);
      slider.value = n;
      slider.setAttribute('aria-valuetext', name);
      setText(title, name);
      scale.forEach(function (label, i) { label.className = i === n ? 'chosen' : ''; });
    } };
  }

  // The steps of the story, as far as the test of this run supports them: the pencil, why it falls, a long rod, the tree. The visitor follows.
  function makeStory(data) {
    var orange = data.hands[ORANGE], shortest = shortestHeld(data, orange), tree = data.lengths.length - 1, steps = [{ rod: 0, next: 'Now you: choose a rod' }];
    if (shortest === 0) return steps;
    steps.push({ rod: 0, isWhy: true });
    if (shortest > 0) steps.push({ rod: shortest, isLonger: true });
    if (shortest > 0 && shortest < tree && canHold(data, orange, tree)) steps.push({ rod: tree });
    steps.forEach(function (step, n) {
      var following = steps[n + 1];
      step.next = !following ? 'Now you: choose a rod' : following.isWhy ? 'Why? See it in slow motion' : 'Next: a ' + data.names[following.rod];
    });
    return steps;
  }

  function aloneText(data, n) { return 'Left alone, this ' + data.names[n] + ' falls in ' + secondsText(fallSeconds(data.lengths[n])); }

  // What the visitor sees in a step of the story. falls: how often each person has dropped the rod. isSeen: whether the visitor has seen what happens.
  function storyText(data, step, falls, isSeen) {
    var name = data.names[step.rod], late = lateText(data.hands[ORANGE]), held = data.hands[ORANGE].held[step.rod], tree = data.lengths.length - 1, text;
    if (step.isWhy) {
      if (!isSeen) return 'Watch the orange person: a pale ' + name + ' stays behind the real one. It is what this person sees: the ' + name + ' as it was ' + late + ' ago.';
      return 'The pale ' + name + ' is what the orange person sees: the ' + name + ' as it was ' + late + ' ago.' +
        (falls[ORANGE] ? ' It still stands when the real one is already falling. So the hand moves too late.' : '') +
        (shortestHeld(data, data.hands[ORANGE]) < 0 ? ' In this run the orange person did not learn to hold a longer rod reliably.' : '');
    }
    if (step.rod === 0) {
      if (!isSeen) return 'Both begin with a ' + name + ' of ' + lengthText(data.lengths[0]) + '.';
      if (falls[ORANGE] && falls[GREEN]) return 'Both drop the ' + name + '.';
      return (falls[GREEN] ? 'The green person drops the ' : 'The green person holds the ') + name + '. The orange person ' + (falls[ORANGE] ? 'drops it.' : 'holds it, too.');
    }
    if (!isSeen) return (step.isLonger ? 'Now both get a ' : 'And a ') + name + ' of ' + lengthText(data.lengths[step.rod]) + (step.isLonger ? '. The orange person still sees everything ' + late + ' late.' : '?');
    text = falls[ORANGE] ? 'The orange person dropped it this time, but held it in ' + held + ' of ' + data.tests + ' attempts.' : 'The orange person holds it!';
    if (step.isLonger) text += ' ' + aloneText(data, step.rod) + ', the ' + data.names[0] + ' in ' + secondsText(fallSeconds(data.lengths[0])) + '. A long rod falls slowly: that leaves time to catch it.';
    if (!canHold(data, data.hands[ORANGE], tree)) text += ' But in this run the orange person held the ' + data.names[tree] + ' in only ' + data.hands[ORANGE].held[tree] + ' of ' + data.tests + ' attempts.';
    if (step.rod === tree) text += ' So for somebody who sees late, a tree is easier to balance than a pencil.';
    return text;
  }

  function lessonText(data, n) {
    var hand = data.hands[ORANGE], shortest = shortestHeld(data, hand), alone = aloneText(data, n);
    if (canHold(data, hand, n)) return alone + '. That is slow enough for the orange person.';
    if (hand.held[n] > 0) return alone + '. The orange person held it in some attempts and dropped it in others.';
    if (n < shortest) return alone + '. That is too fast for somebody who sees it ' + lateText(hand) + ' late. Try a longer one.';
    return alone + '. The orange person dropped it in every attempt.';
  }

  function show(root, data) {
    var story = makeStory(data), act = 0, isSeen = false, watched = 0, hasChosen = false, side = 1;
    var player, bar, speeds, chooser, hands, box, lesson, next, nudgeBoth, rod;

    function isVisitorsTurn() { return act === story.length; }
    function take(n) {
      rod = n;
      hands.forEach(function (hand) {
        hand.holder.take(data.lengths[n]);
        hand.scene.take(n);
      });
      chooser.set(n);
    }
    function choose(n) {
      hasChosen = true;
      take(n);
      player.draw();
    }
    // Begins the step number act of the story, or the visitor's turn after the last one.
    function begin() {
      isSeen = false;
      watched = 0;
      next.hidden = true;
      if (isVisitorsTurn()) {
        chooser.box.hidden = nudgeBoth.hidden = speeds.hidden = false;
        root.classList.add('hand-free');
        chooser.slider.focus({ preventScroll: true });
      } else {
        take(story[act].rod);
        setText(next, story[act].next);
      }
      player.setSpeed(!isVisitorsTurn() && story[act].isWhy ? SLOW : REAL);
    }
    function advance(seconds) {
      var falls;
      hands.forEach(function (hand) {
        hand.holder.advance(seconds);
        hand.scene.advance(seconds, hand.holder.pose().hand);
      });
      if (isVisitorsTurn() || isSeen) return;
      watched += seconds;
      falls = hands[ORANGE].holder.falls;
      isSeen = watched > WATCH_SECONDS + READY_SECONDS || falls > (story[act].rod === 0 && !story[act].isWhy ? 1 : 0);
      if (!isSeen) return;
      next.hidden = false;
      if (document.activeElement === document.body) next.focus({ preventScroll: true });
    }
    function draw() {
      hands.forEach(function (hand) {
        var holder = hand.holder;
        hand.scene.draw(holder, player.isPlaying());
        setText(hand.clock, secondsText(holder.ride.seconds));
        setText(hand.falls, holder.falls === 0 ? 'not dropped yet' : 'dropped ' + (holder.falls === 1 ? 'once' : holder.falls + ' times'));
      });
      setText(lesson, !isVisitorsTurn() ? storyText(data, story[act], hands.map(function (hand) { return hand.holder.falls; }), isSeen) :
        hasChosen ? lessonText(data, rod) : 'Your turn: drag the slider to give both another rod. Or nudge the rods.');
    }
    function nudge(holder, way) { if (isVisitorsTurn() && player.isPlaying()) holder.nudge(way); }
    function makeHand(hand, h) {
      var panel = examplePage.panel(player.panels, COLOURS[h], PEOPLE[h], 'Sees the rod as it was ' + lateText(hand) + ' ago' + (h === ORANGE ? ' (drawn pale).' : '.'));
      var holder = makeHolder({ delay: hand.delay, network: exampleNet.load(hand.net) });
      var scene = makeScene(panel, PEOPLE[h] + ' with a rod on a fingertip', 'hand-bricks-' + h, COLOURS[h], data), line = html(panel, 'p', 'hand-clock');
      scene.picture.onclick = function (event) {
        var size = scene.picture.getBoundingClientRect();
        nudge(holder, event.clientX < size.left + size.width / 2 ? 1 : -1);
      };
      return { holder: holder, scene: scene, clock: html(line, 'b'), falls: html(line, 'span') };
    }

    examplePage.heading(root, data.title, data.problem, 'Two simulated people try it. Both practised equally long, also with the pencil. The only difference: the green person sees the rod almost at once, ' +
      'the orange person sees it ' + lateText(data.hands[ORANGE]) + ' late.');
    box = html(root, 'div', 'hand-story');
    lesson = examplePage.lesson(box);
    next = html(box, 'button', 'page-next page-next-fixed');
    next.onclick = function () {
      act++;
      begin();
      player.play();
    };
    nudgeBoth = html(box, 'button', 'hand-nudge', 'Nudge both rods');
    nudgeBoth.onclick = function () {
      hands.forEach(function (hand) { nudge(hand.holder, side); });
      side = -side;
    };
    chooser = makeChooser(root, data, choose);
    player = examplePage.endlessPlayer(root, { speeds: [SLOW, REAL], speedNames: ['Slow motion', 'Real time'], advance: advance, draw: draw });
    bar = player.panels.previousSibling;
    speeds = bar.lastChild;
    root.appendChild(bar);
    hands = data.hands.map(makeHand);
    chooser.box.hidden = nudgeBoth.hidden = speeds.hidden = true;
    html(root, 'p', 'hand-note', 'Each person is a small neural network. Both practised with six lengths from 18 cm to 15 m and are told how long the rod is. ' +
      'In the simulation every rod is a thin, even stick, and its weight makes no difference; the pictures only show how long it is.');
    html(bar, 'span', 'hand-note hand-hint', 'After a nudge, watch how far the pale rod is behind. Tap a picture to nudge only that rod.');
    examplePage.reference(root, ['About people who do this: Milton et al. (2009), ',
      ['The time-delayed inverted pendulum: Implications for human balance control', 'https://doi.org/10.1063/1.3141429'],
      '. With a delay of about 0.23 s, experts balance sticks down to 32 cm: Milton et al. (2016), ',
      ['Control at stability’s edge minimizes energetic costs: expert stick balancing', 'https://doi.org/10.1098/rsif.2016.0212'], '.']);
    window.addEventListener('resize', draw);
    begin();
  }

  return { show: show };
}());
