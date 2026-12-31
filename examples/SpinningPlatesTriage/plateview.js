// Shows two jugglers with twelve spinning plates each: plateView.show(element, data) is the only entry.
// data is what SpinningPlatesTriage.lpr writes. The plates and the jugglers are those of its procedure Step.
var plateView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var PLATES = 12, GAP = 0.25, HZ = 20, SECONDS = 60;                     // the poles stand 25 cm apart; steps in a second
  var FRESH = 3, FRICTION = 0.45, CRITICAL = 1.5, GROWTH = 2.7, CALM = 2.5, FALL = 35;   // turns a second; degrees
  var SPIN_STEPS = 6, SPEED = 0.9;                                        // steps; m/s
  var TOP = -150, TURN = 2 * Math.PI;                                     // a pole ends 150 cm above the floor
  var REST = 1500;                                                        // milliseconds without a new game, for taps that come too late
  var ORANGE = 0, BLUE = 1, YOU = 2, TEST = 3;                            // the steps of the story
  var CALM_AFTER = 15, FASTER = 4;                                        // seconds until the page shortens a game that one only watches; how much
  var WAYS = [['Goes to any plate, by chance', 'var(--line)'], ['The orange juggler: goes to the plate that wobbles most', 'var(--orange)'],
    ['Goes to the plate that falls soonest, but prefers near ones', 'var(--line)'], ['Looks after five neighbouring plates, lets the others fall', 'var(--line)']];
  var COLOURS = ['#ffd34d', '#7fd6c2', '#f59ab5', '#9cc4ff'];

  // The numbers of the program: every game has its own luck, so both jugglers meet the same.
  function roll(table) {
    var dice = table.dice;
    dice ^= dice << 13; dice ^= dice >>> 17; dice ^= dice << 5;
    table.dice = dice >>> 0;
    return table.dice / 4294967296;
  }

  function newTable(dice) {
    var table = { dice: dice, step: 0, spin: [], lean: [], passedOver: [], fellAt: [], hand: 0, handBefore: 0, lastWay: 1, target: -1, busy: 0 }, i;
    for (i = 0; i < PLATES; i++) {
      table.spin.push(CRITICAL + 0.2 + (FRESH - CRITICAL - 0.2) * roll(table));
      table.lean.push(CALM);
      table.passedOver.push(false);
    }
    i = Math.trunc(PLATES * roll(table));
    table.spin[i] = FRESH;
    table.hand = table.handBefore = i * GAP;
    return table;
  }

  function isUp(table, i) { return table.lean[i] < FALL; }
  function standing(table) { return table.lean.filter(function (lean) { return lean < FALL; }).length; }
  function best(table, score) {
    var chosen = -1, most = 0, i, value;
    for (i = 0; i < PLATES; i++) if (isUp(table, i)) {
      value = score(i);
      if (chosen < 0 || value > most) { most = value; chosen = i; }
    }
    return chosen;
  }

  // The orange juggler: always to the plate that wobbles most. While none wobbles: to the slowest.
  function mostWobbly(table) { return best(table, function (i) { return 100 * table.lean[i] - table.spin[i]; }); }

  // The network gives every plate a score, and the blue juggler goes to the highest.
  function networkPlayer(network) {
    return function (table) {
      var up = standing(table);
      return best(table, function (i) {
        var near = 0, fast = 0, j, n;
        for (j = 0; j < PLATES; j++) if (j !== i && isUp(table, j)) {
          n = Math.exp(-4 * Math.pow((i - j) * GAP, 2));
          near += n;
          fast += n * table.spin[j];
        }
        return network([table.spin[i] - CRITICAL, Math.log(table.lean[i] / CALM) - 1, 2 * Math.abs(i * GAP - table.hand) / SPEED - 1,
          Math.sign(i * GAP - table.hand) * table.lastWay, near / 2 - 1, fast / (near + 0.1) - CRITICAL, up / 6 - 1])[0];
      });
    };
  }

  // The juggler goes to plate number chosen: every plate that wobbles more is passed over, until he goes there.
  function setTarget(table, chosen) {
    table.target = chosen;
    if (chosen < 0) return;
    table.passedOver[chosen] = false;
    table.lean.forEach(function (lean, i) { if (isUp(table, i) && lean > table.lean[chosen]) table.passedOver[i] = true; });
  }
  function isLetFall(table, i) { return table.passedOver[i] && !isUp(table, i); }
  function hasLetFall(table) { return table.lean.some(function (lean, i) { return isLetFall(table, i); }); }

  // One step of the program. choose(table) names the plate to go to next, or -1 to wait.
  function advance(table, choose) {
    var i, path;
    table.step++;
    table.handBefore = table.hand;
    for (i = 0; i < PLATES; i++) if (isUp(table, i) && !(table.busy > 0 && table.target === i)) {
      table.spin[i] = Math.max(0, table.spin[i] - FRICTION / HZ);
      table.lean[i] = Math.max(CALM, table.lean[i] * (1 + GROWTH * (1 - table.spin[i] / CRITICAL) / HZ));
      if (!isUp(table, i)) {
        table.fellAt[i] = table.step;
        if (table.target === i) table.target = -1;
      }
    }
    if (table.busy > 0) {
      if (--table.busy > 0) return;
      table.spin[table.target] = FRESH * (0.85 + 0.3 * roll(table));
      table.lean[table.target] = CALM;
      table.target = -1;
    }
    if (table.target < 0) setTarget(table, choose(table));
    if (table.target < 0) return;
    path = table.target * GAP - table.hand;
    if (path !== 0) table.lastWay = Math.sign(path);
    if (Math.abs(path) > SPEED / HZ) table.hand += Math.sign(path) * SPEED / HZ;
    else {
      table.hand = table.target * GAP;
      table.busy = SPIN_STEPS;
    }
  }

  // The visitor as a player: the juggler goes to the plate of the last tap. A tap on the way changes the way.
  function makeVisitor() {
    var next = -1;
    function choose(table) {
      var chosen = next >= 0 && isUp(table, next) ? next : -1;
      next = -1;
      return chosen;
    }
    function nearest(table, place) { return best(table, function (i) { return -Math.abs(i - place); }); }
    choose.send = function (table, place) {
      var plate = nearest(table, place);
      if (table.busy > 0 && plate === table.target) return;
      next = plate;
      if (table.busy === 0) table.target = -1;
    };
    // direction -1, 0 or 1: the plate to the left, the plate where the juggler is, the plate to the right.
    choose.sendAside = function (table, direction) {
      var from = next >= 0 ? next : table.target >= 0 ? table.target : nearest(table, table.hand / GAP), i = from + direction;
      while (i >= 0 && i < PLATES && !isUp(table, i)) i += direction || 1;
      if (i >= 0 && i < PLATES) choose.send(table, i);
    };
    return choose;
  }

  // ---- the pictures, in centimetres; the floor is at 0 --------------------------------------------------------------

  function path(parent, d, fill, stroke, width) {
    return svg(parent, 'path', { d: d, fill: fill || 'none', stroke: stroke || 'none', 'stroke-width': width || 0 });
  }
  function move(e, x, y, turn) {
    e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (turn ? ' rotate(' + turn.toFixed(1) + ')' : ''));
  }
  function setVisible(e, isVisible) { e.setAttribute('visibility', isVisible ? 'visible' : 'hidden'); }

  function drawStage(picture) {
    var x, folds = '', boards = '';
    svg(picture, 'rect', { x: -22, y: -186, width: 319, height: 186, fill: '#8f2433' });
    for (x = -16; x < 300; x += 22) folds += 'M' + x + ' -186V-8';
    path(picture, folds, '', 'rgba(50,0,12,.32)', 9);
    path(picture, folds, '', 'rgba(255,170,150,.13)', 3).setAttribute('transform', 'translate(9 0)');
    path(picture, 'M-22 -186H297V-176Q284 -164 270 -176Q257 -164 244 -176Q230 -164 217 -176Q204 -164 190 -176Q177 -164 164 -176Q150 -164 137 -176Q124 -164 110 -176Q97 -164 84 -176Q70 -164 57 -176Q44 -164 30 -176Q17 -164 4 -176Q-9 -164 -22 -176Z', '#5e1322', '#e3b04b', 1.5);
    svg(picture, 'rect', { x: -22, y: -8, width: 319, height: 34, fill: '#b67c48' });
    for (x = -50; x < 340; x += 26) boards += 'M' + x + ' -8L' + (137 + (x - 137) * 1.25) + ' 26';
    path(picture, boards, '', 'rgba(70,35,10,.35)', 0.8);
  }

  // The juggler, with the hands at 0. Returns pose(place of the hands, direction -1 to 1, whether they spin a pole, a time).
  function drawJuggler(parent) {
    var SKIN = '#f0bd95', g = svg(parent, 'g', { 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }), legs, arms;
    function limb(colour, width) { return path(g, '', '', colour, width); }
    legs = ['#1f2c3d', '#2c3d54'].map(function (colour) { return { leg: limb(colour, 9), shoe: limb('#14181c', 6) }; });
    path(g, 'M-13 -96Q0 -102 13 -96L10 -56H-10Z', 'var(--own)', 'rgba(0,0,0,.4)', 0.8);
    path(g, 'M-11.5 -85H11.500M-10.8 -74H10.800M-10.2 -63H10.2', '', 'rgba(255,255,255,.75)', 4);
    arms = [-1, 1].map(function (side) { return { side: side, sleeve: limb('var(--own)', 6.5), skin: limb(SKIN, 4.5) }; });
    svg(g, 'rect', { x: -3, y: -104, width: 6, height: 9, fill: SKIN });
    svg(g, 'ellipse', { cy: -113, rx: 8.5, ry: 10, fill: SKIN, stroke: '#6b4028', 'stroke-width': 0.5 });
    path(g, 'M-9 -115Q-9 -126 0 -126T9 -115Q4 -120 0 -119T-9 -115Z', '#3b2418');
    var face = path(g, 'M-4 -114v1.500M4 -114v1.5', '', '#1e2429', 1.8), beard = path(g, 'M-5 -108.500Q-2 -110.5 0 -108.800Q2 -110.5 5 -108.5', '', '#3b2418', 1.6);
    return function (hand, direction, isSpinning, seconds) {
      var body = hand - 13 * direction, run = hand / 13, swing;
      move(g, body, 0);
      face.setAttribute('transform', 'translate(' + (2.5 * direction).toFixed(2) + ' 0)');
      beard.setAttribute('transform', 'translate(' + (2.5 * direction).toFixed(2) + ' 0)');
      legs.forEach(function (one, n) {
        var phase = run + n * Math.PI, foot = isSpinning ? (n ? 7 : -7) : 15 * Math.sin(phase), lift = isSpinning ? 0 : 6 * Math.max(0, Math.cos(phase) * direction);
        one.leg.setAttribute('d', 'M' + (n ? 4 : -4) + ' -56Q' + (foot * 0.4 + 5 * direction).toFixed(1) + ' -30 ' + foot.toFixed(1) + ' ' + (-5 - lift).toFixed(1));
        one.shoe.setAttribute('d', 'M' + foot.toFixed(1) + ' ' + (-3 - lift).toFixed(1) + 'h' + (5 * direction).toFixed(1));
      });
      arms.forEach(function (arm) {
        var x, y;
        if (isSpinning) {
          swing = seconds * TURN * 5 + (arm.side > 0 ? Math.PI : 0);
          x = 13 * direction + 1.5 * Math.cos(swing);
          y = (arm.side * direction > 0 ? -110 : -124) + 2 * Math.sin(swing);
        } else {
          swing = Math.sin(run) * arm.side;
          x = 13 * arm.side + 9 * swing;
          y = -66 - 5 * Math.abs(swing);
        }
        var elbowX = isSpinning ? 17 * arm.side : 16 * arm.side + 2 * swing, elbowY = isSpinning ? -99 : -78;
        arm.sleeve.setAttribute('d', 'M' + 12 * arm.side + ' -93L' + elbowX.toFixed(1) + ' ' + elbowY);
        arm.skin.setAttribute('d', 'M' + elbowX.toFixed(1) + ' ' + elbowY + 'L' + x.toFixed(1) + ' ' + y.toFixed(1));
      });
    };
  }

  // A plate on its pole. Returns turn(seconds, spin) and draw(lean, seconds since its fall or -1).
  function drawPlate(parent, i) {
    var x = 100 * GAP * i, colour = COLOURS[i % COLOURS.length], side = i % 2 ? 1 : -1, turned = i * 1.7, tilted = i * 2.3, g, disc, marks, shards;
    var RADIUS = 11.5, VIEW = 17 * Math.PI / 180, FALL_SECONDS = 0.5, SPLASH_SECONDS = 0.3;
    g = svg(parent, 'g', {});
    disc = svg(g, 'ellipse', { rx: RADIUS, stroke: 'rgba(0,0,0,.45)', 'stroke-width': 0.7 });
    marks = path(g, '', '#fff');
    shards = [0, 1, 2, 3, 4, 5].map(function (n) { return path(parent, 'M-4 0L' + (n % 3 - 1) + ' -4.500L4 -.5Z', n % 3 ? colour : '#fff', 'rgba(0,0,0,.45)', 0.5); });
    function point(angle, height) { return (RADIUS * 0.9 * Math.cos(angle)).toFixed(2) + ' ' + (height * 0.9 * Math.sin(angle)).toFixed(2); }
    return {
      turn: function (seconds, spin) {
        turned += TURN * spin * seconds;
        tilted += TURN * (0.6 + 0.4 * spin) * seconds;
      },
      draw: function (lean, fallen) {
        var angle = lean * Math.PI / 180, height, n, d = '', part = Math.min(1, (fallen - FALL_SECONDS) / SPLASH_SECONDS);
        setVisible(g, fallen < FALL_SECONDS);
        shards.forEach(function (shard, k) {
          setVisible(shard, fallen >= FALL_SECONDS);
          if (fallen >= FALL_SECONDS) move(shard, x + 5 * side + (k - 2.5) * 4.2 * part, (k % 2 ? 3 : 7) - 26 * part * (1 - part) * (1 + k % 3), k * 67 * part);
        });
        if (fallen >= FALL_SECONDS) return;
        height = RADIUS * Math.sin(VIEW + angle * Math.sin(tilted));                 // below 0 its lower side shows
        disc.setAttribute('ry', Math.max(0.8, Math.abs(height)).toFixed(2));
        disc.setAttribute('fill', height < 0 ? '#8d949b' : colour);
        for (n = 0; n < 3 && height > 0; n++) {
          angle = turned + n * TURN / 3;
          d += 'M0 0L' + point(angle, height) + 'L' + point(angle + 0.35, height) + 'L' + point(angle + 0.7, height) + 'Z';
        }
        marks.setAttribute('d', d);
        if (fallen < 0) move(g, x, TOP, lean * Math.cos(tilted));
        else move(g, x + 5 * side * fallen / FALL_SECONDS, TOP - TOP * Math.pow(fallen / FALL_SECONDS, 2), side * (lean + 300 * fallen));
      }
    };
  }

  // One stage; hasFlags: a white flag marks a plate that the juggler let fall. Returns the picture, the text on it, advance(table, seconds) and draw(table, part of a step).
  function makeScene(parent, label, hasFlags) {
    var picture = svg(parent, 'svg', { 'class': 'plate-stage', viewBox: '-22 -186 319 212', role: 'img', 'aria-label': label });
    var pose, plates = [], flags = [], arrow, text, i, x, direction = 1, seconds = 0;
    drawStage(picture);
    pose = drawJuggler(picture);
    for (i = 0; i < PLATES; i++) {
      x = 100 * GAP * i;
      path(picture, 'M' + x + ' 0V' + TOP, '', '#3a2413', 2.8);
      path(picture, 'M' + x + ' 0V' + TOP, '', '#e8c58c', 1.6);
      svg(picture, 'ellipse', { cx: x, cy: 0, rx: 5, ry: 1.8, fill: '#3a2413' });
      flags.push(path(picture, 'M' + x + ' -141h15l-4 5.500l4 5.500h-15Z', '#fff', '#3b4248', 0.7));
    }
    for (i = 0; i < PLATES; i++) plates.push(drawPlate(picture, i));
    arrow = path(picture, 'M-5 -8H5L0 0Z', 'var(--own)', '#fff', 1.2);
    text = svg(picture, 'text', { 'class': 'plate-text', x: 137.5, y: 19 });
    return {
      picture: picture,
      text: text,
      advance: function (table, passed) {
        seconds += passed;
        direction += (table.lastWay - direction) * Math.min(1, 10 * passed);
        plates.forEach(function (plate, n) { plate.turn(passed, table.spin[n]); });
      },
      draw: function (table, part) {
        pose(100 * (table.handBefore + (table.hand - table.handBefore) * part), direction, table.busy > 0 || table.target < 0, table.busy > 0 ? seconds : 0);
        plates.forEach(function (plate, n) {
          plate.draw(table.lean[n], isUp(table, n) ? -1 : (table.step + part - table.fellAt[n]) / HZ);
          setVisible(flags[n], hasFlags && isLetFall(table, n));
        });
        setVisible(arrow, table.target >= 0);
        if (table.target >= 0) move(arrow, 100 * GAP * table.target, TOP - 14, 0);
      }
    };
  }

  // ---- the page -----------------------------------------------------------------------------------------------------

  function plateCount(n) { return (n || 'no') + (n === 1 ? ' plate' : ' plates'); }

  // What the page says about a finished game. mine, its: the plates of the orange and of the blue juggler.
  function resultText(step, mine, its, hasBlueLetFall, isWholeMinute) {
    var usual = ' The test at the end shows what is usual.', tip = ' A tip: choose a few neighbouring plates, and let the others fall.';
    if (step === ORANGE) return 'The orange juggler always ran to the plate that wobbled most. ' + (mine < PLATES / 2 ? 'It sounds right, but ' : '') +
      (PLATES - mine) + ' of his ' + PLATES + ' plates fell.';
    if (step === BLUE) {
      if (mine === its) return 'This time both jugglers kept ' + plateCount(its) + '.' + usual;
      if (mine > its) return 'This time the orange juggler kept ' + plateCount(mine) + ', and the blue juggler only ' + (its || 'none') + '.' + usual;
      return 'The orange juggler tried to save every plate, and kept ' + (mine || 'none') + '. The blue juggler ' + (hasBlueLetFall ? 'let some fall, and ' : '') + 'kept ' + its + '.';
    }
    if (!isWholeMinute) return 'You have no plate left. The blue juggler has ' + (its || 'none') + '.' + (its ? tip : '');
    if (mine === its) return 'You and the blue juggler both kept ' + plateCount(its) + '.';
    return 'You kept ' + plateCount(mine) + ', and the blue juggler ' + (mine > its ? 'only ' : '') + (its || 'none') + '.' + (mine > its ? ' Well done!' : tip);
  }

  // The results of the test as bars, the best first, and the last game of the visitor. Returns { box, setMine(plates) }.
  function makeResults(root, data) {
    var box = html(root, 'section', 'plate-results'), ways, mine, last;
    function row(name, colour, plates, decimals) {
      var parts = [html(box, 'span', '', name), html(box, 'div'), html(box, 'b', '', plates.toFixed(decimals))], bar = html(parts[1], 'i');
      bar.style.background = colour;
      bar.style.width = 100 * plates / PLATES + '%';
      return parts;
    }
    html(box, 'h2', '', 'How many of the ' + PLATES + ' plates still spin after a minute?');
    html(box, 'p', '', 'Average of ' + data.games + ' new games. More is better.');
    ways = data.rules.map(function (plates, n) { return { name: WAYS[n][0], colour: WAYS[n][1], plates: plates }; });
    ways.push({ name: 'The blue juggler: the network chooses', plates: data.network, colour: 'var(--blue)' });
    ways.sort(function (a, b) { return b.plates - a.plates; });
    ways.forEach(function (way) { row(way.name, way.colour, way.plates, 1); });
    last = html(box, 'p', 'plate-conclusion', data.lesson);
    return { box: box, setMine: function (plates) {
      if (mine) mine.forEach(function (part) { part.remove(); });
      mine = row('You, in your last game', 'var(--ink)', plates, 0);
      mine.forEach(function (part) { box.insertBefore(part, last); });
    } };
  }

  function show(root, data) {
    var visitor = makeVisitor(), players = [mostWobbly, networkPlayer(exampleNet.load(data.net))], step = ORANGE, waiting = 0, endedAt = 0, dice;
    var isRunning = !examplePage.prefersStillness(), hasExplained = false;       // the page stops once, at the first plate that the blue juggler lets fall
    var story, words, next, panels, left, right, sides, results, wake;

    function begin(isSameStart) {
      if (!isSameStart) dice = 1 + Math.floor(Math.random() * 0x7FFFFFFE);
      players[0] = step === YOU ? visitor : mostWobbly;
      sides.forEach(function (side) { side.table = newTable(dice); });
      waiting = 0;
      hasExplained = false;
    }
    function isStarted() { return left.table.step > 0; }
    // Without any plate the visitor need not wait for the end: the game stops when the last one lies on the floor.
    function isOver() {
      var table = left.table;
      return table.step >= SECONDS * HZ || step === YOU && standing(table) === 0 && table.step > HZ + Math.max.apply(null, table.fellAt);
    }
    function goTo(newStep) {
      step = newStep;
      begin(step === BLUE);                                               // the blue juggler gets the plates that the orange one had
      isRunning = step === BLUE;
      draw();
      story.scrollIntoView({ block: innerWidth > 820 ? 'nearest' : 'start' });
    }
    // One step of both games. Stops at the end, and a second after the first plate that the blue juggler lets fall.
    function advanceBoth() {
      var fell;
      sides.forEach(function (side, n) { advance(side.table, players[n]); });
      if (step === BLUE && !hasExplained && hasLetFall(right.table)) {
        fell = right.table.fellAt.filter(function (at, i) { return isLetFall(right.table, i); });
        if (right.table.step >= HZ + Math.min.apply(null, fell)) { hasExplained = true; isRunning = false; }
      }
      if (!isOver()) return;
      isRunning = false;
      waiting = 0;
      endedAt = performance.now();
      if (step === YOU) results.setMine(standing(left.table));
    }
    function isFaster() { return step !== YOU && left.table.step >= CALM_AFTER * HZ; }
    function advanceAll(seconds) {
      if (isFaster()) seconds *= FASTER;
      for (waiting += seconds * HZ; waiting >= 1 && isRunning; waiting--) advanceBoth();
      sides.forEach(function (side) { side.scene.advance(side.table, seconds); });
      draw();
    }

    function storyText() {
      var mine = standing(left.table), its = standing(right.table);
      if (step === TEST) return 'One game may be luck. So each way to choose the next plate played the same ' + data.games + ' new games.';
      if (isOver()) return resultText(step, mine, its, hasLetFall(right.table), left.table.step >= SECONDS * HZ);
      if (step === ORANGE) return 'Watch how many plates he keeps in one minute. The arrow shows the plate that he goes to.';
      if (step === BLUE) {
        if (!hasExplained) return 'The blue juggler starts with the same twelve plates. A small neural network leads him. It learned by trial and error.';
        if (!isRunning) return 'A white flag marks a plate that the blue juggler let fall: he went to one that wobbled less. The fewer plates he looks after, the sooner he is back at each of them.';
        return 'Can he keep the others until the minute is over?';
      }
      if (left.table.step < 9 * HZ) return 'Now you lead the orange juggler. Tap a plate, and he runs there and spins it.';
      return mine < its ? 'A tip: choose a few neighbouring plates, and let the others fall.' : mine > its ? 'You have more plates than the blue juggler!' : 'You have as many plates as the blue juggler!';
    }
    function nextText() {
      if (step === TEST) return 'Play again';
      if (isOver()) return ['Next: can the blue juggler keep more?', 'Next: how many can you keep?', 'Next: what ' + data.games + ' games show'][step];
      return isRunning ? 'Skip ahead' : isStarted() ? 'Go on' : 'Start';
    }
    function pressNext() {
      if (step === TEST) goTo(YOU);
      else if (isOver()) goTo(step + 1);
      else if (isRunning) { while (isRunning) advanceBoth(); draw(); } else { isRunning = true; draw(); }
    }
    function sceneText() {
      if (isOver()) return step === YOU ? 'Tap a plate for a new game' : 'The minute is over';
      if (step === YOU && !isStarted()) return 'Tap a plate to start';
      return Math.ceil(SECONDS - left.table.step / HZ) + ' s left' + (isRunning && isFaster() ? ' (' + FASTER + '× faster)' : '');
    }
    function draw() {
      sides.forEach(function (side) {
        var up = standing(side.table);
        side.scene.draw(side.table, waiting);
        setText(side.count, up);
        setText(side.fallen, PLATES - up + ' fell');
      });
      setText(left.scene.text, sceneText());
      setText(left.title, 'The orange juggler' + (step === YOU ? ': you' : ''));
      setText(left.rule, step === YOU ? 'Or use the arrow keys, and the space bar to spin where he stands.' : 'He always runs to the plate that wobbles most.');
      left.scene.picture.classList.toggle('mine', step === YOU);
      if (step === YOU) left.scene.picture.setAttribute('tabindex', 0); else left.scene.picture.removeAttribute('tabindex');
      root.classList.toggle('plate-alone', step === ORANGE);
      root.classList.toggle('plate-you', step === YOU);
      right.panel.hidden = step === ORANGE;
      panels.hidden = step === TEST;
      results.box.hidden = step !== TEST;
      setText(words, storyText());
      setText(next, nextText());
      next.hidden = step === YOU && isRunning;
      wake();
    }
    function makeSide(colour, title, rule, label, hasFlags) {
      var panel = examplePage.panel(panels, colour, title, rule), scene = makeScene(panel, label, hasFlags), line = html(panel, 'p', 'plate-count');
      return { panel: panel, title: panel.querySelector('h2'), rule: panel.querySelector('.page-rule'), scene: scene, count: html(line, 'b'),
        name: html(line, 'span', '', 'of ' + PLATES + ' still spin'), fallen: html(line, 'span', 'plate-fallen') };
    }
    // The first order of the visitor starts the game, and later a new one.
    function order(send) {
      if (step !== YOU || isOver() && performance.now() - endedAt < REST) return;
      if (isOver()) begin(false);
      isRunning = true;
      send(left.table);
      draw();
    }

    examplePage.heading(root, data.title, data.problem, 'Which plate should he go to next?');
    panels = html(root, 'div', 'plate-story');
    story = html(panels, 'section', 'plate-step');
    words = examplePage.lesson(story);
    next = html(story, 'button', 'page-next page-next-fixed');
    next.onclick = pressNext;
    panels = html(panels, 'div', 'page-panels');
    left = makeSide('var(--orange)', '', ' ', 'The orange juggler and twelve plates on poles', false);
    right = makeSide('var(--blue)', 'The blue juggler', 'A small neural network chooses his next plate.', 'The blue juggler, with the same twelve plates', true);
    sides = [left, right];
    results = makeResults(root, data);
    wake = examplePage.frameLoop(function () { return isRunning; }, advanceAll);
    examplePage.reference(root, ['The network was trained with an evolution strategy. The scientific paper about this method: Salimans, Ho, Chen, Sidor and Sutskever (2017), ',
      ['Evolution Strategies as a Scalable Alternative to Reinforcement Learning', 'https://arxiv.org/abs/1703.03864'], '.']);

    function sendTo(event) {
      var size = left.scene.picture.getBoundingClientRect(), x = -22 + 319 * (event.clientX - size.left) / size.width;
      if (event.button === 0) order(function (table) { visitor.send(table, x / (100 * GAP)); });
    }
    // In a game a touch counts at once. Only a full tap starts one, so a finger that scrolls the page does not.
    left.scene.picture.addEventListener('pointerdown', function (event) { if (isRunning) sendTo(event); });
    left.scene.picture.addEventListener('click', function (event) { if (!isRunning) sendTo(event); });
    left.scene.picture.addEventListener('mousedown', function (event) { event.preventDefault(); });   // no focus frame after a click
    // A button that was clicked gives the keys back to the juggler; a button reached with the Tab key keeps them.
    root.addEventListener('click', function (event) { if (event.detail > 0 && document.activeElement) document.activeElement.blur(); });
    document.addEventListener('keydown', function (event) {
      var direction = { ArrowLeft: -1, ArrowRight: 1, ' ': 0 }[event.key], focused = document.activeElement;
      if (step !== YOU || direction === undefined || event.ctrlKey || event.altKey || event.metaKey || focused !== document.body && focused !== left.scene.picture) return;
      event.preventDefault();
      if (!event.repeat) order(function (table) { visitor.sendAside(table, direction); });
    });
    begin(false);
    draw();
  }

  return { show: show };
}());
