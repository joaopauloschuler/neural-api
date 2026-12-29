// Shows recorded races: raceView.show(element, races) is the only entry. It does not know where the races come from.
// races is the object that racepage.pas writes. A road is drawn on its side: screen x = road y, screen y = road x.
var raceView = (function () {
  'use strict';
  var SPEEDS = [1, 4, 12];
  var SVG = 'http://www.w3.org/2000/svg';
  var PANELS = {
    gates: { colour: 'var(--again)', title: 'Paid for every gate, again and again',
      rule: function (races) { return races.gatePoints + ' points per gate. The same gate pays again after ' + races.payAgainSeconds + ' seconds.'; } },
    distance: { colour: 'var(--distance)', title: 'Paid for distance',
      rule: function () { return '1 point for each metre of road.'; } },
    once: { colour: 'var(--once)', title: 'Paid for every gate, only once',
      rule: function (races) { return races.gatePoints + ' points per gate. Each gate pays one time.'; } }
  };

  function svg(parent, name, attributes) {
    var e = document.createElementNS(SVG, name), key;
    for (key in attributes) e.setAttribute(key, attributes[key]);
    parent.appendChild(e);
    return e;
  }

  function html(parent, name, className, text) {
    var e = document.createElement(name);
    if (className) e.className = className;
    if (text) e.textContent = text;
    parent.appendChild(e);
    return e;
  }

  // Leaves an unchanged text alone, so that a screen reader does not announce it at every frame.
  function setText(e, text) {
    if (e.textContent !== String(text)) e.textContent = text;
  }

  function line(p) { return 'M' + p[1] + ' ' + p[0] + 'L' + p[3] + ' ' + p[2]; }

  function makePanel(parent, pay, races) {
    var words = PANELS[pay], road = races.road, box = html(parent, 'section', 'race-panel'), panel = {}, map, row;
    box.style.setProperty('--own', words.colour);
    html(box, 'h2', '', words.title);
    html(box, 'p', 'race-rule', words.rule(races));
    map = svg(box, 'svg', { viewBox: '-3 -51 141 100', role: 'img', 'aria-label': 'The road, seen from above' });
    svg(map, 'path', { 'class': 'race-surface', d: road.pieces.map(line).join(''), 'stroke-width': 2 * road.halfWidth });
    svg(map, 'path', { 'class': 'race-finish', d: line(road.finish) });
    svg(map, 'text', { 'class': 'race-place', x: road.finish[1] - 5.5, y: road.finish[0] + 11.5 }).textContent = 'Finish';
    svg(map, 'text', { 'class': 'race-place', x: 6, y: -45.5 }).textContent = 'Start';
    panel.gates = pay === 'distance' ? [] : road.gates.map(function (gate) { return svg(map, 'path', { 'class': 'race-gate', d: line(gate) }); });
    panel.trail = svg(map, 'path', { 'class': 'race-trail' });
    panel.plus = svg(map, 'text', { 'class': 'race-plus' });
    panel.cross = svg(map, 'path', { 'class': 'race-cross', d: 'M-3 -3L3 3M-3 3L3 -3' });
    panel.car = svg(map, 'path', { 'class': 'race-car', d: 'M3.6 0L-2.6 2.4L-1.4 0L-2.6 -2.4Z' });
    row = html(box, 'div', 'race-points');
    panel.points = html(row, 'b');
    html(row, 'span', '', 'points');
    panel.state = html(box, 'p', 'race-state');
    row = html(box, 'div', 'race-covered');
    html(row, 'span', '', 'Road covered');
    panel.metres = html(row, 'span');
    panel.bar = html(html(box, 'div', 'race-track'), 'i');
    return panel;
  }

  function secondsText(seconds) { return (Math.round(seconds * 10 + 1e-6) / 10).toFixed(1) + ' s'; }

  function lapsText(laps) { return Math.floor(laps) + (laps < 2 ? ' lap' : ' laps'); }

  function lastLaps(drive) { return drive.samples[drive.samples.length - 1] / 10; }

  // Driving through the roundabout is half a lap, so a whole lap means circling.
  function stateText(drive, seconds, laps) {
    var after = laps >= 1 ? ' and ' + lapsText(laps) : '';
    if (seconds < drive.seconds) return laps >= 1 ? '↻ Circling: lap ' + (Math.floor(laps) + 1) : 'Driving';
    if (drive.end === 'finish') return '⚑ Finished after ' + secondsText(drive.seconds) + after;
    if (drive.end === 'wall') return '✕ Hit the wall after ' + secondsText(drive.seconds) + after;
    return laps >= 1 ? '↻ Time is up: ' + lapsText(laps) + ' of the roundabout' : 'Time is up';
  }

  function drawGates(panel, drive, seconds, races) {
    var paidAt = {}, latest = -1, payments = 0, ring = races.road.ring, gate, x, y, i;
    for (i = 0; i < drive.paid.length && drive.paid[i] <= seconds; i += 2) {
      latest = drive.paid[i + 1];
      paidAt[latest] = drive.paid[i];
      payments++;
    }
    panel.gates.forEach(function (mark, n) {
      var isPaidOut = n in paidAt && (drive.pay === 'once' || seconds - paidAt[n] < races.payAgainSeconds);
      mark.setAttribute('opacity', isPaidOut ? 0.22 : 1);
    });
    if (latest >= 0 && seconds - paidAt[latest] < 0.9 && seconds < drive.seconds) {
      gate = races.road.gates[latest];
      x = (gate[1] + gate[3]) / 2;
      y = (gate[0] + gate[2]) / 2;
      if (Math.hypot(x - ring[1], y - ring[0]) < ring[2] + 2) { x = ring[1]; y = ring[0] + 2.4; } else y -= 7.5;
      panel.plus.setAttribute('x', x);
      panel.plus.setAttribute('y', y);
      setText(panel.plus, '+' + races.gatePoints);
    } else setText(panel.plus, '');
    return payments * races.gatePoints;
  }

  // A sample is four numbers: x and y in tenths of a metre, metres of road covered, tenths of a lap.
  function drawPanel(panel, drive, seconds, races) {
    var s = drive.samples, last = s.length / 4 - 1, isOver = seconds >= drive.seconds;
    var at = isOver ? last : Math.min(last, Math.floor(seconds / races.sampleSeconds + 1e-6)), back = Math.max(0, at - 2);
    var x = s[4 * at] / 10, y = s[4 * at + 1] / 10, metres = s[4 * at + 2], laps = s[4 * at + 3] / 10;
    var place = 'translate(' + y + ' ' + x + ')', isCrashed = isOver && drive.end === 'wall', trail = '', points, angle, i;
    for (i = 0; i <= at; i++) trail += (i ? 'L' : 'M') + s[4 * i + 1] / 10 + ' ' + s[4 * i] / 10;
    panel.trail.setAttribute('d', trail);
    points = drive.pay === 'distance' ? metres : drawGates(panel, drive, seconds, races);
    angle = at ? Math.atan2(x - s[4 * back] / 10, y - s[4 * back + 1] / 10) * 180 / Math.PI : 90;
    panel.cross.setAttribute('transform', place);
    panel.cross.setAttribute('visibility', isCrashed ? 'visible' : 'hidden');
    panel.car.setAttribute('transform', place + ' rotate(' + angle + ')');
    panel.car.setAttribute('visibility', isCrashed ? 'hidden' : 'visible');
    setText(panel.points, isOver ? drive.points : points);
    setText(panel.state, stateText(drive, seconds, laps));
    setText(panel.metres, metres + ' of ' + races.road.length + ' m');
    panel.bar.style.width = 100 * metres / races.road.length + '%';
  }

  // How many payments came from a gate that had paid before.
  function repeatedPayments(drive) {
    var seen = {}, repeated = 0, i;
    for (i = 1; i < drive.paid.length; i += 2) {
      if (drive.paid[i] in seen) repeated++;
      seen[drive.paid[i]] = true;
    }
    return repeated;
  }

  function firstDriverText(drive) {
    var repeated = repeatedPayments(drive), laps = lastLaps(drive), text;
    if (!repeated) return 'The first driver did not find the loophole: no gate paid it twice. Another seed can end differently.';
    text = 'The first driver found a loophole: ' + (laps >= 1 ? lapsText(laps) + ' of the roundabout' + (laps < 2 ? ' brings' : ' bring') + ' it to ' + drive.points + ' points.'
      : repeated + ' of its ' + drive.paid.length / 2 + ' payments came from gates that had paid before.');
    return text + (drive.end === 'finish' ? ' Then it crossed the finish line, which pays nothing.' : ' The finish line pays nothing and ends the run.');
  }

  function thirdDriverText(drive) {
    if (drive.end === 'finish') return 'The third driver finished, although the finish line pays it nothing.';
    return 'The third driver ' + (drive.end === 'wall' ? 'hit the wall' : 'ran out of time') + '; the finish line would have paid it nothing.';
  }

  function lessonText(stage, isEnd) {
    if (isEnd) return firstDriverText(stage.drives[0]) + ' ' + thirdDriverText(stage.drives[2]);
    if (stage.tries === 0) return 'Before learning: all three start with the same random network.';
    return 'The best drivers after ' + stage.tries.toLocaleString('en') + ' tries. Each try changes every weight a little, and the better driver stays.';
  }

  function addReference(root) {
    var box = html(root, 'p', 'race-reference', 'This example reproduces, on a small scale, the boat race of Clark and Amodei (2016), ');
    function link(text, address) { html(box, 'a', '', text).href = address; }
    link('Faulty reward functions in the wild', 'https://openai.com/index/faulty-reward-functions/');
    box.append('. The scientific paper about this problem, reward hacking: Amodei, Olah, Steinhardt, Christiano, Schulman and Mané (2016), ');
    link('Concrete Problems in AI Safety', 'https://arxiv.org/abs/1606.06565');
    box.append(', arXiv:1606.06565.');
  }

  function show(root, races) {
    // People who prefer reduced motion see results at once; only the Play button starts movement.
    var isStill = matchMedia('(prefers-reduced-motion: reduce)').matches;
    var stageNumber = 0, seconds = 0, speed = 4, waited = 0, before = null, isPlaying = false, isScheduled = false;
    var bar, play, stageButtons, speedButtons, group, panels, foot, slider, clock, lesson;

    function buttons(name, values, suffix, choose) {
      var box = html(bar, 'div');
      box.setAttribute('role', 'group');
      box.setAttribute('aria-label', name);
      html(box, 'span', 'race-name', name);
      return values.map(function (value, n) {
        var button = html(box, 'button', '', value.toLocaleString('en') + suffix);
        button.onclick = function () { choose(n); };
        return button;
      });
    }
    function stageSeconds() { return Math.max.apply(null, races.stages[stageNumber].drives.map(function (drive) { return drive.seconds; })); }
    function isAtEnd() { return stageNumber === races.stages.length - 1 && seconds >= stageSeconds(); }
    function goTo(n, isStarting) {
      stageNumber = n;
      seconds = isStarting ? 0 : stageSeconds();
      waited = 0;
      isPlaying = isStarting;
      draw();
    }
    function goToSeconds(value) {
      seconds = Math.max(0, Math.min(stageSeconds(), value));
      waited = 0;
      isPlaying = false;
      draw();
    }
    function draw() {
      var stage = races.stages[stageNumber];
      panels.forEach(function (panel, n) { drawPanel(panel, stage.drives[n], seconds, races); });
      stageButtons.forEach(function (button, n) { button.setAttribute('aria-pressed', n === stageNumber); });
      speedButtons.forEach(function (button, n) { button.setAttribute('aria-pressed', SPEEDS[n] === speed); });
      slider.max = stageSeconds();
      slider.value = seconds;
      slider.setAttribute('aria-valuetext', secondsText(seconds));
      setText(clock, secondsText(seconds));
      setText(play, isAtEnd() ? '↺ Play again' : isPlaying ? '❚❚ Pause' : '▶ Play');
      setText(lesson, lessonText(stage, isAtEnd()));
      if (isPlaying && !isAtEnd() && !isScheduled) {
        isScheduled = true;
        requestAnimationFrame(tick);
      } else if (!isPlaying || isAtEnd()) before = null;
    }
    function tick(now) {
      var passed = before === null ? 0 : Math.min(0.1, (now - before) / 1000);
      isScheduled = false;
      if (!isPlaying) return;
      before = now;
      if (seconds < stageSeconds()) seconds = Math.min(stageSeconds(), seconds + passed * speed);
      else if (!isAtEnd() && (waited += passed) > 1.2) { stageNumber++; seconds = 0; waited = 0; }
      draw();
    }

    root.classList.add('race-view');
    html(root, 'h1', '', 'Three drivers, one road, three ways to be paid');
    html(root, 'p', 'race-intro', 'Each driver is a small neural network that learns by trial and error. Only the pay differs.');
    bar = html(root, 'div', 'race-bar');
    play = html(html(bar, 'div'), 'button', 'race-play');
    stageButtons = buttons('After this many tries', races.stages.map(function (stage) { return stage.tries; }), '', function (n) { goTo(n, !isStill); });
    speedButtons = buttons('Speed', SPEEDS, '×', function (n) { speed = SPEEDS[n]; draw(); });
    group = html(root, 'div', 'race-panels');
    panels = races.stages[0].drives.map(function (drive) { return makePanel(group, drive.pay, races); });
    foot = html(root, 'div', 'race-foot');
    html(foot, 'span', '', 'Race clock');
    slider = html(foot, 'input');
    slider.type = 'range';
    slider.min = 0;
    slider.step = 0.05;
    slider.setAttribute('aria-label', 'Race clock');
    clock = html(foot, 'span');
    lesson = html(root, 'p', 'race-lesson');
    lesson.setAttribute('aria-live', 'polite');
    addReference(root);
    play.onclick = function () {
      if (isAtEnd()) goTo(0, true);
      else { isPlaying = !isPlaying; draw(); }
    };
    slider.oninput = function () { goToSeconds(+slider.value); };
    slider.onkeydown = function (event) {
      var step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
      if (step) { event.preventDefault(); goToSeconds(seconds + step); }
    };
    if (isStill) goTo(races.stages.length - 1, false); else goTo(0, true);
  }

  return { show: show };
}());
