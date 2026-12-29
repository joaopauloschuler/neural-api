// Shows networks that ski past a tree: skiView.show(element, data) is the only entry.
// data is what AverageOfTwoAnswers.lpr writes. The camera looks down the slope: y grows with the distance from the start.
var skiView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;
  var WIDTH = 400, HEIGHT = 430, HORIZON = 70, CAMERA = 40;     // the picture; metres from the camera to the start
  var SKI_SPEED = 12.5, AFTER_FINISH = 1, WAVE_SECONDS = 10;      // metres per second; seconds
  var STEPS_SHOWN = [0, 20, 50, 200], FINISH = 40, TREE_Y = 21, TREE_RADIUS = 1.6;
  var PICTURE_METRES = 3.6, CROWD_SIZE = 0.55;                  // side of a skier's picture; the crowd is drawn smaller
  var NETWORKS = [
    { key: 'one', colour: 'var(--orange)', title: 'One answer', rule: 'Its skiers went left or right.' },
    { key: 'two', colour: 'var(--blue)', title: 'Two answers', rule: 'The same skiers. It takes the likelier answer.' },
    { key: 'left', colour: 'var(--green)', title: 'One answer, all agree', rule: 'Built like the first. Its skiers all went left.' }
  ];

  function scaleAt(y) { return 1332 / (CAMERA + y); }
  function screenX(x, y) { return WIDTH / 2 + x * scaleAt(y); }
  function screenY(y) { return HORIZON + 10 * scaleAt(y); }
  // A number from 0 to 1 that looks random and is the same at every call.
  function scatter(n) { var x = Math.sin(n * 12.9898 + 4.1) * 43758.5453; return x - Math.floor(x); }
  function between(a, b, part) { return a + (b - a) * Math.max(0, Math.min(1, part)); }

  // The curve of PathAt in AverageOfTwoAnswers.lpr.
  function pathAt(p, u) {
    var last = p.length - 1, i = Math.min(last - 1, Math.max(0, Math.floor(u))), k = u - i, b = p[i], c = p[i + 1];
    var a = i > 0 ? p[i - 1] : 2 * b - c, d = i < last - 1 ? p[i + 2] : 2 * c - b;
    return b + 0.5 * k * (c - a + k * (2 * a - 5 * b + 4 * c - d + k * (3 * (b - c) + d - a)));
  }

  // One skier on one slope [start, tree x, tree y, tree radius]. crashY is where the skier touches the tree, or Infinity.
  function makeRun(path, slope, data) {
    var run = { path: path, step: data.step, tree: slope, crashY: Infinity, startsAt: 0 }, i, y;
    for (i = 0; i <= (path.length - 1) * 10 && run.crashY === Infinity; i++) {
      y = i / 10 * data.step;
      if (Math.hypot(pathAt(path, i / 10) - slope[1], y - slope[2]) - slope[3] - data.body <= 0) run.crashY = y;
    }
    run.atTree = pathAt(path, slope[2] / data.step) - slope[1];
    run.side = run.atTree < 0 ? -1 : 1;
    return run;
  }

  // All runs over the test slopes, moved so that the trees stand in one place. Where skiers rest afterwards is decoration.
  function makeCrowd(paths, slopes, data) {
    return paths.map(function (path, n) {
      var run = makeRun(path, slopes[n], data), away = Math.sqrt(scatter(n)), angle = 2 * Math.PI * scatter(n + 0.5), isDown = run.crashY < Infinity;
      run.moveX = -slopes[n][1];
      run.moveY = TREE_Y - slopes[n][2];
      run.startsAt = WAVE_SECONDS * Math.sqrt(n / paths.length);
      run.restX = (isDown ? 0 : 6.2 * run.side) + (isDown ? 7.5 : 4.2) * away * Math.cos(angle);
      run.restY = (isDown ? 9.5 : FINISH + 12) + (isDown ? 9 : 11) * away * Math.sin(angle);
      return run;
    });
  }

  // Where the skier is and what he does: 'ski', 'fallen' or 'safe'.
  function skierAt(run, seconds) {
    var y = Math.max(0, seconds - run.startsAt) * SKI_SPEED, end = Math.min(run.crashY, FINISH), at = Math.min(y, end), u = at / run.step;
    var x = pathAt(run.path, u) + (run.moveX || 0), over = (y - end) / SKI_SPEED;
    var skier = { x: x, y: at + (run.moveY || 0), pose: over < 0 ? 'ski' : run.crashY < Infinity ? 'fallen' : 'safe', over: over };
    if (over < 0) skier.lean = Math.max(-0.6, Math.min(0.6, (pathAt(run.path, u + 0.1) - pathAt(run.path, u)) * 3));
    else if (run.restX !== undefined) {
      skier.x = between(x, run.restX, over * 1.5);
      skier.y = between(skier.y, run.restY, over * 1.5);
    }
    return skier;
  }

  function line(pen, points, width, colour) {
    pen.beginPath();
    pen.moveTo(points[0], points[1]);
    for (var i = 2; i < points.length; i += 2) pen.lineTo(points[i], points[i + 1]);
    pen.lineWidth = width;
    pen.strokeStyle = colour;
    pen.stroke();
  }

  // A skier seen from behind, 1 unit = 1 metre, drawn once and then copied.
  function skierPicture(pose, colour, pixels) {
    var canvas = document.createElement('canvas'), pen = canvas.getContext('2d'), isSafe = pose === 'safe', dark = '#26323d';
    canvas.width = canvas.height = pixels;
    pen.scale(pixels / PICTURE_METRES, pixels / PICTURE_METRES);
    pen.translate(PICTURE_METRES / 2, PICTURE_METRES * 0.86);
    pen.lineCap = pen.lineJoin = 'round';
    if (pose === 'fallen') {
      line(pen, [-1.0, -0.75, -0.15, 0.1], 0.11, '#8d2f3c');
      line(pen, [-1.15, 0.0, -0.1, -0.5], 0.11, '#8d2f3c');
      pen.translate(-0.55, -0.22);
      pen.rotate(Math.PI / 2 - 0.15);
    } else {
      line(pen, [-0.2, 0.18, -0.2, -0.25], 0.13, '#8d2f3c');
      line(pen, [0.2, 0.18, 0.2, -0.25], 0.13, '#8d2f3c');
    }
    line(pen, [-0.2, -0.05, -0.2, -0.4, -0.08, -0.75], 0.2, dark);
    line(pen, [0.2, -0.05, 0.2, -0.4, 0.08, -0.75], 0.2, dark);
    line(pen, isSafe ? [-0.2, -1.25, -0.5, -1.45, -0.55, -1.85] : [-0.2, -1.25, -0.52, -1.05, -0.5, -0.75], 0.16, colour);
    line(pen, isSafe ? [0.2, -1.25, 0.5, -1.45, 0.55, -1.85] : [0.2, -1.25, 0.52, -1.05, 0.5, -0.75], 0.16, colour);
    if (pose === 'ski') { line(pen, [-0.5, -0.75, -0.68, 0.1], 0.04, dark); line(pen, [0.5, -0.75, 0.68, 0.1], 0.04, dark); }
    line(pen, [0, -0.85, 0, -1.2], 0.5, colour);
    line(pen, [0, -1.66, 0, -1.67], 0.38, dark);
    line(pen, [-0.17, -1.6, 0.17, -1.6], 0.07, '#fff');
    return canvas;
  }

  function skierPictures(colour, size, pixels) {
    var pictures = { size: size };
    ['ski', 'fallen', 'safe'].forEach(function (pose) { pictures[pose] = skierPicture(pose, colour, pixels); });
    return pictures;
  }

  // A spruce with snow on it. unit: half its width at the ground, in pixels of the picture.
  function drawTree(pen, x, y, unit, angle) {
    pen.save();
    pen.translate(x, y);
    pen.scale(unit, unit);
    pen.fillStyle = 'rgba(50,80,110,.28)';
    pen.beginPath();
    pen.ellipse(0, 0, 1.05, 0.2, 0, 0, 7);
    pen.fill();
    pen.rotate(angle);
    pen.fillStyle = '#6b4a35';
    pen.fillRect(-0.12, -0.5, 0.24, 0.52);
    [[1, -0.15, -1.6], [0.8, -1, -2.4], [0.6, -1.8, -3.1], [0.4, -2.5, -3.8]].forEach(function (tier) {
      var w = tier[0], low = tier[1], top = tier[2], middle = low + (top - low) * 0.45;
      pen.fillStyle = '#1f6b4a';
      pen.beginPath();
      pen.moveTo(0, top);
      pen.quadraticCurveTo(w * 0.35, middle, w, low);
      pen.quadraticCurveTo(0, low + 0.22, -w, low);
      pen.quadraticCurveTo(-w * 0.35, middle, 0, top);
      pen.fill();
      pen.fillStyle = '#fff';
      pen.beginPath();
      pen.moveTo(0, top);
      pen.quadraticCurveTo(w * 0.25, middle, w * 0.62, low - 0.2);
      pen.lineTo(w * 0.3, middle + 0.12);
      pen.lineTo(w * 0.1, low - 0.3);
      pen.lineTo(-w * 0.12, middle + 0.05);
      pen.lineTo(-w * 0.45, low - 0.25);
      pen.quadraticCurveTo(-w * 0.25, middle, 0, top);
      pen.fill();
    });
    pen.restore();
  }

  function drawPlace(pen) {
    var sky = pen.createLinearGradient(0, 0, 0, 170), snow = pen.createLinearGradient(0, 160, 0, HEIGHT), y;
    sky.addColorStop(0, '#5aa2dc'); sky.addColorStop(1, '#d6eaf8');
    snow.addColorStop(0, '#dbe7f1'); snow.addColorStop(1, '#f7fafd');
    pen.fillStyle = sky;
    pen.fillRect(0, 0, WIDTH, 200);
    pen.fillStyle = '#9db8d0';
    pen.fill(new Path2D('M0 175V110L55 62L95 100L150 40L215 112L262 72L320 120L365 84L400 108V175Z'));
    pen.fillStyle = '#fff';
    pen.fill(new Path2D('M55 62L36 79L50 77L60 84L74 80ZM150 40L122 69L140 66L152 77L163 68L177 70ZM262 72L243 88L258 87L268 93L281 87Z'));
    pen.fillStyle = snow;
    pen.fill(new Path2D('M0 172Q110 152 210 164T400 168V430H0Z'));
    [[-13, 58], [-10.5, 52], [11, 56], [14, 50], [-12.8, 38], [12.6, 36]].forEach(function (tree) {
      drawTree(pen, screenX(tree[0], tree[1]), screenY(tree[1]), 1.3 * scaleAt(tree[1]), 0);
    });
    [-1, 1].forEach(function (side) {
      for (y = 0; y <= FINISH; y += 8) {
        line(pen, [screenX(side * 7.5, y), screenY(y), screenX(side * 7.5, y), screenY(y) - 1.4 * scaleAt(y)], 0.1 * scaleAt(y), y === FINISH ? '#c8313f' : '#e0912f');
      }
      pen.fillStyle = '#c8313f';
      pen.fillRect(screenX(side * 7.5, FINISH), screenY(FINISH) - 38, 20, 13);
    });
    pen.setLineDash([6, 6]);
    line(pen, [screenX(-7.5, FINISH), screenY(FINISH), screenX(7.5, FINISH), screenY(FINISH)], 4, '#26323d');
    pen.setLineDash([]);
  }

  // The place never changes, so it is drawn once for each size.
  function placePicture(width, height) {
    var canvas = document.createElement('canvas'), pen = canvas.getContext('2d');
    canvas.width = width;
    canvas.height = height;
    pen.scale(width / WIDTH, height / HEIGHT);
    drawPlace(pen);
    return canvas;
  }

  // The path as points of the picture, from the start to y metres down the slope.
  function pathPoints(path, step, y) {
    var points = [], at;
    for (at = 0; at <= y; at += 0.5) points.push(screenX(pathAt(path, at / step), at), screenY(at));
    return points;
  }

  function drawPuff(pen, skier, circles) {
    var i, angle, scale = scaleAt(skier.y), part = skier.over / 0.7;
    if (skier.pose !== 'fallen' || part >= 1) return;
    pen.fillStyle = 'rgba(255,255,255,' + 0.9 * (1 - part) + ')';
    for (i = 0; i < circles; i++) {
      angle = Math.PI * (1 + i / (circles - 1));
      pen.beginPath();
      pen.arc(screenX(skier.x, skier.y) + Math.cos(angle) * part * (1.5 + scatter(i)) * scale,
        screenY(skier.y) + Math.sin(angle) * part * (1 + 1.5 * scatter(i + 0.5)) * scale, (0.25 + 0.3 * part) * scale, 0, 7);
      pen.fill();
    }
  }

  // drawBelow draws on the snow, under the skiers and the tree.
  function drawScene(panel, runs, seconds, pictures, treeRadius, drawBelow) {
    var canvas = panel.canvas, pen = canvas.getContext('2d'), size = Math.round((canvas.clientWidth || WIDTH) * (window.devicePixelRatio || 1));
    var skiers = [], shake = 0, isTreeDrawn = false;
    if (canvas.width !== size || !panel.place) {
      canvas.width = size;
      canvas.height = Math.round(size * HEIGHT / WIDTH);
      panel.place = placePicture(canvas.width, canvas.height);
    }
    pen.setTransform(size / WIDTH, 0, 0, canvas.height / HEIGHT, 0, 0);
    pen.lineCap = pen.lineJoin = 'round';
    pen.drawImage(panel.place, 0, 0, WIDTH, HEIGHT);
    drawBelow(pen);
    runs.forEach(function (run) {
      var skier;
      if (seconds < run.startsAt) return;
      skier = skierAt(run, seconds);
      skiers.push(skier);
      if (skier.pose === 'fallen' && skier.over < 0.5) shake = Math.max(shake, 0.5 - skier.over);
    });
    function tree() {
      drawTree(pen, screenX(0, TREE_Y), screenY(TREE_Y), treeRadius * scaleAt(TREE_Y), 0.12 * shake * Math.sin(seconds * 45));
      isTreeDrawn = true;
    }
    skiers.sort(function (a, b) { return b.y - a.y; }).forEach(function (skier) {
      var size = pictures.size * PICTURE_METRES * scaleAt(skier.y);
      if (!isTreeDrawn && skier.y < TREE_Y) tree();
      pen.save();
      pen.translate(screenX(skier.x, skier.y), screenY(skier.y));
      if (skier.lean) pen.rotate(skier.lean);
      pen.drawImage(pictures[skier.pose], -size / 2, -size * 0.86, size, size);
      pen.restore();
      drawPuff(pen, skier, runs.length > 1 ? 4 : 12);
    });
    if (!isTreeDrawn) tree();
  }

  function sideText(run) { return run.side < 0 ? 'left' : 'right'; }

  function answerText(answer) {
    var metres = Math.abs(answer.run.atTree).toFixed(1), first = Math.round(100 * answer.weights[0]);
    if (answer.runs.length > 1) return 'Its answers: ' + sideText(answer.runs[0]) + ' ' + first + ' %, ' + sideText(answer.runs[1]) + ' ' + (100 - first) + ' %.';
    return 'Its answer: ' + (metres === '0.0' ? 'the trunk of the tree.' : metres + ' m ' + sideText(answer.run) + ' of the trunk.');
  }

  // One skier on the practice slope, with the tracks of the skiers the network learns from.
  function drawPractice(panel, answer, seconds) {
    var skier = skierAt(answer.run, seconds);
    drawScene(panel, [answer.run], seconds, panel.skier, answer.run.tree[3], function (pen) {
      pen.lineWidth = 1.2;
      pen.strokeStyle = 'rgba(70,100,135,.3)';
      pen.stroke(panel.tracks);
      pen.setLineDash([3, 8]);
      answer.runs.forEach(function (run) { line(pen, pathPoints(run.path, run.step, FINISH), 3, panel.colour); });
      pen.setLineDash([]);
      line(pen, pathPoints(answer.run.path, answer.run.step, Math.min(answer.run.crashY, FINISH, seconds * SKI_SPEED)), 5, panel.colour);
    });
    setText(panel.big, { ski: 'Skiing', fallen: 'Crash!', safe: 'Safe' }[skier.pose]);
    setText(panel.unit, skier.pose === 'safe' ? 'past the tree on the ' + sideText(answer.run) : '');
    setText(panel.state, answerText(answer));
  }

  function drawTest(panel, seconds, isAtEnd) {
    var crashes = 0, arrived = 0;
    drawScene(panel, panel.crowd, seconds, panel.small, TREE_RADIUS, function () {});
    panel.crowd.forEach(function (run) {
      if (seconds < run.startsAt + Math.min(run.crashY, FINISH) / SKI_SPEED) return;
      if (run.crashY < Infinity) crashes++; else arrived++;
    });
    if (isAtEnd) { crashes = panel.hits; arrived = panel.crowd.length - crashes; }
    setText(panel.big, crashes.toLocaleString('en'));
    setText(panel.unit, crashes === 1 ? 'crash' : 'crashes');
    setText(panel.state, arrived.toLocaleString('en') + ' of ' + panel.crowd.length.toLocaleString('en') + ' skiers are at the finish.');
  }

  function makePanel(parent, words, data, steps) {
    var box = examplePage.panel(parent, words.colour, words.title, words.rule), result = data.run[words.key], panel = {}, row;
    var tracks = words.key === 'left' ? data.leftTracks : data.run.tracks;
    panel.canvas = html(box, 'canvas', 'ski-scene');
    panel.canvas.setAttribute('role', 'img');
    panel.canvas.setAttribute('aria-label', 'A ski slope with a tree in the middle, seen from the start');
    row = html(box, 'div', 'ski-result');
    panel.big = html(row, 'b');
    panel.unit = html(row, 'span');
    panel.state = html(box, 'p', 'ski-state');
    panel.colour = getComputedStyle(box).getPropertyValue('--own').trim();
    panel.skier = skierPictures(panel.colour, 1.2, 256);
    panel.small = skierPictures(panel.colour, CROWD_SIZE, 64);
    panel.tracks = new Path2D();
    tracks.forEach(function (track) {
      var points = pathPoints(track, data.step, FINISH), i;
      panel.tracks.moveTo(points[0], points[1]);
      for (i = 2; i < points.length; i += 2) panel.tracks.lineTo(points[i], points[i + 1]);
    });
    panel.answers = steps.map(function (step) {
      var answer = result.during_training.find(function (entry) { return entry.update === step; });
      var runs = answer.paths.map(function (path) { return makeRun(path, data.run.fixed_slope, data); }), run = runs[answer.weights[1] > answer.weights[0] ? 1 : 0];
      if (run.crashY === Infinity) { run.restX = 4 * run.side; run.restY = FINISH + 2; }
      return { runs: runs, weights: answer.weights, run: run };
    });
    // A test of the network with two answers is [weight, number, likelier path, other path].
    panel.crowd = makeCrowd(result.tests.map(function (test) { return Array.isArray(test[2]) ? test[2] : test; }), data.run.slopes, data);
    panel.hits = result.hits;
    return panel;
  }

  function endText(panels) {
    var total = panels[0].crowd.length.toLocaleString('en'), hits = panels.map(function (panel) { return panel.hits.toLocaleString('en'); });
    return 'Passing on the left works, passing on the right works, but the average of the two leads into the tree. The network with one answer crashed on ' + hits[0] + ' of ' + total +
      ' new slopes, the network with two answers on ' + hits[1] + '. The third has one answer too, but its skiers all agreed: ' + hits[2] + (panels[2].hits === 1 ? ' crash.' : ' crashes.');
  }

  function lessonText(step, panels, data) {
    var first = panels[1].answers[0].runs;
    if (step === undefined) return 'Now each network skis ' + panels[0].crowd.length.toLocaleString('en') + ' new slopes. Every slope has its tree somewhere else; the picture puts all trees in one place.';
    if (step > 0) return 'After ' + step.toLocaleString('en') + ' training steps. At each step a network looks at ' + data.batch + ' tracks and corrects its answer a little.';
    return 'Before learning. The thin lines are tracks of the skiers that a network learns from: none of them touches the tree.' +
      (first[0].side !== first[1].side ? ' The second network starts with one answer on each side.' : '');
  }

  function show(root, data) {
    var training = data.run.one.during_training, steps = STEPS_SHOWN.concat(training[training.length - 1].update), panels, lesson, player;
    examplePage.heading(root, 'The average of two right answers',
      'Three small networks learn to ski past a tree by watching ' + data.skiers.toLocaleString('en') + ' skiers. The skiers never hit it. The networks?');
    player = examplePage.player(root, {
      stagesName: 'Training steps',
      stages: steps.map(function (step) { return step.toLocaleString('en'); }).concat('Test: ' + data.run.slopes.length.toLocaleString('en') + ' new slopes'),
      speeds: [0.5, 1, 2],
      speed: 1,
      clockName: 'Ski clock',
      seconds: function (stage) { return FINISH / SKI_SPEED + AFTER_FINISH + (stage < steps.length ? 0 : WAVE_SECONDS); },
      draw: function (stage, seconds, isAtEnd) {
        panels.forEach(function (panel) {
          if (stage < steps.length) drawPractice(panel, panel.answers[stage], seconds); else drawTest(panel, seconds, isAtEnd);
        });
        setText(lesson, isAtEnd ? endText(panels) : lessonText(steps[stage], panels, data));
      }
    });
    panels = NETWORKS.map(function (words) { return makePanel(player.panels, words, data, steps); });
    lesson = examplePage.lesson(root);
    examplePage.reference(root, ['The network with two answers follows Bishop (1994), ',
      ['Mixture Density Networks', 'https://publications.aston.ac.uk/id/eprint/373/'], '.']);
    player.start();
  }

  return { show: show };
}());
