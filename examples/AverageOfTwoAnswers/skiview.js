// Tells the story of three skiers and a tree: skiView.show(element, data) is the only entry.
// data is what AverageOfTwoAnswers.lpr writes. The camera looks down the slope: y grows with the distance from the start.
var skiView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;
  var WIDTH = 400, HEIGHT = 430, HORIZON = 70, CAMERA = 40;     // the picture; metres from the camera to the start
  var SKI_SPEED = 12.5, AFTER_FINISH = 1;                          // metres per second; seconds
  var TEST_WAVE = 10, TRACKS_WAVE = 6;                            // seconds from the first start to the last
  var STEPS_SHOWN = [0, 20, 50, 200], FINISH = 40, TREE_Y = 21, TREE_RADIUS = 1.6;
  var REST_SECONDS = 0.7;                                         // from a crash or the finish to the resting place
  var CROWD_SIZE = 0.55, MAX_PIXEL_RATIO = 2;                     // both keep the crowd fast to draw
  // Metres that the picture of a skier shows to each side, above and below his feet.
  var PICTURES = { ski: [0.8, 1.9, 0.3], safe: [0.8, 2, 0.3], fallen: [1.5, 1.1, 0.6] };
  var GREEN = 0, ORANGE = 1, BLUE = 2, COLOURS = ['green', 'orange', 'blue'];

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

  // All runs, started one after the other within wave seconds, moved so that the trees stand in one place.
  // Where skiers rest is decoration; who comes later rests nearer, so that new skiers can be painted over the others.
  function makeCrowd(paths, slopes, data, wave) {
    return paths.map(function (path, n) {
      var run = makeRun(path, slopes[n], data), near = 2 * n / paths.length - 1, aside = Math.sqrt(1 - near * near) * (2 * scatter(n) - 1), isDown = run.crashY < Infinity;
      run.moveX = -slopes[n][1];
      run.moveY = TREE_Y - slopes[n][2];
      run.startsAt = wave * n / paths.length;
      run.restX = (isDown ? 0 : 6.2 * run.side) + (isDown ? 7.5 : 4.2) * aside;
      run.restY = (isDown ? 9 : FINISH + 12) - (isDown ? 9 : 11) * near;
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
      skier.x = between(x, run.restX, over / REST_SECONDS);
      skier.y = between(skier.y, run.restY, over / REST_SECONDS);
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
  function skierPicture(pose, colour, pixelsPerMetre) {
    var canvas = document.createElement('canvas'), pen = canvas.getContext('2d'), isSafe = pose === 'safe', dark = '#26323d', part = PICTURES[pose];
    canvas.width = 2 * part[0] * pixelsPerMetre;
    canvas.height = (part[1] + part[2]) * pixelsPerMetre;
    pen.scale(pixelsPerMetre, pixelsPerMetre);
    pen.translate(part[0], part[1]);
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

  function skierPictures(colour, size, pixelsPerMetre) {
    var pictures = { size: size };
    ['ski', 'fallen', 'safe'].forEach(function (pose) { pictures[pose] = skierPicture(pose, colour, pixelsPerMetre); });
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

  function drawSkier(pen, skier, pictures) {
    var part = PICTURES[skier.pose], metre = pictures.size * scaleAt(skier.y);
    pen.save();
    pen.translate(screenX(skier.x, skier.y), screenY(skier.y));
    if (skier.lean) pen.rotate(skier.lean);
    pen.drawImage(pictures[skier.pose], -part[0] * metre, -part[1] * metre, 2 * part[0] * metre, (part[1] + part[2]) * metre);
    pen.restore();
  }

  // Everything that stands still is painted once into this picture. It starts again for another scene or an earlier moment.
  function groundPen(screen, scene, seconds, drawBelow) {
    var ground = screen.ground, pen = ground.getContext('2d');
    if (ground.width !== screen.canvas.width || screen.scene !== scene || seconds < screen.seconds) {
      ground.width = screen.canvas.width;
      ground.height = screen.canvas.height;
      pen.scale(ground.width / WIDTH, ground.height / HEIGHT);
      drawPlace(pen);
      pen.lineCap = pen.lineJoin = 'round';
      drawBelow(pen);
      screen.resting = new Set();
    }
    screen.scene = scene;
    screen.seconds = seconds;
    return pen;
  }

  // The path as points of the picture, from the start to y metres down the slope.
  function pathPoints(path, step, y) {
    var points = [], at;
    for (at = 0; at <= y; at += 0.5) points.push(screenX(pathAt(path, at / step), at), screenY(at));
    return points;
  }

  function drawPuff(pen, skier, circles) {
    var i, angle, scale = scaleAt(skier.y), part = skier.over / REST_SECONDS;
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

  // scene: anything that names the picture. drawBelow draws on the snow what does not move, drawTrail what does.
  function drawScene(screen, scene, runs, seconds, pictures, treeRadius, drawBelow, drawTrail) {
    var canvas = screen.canvas, pen = canvas.getContext('2d'), size = Math.round((canvas.clientWidth || WIDTH) * Math.min(MAX_PIXEL_RATIO, window.devicePixelRatio || 1));
    var ground, skiers = [], shake = 0, isTreeDrawn = false;
    if (canvas.width !== size || !screen.scene) {
      canvas.width = size;
      canvas.height = Math.round(size * HEIGHT / WIDTH);
    }
    ground = groundPen(screen, scene, seconds, drawBelow);
    runs.forEach(function (run) {
      var skier;
      if (seconds < run.startsAt || screen.resting.has(run)) return;
      skier = skierAt(run, seconds);
      if (runs.length > 1 && skier.over >= REST_SECONDS) {
        drawSkier(ground, skier, pictures);
        screen.resting.add(run);
        return;
      }
      skiers.push(skier);
      if (skier.pose === 'fallen' && skier.over < 0.5) shake = Math.max(shake, 0.5 - skier.over);
    });
    pen.setTransform(size / WIDTH, 0, 0, canvas.height / HEIGHT, 0, 0);
    pen.lineCap = pen.lineJoin = 'round';
    pen.drawImage(screen.ground, 0, 0, WIDTH, HEIGHT);
    drawTrail(pen);
    function tree() {
      drawTree(pen, screenX(0, TREE_Y), screenY(TREE_Y), treeRadius * scaleAt(TREE_Y), 0.12 * shake * Math.sin(seconds * 45));
      isTreeDrawn = true;
    }
    skiers.sort(function (a, b) { return b.y - a.y; }).forEach(function (skier) {
      if (!isTreeDrawn && skier.y < TREE_Y) tree();
      drawSkier(pen, skier, pictures);
      drawPuff(pen, skier, runs.length > 1 ? 4 : 12);
    });
    if (!isTreeDrawn) tree();
  }

  function sideText(run) { return run.side < 0 ? 'left' : 'right'; }
  function count(value) { return value.toLocaleString('en'); }
  function downAt(run) { return run.startsAt + Math.min(run.crashY, FINISH) / SKI_SPEED; }     // the second when a run is over

  // The skiers from whom the three learn, with the tracks that they leave.
  function drawTracks(screen, teachers, seconds) {
    drawScene(screen, teachers, teachers.crowd, seconds, teachers.pictures, teachers.crowd[0].tree[3], function () {}, function (pen) {
      teachers.crowd.forEach(function (run) {
        if (seconds > run.startsAt) line(pen, pathPoints(run.path, run.step, Math.min(FINISH, (seconds - run.startsAt) * SKI_SPEED)), 1.2, 'rgba(70,100,135,.35)');
      });
    });
  }

  // One skier on the practice slope, with the tracks that he learned from. When he is down, his other path and the average track appear.
  function drawPractice(screen, skier, answer, seconds) {
    var isDown = seconds >= downAt(answer.run);
    drawScene(screen, answer, [answer.run], seconds, skier.pictures, answer.run.tree[3], function (pen) {
      pen.lineWidth = 1.2;
      pen.strokeStyle = 'rgba(70,100,135,.3)';
      pen.stroke(skier.tracks);
    }, function (pen) {
      line(pen, pathPoints(answer.run.path, answer.run.step, Math.min(answer.run.crashY, FINISH, seconds * SKI_SPEED)), 5, skier.colour);
      if (!isDown) return;
      pen.setLineDash([3, 9]);
      answer.runs.forEach(function (run) { if (run !== answer.run) line(pen, pathPoints(run.path, run.step, FINISH), 4, skier.colour); });
      pen.setLineDash([9, 7]);
      if (answer.runs.length === 1) line(pen, pathPoints(skier.average.path, skier.average.step, FINISH), 2.5, '#26323d');
      pen.setLineDash([]);
    });
    return !isDown ? '' : answer.run.crashY < Infinity ? 'Crash!' : 'Past the tree!';
  }

  // All test slopes in one picture. Returns the number of crashes so far.
  function drawTest(screen, skier, seconds) {
    function nothing() {}
    drawScene(screen, 'test', skier.crowd, seconds, skier.small, TREE_RADIUS, nothing, nothing);
    return skier.crowd.filter(function (run) { return run.crashY < Infinity && seconds >= downAt(run); }).length;
  }

  function averagePath(tracks) {
    return tracks[0].map(function (start, k) { return tracks.reduce(function (sum, track) { return sum + track[k]; }, 0) / tracks.length; });
  }

  function makeScreen(parent) {
    var canvas = html(parent, 'canvas', 'ski-scene');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'A ski slope with a tree in the middle, seen from the start');
    return { canvas: canvas, ground: document.createElement('canvas') };
  }

  function makeSkier(name, colour, data, steps) {
    var result = data.run[name], tracks = name === 'green' ? data.leftTracks : data.run.tracks, slope = data.run.fixed_slope;
    var skier = { name: name, colour: colour, hits: result.hits, tracks: new Path2D(), average: makeRun(averagePath(tracks), slope, data) };
    skier.pictures = skierPictures(colour, 1.2, 70);
    skier.small = skierPictures(colour, CROWD_SIZE, 30);
    tracks.forEach(function (track) {
      var points = pathPoints(track, data.step, FINISH), i;
      skier.tracks.moveTo(points[0], points[1]);
      for (i = 2; i < points.length; i += 2) skier.tracks.lineTo(points[i], points[i + 1]);
    });
    skier.answers = steps.map(function (step) {
      var answer = result.during_training.find(function (entry) { return entry.update === step; });
      var runs = answer.paths.map(function (path) { return makeRun(path, slope, data); }), run = runs[answer.weights[1] > answer.weights[0] ? 1 : 0];
      if (run.crashY === Infinity) { run.restX = 4 * run.side; run.restY = FINISH + 2; }
      return { runs: runs, weights: answer.weights, run: run };
    });
    // A test of the blue skier is [weight, number, likelier path, other path].
    skier.crowd = makeCrowd(result.tests.map(function (test) { return Array.isArray(test[2]) ? test[2] : test; }), data.run.slopes, data, TEST_WAVE);
    return skier;
  }

  // What to say when a skier is down. isAsExpected: the test confirms the reasons for what the green and the orange skier do.
  function resultText(skiers, n, isAsExpected) {
    var skier = skiers[n], answer = skier.answers[skier.answers.length - 1], run = answer.run, isDown = run.crashY < Infinity, first, passes;
    passes = 'He passes the tree on the ' + sideText(run) + '. ';
    if (n === GREEN) return isDown ? 'He hits the tree, although he saw only skiers who passed it.' : run.side > 0 || !isAsExpected ? passes :
      passes + 'He can give only one path, so he learned the average of the tracks that he saw (dark dashes). They all go left, and so does their average.';
    if (n === ORANGE) return !isDown ? passes + 'This time he did not learn a path into the tree.' :
      'He hits the tree. ' + (isAsExpected && skier.average.crashY < Infinity ?
        'He, too, can give only one path, so he learned the average of the tracks that he saw (dark dashes). About half of them go left, the others right, and their average goes into the tree.' :
        'None of the skiers whom he saw did that.');
    if (isDown) return 'He hits the tree. None of the skiers whom he saw did that.';
    if (answer.runs[0].side === answer.runs[1].side) return passes + 'Both his paths go ' + sideText(run) + '.';
    first = Math.round(100 * answer.weights[0]);
    return passes + 'His two paths: ' + sideText(answer.runs[0]) + ', ' + first + ' % likely, and ' + sideText(answer.runs[1]) + ', ' + (100 - first) +
      ' % likely. He took the likelier one; the blue dots show the other. He does not have to mix left and right.';
  }

  function show(root, data) {
    var training = data.run.orange.during_training, last = training[training.length - 1].update, total = data.run.slopes.length;
    var trainingSteps = STEPS_SHOWN.filter(function (step) { return step < last; }).concat(last);
    var step = 0, seconds = 0, learned = null, isStill = examplePage.prefersStillness();     // learned: the chosen number in trainingSteps
    var stage, picture, single, word, trio, small, story, title, text, result, next, again, choice, choiceButtons, skiers, teachers, steps, wake;

    function isTest() { return step === steps.length - 1 && learned === null; }
    function stepSeconds() { return FINISH / SKI_SPEED + AFTER_FINISH + (step === 0 ? TRACKS_WAVE : isTest() ? TEST_WAVE : 0); }
    // The second when the result of the step is seen.
    function resultSeconds() {
      if (step === 0) return 0;
      return step <= skiers.length ? downAt(skiers[step - 1].answers[trainingSteps.length - 1].run) : stepSeconds();
    }
    function goTo(n, chosen) {
      step = n;
      learned = chosen;
      seconds = 0;
      draw();
    }

    function learnedText() {
      var blue = skiers[BLUE].answers[learned].runs;
      var orangeAlwaysFalls = skiers[ORANGE].answers.every(function (answer) { return answer.run.crashY < Infinity; });
      if (trainingSteps[learned] > 0) return 'After ' + count(trainingSteps[learned]) + ' training steps. In each step a skier looks at ' + data.batch + ' tracks and corrects his path a little.' +
        (data.isAsExpected && orangeAlwaysFalls ? ' The orange skier hits the tree at each of these stages: more training does not help him.' : '');
      return 'Before the first training step. Their paths mean nothing yet.' + (blue[0].side !== blue[1].side ? ' The blue skier is given one path on each side to start with.' : '');
    }

    function draw() {
      var now = steps[step], isLast = step === steps.length - 1, isSeen = seconds >= resultSeconds(), skier = skiers[step - 1];
      stage.classList.toggle('ski-three', isLast);
      picture.style.setProperty('--own', skier ? skier.colour : 'var(--line)');
      single.canvas.parentNode.hidden = isLast;
      trio.hidden = !isLast;
      if (isLast) small.forEach(function (box, n) {
        if (learned === null) {
          var crashes = drawTest(box.screen, skiers[n], seconds);
          setText(box.big, count(crashes));
          setText(box.unit, crashes === 1 ? 'crash' : 'crashes');
        } else {
          setText(box.big, '');
          setText(box.unit, drawPractice(box.screen, skiers[n], skiers[n].answers[learned], seconds) || 'skiing');
        }
      });
      else setText(word, skier ? drawPractice(single, skier, skier.answers[trainingSteps.length - 1], seconds) : (drawTracks(single, teachers, seconds), ''));
      setText(title, learned === null ? now.title : 'While they learned');
      setText(text, learned === null ? now.text : learnedText());
      setText(result, isSeen && learned === null ? now.result : '');
      setText(next, isSeen || learned !== null ? now.next : 'Skip');
      again.hidden = !isSeen || step === 0 || learned !== null;
      choice.hidden = !isLast || !isSeen && learned === null;
      examplePage.press(choiceButtons, learned === null ? trainingSteps.length : learned);
      wake();
    }

    examplePage.heading(root, data.title, data.problem,
      'A green, an orange and a blue skier learn the way from the tracks of other skiers. Each of the three is a small neural network.');
    stage = html(root, 'div', 'ski-stage');
    picture = html(stage, 'section', 'page-panel');
    single = html(picture, 'div', 'ski-single');
    word = html(single, 'b', 'ski-word');
    single = makeScreen(single);
    trio = html(picture, 'div', 'ski-trio');
    story = html(stage, 'section', 'page-panel ski-story');
    story.style.setProperty('--own', '#ffd23e');
    title = html(story, 'h2');
    text = html(story, 'p');
    result = html(story, 'p', 'ski-result');
    result.setAttribute('aria-live', 'polite');
    next = html(story, 'button', 'page-next');
    again = html(story, 'button', 'ski-again', '↺ Once more');
    choice = html(story, 'div', 'ski-choice');
    choiceButtons = examplePage.buttons(choice, 'If you like: go back into their training. How did they ski after this many steps?', trainingSteps.map(count).concat('The test'), function (n) {
      goTo(steps.length - 1, n < trainingSteps.length ? n : null);
    });

    skiers = COLOURS.map(function (name) { return makeSkier(name, getComputedStyle(root).getPropertyValue('--' + name).trim(), data, trainingSteps); });
    small = skiers.map(function (skier) {
      var box = html(trio, 'div');
      html(box, 'h2', '', skier.name[0].toUpperCase() + skier.name.slice(1)).style.color = skier.colour;
      box = { screen: makeScreen(box), line: html(box, 'p', 'ski-count') };
      box.big = html(box.line, 'b');
      box.unit = html(box.line, 'span');
      return box;
    });
    teachers = { pictures: skierPictures('#7b5ea7', 0.8, 45),
      crowd: makeCrowd(data.run.tracks, data.run.tracks.map(function () { return data.run.fixed_slope; }), data, TRACKS_WAVE) };
    steps = [
      { title: 'They never hit the tree', next: 'Let the green skier try',
        text: count(data.skiers) + ' skiers went down, ' + count(data.run.left_tracks) + ' of them left of the tree and ' + count(data.skiers - data.run.left_tracks) +
          ' right of it. None hit it. You see ' + data.run.tracks.length + ' of them, and their tracks.', result: '' },
      { title: 'The green skier', text: 'He saw only skiers who went left.', result: resultText(skiers, GREEN, data.isAsExpected), next: 'Let the orange skier try' },
      { title: 'The orange skier', text: 'He saw skiers who went left and skiers who went right.', result: resultText(skiers, ORANGE, data.isAsExpected), next: 'Let the blue skier try' },
      { title: 'The blue skier', text: 'He saw the same skiers as the orange one, but he can give two paths, and takes the likelier one.', result: resultText(skiers, BLUE, data.isAsExpected),
        next: 'Test them on ' + count(total) + ' new slopes' },
      { title: count(total) + ' new slopes', text: 'Each slope has its tree in another place. The picture puts all the trees in one place and moves the fallen skiers aside.',
        result: data.follows, next: 'From the beginning' }
    ];
    next.onclick = function () {
      if (learned === null && seconds < resultSeconds()) { seconds = stepSeconds(); draw(); } else goTo((step + 1) % steps.length, null);
    };
    again.onclick = function () { goTo(step, null); };
    examplePage.reference(root, ['The network of the blue skier follows Bishop (1994), ',
      ['Mixture Density Networks', 'https://publications.aston.ac.uk/id/eprint/373/'], '.']);
    wake = examplePage.frameLoop(function () { return seconds < stepSeconds(); }, function (passed) { seconds = Math.min(stepSeconds(), seconds + passed); draw(); });
    if (isStill) seconds = stepSeconds();
    addEventListener('resize', draw);
    draw();
  }

  return { show: show };
}());
