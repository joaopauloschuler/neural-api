// Draws the page of ThreeHundredPendulums: a crowd of double pendulums, the story in steps, and then the buttons for the visitor.
// crowdView.show(element, data) is the entry; data has the texts of the heading, the trained network and the counts of the test.
var crowdView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;

  // The world of pendulumcrowd.pas: metres, seconds, radians from the upright, torques in newton metres.
  var GRAVITY = 9.81, SHOULDER = 3 * GRAVITY / 4, ELBOW = GRAVITY / 3, HZ = 60, SUBSTEPS = 8, STEP = 1 / (HZ * SUBSTEPS);
  var DEGREE = Math.PI / 180, FAN = 0.5 * DEGREE, UPRIGHT = Math.cos(2 * DEGREE);
  var COUNTED_AFTER = 1;        // seconds upright, before the page counts a pendulum as standing
  var PUSH = 2;                 // rad/s for the last pendulum of the crowd; the first one gets none
  var TRAIL_SECONDS = 0.3, FADE_SECONDS = 0.05, FRAME_BUDGET = 25;      // the budget in milliseconds
  var BAND = 4;                 // neighbours that share a colour and are drawn at once

  // The steps of the story. In the last one the visitor has all buttons.
  var FALLING = 0, SWINGING_UP = 1, PUSHED = 2, SWITCHED_OFF = 3, FREE = 4;
  var READING_SECONDS = 8, PUSH_SECONDS = 2;      // so long a step lasts at least, before the page says what happened

  // count pendulums that differ only in their start: half a degree from the first to the last.
  function makeCrowd(count, network) {
    var a = new Float64Array(count), b = new Float64Array(count), va = new Float64Array(count), vb = new Float64Array(count);
    var beforeA = new Float64Array(count), beforeB = new Float64Array(count), upright = new Uint16Array(count);
    var senses = new Float32Array(6), pull = new Float64Array(2);
    var crowd = { count: count, a: a, b: b, va: va, vb: vb, beforeA: beforeA, beforeB: beforeB, seconds: 0, isOn: false, standing: 0 };

    // The acceleration of both arms.
    function accelerate(a, b, va, vb, shoulder, elbow) {
      var sa = Math.sin(a), ca = Math.cos(a), sb = Math.sin(b), cb = Math.cos(b), sd = sa * cb - ca * sb, cd = ca * cb + sa * sb;
      var r1 = shoulder - elbow - sd * vb * vb + 2 * GRAVITY * sa, r2 = elbow + sd * va * va + GRAVITY * sb, q = 1 / (2 - cd * cd);
      pull[0] = (r1 - cd * r2) * q;
      pull[1] = (2 * r2 - cd * r1) * q;
    }
    // 1/60 s of pendulum i with constant torques, by Runge-Kutta (4th order).
    function swing(i, shoulder, elbow) {
      var h = STEP / 2, x = a[i], y = b[i], vx = va[i], vy = vb[i], n, ax1, ay1, vx2, vy2, ax2, ay2, vx3, vy3, ax3, ay3, vx4, vy4;
      for (n = 0; n < SUBSTEPS; n++) {
        accelerate(x, y, vx, vy, shoulder, elbow);
        ax1 = pull[0]; ay1 = pull[1]; vx2 = vx + h * ax1; vy2 = vy + h * ay1;
        accelerate(x + h * vx, y + h * vy, vx2, vy2, shoulder, elbow);
        ax2 = pull[0]; ay2 = pull[1]; vx3 = vx + h * ax2; vy3 = vy + h * ay2;
        accelerate(x + h * vx2, y + h * vy2, vx3, vy3, shoulder, elbow);
        ax3 = pull[0]; ay3 = pull[1]; vx4 = vx + STEP * ax3; vy4 = vy + STEP * ay3;
        accelerate(x + STEP * vx3, y + STEP * vy3, vx4, vy4, shoulder, elbow);
        x += STEP / 6 * (vx + 2 * vx2 + 2 * vx3 + vx4);
        y += STEP / 6 * (vy + 2 * vy2 + 2 * vy3 + vy4);
        vx += STEP / 6 * (ax1 + 2 * ax2 + 2 * ax3 + pull[0]);
        vy += STEP / 6 * (ay1 + 2 * ay2 + 2 * ay3 + pull[1]);
      }
      a[i] = x; b[i] = y; va[i] = vx; vb[i] = vy;
    }
    function step() {
      var i, torques;
      crowd.standing = 0;
      for (i = 0; i < count; i++) {
        beforeA[i] = a[i];
        beforeB[i] = b[i];
        if (crowd.isOn) {
          senses[0] = Math.sin(a[i]); senses[1] = Math.cos(a[i]); senses[2] = Math.sin(b[i]); senses[3] = Math.cos(b[i]);
          senses[4] = va[i] / 4; senses[5] = vb[i] / 4;
          torques = network(senses);
          swing(i, SHOULDER * torques[0], ELBOW * torques[1]);
        } else swing(i, 0, 0);
        upright[i] = Math.cos(a[i]) > UPRIGHT && Math.cos(b[i]) > UPRIGHT ? Math.min(upright[i] + 1, COUNTED_AFTER * HZ) : 0;
        if (upright[i] === COUNTED_AFTER * HZ) crowd.standing++;
      }
      crowd.seconds += 1 / HZ;
    }
    // Each one that stands gets a little more than the one before. The others have enough to do.
    function push(speed) {
      for (var i = 0; i < count; i++) {
        if (upright[i] < COUNTED_AFTER * HZ) continue;
        va[i] += speed * i / (count - 1);
        vb[i] += speed * i / (count - 1);
      }
    }
    // 1: all lower arms point the same way. Near 0: they point everywhere.
    function agreement() {
      var x = 0, y = 0, i;
      for (i = 0; i < count; i++) { x += Math.sin(b[i]); y += Math.cos(b[i]); }
      return Math.hypot(x, y) / count;
    }
    function hold(tilt) {
      for (var i = 0; i < count; i++) a[i] = b[i] = beforeA[i] = beforeB[i] = tilt + (i / (count - 1) - 0.5) * FAN;
    }
    crowd.step = step;
    crowd.push = push;
    crowd.agreement = agreement;
    crowd.hold = hold;
    return crowd;
  }

  // Draws the crowd into a canvas that fills stage. The place of the pivot comes from --pivot in the styles, a part of the width.
  function makePicture(stage, crowd) {
    var canvas = html(stage, 'canvas'), pen = canvas.getContext('2d'), trail = document.createElement('canvas'), trailPen = trail.getContext('2d');
    var elbowX = new Float32Array(crowd.count), elbowY = new Float32Array(crowd.count), tipX = new Float32Array(crowd.count), tipY = new Float32Array(crowd.count);
    var colours = [], glow = document.createElement('canvas'), shown = -1, faded = 0, pivotX, pivotY, metre, dot;
    for (var first = 0; first < crowd.count; first += BAND) colours.push('hsl(' + (20 - 230 * first / crowd.count) + ' 100% 62%)');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', crowd.count + ' double pendulums, drawn over each other');

    function resize() {
      var size = canvas.getBoundingClientRect();
      dot = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = trail.width = Math.round(size.width * dot);
      canvas.height = trail.height = Math.round(size.height * dot);
      pivotX = canvas.width * parseFloat(getComputedStyle(stage).getPropertyValue('--pivot'));
      pivotY = canvas.height / 2;
      metre = Math.min(canvas.height / 2, canvas.width - pivotX) / 2 * 0.95;
      trailPen.lineWidth = pen.lineWidth = 1.2 * dot;
      makeGlow();
      shown = -1;
    }
    // The light around the upright, in the colours of the whole crowd. draw() shows it brighter with each one that stands.
    function makeGlow() {
      var glowPen = glow.getContext('2d'), colour = glowPen.createLinearGradient(0, pivotY, 0, pivotY - 2 * metre), width;
      glow.width = Math.ceil(metre);
      glow.height = canvas.height;
      colours.forEach(function (own, n) { colour.addColorStop(n / (colours.length - 1), own); });
      glowPen.lineCap = 'round';
      for (width = 0.9 * metre; width > 2; width *= 0.94) {
        glowPen.globalAlpha = 0.04 * (1 - width / metre);
        glowPen.lineWidth = width;
        glowPen.beginPath();
        glowPen.moveTo(glow.width / 2, pivotY);
        glowPen.lineTo(glow.width / 2, pivotY - 2 * metre);
        glowPen.stroke();
      }
      glowPen.globalCompositeOperation = 'source-in';
      glowPen.globalAlpha = 1;
      glowPen.fillStyle = colour;
      glowPen.fillRect(0, 0, glow.width, glow.height);
    }
    // Moves the points to the time between the last two steps, part 0 to 1. The trail gets the way of the lower ends.
    function movePoints(part, strength, isMoving) {
      var first, i, angleA, angleB, x, y;
      trailPen.globalCompositeOperation = 'lighter';
      trailPen.globalAlpha = strength;
      for (first = 0; first < crowd.count; first += BAND) {
        trailPen.beginPath();
        for (i = first; i < Math.min(crowd.count, first + BAND); i++) {
          angleA = crowd.beforeA[i] + (crowd.a[i] - crowd.beforeA[i]) * part;
          angleB = crowd.beforeB[i] + (crowd.b[i] - crowd.beforeB[i]) * part;
          elbowX[i] = pivotX + metre * Math.sin(angleA);
          elbowY[i] = pivotY - metre * Math.cos(angleA);
          x = elbowX[i] + metre * Math.sin(angleB);
          y = elbowY[i] - metre * Math.cos(angleB);
          trailPen.moveTo(tipX[i], tipY[i]);
          trailPen.lineTo(x, y);
          tipX[i] = x;
          tipY[i] = y;
        }
        trailPen.strokeStyle = colours[first / BAND];
        if (isMoving) trailPen.stroke();
      }
    }
    // The names of the joints, beside the first pendulum.
    function drawNames() {
      pen.font = 16 * dot + 'px system-ui,"Segoe UI",sans-serif';
      pen.textBaseline = 'middle';
      pen.textAlign = 'right';
      pen.fillText('shoulder', pivotX - 12 * dot, pivotY);
      pen.textAlign = 'left';
      pen.fillText('elbow', elbowX[0] + 14 * dot, elbowY[0]);
      pen.beginPath();
      pen.arc(elbowX[0], elbowY[0], 4 * dot, 0, 7);
      pen.fill();
    }
    function draw(part, hasNames) {
      if (metre <= 0) return;             // a hidden page has no size
      var now = crowd.seconds + (part - 1) / HZ, first, i;
      var strength = 0.5 - 0.35 * Math.pow(crowd.agreement(), 40);        // weaker where all lines are in one place, to keep the colours
      if (now - faded >= FADE_SECONDS) {
        trailPen.globalCompositeOperation = 'destination-out';
        trailPen.globalAlpha = 1 - Math.exp(-(now - faded) / TRAIL_SECONDS);
        trailPen.fillRect(0, 0, trail.width, trail.height);
        faded = now;
      }
      movePoints(part, strength * 0.6, shown >= 0 && now > shown);
      shown = now;
      pen.globalCompositeOperation = 'copy';
      pen.globalAlpha = 1;
      pen.drawImage(trail, 0, 0);
      pen.globalCompositeOperation = 'lighter';
      pen.globalAlpha = crowd.standing / crowd.count;
      pen.drawImage(glow, pivotX - glow.width / 2, 0);
      pen.globalAlpha = strength;
      for (first = 0; first < crowd.count; first += BAND) {
        pen.beginPath();
        for (i = first; i < Math.min(crowd.count, first + BAND); i++) {
          pen.moveTo(pivotX, pivotY);
          pen.lineTo(elbowX[i], elbowY[i]);
          pen.lineTo(tipX[i], tipY[i]);
        }
        pen.strokeStyle = colours[first / BAND];
        pen.stroke();
      }
      pen.globalCompositeOperation = 'source-over';
      pen.globalAlpha = 1;
      pen.fillStyle = '#fff';
      pen.beginPath();
      pen.arc(pivotX, pivotY, 4 * dot, 0, 7);
      pen.fill();
      if (hasNames) drawNames();
    }
    return { canvas: canvas, resize: resize, draw: draw };
  }

  function isTogether(crowd) { return crowd.agreement() > 0.9; }

  // What came out while the network moves the motors, after a push or without one.
  function resultText(crowd, isPushed) {
    var all = crowd.count;
    if (crowd.standing === all) {
      return isPushed ? 'All ' + all + ' stand upright again, although each was pushed differently.' :
        'All ' + all + ' stand upright, on top of each other again. The network has no plan for the whole crowd: 60 times a second it looks at each pendulum and answers what this one does.';
    }
    if (crowd.standing > 0) return crowd.standing + ' of ' + all + ' stand upright. The others still swing.';
    return isPushed ? 'None of them stands upright now. The network did not bring them back.' : 'None of them stands upright. This network did not learn it.';
  }
  function pushText() { return 'Each pendulum that stood got a push, some hardly any, some a hard one. Can the network bring them back?'; }
  function offText(crowd) {
    return isTogether(crowd) ? 'The network and the motors are off. At first the pendulums fall as one, but tiny differences between them are left.' :
      'Without the network each pendulum swings differently, and none stays upright.';
  }

  // isSeen: what this step shows has happened.
  function storyText(crowd, act, isSeen) {
    if (act === FALLING) {
      return isSeen ? 'They started within half a degree of each other, and now each swings differently. A small neural network has practised moving the motors. Can it make all ' + crowd.count + ' stand upright?' :
        'These are ' + crowd.count + ' pendulums on top of each other, so they look like one. They start almost alike, and their motors are off. Do they stay together?';
    }
    if (act === SWITCHED_OFF) return offText(crowd);
    if (isSeen) return resultText(crowd, act === PUSHED);
    return act === PUSHED ? pushText() : 'Now the network moves the motors. They are too weak to lift the arms, so it has to swing them up. Watch the number.';
  }
  function nextText(crowd, act) {
    if (act === FALLING) return 'Switch the network on';
    if (act === SWITCHED_OFF) return 'Switch the network on again';
    return act === SWINGING_UP && crowd.standing > 0 ? 'Push them' : 'Switch the network off';
  }

  // since: seconds since the last switch or push.
  function freeText(crowd, data, since, isPushed) {
    if (!crowd.isOn) return offText(crowd);
    if (isPushed && since < READING_SECONDS) return pushText();
    if (crowd.standing === crowd.count) return 'All ' + crowd.count + ' stand upright. Push them, or switch the network off.';
    return since < data.testSeconds ? 'The network moves the motors. You can push the pendulums that stand upright.' : resultText(crowd, isPushed);
  }

  function show(root, data) {
    var crowd = makeCrowd(data.crowd, exampleNet.load(data.net)), waiting = 0, act = FALLING, isSeen = false, changed = 0, isPushed = false;
    var player, bar, speeds, stage, picture, side, count, toggle, push, box, lesson, next;

    function since() { return crowd.seconds - changed; }
    function hasHappened() {
      if (since() >= data.testSeconds) return true;
      if (act === SWINGING_UP) return crowd.standing === crowd.count;
      if (act === PUSHED) return since() > PUSH_SECONDS && crowd.standing === crowd.count;
      return since() > READING_SECONDS && crowd.agreement() < 0.5;
    }
    function advance(seconds) {
      var began = performance.now();
      for (waiting += seconds; waiting >= 1 / HZ; waiting -= 1 / HZ) {
        // A slow machine drops the time it cannot follow, so that the picture slows down and does not stop.
        if (performance.now() - began > FRAME_BUDGET) { waiting = 0; break; }
        crowd.step();
      }
      if (act === FREE || isSeen || !hasHappened()) return;
      isSeen = true;
      next.classList.remove('crowd-later');
      if (document.activeElement === document.body) next.focus({ preventScroll: true });
    }
    function draw() {
      picture.draw(crowd.seconds === 0 ? 1 : waiting * HZ, act === FALLING && !isSeen && isTogether(crowd));
      setText(count, crowd.standing);
      setText(next, nextText(crowd, act));
      setText(toggle, 'Switch the network ' + (crowd.isOn ? 'off' : 'on'));
      toggle.classList.toggle('crowd-off', !crowd.isOn);
      push.disabled = !crowd.isOn || crowd.standing === 0;
      setText(push, push.disabled ? 'Push them (when they stand)' : 'Push them');
      setText(lesson, act === FREE ? freeText(crowd, data, since(), isPushed) : storyText(crowd, act, isSeen));
    }
    function switchNetwork() {
      crowd.isOn = !crowd.isOn;
      changed = crowd.seconds;
      isPushed = false;
    }
    function pushAll() {
      crowd.push(PUSH);
      changed = crowd.seconds;
      isPushed = true;
    }
    function pushFreely() {
      if (act !== FREE || push.disabled || !player.isPlaying()) return;
      pushAll();
      player.draw();
    }
    // Begins the next step of the story. Where no pendulum stands, there is nothing to push.
    function goOn() {
      if (act === SWINGING_UP && crowd.standing > 0) { pushAll(); act = PUSHED; }
      else { switchNetwork(); act = act === FALLING ? SWINGING_UP : act === SWITCHED_OFF ? FREE : SWITCHED_OFF; }
      isSeen = false;
      next.classList.add('crowd-later');
      if (act === FREE) {
        next.hidden = true;
        toggle.hidden = push.hidden = speeds.hidden = false;
        toggle.focus({ preventScroll: true });
      }
      player.play();
    }

    examplePage.heading(root, data.title, data.problem, data.task);
    box = html(root, 'div', 'crowd-story');
    lesson = examplePage.lesson(box);
    next = html(box, 'button', 'page-next crowd-later');
    next.onclick = goOn;
    player = examplePage.endlessPlayer(root, { speeds: [0.25, 1], speedNames: ['Slow motion', 'Real time'], speed: 1, advance: advance, draw: draw });
    bar = player.panels.previousSibling;
    speeds = bar.lastChild;
    root.appendChild(bar);
    stage = html(player.panels, 'div', 'crowd-stage');
    picture = makePicture(stage, crowd);
    side = html(stage, 'div', 'crowd-side');
    count = html(html(side, 'p', 'crowd-count'), 'b');
    html(count.parentNode, 'span', '', 'of ' + data.crowd + ' stand upright');
    toggle = html(side, 'button', 'crowd-switch');
    push = html(side, 'button', 'crowd-push');
    toggle.hidden = push.hidden = speeds.hidden = true;
    html(root, 'p', 'crowd-note', 'The test of this network with ' + data.tested.toLocaleString('en') + ' pendulums, ' + data.testSeconds + ' s each: ' +
      data.trained.toLocaleString('en') + ' stood upright at the end. With the same network before its practice: ' + data.untrained.toLocaleString('en') +
      '. With the motors off: ' + data.motorsOff.toLocaleString('en') +
      '. Upright means that both arms are within 2° of vertical. The big number counts a pendulum after one second upright.');
    examplePage.reference(root, ['The network practised with an evolution strategy: Salimans, Ho, Chen, Sidor and Sutskever (2017), ',
      ['Evolution Strategies as a Scalable Alternative to Reinforcement Learning', 'https://arxiv.org/abs/1703.03864'], '.']);

    toggle.onclick = function () {
      switchNetwork();
      player.draw();
    };
    push.onclick = pushFreely;
    picture.canvas.onclick = pushFreely;
    crowd.hold((3 + Math.floor(Math.random() * 10)) * DEGREE);       // one of the ten starts of the test
    picture.resize();
    window.addEventListener('resize', function () { picture.resize(); player.draw(); });
    player.draw();
  }

  return { show: show };
}());
