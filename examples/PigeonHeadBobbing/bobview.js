// Tells how a pigeon looks for crumbs, step by step: bobView.show(element, data) is the only entry. data is what bobpage.pas writes.
// The bird, its neck and its eye are those of TBird and TEye in PigeonHeadBobbing.lpr.
var bobView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;
  var TICK = 0.00125, TICKS = 4, SHUTTER = 20, PUSH = 15, MUSCLE = 0.015, SPRING = 40, FRICTION = 5, REACH = 0.03;   // metres and seconds
  var VIEW = 0.12, PIXEL = 0.0005, PX = 20, PY = 10, SIZE = 10, GRAIN = 0.5, SURE = 0.9, STILL = 0.1, USUAL_SPEED = 0.4, BOBBING = 0.5;
  var OPEN = 0, CRUMB = 1, PEBBLE = 2;

  // ---- the simulation -----------------------------------------------------------------------------------------------

  var chance = {
    flat: Math.random,
    bell: function () { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); },
    grain: function (count) { return Float32Array.from({ length: count }, chance.bell); }
  };

  function newBird(random, isTreadmill, speed, seconds) {
    var bird = { random: random, isTreadmill: isTreadmill, speed: speed, phase: random.flat(), wander: 0, body: 0, neck: 0.01 * (2 * random.flat() - 1), neckSpeed: 0,
      pull: 0, bodySpeed: isTreadmill ? 0 : speed, ground: [], gaze: [], time: 0 };
    bird.slide = bird.flow = bird.bodySpeed;
    bird.nextThing = -0.03 + 0.03 * random.flat();
    layGround(bird, 0.03 + bird.bodySpeed * seconds);
    return bird;
  }

  // Crumbs and pebbles up to this place. The look is a number in data.things; the odd ones are crumbs.
  function layGround(bird, end) {
    while (bird.nextThing < end) {
      bird.ground.push({ place: bird.nextThing, look: Math.floor(bird.random.flat() * 1024), verdict: OPEN });
      bird.nextThing += 0.022 + 0.02 * bird.random.flat();
    }
  }

  // One decision of the network, 5 ms. Calls afterTick at every tick. True when a picture is ready.
  function step(bird, network, afterTick) {
    var order = network([bird.neck / 0.02, bird.neckSpeed / 0.4, bird.slide / 0.4])[0], kick = 0.03 * bird.random.bell(), isReady = false, i, before;
    if (!bird.isTreadmill) bird.wander = bird.wander * (1 - TICK * TICKS / 0.3) + 0.05 * bird.speed * Math.sqrt(2 * TICK * TICKS / 0.3) * bird.random.bell();
    for (i = 0; i < TICKS; i++) {
      before = bird.bodySpeed;
      bird.phase = (bird.phase + TICK * stepsPerSecond(bird.speed)) % 1;
      bird.bodySpeed = (bird.isTreadmill ? 0 : bird.speed) + bird.wander + 0.1 * bird.speed * Math.sin(2 * Math.PI * bird.phase);
      bird.body += TICK * bird.bodySpeed;
      bird.pull += TICK / MUSCLE * (order - bird.pull);
      bird.neckSpeed += TICK * (PUSH * (bird.pull + kick) - SPRING * bird.neck - FRICTION * bird.neckSpeed) - (bird.bodySpeed - before);
      bird.neck += TICK * bird.neckSpeed;
      if (Math.abs(bird.neck) > REACH) {
        bird.neck = Math.sign(bird.neck) * REACH;
        if (bird.neck * bird.neckSpeed > 0) bird.neckSpeed = 0;
      }
      if (bird.gaze.length === SHUTTER) bird.gaze = [];
      bird.gaze.push(bird.body + bird.neck);
      isReady = isReady || bird.gaze.length === SHUTTER;
      bird.flow += TICK / 0.015 * (bird.bodySpeed + bird.neckSpeed - bird.flow);
      bird.time += TICK;
      if (afterTick) afterTick();
    }
    bird.slide = bird.flow + 0.005 * bird.random.bell();
    return isReady;
  }

  // The head counts as still below this speed. A slow walk alone is not a still head.
  function stillSpeed(bird) { return bird.isTreadmill ? STILL : Math.min(STILL, bird.speed / 2); }
  function stepsPerSecond(speed) { return 2.5 + 6 * speed; }
  function mean(values) { return values.reduce(function (sum, value) { return sum + value; }, 0) / values.length; }

  // The light of one thing during the exposure, in a picture so many points wide that begins at column corner. The middle of the gaze is 0.
  function expose(thing, gaze, things, corner, columns) {
    var picture = new Float32Array(columns * PY), middle = mean(gaze), left = SIZE + 1, bins = new Float32Array(columns + left + 1), skin = thing.look * SIZE * SIZE, c, x, y;
    gaze.forEach(function (eye) {
      var place = (thing.place - eye) / PIXEL - SIZE / 2 - corner, column = Math.floor(place), at = column + left;
      if (column < -SIZE || column >= columns) return;
      bins[at] += (1 - place + column) / gaze.length;
      bins[at + 1] += (place - column) / gaze.length;
    });
    for (c = 1 - SIZE; c < columns; c++) {
      if (bins[c + left] > 0) for (y = 0; y < SIZE; y++) for (x = Math.max(0, c); x < Math.min(columns, c + SIZE); x++) {
        picture[y * columns + x] += bins[c + left] * things[skin + y * SIZE + x - c];
      }
    }
    return picture;
  }

  // The eye looks at every thing that it has not recognised yet.
  function lookAround(bird, eye, things) {
    var middle = mean(bird.gaze);
    bird.ground.forEach(function (thing) {
      var picture, grain, crumb, i;
      if (thing.verdict !== OPEN || Math.abs(thing.place - middle) >= VIEW / 2) return;
      picture = expose(thing, bird.gaze, things, Math.round((thing.place - middle) / PIXEL) - PX / 2, PX);
      grain = bird.random.grain(PX * PY);
      for (i = 0; i < picture.length; i++) picture[i] += GRAIN * grain[i];
      crumb = eye(picture)[1];
      if (crumb > SURE) thing.verdict = CRUMB; else if (crumb < 1 - SURE) thing.verdict = PEBBLE;
      if (thing.verdict !== OPEN) thing.time = bird.time;
    });
  }

  function isCrumb(thing) { return thing.look % 2 === 1; }

  // ---- the street ---------------------------------------------------------------------------------------------------

  var HEAD = '#ff9a4d', BODY = '#6db3ff', FEET = '#e8532e', FOUND = '#3ddc84';
  var HEAD_HEIGHT = 0.205, HIP = -0.1, ABOVE = 0.262, BELOW = 0.03, PAPER = 0.078, PAPER_SECONDS = 0.75, HORIZON = 0.062;   // of the drawing, in metres

  // The same number between 0 and 1 for the same k, to vary the houses.
  function scatter(k) { var n = Math.sin(k * 127.1) * 43758.5453; return n - Math.floor(n); }

  // Draws one moment. moment: body, neck, feet, belt; track: the moments before it; left: the place at the left edge.
  function makeStreet(parent) {
    var canvas = html(parent, 'canvas', 'bob-street'), ctx = canvas.getContext('2d'), scale = 1, left = 0, width, height, base;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'A pigeon walks over a pavement with crumbs, seen from the side. Below it two lines show where its head and its body were.');

    function x(place) { return (place - left) * scale; }
    function y(up) { return base - up * scale; }
    function shape(points, colour) {
      ctx.beginPath();
      points.forEach(function (p, i) {
        if (!i) ctx.moveTo(x(p[0]), y(p[1]));
        else if (p.length === 2) ctx.lineTo(x(p[0]), y(p[1]));
        else ctx.bezierCurveTo(x(p[0]), y(p[1]), x(p[2]), y(p[3]), x(p[4]), y(p[5]));
      });
      if (colour) { ctx.fillStyle = colour; ctx.fill(); }
    }
    function stroke(points, colour, wide) {
      shape(points);
      ctx.strokeStyle = colour;
      ctx.lineWidth = wide * scale;
      ctx.stroke();
    }
    function oval(place, up, wide, high, colour, turn) {
      ctx.beginPath();
      ctx.ellipse(x(place), y(up), wide * scale, high * scale, turn || 0, 0, 7);
      ctx.fillStyle = colour;
      ctx.fill();
    }
    function box(place, up, wide, high, colour) { ctx.fillStyle = colour; ctx.fillRect(x(place), y(up + high), wide * scale + 0.5, high * scale + 0.5); }

    // Houses far away: they move much less than the pavement when the picture moves.
    function drawTown() {
      var walls = ['#e8c9a0', '#d99b7c', '#c9d3b4', '#e3b7a8', '#b9c8d6', '#efdca8'], roofs = ['#a8563f', '#7d4a4a', '#6d5d6b'], sky = ctx.createLinearGradient(0, 0, 0, y(HORIZON));
      var shift = left * 0.85, k, wide = 0.115, at, high, w, h, first = Math.floor((left - shift) / wide) - 1;
      sky.addColorStop(0, '#8cc8ee');
      sky.addColorStop(1, '#e6f3f6');
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, width, y(HORIZON));
      for (k = first; k * wide + shift < left + width / scale; k++) {
        at = k * wide + shift;
        high = 0.075 + 0.045 * scatter(k);
        box(at, HORIZON, wide, high, walls[Math.floor(6 * scatter(k + 0.3))]);
        shape([[at - 0.003, HORIZON + high], [at + wide / 2, HORIZON + high + 0.04], [at + wide + 0.003, HORIZON + high]], roofs[Math.floor(3 * scatter(k + 0.6))]);
        for (h = 0.034; h < high - 0.018; h += 0.03) for (w = 0; w < 3; w++) box(at + 0.015 + w * 0.034, HORIZON + h, 0.017, 0.019, 'rgba(70,95,120,.55)');
        box(at + 0.048, HORIZON, 0.02, 0.024, 'rgba(90,60,50,.7)');
      }
      ctx.fillStyle = 'rgba(230,240,245,.3)';                              // haze, so that the pigeon stands out
      ctx.fillRect(0, 0, width, y(HORIZON));
    }
    function drawPavement() {
      var grey = ctx.createLinearGradient(0, y(HORIZON), 0, y(-BELOW)), middle = left + width / scale / 2, k, stone = 0.08, far = 0.15, near = 1 + 0.85 * BELOW / HORIZON;
      grey.addColorStop(0, '#b9b4aa');
      grey.addColorStop(1, '#8f8b84');
      ctx.fillStyle = grey;
      ctx.fillRect(0, y(HORIZON), width, (HORIZON + BELOW) * scale);
      for (k = Math.floor((middle - 2.2) / stone); k * stone < middle + 2.2; k++) {
        stroke([[middle + (k * stone - middle) * far, HORIZON], [middle + (k * stone - middle) * near, -BELOW]], 'rgba(70,66,62,.35)', 0.0012);
      }
      [0.046, 0.024, -0.008].forEach(function (up) { stroke([[left, up], [left + width / scale, up]], 'rgba(70,66,62,.35)', 0.0012); });
    }
    function drawThing(thing, now) {
      var k = thing.look, age = now - thing.time, part, i, up = 0.001 - 0.006 * scatter(k), colour = isCrumb(thing) ? '#e9b45c' : '#6b7079';
      oval(thing.place + 0.0006, up - 0.0028, 0.0046, 0.0012, 'rgba(0,0,0,.3)');
      oval(thing.place, up, 0.0038 + 0.0008 * scatter(k + 0.1), 0.0034, colour, scatter(k + 0.2));
      if (isCrumb(thing)) for (i = 0; i < 3; i++) oval(thing.place + 0.004 * (scatter(k + i) - 0.5), up + 0.003 * (scatter(k + i + 0.5) - 0.5), 0.0007, 0.0007, '#a56f2a');
      else oval(thing.place - 0.001, up + 0.0012, 0.0014, 0.0007, 'rgba(255,255,255,.4)');
      if (thing.verdict !== CRUMB) return;
      ctx.beginPath();
      ctx.arc(x(thing.place), y(up), 0.0075 * scale, 0, 7);
      ctx.strokeStyle = isCrumb(thing) ? FOUND : '#ff5a5a';
      ctx.lineWidth = 0.0018 * scale;
      ctx.stroke();
      part = age / 0.12;
      if (part > 1 || !isCrumb(thing)) return;
      ctx.globalAlpha = Math.min(1, 2 - 2 * part);
      ctx.fillStyle = '#0a7a3c';
      ctx.font = '800 ' + 0.019 * scale + 'px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('+1', x(thing.place), y(0.016 + 0.02 * part));
      ctx.globalAlpha = 1;
    }
    function drawTreadmill(moment) {
      var from = moment.body + HIP - 0.085, to = moment.body + HIP + 0.063, k, turn = moment.belt / 0.013;
      box(from, -0.02, to - from, 0.016, '#343a46');
      oval(from, -0.012, 0.008, 0.008, '#343a46');
      oval(to, -0.012, 0.008, 0.008, '#343a46');
      for (k = 0; k < 8; k++) box(from + ((k * 0.01775 - moment.belt) % 0.142 + 0.142) % 0.142, -0.0055, 0.005, 0.0018, '#aeb7c4');
      [from, to].forEach(function (at) { stroke([[at - 0.005 * Math.cos(turn), -0.012 + 0.005 * Math.sin(turn)], [at + 0.005 * Math.cos(turn), -0.012 - 0.005 * Math.sin(turn)]], '#aeb7c4', 0.0014); });
    }

    function drawLeg(moment, foot, up, colour) {
      var hip = moment.body + HIP, knee = [(hip + foot) / 2 - 0.012, 0.045 + up * 0.6], toe = up > 0.004 ? -0.4 : 0;
      stroke([[hip, 0.078], knee, [foot, 0.004 + up]], colour, 0.0062);
      stroke([[foot - 0.011, 0.0025 + up], [foot, 0.004 + up], [foot + 0.021, 0.0025 + up + 0.021 * toe]], colour, 0.0042);
      stroke([[foot, 0.004 + up], [foot + 0.017, -0.0015 + up + 0.017 * toe]], colour, 0.0036);
      shape([[hip - 0.02, 0.085], [hip + 0.02, 0.085], [(knee[0] + hip) / 2 + 0.006, 0.056], [(knee[0] + hip) / 2 - 0.005, 0.056]], '#7f8da3');
    }
    function drawPigeon(moment) {
      var b = moment.body, h = b + moment.neck, feet = moment.feet, u = moment.stride, glide = u * u * (3 - 2 * u), swing = feet.from + (feet.to - feet.from) * glide - moment.belt;
      var rise = 0.0018 * Math.sin(2 * Math.PI * u), shine = 0.5 + 0.35 * Math.sin(moment.neck * 90), neck, wing, isLeft = feet.count % 2 === 0;
      var legs = [[swing, 0.02 * Math.sin(Math.PI * u)], [feet.stand - moment.belt, 0]];
      function p(list) { return list.map(function (v, i) { return i % 2 ? v + rise : v + b; }); }
      oval(b - 0.09, -0.002, 0.085, 0.006, 'rgba(0,0,0,.22)');
      drawLeg(moment, legs[isLeft ? 0 : 1][0], legs[isLeft ? 0 : 1][1], '#b23d22');
      shape([p([-0.15, 0.125]), p([-0.255, 0.098]), p([-0.252, 0.079]), p([-0.15, 0.085])], '#6f7d93');
      shape([p([-0.225, 0.106]), p([-0.255, 0.098]), p([-0.252, 0.079]), p([-0.222, 0.0805])], '#333b4a');
      shape([p([-0.17, 0.123]), p([-0.13, 0.155, -0.09, 0.168, -0.055, 0.165]), p([-0.02, 0.16, -0.004, 0.13, -0.014, 0.108]), p([-0.03, 0.07, -0.085, 0.06, -0.12, 0.068]), p([-0.15, 0.075, -0.165, 0.085, -0.175, 0.1])], '#8e9cb2');
      neck = ctx.createLinearGradient(x(h), y(HEAD_HEIGHT), x(b - 0.045), y(0.115));
      neck.addColorStop(0, '#56677f');
      neck.addColorStop(0.18, '#4d6480');
      neck.addColorStop(0.2 + 0.22 * shine, '#1fae83');
      neck.addColorStop(0.45 + 0.2 * shine, '#8d55b8');
      neck.addColorStop(0.78 + 0.1 * shine, '#6d7fa6');
      neck.addColorStop(1, '#8e9cb2');
      shape([p([-0.085, 0.163]), [b - 0.05, 0.172 + rise, h - 0.03, 0.182, h - 0.0225, HEAD_HEIGHT + 0.001], [h + 0.013, HEAD_HEIGHT - 0.006], [h + 0.008, 0.172, b + 0.004, 0.15 + rise, b - 0.012, 0.112 + rise], p([-0.03, 0.09]), p([-0.07, 0.11])], neck);
      oval(h - 0.005, HEAD_HEIGHT, 0.0185, 0.017, '#56677f');
      shape([[h + 0.0115, HEAD_HEIGHT + 0.006], [h + 0.024, HEAD_HEIGHT + 0.004, h + 0.031, HEAD_HEIGHT - 0.002, h + 0.034, HEAD_HEIGHT - 0.009], [h + 0.024, HEAD_HEIGHT - 0.008, h + 0.018, HEAD_HEIGHT - 0.007, h + 0.0115, HEAD_HEIGHT - 0.007]], '#3b3f48');
      oval(h + 0.0145, HEAD_HEIGHT + 0.0035, 0.0045, 0.003, '#f2f0ea');
      oval(h, HEAD_HEIGHT + 0.003, 0.0052, 0.0052, '#ff8a1f');
      oval(h + 0.0004, HEAD_HEIGHT + 0.003, 0.0026, 0.0026, '#15171c');
      oval(h + 0.0014, HEAD_HEIGHT + 0.0042, 0.0009, 0.0009, '#ffffff');
      wing = ctx.createLinearGradient(0, y(0.155), 0, y(0.09));
      wing.addColorStop(0, '#c3ccd9');
      wing.addColorStop(1, '#98a5b8');
      shape([p([-0.05, 0.142]), p([-0.09, 0.166, -0.15, 0.145, -0.225, 0.1]), p([-0.17, 0.092, -0.1, 0.085, -0.065, 0.096]), p([-0.04, 0.105, -0.035, 0.13, -0.05, 0.142])], wing);
      stroke([p([-0.108, 0.148]), p([-0.108, 0.125, -0.118, 0.108, -0.128, 0.094])], '#2f3746', 0.008);
      stroke([p([-0.138, 0.138]), p([-0.142, 0.12, -0.15, 0.108, -0.158, 0.098])], '#2f3746', 0.007);
      shape([p([-0.178, 0.119]), p([-0.23, 0.098]), p([-0.17, 0.0945])], '#3a4353');
      drawLeg(moment, legs[isLeft ? 1 : 0][0], legs[isLeft ? 1 : 0][1], FEET);
    }

    // The ground that the eye looks at, bright while the head stands still.
    function drawSight(moment) {
      var h = moment.body + moment.neck;
      shape([[h, HEAD_HEIGHT], [h - VIEW / 2, -0.004], [h + VIEW / 2, -0.004]], moment.isStill ? 'rgba(255,240,150,.38)' : 'rgba(255,240,150,.13)');
    }
    function drawAnchor(moment) {
      var at, bottom;
      if (moment.anchor === null) return;
      at = Math.round(x(moment.anchor));
      bottom = base + (BELOW + PAPER) * scale;
      ctx.strokeStyle = moment.isStill ? '#ffffff' : 'rgba(255,255,255,.4)';
      ctx.lineWidth = moment.isStill ? 2.5 * density() : 1.5 * density();
      ctx.setLineDash([7 * density(), 5 * density()]);
      ctx.beginPath(); ctx.moveTo(at, 0); ctx.lineTo(at, bottom); ctx.stroke();
      ctx.setLineDash([]);
    }

    // Time runs down: a head that stands still draws an upright line.
    function drawPaper(moment, track) {
      var top = base + BELOW * scale, k;
      ctx.fillStyle = '#191d21';
      ctx.fillRect(0, top, width, height - top);
      function line(place, colour) {
        ctx.beginPath();
        for (k = track.length - 1; k >= 0; k -= 2) if (track[k].time <= moment.time) ctx.lineTo(x(place(track[k])), top + (moment.time - track[k].time) / PAPER_SECONDS * PAPER * scale);
        ctx.strokeStyle = colour;
        ctx.lineWidth = 3 * density();
        ctx.stroke();
      }
      line(function (m) { return m.body + HIP; }, BODY);
      line(function (m) { return m.body + m.neck; }, HEAD);
      oval(moment.body + HIP, -BELOW, 0.004, 0.004, BODY);
      oval(moment.body + moment.neck, -BELOW, 0.004, 0.004, HEAD);
    }

    function density() { return window.devicePixelRatio || 1; }

    return {
      metres: function () { return canvas.clientWidth < 500 ? 0.42 : 0.58; },
      draw: function (moment, track, ground, from, isTreadmill) {
        width = Math.round(canvas.clientWidth * density());
        if (!width) return;
        left = from;
        scale = width / this.metres();
        height = Math.round((ABOVE + BELOW + PAPER) * scale);
        base = ABOVE * scale;
        if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
        ctx.lineJoin = ctx.lineCap = 'round';
        drawTown();
        drawPavement();
        if (isTreadmill) drawTreadmill(moment);
        drawSight(moment);
        ground.forEach(function (thing) { drawThing(thing, moment.time); });
        drawPigeon(moment);
        drawPaper(moment, track);
        drawAnchor(moment);
      }
    };
  }

  // ---- the picture in its eye -----------------------------------------------------------------------------------------

  function makeEyePicture(parent, things) {
    var COLUMNS = 120, ROWS = 40, TOP = (ROWS - PY) / 2;
    var canvas = html(parent, 'canvas', 'bob-eye'), ctx = canvas.getContext('2d'), small = document.createElement('canvas'), smallCtx = small.getContext('2d'), image, shown = [];
    small.width = COLUMNS;
    small.height = ROWS;
    image = smallCtx.createImageData(COLUMNS, ROWS);
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'The middle of the picture that the eye of the pigeon sees');

    function draw() {
      var size = canvas.clientWidth * (window.devicePixelRatio || 1) / COLUMNS;
      if (!size) return;
      canvas.width = Math.round(COLUMNS * size);
      canvas.height = Math.round(ROWS * size);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
      ctx.font = '700 ' + 6 * size + 'px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.lineWidth = 1.4 * size;
      ctx.lineJoin = 'round';
      ctx.strokeStyle = '#14171a';
      shown.forEach(function (thing) {
        ctx.fillStyle = ['#ffffff', '#5df0a0', '#dfe4ea'][thing.verdict];
        ctx.strokeText(thing.name, thing.nameAt * size, 10 * size);
        ctx.fillText(thing.name, thing.nameAt * size, 10 * size);
      });
    }
    return {
      take: function (bird) {
        var light = new Float32Array(COLUMNS * ROWS), middle = mean(bird.gaze), grain = chance.grain(COLUMNS * ROWS), i, grey;
        shown = [];
        bird.ground.forEach(function (thing) {
          var picture, column = COLUMNS / 2 + (thing.place - middle) / PIXEL, edge = thing.verdict === OPEN ? 3 : 12;
          if (Math.abs(thing.place - middle) > VIEW / 2) return;
          picture = expose(thing, bird.gaze, things, -COLUMNS / 2, COLUMNS);
          for (i = 0; i < picture.length; i++) light[TOP * COLUMNS + i] += picture[i];
          if (column > 0 && column < COLUMNS) shown.push({ verdict: thing.verdict, name: ['?', 'crumb!', 'pebble'][thing.verdict], nameAt: Math.max(edge, Math.min(COLUMNS - edge, column)) });
        });
        for (i = 0; i < light.length; i++) {
          grey = 78 + 105 * (light[i] + GRAIN * 0.6 * grain[i]);
          image.data.set([grey * 1.06, grey, grey * 0.88, 255], 4 * i);
        }
        smallCtx.putImageData(image, 0, 0);
      },
      draw: draw
    };
  }

  // ---- the page -------------------------------------------------------------------------------------------------------

  function show(root, data) {
    var eye = exampleNet.load(data.eye), trained = exampleNet.load(data.trained), untrained = exampleNet.load(data.untrained), things = examplePage.singles(data.things);
    var wantedSpeed = USUAL_SPEED, scenes, scene = 0, bird, track, feet, belt, anchor, isStill, left, pan, clock, found, missed, mistakes, isSharp, isSlow = true;
    var game, street, picture, name, title, texts, test, next, speedBox, slider, speedText, seeing, countLine, number, words;

    // Feet stand on the pavement or on the belt. from, stand and to are places on it, and the next step ends half a stride in front of the hip.
    function nextStride(from, stand) {
      var stride = bird.speed / stepsPerSecond(bird.speed);
      feet = { count: feet ? feet.count + 1 : 0, from: from, stand: stand, to: bird.body + belt + HIP + 1.5 * stride };
    }
    function remember() {
      var before = track[track.length - 1], speed = bird.bodySpeed + bird.neckSpeed;
      if (bird.isTreadmill) belt += TICK * bird.speed;
      if (before && bird.phase < before.stride) nextStride(feet.stand, feet.to);
      if (isStill ? Math.abs(speed) > 1.5 * stillSpeed(bird) : Math.abs(speed) < stillSpeed(bird)) {
        isStill = !isStill;
        if (isStill) anchor = bird.body + bird.neck;
      }
      track.push({ time: bird.time, body: bird.body, neck: bird.neck, stride: bird.phase, belt: belt, feet: feet, isStill: isStill, anchor: anchor });
      if (track.length > (PAPER_SECONDS + 0.1) / TICK) track.shift();
    }
    function begin() {
      do bird = newBird(chance, !!scenes[scene].isTreadmill, wantedSpeed, 1); while (!bird.ground.some(isCrumb));
      track = [];
      belt = 0;
      feet = anchor = pan = null;
      isStill = false;
      nextStride(bird.body + HIP - 0.04, bird.body + HIP);
      left = bird.isTreadmill ? bird.body - 0.55 * street.metres() : -1;
      clock = 0;
      resetCount();
      simulate(0.9);
      if (!bird.isTreadmill) left = bird.body - 0.4 * street.metres();
    }

    function simulate(seconds) {
      clock += seconds;
      while (bird.time < clock) {
        bird.speed += Math.max(-0.004, Math.min(0.004, wantedSpeed - bird.speed));                          // the slider is no jerk
        if (!bird.isTreadmill) layGround(bird, bird.body + 1);
        if (step(bird, scenes[scene].network, remember)) {
          lookAround(bird, eye, things);
          isSharp = Math.abs(bird.gaze[SHUTTER - 1] - bird.gaze[0]) < stillSpeed(bird) * TICK * (SHUTTER - 1);
          picture.take(bird);
          count();
        }
      }
    }
    function count() {
      bird.ground.forEach(function (thing) {
        var isGone = thing.place < bird.body + bird.neck - VIEW / 2;
        if (thing.isCounted || !(isGone || thing.verdict !== OPEN)) return;
        thing.isCounted = true;
        if (thing.verdict === CRUMB) { if (isCrumb(thing)) found++; else mistakes++; }
        else if (isCrumb(thing)) missed++;
      });
      while (bird.ground.length && bird.ground[0].place < left - 0.1) bird.ground.shift();
    }

    // In slow motion the street stands still until the pigeon has crossed it. In real time the picture goes along.
    function moveCamera(realSeconds) {
      var wide = street.metres();
      if (bird.isTreadmill) return;
      if (!isSlow) { pan = null; left += (bird.body - 0.5 * wide - left) * (1 - Math.exp(-6 * realSeconds)); return; }
      if (!pan && bird.body > left + 0.88 * wide) pan = { from: left, part: 0 };
      if (!pan) return;
      pan.part = Math.min(1, pan.part + realSeconds / 1.2);
      left = pan.from + (bird.body - 0.38 * wide - pan.from) * pan.part * pan.part * (3 - 2 * pan.part);
      if (pan.part === 1) pan = null;
    }

    // The moment between two ticks that belongs to the clock.
    function momentNow() {
      var k = track.length - 1, a, b, part;
      while (k > 1 && track[k - 1].time > clock) k--;
      a = track[k - 1];
      b = track[k];
      part = Math.max(0, Math.min(1, (clock - a.time) / TICK));
      return Object.assign({}, a, { time: a.time + part * TICK, body: a.body + part * (b.body - a.body), neck: a.neck + part * (b.neck - a.neck),
        belt: a.belt + part * (b.belt - a.belt), stride: Math.min(1, a.stride + part * TICK * stepsPerSecond(bird.speed)) });
    }

    function resetCount() { found = missed = mistakes = 0; }

    // Every scene after the first moves only after a click, also for a visitor who prefers reduced motion.
    function goTo(n) {
      var before = scenes[scene], now = scenes[n];
      game.pause();
      scene = n;
      wantedSpeed = USUAL_SPEED;
      slider.value = 100 * wantedSpeed;
      if (now.network !== before.network || !now.isTreadmill !== !before.isTreadmill) begin();
      game.setSpeed(now.isRealTime ? 1 : 0.1);
      if (!now.isQuestion) game.play();
    }

    function beforeLines() {
      if (data.before.bobs >= BOBBING) return ['The network has not practised yet. It moves the head, but not in a way that helps the eye much.', 'What should the neck do?'];
      return ['The network has not practised yet: the head goes along with the body.', 'So the picture is smeared. Is that a crumb or a pebble? The eye cannot tell.', 'What could the neck do?'];
    }
    function afterLines() {
      if (!data.hasLearned) return ['The pigeon does not recognise many more crumbs than before.', 'It needs more practice.'];
      return ['It bobs its head, and it recognises crumbs!', 'Nobody told the network to bob. It only got points for crumbs.', 'Why does the bob help?'];
    }
    function slowLines() {
      if (!data.hasLearned) return ['In this run the head does not learn to stand still long enough to help the eye.'];
      return ['The head stands still for a moment while the body walks on. Now the picture is sharp, and the eye can recognise a crumb.',
        'Then the head jumps forward to catch up with the body, and the picture is smeared again.', 'That is the bob.'];
    }
    function treadmillLines() {
      var there = data.treadmill.bobs, walking = data.walk.bobs, hasFewer = walking >= BOBBING && there < 0.7 * walking;
      return [there < BOBBING ? (walking < BOBBING ? 'It does not bob here either.' : 'It almost stops bobbing.') : hasFewer ? 'It bobs less often than on the street.' : 'It goes on bobbing.',
        hasFewer ? 'The pigeon stays in its place, so its picture hardly slides, and the head is still without a bob. The network does not feel that the legs walk.' :
          'The pigeon stays in its place, so it needs no bob here.', data.realPigeons];
    }

    function draw() {
      var moment, current;
      if (scenes[scene].isQuestion && game.isPlaying()) scene++;                     // Play answers the question as well
      current = scenes[scene];
      moment = momentNow();
      street.draw(moment, track, bird.ground, left, bird.isTreadmill);
      picture.draw();
      setText(name, current.isTreadmill ? 'The pigeon on a treadmill' : current.network === trained ? 'The pigeon after the practice' : 'The pigeon before the practice');
      setText(title, current.title);
      texts.forEach(function (line, n) { setText(line, current.lines[n] || ''); });
      test.hidden = !current.isTest;
      speedBox.hidden = !current.hasSpeed;
      countLine.hidden = !!current.isTest;
      setText(next, current.next);
      setText(speedText, Math.round(wantedSpeed * 100) + ' cm/s');
      setText(seeing, !isSlow ? 'The eye takes 40 pictures in a second.' : isSharp ? 'The head stood still: a sharp picture.' : 'The head moved: a smeared picture.');
      setText(number, found);
      setText(words, (found === 1 ? 'crumb' : 'crumbs') + ' recognised on this walk, ' + missed + ' missed' + (mistakes ? ', ' + mistakes + (mistakes === 1 ? ' pebble' : ' pebbles') + ' taken for a crumb' : ''));
    }

    function addSlider(parent) {
      speedBox = html(parent, 'label', 'page-clock');
      html(speedBox, 'span', '', 'Walking speed');
      slider = html(speedBox, 'input');
      slider.type = 'range';
      slider.min = 10;
      slider.max = 60;
      slider.step = 5;
      slider.value = wantedSpeed * 100;
      speedText = html(speedBox, 'span', 'bob-speed');
      slider.oninput = function () {
        wantedSpeed = slider.value / 100;
        resetCount();
        game.draw();
      };
    }
    // Halves go up, as in the program.
    function rounded(value, decimals) { var tens = Math.pow(10, decimals); return (Math.floor(value * tens + 0.5 + 1e-6) / tens).toFixed(decimals); }
    function addTest(parent) {
      var table = html(parent, 'table', 'bob-test'), row = html(table, 'tr');
      ['', 'bobs a second', 'crumbs recognised'].forEach(function (text) { html(row, 'th', '', text); });
      [['before the practice', data.before], ['after the practice', data.walk], ['after it, on a treadmill', data.treadmill]].forEach(function (one) {
        row = html(table, 'tr');
        html(row, 'th', '', one[0]);
        html(row, 'td', '', rounded(one[1].bobs, 1));
        html(row, 'td', '', rounded(one[1].found, 0) + ' %');
      });
      return table;
    }

    scenes = [
      { title: 'Before the practice', next: 'Let the network practise', network: untrained, lines: beforeLines() },
      { title: 'The practice', next: 'Show me what it has learned', network: untrained,
        lines: ['The network gets a point for every crumb that the eye recognises. It loses points for a pebble taken for a crumb, and for effort.', 'Nobody tells it what to do with the head.'] },
      { title: 'After the practice', next: 'Show me in slow motion', network: trained, isRealTime: true, lines: afterLines() },
      { title: 'After the practice, in slow motion', next: 'Put the pigeon on a treadmill', network: trained, lines: slowLines() },
      { title: 'On a treadmill', next: 'Switch the treadmill on', network: trained, isTreadmill: true, isQuestion: true,
        lines: ['Here the legs walk, but the pigeon stays in its place. The network has never practised this.', 'Will the pigeon bob its head?'] },
      { title: 'On a treadmill', next: 'Let me choose the speed', network: trained, isTreadmill: true, lines: treadmillLines() },
      { title: 'You choose the speed', next: 'Show me the test', network: trained, hasSpeed: true, lines: ['The pigeon is back on the street. Let it stroll or hurry, and watch its head.'] },
      { title: 'The test: new walks at 40 cm/s', next: 'From the beginning', network: trained, isTest: true,
        lines: ['Easy on the treadmill: always the same few crumbs.', data.follows] }];

    examplePage.heading(root, data.title, data.problem, 'A small neural network moves the neck of this pigeon. How can it find the crumbs?');
    game = examplePage.endlessPlayer(root, { speeds: [0.1, 1], speed: 0.1, speedNames: ['Slow motion', 'Real time'], draw: draw, advance: function (seconds, realSeconds) {
      isSlow = seconds < 0.5 * realSeconds;
      simulate(seconds);
      moveCamera(realSeconds);
    } });
    (function () {
      var panel = examplePage.panel(game.panels, 'var(--orange)', 'The pigeon', 'Ring: the eye says “crumb” (green: right, red: wrong). Dashed line: the head last stood still here.'), legend, side, story;
      name = panel.firstChild;
      street = makeStreet(panel);
      legend = html(panel, 'p', 'bob-legend');
      html(legend, 'span', 'bob-head', 'Path of the head (upright: it stands still)');
      html(legend, 'span', 'bob-body', 'Path of the body');
      side = examplePage.panel(game.panels, 'var(--green)', 'What its eye sees', 'A crumb or a pebble? “?” means that the eye is not sure.');
      picture = makeEyePicture(side, things);
      seeing = html(side, 'p', 'bob-seeing');
      countLine = html(side, 'p', 'bob-count');
      number = html(countLine, 'b');
      words = html(countLine, 'span');
      story = html(game.panels, 'section', 'page-panel bob-story');
      story.style.setProperty('--own', '#ffd23e');
      title = html(story, 'h2');
      test = addTest(story);
      texts = html(story, 'div', 'bob-texts');
      texts.setAttribute('aria-live', 'polite');
      texts = [0, 1, 2].map(function () { return html(texts, 'p'); });
      addSlider(story);
      next = html(story, 'button', 'page-next');
      next.onclick = function () { goTo((scene + 1) % scenes.length); };
    }());
    examplePage.reference(root, ['The scientific paper about pigeons on a treadmill: Frost (1978), ', ['The Optokinetic Basis of Head-Bobbing in the Pigeon', 'https://doi.org/10.1242/jeb.74.1.187'],
      '. Only the neck and the eye are simulated here. The rest of the pigeon is drawn around them.']);
    addEventListener('resize', draw);
    begin();
    game.draw();
  }

  return { show: show };
}());
