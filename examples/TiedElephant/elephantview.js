// Shows an elephant that grows up on a rope and learns while you watch: elephantView.show(element, data) is the only entry.
// data is what TiedElephant.lpr writes. makeElephant follows its Look, Think, Live and PullChance.
var elephantView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var PULL = 0, EAT = 1, LOOK = 2, DOZE = 3, ACTIONS = 4, WIDE = 16, TALL = 10;

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }

  // ---- the elephant: a network with one hidden layer that learns after every day of its life

  // The picture of its foot, the rope and the peg.
  function takeLook(isCut, away, random) {
    var picture = new Float32Array(WIDE * TALL), foot = 10 + away, sag = 2 * random(), light = 0.8 + 0.4 * random(), x, y, i;
    function dot(px, py, value) { if (px < WIDE && py < TALL) picture[py * WIDE + px] = value; }
    for (y = 3; y < TALL; y++) dot(1, y, 1);
    for (y = 2; y < TALL; y++) for (x = foot; x < foot + 3; x++) dot(x, y, 0.6);
    if (isCut) [[2, 5], [3, 6], [3, 7], [3, 8], [4, 9], [foot - 1, 6], [foot - 1, 7], [foot - 2, 8], [foot - 2, 9]].forEach(function (at) { dot(at[0], at[1], 1); });
    else for (x = 2; x < foot; x++) dot(x, 5 + Math.round(sag * Math.sin(Math.PI * (x - 1.5) / (foot - 2))), 1);
    for (i = 0; i < picture.length; i++) picture[i] = picture[i] * light + 0.1 * (random() - 0.5);
    return picture;
  }

  function makeElephant(data, layers, random) {
    var inputs = layers[0].inputs, units = layers[0].outputs, first = examplePage.singles(layers[0].weights), second = examplePage.singles(layers[1].weights);
    var hidden = new Float32Array(units), chances = new Float32Array(ACTIONS), expected = new Float64Array(data.moments);

    // Each neuron has its weights and then its bias.
    function think(picture) {
      var outputs = [], n, i, at = 0, sum, top;
      for (n = 0; n < units; n++) {
        for (sum = 0, i = 0; i < inputs; i++) sum += first[at++] * picture[i];
        hidden[n] = Math.tanh(sum + first[at++]);
      }
      for (n = 0, at = 0; n < ACTIONS; n++) {
        for (sum = 0, i = 0; i < units; i++) sum += second[at++] * hidden[i];
        outputs.push(sum + second[at++]);
      }
      top = Math.max.apply(null, outputs);
      outputs = outputs.map(function (value) { return Math.exp(value - top); });
      sum = outputs.reduce(function (a, b) { return a + b; });
      for (n = 0; n < ACTIONS; n++) chances[n] = outputs[n] / sum;
    }

    // The policy gradient of one day, with the usual pay of each moment as the baseline.
    function learn(day) {
      var firstChange = new Float32Array(first.length), secondChange = new Float32Array(second.length), after = 0, t, n, i, at, gain, push, back;
      for (t = day.did.length - 1; t >= 0; t--) {
        after += day.pay[t];
        gain = after - expected[t];
        expected[t] += 0.1 * gain;
        think(day.seen[t]);
        back = new Float32Array(units);
        for (n = 0, at = 0; n < ACTIONS; n++, at++) {
          push = gain * ((n === day.did[t] ? 1 : 0) - chances[n]);
          for (i = 0; i < units; i++, at++) {
            back[i] += push * second[at];
            secondChange[at] += data.rate * push * hidden[i];
          }
          secondChange[at] += data.rate * push;
        }
        for (n = 0, at = 0; n < units; n++, at++) {
          push = data.rate * back[n] * (1 - hidden[n] * hidden[n]);
          for (i = 0; i < inputs; i++, at++) firstChange[at] += push * day.seen[t][i];
          firstChange[at] += push;
        }
      }
      for (i = 0; i < first.length; i++) first[i] += firstChange[i];
      for (i = 0; i < second.length; i++) second[i] += secondChange[i];
    }

    return {
      // One day and the lesson from it. An elephant that is led has to pull. away: the steps before each moment.
      live: function (isCut, isLed) {
        var day = { isAtPond: false, seen: [], did: [], pay: [], away: [] }, away = 0, action, roll, pay;
        do {
          day.away.push(away);
          day.seen.push(takeLook(isCut, away, random));
          think(day.seen[day.seen.length - 1]);
          action = PULL;
          roll = random();
          if (!isLed) while (action < ACTIONS - 1 && roll >= chances[action]) roll -= chances[action++];
          pay = 0;
          if (action === PULL) {
            pay = -1;
            if (isCut) away++;
            day.isAtPond = away === data.steps;
            if (day.isAtPond) pay += data.prize;
          }
          day.did.push(action);
          day.pay.push(pay);
        } while (!day.isAtPond && day.did.length < data.moments);
        learn(day);
        return day;
      },
      // The chance of each action at its peg, on average over some looks.
      wishes: function (isCut, looks) {
        var sums = [0, 0, 0, 0], i;
        for (i = 0; i < looks; i++) {
          think(takeLook(isCut, 0, random));
          chances.forEach(function (chance, n) { sums[n] += chance / looks; });
        }
        return sums;
      }
    };
  }

  // ---- the picture

  var SKIN = '#8ea3ba', FAR = '#71869d', SHADE = '#7b91a9', PINK = '#eeb0b9', DARK = '#26323d', ROPE = '#e9c27b', YELLOW = '#ffd23f';
  var GROUND = 402, PEG = 92, ANKLE = 214, STEP = 82, POND = 612, HIND = -46;                   // where the ankle is in the morning, and the length of a step
  // The trunk of each pose: angle at the root, bend of each of its pieces, more bend at the tip, turn of the head.
  var TRUNKS = [[72, 3, 8, 4], [26, -3, 6, 13], [72, 13, 0, -9], [20, -3, 2, 12]], CHEW = [100, -30, 0, 4], REST = [34, -7, 20, 0];

  function move(e, x, y, more) { e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function fade(e, opacity) { e.setAttribute('opacity', limit(opacity, 0, 1).toFixed(3)); }
  function reveal(e, isVisible) { e.setAttribute('visibility', isVisible ? 'visible' : 'hidden'); }
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function oval(parent, x, y, rx, ry, fill) { return svg(parent, 'ellipse', { cx: x, cy: y, rx: rx, ry: ry, fill: fill }); }
  function words(parent, x, y, className) { return svg(parent, 'text', { x: x, y: y, 'text-anchor': 'middle', 'class': className || '' }); }

  function makeLand(parent) {
    var sky = svg(svg(parent, 'defs', {}), 'linearGradient', { id: 'elephant-sky', x2: 0, y2: 1 }), sun, clouds, tree, crown, flowers, n;
    svg(sky, 'stop', { offset: 0, 'stop-color': '#8fd2ef' });
    svg(sky, 'stop', { offset: 1, 'stop-color': '#fbeecb' });
    svg(parent, 'rect', { width: 760, height: 340, fill: 'url(#elephant-sky)' });
    sun = svg(parent, 'g', {});
    oval(sun, 0, 0, 46, 46, '#fff3b0').setAttribute('opacity', 0.5);
    oval(sun, 0, 0, 31, 31, YELLOW);
    clouds = [0, 1].map(function () { return path(parent, 'M-50 12Q-58 -8 -34 -9Q-26 -30 -4 -20Q16 -34 28 -12Q54 -14 50 12Z', '#fff', { opacity: 0.75 }); });
    path(parent, 'M0 330Q120 262 260 318Q420 250 560 312Q660 276 760 306V460H0Z', '#c8cf83');
    path(parent, 'M0 352Q200 322 400 346Q600 326 760 346V460H0Z', '#a9c46c');
    tree = svg(parent, 'g', {});
    path(tree, 'M-7 0Q-3 -60 -30 -112L-22 -114Q-4 -84 0 -72Q8 -96 28 -118L35 -114Q8 -66 9 0Z', '#8a6142');
    crown = svg(tree, 'g', {});
    path(crown, 'M-92 -104Q-96 -132 -54 -136Q-30 -162 8 -154Q52 -162 66 -136Q98 -130 92 -104Q0 -120 -92 -104Z', '#5f9b4e');
    path(crown, 'M-54 -136Q-30 -162 8 -154Q52 -162 66 -136Q20 -146 -54 -136Z', '#77b35f');
    path(parent, 'M0 384Q240 366 470 380Q620 372 760 382V460H0Z', '#8bb552');
    for (n = 0; n < 15; n++) line(parent, 'M' + (14 + n * 101 % 560) + ' ' + (398 + n * 37 % 52) + 'l-5 -13m5 13l1 -17m-1 17l7 -12', '#6d9a3c', 3);
    flowers = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(function (n) {
      var flower = svg(parent, 'g', {}), petal;
      line(flower, 'M0 0V-17', '#5c8a34', 3);
      for (petal = 0; petal < 5; petal++) oval(flower, 6 * Math.cos(petal * 1.257), -20 + 6 * Math.sin(petal * 1.257), 5, 5, ['#ff8fb3', '#fff', '#b79bff'][n % 3]);
      oval(flower, 0, -20, 3.6, 3.6, YELLOW);
      return { at: [28 + n * 67 % 190, 418 + n * 29 % 34], picture: flower };
    });
    return function (view) {
      var age = Math.log(1 + view.age) / Math.log(1300), size = 0.16 + 0.92 * limit(age, 0, 1.05);
      move(sun, 650 + 190 * view.sun, 74 + 190 * view.sun * view.sun);
      clouds.forEach(function (cloud, n) { move(cloud, (view.clock * (5 + 2 * n) + 260 + n * 430) % 900 - 70, 60 + 110 * n); });
      move(tree, 500, 380, ' rotate(' + (1.2 * Math.sin(view.clock * 0.8)).toFixed(2) + ') scale(' + size.toFixed(3) + ')');
      flowers.forEach(function (flower, n) {
        var size = view.isCut ? limit((Math.log(1 + view.since) - 0.7 * n) / 1.2, 0, 1) : 0;
        move(flower.picture, flower.at[0], flower.at[1], ' scale(' + size.toFixed(3) + ') rotate(' + (5 * Math.sin(view.clock * 1.6 + n)).toFixed(1) + ')');
      });
    };
  }

  // The pond, and the water in front of the elephant when it bathes.
  function makePond(parent) {
    oval(parent, 646, 421, 124, 26, '#6f9c45');
    oval(parent, 648, 421, 114, 21, '#4fb3dc');
    [[752, 412], [742, 406]].forEach(function (at) {
      line(parent, 'M' + at + 'v-50m-9 50v-34', '#4f7f35', 4);
      oval(parent, at[0], at[1] - 54, 5, 12, '#8a5a33');
    });
    return function (front) {
      var water = path(front, 'M534 422Q560 416 648 418Q736 416 762 422Q756 442 648 442Q540 442 534 422Z', '#4fb3dc'), ring = line(front, '', '#d3f1fb', 3), drops = [], n;
      for (n = 0; n < 16; n++) drops.push(path(front, 'M0 -8Q7 2 0 6Q-7 2 0 -8Z', '#e3f7ff', { stroke: '#3a9cc6', 'stroke-width': 1.5 }));
      return function (clock, isBathing, x, size) {
        reveal(water, isBathing);
        ring.setAttribute('d', 'M' + (574 + 3 * Math.sin(clock * 2)) + ' 430q18 6 40 3M680 432q22 3 38 -3');
        drops.forEach(function (drop, n) {
          var u = (clock * 0.8 + n / 16) % 1, spread = (n * 7 % 16 - 8) / 8;
          reveal(drop, isBathing);
          move(drop, x + (112 + spread * 70 * u) * size, GROUND - (215 + 330 * u * (0.62 - u)) * size + 26 * u);
          fade(drop, 2 * (1 - u));
        });
      };
    };
  }

  // The peg, both ends of the rope, and the bird's nest, which comes with the time.
  function makePeg(parent) {
    var rope, end, nest, chicks;
    path(parent, 'M' + (PEG - 9) + ' 414V328Q' + PEG + ' 320 ' + (PEG + 9) + ' 328V414Z', '#9b6a43', { stroke: '#7a5031', 'stroke-width': 2 });
    rope = line(parent, '', ROPE, 7);
    end = line(parent, 'M' + (PEG + 9) + ' 350Q' + (PEG + 24) + ' 356 ' + (PEG + 22) + ' 384T' + (PEG + 42) + ' 416', ROPE, 7);
    line(parent, 'M' + (PEG - 9) + ' 348H' + (PEG + 9) + 'M' + (PEG - 9) + ' 355H' + (PEG + 9), ROPE, 6);
    nest = svg(parent, 'g', {});
    chicks = [-9, 9].map(function (x) {
      var chick = svg(nest, 'g', { transform: 'translate(' + x + ' -4)' });
      oval(chick, 0, 0, 8, 9, '#ffe27a');
      oval(chick, 2, -3, 1.6, 1.6, DARK);
      path(chick, 'M6 -3L13 0L6 2Z', '#f28a2e');
      return chick;
    });
    path(nest, 'M-24 -3Q0 5 24 -3Q20 16 0 16Q-20 16 -24 -3Z', '#8a6238');
    line(nest, 'M-22 1L10 12M22 1L-8 13M-14 8H16', '#b98b56', 2.5);
    move(nest, PEG, 316);
    return function (view, ankle) {
      reveal(rope, !view.isCut);
      reveal(end, view.isCut);
      rope.setAttribute('d', 'M' + (PEG + 9) + ' 351Q' + [(PEG + ankle) / 2, 372 + 46 * (1 - view.tension)] + ' ' + ankle + ' ' + (GROUND - 15));
      reveal(nest, view.isCut && view.since >= 60);
      chicks.forEach(function (chick) { reveal(chick, view.isCut && view.since >= 200); });
    };
  }

  // It looks to the right, with its feet at 0, 0. pose: x, size, facing, action, share (how much of the action is shown), age, step, isMoving, isCut, isBathing.
  function makeBody(parent) {
    var all = svg(parent, 'g', {}), shadow = oval(all, 6, 3, 88, 8, '#2c4a18'), legs = [], feet = [], hull, tail, end, head, trunk, inner, ear, eye, shut, grass, trunkNow = REST.slice(), zs;
    shadow.setAttribute('opacity', 0.25);
    function addLeg(colour) { legs.push(line(all, '', colour, 34)); }
    addLeg(FAR);
    addLeg(FAR);
    tail = line(all, '', SHADE, 6);
    hull = svg(all, 'g', {});
    path(hull, 'M-82 -88C-88 -142 -44 -158 2 -156C52 -160 84 -134 80 -92C78 -54 48 -46 2 -47C-46 -45 -78 -52 -82 -88Z', SKIN);
    path(hull, 'M-76 -72C-60 -54 40 -58 76 -74C68 -50 44 -46 2 -47C-46 -45 -66 -50 -76 -72Z', SHADE);
    addLeg(SKIN);
    addLeg(SKIN);
    feet = [0, 1].map(function () { return line(all, '', '#f3ead8', 5); });
    end = line(all, '', ROPE, 7);
    head = svg(all, 'g', {});
    path(head, 'M-40 -4C-42 -40 -14 -54 8 -50C38 -46 48 -20 44 4C42 30 22 38 2 36C-24 36 -38 20 -40 -4Z', SKIN);
    line(head, 'M4 -50q-4 -12 -10 -14M8 -50q0 -12 3 -17M12 -49q6 -9 13 -10', DARK, 3);
    line(head, 'M12 30Q24 38 34 28', DARK, 3);
    trunk = path(head, '', SKIN, { stroke: SHADE, 'stroke-width': 1.5, 'stroke-linejoin': 'round' });
    inner = line(head, '', SHADE, 2.5);
    grass = line(head, 'M-3 2l-8 -15m8 15l1 -19m-1 19l10 -14', '#5c8a34', 4);
    oval(head, 12, 12, 8, 5, PINK).setAttribute('opacity', 0.75);
    eye = svg(head, 'g', {});
    oval(eye, 0, 0, 6.2, 7.6, DARK);
    oval(eye, 2, -3, 2.2, 2.6, '#fff');
    shut = line(head, 'M15 -9Q22 -3 29 -9', DARK, 3);
    ear = svg(head, 'g', {});
    path(ear, 'M4 -34C-20 -52 -56 -44 -58 -8C-60 26 -36 46 -18 38C-2 30 8 4 4 -34Z', SHADE);
    path(ear, 'M-4 -24C-22 -38 -46 -32 -48 -6C-49 18 -34 32 -22 27C-10 20 -2 0 -4 -24Z', PINK);
    zs = words(parent, 0, 0);

    return function (pose, passed) {
      var chew = pose.action === EAT && pose.age > 0.55, share = pose.share, aim = chew ? CHEW : TRUNKS[pose.action], quick = Math.min(1, passed * 9), sway = Math.sin(pose.clock * 2.1);
      var lean = pose.action === PULL && !pose.isMoving ? 15 * share : 0, breath = 1.2 * Math.sin(pose.clock * 2), bob = pose.isMoving ? 2.5 * Math.abs(Math.sin(pose.step)) : 0, hips = -66, points = [], left = [], right = [], x = 34, y = 6, n, angle, wide, flap;
      if (pose.isBathing) aim = [84, 11, 0, -14];
      else if (pose.isMoving) aim = [40, -6, 16, 2];
      trunkNow = trunkNow.map(function (value, n) { return value + ((share > 0.02 || pose.isMoving || pose.isBathing ? aim[n] : REST[n]) - value) * quick; });
      move(all, pose.x, GROUND + 8 + pose.sink, ' scale(' + (pose.size * pose.facing).toFixed(3) + ' ' + pose.size.toFixed(3) + ')');
      [[HIND + 22, 1.6], [66, 4.7], [HIND, 0], [44, 3.1]].forEach(function (leg, n) {
        var swing = pose.isMoving ? 17 * Math.sin(pose.step + leg[1]) : 0, lift = pose.isMoving ? Math.max(0, 9 * Math.cos(pose.step + leg[1])) : 0, foot = leg[0] + swing + (n === 2 ? lean * 0.3 : 0);
        legs[n].setAttribute('d', 'M' + (leg[0] + lean) + ' ' + (hips - bob) + 'L' + foot + ' ' + (-14 - lift));
        if (n > 1) feet[n - 2].setAttribute('d', 'M' + (foot - 2) + ' ' + (-3 - lift) + 'h.1m8 -1h.1m7 -2h.1');
      });
      move(hull, lean, -bob, ' scale(1 ' + (1 + breath / 170).toFixed(4) + ')');
      tail.setAttribute('d', 'M' + (lean - 80) + ' -112Q-104 -96 ' + (-98 + 9 * sway) + ' -62m-4 0l3 9m1 -9l3 9');
      reveal(end, pose.isCut);
      end.setAttribute('d', 'M' + (HIND - 15) + ' -21H' + (HIND + 15) + 'M' + (HIND - 14) + ' -20Q' + (HIND - 30) + ' -18 ' + (HIND - 32) + ' -4');
      move(head, 74 + lean * 1.4, -128 - bob + breath, ' rotate(' + (trunkNow[3] + (pose.action === LOOK ? 7 * share * Math.sin(pose.age * 6) : 0)).toFixed(2) + ')');
      for (n = 0; n <= 9; n++) {
        angle = (trunkNow[0] + trunkNow[1] * n + trunkNow[2] * Math.max(0, n - 5) + 3 * Math.sin(pose.clock * 1.7 + n * 0.5)) * Math.PI / 180;
        wide = 15 - n;
        left.push([(x - wide * Math.cos(angle)).toFixed(1), (y + wide * Math.sin(angle)).toFixed(1)]);
        right.unshift([(x + wide * Math.cos(angle)).toFixed(1), (y - wide * Math.sin(angle)).toFixed(1)]);
        if (n > 1 && n < 8) points.push('M' + left[n].join(' ') + 'L' + [(x - wide * 0.1 * Math.cos(angle)).toFixed(1), (y + wide * 0.1 * Math.sin(angle)).toFixed(1)].join(' '));
        if (n < 9) { x += 12.5 * Math.sin(angle); y += 12.5 * Math.cos(angle); }
      }
      trunk.setAttribute('d', 'M' + left.concat(right).join('L') + 'Z');
      inner.setAttribute('d', points.join(''));
      reveal(grass, chew && share > 0.3);
      move(grass, x, y);
      reveal(shut, pose.isAsleep);
      reveal(eye, !pose.isAsleep);
      move(eye, 22, -10, ' scale(1 ' + ((pose.clock + 1) % 3.9 < 0.12 ? 0.1 : 1) + ')');
      flap = pose.action === LOOK || pose.isBathing ? 0.24 * Math.sin(pose.age * 11) * Math.max(share, pose.isBathing ? 1 : 0) : 0.05 * sway;
      move(ear, -8, -4, ' scale(' + (0.92 + flap).toFixed(3) + ' 1)');
      reveal(zs, pose.isAsleep);
      setText(zs, 'zzz'.slice(0, 1 + Math.floor(pose.clock * 1.3) % 3));
      move(zs, pose.x + 128 * pose.size, GROUND - 176 * pose.size - 4 * sway);
    };
  }

  // The red bird cuts the rope and leads the way.
  function makeBird(parent) {
    var bird = svg(parent, 'g', {}), wing;
    path(bird, 'M-14 2L-32 -4L-29 6L-12 9Z', '#cf3f2f');
    oval(bird, 0, 0, 17, 14, '#ee5a45');
    oval(bird, 4, 5, 10, 8, '#ffd9b8');
    oval(bird, 12, -12, 11, 10.5, '#ee5a45');
    path(bird, 'M21 -15L36 -11L21 -7Z', '#ffb020');
    oval(bird, 15, -14, 2.6, 3, DARK);
    oval(bird, 16, -15, 0.9, 1, '#fff');
    wing = path(bird, 'M8 -4Q-4 -14 -22 -4Q-10 8 4 5Z', '#cf3f2f');
    return function (x, y, clock, isFlying, facing) {
      move(bird, x, y + (isFlying ? 3 * Math.sin(clock * 9) : 0), ' scale(' + facing + ' 1)');
      wing.setAttribute('transform', isFlying ? 'translate(-4 -4) rotate(' + (18 + 46 * Math.sin(clock * 26)).toFixed(1) + ')' : 'rotate(0)');
    };
  }

  // The thought cloud: four pictures, each as large as the chance of its action.
  function makeCloud(parent) {
    var cloud = svg(parent, 'g', {}), dots = [oval(parent, 0, 0, 11, 9, '#fff'), oval(parent, 0, 0, 6, 5, '#fff')], pictures;
    path(cloud, 'M-128 30C-158 22 -156 -16 -126 -20C-124 -50 -84 -62 -62 -46C-42 -72 6 -70 22 -50C48 -70 94 -58 98 -34C134 -38 156 -4 136 18C132 44 94 54 74 42C50 62 8 60 -8 46C-32 64 -78 60 -86 42C-104 50 -124 44 -128 30Z', '#fff');
    pictures = [0, 1, 2, 3].map(function () { return svg(cloud, 'g', {}); });
    oval(pictures[PULL], 0, 0, 50, 50, '#ffb27a');                                     // each fills a circle with the radius 50
    line(pictures[PULL], 'M-36 0q6 -9 12 0t12 0t12 0', '#8a5a26', 9);
    path(pictures[PULL], 'M2 -9H14V-25L40 0L14 25V9H2Z', '#c2410c');
    oval(pictures[EAT], 0, 0, 50, 50, '#cfeaa8');
    line(pictures[EAT], 'M0 30Q-4 0 -26 -12M0 30Q-2 -8 -6 -30M0 30Q4 -4 12 -26M0 30Q8 4 28 -8', '#4d8a2c', 8);
    oval(pictures[LOOK], 0, 0, 50, 50, '#bfe3f5');
    path(pictures[LOOK], 'M-36 0Q0 -36 36 0Q0 36 -36 0Z', '#fff', { stroke: DARK, 'stroke-width': 5 });
    oval(pictures[LOOK], 0, 0, 12, 12, DARK);
    oval(pictures[DOZE], 0, 0, 50, 50, '#d9cff5');
    line(pictures[DOZE], 'M-28 -4H-6L-28 24H-6M6 -28H26L6 -4H26', '#5b45a0', 7);
    return function (x, headX, headY, wishes) {
      var sizes = wishes.map(function (chance) { return 118 * Math.sqrt(chance); }), gap = 9, at = -(sizes.reduce(function (a, b) { return a + b; }) + 3 * gap) / 2;
      move(cloud, x, 84);
      move(dots[0], headX + (x - headX) * 0.45, 152 + (headY - 152) * 0.3);
      move(dots[1], headX + (x - headX) * 0.15, 152 + (headY - 152) * 0.7);
      pictures.forEach(function (picture, n) {
        move(picture, at + sizes[n] / 2, 0, ' scale(' + (sizes[n] / 100).toFixed(4) + ')');
        at += sizes[n] + gap;
      });
    };
  }

  function makeScene(parent) {
    var picture = svg(parent, 'svg', { 'class': 'elephant-scene', viewBox: '0 0 760 460', role: 'img', 'aria-label': 'An elephant beside a peg, a rope, a bird and a pond, with the thoughts of the elephant in a cloud' });
    var land = makeLand(picture), pond = makePond(picture), stones = [1, 2, 3].map(function (n) { return oval(picture, ANKLE + n * STEP, 436, 25, 8, '#fff'); });
    var peg = makePeg(picture), body = makeBody(picture), bird, night, cloud, day, rope;
    pond = pond(svg(picture, 'g', {}));
    bird = makeBird(picture);
    night = svg(picture, 'rect', { width: 760, height: 460, fill: '#0f1b40' });
    cloud = makeCloud(picture);
    svg(picture, 'rect', { x: 12, y: 12, width: 196, height: 78, rx: 12, fill: 'rgba(20,26,34,.78)' });
    day = words(picture, 110, 51, 'elephant-day');
    rope = words(picture, 110, 78, 'elephant-rope');
    return function (view, passed) {
      var pose = view.pose, headX = pose.x + 78 * pose.size * pose.facing, headY = GROUND - 185 * pose.size;
      land(view);
      peg(view, pose.x + (HIND - 12 + view.tension * 4) * pose.size);
      stones.forEach(function (stone, n) {
        stone.setAttribute('fill', n < view.steps ? YELLOW : '#e8e2cf');
        fade(stone, view.isCut ? 0.95 : 0.35);
      });
      body(pose, passed);
      pond(view.clock, pose.isBathing, pose.x, pose.size);
      bird(view.bird.x, view.bird.y, view.clock, view.bird.isFlying, view.bird.facing);
      fade(night, view.darkness);
      cloud(limit(pose.x + 110, 372, 596), headX, headY, view.wishes);
      setText(day, view.day);
      setText(rope, view.rope);
    };
  }

  // What the network sees, one square for each of its pixels.
  function makeSight(parent) {
    var canvas = html(parent, 'canvas'), context, image;
    canvas.width = WIDE;
    canvas.height = TALL;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'The small picture that the elephant sees');
    context = canvas.getContext('2d');
    image = context.createImageData(WIDE, TALL);
    return function (picture) {
      picture.forEach(function (value, n) {
        image.data[4 * n] = image.data[4 * n + 1] = image.data[4 * n + 2] = 20 + 195 * limit(value, 0, 1.2);
        image.data[4 * n + 3] = 255;
      });
      context.putImageData(image, 0, 0);
    };
  }

  // ---- the page

  var BEAT = 1.25, WALK = 105, CUTTING = 1.5, NIGHT = 0.82, BATH = 3, LAST_BATH = 7, RUSH = 60, WEEK = 7;             // seconds; units a second; share of a day before the night; seconds; days a second; days

  function count(number) { return number.toLocaleString('en-US'); }
  function plural(number, name) { return count(number) + ' ' + name + (number === 1 ? '' : 's'); }
  function percentText(share) { return share < 0.001 ? '< 0.1 %' : (100 * share).toFixed(share < 0.1 ? 1 : 0) + ' %'; }

  var EARLY = 0, LATE = 1, CHOOSE = 2, TEST = 3;                                                // the steps of the story
  var TITLES = ['First: the rope is cut early', 'Then: a long time on the rope', 'Now choose the day yourself', 'What do most elephants do?'];

  function show(root, data) {
    var longest = data.childhoods[data.childhoods.length - 1].days, newborn = Math.floor(Math.random() * data.newborns.length), records = [], step = EARLY;
    var life, clock = 0, bird = { x: PEG, y: 306, facing: 1 }, player, left, right, scene, sight, title, news, more, row, number, next, another, results, yours, scenePassed = 0;

    // phase: tied, cutting, free, walking (to the pond), bathing, returning, over.
    function begin() {
      newborn = (newborn + 1) % data.newborns.length;
      life = { elephant: makeElephant(data, data.newborns[newborn], Math.random), phase: 'tied', isCut: false, tied: 0, since: 0, part: 0, calm: 0, pulls: 0, today: null, led: 0, helped: 0, wasLed: false,
        walked: 0, facing: 1, step: 0, phaseAge: 0, beatAge: 0, beat: null, route: [], amplitude: 1, sun: -0.5, darkness: 0, sink: 0, sights: null, isMoving: false, isRushing: false };
      life.wishes = life.elephant.wishes(false, 100);
      life.first = percentText(life.wishes[PULL]);
      startDay(false);
      showMoment();
    }
    function enter(phase) { life.phase = phase; life.phaseAge = 0; }

    // The whole day is lived and learned at once; then the page shows moments of it, and on slow days the wishes of its morning.
    function startDay(isLed) {
      var today;
      if (life.today) life.pulls += pullsToday(1);
      life.morning = rate() < 1 ? life.elephant.wishes(life.isCut, 100) : life.wishes;
      today = life.today = life.elephant.live(life.isCut, isLed);
      life.part = 0;
      life.wasLed = life.isLed;
      life.isLed = isLed;
      if (life.isCut) life.since++; else life.tied++;
      if (isLed) {
        if (!life.led) life.beforeLed = percentText(life.wishes[PULL]);
        life.led++;
        life.calm = 0;
      }
      if (today.isAtPond) startWalk(today);
    }
    function pullsToday(part) { return life.today.did.filter(function (action, n) { return action === PULL && n < part * life.today.did.length; }).length; }
    // The way to the pond: every step, and before it the last other thing that it did.
    function startWalk(today) {
      life.route = [];
      today.did.forEach(function (action, n) {
        if (action === PULL || today.did[n + 1] === PULL) life.route.push({ action: action, away: today.away[n] + (action === PULL ? 1 : 0), picture: today.seen[n] });
      });
      enter('walking');
      setBeat(life.route.shift());
    }
    function setBeat(beat) { life.beat = beat; life.beatAge = 0; sight(beat.picture); }
    function showMoment() {
      var today = life.today, n = Math.min(today.did.length - 1, Math.floor(life.part / NIGHT * today.did.length));
      setBeat({ action: today.did[n], away: today.away[n] + (life.isCut && today.did[n] === PULL ? 1 : 0), picture: today.seen[n] });
    }

    // The day on which the bird cuts the rope if the visitor does not
    function lastDay() { return step === EARLY ? 5 : step === LATE ? longest + 5 : longest; }
    // After the last day of waiting the bird helps, as in the program: a day with it, a day alone, and so on.
    function nextDay() {
      if (!life.isCut && life.tied >= lastDay()) startCutting();
      else if (life.isCut && life.since >= data.wait && !life.isLed) {
        if (life.helped === data.mostLed) finish(false);
        else { life.helped++; startDay(true); }
      } else { life.calm++; startDay(false); }
      if (step === LATE && !life.isCut && life.tied === longest) life.calm = life.isRushing = 0;
    }
    function startCutting() { life.beat = { action: LOOK, away: 0, picture: life.beat.picture }; life.beatAge = 0; enter('cutting'); }
    function cut() {
      var before = life.elephant.wishes(false, 400)[PULL];
      life.isCut = true;
      life.today = null;
      life.pulls = 0;
      life.wishes = life.elephant.wishes(true, 400);
      life.sights = [percentText(before), percentText(life.wishes[PULL])];
      life.calm = 0;
      enter('free');
      startDay(false);
      if (life.phase === 'free') showMoment();
    }
    function finish(isGone) {
      life.isGone = isGone;
      records.unshift(plural(life.tied, 'day') + ' on the rope: ' + (isGone ? 'went by itself on day ' + count(life.since) + ' after the cut' : 'did not go by itself') + (life.led ? ', after the red bird had led it on ' + plural(life.led, 'day') : ''));
      records.length = Math.min(3, records.length);
      enter(isGone ? 'bathing' : 'over');
    }

    function walkTo(aim, seconds) {
      var way = limit(aim - life.walked, -WALK * seconds, WALK * seconds);
      life.walked += way;
      life.isMoving = Math.abs(way) > 0.01;
      life.step += Math.abs(way) / 15;
      life.facing = limit(life.facing + (way < -0.01 ? -1 : 1) * seconds * 7, -1, 1);
      return !life.isMoving;
    }
    function size() { return 0.5 + 0.46 * Math.pow(limit((life.tied + life.since) / 300, 0, 1), 0.6); }
    function pondWay() { return POND - ANKLE + (HIND - 4) * size(); }
    function rate() { return life.isRushing ? RUSH : Math.max(0.24, life.calm / (life.isCut ? 3.5 : 4.5)); }                // days a second: more and more

    function passDays(seconds) {
      life.part += seconds * rate();
      while (life.part >= 1 && (life.phase === 'tied' || life.phase === 'free')) {
        var rest = life.part - 1;
        nextDay();
        if (life.phase === 'tied' || life.phase === 'free') life.part = life.calm ? rest : 0;
      }
    }

    function advance(seconds) {
      var isPassing = life.phase === 'tied' || life.phase === 'free', isThere, target;
      clock += seconds;
      scenePassed += seconds;
      life.phaseAge += seconds;
      life.beatAge += seconds;
      if (isPassing) {
        passDays(seconds);
        isPassing = life.phase === 'tied' || life.phase === 'free';
        if (isPassing && life.beatAge > BEAT) showMoment();
      }
      isThere = walkTo(life.phase === 'bathing' ? pondWay() : life.phase === 'returning' ? 0 : life.beat.away * STEP, seconds);
      if (life.phase === 'cutting' && life.phaseAge > CUTTING) cut();
      else if (life.phase === 'walking' && isThere && life.beatAge > 0.8) {
        if (life.route.length) setBeat(life.route.shift());
        else if (life.isLed) enter('bathing');
        else finish(true);
      } else if (life.phase === 'bathing' && life.phaseAge > (life.isLed ? BATH : LAST_BATH)) enter(life.isLed ? 'returning' : 'over');
      else if (life.phase === 'returning' && isThere) {
        enter('free');
        nextDay();
        if (life.phase === 'free') showMoment();
      }
      if (life.phase !== 'cutting') life.wishes = (life.phase === 'walking' || isPassing && rate() < 1 ? life.morning : life.elephant.wishes(life.isCut, 40)).map(function (chance, n) { return life.wishes[n] + (chance - life.wishes[n]) * Math.min(1, seconds * 6); });

      // Fast days have no nights, so that nothing flickers.
      life.amplitude += limit((isPassing && rate() < 0.4 ? 1 : 0) - life.amplitude, -seconds, seconds);
      life.sun = (life.part - 0.5) * life.amplitude * 1.2;
      target = isPassing ? 0.62 * life.amplitude * Math.sin(Math.PI * limit((life.part - NIGHT) / (1 - NIGHT), 0, 1)) : 0;
      life.darkness += limit(target - life.darkness, -seconds * 2, seconds * 2);
      life.sink += limit((life.phase === 'bathing' && life.walked > pondWay() - 60 ? 22 : 0) - life.sink, -seconds * 50, seconds * 50);
      flyBird(seconds);
    }

    function flyBird(seconds) {
      var x = PEG, y = life.isCut && life.since >= 60 ? 292 : 306, dx, dy, way;
      if (life.phase === 'cutting') { x = PEG + 42; y = 358; }
      else if (life.isLed && life.phase === 'walking') { x = Math.min(724, ANKLE + life.walked + 250 * size()); y = 262; }
      else if (life.isLed && life.phase === 'bathing') { x = ANKLE + life.walked - (HIND + 14) * size(); y = GROUND - 166 * size() + life.sink; }
      dx = x - bird.x;
      dy = y - bird.y;
      way = Math.sqrt(dx * dx + dy * dy);
      bird.isFlying = way > 1 || life.phase === 'cutting' || life.phase === 'walking' && life.isLed;
      if (way > 0) { bird.x += dx * Math.min(1, 330 * seconds / way); bird.y += dy * Math.min(1, 330 * seconds / way); }
      if (Math.abs(dx) > 2) bird.facing = dx > 0 ? 1 : -1;
    }

    // ---- the story

    function isFinished() { return life.phase === 'over' || !!life.isGone; }
    // What the visitor reads now: the news and an explanation
    function wordsNow() {
      var pulls = life.pulls + (life.today ? pullsToday(life.part / NIGHT) : 0), needed = data.steps + ' pulls on one day would take it to the pond.', chance;
      if (step === TEST) return ['', 'The same ' + data.elephants + ' calves grew up ' + data.childhoods.length + ' times, each time with more days on the rope. Then the rope was cut. So many went to the pond by themselves within ' + count(data.wait) + ' days:'];
      if (life.phase === 'over' && !life.isGone) return ['It still does not go by itself.', 'The red bird has led it to the pond on ' + plural(life.led, 'day') + '.'];
      if (life.isGone) return ['It went to the pond by itself, on day ' + count(life.since) + ' after the cut.', life.led ? 'Before that, the red bird had led it there on ' + plural(life.led, 'day') + '. That was enough' + (life.tied >= longest ? ', even after ' + plural(life.tied, 'day') + ' on the rope.' : '.') :
        'It was tied for ' + plural(life.tied, 'day') + ' and still pulled. So it found out that it is free.'];
      if (life.phase === 'cutting') return ['The red bird cuts the rope, right before its eyes.', ''];
      if (!life.isCut) {
        chance = 'On its first day, the chance that it pulls was ' + life.first + '. Now it is ' + percentText(life.wishes[PULL]) + '.';
        if (step === EARLY) return ['It wants to get to the pond, but the rope holds.', pulls ? plural(pulls, 'pull') + ' so far, and pulling only hurt.' : 'It has not pulled yet.'];
        if (step === CHOOSE) return ['When shall the red bird cut the rope?', chance + ' The bird cuts the rope after ' + longest + ' days at the latest.'];
        return [life.tied < longest ? 'Another calf. It stays on the rope for ' + longest + ' days.' : 'Now cut the rope. Will it go to the pond?', chance];
      }
      if (life.isLed) return ['The red bird leads it to the pond.', 'It learns from this day, too: the pond brings ' + data.prize + ' points.'];
      if (life.phase === 'walking') return ['Look, today it goes by itself!', 'Nobody leads it.'];
      if (life.led) return [life.wasLed ? 'Back at its peg, it has a day alone.' : 'It does not go by itself yet.', 'Before the red bird led it, the chance that it pulls was ' + life.beforeLed + '. Now it is ' + percentText(life.wishes[PULL]) + '.'];
      if (life.since < 2) return ['The rope is cut. Now the elephant is free.', (life.sights[0] === life.sights[1] ? 'It sees the cut rope, but the chance that it pulls is still ' + life.sights[1] + '. ' :
        'It sees the cut rope: the chance that it pulls was ' + life.sights[0] + ' and is now ' + life.sights[1] + '. ') + needed];
      if (pulls < life.since / 2) return ['It is free, but it stays.', plural(pulls, 'pull') + ' in ' + plural(life.since, 'day') + ': it hardly pulls any more, so it does not find out that it is free. ' + needed];
      return ['It is free. It has not reached the pond yet.', plural(pulls, 'pull') + ' in ' + plural(life.since, 'day') + '. ' + needed];
    }
    function goTo(chosen) { step = chosen; begin(); }
    // The label of the yellow button and what it does, or no action while the visitor has to wait
    function nextStep() {
      if (step === TEST) return ['Raise another calf', function () { goTo(CHOOSE); }];
      if (isFinished()) return [['What if the rope is cut late?', function () { goTo(LATE); }], ['Now choose the day yourself', function () { goTo(CHOOSE); }], ['What do most elephants do?', function () { step = TEST; }]][step];
      if (life.phase === 'cutting') return ['The red bird cuts the rope …'];
      if (life.phase === 'tied') {
        if (life.isRushing) return ['The days pass …'];
        if (step === LATE && life.tied < longest) return ['Let ' + longest + ' days pass quickly', function () { life.isRushing = true; }];
        return ['Cut the rope', startCutting];
      }
      if (life.isLed) return ['The red bird leads it …'];
      if (life.phase === 'walking') return ['It walks to the pond …'];
      if (life.led ? life.wasLed : life.since < WEEK) return ['Will it go by itself? …'];
      return [life.led ? 'Lead it to the pond again' : 'Lead it to the pond', function () { startDay(true); }];
    }

    function draw() {
      var words = wordsNow(), button = nextStep(), u = life.beatAge / BEAT, share = limit(Math.min(u * 5, (1.05 - u) * 5), 0, 1), isAtWork = life.beat.action === PULL && !life.isCut;
      if (life.phase === 'over' || life.phase === 'returning') share = 0;
      setText(title, TITLES[step]);
      setText(news, words[0]);
      setText(more, words[1]);
      setText(number, percentText(life.wishes[PULL]));
      setText(next, button[0]);
      next.setAttribute('aria-disabled', !button[1]);
      news.hidden = row.hidden = step === TEST;
      results.hidden = step !== TEST;
      another.hidden = !isFinished() || step === EARLY || step === TEST;
      yours.hidden = step !== CHOOSE || !records.length;
      setText(yours, 'Your elephants: ' + records.join('; ') + '.');
      scene({ clock: clock, age: life.tied + life.since, since: life.since, isCut: life.isCut, sun: life.sun, darkness: life.darkness, wishes: life.wishes, bird: bird,
        tension: isAtWork ? share : 0, steps: life.phase === 'bathing' || life.phase === 'over' && life.isGone ? data.steps : Math.round(life.walked / STEP - 0.3),
        day: 'Day ' + count(life.isCut ? life.since : life.tied), rope: life.isCut ? 'after the cut' : 'on the rope',
        pose: { x: ANKLE + life.walked - HIND * size(), size: size(), facing: Math.abs(life.facing) < 0.12 ? 0.12 : life.facing, action: life.beat.action, share: share, age: life.beatAge, clock: clock, step: life.step,
          isMoving: life.isMoving, isCut: life.isCut, sink: life.sink, isBathing: life.sink > 12, isAsleep: !life.isMoving && (life.darkness > 0.3 || life.beat.action === DOZE && share > 0.3) } }, scenePassed);
      scenePassed = 0;
    }

    function restart() { goTo(step === TEST ? CHOOSE : step); }

    examplePage.heading(root, data.title, data.problem, 'You decide what the red bird does: it can cut the rope, and it can lead the elephant to the pond.');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw, isOver: function () { return life.phase === 'over'; }, restart: restart });
    player.panels.classList.add('elephant-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', '', 'The cloud: pull, eat, look around or doze? The bigger a picture, the more likely it does that next.');
    scene = makeScene(left);
    right = html(root, 'div', 'elephant-sight');
    sight = makeSight(right);
    html(right, 'span', '', 'A small neural network decides what the elephant does. This is all it sees: the peg, the rope and its foot. It learns in this page, after every day: a pull costs 1 point, reaching the pond brings ' + data.prize + '.');
    right = examplePage.panel(player.panels, '#ffd23e', '', '');
    title = right.querySelector('h2');
    news = html(right, 'p', 'elephant-news');
    news.setAttribute('aria-live', 'polite');
    more = html(right, 'p', 'elephant-more');
    results = html(right, 'div');
    data.childhoods.forEach(function (childhood) {
      var box = html(results, 'div', 'elephant-test');
      html(box, 'span', '', childhood.days ? 'Tied for ' + plural(childhood.days, 'day') : 'Never tied');
      html(box, 'strong', '', childhood.left + ' of ' + data.elephants);
      html(html(box, 'i'), 'i').style.width = 100 * childhood.left / Math.max(1, data.elephants) + '%';
    });
    html(results, 'p', 'page-lesson', data.lesson);
    if (data.help) html(results, 'p', 'elephant-note', 'Those that stayed were then led to the pond, every second day. ' + data.help);
    row = html(right, 'div', 'elephant-row');
    number = html(row, 'b');
    html(row, 'span', '', 'is now the chance that it pulls, at each moment');
    next = html(right, 'button', 'page-next');
    next.onclick = function () {
      var action = nextStep()[1];
      if (!action) return;
      action();
      player.play();
    };
    another = html(right, 'button', 'elephant-another', 'Raise another calf');
    another.onclick = function () { restart(); player.play(); };
    yours = html(right, 'p', 'elephant-note');
    examplePage.reference(root, ['It learns by the method of a scientific paper: Williams (1992), ',
      ['Simple statistical gradient-following algorithms for connectionist reinforcement learning', 'https://doi.org/10.1007/BF00992696'], '.']);
    begin();
    player.draw();
  }

  return { show: show };
}());
