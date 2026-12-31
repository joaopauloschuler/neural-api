// Shows cars that drive in a circle and jam without a cause: trafficView.show(element, data) is the only entry.
// The visitor sees ordinary drivers, the network, an ordinary driver again and the simple rule; then he chooses the driver of the white car.
// data is what PhantomTrafficJam.lpr writes. The ring, its numbers and the drivers are those of that program.
var trafficView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var WHITE = 0, STEP_SECONDS = 0.1, CAR_LENGTH = 5;                      // car WHITE changes its driver; metres
  var WISH_SPEED = 30, HEADWAY = 1, MIN_GAP = 2, ACC = 1, BRAKE = 1.5, HARDEST_BRAKE = 8;
  var WHITE_ACC = 1, WHITE_BRAKE = 3, STOPPED = 0.1;
  var RULE_MEMORY = 15, RULE_CATCH_UP = 0.5, RULE_MIN_GAP = 3;
  var ORDINARY = 0, NETWORK = 1, RULE = 2, FREE = 4;   // the drivers of the white car, and the steps of the story
  var TAGS = [['ordinary', 'driver'], ['network'], ['simple rule']];
  var PAST_SECONDS = 600, PAST_ROWS = 100, STRIP_ROWS = 8;                // the picture of the past: 1 column is 1 second
  var JAM_SHOWN = 60, DRIVER_SHOWN = 150, PATIENCE = 400;                   // seconds of a step before its result and the next button
  var FREE_SPEED = 4, COLOURS = [[231, 102, 36], [246, 200, 80], [0, 176, 140]];   // m/s from which a car is all green
  var TREES = [[-46.5, -37, 5], [-40, -43.5, 3.4], [47, -38, 4.4], [41, -44, 2.8], [-48, 36.5, 4], [-41, 42.5, 4.4], [47, 37, 5], [40.5, 43.5, 3]];

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }

  // The random numbers of TNoise: the same state gives the same noise.
  function makeGauss(state) {
    state = BigInt(state);
    function uniform() {
      state ^= BigInt.asUintN(64, state << 13n);
      state ^= state >> 7n;
      state ^= BigInt.asUintN(64, state << 17n);
      return Number(state >> 12n) / 4503599627370496;
    }
    return function () { return Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform()); };
  }

  // The ring road of TRing. Car i follows car i - 1.
  function makeRing(start, network) {
    var x = start.places.slice(), v = start.speeds.slice(), gauss = makeGauss(start.noiseState), cars = x.length;
    var ring = { x: x, before: x.slice(), v: v, a: v.map(function () { return 0; }), length: start.length, seconds: 0, driver: ORDINARY,
      isCrashed: false, lastStop: -Infinity };
    var ruleSpeed = 0, ruleCommand = 0;

    function ahead(i) { return (i + cars - 1) % cars; }
    function gap(i) { return x[ahead(i)] + (i === 0 ? start.length : 0) - x[i] - CAR_LENGTH; }
    function ordinaryAcceleration(i) {
      var wish = MIN_GAP + Math.max(0, v[i] * HEADWAY + v[i] * (v[i] - v[ahead(i)]) / (2 * Math.sqrt(ACC * BRAKE)));
      return Math.max(-HARDEST_BRAKE, ACC * (1 - Math.pow(v[i] / WISH_SPEED, 4) - Math.pow(wish / Math.max(gap(i), 0.1), 2)));
    }
    function networkAcceleration() {
      return network([(v[WHITE] - 4) / 4, Math.min(gap(WHITE), 60) / 15 - 1, (v[ahead(WHITE)] - 4) / 4])[0];
    }
    function ruleAcceleration() {
      var lead = v[ahead(WHITE)], target = ruleSpeed + RULE_CATCH_UP * limit((gap(WHITE) - 7) / 23, 0, 1);
      var alpha = limit((gap(WHITE) - Math.max(2 * (v[WHITE] - lead), RULE_MIN_GAP)) / 2, 0, 1), beta = 1 - alpha / 2;
      ruleCommand = beta * (alpha * target + (1 - alpha) * lead) + (1 - beta) * ruleCommand;
      return (ruleCommand - v[WHITE]) / 0.5;
    }
    ring.whiteGap = function () { return gap(WHITE); };
    ring.meanSpeed = function () { return v.reduce(function (sum, speed) { return sum + speed; }, 0) / cars; };
    ring.standing = function () { return v.filter(function (speed) { return speed < STOPPED; }).length; };
    ring.setDriver = function (driver) {
      ring.driver = driver;
      ruleSpeed = ring.meanSpeed();
      ruleCommand = v[WHITE];
    };
    ring.step = function () {
      var white = ring.driver === NETWORK ? networkAcceleration() : ring.driver === RULE ? ruleAcceleration() : 0, i, speed;
      for (i = 0; i < cars; i++) {
        ring.a[i] = i === WHITE && ring.driver !== ORDINARY ? limit(white, -WHITE_BRAKE, WHITE_ACC) : ordinaryAcceleration(i);
        ring.a[i] += start.noiseSize * gauss();
      }
      for (i = 0; i < cars; i++) {
        speed = Math.max(0, v[i] + ring.a[i] * STEP_SECONDS);
        ring.before[i] = x[i];
        x[i] += (v[i] + speed) / 2 * STEP_SECONDS;
        v[i] = speed;
      }
      ring.seconds += STEP_SECONDS;
      for (i = 0; i < cars; i++) if (gap(i) <= 0) ring.isCrashed = true;
      if (ring.standing() > 0) ring.lastStop = ring.seconds;
      ruleSpeed += (v[WHITE] - ruleSpeed) * STEP_SECONDS / RULE_MEMORY;
    };
    return ring;
  }

  // From orange, a car that stands, over yellow to green.
  function speedColour(speed) {
    var at = limit(speed / FREE_SPEED, 0, 1) * 2, low = Math.min(1, Math.floor(at)), part = at - low;
    return 'rgb(' + COLOURS[low].map(function (value, n) { return Math.round(value + part * (COLOURS[low + 1][n] - value)); }) + ')';
  }

  // A car seen from above that drives to the right, 1 unit = 1 metre.
  function makeCar(parent, isWhite) {
    var car = svg(parent, 'g', {}), lights, body;
    if (isWhite) svg(car, 'circle', { 'class': 'halo', r: 4.6 });
    svg(car, 'rect', { x: -2.4, y: -1.35, width: 4.8, height: 2.7, rx: 1, fill: 'rgba(0,0,0,.35)' });
    body = svg(car, 'rect', { x: -2.3, y: -1.15, width: 4.6, height: 2.3, rx: 0.8, fill: '#fff' });
    svg(car, 'path', { d: 'M.95 -.9Q1.35 0 .95 .9L.3 .72V-.72ZM-1.6 -.8L-1.1 -.68V.68L-1.6 .8Q-1.85 0 -1.6 -.8Z', fill: '#1d2a35' });
    svg(car, 'path', { d: 'M2.1 -.95V-.5M2.1 .5V.95', stroke: '#fff3b8', 'stroke-width': 0.35 });
    lights = svg(car, 'path', { d: 'M-2.2 -1V-.45M-2.2 .45V1', stroke: '#ff2a2a', 'stroke-width': 0.5 });
    return { group: car, body: body, lights: lights };
  }

  function drawPlace(picture, radius) {
    svg(picture, 'rect', { 'class': 'grass', x: -54, y: -48, width: 108, height: 96 });
    svg(picture, 'circle', { 'class': 'road', r: radius, 'stroke-width': 6.4 });
    [-2.8, 2.8].forEach(function (side) { svg(picture, 'circle', { 'class': 'road-edge', r: radius + side }); });
    TREES.forEach(function (tree) {
      svg(picture, 'circle', { cx: tree[0] + 0.8, cy: tree[1] + 1, r: tree[2], fill: 'rgba(0,0,0,.25)' });
      svg(picture, 'circle', { cx: tree[0], cy: tree[1], r: tree[2], fill: '#3f7a52' });
      svg(picture, 'circle', { cx: tree[0] - tree[2] * 0.25, cy: tree[1] - tree[2] * 0.25, r: tree[2] * 0.55, fill: '#559a69' });
    });
  }

  // The road from above. Returns draw(ring, part): part of the way from the last step to the present one.
  function makeRoad(parent, length, cars) {
    var radius = length / (2 * Math.PI), big, gapLine, tag, tagBox, tagTexts, all = [], i;
    var picture = svg(parent, 'svg', { 'class': 'traffic-ring', viewBox: '-54 -48 108 96', role: 'img', 'aria-label': 'Cars on a ring road, seen from above' });
    drawPlace(picture, radius);
    gapLine = svg(picture, 'path', { 'class': 'gap' });
    big = svg(picture, 'text', { 'class': 'big', y: 1 });
    svg(picture, 'text', { 'class': 'unit', y: 8 }).textContent = 'km/h';
    ['average of', 'all cars'].forEach(function (line, n) { svg(picture, 'text', { y: 14 + 5 * n }).textContent = line; });
    for (i = 0; i < cars; i++) all.push(makeCar(picture, i === WHITE));
    tag = svg(picture, 'g', { 'class': 'tag' });
    tagBox = svg(tag, 'rect', { x: -14, width: 28, rx: 3.2 });
    tagTexts = [svg(tag, 'text', {}), svg(tag, 'text', {})];

    function place(metres) { return (radius * Math.sin(metres / radius)).toFixed(3) + ' ' + (-radius * Math.cos(metres / radius)).toFixed(3); }
    function drawTag(lines) {
      tagBox.setAttribute('y', -0.7 - 2.5 * lines.length);
      tagBox.setAttribute('height', 1.4 + 5 * lines.length);
      tagTexts.forEach(function (line, n) {
        line.setAttribute('y', 1.5 + 5 * (n - (lines.length - 1) / 2));
        setText(line, lines[n] || '');
      });
    }
    function drawGap(ring, part) {
      function front(i) { return ring.before[i] + (ring.x[i] - ring.before[i]) * part; }
      var from = front(WHITE), to = Math.max(from, front(cars - 1) + ring.length - CAR_LENGTH);
      gapLine.setAttribute('d', 'M' + place(from) + 'A' + radius + ' ' + radius + ' 0 ' + (to - from > ring.length / 2 ? 1 : 0) + ' 1 ' + place(to));
    }

    return function (ring, part) {
      picture.classList.remove('driver-0', 'driver-1', 'driver-2');
      picture.classList.add('driver-' + ring.driver);
      all.forEach(function (car, i) {
        var angle = (ring.before[i] + (ring.x[i] - ring.before[i]) * part - CAR_LENGTH / 2) / radius, sin = Math.sin(angle), cos = -Math.cos(angle);
        car.group.setAttribute('transform', 'translate(' + (radius * sin).toFixed(3) + ' ' + (radius * cos).toFixed(3) + ') rotate(' + (angle * 180 / Math.PI % 360).toFixed(2) + ')');
        if (i === WHITE) tag.setAttribute('transform', 'translate(' + ((radius - 14) * sin).toFixed(3) + ' ' + ((radius - 9.5) * cos).toFixed(3) + ')');
        else car.body.setAttribute('fill', speedColour(ring.v[i]));
        car.lights.setAttribute('opacity', ring.a[i] < -0.3 || ring.v[i] < STOPPED ? 1 : 0);
      });
      drawGap(ring, part);
      drawTag(ring.isCrashed ? ['crash!'] : TAGS[ring.driver]);
      setText(big, Math.round(ring.meanSpeed() * 3.6));
    };
  }

  // The road as a line for every second of the past. Returns add(ring), which paints the present second at the right edge.
  function makePast(parent) {
    var canvas = html(parent, 'canvas', 'traffic-past'), pen = canvas.getContext('2d'), at = PAST_SECONDS - 1, driverColours;
    canvas.width = PAST_SECONDS;
    canvas.height = PAST_ROWS + STRIP_ROWS;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'The speed on every part of the road during the last ' + PAST_SECONDS / 60 + ' minutes');
    function row(cell) { return PAST_ROWS - 1 - ((cell % PAST_ROWS) + PAST_ROWS) % PAST_ROWS; }
    function add(ring) {
      var metresPerRow = ring.length / PAST_ROWS;
      pen.globalCompositeOperation = 'copy';
      pen.drawImage(canvas, -1, 0);
      pen.globalCompositeOperation = 'source-over';
      ring.x.forEach(function (front, i) {
        var next = (i + 1) % ring.x.length, back = ring.x[next] - (next === 0 ? ring.length : 0), cell;
        for (cell = Math.ceil(back / metresPerRow); cell * metresPerRow < front; cell++) {
          pen.fillStyle = speedColour(ring.v[next] + (ring.v[i] - ring.v[next]) * (cell * metresPerRow - back) / (front - back));
          pen.fillRect(at, row(cell), 1, 1);
        }
      });
      pen.fillStyle = '#fff';
      pen.fillRect(at, row(Math.floor(ring.x[WHITE] / metresPerRow)), 1, 1);
      pen.fillStyle = driverColours[ring.driver];
      pen.fillRect(at, PAST_ROWS + 3, 1, STRIP_ROWS - 3);
    }
    driverColours = TAGS.map(function (tag, driver) {
      var sample = html(parent, 'i', 'driver-' + driver), colour = getComputedStyle(sample).getPropertyValue('--driver').trim();
      sample.remove();
      return colour;
    });
    return { add: add, clear: function () { pen.clearRect(0, 0, canvas.width, canvas.height); } };
  }

  // Three big buttons, one for each driver of the white car, with the result of the test drives.
  function makeChoice(parent, data, choose) {
    var rules = ['Follows the car ahead, like everybody else.', 'Learned by trial and error to make all cars faster.', 'Written by hand: keep to your own average speed.'];
    var choice = examplePage.cards(parent, 'Driver of the white car', ['Ordinary driver', 'Neural network', 'Simple rule'].map(function (name, driver) {
      var result = data.results[driver];
      return { name: name, colour: 'var(--driver)',
        rule: (driver === NETWORK && !result.isCalming ? 'Did not learn to calm the traffic.' : rules[driver]) +
          (result.crashes > 0 ? ' Crashed in ' + result.crashes + ' of ' + data.drives + ' test drives.' : ''),
        result: result.crashes < data.drives ? speedText(result.speed) : 'crashed' };
    }), choose).buttons;
    choice.forEach(function (button, driver) { button.classList.add('driver-' + driver); });
    return choice;
  }

  function speedText(speed) { return speed.toFixed(1) + ' km/h'; }

  // What happened with one driver of the white car: the speed of all cars in his last minute, the gap in front of the white car, and who stood still.
  function summary(seconds) {
    function average(name, list) { return list.reduce(function (sum, second) { return sum + second[name]; }, 0) / list.length; }
    var lastMinute = seconds.slice(-60), later = seconds.slice(30);         // later: after the jam in which the driver began
    return { speed: average('speed', lastMinute), hasStop: lastMinute.some(function (second) { return second.standing > 0; }), gap: average('gap', seconds),
      whiteStood: later.some(function (second) { return second.whiteStands; }), someStood: later.some(function (second) { return second.standing > 0; }) };
  }

  // The words after a driver other than an ordinary one had his time: this drive first, then the test. Returns [news, more].
  function resultText(driver, before, now, data) {
    var ordinary = data.results[ORDINARY], network = data.results[NETWORK], result = data.results[driver], isFaster = now.speed > before.speed + 1;
    var news = isFaster ? 'All cars are faster: ' + Math.round(now.speed) + ' instead of ' + Math.round(before.speed) + ' km/h.' :
      'This time the cars are not faster: ' + Math.round(now.speed) + ' km/h now, ' + Math.round(before.speed) + ' km/h before.';
    var gapWords = isFaster && now.gap > before.gap + 1 ? 'The white car kept a bigger gap: ' + Math.round(now.gap) + ' m on average, not ' + Math.round(before.gap) + ' m. ' +
      (now.someStood && !now.whiteStood ? 'With this gap it could roll on slowly while other cars stood. ' : '') : '';
    var test = 'In ' + data.drives + ' test drives, all cars drove ' + speedText(result.speed);
    if (driver === NETWORK) {
      return [news, gapWords + (now.hasStop ? 'Some cars still have to stop. ' : '') + (result.crashes < data.drives ? test + ' with the network and ' + speedText(ordinary.speed) + ' without it.' : '') +
        (result.crashes > 0 ? ' The network crashed in ' + result.crashes + ' of ' + data.drives + ' test drives.' : '')];
    }
    return [news, test + ' with the simple rule and ' + speedText(network.speed) + ' with the network. ' +
      (network.isCalming && result.speed > network.speed && result.crashes <= network.crashes ? 'So the rule is ' + (result.speed < network.speed + 1 ? 'slightly ' : '') +
        'better! But people had to find it first. The network found its way by trial and error.' : '')];
  }

  function show(root, data) {
    var network = exampleNet.load(data.net), results = data.results, step = ORDINARY, isAgain = false, ring, waiting, since, seconds, before, words, isDone;
    var player, road, past, choice, story, news, more, next, controls, legend, box;

    function restart() {
      replaceRing();
      if (step !== FREE) { step = ORDINARY; isAgain = false; }
      begin(ORDINARY);
    }
    // Another driver gets into the white car. before: what happened with the last one.
    function begin(driver) {
      since = ring.seconds;
      if (seconds.length) before = summary(seconds);
      seconds = [];
      words = null;
      isDone = false;
      ring.setDriver(driver);
    }
    function choose(driver) {
      if (ring.isCrashed) restart();
      if (driver !== ring.driver) begin(driver);
      player.draw();
    }
    // The story: ordinary drivers, the network, an ordinary driver again (isAgain), the simple rule, and then the visitor chooses.
    function goOn() {
      if (step === RULE) step = FREE;
      else if (step === ORDINARY) step = isAgain ? RULE : NETWORK;
      else { step = ORDINARY; isAgain = true; }
      if (ring.isCrashed) replaceRing();
      if (step !== FREE) begin(step);
      player.play();
    }
    function replaceRing() {
      ring = makeRing(data.ring, network);
      waiting = 0;
      seconds = [];
      before = summary([{ speed: ring.meanSpeed() * 3.6, gap: ring.whiteGap(), standing: 0 }]);
      past.clear();
      past.add(ring);
    }
    function noteSecond() {
      past.add(ring);
      seconds.push({ speed: ring.meanSpeed() * 3.6, gap: ring.whiteGap(), standing: ring.standing(), whiteStands: ring.v[WHITE] < STOPPED });
      if (step !== FREE && !isDone) look();
    }
    // Finds out whether the visitor has seen enough of this step, and what happened in it.
    function look() {
      var passed = ring.seconds - since, comes = results[NETWORK].back, drives = data.drives - results[NETWORK].crashes;
      if (step !== ORDINARY) {
        if (passed < DRIVER_SHOWN) return;
        words = resultText(step, before, summary(seconds), data);
        isDone = true;
        return;
      }
      if (!words && ring.standing() >= (isAgain ? 3 : 1) && passed > (isAgain ? 30 : 0)) {
        words = isAgain ? [before.hasStop ? 'The cars still jam.' : 'The jam is back.', 'Only the driver of the white car changed.' +
          (results[NETWORK].isCalming ? ' In the test drives, too, cars had to stop again after the network: in ' + comes + ' of ' + drives + ' drives.' : '')] :
          ['A jam! And nobody caused it.', 'One driver braked a little, the next one a little more, until somebody had to stop. The jam moves backwards: cars leave it at the front, and others arrive at its end.'];
        words.at = ring.seconds;
      }
      if (words) isDone = ring.seconds - words.at >= JAM_SHOWN / (isAgain ? 2 : 1);
      else if (passed > PATIENCE) {
        words = ['No jam yet.', 'It can take longer. In the test drives with ordinary drivers only, cars had to stop in ' + results[ORDINARY].withStops + ' of ' + data.drives + ' drives.'];
        isDone = true;
      }
    }
    function beginText() {
      if (step === NETWORK) return ['A neural network drives the white car now.', 'It sees its own speed, the gap and the speed of the car ahead. It learned by trial and error to make all cars faster, not only its own. The blue line is the gap in front of the white car. Does the white car still roll when the cars ahead stand?'];
      if (step === RULE) return ['Now the white car follows a simple rule.', 'People wrote it by hand: keep to your own average speed of the last ' + RULE_MEMORY + ' seconds, and brake when the gap gets small. Is it as good as the network?'];
      return isAgain ? ['An ordinary driver sits in the white car again.', 'Nothing else changes. Does the jam come back?'] :
        ['All cars have ordinary drivers.', 'The road is free, and each driver follows the car ahead. Watch what happens.'];
    }
    function freeText() {
      var helpers = [NETWORK, RULE].filter(function (driver) { return results[driver].isCalming; });
      return [helpers.length ? 'One single car can make a whole road faster.' : 'In this run, no driver of the white car made the road faster.', 'Who drives the white car? Choose and watch.'];
    }
    function nextText() {
      if (step === FREE || (!isDone && !ring.isCrashed)) return '';
      return step === RULE ? 'Choose the driver yourself' : step === NETWORK ? 'Put the ordinary driver back' : isAgain ? 'Try a simple rule' : 'Let a network drive the white car';
    }
    function advance(passed) {
      for (waiting += passed; waiting >= STEP_SECONDS && !ring.isCrashed; waiting -= STEP_SECONDS) {
        ring.step();
        if (Math.floor(ring.seconds + 1e-6) > Math.floor(ring.seconds - STEP_SECONDS + 1e-6)) noteSecond();
      }
    }
    function draw() {
      var text = ring.isCrashed ? ['Crash!', 'The driver of the white car did not brake in time, or the car behind it did not.'] : step === FREE ? freeText() : words || beginText(), label = nextText(), standing = ring.standing();
      road(ring, ring.isCrashed ? 1 : waiting / STEP_SECONDS);
      examplePage.press(choice, ring.driver);
      setText(news, text[0]);
      setText(more, text[1]);
      setText(next, label);
      next.hidden = !label;
      controls.hidden = step !== FREE;
      player.panels.classList.toggle('traffic-free', step === FREE);
      setText(legend, standing === 0 ? 'No car stands still' : standing === 1 ? '1 car stands still' : standing + ' cars stand still');
    }

    examplePage.heading(root, data.title, data.problem, data.ring.places.length + ' cars drive in a circle. Green cars drive, yellow cars are slow, orange cars stand. Only the white car will change its driver.');
    player = examplePage.endlessPlayer(root, { speeds: [1, 10, 30], speed: 10, advance: advance, draw: draw, restart: restart,
      isOver: function () { return ring.isCrashed; } });
    root.appendChild(player.panels.previousSibling);
    box = html(player.panels, 'section', 'page-panel traffic-road');
    road = makeRoad(box, data.ring.length, data.ring.places.length);
    legend = html(box, 'p', 'traffic-standing');
    story = html(player.panels, 'section', 'page-panel traffic-story');
    box = html(story, 'div', 'traffic-words');
    box.setAttribute('aria-live', 'polite');
    news = html(box, 'p', 'traffic-news');
    more = html(box, 'p');
    next = html(story, 'button', 'page-next page-next-fixed');
    next.onclick = goOn;
    controls = html(story, 'div');
    choice = makeChoice(controls, data, choose);
    html(controls, 'p', 'traffic-note', 'The speed is the average of all cars in ' + data.drives + ' test drives' +
      (results.some(function (result) { return result.crashes > 0; }) ? ', without those that ended in a crash.' : '.'));
    html(controls, 'p', 'traffic-title', 'The road during the last ' + PAST_SECONDS / 60 + ' minutes');
    past = makePast(controls);
    box = html(controls, 'div', 'traffic-times');
    html(box, 'span', '', PAST_SECONDS / 60 + ' minutes ago');
    html(box, 'span', '', 'now');
    html(controls, 'p', 'traffic-note', 'From bottom to top: once around the road. An orange stripe is a jam; it goes down because a jam moves backwards. The white line is the white car. The bar below has the colour of its driver.');
    examplePage.reference(root, ['The road follows an experiment with 22 real cars: Sugiyama et al. (2008), ',
      ['Traffic jams without bottlenecks', 'https://doi.org/10.1088/1367-2630/10/3/033001'], '. The simple rule follows Stern et al. (2018), ',
      ['Dissipation of stop-and-go waves via control of autonomous vehicles', 'https://arxiv.org/abs/1705.01693'], '. The ordinary drivers follow Treiber, Hennecke and Helbing (2000), ',
      ['Congested traffic states', 'https://arxiv.org/abs/cond-mat/0002177'], '.']);
    restart();
    player.draw();
  }

  return { show: show };
}());
