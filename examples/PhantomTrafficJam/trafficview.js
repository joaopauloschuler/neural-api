// Shows cars on a ring road that jam without a cause: trafficView.show(element, data) is the only entry.
// data is what PhantomTrafficJam.lpr writes. The ring, its numbers and the drivers are those of that program.
var trafficView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var WHITE = 0, STEP_SECONDS = 0.1, CAR_LENGTH = 5;                      // car WHITE changes its driver; metres
  var WISH_SPEED = 30, HEADWAY = 1, MIN_GAP = 2, ACC = 1, BRAKE = 1.5, HARDEST_BRAKE = 8;
  var WHITE_ACC = 1, WHITE_BRAKE = 3, STOPPED = 0.1;
  var RULE_MEMORY = 15, RULE_CATCH_UP = 0.5, RULE_MIN_GAP = 3;
  var ORDINARY = 0, NETWORK = 1, RULE = 2, TAGS = ['driver', 'network', 'rule'];
  var PAST_SECONDS = 300, PAST_ROWS = 100, STRIP_ROWS = 8;                // the picture of the past: 1 column is 1 second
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
    var radius = length / (2 * Math.PI), big, standing, tag, tagText, all = [], i;
    var picture = svg(parent, 'svg', { 'class': 'traffic-ring', viewBox: '-54 -48 108 96', role: 'img', 'aria-label': 'Cars on a ring road, seen from above' });
    drawPlace(picture, radius);
    big = svg(picture, 'text', { 'class': 'big', y: 1 });
    svg(picture, 'text', { 'class': 'unit', y: 8 }).textContent = 'km/h';
    svg(picture, 'text', { y: 14 }).textContent = 'average of all cars';
    standing = svg(picture, 'text', { y: -18 });
    for (i = 0; i < cars; i++) all.push(makeCar(picture, i === WHITE));
    tag = svg(picture, 'g', { 'class': 'tag' });
    svg(tag, 'rect', { x: -11, y: -3.2, width: 22, height: 6.4, rx: 3.2 });
    tagText = svg(tag, 'text', { y: 1.5 });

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
      setText(tagText, ring.isCrashed ? 'crash!' : TAGS[ring.driver]);
      setText(big, Math.round(ring.meanSpeed() * 3.6));
      setText(standing, ring.standing() === 1 ? '1 car stands still' : ring.standing() + ' cars stand still');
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
    var box = html(parent, 'div', 'traffic-choice'), buttons, rules = [
      'Follows the car ahead, like everybody else.',
      data.weights + ' numbers, found by trial and error.',
      'Written by hand: keep to your own average speed.'];
    buttons = examplePage.buttons(box, 'Driver of the white car', ['', '', ''], choose);
    ['Ordinary driver', 'Neural network', 'Simple rule'].forEach(function (name, driver) {
      var button = buttons[driver], words, result = data.results[driver];
      button.classList.add('driver-' + driver);
      html(button, 'i');
      words = html(button, 'span');
      html(words, 'b', '', name);
      html(words, 'small', '', rules[driver] + (result.crashes > 0 ? ' Crashed in ' + result.crashes + ' of ' + data.drives + ' test drives.' : ''));
      html(button, 'strong', '', result.crashes < data.drives ? result.speed.toFixed(1) + ' km/h' : 'crashed');
    });
    return buttons;
  }

  function noteText(data) {
    var network = data.results[NETWORK], rule = data.results[RULE], hasCrash = data.results.some(function (result) { return result.crashes > 0; });
    function beats(one, other) { return one.speed > other.speed && one.crashes <= other.crashes; }
    return 'km/h: average of all cars in ' + data.drives + ' test drives' + (hasCrash ? ', without those that ended in a crash. ' : '. ') +
      (beats(rule, network) ? 'The simple rule beat the network: nobody needs a network for this.' :
        beats(network, rule) ? 'In this test the network beat the simple rule.' : '');
  }

  // seen: since when the present driver drives, whether there was a jam before him, and whether he is the first one.
  function lessonText(ring, seen, data) {
    var since = ring.seconds - seen.since, calm = ring.seconds - Math.max(ring.lastStop, seen.since), result = data.results[ring.driver];
    if (ring.isCrashed) return 'Crash! Press Play again, or choose a driver, to start once more.';
    if (ring.driver === ORDINARY) {
      if (ring.seconds - ring.lastStop < 20) {
        return seen.isFirst ? 'A jam without a cause: no obstacle, no accident, only tiny differences between the drivers. Now give the white car to another driver.' :
          'Cars stand still, and an ordinary driver sits in the white car.';
      }
      return seen.isFirst ? 'No obstacle, no traffic light. Everybody just follows the car ahead. Wait for it.' :
        'An ordinary driver again. ' + (data.results[NETWORK].crashes === data.drives ? '' : 'In the test the jam came back in ' +
          data.results[NETWORK].back + ' of ' + (data.drives - data.results[NETWORK].crashes) + ' drives after the network.');
    }
    if (calm >= 60) return seen.wasJam ? 'No car has stopped for a minute. A jam needs no cause, and one calm driver can dissolve it.' : 'No car has stopped for a minute with this driver in the white car.';
    if (since > 200) return 'Cars still stop now and then. In the test that happened in ' + result.withStops + ' of ' + data.drives + ' drives with this driver.';
    return ring.driver === NETWORK ? 'The network was trained to make all cars faster, not only its own. Watch the white car and the average speed.' :
      'The simple rule does not chase the car ahead: it holds the average speed of its last ' + RULE_MEMORY + ' seconds. Watch the average speed.';
  }

  function show(root, data) {
    var network = exampleNet.load(data.net), ring, waiting, seen, player, road, past, choice, lesson, left, right;

    function restart() {
      ring = makeRing(data.ring, network);
      waiting = 0;
      seen = { since: 0, wasJam: false, isFirst: true };
      past.clear();
      past.add(ring);
    }
    function choose(driver) {
      if (ring.isCrashed) restart();
      if (driver !== ring.driver) {
        seen = { since: ring.seconds, wasJam: ring.seconds - ring.lastStop < 20, isFirst: false };
        ring.setDriver(driver);
      }
      player.draw();
    }
    function advance(seconds) {
      for (waiting += seconds; waiting >= STEP_SECONDS && !ring.isCrashed; waiting -= STEP_SECONDS) {
        ring.step();
        if (Math.floor(ring.seconds + 1e-6) > Math.floor(ring.seconds - STEP_SECONDS + 1e-6)) past.add(ring);
      }
    }
    function draw() {
      road(ring, ring.isCrashed ? 1 : waiting / STEP_SECONDS);
      examplePage.press(choice, ring.driver);
      setText(lesson, lessonText(ring, seen, data));
    }

    examplePage.heading(root, 'A traffic jam without a cause',
      data.ring.places.length + ' cars drive in a circle. Nothing blocks the road, and still they jam. Can one single driver change that?');
    player = examplePage.endlessPlayer(root, { speeds: [1, 10, 30], speed: 10, advance: advance, draw: draw, restart: restart,
      isOver: function () { return ring.isCrashed; } });
    left = examplePage.panel(player.panels, 'var(--green)', 'The road', 'Orange cars stand, green cars drive. The white car gets the driver that you choose.');
    road = makeRoad(left, data.ring.length, data.ring.places.length);
    lesson = examplePage.lesson(left);
    right = examplePage.panel(player.panels, 'var(--blue)', 'Who drives the white car?', 'Only this one car changes. All others stay ordinary drivers.');
    choice = makeChoice(right, data, choose);
    html(right, 'p', 'traffic-note', noteText(data));
    html(right, 'p', 'traffic-title', 'The road during the last ' + PAST_SECONDS / 60 + ' minutes');
    past = makePast(right);
    left = html(right, 'div', 'traffic-times');
    html(left, 'span', '', PAST_SECONDS / 60 + ' minutes ago');
    html(left, 'span', '', 'now');
    html(right, 'p', 'traffic-note', 'Cars drive upwards here. A jam is an orange stripe that goes down: it moves backwards. The white line is the white car, and the bar below shows who drove the white car.');
    examplePage.reference(root, ['The road follows an experiment with 22 real cars: Sugiyama et al. (2008), ',
      ['Traffic jams without bottlenecks', 'https://doi.org/10.1088/1367-2630/10/3/033001'], '. The simple rule follows Stern et al. (2018), ',
      ['Dissipation of stop-and-go waves via control of autonomous vehicles', 'https://arxiv.org/abs/1705.01693'], '. The ordinary drivers follow Treiber, Hennecke and Helbing (2000), ',
      ['Congested traffic states', 'https://arxiv.org/abs/cond-mat/0002177'], '.']);
    restart();
    player.draw();
  }

  return { show: show };
}());
