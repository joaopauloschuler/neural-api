// Shows a camera that chooses its street and learns from its own log: cameraView.show(element, data) is the only entry.
// data is what CameraFeedbackLoop.lpr writes. makeWorld, makeNetwork and makeTown follow its MakeWorld, Guess, Learn and Live.
var cameraView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var INPUTS = 10, RAINY = 9;                                      // left, right, seven weekdays, rain

  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }

  // ---- the town and the network

  // Weather, coins and raccoons of every night. isWander: a coin decides where the camera goes.
  function makeWorld(data, random) {
    var nights = [], n, chance, night;
    for (n = 0; n < data.nights; n++) {
      night = { isRainy: random() < data.rain, isWander: random() < data.lookaround, coin: random() < 0.5 ? 0 : 1 };
      chance = night.isRainy ? data.wet : data.dry;
      night.came = [random() < chance, random() < chance];
      nights.push(night);
    }
    return nights;
  }

  // One hidden layer, trained with Adam. The first ten values of weights belong to one hidden neuron, then its bias.
  function makeNetwork(data, layers) {
    var units = layers[0].outputs, split = units * (INPUTS + 1), hidden = new Float64Array(units), weights = [], change, mean, spread, b1 = 1, b2 = 1;
    layers.forEach(function (layer) { weights.push.apply(weights, examplePage.singles(layer.weights)); });
    change = new Float64Array(weights.length);
    mean = new Float64Array(weights.length);
    spread = new Float64Array(weights.length);

    function active(street, night, isRainy) { return isRainy ? [street, 2 + night % 7, RAINY, INPUTS] : [street, 2 + night % 7, INPUTS]; }
    function compute(inputs) {
      var sum = weights[split + units], n, i, inner;
      for (n = 0; n < units; n++) {
        for (inner = 0, i = 0; i < inputs.length; i++) inner += weights[n * (INPUTS + 1) + inputs[i]];
        hidden[n] = Math.tanh(inner);
        sum += weights[split + n] * hidden[n];
      }
      return sum;
    }
    return {
      guess: function (street, night, isRainy) { return compute(active(street, night, isRainy)); },
      // One pass over the whole log.
      learn: function (log) {
        change.fill(0);
        log.forEach(function (line) {
          var inputs = active(line.street, line.night, line.isRainy), push = data.rate * (line.isCaught - compute(inputs)) / log.length, n, i, back;
          for (n = 0; n < units; n++) {
            back = push * weights[split + n] * (1 - hidden[n] * hidden[n]);
            for (i = 0; i < inputs.length; i++) change[n * (INPUTS + 1) + inputs[i]] += back;
            change[split + n] += push * hidden[n];
          }
          change[split + units] += push;
        });
        b1 *= 0.9;
        b2 *= 0.999;
        change.forEach(function (value, i) {
          mean[i] = 0.9 * mean[i] + 0.1 * value;
          spread[i] = 0.999 * spread[i] + 0.001 * value * value;
          weights[i] += data.rate * mean[i] / (1 - b1) / (Math.sqrt(spread[i] / (1 - b2)) + 1e-8);
        });
      }
    };
  }

  // A town with the log that calls a street empty when nobody looked there. history has the finished nights.
  function makeTown(data, network, world) {
    var town = { history: [], log: [], isCorrected: false, looks: [0, 0], caught: [0, 0], came: [0, 0], unseen: [0, 0], tonight: null };

    // Decides where the camera goes tonight. The visitor may send it to the street wish, 0 or 1.
    town.start = function (wish) {
      var n = town.history.length, night = world[n], guesses = [0, 1].map(function (street) { return network.guess(street, n, night.isRainy); });
      var isCoin = wish === undefined && (town.caught[0] + town.caught[1] === 0 || night.isWander || guesses[0] === guesses[1]);
      var side = wish !== undefined ? wish : isCoin ? night.coin : guesses[1] > guesses[0] ? 1 : 0;
      town.tonight = { isRainy: night.isRainy, came: night.came, guesses: guesses, isCoin: isCoin, isWish: wish !== undefined, isHonest: town.isCorrected, side: side, isCaught: night.came[side] };
    };
    // The end of the night: a line in the log, and the lesson.
    town.finish = function () {
      var night = town.tonight, n = town.history.length, side = night.side, i;
      function note(street, isCaught, isTrue) { town.log.push({ street: street, night: n, isRainy: night.isRainy, isCaught: isCaught ? 1 : 0, isTrue: isTrue }); }
      town.looks[side]++;
      if (night.isCaught) town.caught[side]++;
      if (night.came[1 - side]) town.unseen[1 - side]++;
      night.came.forEach(function (isThere, street) { if (isThere) town.came[street]++; });
      note(side, night.isCaught, true);
      if (!night.isHonest) note(1 - side, false, false);
      town.history.push(night);
      for (i = 0; i < data.lessons; i++) network.learn(town.log);
    };
    // Takes out the lines about streets that nobody watched.
    town.correct = function () {
      town.isCorrected = true;
      town.log = town.log.filter(function (line) { return line.isTrue; });
    };
    town.readAgain = function () { network.learn(town.log); };
    // What the network expects on a dry night, on average over the weekdays.
    town.hope = function (street) {
      var sum = 0, day;
      for (day = 0; day < 7; day++) sum += network.guess(street, day, false) / 7;
      return sum;
    };
    return town;
  }

  // ---- the picture

  var DARK = '#26303c', FUR = '#8d97a3', PALE = '#e9edf0', ORANGE = '#ff8a3d', NAVY = '#0c1730', YELLOW = '#ffe08a';
  var WIDTH = 760, HEIGHT = 540, MIDDLE = 380, STREETS = [186, 574], RIM = 322, GROUND = 412, LAMP = 196;      // the middles of the streets, and heights
  var COLUMNS = 25, CELL = 14, ROW = 22;                                                                       // the log
  var HAT = 8, PARTY = 18, FLASHES = 1;                                 // feasts until the hat and the lights; seconds of a night below which nothing flashes

  function move(e, x, y, more) { e.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')' + (more || '')); }
  function fade(e, opacity) { e.setAttribute('opacity', limit(opacity, 0, 1).toFixed(3)); }
  function reveal(e, isVisible) { e.setAttribute('visibility', isVisible ? 'visible' : 'hidden'); }
  function path(parent, d, fill, attributes) { return svg(parent, 'path', Object.assign({ d: d, fill: fill }, attributes)); }
  function line(parent, d, colour, width) { return path(parent, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
  function box(parent, x, y, width, height, fill, round) { return svg(parent, 'rect', { x: x, y: y, width: width, height: height, fill: fill, rx: round || 0 }); }
  function oval(parent, x, y, rx, ry, fill) { return svg(parent, 'ellipse', { cx: x, cy: y, rx: rx, ry: ry, fill: fill }); }
  function words(parent, x, y, className, text) {
    var e = svg(parent, 'text', { x: x, y: y, 'text-anchor': 'middle', 'class': className || '' });
    setText(e, text || '');
    return e;
  }

  // A house with a shop. x = 0 is the middle of the street.
  function makeHouse(parent, look) {
    var n, x;
    box(parent, -186, 74, 372, 270, look.wall);
    path(parent, 'M-186 78V62H-150V48H-112V62H186V78Z', look.edge);
    for (n = 0; n < 26; n++) box(parent, -180 + n * 83 % 350, 92 + n * 47 % 240, 20, 7, look.edge, 2).setAttribute('opacity', 0.5);
    box(parent, -168, 200, 336, 134, look.edge, 4);
    [-160, 74].forEach(function (left) {
      box(parent, left, 208, 86, 92, '#ffd98a', 3);
      path(parent, 'M' + (left + 43) + ' 208V300M' + left + ' 250H' + (left + 86), 'none', { stroke: look.edge, 'stroke-width': 5 });
    });
    for (n = 0; n < 12; n++) {
      x = -174 + n * 29;
      path(parent, 'M' + x + ' 180H' + (x + 29) + 'V206Q' + (x + 14.5) + ' 222 ' + x + ' 206Z', n % 2 ? '#f5f0e4' : look.awning);
    }
    box(parent, -78, 146, 156, 36, look.awning, 6);
    words(parent, 0, 173, 'camera-shop', look.shop);
  }

  // The things that a feast leaves on the pavement, in the order in which they come.
  function makeLitter(parent, isFish) {
    var places = [[-92, 424], [88, 426], [-128, 408], [122, 410], [-60, 430], [58, 431], [-160, 426], [156, 427], [-106, 396], [100, 397]];
    var items = places.map(function (at, n) {
      var item = svg(parent, 'g', {});
      if (n % 3 === 0) {
        if (isFish) { line(item, 'M-14 0H10M-8 -5V5M-2 -6V6M4 -5V5', '#f3f0e6', 3); path(item, 'M10 -7L22 0L10 7ZM-14 0L-22 -6V6Z', '#f3f0e6'); }
        else { path(item, 'M-15 5Q0 -14 16 5Q0 0 -15 5Z', '#d9964a'); path(item, 'M-9 3L-2 -3L5 3Z', '#f6d27a'); }
      } else if (n % 3 === 1) path(item, 'M0 -9Q4 0 17 5Q4 7 0 1Q-5 8 -17 5Q-4 0 -3 -9Z', '#ffd23f');
      else { box(item, -12, -6, 22, 11, '#d94f4f', 3); oval(item, 10, -0.5, 3.5, 5.5, '#dfe5ea'); }
      move(item, at[0], at[1], ' rotate(' + (n * 47 % 40 - 20) + ')');
      return item;
    });
    return function (feasts) { items.forEach(function (item, n) { reveal(item, feasts > 1 + n * 3); }); };
  }

  // Coloured lights over the pavement: the party of a street that nobody watches.
  function makeLights(parent) {
    var all = svg(parent, 'g', {}), bulbs = [], n, x, y;
    line(all, 'M-184 222Q-92 268 0 226Q92 268 184 222', '#1c2430', 2.5);
    for (n = 0; n < 13; n++) {
      x = -168 + n * 28;
      y = 226 + 21 * Math.abs(Math.sin(Math.PI * x / 184)) + 6;
      oval(all, x, y, 13, 13, ['#ff7b9c', '#ffd23f', '#7fe0c0', '#8fc4ff'][n % 4]).setAttribute('opacity', 0.22);
      bulbs.push(oval(all, x, y, 6.5, 8, ['#ff7b9c', '#ffd23f', '#7fe0c0', '#8fc4ff'][n % 4]));
    }
    return function (isParty, clock) {
      reveal(all, isParty);
      bulbs.forEach(function (bulb, n) { fade(bulb, 0.75 + 0.25 * Math.sin(clock * 2 + n * 1.7)); });
    };
  }

  // The head, the arms and the belly of a raccoon in a bin. The rim of the bin is at 0, 0.
  function makeRaccoon(parent, id, isFish) {
    var hole = svg(svg(parent, 'defs', {}), 'clipPath', { id: id }), all, body, tail, head, arms, hands, eyes, pupils, shut, food, hat, umbrella, mouth, zs;
    box(hole, -186, -260, 372, 266, '#fff');
    all = svg(svg(parent, 'g', { 'clip-path': 'url(#' + id + ')' }), 'g', {});
    umbrella = svg(all, 'g', {});
    line(umbrella, 'M50 -6V-128', '#7a5031', 5);
    path(umbrella, 'M-62 -112Q-48 -166 6 -168Q62 -164 74 -112Q58 -122 40 -112Q22 -122 6 -112Q-10 -122 -28 -112Q-46 -122 -62 -112Z', '#e2574c');
    path(umbrella, 'M-28 -112Q-20 -158 6 -168Q30 -158 40 -112Q22 -122 6 -112Q-10 -122 -28 -112Z', '#f5f0e4');
    tail = svg(all, 'g', {});
    line(tail, 'M34 8Q92 14 96 -26Q98 -52 82 -66', FUR, 27);
    path(tail, 'M34 8Q92 14 96 -26Q98 -52 82 -66', 'none', { stroke: DARK, 'stroke-width': 27, 'stroke-dasharray': '13 14', 'stroke-dashoffset': -14 });
    body = svg(all, 'g', {});
    path(body, 'M-40 60Q-54 -36 0 -42Q54 -36 40 60Z', FUR);
    path(body, 'M-25 60Q-34 -16 0 -20Q34 -16 25 60Z', PALE);
    head = svg(all, 'g', {});
    [-1, 1].forEach(function (side) {
      var ear = svg(head, 'g', { transform: 'scale(' + side + ' 1)' });
      path(ear, 'M16 -26Q22 -52 40 -46Q50 -34 40 -10Z', FUR);
      path(ear, 'M24 -26Q28 -42 38 -39Q42 -30 36 -16Z', DARK);
    });
    path(head, 'M0 -34C30 -36 44 -18 58 6C44 14 36 30 0 30C-36 30 -44 14 -58 6C-44 -18 -30 -36 0 -34Z', FUR);
    path(head, 'M-50 2C-38 -22 -16 -20 0 -8C16 -20 38 -22 50 2C38 6 34 20 0 28C-34 20 -38 6 -50 2Z', PALE);
    path(head, 'M-46 6C-38 -14 -16 -14 -7 -1Q-8 14 -20 17Q-36 17 -46 6ZM46 6C38 -14 16 -14 7 -1Q8 14 20 17Q36 17 46 6Z', DARK);
    path(head, 'M-5 -32H5L3 2H-3Z', DARK, { opacity: 0.65 });
    oval(head, 0, 15, 15, 12, '#fff');
    oval(head, 0, 8, 6.5, 4.8, DARK);
    mouth = oval(head, 0, 20, 5, 3, '#a8434a');
    eyes = svg(head, 'g', {});
    pupils = [-21, 21].map(function (x) { oval(eyes, x, 1, 9.5, 10, '#fff'); return oval(eyes, x, 1, 5.5, 6.5, DARK); });
    shut = line(head, 'M-29 1Q-21 9 -13 1M13 1Q21 9 29 1', '#fff', 3.2);
    hat = svg(head, 'g', {});
    path(hat, 'M-17 -30L4 -76L20 -32Q2 -24 -17 -30Z', '#ff7b9c');
    path(hat, 'M-11 -43L-6 -54L13 -48L16 -40Z', '#fff');
    oval(hat, 4, -77, 7, 7, '#ffd23f');
    food = svg(all, 'g', {});
    if (isFish) {
      path(food, 'M-26 0Q-6 -18 18 0L30 -11V11L18 0Q-6 18 -26 0Z', '#6fb7d8');
      oval(food, -15, -2, 2.4, 2.6, DARK);
    } else {
      path(food, 'M-22 -12Q0 -22 22 -12L1 26Z', '#ffd36b');
      path(food, 'M-24 -10Q0 -24 24 -10L22 -17Q0 -30 -22 -17Z', '#c9803c');
      [[-7, -6], [8, -7], [1, 6]].forEach(function (at) { oval(food, at[0], at[1], 4.4, 4.4, '#d94f3f'); });
    }
    arms = line(all, '', FUR, 14);
    hands = [0, 1].map(function () { return oval(all, 0, 0, 9, 9, DARK); });
    zs = words(all, 62, -96, 'camera-zz');

    // presence: 0 in the bin to 1 out of it. scare: 0 calm to 1 in the light with the hands up.
    return function (view) {
      var chew = view.isAsleep ? 0 : Math.sin(view.clock * 9), raise = view.scare, wide = 1 + 0.36 * limit(view.feasts / 45, 0, 1), left, right;
      reveal(all, view.presence > 0.02);
      move(all, 0, 142 * (1 - view.presence));
      body.setAttribute('transform', 'scale(' + wide.toFixed(3) + ' 1)');
      move(head, 0, -66 + (1 - raise) * 1.6 * chew, ' rotate(' + (view.isAsleep ? 9 : (1 - raise) * 4 * Math.sin(view.clock * 2.3)).toFixed(2) + ')');
      tail.setAttribute('transform', 'rotate(' + (7 * Math.sin(view.clock * 2.6)).toFixed(2) + ' 34 8)');
      left = [-18 - 40 * raise, -26 - 66 * raise + 2 * chew * (1 - raise)];
      right = view.isRainy ? [50, -12] : [18 + 40 * raise, left[1]];
      if (view.isAsleep) { left = [-30, -2]; right = [30, -2]; }
      arms.setAttribute('d', 'M' + (-36 * wide) + ' -12Q' + (-52 - 6 * raise) + ' ' + (-6 - 26 * raise) + ' ' + left.join(' ') + 'M' + (36 * wide) + ' -12Q' + (52 + 6 * raise) + ' ' + (-6 - 26 * raise) + ' ' + right.join(' '));
      hands.forEach(function (hand, n) { move(hand, (n ? right : left)[0], (n ? right : left)[1]); });
      reveal(food, !view.isAsleep && view.presence > 0.02);
      move(food, left[0] * (0.1 + 0.9 * raise), left[1] - 8 + 3 * chew * (1 - raise), ' rotate(' + (-20 * raise).toFixed(1) + ')');
      reveal(eyes, !view.isAsleep && view.presence > 0.02);
      reveal(shut, view.isAsleep);
      pupils.forEach(function (pupil) { pupil.setAttribute('cy', 1 + 3 * (1 - raise)); pupil.setAttribute('rx', 5.5 - 2.6 * raise); pupil.setAttribute('ry', 6.5 - 3 * raise); });
      mouth.setAttribute('ry', (raise > 0.5 ? 5 : view.isAsleep ? 1.5 : 2.6 + 2 * chew).toFixed(1));
      reveal(hat, view.feasts >= HAT && view.presence > 0.02);
      reveal(umbrella, view.isRainy && view.presence > 0.02);
      reveal(zs, view.isAsleep);
      setText(zs, 'zzz'.slice(0, 1 + Math.floor(view.clock * 1.3) % 3));
    };
  }

  // Draws the street and returns the function that draws what stands in front of the light. That one returns the function that shows a moment.
  function makeStreet(parent, street, look) {
    var all = svg(parent, 'g', { transform: 'translate(' + STREETS[street] + ' 0)' }), dark, lights, litter, holder, raccoon, bin, lid, call, title, number, came;
    makeHouse(all, look);
    box(all, -186, 334, 372, 102, '#8d8a96');
    path(all, 'M-186 334H186V342H-186ZM-120 342L-140 436M-40 342L-46 436M40 342L46 436M120 342L140 436', '#a9a6b1', { stroke: '#7b7885', 'stroke-width': 2 });
    dark = box(all, -186, 0, 372, 436, NAVY);
    return function () {
      var front = svg(parent, 'g', { transform: 'translate(' + STREETS[street] + ' 0)' });
      lights = makeLights(front);
      oval(front, 0, GROUND + 3, 74, 9, NAVY).setAttribute('opacity', 0.4);
      holder = svg(front, 'g', {});
      oval(holder, 0, 0, 58, 9, '#1f2a33');
      raccoon = makeRaccoon(holder, 'camera-bin-' + street, street === 1);
      bin = svg(holder, 'g', {});
      path(bin, 'M-58 0Q0 16 58 0L49 88Q0 98 -49 88Z', '#5d7f78');
      path(bin, 'M-36 9L-32 90M-12 12L-11 93M12 12L11 93M36 9L32 90', 'none', { stroke: '#4b6a64', 'stroke-width': 5 });
      line(bin, 'M-58 0Q0 16 58 0', '#7ea39b', 6);
      lid = svg(holder, 'g', {});
      path(lid, 'M-62 4Q-54 -14 0 -15Q54 -14 62 4Q0 18 -62 4Z', '#7ea39b');
      line(lid, 'M-14 -15Q0 -27 14 -15', '#5d7f78', 6);
      litter = makeLitter(front, street === 1);
      call = svg(front, 'g', {});
      path(call, 'M-70 -20Q-70 -34 -56 -34H56Q70 -34 70 -20V4Q70 18 56 18H-34L-46 34L-50 18H-56Q-70 18 -70 4Z', ORANGE);
      words(call, 0, 2, 'camera-call', 'Caught!');
      box(front, -122, 8, 244, 90, '#101820', 10);
      box(front, -118, 12, 236, 82, '#f7f3e6', 8);
      title = words(front, 0, 36, 'camera-small');
      number = words(front, 0, 83, 'camera-guess');
      box(front, -98, 102, 196, 34, '#101820', 8);
      came = words(front, 0, 127, 'camera-came');
      return function (view, seen) {
        var isFast = view.nightSeconds < FLASHES, shake = isFast ? 0 : seen.presence > 0.03 && seen.presence < 0.97 ? 5 : seen.presence > 0.5 && !seen.isAsleep ? 1.2 : 0;
        fade(dark, 0.6 * (1 - seen.light) * (1 - view.dawn));
        lights(seen.feasts >= PARTY, view.clock);
        litter(seen.feasts);
        move(holder, 0, RIM, ' rotate(' + (shake * Math.sin(view.clock * 34)).toFixed(2) + ' 0 90)');
        move(lid, -112 * seen.presence, 52 * seen.presence, ' rotate(' + (-74 * seen.presence).toFixed(1) + ')');
        raccoon({ clock: view.clock, presence: seen.presence, scare: seen.scare, feasts: seen.feasts, isRainy: view.isRainy, isAsleep: seen.isAsleep });
        reveal(call, seen.scare > 0.6 && !isFast);
        move(call, street ? 108 : -108, 236);
        setText(title, view.isNight ? 'Network expects' : 'On a dry night');
        setText(number, Math.round(100 * limit(seen.guess, 0, 1)) + ' %');
        setText(came, 'Raccoons: ' + seen.came);
      };
    };
  }

  function makeLog(parent, nights) {
    var pages = STREETS.map(function (middle) {
      var page = svg(parent, 'g', { transform: 'translate(' + (middle - COLUMNS * CELL / 2) + ' 446)' }), cells = [], n;
      box(page, -7, -6, COLUMNS * CELL + 14, ROW * Math.ceil(nights / COLUMNS) + 8, '#f7f3e6', 5);
      for (n = 0; n < nights; n++) {
        cells.push(path(page, '', 'none', { 'stroke-width': 2.6, 'stroke-linecap': 'round', transform: 'translate(' + (n % COLUMNS + 0.5) * CELL + ' ' + (Math.floor(n / COLUMNS) + 0.45) * ROW + ')' }));
      }
      return cells;
    });
    // cleaned: of so many nights the wrong lines are out of the log.
    return function (history, cleaned) {
      pages.forEach(function (cells, street) {
        cells.forEach(function (cell, n) {
          var night = history[n], mark = 'empty';
          if (night) mark = night.side === street ? (night.isCaught ? 'caught' : 'nothing') : night.isHonest || n < cleaned ? 'unknown' : 'wrong';
          drawMark(cell, mark);
        });
      });
    };
  }
  function drawMark(cell, mark) {
    if (cell.getAttribute('data-mark') === mark) return;
    cell.setAttribute('data-mark', mark);
    cell.setAttribute('d', mark === 'empty' ? '' : mark === 'unknown' ? 'M-3 0H3' : 'M-4.6 0A4.6 4.6 0 1 0 4.6 0A4.6 4.6 0 1 0 -4.6 0Z' + (mark === 'wrong' ? 'M-4 0H4' : ''));
    cell.setAttribute('fill', mark === 'caught' ? '#e76624' : 'none');
    cell.setAttribute('stroke', { caught: '#e76624', nothing: '#3b4754', wrong: '#d8476a', unknown: '#a9a390' }[mark] || 'none');
  }

  function makeScene(parent, nights) {
    var picture = svg(parent, 'svg', { viewBox: [0, 0, WIDTH, HEIGHT].join(' '), role: 'img', 'class': 'camera-scene', 'aria-label': 'Two streets at night, a raccoon in the bin of each, and one camera on a pole between them' });
    var fronts, beam, pool, dawn, moon, rain, head, coin, night, log, n, d = '';
    box(picture, 0, 0, WIDTH, HEIGHT, '#1b2747');
    moon = oval(picture, 380, 40, 26, 26, '#f3ecc8');
    dawn = box(picture, 0, 0, WIDTH, 440, '#ffc98a');
    fronts = [{ wall: '#a8644c', edge: '#7c4636', awning: '#c9453a', shop: 'PIZZA' }, { wall: '#5e7f9e', edge: '#42607c', awning: '#2f7f97', shop: 'FISH' }].map(function (look, street) { return makeStreet(picture, street, look); });
    beam = path(picture, '', YELLOW, { opacity: 0.42 });
    pool = oval(picture, 0, GROUND, 150, 22, YELLOW);
    pool.setAttribute('opacity', 0.35);
    line(picture, 'M380 430V' + LAMP, '#2a323d', 12);
    path(picture, 'M352 436L366 418H394L408 436Z', '#2a323d');
    for (n = 0; n < 90; n++) d += 'M' + (n * 173 % 780) + ' ' + (n * 97 % 430 - 430) + 'l-4 18m4 -18m0 430l-4 18';
    rain = line(picture, d, '#a9cdf5', 2);
    box(picture, 0, 436, WIDTH, HEIGHT - 436, '#3d3a47');
    fronts = fronts.map(function (makeFront) { return makeFront(); });
    head = svg(picture, 'g', {});
    box(head, -30, -19, 62, 38, '#e8ecef', 10);
    box(head, -38, -10, 12, 20, '#a5afb8', 4);
    box(head, 26, -15, 14, 30, '#59646f', 5);
    oval(head, 40, 0, 5, 12, '#fff7cf');
    oval(head, 8, -1, 11, 11, '#fff');
    oval(head, 12, -1, 5.5, 6, DARK);
    oval(head, -20, -10, 3.4, 3.4, '#ff4d4d');
    coin = svg(picture, 'g', {});
    oval(coin, 0, 0, 19, 19, '#c98d1c');
    oval(coin, 0, 0, 15, 15, '#ffd23f');
    words(coin, 0, 9, 'camera-coin', '?');
    box(picture, 330, 10, 100, 76, '#101820', 10);
    words(picture, 380, 34, 'camera-day', 'Night');
    night = words(picture, 380, 74, 'camera-night');
    log = makeLog(picture, nights);
    return function (view) {
      var x = MIDDLE + 194 * view.aim, angle = Math.atan2(GROUND - LAMP - 60, 194 * Math.abs(view.aim)) * 180 / Math.PI;
      fade(dawn, view.dawn);
      fade(moon, 1 - view.dawn);
      beam.setAttribute('d', 'M' + (MIDDLE + 30 * view.aim) + ' ' + (LAMP - 6) + 'L' + (x - 150) + ' ' + GROUND + 'A150 22 0 0 0 ' + (x + 150) + ' ' + GROUND + 'Z');
      fade(beam, 0.42 * (1 - view.dawn));
      fade(pool, 0.35 * (1 - view.dawn));
      pool.setAttribute('cx', x);
      reveal(rain, view.isRainy);
      move(rain, 0, view.clock * 520 % 430);
      move(head, MIDDLE, LAMP, ' scale(' + (view.aim < 0 ? -1 : 1) + ' 1) rotate(' + (angle * 0.75).toFixed(1) + ')');
      reveal(coin, view.isCoin);
      move(coin, MIDDLE, 128 - 7 * Math.abs(Math.sin(view.clock * 5)), view.nightSeconds < FLASHES ? '' : ' scale(' + (0.15 + 0.85 * Math.abs(Math.cos(view.clock * 5))).toFixed(2) + ' 1)');
      setText(night, view.night);
      fronts.forEach(function (show, street) { show(view, view.streets[street]); });
      log(view.history, view.cleaned);
    };
  }

  // ---- the page

  var SIDES = ['left', 'right'], SLOW = 3.4, FAST = 0.45, READINGS = 50, READING = 3, DAWN = 1.5;       // seconds

  function percent(share) { return Math.round(100 * limit(share, 0, 1)) + '\xa0%'; }
  function plural(count, word) { return count + ' ' + word + (count === 1 ? '' : 's'); }

  // One camera of the program: what its network expects in the end, against the truth.
  function addCamera(parent, data, title, camera) {
    html(parent, 'h3', 'camera-log', title);
    [['In the street it watched more', camera.watched], ['In the other street', camera.other]].forEach(function (row) {
      var bar = html(parent, 'div', 'camera-bar'), track;
      html(bar, 'span', '', row[0]);
      html(bar, 'strong', '', percent(row[1]));
      track = html(bar, 'i');
      html(track, 'i').style.width = percent(row[1]).replace('\xa0', '');
      html(track, 'u').style.left = 100 * data.dry + '%';
    });
  }

  function show(root, data) {
    var town, phase, part, calm, nightSeconds, wasSent, cleaned, readings, clock = 0, towns = 0, records = [], shown, scene, send, correct, number, status, yours, player, left, right, row;

    // Every town of the page starts with an untrained network, one of those that the program wrote.
    function begin() {
      town = makeTown(data, makeNetwork(data, data.newborns[towns++ % data.newborns.length]), makeWorld(data, Math.random));
      calm = 0;
      cleaned = 0;
      wasSent = false;
      shown = { aim: 0, dawn: 0, presence: [0, 0], scare: [0, 0], light: [0, 0] };
      records.unshift('');
      records.length = Math.min(3, records.length);
      startNight();
    }
    function startNight(wish) {
      if (town.history.length === data.nights) { finishTown(); return; }
      phase = 'night';
      part = 0;
      if (wish !== undefined) calm = 0;
      nightSeconds = Math.max(FAST, SLOW * Math.pow(0.8, calm++));
      if (town.history.length === data.nights - 1) nightSeconds = Math.max(nightSeconds, 1.5);
      town.start(wish);
    }
    function finishNight() {
      wasSent = town.tonight.isWish || wasSent && calm < 5;
      town.finish();
    }
    function finishTown() {
      phase = 'over';
      part = 0;
      records[0] = 'Left ' + percent(town.hope(0)) + ', right ' + percent(town.hope(1)) + (town.isCorrected ? ', with the log corrected' : '');
    }
    // The street that the camera has watched less, or the one that is dark now.
    function quietStreet() { return town.looks[0] === town.looks[1] ? 1 - town.tonight.side : town.looks[1] < town.looks[0] ? 1 : 0; }

    function sendCamera() {
      var street;
      if (phase === 'over') begin();
      else if (phase === 'reading' || town.tonight.isWish) return;
      else { street = quietStreet(); finishNight(); startNight(street); }
      player.play();
    }
    function correctLog() {
      if (town.isCorrected) return;
      if (phase === 'night') finishNight();
      town.correct();
      wasSent = false;
      phase = 'reading';
      part = 0;
      readings = 0;
      player.play();
    }

    function advance(seconds) {
      clock += seconds;
      if (phase === 'night') {
        part += seconds / nightSeconds;
        if (part >= 1) { finishNight(); startNight(); }
      } else if (phase === 'reading') {
        part += seconds / READING;
        while (readings < Math.min(1, part) * READINGS) { town.readAgain(); readings++; }
        cleaned = Math.ceil(Math.min(1, part) * town.history.length);
        if (part >= 1) { calm = 2; startNight(); }
      } else part += seconds;
      ease(seconds);
    }
    // Everything that moves slides to its new place.
    function ease(seconds) {
      var isNight = phase === 'night', isFast = nightSeconds < FLASHES, night = town.tonight, quick = seconds / Math.min(0.35, nightSeconds * 0.3);
      function slide(from, to, step) { return from + limit(to - from, -step, step); }
      shown.aim = slide(shown.aim, night.side ? 1 : -1, 2 * quick);
      shown.dawn = slide(shown.dawn, phase === 'over' ? 1 : 0, seconds / DAWN);
      [0, 1].forEach(function (street) {
        var isThere = isNight && night.came[street] && (isFast || part > 0.25 && part < 0.9);
        if (isAsleep(street)) isThere = true;
        shown.presence[street] = slide(shown.presence[street], isThere ? 1 : 0, quick);
        shown.light[street] = limit(1 - Math.abs(shown.aim - (street ? 1 : -1)), 0, 1);
        shown.scare[street] = slide(shown.scare[street], isNight && night.side === street && night.isCaught && shown.presence[street] > 0.85 ? 1 : 0, quick * 1.5);
      });
    }
    function isAsleep(street) { return phase === 'over' && street === quietStreet() && town.unseen[street] > 0; }

    function statusText() {
      var quiet = quietStreet(), last = town.history[town.history.length - 1], wrong = 0, looks = town.looks[quiet];
      town.log.forEach(function (one) { if (!one.isTrue && one.street === quiet) wrong++; });
      if (phase === 'over') return 'The camera looked there on ' + looks + ' of ' + data.nights + ' nights. For a dry night the network now expects a catch with a chance of ' + percent(town.hope(quiet)) + '. Really it is ' + percent(data.dry) + ', as in the other street.';
      if (phase === 'reading') return 'You cross out every “nothing” from a street that nobody watched. The network reads the log again, and again.';
      if (phase === 'night' && town.tonight.isWish) return 'Tonight you send the camera to the ' + SIDES[town.tonight.side] + ' street.' + (part > 0.5 ? town.tonight.isCaught ? ' Caught one!' : ' No raccoon came.' : '');
      if (wasSent && wrong) return 'The log now has ' + plural(looks, 'true line') + ' about it, and ' + wrong + ' that say “nothing caught” though nobody looked.';
      if (town.caught[0] + town.caught[1] === 0) return 'No catch yet, so a coin sends the camera.';
      if (town.isCorrected && !looks) return 'The log is honest now: it has nothing about this street. Send the camera there, and the network learns.';
      if (town.isCorrected) return 'The camera looked there on ' + looks + ' of ' + plural(town.history.length, 'night') + '. The log is honest now: only these count. Send it there more often, and the network learns more.';
      return 'The camera looked there on ' + looks + ' of ' + plural(town.history.length, 'night') + '. Each time nobody looked, the log says “nothing caught”.';
    }

    function draw() {
      var isOver = phase === 'over', isNight = phase === 'night', quiet = quietStreet(), night = town.tonight;
      setText(send, isOver ? 'Go to a new town' : 'Send the camera ' + SIDES[quiet]);
      send.setAttribute('aria-disabled', phase === 'reading' || isNight && night.isWish);
      setText(correct, town.isCorrected ? 'The log is corrected' : 'Correct the log');
      correct.setAttribute('aria-disabled', town.isCorrected);
      setText(number, town.unseen[quiet]);
      setText(status, (town.unseen[quiet] === 1 ? 'raccoon' : 'raccoons') + ' ate unseen in the ' + SIDES[quiet] + ' street. ' + statusText());
      setText(yours, records.filter(Boolean).join('. ') + (records.some(Boolean) ? '.' : 'None yet.'));
      scene({ clock: clock, night: Math.min(data.nights, town.history.length + (isNight ? 1 : 0)), nightSeconds: nightSeconds, aim: shown.aim, dawn: shown.dawn, isRainy: isNight && night.isRainy, isCoin: isNight && night.isCoin, isNight: isNight,
        history: town.history, cleaned: cleaned, streets: [0, 1].map(function (street) {
          return { presence: shown.presence[street], scare: shown.scare[street], light: shown.light[street], isAsleep: isAsleep(street), feasts: town.unseen[street], came: town.came[street],
            guess: isNight ? night.guesses[street] : town.hope(street) };
        }) });
    }

    examplePage.heading(root, 'The camera that proves itself right', 'Two streets have equally many raccoons, but there is only one camera. A small network sends it where it expects a catch, and learns from the log.');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw, isOver: function () { return phase === 'over' && part > DAWN; }, restart: begin });
    player.panels.classList.add('camera-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', 'Your town', 'The signs: how likely a catch is tonight, as the network sees it, and how many raccoons really came. Fewer come when it rains. Now and then a coin sends the camera.');
    scene = makeScene(left, data.nights);
    row = html(left, 'p', 'camera-legend', 'The log:');
    [['caught', 'caught'], ['nothing', 'nothing caught'], ['wrong', 'nobody looked, the log says “nothing”'], ['unknown', 'nobody looked']].forEach(function (mark) {
      var item = html(row, 'span'), icon = svg(item, 'svg', { viewBox: '-7 -7 14 14', 'aria-hidden': 'true' });
      drawMark(path(icon, '', 'none', { 'stroke-width': 2.6, 'stroke-linecap': 'round' }), mark[0]);
      item.append(mark[1]);
    });
    row = html(left, 'div', 'camera-acts');
    send = html(row, 'button', 'camera-act');
    send.onclick = sendCamera;
    correct = html(row, 'button', 'camera-act');
    correct.onclick = correctLog;
    row = html(left, 'div', 'camera-row');
    number = html(row, 'b');
    status = html(row, 'p');

    right = examplePage.panel(player.panels, 'var(--blue)', 'What do other cameras believe?', plural(data.towns, 'other town') + ', ' + data.nights + ' nights each. How likely is a catch on a dry night, as the network sees it? The white mark is the truth, ' + percent(data.dry) + ' in both streets.');
    addCamera(right, data, 'The log says “nothing” where nobody looked', data.cameras.blind);
    addCamera(right, data, 'The log has only what the camera saw, from the first night', data.cameras.honest);
    setText(examplePage.lesson(right), '“Nobody looked” is not “nothing there”. Mix them up in the log, and the camera proves itself right.');
    html(right, 'p', 'camera-note', 'One street got at least four of five catches in ' + (data.cameras.blind.left + data.cameras.blind.right) + ' of ' + data.towns + ' towns with the wrong log, and in ' + (data.cameras.honest.left + data.cameras.honest.right) +
      ' with the honest one. Which street is luck. It needs no network: with plain counting it was ' + (data.cameras.counter.left + data.cameras.counter.right) + '.');
    html(right, 'p', 'camera-note', 'And when one street really had twice as many raccoons? The camera began in the other, and spent most of the last ' + data.nights / 2 + ' nights there in ' + data.cameras.blind2.late + ' of ' + data.towns + ' towns. With the honest log it was ' + data.cameras.honest2.late + '.');
    html(right, 'h2', 'camera-yours', 'Your towns');
    html(right, 'p', 'camera-note', 'What the network expected after the last night, on a dry night:');
    yours = html(right, 'p', 'camera-note');
    examplePage.reference(root, ['The trap is known from software that sends police patrols: Lum and Isaac (2016), ', ['To predict and serve?', 'https://doi.org/10.1111/j.1740-9713.2016.00960.x'],
      ', and Ensign and others (2018), ', ['Runaway Feedback Loops in Predictive Policing', 'https://proceedings.mlr.press/v81/ensign18a.html'], '.']);
    begin();
    player.draw();
  }

  return { show: show };
}());
