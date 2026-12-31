// Shows a camera that chooses its street and learns from its own notebook: cameraView.show(element, data) is the only entry.
// data is what CameraFeedbackLoop.lpr writes. The log is the camera's notebook. makeWorld, makeNetwork and makeTown follow its MakeWorld, Guess, Learn and Live.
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
      // One pass over the whole notebook.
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

  // A town with the wrong notebook, until town.correct() corrects it. history has the finished nights.
  function makeTown(data, network, world) {
    var town = { history: [], log: [], isCorrected: false, looks: [0, 0], caught: [0, 0], came: [0, 0], unseen: [0, 0], tonight: null };

    // Decides where the camera goes tonight. The visitor may send it to the street wish, 0 or 1.
    town.start = function (wish) {
      var n = town.history.length, night = world[n], guesses = [0, 1].map(function (street) { return network.guess(street, n, night.isRainy); });
      var isCoin = wish === undefined && (town.caught[0] + town.caught[1] === 0 || night.isWander || guesses[0] === guesses[1]);
      var side = wish !== undefined ? wish : isCoin ? night.coin : guesses[1] > guesses[0] ? 1 : 0;
      town.tonight = { isRainy: night.isRainy, came: night.came, guesses: guesses, isCoin: isCoin, isWish: wish !== undefined, isCorrect: town.isCorrected, side: side, isCaught: night.came[side] };
    };
    // The end of the night: the lines in the notebook, and the lesson.
    town.finish = function () {
      var night = town.tonight, n = town.history.length, side = night.side, i;
      function note(street, isCaught, isTrue) { town.log.push({ street: street, night: n, isRainy: night.isRainy, isCaught: isCaught ? 1 : 0, isTrue: isTrue }); }
      town.looks[side]++;
      if (night.isCaught) town.caught[side]++;
      if (night.came[1 - side]) town.unseen[1 - side]++;
      night.came.forEach(function (isThere, street) { if (isThere) town.came[street]++; });
      note(side, night.isCaught, true);
      if (!night.isCorrect) note(1 - side, false, false);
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
  var WIDTH = 760, HEIGHT = 556, MIDDLE = 380, STREETS = [186, 574], RIM = 322, GROUND = 412, LAMP = 196;      // the middles of the streets, and heights
  var COLUMNS = 25, CELL = 14, ROW = 19, HEADLINE = 30;                                                        // the notebook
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
    var all = svg(parent, 'g', { transform: 'translate(' + STREETS[street] + ' 0)' }), dark, lights, litter, holder, raccoon, bin, lid, call, stamp, number, came;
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
      stamp = svg(front, 'g', { transform: 'translate(' + (street ? 84 : -84) + ' 396)' });
      path(stamp, 'M-98 -18Q-98 -28 -88 -28H88Q98 -28 98 -18V8Q98 18 88 18H12L0 38L-12 18H-88Q-98 18 -98 8Z', '#c4305a', { stroke: '#fff', 'stroke-width': 2.5 });
      words(stamp, 0, 4, 'camera-stamp', 'Nobody looked!');
      box(front, -122, 8, 244, 90, '#101820', 10);
      box(front, -118, 12, 236, 82, '#f7f3e6', 8);
      words(front, 0, 36, 'camera-small', 'Network expects');
      number = words(front, 0, 83, 'camera-guess');
      box(front, -118, 102, 236, 34, '#101820', 8);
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
        reveal(stamp, seen.isStamped);
        setText(number, Math.round(100 * limit(seen.guess, 0, 1)) + ' %');
        setText(came, 'Raccoons came: ' + seen.came);
      };
    };
  }

  function makeLog(parent, nights) {
    var pages = STREETS.map(function (middle) {
      var page = svg(parent, 'g', { transform: 'translate(' + (middle - COLUMNS * CELL / 2) + ' 446)' }), cells = [], last, n;
      box(page, -7, -6, COLUMNS * CELL + 14, HEADLINE + ROW * Math.ceil(nights / COLUMNS) + 6, '#f7f3e6', 5);
      last = words(page, COLUMNS * CELL / 2, 17, 'camera-line');
      for (n = 0; n < nights; n++) {
        cells.push(path(page, '', 'none', { 'stroke-width': 2.6, 'stroke-linecap': 'round', transform: 'translate(' + (n % COLUMNS + 0.5) * CELL + ' ' + ((Math.floor(n / COLUMNS) + 0.45) * ROW + HEADLINE - 4) + ')' }));
      }
      return { cells: cells, last: last };
    });
    // cleaned: of so many nights the wrong lines are out of the notebook. lines: the last line about each street.
    return function (history, cleaned, lines) {
      pages.forEach(function (page, street) {
        setText(page.last, lines[street].text);
        page.last.setAttribute('class', 'camera-line' + (lines[street].isWrong ? ' camera-wrong' : ''));
        page.cells.forEach(function (cell, n) {
          var night = history[n], mark = 'empty';
          if (night) mark = night.side === street ? (night.isCaught ? 'caught' : 'nothing') : night.isCorrect || n < cleaned ? 'unknown' : 'wrong';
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
      log(view.history, view.cleaned, view.lines);
    };
  }

  // ---- the page

  var SIDES = ['left', 'right'], SLOW = 3.6, FAST = 0.45, READINGS = 50, READING = 3, DAWN = 1.5;       // seconds, except READINGS
  var FIRST = 6, LATER = 40, LATEST = 70, AFTER = 30;             // nights of the first step, nights until the correction (LATEST without a catch in the dark street), nights after it
  var WRITE = 0.55, WRITTEN = 0.72;                               // the part of a night in which the notebook gets its lines
  var ALMOST_EMPTY = 0.2, CLEARLY = 0.15;                         // below this chance a street counts as almost empty; a clear change of a chance

  function percent(share) { return Math.round(100 * limit(share, 0, 1)) + '\xa0%'; }
  function plural(count, word) { return count + ' ' + word + (count === 1 ? '' : 's'); }
  function catches(count) { return count ? count + (count === 1 ? ' catch' : ' catches') : 'no catch'; }

  // Bars for chances, with a white mark at the true one. Returns the function that shows new values.
  function makeBars(parent, title, names, truth) {
    var bars;
    html(parent, 'h3', 'camera-title', title);
    bars = names.map(function (name) {
      var bar = html(parent, 'div', 'camera-bar'), number, track;
      html(bar, 'span', '', name);
      number = html(bar, 'strong');
      track = html(bar, 'i');
      html(track, 'u').style.left = 100 * truth + '%';
      return { number: number, fill: html(track, 'i') };
    });
    return function (values) {
      bars.forEach(function (bar, n) {
        setText(bar.number, percent(values[n]));
        bar.fill.style.width = 100 * limit(values[n], 0, 1) + '%';
      });
    };
  }

  // What the program found in its other towns.
  function showOtherTowns(parent, data) {
    var wrong = data.cameras.wrong, correct = data.cameras.correct, far = data.cameras.wrongUnequal.late, near = data.cameras.correctUnequal.late;
    var names = ['Street the camera watched more', 'Other street'];
    makeBars(parent, 'Correct notebook: only what the camera saw', names, data.dry)([correct.watched, correct.other]);
    makeBars(parent, 'Wrong notebook: also “nothing caught” where nobody looked', names, data.dry)([wrong.watched, wrong.other]);
    html(parent, 'p', 'camera-note', 'Does it matter? ' + (far > near ? 'Yes. ' : '') + 'In ' + data.towns + ' more towns the right street had twice as many raccoons, but the camera began in the left one. In the last ' + data.nights / 2 +
      ' nights it still watched mostly the left street in ' + far + ' towns with the wrong notebook, and in ' + near + ' with the correct one.');
    html(parent, 'p', 'camera-lesson', data.lesson);
  }

  function show(root, data) {
    var town, step, phase, part, goal, isWaiting, nightSeconds, cleaned, readings, clock = 0, towns = 0, shown, scene, player;
    var dark, before, looksBefore, nightsBefore;                    // the street in the dark, and what was true just before the correction
    var left, right, row, noLine, title, story, next, send, ownTown, ownBars, otherTowns;

    // Every town of the page starts with an untrained network, one of those that the program wrote.
    function begin() {
      town = makeTown(data, makeNetwork(data, data.newborns[towns++ % data.newborns.length]), makeWorld(data, Math.random));
      cleaned = 0;
      shown = { aim: 0, dawn: 0, presence: [0, 0], scare: [0, 0], light: [0, 0] };
      runNights(1, FIRST);
    }
    function runNights(newStep, count) {
      step = newStep;
      goal = Math.min(data.nights, town.history.length + count);
      isWaiting = step === 2;
      startNight();
    }
    // The street that the camera watched less.
    function lessWatched() { return town.looks[0] === town.looks[1] ? dark : town.looks[1] < town.looks[0] ? 1 : 0; }
    // Without a catch in the dark street the true lines say nothing about its raccoons: the story then waits for one.
    function isTooEarly() { return isWaiting && town.caught[lessWatched()] === 0 && town.history.length < Math.min(LATEST, data.nights); }
    function startNight(wish) {
      part = 0;
      if (town.history.length >= goal && !isTooEarly()) { rest(); return; }
      phase = 'night';
      nightSeconds = step === 1 || wish !== undefined ? SLOW : FAST;
      town.start(wish);
    }
    // The story waits for the visitor.
    function rest() {
      phase = 'rest';
      if (step === 1) dark = 1 - town.tonight.side;
      if (step === 2) dark = lessWatched();
    }
    function nightsLeft() { return Math.min(AFTER, data.nights - town.history.length); }
    function isRunning() { return phase === 'reading' || phase === 'night' && step > 1; }

    // The big button: the next step of the story, or the end of the one that runs.
    function goOn() {
      if (step === 5) begin();
      else if (phase === 'reading') return;
      else if (isRunning()) while (phase === 'night') { town.finish(); startNight(); }
      else if (step === 1) {
        if (phase === 'night') town.finish();
        runNights(2, LATER - town.history.length);
      } else if (step === 2) correctNotebook();
      else if (step === 3 && nightsLeft()) runNights(4, AFTER);
      else { step = 5; phase = 'over'; part = 0; }
      player.play();
    }
    function correctNotebook() {
      before = town.hope(dark);
      looksBefore = town.looks[dark];
      nightsBefore = town.history.length;
      town.correct();
      step = 3;
      phase = 'reading';
      part = 0;
      readings = 0;
    }
    function canSend() { return (step === 2 || step === 4) && phase === 'rest' && town.history.length < data.nights; }
    function sendCamera() {
      if (!canSend()) return;
      goal = town.history.length + 1;
      isWaiting = false;
      startNight(dark);
      player.play();
    }

    function advance(seconds) {
      clock += seconds;
      if (phase === 'night') {
        part += seconds / nightSeconds;
        if (part >= 1) { town.finish(); startNight(); }
      } else if (phase === 'reading') {
        part += seconds / READING;
        while (readings < Math.min(1, part) * READINGS) { town.readAgain(); readings++; }
        cleaned = Math.ceil(Math.min(1, part) * town.history.length);
        if (part >= 1) rest();
      } else part += seconds;
      ease(seconds);
    }
    // Everything that moves slides to its new place. Between the nights a raccoon eats in the dark street.
    function ease(seconds) {
      var isNight = phase === 'night', isFast = nightSeconds < FLASHES, night = town.tonight, quick = seconds / Math.min(0.35, nightSeconds * 0.3);
      function slide(from, to, stride) { return from + limit(to - from, -stride, stride); }
      shown.aim = slide(shown.aim, (isNight ? night.side : 1 - dark) ? 1 : -1, 2 * quick);
      shown.dawn = slide(shown.dawn, phase === 'over' ? 1 : 0, seconds / DAWN);
      [0, 1].forEach(function (street) {
        var isThere = isNight ? night.came[street] && (isFast || part > 0.2 && part < 0.93) : street === dark && (step === 1 ? night.came[street] : town.unseen[street] > 0);
        shown.presence[street] = slide(shown.presence[street], isThere ? 1 : 0, quick);
        shown.light[street] = limit(1 - Math.abs(shown.aim - (street ? 1 : -1)), 0, 1);
        shown.scare[street] = slide(shown.scare[street], isNight && night.side === street && night.isCaught && shown.presence[street] > 0.85 ? 1 : 0, quick * 1.5);
      });
    }

    // The last line of the notebook about a street. In a slow night one sees how it is written.
    function lastLine(street) {
      var isWriting = phase === 'night' && part > WRITE, night = isWriting ? town.tonight : town.history[town.history.length - 1], number = town.history.length + (isWriting ? 1 : 0), isWrong, text;
      if (!night) return { text: 'Notebook', isWrong: false };
      isWrong = night.side !== street && !night.isCorrect && cleaned < number;
      text = 'Night ' + number + ': ' + (night.side === street ? night.isCaught ? 'caught one' : 'nothing caught' : isWrong ? 'nothing caught' : 'no line');
      if (isWriting && nightSeconds >= FLASHES) text = text.slice(0, Math.ceil(text.length * limit((part - WRITE) / (WRITTEN - WRITE), 0, 1)));
      return { text: text, isWrong: isWrong };
    }
    function isStamped(street, line) {
      return line.isWrong && (phase === 'night' ? nightSeconds >= FLASHES && part > WRITTEN : phase === 'rest' && step === 1);
    }

    function wrongLines(street) { return town.log.filter(function (one) { return !one.isTrue && one.street === street; }).length; }

    // What the visitor sees now. Every sentence follows from what happened in this town.
    function storyText() {
      var street = 'the ' + SIDES[dark] + ' street', night = town.tonight, looks = town.looks[dark], hope = town.hope(dark), nights, share;
      if (phase === 'night' && night.isWish) return 'Tonight you send the camera to ' + street + '.' + (part < WRITE ? '' : (night.isCaught ? ' Caught one!' : ' No raccoon came.') +
        ' That is one more true line in the notebook' + (town.isCorrected ? '.' : ', against ' + plural(wrongLines(dark), 'wrong line') + ' about this street.'));
      if (step === 1) return (phase === 'rest' ? 'So far ' + plural(town.unseen[0] + town.unseen[1], 'raccoon') + ' ate in the dark, and the camera saw none of them.' : town.caught[0] + town.caught[1] === 0 ? 'No catch yet, so a coin sends the camera.' : night.isCoin ? 'Tonight a coin sends the camera, as in one night of ten.' :
        percent(night.guesses[0]) === percent(night.guesses[1]) ? 'The network expects almost the same in both streets, and a little more in the ' + SIDES[night.side] + ' one.' :
          'The camera goes where the network expects more: to the ' + SIDES[night.side] + ' street.') +
        '\nOnly you can see the dark street. Nobody in the town looked there, but its notebook says “nothing caught”, and the network believes every line.';
      if (step === 2) {
        if (phase === 'night') return 'The nights pass quickly now. After each one the network reads the whole notebook and learns from it.';
        return 'The camera looked in ' + street + ' on ' + looks + ' of ' + town.history.length + ' nights: ' + catches(town.caught[dark]) + '. Only you saw the ' + plural(town.unseen[dark], 'raccoon') + ' that came on other nights.' +
          '\nThe notebook has ' + plural(wrongLines(dark), 'wrong line') + ' about this street: “nothing caught”, but nobody looked. ' +
          (hope < ALMOST_EMPTY ? 'So the network believes that the street is almost empty: on a dry night it expects a catch with a chance of ' + percent(hope) + '.' :
            hope < data.dry - CLEARLY ? 'So the network expects too little there: a chance of ' + percent(hope) + ' on a dry night.' : 'This time the network still expects ' + percent(hope) + ' there on a dry night.') +
          ' The truth is ' + percent(data.dry) + ', as in the other street.';
      }
      if (step === 3) {
        if (phase === 'reading') return 'You remove every wrong line. Only what the camera saw stays in the notebook, and the network reads it again, ' + READINGS + ' times.';
        return (hope < before + CLEARLY ? 'That changed little.' : before < ALMOST_EMPTY && hope >= ALMOST_EMPTY ? 'The network no longer believes that ' + street + ' is almost empty.' : 'The network now expects more in ' + street + '.') +
          ' The notebook still has ' + (looks ? plural(looks, 'true line') : 'no true line') + ' about this street' + (looks ? ', with ' + catches(town.caught[dark]) : '') + '.' +
          (hope < before + CLEARLY && !town.caught[dark] ? ' Without a catch there, nothing in it tells the network that raccoons come. The camera must look there more often.' : '') +
          (nightsLeft() ? '\nBut where will the camera go?' : '');
      }
      if (step === 4) {
        nights = town.history.length - nightsBefore;
        if (phase === 'night') return 'From now on the notebook gets a line only for the street that the camera watched.';
        share = (looks - looksBefore) / nights;
        return (hope > before + CLEARLY ? 'Better: the network expects ' + percent(hope) + ' in ' + street + ', no longer ' + percent(before) + '.' : 'The network expects ' + percent(hope) + ' in ' + street + ', before the correction ' + percent(before) + '. One town proves little: look at the ' + data.towns + ' others.') +
          '\n' + (share < 0.4 ? (share > looksBefore / nightsBefore + 0.1 ? 'But' : 'Not better:') + ' the camera still prefers the other street. It' : share > 0.6 ? 'The camera now prefers ' + street + '. It' : 'The camera now watches both streets. It') +
          ' looked in ' + street + ' on ' + (looks - looksBefore) + ' of these ' + nights + ' nights, before on ' + looksBefore + ' of ' + nightsBefore + '. ' +
          (share < 0.4 || share > 0.6 ? 'It goes where the network expects more, even if only a little more. Here that does no harm: both streets have equally many raccoons.' : '');
      }
      return 'The program watched ' + data.towns + ' other towns for ' + data.nights + ' nights each. What does the network expect there in the end, on a dry night? The white mark is the truth, ' + percent(data.dry) + ' in both streets: nearer is better.';
    }
    function titleText() {
      if (step === 2) return 'Night ' + Math.min(data.nights, town.history.length + (phase === 'night' ? 1 : 0));
      return ['', 'The first nights', '', 'The corrected notebook', 'After the correction', 'The same in ' + data.towns + ' other towns'][step];
    }
    function nextText() {
      if (isRunning() && phase === 'night') return town.tonight.isWish ? 'Skip this night' : 'Skip these nights';
      if (step === 3 && nightsLeft()) return 'Next: ' + plural(nightsLeft(), 'more night');
      return ['', 'Next: some weeks later', 'Next: remove the wrong lines', 'Next: ' + data.towns + ' other towns', 'Next: ' + data.towns + ' other towns', 'Again, in a new town'][step];
    }

    function draw() {
      var isNight = phase === 'night', night = town.tonight, lines = [0, 1].map(lastLine), isWritten = isNight && part > WRITTEN;
      setText(title, titleText());
      setText(story, storyText());
      setText(next, nextText());
      next.setAttribute('aria-disabled', phase === 'reading');
      setText(send, 'Send the camera ' + SIDES[dark || 0] + ' tonight');
      send.setAttribute('aria-disabled', !canSend());
      send.hidden = step !== 2 && step !== 4;
      noLine.hidden = !town.isCorrected;
      ownTown.hidden = step !== 3 && step !== 4;
      otherTowns.hidden = step !== 5;
      if (!ownTown.hidden) ownBars([before, town.hope(dark)]);
      scene({ clock: clock, night: Math.min(data.nights, town.history.length + (isNight ? 1 : 0)), nightSeconds: nightSeconds, aim: shown.aim, dawn: shown.dawn, isRainy: isNight && night.isRainy, isCoin: isNight && night.isCoin,
        history: isWritten ? town.history.concat(night) : town.history, cleaned: cleaned, lines: lines, streets: [0, 1].map(function (street) {
          return { presence: shown.presence[street], scare: shown.scare[street], light: shown.light[street], isAsleep: phase === 'over' && street === dark, isStamped: isStamped(street, lines[street]),
            feasts: town.unseen[street], came: town.came[street], guess: isNight ? night.guesses[street] : town.hope(street) };
        }) });
    }

    examplePage.heading(root, data.title, data.problem, 'A small neural network decides. It learns from the camera’s notebook, which gets a line about each street after every night.');
    player = examplePage.endlessPlayer(root, { advance: advance, draw: draw, isOver: function () { return phase === 'over' && part > DAWN; }, restart: begin });
    player.panels.classList.add('camera-panels');
    left = html(player.panels, 'section', 'page-panel');
    left.style.setProperty('--own', 'var(--soft)');
    scene = makeScene(left, data.nights);
    html(left, 'p', 'camera-legend', 'The signs: how likely a catch is tonight, as the network sees it. It expects less when it rains.');
    row = html(left, 'p', 'camera-legend', 'Each mark is a night:');
    [['caught', 'caught'], ['nothing', 'nothing caught'], ['wrong', 'wrong line: nobody looked'], ['unknown', 'no line']].forEach(function (mark) {
      var item = html(row, 'span'), icon = svg(item, 'svg', { viewBox: '-7 -7 14 14', 'aria-hidden': 'true' });
      drawMark(path(icon, '', 'none', { 'stroke-width': 2.6, 'stroke-linecap': 'round' }), mark[0]);
      item.append(mark[1]);
      noLine = item;
    });

    right = html(player.panels, 'section', 'page-panel');
    right.style.setProperty('--own', 'var(--orange)');
    title = html(right, 'h2');
    story = examplePage.lesson(right);
    next = html(right, 'button', 'page-next page-next-fixed');
    next.onclick = goOn;
    send = html(right, 'button', 'camera-act');
    send.onclick = sendCamera;
    ownTown = html(right, 'div');
    ownBars = makeBars(ownTown, 'What the network expects in the dark street', ['With the wrong lines', 'Without them'], data.dry);
    html(ownTown, 'p', 'camera-note', 'The chance of a catch on a dry night. The white mark is the truth, ' + percent(data.dry) + '.');
    otherTowns = html(right, 'div');
    showOtherTowns(otherTowns, data);
    examplePage.reference(root, ['The trap is known from software that sends police patrols: Lum and Isaac (2016), ', ['To predict and serve?', 'https://doi.org/10.1111/j.1740-9713.2016.00960.x'],
      ', and Ensign and others (2018), ', ['Runaway Feedback Loops in Predictive Policing', 'https://proceedings.mlr.press/v81/ensign18a.html'], '.']);
    begin();
    player.draw();
  }

  return { show: show };
}());
