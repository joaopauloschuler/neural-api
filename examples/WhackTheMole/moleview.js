// Shows a mole and a lawn that slides, and who hits him: moleView.show(element, data) is the only entry.
// data is what WhackTheMole.lpr writes. The networks see a round as the procedure Look of that program shows it.
var moleView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var YOU = 0, BLUE = 1, GREEN = 2;
  var NAMES = ['You', 'Blue', 'Green'], COLOURS = ['#ff7a33', '#4da3ff', '#14c9a4'];
  var FIRST_MOLE = 24, MOLE_PLACES = 13, STOP_SPREAD = 3;      // points of the strip; the lawn stops so far around the mole at most
  var SWEEP = 0.65, REST = 0.3, UP = 0.2, ARRIVE = 0.6;        // seconds: one slide; the lawn rests; the mole shows; the lawn goes to its start
  var STRIKE = 0.12, LIFT = 0.45, SEEN = 1.2, LOOK = 1.8, BACK = 0.9, HOLD = 0.6;                  // seconds after a blow
  var SCALE = 10, SURFACE = 206, TOP = 172, FRONT = 232, ROWS = [283, 320, 357];                   // places in the picture

  function placeX(pixel) { return SCALE * (pixel + 0.5); }
  function limit(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function smooth(part) { part = limit(part, 0, 1); return part * part * (3 - 2 * part); }
  function gauss() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }
  function random(count) { return Math.floor(count * Math.random()); }

  // What the networks see: the lawn and the mole, then only the lawn, both with a little noise.
  function look(world, scene) {
    var seen = [], x;
    for (x = 0; x < 2 * world.wide; x++) seen.push(world.grain * gauss());
    for (x = -world.half; x <= world.half; x++) {
      seen[scene.lawn + x] += 0.5;
      seen[world.wide + scene.stop + x] += 0.5;
    }
    for (x = -1; x <= 1; x++) seen[scene.mole + x] += 1;
    return seen;
  }

  // A network hits the place that it finds best.
  function blow(network, seen) {
    var outputs = network(seen);
    return outputs.indexOf(Math.max.apply(null, outputs));
  }

  // One mole: lawn is the middle of the lawn while he shows, stop where it comes to rest before the blow. Times are seconds since the start.
  // step 'still': nothing moves. step 'slide': the last slide is never a short one. struck: when each mallet comes down.
  function makeRound(world, lawnBefore, step) {
    var side = Math.random() < 0.5 ? -1 : 1, mole = FIRST_MOLE + random(MOLE_PLACES), sweeps = 2 + random(2), time = 0, end = lawnBefore, n;
    var round = { mole: mole, moves: [], first: lawnBefore, blows: null, struck: [Infinity, Infinity, Infinity] };
    function move(to, seconds) {
      round.moves.push({ from: end, to: to, start: time, seconds: seconds });
      time += seconds;
      end = to;
    }
    if (step === 'still') {
      round.lawn = round.stop = lawnBefore;
      round.slide = 0;
      round.shows = 0.9;
      round.asks = round.shows + UP + 0.4;
      return round;
    }
    round.lawn = mole + side * world.travel / 2;
    round.stop = step === 'slide' ? mole - side * random(STOP_SPREAD + 1) : mole + random(2 * STOP_SPREAD + 1) - STOP_SPREAD;
    round.slide = round.stop - round.lawn;
    move(round.lawn - (sweeps % 2 ? side * world.travel : 0), ARRIVE);
    for (n = sweeps; n > 0; n--) {
      time += REST;
      move(round.lawn - (n % 2 ? 0 : side * world.travel), SWEEP);
    }
    round.shows = time + (REST - UP) / 2;
    time += REST;
    move(round.stop, SWEEP * Math.abs(round.slide) / world.travel + 0.1);
    round.asks = time;
    return round;
  }

  // After the blows of the networks the lawn slides back and forward once more, slowly, and the mole stays.
  function lawnAt(round, time) {
    var after = time - round.struck[BLUE], middle = round.first;
    if (after > LOOK) return round.stop - round.slide * (smooth((after - LOOK) / BACK) - smooth((after - LOOK - BACK - HOLD) / BACK));
    round.moves.forEach(function (move) {
      if (time >= move.start) middle = move.from + (move.to - move.from) * smooth((time - move.start) / move.seconds);
    });
    return middle;
  }

  function makeGround(picture) {
    var shades = svg(picture, 'defs', {});
    [['sky', '#8fc6e0', '#e5f1ea'], ['earth', '#8a6242', '#4d3423'], ['grass', '#4f9a3a', '#7ccb55']].forEach(function (shade) {
      var gradient = svg(shades, 'linearGradient', { id: 'mole-' + shade[0], x2: 0, y2: 1 });
      svg(gradient, 'stop', { offset: 0, 'stop-color': shade[1] });
      svg(gradient, 'stop', { offset: 1, 'stop-color': shade[2] });
    });
    svg(svg(shades, 'clipPath', { id: 'mole-above' }), 'rect', { x: -60, y: -120, width: 120, height: 122 });
    svg(picture, 'rect', { width: 600, height: 160, fill: 'url(#mole-sky)' });
    svg(picture, 'rect', { y: 152, width: 600, height: 228, fill: 'url(#mole-earth)' });
  }

  // The lawn looks the same everywhere, as it does for the networks. Its middle is on 0.
  function makeLawn(picture, wide) {
    var lawn = svg(picture, 'g', {}), half = wide / 2, blades = '', edge = '', x, y;
    svg(lawn, 'path', { d: 'M' + -half + ' ' + FRONT + 'v12h' + wide + 'v-12z', fill: '#3b2616' });
    svg(lawn, 'rect', { x: -half, y: TOP, width: wide, height: FRONT - TOP, rx: 5, fill: 'url(#mole-grass)' });
    for (y = TOP + 14; y < FRONT - 4; y += 13) for (x = -half + 6 + y % 2 * 5; x < half - 6; x += 10) blades += 'M' + x + ' ' + y + 'l-2 -7m2 7l3 -6';
    for (x = -half; x < half; x += 7) edge += 'M' + x + ' ' + (TOP + 3) + 'l2 -10l5 10zM' + x + ' ' + (FRONT - 2) + 'l4 10l3 -10z';
    svg(lawn, 'path', { d: blades, fill: 'none', stroke: 'rgba(25,80,20,.45)', 'stroke-width': 1.5, 'stroke-linecap': 'round' });
    svg(lawn, 'path', { d: edge, fill: '#5aa843' });
    return lawn;
  }

  // Returns draw(x, height): height 0 hides the mole, 1 shows all of him.
  function makeMole(picture) {
    var place = svg(picture, 'g', {}), hole = svg(place, 'ellipse', { cy: 2, rx: 34, ry: 9, fill: '#2f1d10' });
    var body = svg(svg(place, 'g', { 'clip-path': 'url(#mole-above)' }), 'g', {}), heap;
    svg(body, 'path', { d: 'M-27 14V-34C-27 -84 27 -84 27 -34V14Z', fill: '#54494d' });
    svg(body, 'path', { d: 'M-15 14V-12C-15 -30 15 -30 15 -12V14Z', fill: '#74676b' });
    svg(body, 'path', { d: 'M-23 -52C-20 -88 20 -88 23 -52Q0 -61 -23 -52Z', fill: '#f2c230' });
    svg(body, 'path', { d: 'M-29 -51Q0 -63 29 -51', fill: 'none', stroke: '#c98f12', 'stroke-width': 5, 'stroke-linecap': 'round' });
    svg(body, 'circle', { cy: -67, r: 6, fill: '#fff8d8', stroke: '#c98f12', 'stroke-width': 2 });
    [-1, 1].forEach(function (side) {
      svg(body, 'circle', { cx: 11 * side, cy: -43, r: 4.5, fill: '#fff' });
      svg(body, 'circle', { cx: 10 * side, cy: -42.5, r: 2.6, fill: '#15100f' });
      svg(body, 'path', { d: 'M' + 12 * side + ' -31l' + 18 * side + ' -4M' + 12 * side + ' -28l' + 18 * side + ' 2', stroke: '#c9bfc2', 'stroke-width': 1.3 });
    });
    svg(body, 'ellipse', { cy: -31, rx: 13, ry: 9, fill: '#8b7a7e' });
    svg(body, 'ellipse', { cy: -34, rx: 7, ry: 5.5, fill: '#ff8fa0' });
    svg(body, 'path', { d: 'M-4 -20H4V-14H-4ZM0 -20V-14', fill: '#fff', stroke: '#b9aeb0', 'stroke-width': 1 });
    heap = svg(place, 'path', { d: 'M-40 9Q-34 -4 -24 0Q-14 7 0 6Q14 7 24 0Q34 -4 40 9Q0 19 -40 9Z', fill: '#6b4527' });
    [-1, 1].forEach(function (side) {
      svg(place, 'path', { d: 'M' + 14 * side + ' 4q' + -1 * side + ' -13 ' + 9 * side + ' -13t' + 9 * side + ' 13z', fill: '#f3a9a5', stroke: '#b86f6c', 'stroke-width': 1.2 });
    });
    return function (x, height) {
      place.setAttribute('visibility', height > 0 ? 'visible' : 'hidden');
      place.setAttribute('transform', 'translate(' + x + ' ' + SURFACE + ')');
      body.setAttribute('transform', 'translate(0 ' + (85 * (1 - height)).toFixed(1) + ')');
    };
  }

  // Returns draw(x, height, opacity): height 0 is on the ground.
  function makeMallet(picture, colour) {
    var mallet = svg(picture, 'g', {});
    svg(mallet, 'path', { d: 'M0 -34L44 -104', stroke: '#d9a765', 'stroke-width': 9, 'stroke-linecap': 'round' });
    svg(mallet, 'rect', { x: -21, y: -40, width: 42, height: 38, rx: 6, fill: colour, stroke: '#212529', 'stroke-width': 2 });
    svg(mallet, 'path', { d: 'M-21 -31H21M-21 -11H21', stroke: 'rgba(33,37,41,.45)', 'stroke-width': 3 });
    return function (x, height, opacity) {
      mallet.setAttribute('opacity', opacity);
      mallet.setAttribute('transform', 'translate(' + x + ' ' + (SURFACE - 95 * height).toFixed(1) + ') rotate(' + (25 * height).toFixed(1) + ' 0 -20)');
    };
  }

  // The lines in the earth: how far from the mole each one hit.
  function makeDistances(picture) {
    var box = svg(picture, 'g', {}), truth, rows;
    rows = NAMES.map(function (name, who) {
      var row = svg(box, 'g', {}), y = ROWS[who];
      setText(svg(row, 'text', { 'class': 'mole-who', x: 14, y: y + 9 }), name);
      return { box: row, line: svg(row, 'path', { stroke: COLOURS[who], 'stroke-width': 8 }), dot: svg(row, 'circle', { cy: y, r: 11, fill: COLOURS[who], stroke: '#fff', 'stroke-width': 2.5 }) };
    });
    truth = svg(box, 'path', { 'class': 'mole-truth' });
    return function (round, time) {
      box.setAttribute('visibility', time > round.struck[YOU] + LIFT ? 'visible' : 'hidden');
      truth.setAttribute('d', 'M' + placeX(round.mole) + ' 252V374');
      rows.forEach(function (row, who) {
        var part = (time - round.struck[who] - LIFT) / 0.5, x;
        row.box.setAttribute('visibility', part > 0 ? 'inherit' : 'hidden');
        if (!(part > 0)) return;
        x = placeX(round.mole + (round.blows[who] - round.mole) * smooth(part));
        row.dot.setAttribute('cx', x);
        row.line.setAttribute('d', 'M' + placeX(round.mole) + ' ' + ROWS[who] + 'H' + x);
      });
    };
  }

  // A name, one line of explanation, the hits, and a bar for the average. Returns draw(score, average), with null for no blow yet.
  function makeRow(parent, who, name, rule) {
    var row = html(parent, 'div', 'mole-row'), words, result, track, bar;
    row.style.setProperty('--own', COLOURS[who]);
    html(row, 'i');
    words = html(row, 'span');
    html(words, 'b', '', name);
    if (rule) html(words, 'small', '', rule);
    result = html(row, 'strong');
    track = html(row, 'div', 'mole-track');
    bar = html(track, 'i', 'bar');
    [0, 1].forEach(function (part) { html(track, 'i', 'mark').style.left = trackPlace(part); });
    return function (score, average) {
      setText(result, average === null ? '–' : score.hits + ' of ' + score.blows);
      bar.style.display = average === null ? 'none' : '';
      bar.style.left = trackPlace(Math.min(0, average));
      bar.style.right = 100 - parseFloat(trackPlace(Math.max(0, average))) + '%';
    };
  }
  // The bars go from half a slide against the way of the grass to one and a half slides with it.
  function trackPlace(part) { return limit(50 * part + 25, 0, 100) + '%'; }

  function show(root, data) {
    var world = data.world, networks = data.networks.map(function (one) { return exampleNet.load(one.net); });
    var scores = NAMES.map(function () { return { off: 0, slid: 0, blows: 0, hits: 0 }; });
    // The story: 'start', 'still' (nothing moves), 'slide' (the visitor hits), 'networks' (they hit the same mole), and 'free' (more moles).
    var step = 'start', time = 0, round = makeRound(world, Math.floor(world.wide / 2), 'still');
    var early = null, aim = round.first, isAiming = false, isByKey = false;
    var panels, left, picture, lawn, drawMole, mallets, drawDistances, message, box, name, story, reason, next, right, rows, end, wake;

    // ---- the rounds ----

    function average(who) { return scores[who].slid ? scores[who].off / scores[who].slid : null; }
    function isHit(who) { return Math.abs(round.blows[who] - round.mole) <= world.near; }
    function isAlong(who) { return !isHit(who) && (round.blows[who] - round.mole) * round.slide > 0; }
    function isStruck(who) { return time >= round.struck[who]; }
    function isAsking() { return step !== 'start' && time >= round.asks && !isStruck(YOU); }
    function lastBlow() { return Math.max.apply(null, round.struck.filter(function (when) { return when < Infinity; })); }
    // True when the visitor has seen the result, or before the first round.
    function isReady() { return step === 'start' || isStruck(YOU) && time > lastBlow() + SEEN; }
    function isMoving() {
      if (step === 'start') return false;
      if (!isStruck(YOU)) return time < round.asks;
      return time < lastBlow() + (isStruck(BLUE) && round.slide ? LOOK + 2 * BACK + HOLD : SEEN) + 0.1;
    }

    function startRound(newStep) {
      var lawnBefore = lawnAt(round, time);
      step = newStep;
      round = makeRound(world, lawnBefore, step);
      time = 0;
      early = null;
      isAiming = isByKey = false;
      setText(reason, '');
      if (step === 'still') tell('First, nothing moves', 'The mole comes up for a moment. Then hit the place where you saw him: tap, click, or use the arrow keys and the space bar.');
      else if (step === 'slide') tell('Now only the grass slides', 'The mole sits in the ground below and stays where he is. When the grass has stopped, hit the place where you saw him.');
      else tell('More moles', 'When the grass has stopped, hit the place where you saw him.');
      picture.scrollIntoView({ block: 'nearest' });
    }
    function strike(place) {
      var seen = look(world, round);
      round.blows = [place].concat(networks.map(function (network) { return blow(network, seen); }));
      round.struck = step === 'slide' ? [time, Infinity, Infinity] : [time, time, time];
      if (round.slide) round.blows.forEach(function (hit, who) {
        scores[who].off += (hit - round.mole) * Math.sign(round.slide);
        scores[who].slid += Math.abs(round.slide);
        scores[who].blows++;
        if (isHit(who)) scores[who].hits++;
      });
      if (step === 'still') tell('Nothing moved', yourText() + ' The blue and the green mallet belong to two small neural networks. ' + stillText());
      else if (step === 'slide') tell('Only the grass moved', yourText() + (isHit(YOU) ? ' Not everybody does: a moving lawn can mislead the eye.' : isAlong(YOU) ? ' A moving lawn can mislead the eye.' : ''));
      else tell('More moles', yourText() + ' ' + networksText());
    }
    function letNetworksStrike() {
      step = 'networks';
      round.struck[BLUE] = round.struck[GREEN] = time;
      tell('The same mole for the two networks', networksText());
      setText(reason, (isAlong(BLUE) && isHit(GREEN) ? 'Why? ' : '') + 'The blue network has practised only with shaking cameras: there the mole’s place always moves with the lawn. ' +
        'The green network has practised only with sliding lawns: there it never moves. Both saw the same picture, and it does not tell what moved.');
      picture.scrollIntoView({ block: 'nearest' });
    }
    function goOn() {
      if (!isReady()) return;
      if (step === 'start') startRound('still');
      else if (step === 'still') startRound('slide');
      else if (step === 'slide') letNetworksStrike();
      else {
        right.hidden = end.hidden = false;
        startRound('free');
      }
      draw();
    }

    // ---- the words ----

    function tell(title, text) { setText(name, title); setText(story, text); }
    function yourText() {
      if (isHit(YOU)) return 'You hit him.';
      if (!round.slide) return 'You missed him.';
      return 'You missed him, ' + (isAlong(YOU) ? 'in' : 'against') + ' the direction in which the grass last slid.';
    }
    function stillText() {
      if (isHit(BLUE) && isHit(GREEN)) return isHit(YOU) ? 'They hit him, too.' : 'They hit him.';
      return networksText();
    }
    function networksText() {
      return [BLUE, GREEN].map(function (who) {
        return 'The ' + NAMES[who].toLowerCase() + ' network ' + (isHit(who) ? 'hit him.' : isAlong(who) ? 'missed him: it moved its blow along with the grass.' : 'missed him.');
      }).join(' ');
    }
    function messageText() {
      if (step === 'start') return 'This is the mole';
      if (round.slide && time - round.struck[BLUE] > LOOK) return 'Again, slowly: only the grass moves';
      if (time - round.struck[YOU] > STRIKE) return isHit(YOU) ? 'You hit him!' : 'He was here';
      return time < round.asks ? 'Watch for the mole' : 'Where was he? Hit that place!';
    }
    function nextText() {
      return { start: 'Start the easy round', still: 'Now let the grass slide', slide: 'Let the two networks try it', networks: 'Play more rounds', free: 'Next mole' }[step];
    }

    // ---- the mallet of the visitor ----

    function placeOf(event) {
      var frame = picture.getBoundingClientRect();
      return limit(Math.floor((event.clientX - frame.left) / frame.width * world.wide), 0, world.wide - 1);
    }
    // A blow while the lawn still slides counts as soon as it has stopped.
    function press(place) {
      if (isAsking()) strike(place);
      else if (step !== 'start' && time > round.shows && time < round.asks) early = place;
      else if (step === 'free') { goOn(); return; }
      draw();
    }

    function advance(seconds) {
      time += seconds;
      if (early !== null && isAsking()) strike(early);
      draw();
    }
    function draw() {
      var isUp = step === 'start' || time >= round.shows && time < round.shows + UP, wasHidden = next.style.visibility === 'hidden';
      lawn.setAttribute('transform', 'translate(' + placeX(lawnAt(round, time)).toFixed(2) + ' 0)');
      drawMole(placeX(round.mole), isUp ? 1 : smooth((time - round.struck[YOU] - STRIKE - 0.15) / 0.3));
      mallets.forEach(function (mallet, who) {
        var after = time - round.struck[who], lifted = smooth((after - LIFT) / 0.3);
        if (who === YOU && isAsking() && isAiming) mallet(placeX(aim), 1, 1);
        else if (!isStruck(who)) mallet(0, 0, 0);
        else mallet(placeX(round.blows[who]), Math.max(1 - after / STRIKE, lifted), 1 - lifted);
      });
      drawDistances(round, time);
      setText(message, messageText());
      rows.forEach(function (row, who) { row(scores[who], average(who)); });
      setText(next, nextText());
      next.style.visibility = isReady() ? '' : 'hidden';
      if (wasHidden && isReady() && isByKey) next.focus({ preventScroll: true });
      wake();
    }

    // ---- the page ----

    examplePage.heading(root, data.title, data.problem, 'Try it yourself, and then see what two small neural networks do.');
    panels = html(root, 'div', 'page-panels mole-panels');
    left = html(panels, 'section', 'page-panel mole-lawn');
    left.style.setProperty('--own', 'var(--orange)');
    picture = svg(left, 'svg', { 'class': 'mole-picture', viewBox: '0 0 600 380', role: 'button', tabindex: 0,
      'aria-label': 'A lawn and a mole. Left and right arrow keys move your mallet, the space bar hits.' });
    makeGround(picture);
    lawn = makeLawn(picture, SCALE * (2 * world.half + 1));
    drawMole = makeMole(picture);
    drawDistances = makeDistances(picture);
    mallets = [];
    [BLUE, GREEN, YOU].forEach(function (who) { mallets[who] = makeMallet(picture, COLOURS[who]); });       // the visitor's mallet lies on top
    picture.appendChild(message = svg(picture, 'text', { 'class': 'mole-message', x: 300, y: 42 }));
    end = html(left, 'div');
    end.hidden = true;
    html(end, 'p', 'mole-moral', data.follows);
    html(end, 'p', 'mole-note', data.tested);

    box = html(panels, 'section', 'page-panel mole-story');
    box.style.setProperty('--own', '#ffd23e');
    name = html(box, 'h2');
    story = examplePage.lesson(box);
    reason = html(box, 'p', 'mole-reason');
    reason.setAttribute('aria-live', 'polite');
    next = html(box, 'button', 'page-next');
    next.onclick = goOn;
    tell('Can you hit him?', 'In a moment he hides in the ground. First comes an easy round: neither the camera nor the grass moves.');

    right = examplePage.panel(panels, 'var(--blue)', 'Who hits him on the sliding lawn?', 'The number counts the hits. The bar shows how far beside the mole the blows land on average, to the right with the grass, to the left against it. No bar is best.');
    right.classList.add('mole-bars');
    right.hidden = true;
    rows = [
      makeRow(right, YOU, 'You', ''),
      makeRow(right, BLUE, 'The blue network', 'practised with shaking cameras'),
      makeRow(right, GREEN, 'The green network', 'practised with sliding lawns')
    ];
    (function (scale) {
      ['on the mole', 'as far as the grass slid'].forEach(function (text, part) { html(scale, 'span', '', text).style.left = trackPlace(part); });
    }(html(right, 'div', 'mole-scale')));
    examplePage.reference(root, ['In an experiment, two marks flashed inside a frame at the same place on the screen, one before and one after the frame moved. People saw them far apart, as if the frame had stood still: ' +
      'Özkan, Anstis, ’t Hart, Wexler and Cavanagh (2021), ',
      ['Paradoxical stabilization of relative position in moving frames', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8237653/'], ', PNAS.']);

    picture.addEventListener('pointerdown', function (event) { if (event.button === 0) { isByKey = false; press(placeOf(event)); } });
    picture.addEventListener('pointermove', function (event) {
      if (event.pointerType === 'touch') return;
      aim = placeOf(event);
      isAiming = true;
      if (isAsking()) draw();
    });
    picture.addEventListener('mousedown', function (event) { event.preventDefault(); });   // no focus frame after a click
    document.addEventListener('keydown', function (event) {
      var move = { ArrowLeft: -1, ArrowRight: 1 }[event.key], isBlow = event.key === ' ' || event.key === 'Enter' && document.activeElement === picture;
      // The hidden button may still have the focus.
      var isElsewhere = [picture, document.body, next].indexOf(document.activeElement) < 0;
      if (isElsewhere || !isAsking() || !move && !isBlow || event.ctrlKey || event.altKey || event.metaKey) return;
      event.preventDefault();
      if (move) aim = limit(aim + move, 0, world.wide - 1);
      else if (!event.repeat && isAiming) { isByKey = true; press(aim); return; }
      isAiming = true;
      draw();
    });
    wake = examplePage.frameLoop(isMoving, advance);
    draw();
  }

  return { show: show };
}());
