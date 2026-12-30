// Shows a street that a network paints while the visitor walks: streetView.show(element, data) is the only entry.
// data is what StreetThatForgets.lpr writes. Painters and walks follow that program.
var streetView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText;
  var COLOURS = ['#9fdcf5', '#ffd95e', '#ff9ebb', '#9ede72', '#5fd0d6', '#b79af0', '#e0433a', '#2f62c9', '#0f8f86', '#8a5630',
    '#2b4a78', '#ffffff', '#3c3f4d', '#2fae4a', '#14714a', '#ff5fa8'];           // sky, 5 walls, 4 roofs, glass, white, dark, leaves, pine, flowers
  var FORGETFUL = 0, REMEMBERING = 1;              // the two painters
  var PAVEMENT = 5;                                // its height, in pixels of the street
  var PACE = 7, HURRY = 18;                        // steps in a second: walking, and following a finger
  var TAP = 0.4, FALL = 0.7;                       // seconds: a longer press ends when it is let go; a strip that leaves falls apart
  var PICTURES = 6;                                // of the last walks

  // ---- the network and its street ----

  // Paints a strip as the program does: from the strips on the screen and the remembered ones, one pixel after the other, from the ground up.
  function makePainter(data, stored) {
    var toNumbers = exampleNet.load(stored.strip), look = exampleNet.load(stored.screen), chooseColour = exampleNet.load(stored.brush);
    var one = new Float32Array(data.height * data.colors), nothing = numbers([]), seen = new Float32Array((data.width + stored.ahead) * nothing.length);
    var around = new Float32Array(one.length + data.context);                     // the pixels of the strip so far, and what the screen says about the next one

    function numbers(pixels) {
      one.fill(0);
      pixels.forEach(function (colour, y) { one[y * data.colors + colour] = 1; });
      return toNumbers(one).slice();
    }
    function makeStrip(pixels) { return { pixels: pixels, numbers: numbers(pixels), leftAt: -Infinity, fallen: 0 }; }
    // slots: the strips on the screen in walking direction, then the remembered ones. draw(chances) picks a colour.
    function paint(slots, draw) {
      var pixels = [], context, n, y;
      for (n = 0; n < seen.length / nothing.length; n++) seen.set(slots[n] ? slots[n].numbers : nothing, n * nothing.length);
      context = look(seen);
      around.fill(0);
      for (y = 0; y < data.height; y++) {
        around.set(context.subarray(y * data.context, (y + 1) * data.context), one.length);
        pixels.push(draw(chooseColour(around), y));
        around[y * data.colors + pixels[y]] = 1;
      }
      return makeStrip(pixels);
    }
    return { ahead: stored.ahead, makeStrip: makeStrip, paint: paint };
  }

  // Draws a colour by chance; likely colours come even more often than the network says, as in the program.
  function drawColour(chances, temperature) {
    var weights = Array.from(chances, function (chance) { return Math.pow(Math.max(1e-12, chance), 1 / temperature); });
    var luck = Math.random() * weights.reduce(function (sum, weight) { return sum + weight; }, 0), colour = 0;
    while (colour < weights.length - 1 && luck >= weights[colour]) luck -= weights[colour++];
    return colour;
  }

  // The street of one walk. Only the strips on the screen, and those that the painter remembers, exist for the painter.
  function makeWorld(data, painter) {
    var strips = new Map(), world = { first: 0, time: 0, strip: function (place) { return strips.get(place); }, isRemembered: isRemembered, isOnScreen: isOnScreen,
      step: step, housePixels: housePixels, different: different }, home = examplePage.bytes(data.home), photo, place;

    function isOnScreen(place) { return place >= world.first && place < world.first + data.width; }
    function isRemembered(place) {
      var strip = strips.get(place);
      return painter.ahead > 0 && !!strip && world.time - strip.leftAt <= data.memory;
    }
    // One step to the right (1) or to the left (-1): one strip comes in, another one leaves.
    function step(direction) {
      var coming = direction > 0 ? world.first + data.width : world.first - 1, slots = [], n;
      for (n = data.width; n > 0; n--) slots.push(strips.get(coming - direction * n));
      for (n = 0; n < painter.ahead && isRemembered(coming + direction * n); n++) slots.push(strips.get(coming + direction * n));
      strips.set(coming, painter.paint(slots, function (chances) { return drawColour(chances, data.temperature); }));
      world.first += direction;
      world.time++;
      strips.get(coming - direction * data.width).leftAt = world.time;
    }
    function housePixels() {
      var pixels = [], n;
      for (n = 0; n < data.house; n++) pixels.push(strips.get(data.homeFirst + n).pixels);
      return pixels;
    }
    // How many pixels at the address of the home are not those of the photo.
    function different() {
      return housePixels().reduce(function (sum, pixels, n) { return sum + pixels.filter(function (colour, y) { return colour !== photo[n][y]; }).length; }, 0);
    }
    for (place = 0; place < data.width; place++) strips.set(place, painter.makeStrip(Array.from(home.subarray(place * data.height, (place + 1) * data.height))));
    photo = housePixels();
    return world;
  }

  // ---- the picture ----

  var DOG = [
    '.................bbbb.....',
    '................bbbbbb....',
    'b..............ddbbbwkb...',
    'bb.............dddbbbbbbkk',
    '.bb............dddbbbbbbbb',
    '..bb...........dddbbbbbb..',
    '..bbbbbbbbbbbbbbddbbb.....',
    '..bbbbbbbbbbbbbbrrrr......',
    '..bbbbbbbbbbbbbbbbbb......',
    '..bbbbbbbbbbbbbbbbbb......',
    '..bbbwwwwwwwwwwbbbbb......'];
  var LEGS = [['..bbb.bbb.....bbb.bbb.....', '..bb..bb......bb..bb......', '..ww..ww......ww..ww......'],
    ['..bbbbbb......bbbbbb......', '.bb....bb....bb....bb.....', '.ww....ww....ww....ww.....'],
    ['...bbbb........bbbb.......', '...bbbb........bbbb.......', '...wwww........wwww.......']];
  var COAT = { b: '#a8622c', d: '#5e3213', w: '#fff3dc', k: '#1c1410', r: '#2f7de0' };

  // Draws the dog with the middle of its feet at x, y. frame: one of LEGS; wag: 0 or 1.
  function drawDog(pen, x, y, size, isLeft, frame, wag) {
    var rows = DOG.concat(LEGS[frame]), wide = rows[0].length;
    rows.forEach(function (row, j) {
      var i, at;
      for (i = 0; i < wide; i++) {
        if (row[i] === '.') continue;
        at = wag && i < 3 && j < 6 ? i + (5 - j) * 0.5 : i;                       // the tail stands up
        pen.fillStyle = COAT[row[i]];
        pen.fillRect(Math.round(x + (isLeft ? wide / 2 - at - 1 : at - wide / 2) * size), y - (rows.length - j) * size, size, size);
      }
    });
  }

  function drawStrip(pen, pixels, x, ground, size, count) {
    var from = 0, y;
    for (y = 1; y <= count; y++) {
      if (y < count && pixels[y] === pixels[from]) continue;
      pen.fillStyle = COLOURS[pixels[from]];
      pen.fillRect(x, ground - y * size, size, (y - from) * size);
      from = y;
    }
  }

  // A photo of strips, one point for each pixel.
  function makePhoto(parent, strips, name) {
    var canvas = html(parent, 'canvas', 'street-photo');
    canvas.width = strips.length;
    canvas.height = strips[0].length;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', name);
    strips.forEach(function (pixels, x) { drawStrip(canvas.getContext('2d'), pixels, x, canvas.height, 1, canvas.height); });
  }

  // The stage: the screen in the middle, and beside it what is off the screen. draw(view) shows the world.
  function makeStage(parent, data) {
    var canvas = html(parent, 'canvas', 'street-stage'), pen = canvas.getContext('2d'), rows = data.height + PAVEMENT, stage = { canvas: canvas, cell: 1, draw: draw };

    function measure() {
      var ratio = window.devicePixelRatio || 1, wide = parent.clientWidth;
      var cell = Math.floor(ratio * Math.max(11, Math.min(24, (window.innerHeight - 352) / rows, wide / (data.width + 3))));
      if (canvas.width !== Math.round(wide * ratio) || canvas.height !== rows * cell) {
        canvas.width = Math.round(wide * ratio);
        canvas.height = rows * cell;
        canvas.style.height = rows * cell / ratio + 'px';
      }
      stage.cell = cell / ratio;
      return cell;
    }
    // A strip that has just left falls down and fades away.
    function drawFalling(strip, x, ground, size) {
      var part = strip.fallen / FALL, y;
      if (part >= 1) return;
      pen.globalAlpha = 1 - part;
      for (y = 0; y < data.height; y++) {
        pen.fillStyle = COLOURS[strip.pixels[y]];
        pen.fillRect(x, Math.min(ground - size, ground - (y + 1) * size + part * part * size * (6 + y * 7 % 11)), size, size);
      }
      pen.globalAlpha = 1;
    }
    function write(text, x, y, size, colour, align) {
      pen.font = '700 ' + Math.round(size) + 'px system-ui,"Segoe UI",sans-serif';
      pen.textAlign = align;
      pen.textBaseline = 'middle';
      pen.fillStyle = colour;
      pen.fillText(text, x, y);
    }
    function drawBubble(words, x, y, size) {
      var wide;
      pen.font = '700 ' + Math.round(size) + 'px system-ui,"Segoe UI",sans-serif';
      wide = pen.measureText(words).width + size * 1.2;
      x = Math.min(x, canvas.width - wide - size * 0.3);
      pen.fillStyle = '#fff';
      pen.beginPath();
      pen.roundRect(x, y - size, wide, 2 * size, size * 0.6);
      pen.fill();
      pen.beginPath();
      pen.moveTo(x + size * 0.2, y - size * 0.4);
      pen.lineTo(x - size * 0.8, y + size * 0.3);
      pen.lineTo(x + size * 0.2, y + size * 0.5);
      pen.fill();
      write(words, x + wide / 2, y + size * 0.05, size, '#1c2126', 'center');
    }
    // view: world, camera (the place at the left edge), coming and part (the strip in work and how much of it is done), the dog's isLeft, frame, wag and words
    function draw(view) {
      var size = measure(), world = view.world, wide = canvas.width, ground = data.height * size, left = Math.round((wide - data.width * size) / 2), right = left + data.width * size;
      var beside = Math.ceil(left / size) + 1, place, x, strip, count, homeLeft = left + Math.round((data.homeFirst - view.camera) * size), homeWide = data.house * size;
      var small = Math.max(12 * size / stage.cell, size * 0.95), dogSize = Math.max(1, Math.round(size * 0.235));
      pen.fillStyle = '#15181b';
      pen.fillRect(0, 0, wide, canvas.height);
      pen.fillStyle = '#23272b';
      pen.fillRect(left, 0, right - left, ground);
      for (place = Math.floor(view.camera) - beside; place <= view.camera + data.width + beside; place++) {
        strip = world.strip(place);
        x = left + Math.round((place - view.camera) * size);
        if (!strip) continue;
        if (place === view.coming || world.isOnScreen(place)) {
          count = place === view.coming ? Math.floor(view.part * data.height) : data.height;
          if (count) drawStrip(pen, strip.pixels, x, ground, size, count);
          if (count < data.height) { pen.fillStyle = '#fff'; pen.fillRect(x, ground - (count + 1) * size, size, size); }
        } else if (world.isRemembered(place)) {
          pen.globalAlpha = 0.55 - 0.4 * (world.time - strip.leftAt) / data.memory;
          drawStrip(pen, strip.pixels, x, ground, size, data.height);
          pen.globalAlpha = 1;
        } else drawFalling(strip, x, ground, size);
      }
      pen.fillStyle = '#3a4046';
      pen.fillRect(0, ground, wide, canvas.height - ground);
      pen.fillStyle = '#8f979f';
      pen.fillRect(left, ground, right - left, canvas.height - ground);
      pen.fillStyle = '#b9c0c6';
      pen.fillRect(left, ground, right - left, Math.ceil(size / 4));
      if (left > 6.5 * size) [[left / 2, world.first - 1], [right + left / 2, world.first + data.width]].forEach(function (side) {
        write('Off the screen:', side[0], size, small * 0.85, '#adb5bd', 'center');
        write(world.isRemembered(side[1]) ? 'remembered' : 'nothing', side[0], 2.2 * size, small * 0.85, '#f8f9fa', 'center');
      });
      if (homeLeft < wide && homeLeft + homeWide > 0) {                             // the sign of the page, not of the network
        pen.fillStyle = '#c94f12';
        pen.fillRect(homeLeft, canvas.height - Math.round(1.4 * size), homeWide, Math.round(1.4 * size));
        write('⚑ YOUR HOME', homeLeft + homeWide / 2, canvas.height - 0.68 * size, small, '#fff', 'center');
      } else write(homeLeft < 0 ? '◀ home' : 'home ▶', homeLeft < 0 ? size / 2 : wide - size / 2, canvas.height - 0.68 * size, small, '#ffb48c', homeLeft < 0 ? 'left' : 'right');
      pen.strokeStyle = '#f8f9fa';
      pen.lineWidth = Math.max(2, Math.round(size / 6));
      pen.strokeRect(left, pen.lineWidth / 2, right - left, canvas.height - pen.lineWidth);
      drawDog(pen, Math.round(wide / 2), canvas.height - Math.round(1.45 * size), dogSize, view.isLeft, view.frame, view.wag);
      if (view.words) drawBubble(view.words, wide / 2 + 14 * dogSize + size * 0.7, ground + 1.6 * size, small * 1.15);
    }
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'A street of houses and trees in 16 colours, and a dog that walks along it');
    return stage;
  }

  // ---- the page ----

  function show(root, data) {
    var painters = data.painters.map(function (stored) { return makePainter(data, stored); }), HOUSE_PIXELS = data.house * data.height;
    var tallies = painters.map(function () { return { walks: 0, same: 0 }; }), isStill = examplePage.prefersStillness();
    var chosen = FORGETFUL, world, walk;           // walk: what happened to the home since it was last whole and in view
    var direction = 0, aim = 0, part = 1, isDragging = false, isLeft = false, clock = 0, pressed = null;
    var choice, panels, streetPanel, homePanel, row, message, distance, stage, left, again, right, number, numberText, testText, albumName, luckText, lesson, wake;

    function newWalk(isBack) { walk = { isBack: isBack, wasCut: false, wasGone: false, isLost: false, hadForgotten: false, changed: 0 }; }
    function goHome() {
      world = makeWorld(data, painters[chosen]);
      direction = 0;
      part = 1;
      isDragging = false;
      newWalk(false);
      draw();
    }
    function isAtHome(place) { return place >= data.homeFirst && place < data.homeFirst + data.house; }
    // How many strips of the home pass the test, isOnScreen or isRemembered of the world.
    function countHome(test) {
      var count = 0, n;
      for (n = 0; n < data.house; n++) if (test(data.homeFirst + n)) count++;
      return count;
    }

    // ---- walking ----

    function startStep() {
      var coming = direction > 0 ? world.first + data.width : world.first - 1;
      if (isAtHome(coming) && world.strip(coming) && !world.isRemembered(coming)) walk.hadForgotten = true;
      world.step(direction);
      isLeft = direction < 0;
      part = 0;
    }
    // Compares the home with the photo as soon as all of it is on the screen again.
    function endStep() {
      var inView = countHome(world.isOnScreen), tally = tallies[chosen], wasLost = walk.isLost;
      if (inView < data.house) {
        walk.wasCut = true;
        walk.wasGone = walk.wasGone || inView === 0;
        return;
      }
      if (!walk.wasCut) return;
      walk.wasCut = false;
      walk.changed = world.different();
      walk.isLost = walk.changed > 0;
      if (walk.wasGone && !wasLost) {              // a walk that starts at another home does not count
        tally.walks++;
        if (!walk.isLost) tally.same++;
        addPhoto(tally);
      }
      if (!walk.isLost) newWalk(true);
    }
    function advance(seconds) {
      var place;
      clock += seconds;
      for (place = world.first - 60; place < world.first + data.width + 60; place++) if (world.strip(place) && !world.isOnScreen(place)) world.strip(place).fallen += seconds;
      if (part < 1) {
        part = Math.min(1, part + seconds * (isDragging ? HURRY : PACE));
        if (part === 1) endStep();
      }
      if (part === 1 && direction) {
        if (isDragging) direction = Math.sign(aim - world.first);
        else if (world.first === aim) direction = 0;
        if (direction) startStep();
      }
      draw();
    }
    // Where a tap leads: home, or away from it to the next multiple of the walk of the test.
    function aimOf(way) {
      if (world.first * way < 0) return 0;
      return way * data.nearWalk * (Math.floor(Math.abs(world.first) / data.nearWalk) + 1);
    }
    function press(way) {
      isDragging = false;
      pressed = clock;
      if (direction === way) stop();
      else {
        direction = way;
        aim = aimOf(way);
      }
      draw();
    }
    function release() {
      if (pressed !== null && clock - pressed > TAP && !isDragging) stop();
      pressed = null;
      draw();
    }
    function stop() { direction = 0; }

    // ---- the words ----

    function stepsText(count) { return count + (count === 1 ? ' step' : ' steps'); }
    // A strip in work does not count: the home is compared when all of it is painted.
    function homeInView() { return Math.min(countHome(world.isOnScreen), part < 1 && walk.wasCut ? data.house - 1 : data.house); }
    // Off the screen and out of the memory, and another one stands there. Without the second it is a mistake in copying.
    function isGone() { return walk.isLost && walk.wasGone && walk.hadForgotten; }
    function messageText() {
      var inView = homeInView(), known = countHome(world.isRemembered), ofPixels = ' of ' + HOUSE_PIXELS + ' pixels';
      if (walk.isLost) {
        if (inView < data.house) return (isGone() ? 'Your home is lost.' : 'Your home has changed.') + ' “Start again” brings it back.';
        if (isGone()) return 'Your home is gone! ' + walk.changed + ofPixels + ' are different.';
        return (walk.wasGone ? 'Your home' : 'The part you lost') + ' came back different: ' + walk.changed + ofPixels + '.';
      }
      if (inView === data.house) return walk.isBack ? 'Your home is still here: all ' + HOUSE_PIXELS + ' pixels are the same.' : 'This is your home. Walk away until you cannot see it.';
      if (inView && walk.hadForgotten) return 'The network paints this place anew. Is it your home?';
      if (inView) return chosen === REMEMBERING ? 'The network remembers what turns pale.' : 'What leaves the screen is gone at once.';
      if (chosen === FORGETFUL) return 'For the network your home is no more. Walk back!';
      return known === data.house ? 'The network still remembers your home. Walk back!' :
        known ? 'The network has begun to forget your home.' : 'The network has forgotten your home. Walk back!';
    }
    function dogWords() {
      var inView = homeInView();
      if (direction) return '';
      if (inView === data.house) return walk.isLost ? (isGone() ? 'Not my home!' : 'Hm?') : walk.isBack ? 'Home!' : 'Walkies!';
      return inView || walk.isLost ? '' : 'Let’s go home!';
    }
    function lessonText() {
      if (chosen === REMEMBERING && walk.isLost && walk.hadForgotten) return 'You were away for longer than the memory of ' + data.memory + ' steps. What is older does not exist for this network.';
      if (chosen === REMEMBERING && walk.isLost) return 'The strips were still in its memory, but the network made a mistake when it painted them again.';
      if (chosen === REMEMBERING) return 'With this memory a strip still exists for ' + data.memory + ' steps after it has left the screen. What is older does not exist for this network.';
      if (!tallies[FORGETFUL].walks && !isGone()) return 'All that this network gets is what is on the screen.';
      return 'What is not on the screen does not exist for this network, so it invents it anew.' + (!tallies[REMEMBERING].walks ? ' Now give it a memory.' : '');
    }
    function testWords() {
      var walked = data.nearWalk + ' steps away and back';
      if (chosen === FORGETFUL) return 'In the program’s test, with ' + data.homes + ' homes and ' + walked + ': ' + data.near + ' of ' + data.homes + '.';
      return 'In the program’s test, with ' + data.homes + ' homes: ' + data.nearMemory + ' of ' + data.homes + ' after ' + walked + ', ' + data.farMemory + ' of ' + data.homes + ' after ' + data.farWalk + ' steps away and back.';
    }

    // ---- drawing ----

    function addPhoto(tally) {
      var frame = html(tally.album, 'span', walk.isLost ? 'is-other' : 'is-same');
      makePhoto(frame, world.housePixels(), 'After walk ' + tally.walks + (walk.isLost ? ': not your home' : ': your home'));
      html(frame, 'b', '', walk.isLost ? '✗' : '✓');
      if (tally.album.children.length > PICTURES) tally.album.firstChild.remove();
    }
    function draw() {
      var tally = tallies[chosen], far = Math.abs(world.first), isWalking = part < 1 || direction !== 0;
      stage.draw({ world: world, camera: world.first - (part < 1 ? (isLeft ? -1 : 1) * (1 - part) : 0), part: part,
        coming: part < 1 ? (isLeft ? world.first : world.first + data.width - 1) : null, isLeft: isLeft,
        frame: isWalking ? 1 + Math.floor(clock * 7) % 2 : 0, wag: isStill || (walk.isLost && !isWalking) ? 0 : Math.floor(clock * 5) % 2, words: dogWords() });
      setText(message, messageText());
      setText(distance, far ? stepsText(far) + ' from home' : isGone() ? 'Not home' : 'At home');
      setText(left, direction < 0 ? '■ Stop' : world.first > 0 ? '◀ Walk home' : '◀ Walk');
      setText(right, direction > 0 ? '■ Stop' : world.first < 0 ? 'Walk home ▶' : 'Walk ▶');
      again.classList.toggle('page-play', walk.isLost && !isWalking);
      examplePage.press(choice, chosen);
      setText(number, tally.walks ? tally.same + ' of ' + tally.walks : '?');
      setText(numberText, tally.walks ? (tally.walks === 1 ? 'walk' : 'walks') + ' led back to your home' : 'Will you find your home again?');
      setText(testText, tally.walks ? testWords() : '');
      tallies.forEach(function (one) { one.album.hidden = one !== tally; });
      albumName.hidden = luckText.hidden = !tally.walks;
      setText(lesson, lessonText());
      wake();
    }
    function isMoving() {
      var place;
      if (!isStill || part < 1 || direction) return true;
      for (place = world.first - 30; place < world.first + data.width + 30; place++) if (world.strip(place) && !world.isOnScreen(place) && !world.isRemembered(place) && world.strip(place).fallen < FALL) return true;
      return false;
    }

    // ---- the page and its controls ----

    function walkButton(way) {
      var button = html(row, 'button', 'street-walk');
      button.onpointerdown = function (event) { if (event.button === 0) press(way); };
      button.onpointerup = button.onpointercancel = button.onpointerleave = release;
      button.onclick = function (event) { if (event.detail === 0) { press(way); pressed = null; } };      // the keyboard, or a screen reader
      button.oncontextmenu = function (event) { event.preventDefault(); };
      return button;
    }
    function wayOf(event) { return event.altKey || event.ctrlKey || event.metaKey ? 0 : { ArrowLeft: -1, ArrowRight: 1 }[event.key] || 0; }
    function addDragging(canvas) {
      var from = null;
      canvas.onpointerdown = function (event) {
        from = { x: event.clientX, first: world.first };
        canvas.setPointerCapture(event.pointerId);
      };
      canvas.onpointermove = function (event) {
        if (!from) return;
        aim = from.first - Math.round((event.clientX - from.x) / stage.cell);
        if (aim === world.first && !isDragging) return;
        isDragging = true;
        if (part === 1) direction = Math.sign(aim - world.first);
        draw();
      };
      canvas.onpointerup = canvas.onpointercancel = function () { from = null; };
    }

    examplePage.heading(root, 'A street that forgets what you do not look at', 'A small neural network paints this street while you walk, one strip after the other. Walk away from your home, then come back.');
    choice = examplePage.buttons(html(root, 'div', 'page-bar'), 'Its memory', ['None', 'The last ' + data.memory + ' steps'], function (n) { if (n !== chosen) { chosen = n; goHome(); } });
    panels = html(root, 'div', 'page-panels street-panels');
    streetPanel = html(panels, 'section', 'page-panel');
    streetPanel.style.setProperty('--own', 'var(--orange)');
    row = html(streetPanel, 'div', 'street-head');
    message = html(row, 'h2');
    message.setAttribute('aria-live', 'polite');
    distance = html(row, 'span');
    stage = makeStage(html(streetPanel, 'div'), data);
    addDragging(stage.canvas);
    row = html(streetPanel, 'div', 'street-buttons');
    left = walkButton(-1);
    again = html(row, 'button', '', '↺ Start again');
    again.onclick = goHome;
    right = walkButton(1);

    homePanel = examplePage.panel(panels, 'var(--blue)', 'Is your home still there?', 'The photo is from before the walk. The page compares every pixel.');
    row = html(homePanel, 'div', 'street-compare');
    makePhoto(html(row, 'span', 'street-frame'), makeWorld(data, painters[chosen]).housePixels(), 'The photo of your home');
    row = html(row, 'div');
    number = html(row, 'strong');
    numberText = html(row, 'p', 'street-number');
    testText = html(row, 'p', 'street-note');
    lesson = examplePage.lesson(homePanel);
    albumName = html(homePanel, 'p', 'street-note', 'What stood there after your last walks:');
    tallies.forEach(function (tally) { tally.album = html(homePanel, 'div', 'street-album'); });
    luckText = html(homePanel, 'p', 'street-note', 'It learned from streets with ' + data.houses.toLocaleString('en-US') + ' different houses. It draws every pixel by chance. To paint your home again without seeing it, it would need a lot of luck.');
    examplePage.reference(root, ['Janelle Shane showed the same forgetting in an AI-generated game world: ',
      ['Minecraft with object impermanence', 'https://aiweirdness.com/minecraft-with-object-impermanence'], '.']);

    document.addEventListener('keydown', function (event) {
      if (!wayOf(event)) return;
      event.preventDefault();
      if (!event.repeat) press(wayOf(event));
    });
    document.addEventListener('keyup', function (event) { if (wayOf(event)) release(); });
    window.addEventListener('resize', draw);
    wake = examplePage.frameLoop(isMoving, advance);
    goHome();
  }

  return { show: show };
}());
