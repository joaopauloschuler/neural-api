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
  var FALL = 0.7;                                  // seconds in which a strip that leaves falls apart
  var PICTURES = 8;                                // of the last walks
  var SHORT = 0, LONG = 1, MEMORY = 2, TOO_LONG = 3, FREE = 4;       // the steps of the story, a walk each; then the visitor walks freely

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
      var cell = Math.floor(ratio * Math.max(11, Math.min(24, (window.innerHeight - (wide < 500 ? 570 : 390)) / rows, wide / (data.width + 3))));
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
    // view: world, camera (the place at the left edge), coming and part (the strip in work and how much of it is done), the dog's isLeft, frame, wag and words, isLost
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
        write('This network', side[0], size, small * 0.85, '#adb5bd', 'center');
        write(world.isRemembered(side[1]) ? 'remembers this' : 'is not shown this', side[0], 2.2 * size, small * 0.85, '#f8f9fa', 'center');
      });
      if (homeLeft < wide && homeLeft + homeWide > 0) {                             // the sign of the page, not of the network
        pen.fillStyle = '#c94f12';
        pen.fillRect(homeLeft, canvas.height - Math.round(1.4 * size), homeWide, Math.round(1.4 * size));
        write(view.isLost ? '⚑ HOME WAS HERE' : '⚑ YOUR HOME', homeLeft + homeWide / 2, canvas.height - 0.68 * size, small, '#fff', 'center');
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
    var isStill = examplePage.prefersStillness(), step = SHORT, chosen, world, walk;      // walk: what happened to the home since the visitor left it
    var direction = 0, aim = 0, part = 1, isDragging = false, isLeft = false, clock = 0;
    var tests = [{ steps: data.shortWalk, painter: FORGETFUL, same: data.short }, { steps: data.nearWalk, painter: FORGETFUL, same: data.near },
      { steps: data.nearWalk, painter: REMEMBERING, same: data.nearMemory }, { steps: data.farWalk, painter: REMEMBERING, same: data.farMemory }];
    var INTRODUCTIONS = [
      ['This is your home. First take a short walk.', 'You will see your home all the time.'],
      ['Now walk until you cannot see your home.', 'This network is shown only what is on the screen.'],
      ['Now a second network paints: it has a memory.', 'It practised like the first one, but it is also shown every strip that left the screen in the last ' + data.memory + ' steps.'],
      ['How far can you go with this memory?', 'It is the same network with memory. This time you walk ' + data.farWalk + ' steps away.'],
      ['Now walk where you like.', 'How far can you go and still find your home? Use the buttons or the arrow keys, or drag the street.']];
    var choice, panels, streetPanel, homePanel, row, message, distance, lesson, stage, next, walking, left, again, right, number, numberText, album, albumName, testBox, conclusion, wake;

    function newWalk() { walk = { farthest: 0, isBack: false, isOver: false, wasCut: false, wasGone: false, isLost: false, wasPainted: false, hadForgotten: false, changed: 0 }; }
    function goHome() {
      if (step !== FREE) chosen = tests[step].painter;
      world = makeWorld(data, painters[chosen]);
      direction = 0;
      part = 1;
      isDragging = false;
      newWalk();
      draw();
    }
    function isAtHome(place) { return place >= data.homeFirst && place < data.homeFirst + data.house; }
    // How many strips of the home pass the test.
    function countHome(test) {
      var count = 0, n;
      for (n = 0; n < data.house; n++) if (test(data.homeFirst + n)) count++;
      return count;
    }
    // Will the painter still be shown this strip when the way home brings it back onto the screen?
    function lastsForTheWayBack(place) {
      var steps = world.first > 0 ? world.first - place - 1 : place - data.width - world.first;
      return world.isOnScreen(place) || world.isRemembered(place) && world.time + steps - world.strip(place).leftAt <= data.memory;
    }

    // ---- walking ----

    function startStep() {
      var coming = direction > 0 ? world.first + data.width : world.first - 1;
      if (walk.isBack && !walk.isLost && direction * world.first >= 0) newWalk();
      if (isAtHome(coming) && world.strip(coming)) {
        walk.wasPainted = true;
        if (!world.isRemembered(coming)) walk.hadForgotten = true;
      }
      world.step(direction);
      isLeft = direction < 0;
      part = 0;
    }
    // Compares the home with the photo as soon as all of it is on the screen again. A walk is over where it began.
    function endStep() {
      var inView = countHome(world.isOnScreen);
      walk.farthest = Math.max(walk.farthest, Math.abs(world.first));
      if (inView < data.house) {
        walk.wasCut = true;
        walk.wasGone = walk.wasGone || inView === 0;
        return;
      }
      if (walk.wasCut) {
        walk.wasCut = false;
        walk.isBack = true;
        walk.changed = world.different();
        walk.isLost = walk.changed > 0;
      }
      if (world.first || walk.isOver) return;
      walk.isBack = walk.isOver = true;
      addPhoto();
      if (step !== FREE) tests[step].row.hidden = false;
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
    function isWalking() { return part < 1 || direction !== 0; }
    // Where a click leads: home, or away from it to the next multiple of the walk of the test.
    function aimOf(way) {
      if (world.first * way < 0) return 0;
      return way * data.nearWalk * (Math.floor(Math.abs(world.first) / data.nearWalk) + 1);
    }
    function walkTo(place) {
      isDragging = false;
      aim = place;
      direction = Math.sign(aim - world.first);
      draw();
    }
    function press(way) {
      if (direction !== way) return walkTo(aimOf(way));
      direction = 0;
      draw();
    }
    function pressNext() {
      if (isWalking()) while (isWalking()) advance(1 / PACE);
      else if (walk.isOver) {
        step++;
        goHome();
        if (step === FREE) right.focus({ preventScroll: true });
      } else walkTo(world.first ? 0 : tests[step].steps);
      if (matchMedia('(max-width: 820px)').matches) streetPanel.scrollIntoView();
    }

    // ---- the words ----

    function stepsText(count) { return count + (count === 1 ? ' step' : ' steps'); }
    // A strip in work does not count: the home is compared when all of it is painted.
    function homeInView() { return Math.min(countHome(world.isOnScreen), part < 1 && walk.wasCut ? data.house - 1 : data.house); }
    // Off the screen, not shown to the network, and something else stands there. Without the second it is a mistake in copying.
    function isGone() { return walk.isLost && walk.wasGone && walk.hadForgotten; }
    function messageText() {
      var inView = homeInView(), known = countHome(world.isRemembered), walkBack = isWalking() ? '' : ' Walk back!';
      if (walk.isLost) {
        if (inView < data.house) return 'Your home is lost. “Start again” brings it back.';
        return isGone() ? 'Your home is gone!' : 'Your home has changed!';
      }
      if (inView === data.house) {
        if (walk.isBack) return 'Your home is still there!';
        return walk.farthest || isWalking() ? 'You can still see your home.' + walkBack : INTRODUCTIONS[step][0];
      }
      if (inView && walk.hadForgotten) return 'The network paints this place again. Is it your home?';
      if (inView) return chosen === REMEMBERING ? 'The network remembers the pale strips.' : 'The network is not shown what leaves the screen.';
      if (chosen === FORGETFUL) return 'Your home has left the screen.' + walkBack;
      if (countHome(lastsForTheWayBack) === data.house) return 'The network still remembers your home.' + walkBack;
      return known === data.house ? 'The network will forget your home before you are back.' :
        known ? 'The network has begun to forget your home.' : 'The network has forgotten your home.';
    }
    function dogWords() {
      var inView = homeInView();
      if (isWalking()) return '';
      if (inView === data.house && walk.isBack) return walk.isLost ? (isGone() ? 'Not my home!' : 'Hm?') : 'Home!';
      return walk.isLost ? '' : walk.farthest ? 'Let’s go home!' : 'Walkies!';
    }
    function lessonText() {
      var home = walk.wasGone ? 'Your home' : 'A part of your home';
      if (walk.isLost && !walk.hadForgotten) return 'It was still in the memory, but the network made a mistake when it painted it again.';
      if (walk.isLost && chosen === FORGETFUL) return home + ' had left the screen, and this network is shown only the screen. So it painted something else there.';
      if (walk.isLost) return home + ' was off the screen for more than ' + data.memory + ' steps, the way back included. So the network had forgotten it and painted something else there.';
      if (walk.isBack && !walk.wasPainted) return 'It was on the screen all the time, so the network did not have to paint it again.';
      if (walk.isBack) return walk.hadForgotten ? 'This time the network painted the same home again by chance.' : 'It was still in the memory, so the network could paint it again.';
      if (!walk.farthest && !isWalking()) return INTRODUCTIONS[step][1];
      return chosen === FORGETFUL ? 'This network is shown only what is on the screen.' :
        'This network remembers a strip for ' + data.memory + ' steps after it left the screen. The way back counts, too.';
    }
    function nextText() {
      if (isWalking()) return 'Skip ahead';
      if (walk.isOver) return ['Next: a longer walk', 'Next: a network with memory', 'Next: a walk twice as long', 'Next: walk where you like'][step];
      return world.first ? 'Walk back home' : 'Walk ' + stepsText(tests[step].steps) + ' away';
    }
    function walkText(way) {
      if (direction === way) return '■ Stop';
      return world.first * way < 0 ? 'Walk home' : 'Walk ' + stepsText(Math.abs(aimOf(way) - world.first));
    }

    // ---- drawing ----

    function addPhoto() {
      var frame = html(album, 'span', walk.isLost ? 'is-other' : 'is-same');
      makePhoto(frame, world.housePixels(), 'After ' + stepsText(walk.farthest) + ' away and back: ' + (walk.isLost ? 'not your home' : 'your home'));
      html(frame, 'b', '', (walk.isLost ? '✗ ' : '✓ ') + stepsText(walk.farthest));
      html(frame, 'small', '', chosen === REMEMBERING ? 'with memory' : 'no memory');
      if (album.children.length > PICTURES) album.firstChild.remove();
    }
    function draw() {
      var far = Math.abs(world.first), isCompared = walk.isBack && homeInView() === data.house;
      stage.draw({ world: world, camera: world.first - (part < 1 ? (isLeft ? -1 : 1) * (1 - part) : 0), part: part,
        coming: part < 1 ? (isLeft ? world.first : world.first + data.width - 1) : null, isLeft: isLeft, isLost: walk.isLost,
        frame: isWalking() ? 1 + Math.floor(clock * 7) % 2 : 0, wag: isStill || walk.isLost && !isWalking() ? 0 : Math.floor(clock * 5) % 2, words: dogWords() });
      setText(message, messageText());
      setText(lesson, lessonText());
      setText(distance, far ? stepsText(far) + ' away' : '');
      setText(next, step === FREE ? '' : nextText());
      next.hidden = step === FREE;
      walking.hidden = choice[0].parentNode.parentNode.hidden = step !== FREE;
      setText(left, '◀ ' + walkText(-1));
      setText(right, walkText(1) + ' ▶');
      again.classList.toggle('page-play', walk.isLost && !isWalking());
      stage.canvas.classList.toggle('street-free', step === FREE);
      examplePage.press(choice, chosen);
      setText(number, isCompared ? HOUSE_PIXELS - walk.changed + ' of ' + HOUSE_PIXELS : '?');
      setText(numberText, isCompared ? 'pixels are the same after the walk' : 'Will it be the same after the walk?');
      albumName.hidden = !album.children.length;
      testBox.hidden = tests[SHORT].row.hidden;
      conclusion.hidden = tests[TOO_LONG].row.hidden;
      wake();
    }
    function isMoving() {
      var place;
      if (!isStill || isWalking()) return true;
      for (place = world.first - 30; place < world.first + data.width + 30; place++) if (world.strip(place) && !world.isOnScreen(place) && !world.isRemembered(place) && world.strip(place).fallen < FALL) return true;
      return false;
    }

    // ---- the page and its controls ----

    function walkButton(way) {
      var button = html(walking, 'button', 'street-walk');
      button.onclick = function () { press(way); };
      return button;
    }
    function wayOf(event) { return step !== FREE || event.altKey || event.ctrlKey || event.metaKey ? 0 : { ArrowLeft: -1, ArrowRight: 1 }[event.key] || 0; }
    function addDragging(canvas) {
      var from = null;
      canvas.onpointerdown = function (event) {
        if (step !== FREE) return;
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
    function addTest(test) {
      test.row = html(testBox, 'p', 'street-test');
      html(test.row, 'span', '', stepsText(test.steps) + ', ' + (test.painter === REMEMBERING ? 'with memory' : 'no memory'));
      html(test.row, 'b', '', test.same + ' of ' + data.homes);
      test.row.hidden = true;
    }

    examplePage.heading(root, data.title, data.problem, 'Here a small network paints. It practised on streets with ' + data.houses.toLocaleString('en-US') +
      ' different houses. One step brings one new strip, one pixel wide, onto the screen.');
    choice = examplePage.buttons(html(root, 'div', 'page-bar'), 'The network is shown', ['only the screen', 'the screen and the last ' + data.memory + ' steps'],
      function (n) { if (n !== chosen) { chosen = n; goHome(); } });
    panels = html(root, 'div', 'page-panels street-panels');
    streetPanel = html(panels, 'section', 'page-panel');
    streetPanel.style.setProperty('--own', 'var(--orange)');
    row = html(streetPanel, 'div', 'street-head');
    message = html(row, 'h2');
    message.setAttribute('aria-live', 'polite');
    distance = html(row, 'span');
    lesson = html(streetPanel, 'p', 'street-lesson');
    stage = makeStage(html(streetPanel, 'div'), data);
    addDragging(stage.canvas);
    next = html(streetPanel, 'button', 'page-next');
    next.onclick = pressNext;
    walking = html(streetPanel, 'div', 'street-buttons');
    left = walkButton(-1);
    again = html(walking, 'button', '', '↺ Start again');
    again.onclick = goHome;
    right = walkButton(1);
    conclusion = html(streetPanel, 'p', 'street-conclusion', data.conclusion);

    homePanel = examplePage.panel(panels, 'var(--blue)', 'Is your home still there?', 'This photo shows your home before the walk. The page compares every pixel.');
    row = html(homePanel, 'div', 'street-compare');
    makePhoto(html(row, 'span', 'street-frame'), makeWorld(data, painters[FORGETFUL]).housePixels(), 'The photo of your home');
    row = html(row, 'div');
    number = html(row, 'strong');
    numberText = html(row, 'p', 'street-number');
    albumName = html(homePanel, 'p', 'street-note', 'What stood there after your walks:');
    album = html(homePanel, 'div', 'street-album');
    testBox = html(homePanel, 'div');
    html(testBox, 'p', 'street-note', 'The program tested ' + data.homes + ' homes. The same home stood there after a walk away and back of');
    tests.forEach(addTest);
    examplePage.reference(root, ['Janelle Shane showed the same forgetting in an AI-generated game world: ',
      ['Minecraft with object impermanence', 'https://aiweirdness.com/minecraft-with-object-impermanence'], '.']);

    document.addEventListener('keydown', function (event) {
      if (!wayOf(event)) return;
      event.preventDefault();
      if (!event.repeat) press(wayOf(event));
    });
    window.addEventListener('resize', draw);
    wake = examplePage.frameLoop(isMoving, advance);
    goHome();
  }

  return { show: show };
}());
