// Replays the walks of two robots through a house, seen from above: robotView.show(element, data) is the only entry.
// data is what PageData of CuriousRobot.lpr writes. "Step 5" is the moment after the fifth move.
var robotView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText, bytes = examplePage.bytes;
  var CELL = 50, LEFT = 10, TOP = 26, WIDTH = 320, HEIGHT = 436, FACE = 15;   // the picture; FACE is the visible height of a wall
  var COLUMNS = 6, ROWS = 8, PIXELS = 64, MIDDLE = 3, LAST_ROOM = 6;          // a wall runs between the columns 2 and 3
  var CHAPTER_ENDS = [150, 1000], CHAPTER_SECONDS = 13, MOMENT_SECONDS = 2;   // the replay stands still at a moment
  var LOOKS_PER_SECOND = 6, FLICKER = 14, FULL_METER = 150, MAX_PIXEL_RATIO = 2;
  var FLOORS = ['', '#cfd3da', '#ddd6c4', '#d3c6b4', '#c6dad8', '#d3cce0', '#cbdcc4'], WALL = '#7b8594', WALL_FACE = '#59626f';
  var ROBOTS = [
    { key: 'static', name: 'static', colour: 'var(--orange)', title: 'A TV with static', rule: 'Every look brings new noise.' },
    { key: 'frozen', name: 'a frozen picture', colour: 'var(--blue)', title: 'A TV with a frozen picture', rule: 'Every look brings the same noise.' }
  ];

  function numberText(n) { return n.toLocaleString('en'); }
  function percentText(share) { return share > 0 && share < 0.005 ? '<1 %' : Math.round(100 * share) + ' %'; }
  // A number from 0 to 1 that looks random and is the same at every call.
  function scatter(n) { var x = Math.sin(n * 12.9898 + 4.1) * 43758.5453; return x - Math.floor(x); }
  function centreX(square) { return LEFT + (square.column + 0.5) * CELL; }
  function centreY(square) { return TOP + (square.row + 0.5) * CELL; }

  function roomAt(house, row, column) {
    return house.squares.find(function (square) { return square.row === row && (square.column < MIDDLE) === (column < MIDDLE); }).room;
  }

  // The squares in the order of ReadHouse in CuriousRobot.lpr, and the furniture.
  function readHouse(data) {
    var house = { lines: data.house, squares: [], furniture: [] }, row, column, sign, place;
    function isSameRoom(a, b) { return roomAt(house, a.row, a.column) === roomAt(house, b.row, b.column); }
    for (row = 0; row < ROWS; row++) for (column = 0; column < COLUMNS; column++) {
      sign = data.house[2 * row + 1][2 * column + 1];
      place = { row: row, column: column };
      if (sign === '#') { house.furniture.push(place); continue; }
      place.room = data.rooms[house.squares.length];
      if (sign === 'S') house.start = house.squares.length;
      if (sign === 'T') house.tv = house.squares.length;
      house.squares.push(place);
    }
    // The light at a piece of furniture goes on with the first square next to it.
    house.furniture.forEach(function (item) {
      item.neighbours = house.squares.filter(function (square) {
        return Math.abs(square.row - item.row) + Math.abs(square.column - item.column) === 1 && isSameRoom(square, item);
      });
    });
    return house;
  }

  // squares[n] is where the robot is after step n; firstAt[square] is the step of its first visit.
  function readWalk(robot, house) {
    var walk = { squares: [house.start].concat(Array.from(bytes(robot.squares))), pay: bytes(robot.pay), firstAt: house.squares.map(function () { return Infinity; }) };
    walk.squares.forEach(function (square, step) { walk.firstAt[square] = Math.min(walk.firstAt[square], step); });
    walk.lastRoomAt = Math.min.apply(null, walk.firstAt.filter(function (step, square) { return house.squares[square].room === LAST_ROOM; }));
    return walk;
  }

  // What the robot did in its first steps: visits of each square, rooms seen, share of the time at the TV.
  function summary(walk, house, steps) {
    var visits = house.squares.map(function () { return 0; }), rooms = new Set(), n;
    for (n = 1; n <= steps; n++) visits[walk.squares[n]]++;
    walk.firstAt.forEach(function (step, square) { if (step <= steps) rooms.add(house.squares[square].room); });
    return { visits: visits, looks: visits[house.tv], share: visits[house.tv] / Math.max(1, steps), rooms: rooms.size };
  }

  // A part of the walk that plays in about CHAPTER_SECONDS and stands still at each moment.
  function makeChapter(from, to, moments) {
    var rate = (to - from) / CHAPTER_SECONDS, inside = moments.filter(function (step) { return step > from && step <= to; });
    return {
      rate: rate,
      seconds: CHAPTER_SECONDS + inside.length * MOMENT_SECONDS,
      // The step at a time of the replay, with its fraction. moment is the part of the standstill that is over, or null.
      at: function (seconds) {
        var i, start;
        for (i = 0; i < inside.length; i++) {
          start = (inside[i] - from) / rate + i * MOMENT_SECONDS;
          if (seconds < start) break;
          if (seconds < start + MOMENT_SECONDS) return { step: inside[i], moment: (seconds - start) / MOMENT_SECONDS };
        }
        return { step: Math.min(to, from + (seconds - i * MOMENT_SECONDS) * rate), moment: null };
      }
    };
  }

  function box(pen, x, y, width, height, radius, colour) {
    pen.fillStyle = colour;
    pen.beginPath();
    pen.roundRect(x, y, width, height, radius);
    pen.fill();
  }

  function disc(pen, x, y, radius, colour) {
    pen.fillStyle = colour;
    pen.beginPath();
    pen.arc(x, y, radius, 0, 7);
    pen.fill();
  }

  // The furniture by its place in the house, "row,column". Each draws in a cell from 0,0 to 50,50.
  var FURNITURE = {
    '0,0': function (pen) {                                    // a bed, which reaches into the next cell
      box(pen, 6, 8, 38, 88, 5, '#7a5238'); box(pen, 9, 14, 32, 78, 4, '#f4f1ea'); box(pen, 13, 18, 24, 14, 5, '#fff');
      box(pen, 9, 38, 32, 54, 4, '#8267b5'); box(pen, 9, 38, 32, 9, 3, '#a893d1');
    },
    '1,0': function () {},
    '1,4': function (pen) {                                    // a table with a cake
      disc(pen, 25, 29, 21, 'rgba(0,0,0,.15)'); disc(pen, 25, 26, 21, '#fff'); disc(pen, 25, 26, 17, '#f3e3e6');
      box(pen, 13, 18, 24, 15, 4, '#d9668a'); box(pen, 13, 16, 24, 7, 4, '#ffe9ef');
      [18, 25, 32].forEach(function (x) { box(pen, x - 1, 8, 2, 9, 1, '#6aa9e0'); disc(pen, x, 7, 2, '#ffb92e'); });
    },
    '3,4': function (pen) {                                    // a desk with a book and a lamp
      box(pen, 3, 14, 44, 30, 3, '#6d4a33'); box(pen, 3, 12, 44, 25, 3, '#96694a');
      box(pen, 9, 17, 13, 15, 1, '#fff'); box(pen, 22, 17, 13, 15, 1, '#eee8da'); disc(pen, 40, 20, 5, '#ffd76a');
    },
    '4,1': function (pen) {                                    // a bath tub with a duck
      box(pen, 3, 12, 44, 32, 14, '#fff'); box(pen, 8, 17, 34, 22, 10, '#8fd0ea');
      disc(pen, 30, 28, 5, '#ffcf33'); disc(pen, 34, 23, 3.4, '#ffcf33'); box(pen, 36, 22, 4, 2, 1, '#e8791e');
    },
    '5,2': function (pen) {                                    // an armchair
      box(pen, 5, 8, 40, 36, 9, '#3f7e6c'); box(pen, 12, 18, 26, 22, 5, '#5da890'); box(pen, 12, 10, 26, 8, 4, '#4d9480');
    },
    '6,0': function (pen) {                                    // the TV; drawScreen adds the picture
      box(pen, 5, 36, 38, 11, 2, '#7a5238');
      pen.strokeStyle = '#2c323a'; pen.lineWidth = 2; pen.beginPath(); pen.moveTo(14, -4); pen.lineTo(24, 7); pen.lineTo(35, -4); pen.stroke();
      box(pen, 2, 5, 45, 33, 5, '#2c323a');
    },
    '6,4': function (pen) {                                    // a kitchen table with chairs
      box(pen, 0, 19, 9, 17, 3, '#b0793f'); box(pen, 41, 19, 9, 17, 3, '#b0793f');
      box(pen, 7, 11, 36, 33, 4, '#8a5a30'); box(pen, 7, 9, 36, 30, 4, '#c98f52'); disc(pen, 25, 24, 9, '#fff'); disc(pen, 22, 23, 3.4, '#d8413f'); disc(pen, 27, 25, 3.4, '#6fae3c');
    }
  };

  function drawFloors(pen, house) {
    var row, column, x, y, room;
    for (row = 0; row < ROWS; row++) for (column = 0; column < COLUMNS; column++) {
      x = LEFT + column * CELL; y = TOP + row * CELL;
      room = roomAt(house, row, column);
      pen.fillStyle = FLOORS[room];
      pen.fillRect(x, y, CELL + 0.5, CELL + 0.5);
      pen.fillStyle = 'rgba(60,50,40,.08)';
      if (room === 2 || room === 4) { pen.fillRect(x, y, 25, 25); pen.fillRect(x + 25, y + 25, 25, 25); }            // tiles
      else if (room === 3) for (var k = 0; k < 4; k++) pen.fillRect(x, y + 12.5 * k, CELL, 1.5);                       // boards
      else disc(pen, x + 25, y + 25, 1.6, 'rgba(60,50,40,.14)');                                                      // carpet
    }
  }

  function drawWalls(pen, house) {
    var line, column, row, x, y;
    for (line = 0; line <= ROWS; line++) {
      if (house.lines[2 * line][0] !== '+') continue;
      y = TOP + line * CELL;
      for (column = 0; column < COLUMNS; column++) {
        x = LEFT + column * CELL;
        if (house.lines[2 * line][2 * column + 1] === ' ') continue;                                                // a door
        pen.fillStyle = WALL_FACE; if (line < ROWS) pen.fillRect(x - 4, y, CELL + 8, FACE);
        pen.fillStyle = WALL; pen.fillRect(x - 4, line < ROWS ? y - 7 : y, CELL + 8, 8);
      }
    }
    for (row = 0; row < ROWS; row++) {
      if (house.lines[2 * row + 1][2 * MIDDLE] === ' ') continue;
      pen.fillStyle = WALL; pen.fillRect(LEFT + MIDDLE * CELL - 4, TOP + row * CELL - 7, 8, CELL + 7);
      if (house.lines[2 * row + 3] && house.lines[2 * row + 3][2 * MIDDLE] === ' ') { pen.fillStyle = WALL_FACE; pen.fillRect(LEFT + MIDDLE * CELL - 4, TOP + (row + 1) * CELL - 7, 8, FACE); }
    }
    pen.fillStyle = WALL;
    [LEFT - 8, LEFT + COLUMNS * CELL].forEach(function (side) { pen.fillRect(side, TOP - 7, 8, ROWS * CELL + 15); });
  }

  // Everything that never changes, painted once for each size of the picture.
  function drawHouse(canvas, house, part) {
    var pen = canvas.getContext('2d');
    pen.scale(canvas.width / WIDTH, canvas.height / HEIGHT);
    if (part === 'floor') { drawFloors(pen, house); return; }
    drawWalls(pen, house);
    house.furniture.forEach(function (item) {
      pen.save();
      pen.translate(LEFT + item.column * CELL, TOP + item.row * CELL);
      FURNITURE[item.row + ',' + item.column](pen);
      pen.restore();
    });
  }

  function noisePictures() {
    return Array.from({ length: 8 }, function (_, n) {
      var canvas = document.createElement('canvas'), pen = canvas.getContext('2d'), i, level;
      canvas.width = 18; canvas.height = 12;
      for (i = 0; i < 18 * 12; i++) {
        level = Math.round(255 * scatter(i + 1000 * n));
        pen.fillStyle = 'rgb(' + level + ',' + level + ',' + level + ')';
        pen.fillRect(i % 18, Math.floor(i / 18), 1, 1);
      }
      return canvas;
    });
  }

  // The robot looks into the direction lookX, lookY. surprise from 0 to 1 opens its eyes and lights its lamp.
  function drawRobot(pen, x, y, colour, lookX, lookY, surprise) {
    var open = 2.2 + 4 * Math.min(1, surprise * 1.5);
    pen.save();
    pen.translate(x, y + 4);
    pen.fillStyle = 'rgba(0,0,0,.25)'; pen.beginPath(); pen.ellipse(0, 17, 19, 6, 0, 0, 7); pen.fill();
    box(pen, -18, 4, 8, 14, 4, '#23282e'); box(pen, 10, 4, 8, 14, 4, '#23282e');
    pen.strokeStyle = '#23282e'; pen.lineWidth = 2; pen.beginPath(); pen.moveTo(0, -15); pen.lineTo(0, -23); pen.stroke();
    if (surprise > 0.3) disc(pen, 0, -24, 4 + 6 * surprise, 'rgba(255,210,70,.35)');
    disc(pen, 0, -24, 3.6, surprise > 0.3 ? '#ffd246' : '#8b939d');
    box(pen, -16.5, -16.5, 33, 33, 11, '#fff'); box(pen, -15, -15, 30, 30, 10, colour);
    box(pen, -12.5, -10, 25, 16, 7, '#1c2127');
    [-5.8, 5.8].forEach(function (eye) {
      pen.fillStyle = '#fff'; pen.beginPath(); pen.ellipse(eye, -2, 4.9, open, 0, 0, 7); pen.fill();
      disc(pen, eye + 1.9 * lookX, -2 + Math.min(1.9, open - 1) * lookY, 2.1, '#1c2127');
    });
    pen.restore();
  }

  function drawBubble(pen, x, y, text) {
    var width, left, top = Math.max(2, y - 58);
    pen.font = '700 15px system-ui,"Segoe UI",sans-serif';
    width = pen.measureText(text).width + 18;
    left = Math.max(4, Math.min(WIDTH - width - 4, x - width / 2));
    box(pen, left, top, width, 25, 9, '#fff');
    pen.beginPath(); pen.moveTo(x - 5, top + 24); pen.lineTo(x + 5, top + 24); pen.lineTo(x, top + 31); pen.fill();
    pen.fillStyle = '#1c2127'; pen.textAlign = 'center'; pen.textBaseline = 'middle';
    pen.fillText(text, left + width / 2, top + 13);
  }

  function drawConfetti(pen, x, y, part) {
    var i, angle, far;
    for (i = 0; i < 40; i++) {
      angle = 2 * Math.PI * scatter(i); far = (20 + 60 * scatter(i + 50)) * Math.sqrt(part);
      pen.fillStyle = ['#ffd246', '#ef5d8f', '#4bb3fd', '#5fd38d'][i % 4];
      pen.globalAlpha = 1 - part * part;
      pen.fillRect(x + far * Math.cos(angle), y + far * Math.sin(angle) + 50 * part * part, 5, 5);
    }
    pen.globalAlpha = 1;
  }

  // Draws one of the pictures that a robot sees: 8 x 8 pixels, two in each byte.
  function drawPicture(canvas, packed) {
    var pen = canvas.getContext('2d'), image = pen.createImageData(8, 8), i, level;
    for (i = 0; i < PIXELS; i++) {
      level = 17 * (i % 2 ? packed[i >> 1] & 15 : packed[i >> 1] >> 4);
      image.data.set([level, level, level, 255], 4 * i);
    }
    pen.putImageData(image, 0, 0);
  }

  function drawVisits(pen, panel, house, facts, step) {
    pen.save();
    pen.beginPath();
    pen.rect(LEFT, TOP, COLUMNS * CELL, ROWS * CELL);
    pen.clip();
    house.squares.forEach(function (square, n) {
      var x = centreX(square), y = centreY(square), glow;
      if (!facts.visits[n]) return;
      glow = pen.createRadialGradient(x, y, 5, x, y, 36);
      glow.addColorStop(0, panel.colour); glow.addColorStop(1, panel.colour + '00');
      pen.globalAlpha = Math.min(0.95, 1.1 * Math.sqrt(facts.visits[n] / Math.max(40, step)));
      pen.fillStyle = glow;
      pen.fillRect(x - 36, y - 36, 72, 72);
    });
    pen.restore();
  }

  // The last steps as a line that fades.
  function drawTrail(pen, panel, house, step, length) {
    var n, a, b;
    pen.lineWidth = 5; pen.lineCap = 'round'; pen.strokeStyle = panel.colour;
    for (n = Math.max(1, step - length + 1); n <= step; n++) {
      a = house.squares[panel.walk.squares[n - 1]]; b = house.squares[panel.walk.squares[n]];
      if (a === b) continue;
      pen.globalAlpha = 0.8 * (1 - (step - n) / length);
      pen.beginPath(); pen.moveTo(centreX(a), centreY(a) + 14); pen.lineTo(centreX(b), centreY(b) + 14); pen.stroke();
    }
    pen.globalAlpha = 1;
  }

  // Squares that the robot has not seen yet are dark.
  function drawDarkness(pen, walk, house, step) {
    function isDark(square) { return walk.firstAt[house.squares.indexOf(square)] > step; }
    pen.fillStyle = 'rgba(16,20,28,.8)';
    pen.beginPath();
    house.squares.filter(isDark).concat(house.furniture.filter(function (item) { return item.neighbours.every(isDark); })).forEach(function (place) {
      pen.rect(LEFT + place.column * CELL, TOP + place.row * CELL, CELL, CELL);
    });
    pen.fill();
    if (walk.lastRoomAt <= step) return;
    pen.fillStyle = '#fff'; pen.font = '700 17px system-ui,"Segoe UI",sans-serif'; pen.textAlign = 'center';
    pen.fillText('Last room', LEFT + 4.5 * CELL, TOP + 2.45 * CELL);
  }

  function drawScreen(pen, panel, house, seconds) {
    var tv = house.squares[house.tv], x = LEFT + (tv.column - 1) * CELL, y = TOP + tv.row * CELL, isStatic = panel.key === 'static';
    var frame = isStatic ? Math.floor(seconds * FLICKER) : 0, light = pen.createRadialGradient(x + 40, y + 24, 5, x + 40, y + 24, 60);
    light.addColorStop(0, 'rgba(225,240,255,' + (isStatic ? 0.45 + 0.25 * scatter(frame) : 0.4) + ')'); light.addColorStop(1, 'rgba(225,240,255,0)');
    pen.fillStyle = light;
    pen.fillRect(x + CELL, y - 35, 50, 119);
    pen.imageSmoothingEnabled = false;
    pen.drawImage(panel.noise[frame % panel.noise.length], x + 6, y + 9, 37, 25);
    pen.imageSmoothingEnabled = true;
  }

  function resize(panel, house) {
    var canvas = panel.canvas, width = Math.round((canvas.clientWidth || WIDTH) * Math.min(MAX_PIXEL_RATIO, window.devicePixelRatio || 1));
    if (panel.floor && canvas.width === width) return;
    canvas.width = width;
    canvas.height = Math.round(width * HEIGHT / WIDTH);
    ['floor', 'walls'].forEach(function (part) {
      panel[part] = document.createElement('canvas');
      panel[part].width = canvas.width;
      panel[part].height = canvas.height;
      drawHouse(panel[part], house, part);
    });
  }

  // now: step with its fraction, moment, rate (steps per second) and seconds of the chapter.
  function drawScene(panel, house, now, facts, surprise) {
    var pen, walk = panel.walk, step = Math.floor(now.step), from = house.squares[walk.squares[step]], to = house.squares[walk.squares[Math.min(step + 1, walk.squares.length - 1)]];
    var part = Math.min(1, (now.step - step) * 1.4), x = centreX(from) + part * (centreX(to) - centreX(from)), y = centreY(from) + part * (centreY(to) - centreY(from));
    var isAtTV = from === house.squares[house.tv] && from === to;
    resize(panel, house);
    pen = panel.canvas.getContext('2d');
    pen.setTransform(panel.canvas.width / WIDTH, 0, 0, panel.canvas.height / HEIGHT, 0, 0);
    pen.clearRect(0, 0, WIDTH, HEIGHT);
    pen.drawImage(panel.floor, 0, 0, WIDTH, HEIGHT);
    drawVisits(pen, panel, house, facts, step);
    drawTrail(pen, panel, house, step, Math.max(8, Math.round(now.rate / 3)));
    pen.drawImage(panel.walls, 0, 0, WIDTH, HEIGHT);
    drawDarkness(pen, walk, house, step);
    drawScreen(pen, panel, house, now.seconds);
    drawRobot(pen, x, y, panel.colour, isAtTV ? -1 : to.column - from.column, to.row - from.row, surprise);
    if (now.moment === null) return;
    if (step === walk.lastRoomAt) { drawConfetti(pen, x, y, now.moment); drawBubble(pen, x, y, 'The last room!'); }
    else if (step === walk.firstAt[house.tv]) drawBubble(pen, x, y, 'Oh, a TV!');
  }

  // What the robot expected at a step, and what it saw.
  function drawLook(panel, house, data, step) {
    var square = panel.walk.squares[step], size = PIXELS / 2, picture = square * size, source = data.walls;
    if (panel.key === 'static' && square === house.tv) { source = data.static; picture = (summary(panel.walk, house, step).looks - 1) * size; }
    drawPicture(panel.expected, panel.guesses.subarray((step - 1) * size, step * size));
    drawPicture(panel.seen, source.subarray(picture, picture + size));
  }

  function averagePay(pay, step, length) {
    var from = Math.max(0, step - length), sum = 0, n;
    for (n = from; n < step; n++) sum += pay[n];
    return sum / Math.max(1, step - from);
  }

  function drawPanel(panel, house, data, now, lookStep) {
    var step = Math.floor(now.step), facts = summary(panel.walk, house, step), pay = averagePay(panel.walk.pay, step, Math.max(1, Math.round(now.rate / 4)));
    drawScene(panel, house, now, facts, Math.min(1, pay / 100));
    drawLook(panel, house, data, Math.max(1, lookStep));
    setText(panel.share, percentText(facts.share));
    setText(panel.rooms, facts.rooms + ' of 6 rooms seen');
    setText(panel.arrival, panel.walk.lastRoomAt <= step ? 'Last room: step ' + numberText(panel.walk.lastRoomAt) : 'Last room: not yet');
    panel.meter.style.width = Math.min(100, 100 * pay / FULL_METER) + '%';
  }

  function pictureBox(parent, name) {
    var figure = html(parent, 'figure'), canvas;
    html(figure, 'figcaption', '', name);
    canvas = html(figure, 'canvas');
    canvas.width = canvas.height = 8;
    canvas.setAttribute('aria-hidden', 'true');
    return canvas;
  }

  function makePanel(parent, words, house, data, guesses) {
    var element = examplePage.panel(parent, words.colour, words.title, words.rule), body = html(element, 'div', 'robot-body'), panel = { key: words.key, name: words.name }, side, looks;
    panel.canvas = html(body, 'canvas', 'robot-house');
    panel.canvas.setAttribute('role', 'img');
    panel.canvas.setAttribute('aria-label', 'A house with six rooms, a robot and ' + words.title.replace('A TV', 'a TV'));
    side = html(body, 'div', 'robot-side');
    panel.share = html(side, 'b');
    html(side, 'span', '', 'of its time at the TV');
    panel.rooms = html(side, 'p');
    panel.arrival = html(side, 'p');
    looks = html(side, 'div', 'robot-looks');
    panel.expected = pictureBox(looks, 'It expected');
    panel.seen = pictureBox(looks, 'It sees');
    html(side, 'span', '', 'Surprise');
    panel.meter = html(html(side, 'div', 'robot-meter'), 'i');
    panel.colour = getComputedStyle(element).getPropertyValue('--own').trim();
    panel.noise = noisePictures();
    panel.walk = readWalk(data.robots[words.key], house);
    panel.guesses = guesses;
    return panel;
  }

  function arrivalText(walk) {
    return walk.lastRoomAt < Infinity ? 'saw the last room at step ' + numberText(walk.lastRoomAt) : 'never saw the last room';
  }

  function endText(panels, house) {
    var steps = panels[0].walk.pay.length, half = Math.floor(steps / 2), looksInHalf = summary(panels[0].walk, house, half).looks;
    var facts = panels.map(function (panel) { return summary(panel.walk, house, steps); }), lateShare = (facts[0].looks - looksInHalf) / (steps - half);
    var isHeld = facts[0].share >= 0.2 && facts[0].share > 2 * facts[1].share, isFreed = lateShare < 0.5 * looksInHalf / half;
    return (!isHeld ? 'This time the static did not keep the robot. But whoever is paid for surprise can get addicted to noise.' :
      'Whoever is paid for surprise can get addicted to noise: nobody can guess static, so it stays a surprise.' +
      (isFreed ? ' This time it held the robot for a long time, but much less in the second half.' : '')) + panels.map(function (panel, n) {
      return ' With ' + panel.name + ', the robot spent ' + percentText(facts[n].share) + ' of its time at the TV and ' + arrivalText(panel.walk) + '.';
    }).join('');
  }

  function lessonText(panels, house, now) {
    var step = Math.floor(now.step), firstLook = Math.min(panels[0].walk.firstAt[house.tv], panels[1].walk.firstAt[house.tv]);
    var arrived = panels.filter(function (panel) { return panel.walk.lastRoomAt === step; });
    if (now.moment !== null && arrived.length) return 'Step ' + numberText(step) + ': ' + (arrived.length > 1 ? 'both robots enter' : 'the robot with ' + arrived[0].name + ' enters') + ' the last room.';
    if (now.moment !== null) return 'Step ' + numberText(step) + ': a first look at the TV. A new picture is a surprise, here as everywhere in the house.';
    if (step < firstLook) return 'Every square shows its own small picture. At each step the robot guesses what it will see. A wrong guess is a surprise, and surprise is its only pay.';
    return 'Static is different at every look, so it stays a surprise. The frozen picture is a surprise only until the robot knows it.';
  }

  function otherRobotsText(data, house) {
    return 'Two more robots, for comparison: one without a TV ' + arrivalText(readWalk(data.robots.none, house)) +
      ', one that moves at random ' + arrivalText(readWalk(data.robots.random, house)) + '.';
  }

  function show(root, data) {
    var house = readHouse(data), steps = bytes(data.robots.static.squares).length, panels, lesson, player, chapters, moments;
    var ends = CHAPTER_ENDS.filter(function (end) { return end < steps; }).concat(steps), pictures = { walls: bytes(data.walls), static: bytes(data.static) };
    examplePage.heading(root, 'A curious robot finds a TV',
      'Two robots explore the same house. They are paid for surprise only: for a wrong guess of what they see next. And there is a TV.');
    player = examplePage.player(root, {
      stagesName: 'Up to step',
      stages: ends.map(numberText),
      speeds: [0.5, 1, 2],
      speed: 1,
      clockName: 'Time',
      clockText: function (stage, seconds) { return 'step ' + numberText(Math.floor(chapters[stage].at(seconds).step)); },
      seconds: function (stage) { return chapters[stage].seconds; },
      draw: function (stage, seconds, isAtEnd) {
        var chapter = chapters[stage], now = chapter.at(seconds), isCalm = now.moment !== null || seconds >= chapter.seconds;
        var lookStep = isCalm ? now.step : chapter.at(Math.floor(seconds * LOOKS_PER_SECOND) / LOOKS_PER_SECOND).step;
        now.rate = chapter.rate;
        now.seconds = seconds;
        panels.forEach(function (panel) { drawPanel(panel, house, pictures, now, Math.floor(lookStep)); });
        setText(lesson, isAtEnd ? endText(panels, house) : lessonText(panels, house, now));
      }
    });
    panels = ROBOTS.map(function (words, n) { return makePanel(player.panels, words, house, data, bytes(data.guesses[n])); });
    moments = Array.from(new Set(panels.map(function (panel) { return panel.walk.firstAt[house.tv]; }).concat(panels.map(function (panel) { return panel.walk.lastRoomAt; }))));
    moments.sort(function (a, b) { return a - b; });
    chapters = ends.map(function (end, n) { return makeChapter(n ? ends[n - 1] : 0, end, moments); });
    lesson = examplePage.lesson(root);
    html(root, 'p', 'robot-note', otherRobotsText(data, house));
    examplePage.reference(root, ['This example shows the "noisy TV problem" from a scientific paper: Burda, Edwards, Pathak, Storkey, Darrell and Efros (2018), ',
      ['Large-Scale Study of Curiosity-Driven Learning', 'https://arxiv.org/abs/1808.04355'], '.']);
    player.start();
  }

  return { show: show };
}());
