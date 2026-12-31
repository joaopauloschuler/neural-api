// Replays the walks of three robots through a house, seen from above: first the green one, then the orange and the blue one: robotView.show(element, data) is the only entry.
// data is what PageData of CuriousRobot.lpr writes. "Step 5" is the moment after the fifth move.
var robotView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText, bytes = examplePage.bytes;
  var CELL = 50, LEFT = 10, TOP = 26, WIDTH = 320, HEIGHT = 436, FACE = 15;   // the picture; FACE is the visible height of a wall
  var COLUMNS = 6, ROWS = 8, PIXELS = 64, MIDDLE = 3, FARTHEST_ROOM = 6;          // a wall runs between the columns 2 and 3
  var WALK_SECONDS = 14, MOMENT_SECONDS = 2;                                  // the replay stands still at a moment
  var LONG_LOOK = 30, LONG_LOOK_WINDOW = 40, SHORT_LOOK = 20;                 // steps
  var LOOKS_PER_SECOND = 6, FLICKER = 14, FULL_METER = 150, KNOWN = 30, LATEST_LOOKS = 5, MAX_PIXEL_RATIO = 2;
  var FLOORS = ['', '#cfd3da', '#ddd6c4', '#d3c6b4', '#c6dad8', '#d3cce0', '#cbdcc4'], WALL = '#7b8594', WALL_FACE = '#59626f';
  var ROBOTS = [
    { key: 'green', colour: 'var(--green)', title: 'The green robot: no TV', rule: 'Every square has its own picture, always the same.' },
    { key: 'orange', colour: 'var(--orange)', title: 'The orange robot: a flickering TV', rule: 'The TV shows a new picture at every look.' },
    { key: 'blue', colour: 'var(--blue)', title: 'The blue robot: a still picture', rule: 'The TV shows the same picture at every look.' }
  ];

  function numberText(n) { return n.toLocaleString('en'); }
  function percentText(share) { return share > 0 && share < 0.005 ? 'less than 1 %' : Math.round(100 * share) + ' %'; }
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
    var walk = { squares: [house.start].concat(Array.from(bytes(robot.squares))), rewards: bytes(robot.rewards), firstAt: house.squares.map(function () { return Infinity; }) };
    walk.squares.forEach(function (square, step) { walk.firstAt[square] = Math.min(walk.firstAt[square], step); });
    walk.farthestAt = Math.min.apply(null, walk.firstAt.filter(function (step, square) { return house.squares[square].room === FARTHEST_ROOM; }));
    return walk;
  }

  // What the robot did in its first steps: visits of each square, squares seen, and the share of the time in front of the TV.
  function summary(walk, house, steps) {
    var visits = house.squares.map(function () { return 0; }), n;
    for (n = 1; n <= steps; n++) visits[walk.squares[n]]++;
    return { visits: visits, looks: visits[house.tv], share: visits[house.tv] / Math.max(1, steps), seen: walk.firstAt.filter(function (step) { return step <= steps; }).length };
  }

  // The first step at which the robot was in front of the TV for LONG_LOOK of its last LONG_LOOK_WINDOW steps, or Infinity.
  function longLookAt(walk, house) {
    var looks = 0, n;
    for (n = 1; n < walk.squares.length; n++) {
      looks += (walk.squares[n] === house.tv) - (n > LONG_LOOK_WINDOW && walk.squares[n - LONG_LOOK_WINDOW] === house.tv);
      if (looks >= LONG_LOOK) return n;
    }
    return Infinity;
  }

  // The replay of the steps from one to another: faster and faster, and it stands still at each moment.
  function makeReplay(from, to, moments) {
    var inside = moments.filter(function (step) { return step > from && step <= to; });
    return {
      seconds: WALK_SECONDS + inside.length * MOMENT_SECONDS,
      // The step at a time of the replay, with its fraction, and the steps per second. moment is the part of the standstill that is over, or null.
      at: function (seconds) {
        var i, start, part;
        for (i = 0; i < inside.length; i++) {
          start = WALK_SECONDS * Math.sqrt((inside[i] - from) / (to - from)) + i * MOMENT_SECONDS;
          if (seconds < start) break;
          if (seconds < start + MOMENT_SECONDS) return { step: inside[i], rate: 1, moment: (seconds - start) / MOMENT_SECONDS };
        }
        part = Math.min(1, (seconds - i * MOMENT_SECONDS) / WALK_SECONDS);
        return { step: from + (to - from) * part * part, rate: 2 * (to - from) * part / WALK_SECONDS, moment: null };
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
    shelf: function (pen) {                                    // stands at the place of the TV in the house without a TV
      box(pen, 4, 16, 41, 30, 3, '#6d4a33'); box(pen, 4, 13, 41, 24, 3, '#96694a');
      disc(pen, 25, 25, 8, '#c96f4a'); [[18, 17], [32, 18], [25, 11], [20, 26], [31, 27]].forEach(function (leaf) { disc(pen, leaf[0], leaf[1], 6, '#4f9a58'); });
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
  function drawHouse(canvas, house, part, hasTV) {
    var pen = canvas.getContext('2d');
    pen.scale(canvas.width / WIDTH, canvas.height / HEIGHT);
    if (part === 'floor') { drawFloors(pen, house); return; }
    drawWalls(pen, house);
    house.furniture.forEach(function (item) {
      pen.save();
      pen.translate(LEFT + item.column * CELL, TOP + item.row * CELL);
      FURNITURE[!hasTV && item.row === house.squares[house.tv].row && item.column === house.squares[house.tv].column - 1 ? 'shelf' : item.row + ',' + item.column](pen);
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
    if (walk.farthestAt <= step) return;
    pen.fillStyle = '#fff'; pen.font = '700 17px system-ui,"Segoe UI",sans-serif'; pen.textAlign = 'center';
    pen.fillText('Farthest room', LEFT + 4.5 * CELL, TOP + 2.45 * CELL);
  }

  function drawScreen(pen, panel, house, seconds) {
    var tv = house.squares[house.tv], x = LEFT + (tv.column - 1) * CELL, y = TOP + tv.row * CELL, isFlickering = panel.key === 'orange';
    var frame = isFlickering ? Math.floor(seconds * FLICKER) : 0, light = pen.createRadialGradient(x + 40, y + 24, 5, x + 40, y + 24, 60);
    light.addColorStop(0, 'rgba(225,240,255,' + (isFlickering ? 0.45 + 0.25 * scatter(frame) : 0.4) + ')'); light.addColorStop(1, 'rgba(225,240,255,0)');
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
      drawHouse(panel[part], house, part, panel.hasTV);
    });
  }

  // now: step with its fraction, moment, rate (steps per second) and seconds of the replay.
  function drawScene(panel, house, now, facts, surprise) {
    var pen, walk = panel.walk, step = Math.floor(now.step), from = house.squares[walk.squares[step]], to = house.squares[walk.squares[Math.min(step + 1, walk.squares.length - 1)]];
    var part = Math.min(1, (now.step - step) * 1.4), x = centreX(from) + part * (centreX(to) - centreX(from)), y = centreY(from) + part * (centreY(to) - centreY(from));
    var isAtTV = panel.hasTV && from === house.squares[house.tv] && from === to;
    resize(panel, house);
    pen = panel.canvas.getContext('2d');
    pen.setTransform(panel.canvas.width / WIDTH, 0, 0, panel.canvas.height / HEIGHT, 0, 0);
    pen.clearRect(0, 0, WIDTH, HEIGHT);
    pen.drawImage(panel.floor, 0, 0, WIDTH, HEIGHT);
    drawVisits(pen, panel, house, facts, step);
    drawTrail(pen, panel, house, step, Math.max(8, Math.round(now.rate / 3)));
    pen.drawImage(panel.walls, 0, 0, WIDTH, HEIGHT);
    drawDarkness(pen, walk, house, step);
    if (panel.hasTV) drawScreen(pen, panel, house, now.seconds);
    drawRobot(pen, x, y, panel.colour, isAtTV ? -1 : to.column - from.column, to.row - from.row, surprise);
    if (now.moment === null) return;
    if (step === walk.farthestAt) { drawConfetti(pen, x, y, now.moment); drawBubble(pen, x, y, 'The farthest room!'); }
    else if (panel.hasTV && step === walk.firstAt[house.tv]) drawBubble(pen, x, y, 'Oh, a TV!');
  }

  // What the robot guessed at a step, and what it saw. The still picture and the wall of the green robot are there once.
  function drawLook(panel, house, walls, step) {
    var square = panel.walk.squares[step], size = PIXELS / 2, picture = square * size, source = walls;
    if (square === house.tv) { source = panel.tvPictures; picture = (summary(panel.walk, house, step).looks - 1) * size % source.length; }
    drawPicture(panel.guess, panel.guesses.subarray((step - 1) * size, step * size));
    drawPicture(panel.seen, source.subarray(picture, picture + size));
  }

  function average(values) { return values.reduce(function (sum, value) { return sum + value; }, 0) / Math.max(1, values.length); }
  function averageReward(walk, step, length) { return average(Array.from(walk.rewards.subarray(Math.max(0, step - length), step))); }

  // The rewards for all looks at the TV up to a step.
  function looksUpTo(walk, house, step) {
    return Array.from(walk.rewards.subarray(0, step)).filter(function (_, n) { return walk.squares[n + 1] === house.tv; });
  }

  function drawPanel(panel, house, walls, now, lookStep) {
    var step = Math.floor(now.step), facts = summary(panel.walk, house, step), reward = averageReward(panel.walk, step, Math.max(1, Math.round(now.rate / 4)));
    drawScene(panel, house, now, facts, Math.min(1, reward / 100));
    if (step > 0) drawLook(panel, house, walls, Math.max(1, lookStep));
    if (panel.hasTV) setText(panel.share, percentText(facts.share).replace('less than', '<'));
    setText(panel.squares, facts.seen);
    setText(panel.arrival, panel.walk.farthestAt <= step ? 'Farthest room: reached at step ' + numberText(panel.walk.farthestAt) : 'Farthest room: not reached yet');
    panel.meter.style.width = Math.min(100, 100 * reward / FULL_METER) + '%';
  }

  function pictureBox(parent, name) {
    var figure = html(parent, 'figure'), canvas;
    html(figure, 'figcaption', '', name);
    canvas = html(figure, 'canvas');
    canvas.width = canvas.height = 8;
    canvas.setAttribute('aria-hidden', 'true');
    return canvas;
  }

  function makePanel(parent, words, house, robot) {
    var element = examplePage.panel(parent, words.colour, words.title, words.rule), body = html(element, 'div', 'robot-body'), side, looks, line;
    var panel = { key: words.key, element: element, hasTV: words.key !== 'green', walk: readWalk(robot, house), guesses: bytes(robot.guesses), tvPictures: bytes(robot.tvPictures) };
    panel.canvas = html(body, 'canvas', 'robot-house');
    panel.canvas.setAttribute('role', 'img');
    panel.canvas.setAttribute('aria-label', 'A house with six rooms, seen from above. ' + words.title);
    side = html(body, 'div', 'robot-side');
    if (panel.hasTV) {
      panel.share = html(side, 'b');
      html(side, 'span', '', 'of its time in front of the TV');
    }
    line = html(side, 'p');
    panel.squares = html(line, 'strong');
    line.append(' of ' + house.squares.length + ' squares seen');
    panel.arrival = html(side, 'p');
    looks = html(side, 'div', 'robot-looks');
    panel.guess = pictureBox(looks, 'It guesses');
    panel.seen = pictureBox(looks, 'It sees');
    html(side, 'span', '', 'Its reward');
    panel.meter = html(html(side, 'div', 'robot-meter'), 'i');
    panel.colour = getComputedStyle(element).getPropertyValue('--own').trim();
    panel.noise = noisePictures();
    return panel;
  }

  function arrivalText(farthestAt, room) {
    return farthestAt < Infinity ? 'reached ' + room + ' at step ' + numberText(farthestAt) : 'did not reach ' + room;
  }

  function greenText(walk, house, steps) {
    if (walk.farthestAt === Infinity) return 'After ' + numberText(steps) + ' steps it has seen ' + summary(walk, house, steps).seen + ' of ' + house.squares.length + ' squares, but not the farthest room.';
    return 'It reached the farthest room at step ' + numberText(walk.farthestAt) + '.' +
      (averageReward(walk, steps, Math.ceil(steps / 10)) < KNOWN ? ' After ' + numberText(steps) + ' steps it guesses the pictures of the house well, and they bring hardly any reward any more.' : '');
  }

  // Why the orange robot stays, and what the blue one does meanwhile. isLong: the orange robot has just looked at the TV for long.
  function tvTexts(orange, blue, house, step, isLong) {
    var orangeLooks = looksUpTo(orange, house, step), blueLooks = looksUpTo(blue, house, step), latest = blueLooks[blueLooks.length - 1], texts;
    if (!isLong) return ['So far the TV has not kept any robot for long. The flickering picture is a surprise at every look, the still one only until the robot knows it.'];
    texts = ['The orange robot sat in front of the TV for ' + LONG_LOOK + ' of its last ' + LONG_LOOK_WINDOW + ' steps. Nobody can guess flicker, so each look brings a high reward again: ' +
      Math.round(average(orangeLooks.slice(-LATEST_LOOKS))) + ' on average for the last ' + LATEST_LOOKS + ' looks. A perfect guess would bring 0.'];
    if (blueLooks.length > 1 && latest < blueLooks[0]) texts.push('The blue robot can learn its still picture. After ' + blueLooks.length + ' looks its reward fell from ' + blueLooks[0] + ' to ' + latest +
      (blue.squares[step] === house.tv ? '.' : ', and it walked on.'));
    return texts;
  }

  function endTexts(walks, house, steps, data) {
    function shareText(name) { return percentText(summary(walks[name], house, steps).share); }
    return ['The orange robot spent ' + shareText('orange') + ' of its time in front of the TV and ' + arrivalText(walks.orange.farthestAt, 'the farthest room') +
      '. The blue robot spent ' + shareText('blue') + ' there and ' + arrivalText(walks.blue.farthestAt, 'the farthest room') + '.', data.follows,
      'Without a TV, the green robot ' + arrivalText(walks.green.farthestAt, 'it') + '. A robot that walks at random ' + arrivalText(data.randomFarthestAt || Infinity, 'it') + '. That depends much on luck.'];
  }

  function show(root, data) {
    var house = readHouse(data), walls = bytes(data.walls), step = 0, seconds = 0, isPlaying = !examplePage.prefersStillness();
    var stage, panels, walks = {}, story, title, texts, next, again, steps, total, longLook, tvStop, wake;

    function isOver() { return seconds >= steps[step].replay.seconds; }
    function goTo(n) {
      step = n;
      seconds = examplePage.prefersStillness() ? steps[n].replay.seconds : 0;
      isPlaying = !isOver();
      draw();
    }

    function draw() {
      var current = steps[step], now = current.replay.at(seconds), isSeen = isOver(), shown = isSeen ? current.results : [current.text];
      var lookStep = isSeen || now.moment !== null ? now.step : current.replay.at(Math.floor(seconds * LOOKS_PER_SECOND) / LOOKS_PER_SECOND).step;
      now.seconds = seconds;
      stage.classList.toggle('robot-one', step === 0);
      panels.forEach(function (panel) {
        panel.element.hidden = panel.hasTV === (step === 0);
        if (!panel.element.hidden) drawPanel(panel, house, walls, now, Math.floor(lookStep));
      });
      setText(title, current.title);
      texts.forEach(function (line, n) { setText(line, shown[n] || ''); });
      setText(next, isSeen ? current.next : 'Skip');
      setText(again, isSeen ? '↺ Once more' : isPlaying ? '❚❚ Pause' : '▶ Play');
      wake();
    }

    examplePage.heading(root, data.title, data.problem,
      'Each robot is a pair of small neural networks: one guesses the next picture, the other picks the next step and learns what brings rewards.');
    stage = html(root, 'div', 'robot-stage');
    panels = html(stage, 'div', 'robot-panels');
    panels = ROBOTS.map(function (words) { return makePanel(panels, words, house, data.robots[words.key]); });
    panels.forEach(function (panel) { walks[panel.key] = panel.walk; });
    story = html(stage, 'section', 'page-panel robot-story');
    story.style.setProperty('--own', '#ffd23e');
    title = html(story, 'h2');
    texts = html(story, 'div', 'robot-texts');
    texts.setAttribute('aria-live', 'polite');
    texts = [0, 1, 2].map(function () { return html(texts, 'p'); });
    story = html(story, 'div', 'robot-buttons');
    next = html(story, 'button', 'page-next');
    again = html(story, 'button', 'robot-again');

    total = walks.green.rewards.length;
    longLook = longLookAt(walks.orange, house);
    tvStop = Math.min(total, longLook < Infinity ? longLook : Math.min(walks.orange.firstAt[house.tv], walks.blue.firstAt[house.tv]) + SHORT_LOOK);
    function momentsOf(names) {
      return names.reduce(function (list, name) { return list.concat(name === 'green' ? [] : walks[name].firstAt[house.tv], walks[name].farthestAt); }, [])
        .filter(function (moment, n, list) { return list.indexOf(moment) === n; }).sort(function (a, b) { return a - b; });
    }
    steps = [
      { title: 'First, a house without a TV', next: 'Now with a TV', replay: makeReplay(0, Math.min(total, walks.green.farthestAt), momentsOf(['green'])),
        text: 'Dark squares are those that the robot has not seen yet. Before each step it guesses the picture of the next square. The worse the guess, the higher the reward. A plain grey guess means that it has no idea.',
        results: [greenText(walks.green, house, total)] },
      { title: 'Now there is a TV near the start', next: tvStop < total ? 'What happens next?' : 'From the beginning', replay: makeReplay(0, tvStop, momentsOf(['orange', 'blue'])),
        text: 'The TV of the orange robot flickers: a new picture at every look. The TV of the blue robot shows a still picture. Everything else is the same for both.',
        results: tvTexts(walks.orange, walks.blue, house, tvStop, longLook < Infinity) }
    ];
    if (tvStop < total) steps.push({ title: Math.max(walks.orange.farthestAt, walks.blue.farthestAt) > tvStop ? 'Who gets to the farthest room?' : 'Where do they spend their time?', next: 'From the beginning', replay: makeReplay(tvStop, total, momentsOf(['orange', 'blue'])),
      text: 'You see all ' + numberText(total) + ' steps, faster and faster. The colour on the floor is strongest where a robot spends most of its time.', results: endTexts(walks, house, total, data) });
    else steps[1].results = endTexts(walks, house, total, data);

    next.onclick = function () {
      if (isOver()) goTo((step + 1) % steps.length);
      else { seconds = steps[step].replay.seconds; isPlaying = false; draw(); }
    };
    again.onclick = function () {
      if (isOver()) { seconds = 0; isPlaying = true; } else isPlaying = !isPlaying;
      draw();
    };
    wake = examplePage.frameLoop(function () { return isPlaying && !isOver(); }, function (passed) { seconds = Math.min(steps[step].replay.seconds, seconds + passed); draw(); });
    window.addEventListener('resize', draw);
    examplePage.reference(root, ['This example shows the "noisy TV problem" from a scientific paper: Burda, Edwards, Pathak, Storkey, Darrell and Efros (2018), ',
      ['Large-Scale Study of Curiosity-Driven Learning', 'https://arxiv.org/abs/1808.04355'], '.']);
    goTo(0);
  }

  return { show: show };
}());
