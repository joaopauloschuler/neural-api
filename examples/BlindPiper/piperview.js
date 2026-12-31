// Shows a piper who cannot see and the mice he leads out of hedge mazes: piperView.show(element, data) is the only entry.
// data is what BlindPiper.lpr writes: the title, the problem and the tunes before and after practice. The mazes and the steps of the mice are those of its class TTown.
var piperView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var NAMES = 'UDLR', ARROWS = '↑↓←→', TURNS = [-90, 90, 180, 0], STEP = [-3, 3, -1, 1], AHEAD = [[0, -1], [0, 1], [-1, 0], [1, 0]], WAY_OUT = 8;
  var BEFORE = 0, AFTER = 1, WINDING = 831;                                  // the maze at the start: one long way through all nine rooms
  var NOTE_SECONDS = 0.45, MOVING = 0.6, LEAD_IN = 1.5, WALK = 2.4;          // seconds; the rest in notes
  var ACROSS = 64, TILE = 7;                                                 // mazes in a row of the town; pixels
  var ROOM = 110, LEFT = 24, TOP = 28, HEDGE = '#2f7a3f', SAND = '#ecd9ae';

  function count(value) { return value.toLocaleString('en-US'); }
  function mix(a, b, part) { return [a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part]; }
  function limit(value, least, most) { return Math.max(least, Math.min(most, value)); }

  // ---- the mazes and the mice. gaps has one bit for each of the 12 inner walls: 1 is open.

  function wallAt(room, note) {
    if (note === 0) return room >= 3 ? room + 3 : -1;
    if (note === 1) return room < 6 ? room + 6 : -1;
    if (note === 2) return room % 3 > 0 ? Math.floor(room / 3) * 2 + room % 3 - 1 : -1;
    return room % 3 < 2 ? Math.floor(room / 3) * 2 + room % 3 : -1;
  }
  function next(gaps, room, note) {
    var wall = wallAt(room, note);
    return room !== WAY_OUT && wall >= 0 && gaps >> wall & 1 ? room + STEP[note] : room;
  }
  // The rooms from which the way out can be reached: a mouse starts in each of them.
  function homes(gaps) {
    var found = [WAY_OUT], n, note, wall, room;
    for (n = 0; n < found.length; n++) for (note = 0; note < 4; note++) {
      wall = wallAt(found[n], note);
      room = found[n] + STEP[note];
      if (wall >= 0 && gaps >> wall & 1 && found.indexOf(room) < 0) found.push(room);
    }
    return found.slice(1).sort();
  }

  // Every maze that has mice, and all their steps. mazes[n] are the gaps of maze n, maze[m] is the number of the maze of mouse m.
  function makeTown() {
    var mazes = [], maze = [], start = [], gaps;
    for (gaps = 0; gaps < 4096; gaps++) {
      homes(gaps).forEach(function (room) { maze.push(mazes.length); start.push(room); });
      if (start.length && maze[maze.length - 1] === mazes.length) mazes.push(gaps);
    }
    return { mazes: mazes, maze: maze, mice: maze.length,
      // The room of every mouse after every note, and how many are still inside.
      play: function (notes) {
        var rooms = [Uint8Array.from(start)], inside = [start.length];
        notes.forEach(function (note, k) {
          rooms.push(rooms[k].map(function (room, m) { return next(mazes[maze[m]], room, note); }));
          inside.push(rooms[k + 1].reduce(function (sum, room) { return sum + (room === WAY_OUT ? 0 : 1); }, 0));
        });
        return { rooms: rooms, inside: inside };
      } };
  }

  // The mice of one maze: rooms after each note, the note that let them out, and their place beside the piper.
  function walks(gaps, notes) {
    var mice = homes(gaps).map(function (room) {
      var rooms = [room];
      notes.forEach(function (note, k) { rooms.push(next(gaps, rooms[k], note)); });
      return { home: room, rooms: rooms, outAt: rooms.indexOf(WAY_OUT) };
    });
    mice.filter(function (mouse) { return mouse.outAt > 0; }).sort(function (a, b) { return a.outAt - b.outAt; }).forEach(function (mouse, n) { mouse.seat = n; });
    return mice;
  }

  // ---- the garden

  function middle(room) { return [LEFT + ROOM * (room % 3 + 0.5), TOP + ROOM * (Math.floor(room / 3) + 0.5)]; }
  // Mice in the same room stand in a ring.
  function standing(mice, mouse, k) {
    var room = mouse.rooms[k], at = middle(room), turn;
    var mates = mice.filter(function (other) { return other.rooms[k] === room && (room !== WAY_OUT || other.outAt === mouse.outAt); });
    if (mates.length === 1) return at;
    turn = 2 * Math.PI * mates.indexOf(mouse) / mates.length + 0.5;
    return [at[0] + 25 * Math.cos(turn), at[1] + 23 * Math.sin(turn)];
  }
  function ease(part) { return part * part * (3 - 2 * part); }

  function pose(mice, mouse, notes, now) {
    var k = Math.floor(now), part = limit((now - k) / MOVING, 0, 1), hop = Math.abs(Math.sin(Math.PI * part)), from, to, walked, gate = [LEFT + 3 * ROOM + 14, middle(WAY_OUT)[1]], seat, ahead;
    if (mouse.outAt > 0 && now >= mouse.outAt) {
      walked = (now - mouse.outAt) / WALK;
      seat = [408 + 50 * (mouse.seat % 4), 326 + 36 * Math.floor(mouse.seat / 4)];
      if (walked >= 1) return { at: seat, hop: 7 * hop, face: mouse.seat % 4 < 2 ? 1 : -1, tilt: 0 };
      from = standing(mice, mouse, mouse.outAt);
      return { at: walked < 0.4 ? mix(from, gate, walked / 0.4) : mix(gate, seat, (walked - 0.4) / 0.6), hop: 4 * Math.abs(Math.sin(walked * 14)), face: 1, tilt: 0 };
    }
    if (now < 0 || k >= notes.length) return { at: standing(mice, mouse, now < 0 ? 0 : notes.length), hop: 0, face: 0, tilt: 0 };
    from = standing(mice, mouse, k);
    ahead = AHEAD[notes[k]];
    if (mouse.rooms[k + 1] === mouse.rooms[k]) to = mix(from, [from[0] + 24 * ahead[0], from[1] + 24 * ahead[1]], hop);      // into the hedge and back
    else to = mix(from, standing(mice, mouse, k + 1), ease(part));
    return { at: to, hop: mouse.rooms[k + 1] === mouse.rooms[k] ? 0 : 6 * hop, face: ahead[0], tilt: ahead[1] * 28 };
  }

  function drawMouse(parent, fur) {
    var mouse = svg(parent, 'g', {});
    svg(mouse, 'ellipse', { cy: 1, rx: 17, ry: 4, fill: 'rgba(60,40,10,.25)' });
    mouse.body = svg(mouse, 'g', {});
    svg(mouse.body, 'path', { d: 'M-14 -5Q-26 -2 -27 -13', fill: 'none', stroke: '#d98c94', 'stroke-width': 2.6, 'stroke-linecap': 'round' });
    svg(mouse.body, 'path', { d: 'M-8 -1V2M7 -1V2', stroke: '#d98c94', 'stroke-width': 4, 'stroke-linecap': 'round' });
    svg(mouse.body, 'path', { d: 'M-17 -4Q-17 -19 -2 -19Q10 -20 21 -6Q20 0 8 0H-12Q-17 0 -17 -4Z', fill: fur, stroke: '#3d3a3a', 'stroke-width': 1.3 });
    svg(mouse.body, 'circle', { cx: 2, cy: -19, r: 7, fill: fur, stroke: '#3d3a3a', 'stroke-width': 1.3 });
    svg(mouse.body, 'circle', { cx: 2, cy: -19, r: 4, fill: '#f3b3b8' });
    svg(mouse.body, 'circle', { cx: 12, cy: -10, r: 2.2, fill: '#1d1d1f' });
    svg(mouse.body, 'circle', { cx: 21, cy: -6, r: 2.6, fill: '#e8717f' });
    svg(mouse.body, 'path', { d: 'M15 -4L23 -1M14 -3L20 2', stroke: '#3d3a3a', 'stroke-width': 0.8 });
    return mouse;
  }

  function bushes(parent, from, to, className) {
    var hedge = svg(parent, 'g', className ? { 'class': className } : {}), n, at, many = Math.max(1, Math.round(Math.hypot(to[0] - from[0], to[1] - from[1]) / 14));
    ['#24592f', HEDGE, '#5aa65a'].forEach(function (colour, layer) {
      for (n = 0; n <= many; n++) {
        at = mix(from, to, n / many);
        svg(hedge, 'circle', { cx: at[0] - (layer === 2 ? 3 : 0), cy: at[1] + [4, 0, -4][layer], r: [10.5, 10, 3.2][layer] - n % 2, fill: colour });
      }
    });
    return hedge;
  }

  // The coat has two colours, as in the old tale, and a cloth covers his eyes.
  function drawPiper(parent) {
    var piper = svg(parent, 'g', {}), body, arms, RED = '#d8412f', YELLOW = '#f2b632', SKIN = '#f1c39a', DARK = '#5a2a1c';
    function path(owner, d, fill, more) { return svg(owner, 'path', Object.assign({ d: d, fill: fill }, more)); }
    function limb(owner, d, colour, width) { return path(owner, d, 'none', { stroke: colour, 'stroke-width': width, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }); }
    svg(piper, 'ellipse', { cx: 0, cy: 2, rx: 48, ry: 9, fill: 'rgba(40,60,20,.3)' });
    limb(piper, 'M-12 -72V-8', YELLOW, 17);
    limb(piper, 'M13 -72V-8', RED, 17);
    path(piper, 'M-2 2H-34Q-38 -10 -20 -13H-3ZM24 2H-3Q-6 -10 6 -13H22Z', DARK);
    body = svg(piper, 'g', {});
    path(body, 'M0 -148H-17Q-29 -146 -31 -128L-38 -56L-26 -62L-14 -52L0 -60Z', RED);
    path(body, 'M0 -148H17Q29 -146 31 -128L38 -56L26 -62L14 -52L0 -60Z', YELLOW);
    path(body, 'M-34 -96H34V-87H-35Z', DARK);
    svg(body, 'rect', { x: -7, y: -98, width: 13, height: 13, rx: 2, fill: '#f7dc8b' });
    path(body, 'M-20 -148L0 -134L20 -148L12 -156H-12Z', '#3a8f6b');
    svg(body, 'ellipse', { cx: -2, cy: -178, rx: 25, ry: 27, fill: SKIN });
    path(body, 'M20 -190Q34 -176 27 -156Q20 -154 16 -160Q22 -174 14 -190Z', '#8a4a25');
    path(body, 'M22 -186Q44 -180 50 -164L42 -168L40 -158Q32 -174 20 -178Z', '#dfe6ee');
    path(body, 'M-28 -190Q-2 -183 24 -190V-175Q-2 -168 -27 -176Z', '#f8fafc', { stroke: '#b8c4cf', 'stroke-width': 1.2 });
    limb(body, 'M-20 -183Q-14 -180 -8 -182M4 -180Q12 -180 17 -183', '#b8c4cf', 1.2);
    path(body, 'M-25 -174Q-34 -168 -26 -165Z', '#e2a77c');
    svg(body, 'circle', { cx: -12, cy: -163, r: 5, fill: '#ec9a83' });
    path(body, 'M-34 -190Q-4 -204 32 -190Q30 -199 21 -202Q20 -226 -10 -224Q-20 -222 -22 -203Q-32 -199 -34 -190Z', '#3a8f6b');
    path(body, 'M-22 -205Q0 -213 21 -204V-198Q0 -206 -23 -198Z', DARK);
    path(body, 'M12 -206Q20 -240 50 -246Q48 -222 18 -203Z', '#fdf3da', { stroke: '#c9b98c', 'stroke-width': 1 });
    arms = svg(body, 'g', {});
    limb(arms, 'M-24 -157L-90 -128', DARK, 9);
    limb(arms, 'M-24 -157L-90 -128', '#c98a4b', 6);
    limb(arms, 'M25 -138Q20 -104 -36 -146', '#d99b1f', 14);
    limb(arms, 'M-25 -136Q-34 -108 -62 -134', '#b93222', 14);
    svg(arms, 'circle', { cx: -38, cy: -148, r: 7.5, fill: SKIN });
    svg(arms, 'circle', { cx: -64, cy: -137, r: 7.5, fill: SKIN });
    return function (now, isPlaying) {
      var beat = isPlaying ? Math.sin(Math.PI * now) : 0;
      piper.setAttribute('transform', 'translate(520 286)');
      body.setAttribute('transform', 'rotate(' + (2.2 * beat).toFixed(2) + ' 0 -60)');
    };
  }

  // toggle(number of the wall) is called when the visitor presses a hedge or a gap.
  function makeGarden(parent, toggle) {
    var picture = svg(parent, 'svg', { 'class': 'piper-picture', viewBox: '0 10 620 366', role: 'group', 'aria-label': 'A hedge maze with nine rooms, mice, and a piper with covered eyes' });
    var RIGHT = LEFT + 3 * ROOM, BOTTOM = TOP + 3 * ROOM, floor = [], walls = [], mice = [], room, col, row, at, crowd, sign, arrow, bubble, says, drawIt;
    svg(picture, 'rect', { width: 620, height: 390, fill: '#8fc46b' });
    svg(picture, 'path', { d: 'M366 0H620V120Q560 96 490 112T366 100Z', fill: '#bfe3f2' });
    svg(picture, 'path', { d: 'M366 100Q420 70 490 100T620 92V150H366Z', fill: '#76b05b' });
    svg(picture, 'path', { d: 'M' + (RIGHT - 10) + ' 283Q440 286 620 296V390H400Q380 330 ' + (RIGHT - 10) + ' 327Z', fill: SAND });
    [[380, 180], [466, 262], [596, 232], [448, 168], [604, 174], [388, 142]].forEach(function (place, n) {
      svg(picture, 'circle', { cx: place[0], cy: place[1], r: 4.5, fill: ['#fff', '#ffd84d', '#f48fb1'][n % 3] });
      svg(picture, 'circle', { cx: place[0], cy: place[1], r: 1.8, fill: '#a5661f' });
    });
    for (room = 0; room < 9; room++) {
      at = middle(room);
      floor.push(svg(picture, 'rect', { x: at[0] - ROOM / 2, y: at[1] - ROOM / 2, width: ROOM + 0.5, height: ROOM + 0.5 }));
    }
    function wall(room, note) {
      var at = middle(room), isUpright = note === 3, from = isUpright ? [at[0] + 55, at[1] - 41] : [at[0] - 41, at[1] + 55], to = isUpright ? [at[0] + 55, at[1] + 41] : [at[0] + 41, at[1] + 55];
      var button = svg(picture, 'g', { 'class': 'piper-wall', role: 'button', tabindex: 0, 'aria-label': 'Hedge between room ' + (room + 1) + ' and room ' + (room + STEP[note] + 1) }), number = wallAt(room, note);
      svg(button, 'path', { 'class': 'gap', d: 'M' + from + 'L' + to, stroke: '#a98d55', 'stroke-width': 4, 'stroke-dasharray': '0.1 13.6', 'stroke-linecap': 'round' });
      bushes(button, from, to, 'hedge');
      svg(button, 'rect', { 'class': 'frame', x: from[0] - (isUpright ? 25 : 0), y: from[1] - (isUpright ? 0 : 25), width: isUpright ? 50 : 82, height: isUpright ? 82 : 50, rx: 8, fill: 'transparent' });
      button.onclick = function () { toggle(number); };
      button.onkeydown = function (event) {
        if (event.key !== 'Enter' && event.key !== ' ') return;
        event.preventDefault();
        if (!event.repeat) toggle(number);
      };
      walls[number] = button;
    }
    for (room = 0; room < 9; room++) [3, 1].forEach(function (note) { if (wallAt(room, note) >= 0) wall(room, note); });
    bushes(picture, [LEFT, TOP], [RIGHT, TOP]);
    bushes(picture, [LEFT, TOP], [LEFT, BOTTOM]);
    bushes(picture, [RIGHT, TOP], [RIGHT, BOTTOM - ROOM + 10]);
    bushes(picture, [LEFT, BOTTOM], [RIGHT, BOTTOM]);
    for (row = 1; row < 3; row++) for (col = 1; col < 3; col++) bushes(picture, [LEFT + col * ROOM - 3, TOP + row * ROOM], [LEFT + col * ROOM + 3, TOP + row * ROOM]);
    svg(picture, 'path', { d: 'M400 256V290', stroke: '#6b4423', 'stroke-width': 7, 'stroke-linecap': 'round' });
    svg(picture, 'path', { d: 'M364 226H430L446 241L430 256H364Z', fill: '#fdf3da', stroke: '#6b4423', 'stroke-width': 2.5, 'stroke-linejoin': 'round' });
    svg(picture, 'text', { x: 402, y: 246, 'class': 'piper-exit' }).textContent = 'WAY OUT';
    crowd = svg(picture, 'g', { 'pointer-events': 'none' });
    ['#b9b3ad', '#8f7a68', '#f0ece4', '#77787f', '#d8b48a', '#a58d86', '#cfd3d8', '#5f5752'].forEach(function (fur) { mice.push(drawMouse(crowd, fur)); });
    drawIt = drawPiper(picture);
    sign = svg(picture, 'g', {});
    svg(sign, 'circle', { r: 29, fill: '#fff', stroke: '#26313a', 'stroke-width': 3 });
    arrow = svg(sign, 'path', { d: 'M-17 -5H1V-15L19 0L1 15V5H-17Z', fill: '#d8412f' });
    bubble = svg(picture, 'g', {});
    svg(bubble, 'path', { d: 'M374 22H524Q534 22 534 32V56Q534 66 524 66H498L502 80L480 66H374Q364 66 364 56V32Q364 22 374 22Z', fill: '#fff', stroke: '#26313a', 'stroke-width': 2, transform: 'translate(4 -10)' });
    says = svg(bubble, 'text', { x: 453, y: 40, 'class': 'piper-says' });

    return {
      invite: function (isInviting) { picture.classList.toggle('piper-invites', isInviting); },
      setMaze: function (gaps) {
        var lived = homes(gaps);
        floor.forEach(function (tile, n) { tile.setAttribute('fill', n === WAY_OUT || lived.indexOf(n) >= 0 ? SAND : '#6f9f58'); });
        walls.forEach(function (button, n) { button.setAttribute('aria-pressed', !(gaps >> n & 1)); });
      },
      draw: function (walkers, notes, now) {
        var k = Math.floor(now), isPlaying = now >= 0 && k < notes.length, size;
        mice.forEach(function (mouse, home) {
          var walker = walkers.find(function (one) { return one.home === home; }), here;
          mouse.setAttribute('visibility', walker ? 'visible' : 'hidden');
          if (!walker) return;
          here = pose(walkers, walker, notes, now);
          if (here.face) mouse.face = here.face;
          mouse.setAttribute('transform', 'translate(' + here.at[0].toFixed(1) + ' ' + (here.at[1] + 9).toFixed(1) + ')');
          mouse.body.setAttribute('transform', 'translate(0 ' + (-here.hop).toFixed(1) + ') scale(' + (mouse.face || 1) + ' 1) rotate(' + here.tilt + ' 0 -9)');
        });
        drawIt(now, isPlaying);
        sign.setAttribute('visibility', isPlaying ? 'visible' : 'hidden');
        if (isPlaying) {
          size = 0.8 + 0.3 * Math.sin(Math.PI * limit((now - k) / 0.7, 0, 1));
          sign.setAttribute('transform', 'translate(412 ' + (118 - 8 * size).toFixed(1) + ') scale(' + size.toFixed(3) + ')');
          arrow.setAttribute('transform', 'rotate(' + TURNS[notes[k]] + ')');
        }
        bubble.setAttribute('visibility', isPlaying ? 'hidden' : 'visible');
        setText(says, now < 0 ? 'I cannot see!' : 'Are they all out?');
      }
    };
  }

  // ---- all mazes at once: a dot for every room with a mouse. choose(gaps) is called when the visitor presses a maze.
  function makeMap(parent, town, choose) {
    var box = html(parent, 'div', 'piper-town'), canvas = html(box, 'canvas'), ring = html(box, 'i'), down = Math.ceil(town.mazes.length / ACROSS), chosen = 0, context, image, pixels;
    canvas.width = ACROSS * TILE;
    canvas.height = down * TILE;
    box.tabIndex = 0;
    box.setAttribute('role', 'application');
    box.setAttribute('aria-label', 'All mazes, very small. A maze turns green when its last mouse is out. The arrow keys choose a maze.');
    context = canvas.getContext('2d');
    image = context.createImageData(canvas.width, canvas.height);
    pixels = new Uint32Array(image.data.buffer);
    function square(n, x, y, size, colour) {
      var at = (Math.floor(n / ACROSS) * TILE + y) * canvas.width + n % ACROSS * TILE + x, line;
      for (line = 0; line < size; line++) pixels.fill(colour, at + line * canvas.width, at + line * canvas.width + size);
    }
    box.onclick = function (event) {
      var place = canvas.getBoundingClientRect(), n;
      n = limit(Math.floor((event.clientY - place.top) / place.height * down), 0, down - 1) * ACROSS + limit(Math.floor((event.clientX - place.left) / place.width * ACROSS), 0, ACROSS - 1);
      if (n < town.mazes.length) choose(town.mazes[n]);
    };
    box.onkeydown = function (event) {
      var step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -ACROSS, ArrowDown: ACROSS }[event.key];
      if (!step) return;
      event.preventDefault();
      if (town.mazes[chosen + step] !== undefined) choose(town.mazes[chosen + step]);
    };
    return {
      setMaze: function (gaps) {
        var n = town.mazes.indexOf(gaps);
        if (n >= 0) chosen = n;
        ring.hidden = n < 0;
        ring.style.left = 100 * (n % ACROSS + 0.5) / ACROSS + '%';
        ring.style.top = 100 * (Math.floor(n / ACROSS) + 0.5) / down + '%';
      },
      // Colours are written as alpha, blue, green, red.
      draw: function (rooms) {
        var isLived = new Uint8Array(town.mazes.length);
        rooms.forEach(function (room, m) { if (room !== WAY_OUT) isLived[town.maze[m]] = 1; });
        isLived.forEach(function (lived, n) { square(n, 0, 0, TILE - 1, lived ? 0xff2c2219 : 0xff88a800); });
        rooms.forEach(function (room, m) { if (room !== WAY_OUT) square(town.maze[m], room % 3 * 2, Math.floor(room / 3) * 2, 2, 0xff4dc4ff); });
        context.putImageData(image, 0, 0);
      }
    };
  }

  // ---- the page

  function show(root, data) {
    var town = makeTown(), tunes = [data.before, data.after].map(function (text) { return text.split('').map(function (name) { return NAMES.indexOf(name); }); });
    var results = tunes.map(town.play), length = tunes[AFTER].length, END = length + WALK, isStill = examplePage.prefersStillness();
    var which = BEFORE, gaps = WINDING, isOwn = false, isInviting = false, isSeen = [false, false], now = isStill ? END : -LEAD_IN, walkers, shownRooms = null;
    var player, left, right, garden, strip, signs, map, number, lesson, go, choice;

    function leftBy(n) { return results[n].inside[length]; }
    function mice(n) { return count(n) + (n === 1 ? ' mouse' : ' mice'); }
    function notesText() { return length + ' notes'; }
    // A step counts when the mice have made it.
    function played() { return limit(Math.floor(now + 1 - MOVING), 0, length); }
    function begin() {
      walkers = walks(gaps, tunes[which]);
      garden.setMaze(gaps);
      map.setMaze(gaps);
      signs.forEach(function (sign, k) { setText(sign, ARROWS[tunes[which][k]]); });
      now = isStill ? END : -LEAD_IN;
      isInviting = false;
    }
    function start() {
      begin();
      if (isStill) player.pause(); else player.play();
    }
    function build(next) {
      gaps = next;
      isOwn = true;
      start();
    }
    function invite() {
      begin();
      isInviting = true;
      now = -LEAD_IN;
      player.pause();
    }
    // The big button offers the next step: the tune after practice, the visitor's own maze, any maze.
    function goOn() {
      if (which === BEFORE) { which = AFTER; start(); }
      else if (!isOwn && !isInviting) invite();
      else build(town.mazes[Math.floor(Math.random() * town.mazes.length)]);
    }
    function goText() {
      if (which === BEFORE) return 'Next: the tune after practice';
      return isOwn || isInviting ? 'Try a random maze' : 'Your turn: build a maze that keeps a mouse in';
    }
    function mazeResult(kept) {
      var all = walkers.length;
      if (kept) return (all === 1 ? 'The only mouse is' : kept + ' of the ' + all + ' mice are').replace(/^1 of the (.*) are$/, '1 of the $1 is') + ' still inside this maze. ';
      return (all === 1 ? 'The only mouse is' : all === 2 ? 'Both mice are' : 'All ' + all + ' mice are') + ' out of this maze';
    }
    function lessonText() {
      var kept = walkers.filter(function (mouse) { return mouse.outAt < 0; }).length, elsewhere;
      if (isInviting) return 'Press a hedge to remove it, or a dotted line to plant one. The piper will play the same ' + notesText() + ' again.';
      if (!walkers.length) return 'This maze has no way out, so there is no mouse in it. Remove a hedge beside the room at the way out.';
      if (now < length) {
        if (isOwn && walkers.length < 8) return 'A green room has no way out, so there is no mouse in it.';
        return which === BEFORE ? 'At each note, every mouse takes one step. If a hedge is in the way, it stays where it is.' : 'Now the piper plays the tune that he found in practice.';
      }
      if (which === BEFORE) {
        elsewhere = leftBy(BEFORE) - kept;
        return mazeResult(kept) + (kept ? '' : elsewhere ? ', but ' + mice(elsewhere) + ' in other mazes ' + (elsewhere === 1 ? 'is not. ' : 'are not. ') : '. ') + 'The piper wrote this tune before he practised.';
      }
      if (leftBy(AFTER)) return mazeResult(kept) + (kept ? '' : '. ') + 'He found no tune for every maze: his best one leaves ' + mice(leftBy(AFTER)) + ' inside in all mazes together.';
      if (isOwn) return mazeResult(0) + '. No maze of these rooms keeps a mouse in: the piper practised in all ' + count(town.mazes.length) + ', and this tune works in every one.';
      return mazeResult(0) + ', and so are those in every other maze. One tune of ' + notesText() + ' is enough, so he does not need to see.';
    }
    function draw() {
      var k = played(), current = Math.floor(now);
      garden.draw(walkers, tunes[which], now);
      signs.forEach(function (sign, n) { sign.className = n === current ? 'now' : n < current ? 'played' : ''; });
      if (shownRooms !== results[which].rooms[k]) {
        shownRooms = results[which].rooms[k];
        map.draw(shownRooms);
        setText(number, count(results[which].inside[k]));
      }
      if (now >= END) isSeen[which] = true;
      choice.results.forEach(function (result, n) { setText(result, isSeen[n] ? count(leftBy(n)) + ' inside' : '?'); });
      garden.invite(isInviting);
      setText(lesson, lessonText());
      setText(go, goText());
      examplePage.press(choice.buttons, which);
    }

    examplePage.heading(root, data.title, data.problem,
      'The piper is a small neural network. In practice he was told only how many mice were still inside, never where the hedges are.');
    player = examplePage.endlessPlayer(root, { speeds: [1, 3], speed: 1, draw: draw,
      advance: function (seconds) { isInviting = false; now = Math.min(END, now + seconds / NOTE_SECONDS); },
      isOver: function () { return now >= END; }, restart: function () { now = -LEAD_IN; } });
    player.panels.classList.add('piper-panels');
    left = html(player.panels, 'section', 'page-panel piper-garden');
    right = examplePage.panel(player.panels, 'var(--green)', 'The same tune in every maze', 'All ' + count(town.mazes.length) +
      ' mazes with a way out. Each yellow dot is a mouse. A maze turns green when all its mice are out. Press one to see it large.');
    garden = makeGarden(left, function (wall) { build(gaps ^ 1 << wall); });
    strip = html(left, 'div', 'piper-tune');
    strip.setAttribute('aria-hidden', 'true');
    signs = tunes[AFTER].map(function () { return html(strip, 'span'); });
    lesson = examplePage.lesson(left);
    go = html(left, 'button', 'piper-go');
    go.onclick = goOn;
    map = makeMap(right, town, build);
    number = html(html(right, 'p', 'piper-number'), 'b');
    number.parentNode.append('of ' + count(town.mice) + ' mice still inside (0 is the goal)');
    choice = examplePage.cards(right, 'Which tune', [
      { name: 'Tune before practice', rule: 'An average one of his first ' + data.first + ', cut to ' + notesText() + '.', colour: 'var(--orange)', result: '?' },
      { name: 'Tune after practice', rule: (leftBy(AFTER) ? 'The best of his last round, after ' : 'The shortest that works, after ') + count(data.tries) + ' tries.', colour: 'var(--green)', result: '?' }
    ], function (n) { which = n; start(); });
    examplePage.reference(root, ['The network practised with the method of ', ['Constructions in combinatorics via neural networks', 'https://arxiv.org/abs/2104.14516'],
      ' (Wagner, 2021). One sequence of steps for all mazes: ', ['The simultaneous maze solving problem', 'https://doi.org/10.1609/aaai.v31i1.10656'], ' (Funke, Nusser and Storandt, 2017).']);
    begin();
    player.draw();
  }

  return { show: show };
}());
